"""OpenStroke64-Line: Barrier- & Topology-Aware Gap-Ray Grouping Architecture (`openstroke64-line`, docs/OPENSTROKE64.md, H202 / F348).

Direct, evidence-driven evolution of ``OpenStroke63-Line`` (`E184`, F346–F347) solving the root-cause raw ``same_obj``
item-merging failure on 1D pipe networks (cross-apartment branch merging on `Crow.pdf` / `Val-13` and touching
`main <-> branch` T-junction leakage) while keeping **99.84% recall on long-dashed PLUMBING pipes (`<= 42 pt`)**
and **100% weight-transfer compatibility** from 3-class FIRE (`E185`) -> binary PLUMBING (`E186`):

  1. **Symmetric `K=5` Gap-Ray LoIAlign (`_sample_gap_ray_v64` + `gap_ray_proj`, +1,552 params)**:
     Adapted from L-CNN's Line-of-Interest Align (Zhou et al., ICCV 2019). Replaces single-midpoint gap readout
     (`mid_ij`) with 5 evenly-spaced samples `t in {1/6, 2/6, 3/6, 4/6, 5/6}` along the tie-free closest-endpoint
     ray `(qa -> qb)` on `/2` `cad_hi` in a single batched `F.grid_sample`. Strictly `(i<->j)`-symmetric pooling
     (`[f_inner, f_outer, f_max]`, `96D -> 16D`) catches walls, door jambs, corridor `main` pipes, and dimension ticks
     crossing ANY point along a `5..42 pt` gap — not only at `t = 0.5`!
  2. **Exact Per-Endpoint Touch/Corner Topology + Window-Local Visual-Pen Dashiness (`_endpoint_and_pen_dash_v64`, 0 params)**:
     Computes exact point-to-16-sub-segment endpoint degree against full recovered polylines (closed loops seam-free,
     `0` PDF layers, tie-free orthogonal corner test `|u_a . u_b| < 0.35`):
       - `ep_topo6 (6D)`: soft-selected gap-facing endpoint `[min/max log1p(ep_touch_same), log1p(ep_ortho_same), ep_touch_fg/4]`.
         Separates TRUE PLUMBING dash gaps (`92.4%` both gap-facing ends FREE) from FIRE cross-apartment branch gaps
         (`52.1%` anchored at a `main` T-junction or `90°` corner — **6.9x** separation!).
       - `pen_dash10 (10D)`: symmetric `[0.5*(pen_i+pen_j), |pen_i-pen_j|]` of 5D visual-pen dashiness
         `[pen_free_ep_frac, pen_gap_frac, pen_ortho_frac, pen_short_frac, pen_mean_log_len]` inside `live_visual_style_ids`.
  3. **Exact Vector Gap-Ray Barrier (`_gap_ray_barrier_v64`, 0 params, 100% GPU)**:
     For every edge with `gap > 1.5 pt`, chunked bbox overlap + sparse exact 2D segment-segment intersection on
     `t in (0.04, 0.96), u in [0, 1]` across all valid strokes (excluding `i, j`; each crossing stroke counted at most once)
     produces `ray_bar4 (4D)`: `[log1p(n_cross_any)/3, log1p(n_cross_diff_l1)/3, fg_cross_sum/4, diff_cls_cross_sum/4]`.
     Measured separation: `95.8%` of FIRE Val-13 FP gaps are crossed by strokes (`4.1x` vs `23.4%` PLUMBING true gaps)
     and `27.7%` by another FG pipe (`6.2x` vs `4.5%` PLUMBING true gaps).
  4. **Class-Probability Edge Agreement (`cls_edge4`, 4D, 0 params — fixed 4D across multi-class FIRE & binary PLUMBING)**:
     Feeds `[cls_agree, cls_l1, cls_agree_s1, cls_conf_min]` when `stroke_classes > 1` (killing `49/146` `main<->branch`
     touching T-junction FPs) and `zeros(E, 4)` when `stroke_classes == 1` so `edge_v64_mlp` transfers **bit-for-bit**
     from 3-class FIRE (`E185`) directly into binary PLUMBING (`E186`).
  5. **Zero-Init Residual Edge Refiner (`edge_v64_mlp`, +5,079 params) + Separated Long-Gap Loss (`object_centric_loss_v64`)**:
     - `same_obj_logit = same_obj_logit_v63 + edge_v64_mlp(v64_in)` with final linear zero-initialized -> **bit-exact
       Step-0 warm-start parity (`max|diff| < 1e-5`)** from `E184` (`openstroke63-line`).
     - Splits `l_edge` into `0.65 * l_edge_near (gap <= 5 pt) + 0.35 * l_edge_gap (gap > 5 pt)` with `75%` hard-negative
       focus on diff-object FG<->FG gaps (`is_diff_g`) so `5..42 pt` cross-apartment gaps get `~15x` stronger gradient
       instead of drowning under touching edges.

All new operators are strictly 8-fold dihedral (`D_4`), path-reversal, `(i<->j)` edge-swap, and 0-PDF-layer invariant.
Param overhead: **+6,631 params (+0.038%)** over `openstroke63-line`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from .lean import norm_first
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear, live_visual_style_ids
from .openstroke51 import exact_endpoints_from_pts, shiloach_vishkin_cc
from .openstroke60_line import (
    OPENSTROKE60_LINE_ARCH,
    OS60_LINE_NEW_PARAM_PREFIXES,
    OS60_LINE_OPTIONAL_PREFIXES,
    LineBeliefRefinerV60,
    OpenStroke60Line,
    _balanced_edge_bce,
)
from .openstroke61_obj import (
    _CLOSED_ENDS_I,
    _FRAC_C_I,
    _symmetric_edge_geo_v61,
    resolve_gt_instances_v61,
)
from .openstroke63_obj import (
    OS63_NEW_PARAM_PREFIXES,
    OS63_OPTIONAL_PREFIXES,
    LineBeliefRefinerV63,
    UnifiedObjectRefinerV63,
    _balanced_class_ce,
    gpu_same_style_dash_links,
)

#: Unified object-centric loss weight in Trainer for OpenStroke64-Line.
OBJ_V64_LOSS_W = 0.50

#: Architecture switches for OpenStroke64-Line in ``openstroke.models.ARCHS``.
OPENSTROKE64_LINE_ARCH = {
    **OPENSTROKE60_LINE_ARCH,
    "obj_v61": False,
    "obj_v62": False,
    "obj_v63": False,
    "obj_v64": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v63 checkpoints via ``load_weights(..., new_heads=True)``.
OS64_OPTIONAL_PREFIXES = (
    *OS63_OPTIONAL_PREFIXES,
    "obj_refiner_v64.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS64_NEW_PARAM_PREFIXES = (
    *OS63_NEW_PARAM_PREFIXES,
    "obj_refiner_v64.",
)


# ---------------------------------------------------------------------------
# 1. Exact Dihedral-/Reversal-/Swap-Invariant Gap-Ray, Endpoint & Barrier Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def _build_full_polylines_v64(
    b: dict,
    ep0: torch.Tensor,
    ep1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact full-span recovered polylines `(poly, sa, sb, seg_valid, is_closed)` for every token `(BN,)`.

    Replaces the midpoint-sampled outer vertices `pts[:, 0]` / `pts[:, -1]` (`L/32` inward offset) with recovered true
    endpoints `(ep0, ep1)`, and appends the closing segment `(poly[-1] -> poly[0])` strictly for closed shapes so closed
    `main` loops have zero seam gap while maintaining bit-exact path-reversal (`pts.flip(-2)`) and `D_4` symmetry.
    """
    B, N = b["mask0"].shape
    BN = B * N
    P = b["pts"].shape[-2]
    dev = b["x"].device
    xf = b["x"].reshape(BN, -1).float()
    is_closed = xf[:, _CLOSED_ENDS_I] > 0.5

    abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).reshape(BN, P, 2).float()
    if P >= 2:
        poly = abs_pts.clone()
        poly[:, 0] = ep0
        poly[:, -1] = ep1
        sa = torch.cat([poly[:, :-1], poly[:, -1:]], dim=1)  # (BN, P, 2)
        sb = torch.cat([poly[:, 1:], poly[:, :1]], dim=1)  # (BN, P, 2)
        seg_valid = torch.ones((BN, P), device=dev, dtype=torch.bool)
        seg_valid[:, -1] = is_closed
    else:
        poly = abs_pts
        sa = abs_pts
        sb = abs_pts
        seg_valid = torch.zeros((BN, max(P, 1)), device=dev, dtype=torch.bool)
    return poly, sa, sb, seg_valid, is_closed


@torch.no_grad()
def _closest_endpoints_v64(
    ep0: torch.Tensor,
    ep1: torch.Tensor,
    gi: torch.Tensor,
    gj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly tie-free, `(i<->j)`-symmetric, path-reversal- & `D_4`-equivariant closest endpoints `(qa, qb)`,
    scalar `gap`, midpoint `mid_ij`, and per-end soft weights `(w_i0, w_i1, w_j0, w_j1)` matching `_symmetric_edge_geo_v61`."""
    E = gi.numel()
    dev = ep0.device
    if E == 0:
        z2 = torch.zeros((0, 2), device=dev, dtype=torch.float32)
        z1 = torch.zeros((0,), device=dev, dtype=torch.float32)
        return z2, z2, z1, z2, z1, z1, z1, z1

    e0i, e1i = ep0[gi], ep1[gi]
    e0j, e1j = ep0[gj], ep1[gj]
    d00 = (e0i - e0j).norm(dim=-1)
    d01 = (e0i - e1j).norm(dim=-1)
    d10 = (e1i - e0j).norm(dim=-1)
    d11 = (e1i - e1j).norm(dim=-1)
    d_stack = torch.stack([d00, d01, d10, d11], dim=-1)  # (E, 4)
    gap = d_stack.amin(dim=-1)

    w_mid = torch.softmax(-(d_stack - gap[:, None]) / 0.05, dim=-1)  # (E, 4)
    m_stack = torch.stack(
        [0.5 * (e0i + e0j), 0.5 * (e0i + e1j), 0.5 * (e1i + e0j), 0.5 * (e1i + e1j)],
        dim=1,
    )
    mid_ij = (w_mid[..., None] * m_stack).sum(dim=1)

    w_i0 = w_mid[:, 0] + w_mid[:, 1]
    w_i1 = w_mid[:, 2] + w_mid[:, 3]
    w_j0 = w_mid[:, 0] + w_mid[:, 2]
    w_j1 = w_mid[:, 1] + w_mid[:, 3]
    qa = w_i0[:, None] * e0i + w_i1[:, None] * e1i
    qb = w_j0[:, None] * e0j + w_j1[:, None] * e1j
    return qa, qb, gap, mid_ij, w_i0, w_i1, w_j0, w_j1


def _sample_gap_ray_v64(
    hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
    qa: torch.Tensor,
    qb: torch.Tensor,
    mid_ij: torch.Tensor,
    b_idx: torch.Tensor,
    hi_dim: int,
    *,
    gap_ray_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric `K=5` LoIAlign readout along `(qa -> qb)` on `/2` `cad_hi`.

    Samples `f_ctr` at `mid_ij` (`t = 3/6`, bit-exact parity with v63 `_sample_gap_image`) on every edge, and samples
    the 4 off-center symmetric ray points `t in {1/6, 2/6, 4/6, 5/6}` on non-touching gap edges (`gap_ray_mask`, or all
    edges when `gap_ray_mask is None`). Touching edges default `[f_inner, f_outer, f_max] = [f_ctr, f_ctr, f_ctr]`,
    avoiding both `5x` redundant `grid_sample` work and bogus long-chord sampling across touching T-junctions.
    """
    E = mid_ij.shape[0]
    dev = mid_ij.device
    if hi_info is None or E == 0:
        return (
            torch.zeros((E, hi_dim), device=dev, dtype=torch.float32),
            torch.zeros((E, 3 * hi_dim), device=dev, dtype=torch.float32),
        )

    hi_map, scale, S = hi_info
    B, C = hi_map.shape[0], hi_map.shape[1]
    half_s = float(S) * 0.5

    f_ctr = torch.zeros((E, C), device=dev, dtype=torch.float32)
    for bi in range(B):
        m_b = b_idx == bi
        if not bool(m_b.any()):
            continue
        sc = scale[bi].float() / half_s
        g = (mid_ij[m_b].float() * sc).clamp(-1.0, 1.0)  # (Eb, 2)
        samp = F.grid_sample(
            hi_map[bi : bi + 1].float(),
            g[None, :, None, :],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (1, C, Eb, 1)
        f_ctr[m_b] = samp[0, :, :, 0].transpose(0, 1)

    f_inner = f_ctr.clone()
    f_outer = f_ctr.clone()
    f_max = f_ctr.clone()

    ray_sel = torch.arange(E, device=dev, dtype=torch.long) if gap_ray_mask is None else torch.nonzero(gap_ray_mask, as_tuple=False).flatten()
    if ray_sel.numel() > 0:
        qa_r = qa[ray_sel]
        qb_r = qb[ray_sel]
        b_r = b_idx[ray_sel]
        p0 = (5.0 / 6.0) * qa_r + (1.0 / 6.0) * qb_r
        p1 = (4.0 / 6.0) * qa_r + (2.0 / 6.0) * qb_r
        p3 = (2.0 / 6.0) * qa_r + (4.0 / 6.0) * qb_r
        p4 = (1.0 / 6.0) * qa_r + (5.0 / 6.0) * qb_r
        off_pts = torch.stack([p0, p1, p3, p4], dim=1)  # (Er, 4, 2)
        for bi in range(B):
            m_b = b_r == bi
            if not bool(m_b.any()):
                continue
            sc = scale[bi].float() / half_s
            g = (off_pts[m_b].float() * sc).clamp(-1.0, 1.0)  # (Erb, 4, 2)
            samp = F.grid_sample(
                hi_map[bi : bi + 1].float(),
                g[None],  # (1, Erb, 4, 2)
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # (1, C, Erb, 4)
            sb = samp[0].permute(1, 2, 0)  # (Erb, 4, C)
            idx_e = ray_sel[m_b]
            f_outer[idx_e] = 0.5 * (sb[:, 0] + sb[:, 3])
            f_inner[idx_e] = 0.5 * (sb[:, 1] + sb[:, 2])
            f_max[idx_e] = torch.maximum(f_ctr[idx_e], sb.amax(dim=1))

    if C != hi_dim:
        c_use = min(C, hi_dim)

        def _fit(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((E, hi_dim), device=dev, dtype=torch.float32)
            out[:, :c_use] = x[:, :c_use]
            return out

        f_ctr, f_inner, f_outer, f_max = _fit(f_ctr), _fit(f_inner), _fit(f_outer), _fit(f_max)

    return f_ctr, torch.cat([f_inner, f_outer, f_max], dim=-1)


@torch.no_grad()
def _endpoint_and_pen_dash_v64(
    b: dict,
    ep0: torch.Tensor,
    ep1: torch.Tensor,
    poly: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    seg_valid: torch.Tensor,
    is_closed: torch.Tensor,
    gi: torch.Tensor,
    gj: torch.Tensor,
    gk: torch.Tensor,
    same_l1: torch.Tensor,
    p_s: torch.Tensor,
    w_i0: torch.Tensor,
    w_i1: torch.Tensor,
    w_j0: torch.Tensor,
    w_j1: torch.Tensor,
    sid: torch.Tensor,
    *,
    touch_tol: float = 2.5,
    chunk_edges: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 6D gap-facing endpoint touch/corner topology `ep_topo6` and 10D visual-pen dashiness `pen_dash10`.

    Zero parameters, zero PDF layers, tie-free orthogonal corner test (`|u_a . u_b| < 0.35`), strictly invariant under
    `(i<->j)` edge swap, path reversal (`pts.flip(-2)`), and all 8 `D_4` dihedral transforms.
    """
    B, N = b["mask0"].shape
    BN = B * N
    E = gi.numel()
    dev = b["x"].device
    if E == 0 or BN == 0:
        return (
            torch.zeros((E, 6), device=dev, dtype=torch.float32),
            torch.zeros((E, 10), device=dev, dtype=torch.float32),
        )

    mask_f = (b["mask0"] > 0).reshape(BN)
    mf = mask_f.float()
    L = b["length"].reshape(BN).float().clamp(min=0.0)
    pf = p_s.detach().float()

    # Exact local end tangents (unit vectors; swap signs cleanly under path reversal)
    if poly.shape[1] >= 2:
        v0 = poly[:, 1] - poly[:, 0]
        v1 = poly[:, -1] - poly[:, -2]
    else:
        v0 = ep1 - ep0
        v1 = v0
    v_fb = ep1 - ep0
    v0 = torch.where((v0 * v0).sum(dim=-1, keepdim=True) > 1e-8, v0, v_fb)
    v1 = torch.where((v1 * v1).sum(dim=-1, keepdim=True) > 1e-8, v1, v_fb)
    u0 = v0 / v0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u1 = v1 / v1.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # Accumulate per-stroke, per-endpoint (0 and 1) touching topology over physical contact/ep/tee edges
    ep_touch_same = torch.zeros((BN, 2), device=dev, dtype=torch.float32)
    ep_ortho_same = torch.zeros((BN, 2), device=dev, dtype=torch.float32)
    ep_touch_fg = torch.zeros((BN, 2), device=dev, dtype=torch.float32)

    m_touch = (gk & (1 | 4 | 16)) > 0
    t_idx = torch.nonzero(m_touch, as_tuple=False).flatten()
    if t_idx.numel() > 0:
        # Exact straight-line 1-segment fast path (~95% of CAD strokes): mathematically identical to 16 collinear sub-segments, 16x faster!
        xf = b["x"].reshape(BN, -1).float()
        dv1_all = ep1 - ep0  # (BN, 2)
        len1_sq = (dv1_all * dv1_all).sum(dim=-1)
        len1 = len1_sq.clamp(min=1e-12).sqrt()
        inv_len1_sq = 1.0 / len1_sq.clamp(min=1e-8)
        u1_line = dv1_all * inv_len1_sq.sqrt()[:, None]
        has_dir1 = len1_sq > 1e-6
        is_1seg = (~is_closed) & (xf[:, _FRAC_C_I] < 0.01) & ((len1 / L.clamp(min=1e-4)) > 0.995)

        s_xmin = poly[..., 0].amin(dim=-1)
        s_xmax = poly[..., 0].amax(dim=-1)
        s_ymin = poly[..., 1].amin(dim=-1)
        s_ymax = poly[..., 1].amax(dim=-1)

        # Precompute 16-segment arrays lazily only if non-straight strokes exist
        dv_all = inv_len2_all = seg_u_all = has_dir_all = None

        ti, tj, tsl = gi[t_idx], gj[t_idx], same_l1[t_idx]
        dir_a = torch.cat([ti, tj], dim=0)
        dir_b = torch.cat([tj, ti], dim=0)
        dir_sl = torch.cat([tsl, tsl], dim=0)
        tol = float(touch_tol)
        tol2 = float(touch_tol * touch_tol)

        # Exact bbox pre-filter per endpoint (100% bit-exact identical to checking all pairs; skips ~75% on dense TEE pages!)
        for end_k, ep_end, u_end_all in ((0, ep0, u0), (1, ep1, u1)):
            qx = ep_end[dir_a, 0]
            qy = ep_end[dir_a, 1]
            in_bb = (
                (qx >= s_xmin[dir_b] - tol)
                & (qx <= s_xmax[dir_b] + tol)
                & (qy >= s_ymin[dir_b] - tol)
                & (qy <= s_ymax[dir_b] + tol)
            )
            keep_k = torch.nonzero(in_bb, as_tuple=False).flatten()
            if keep_k.numel() == 0:
                continue
            b_k = dir_b[keep_k]
            m_fast = is_1seg[b_k]

            # Path A: 1-segment straight strokes (~95% of CAD strokes, vectorized 1-shot!)
            k_fast = keep_k[m_fast]
            if k_fast.numel() > 0:
                M_f = int(k_fast.numel())
                f_chunk = chunk_edges * 4
                for st in range(0, M_f, f_chunk):
                    sel = k_fast[st : min(st + f_chunk, M_f)]
                    ac = dir_a[sel]
                    bc = dir_b[sel]
                    slc = dir_sl[sel]
                    q_end = ep_end[ac]
                    u_end = u_end_all[ac]
                    a1 = ep0[bc]
                    dv1 = dv1_all[bc]
                    t_proj = (((q_end - a1) * dv1).sum(dim=-1) * inv_len1_sq[bc]).clamp(0.0, 1.0)
                    proj = a1 + t_proj[:, None] * dv1
                    d2 = ((q_end - proj) ** 2).sum(dim=-1)
                    is_hit = d2 <= tol2
                    cos_ab = (u_end * u1_line[bc]).sum(dim=-1).abs()
                    is_ortho = is_hit & has_dir1[bc] & (cos_ab < 0.35)
                    ep_touch_same[:, end_k].index_add_(0, ac, (is_hit & slc).float())
                    ep_ortho_same[:, end_k].index_add_(0, ac, (is_ortho & slc).float())
                    ep_touch_fg[:, end_k].index_add_(0, ac, is_hit.float() * pf[bc])

            # Path B: curved / multi-segment / closed polylines (exact 16-sub-segment distance)
            k_poly = keep_k[~m_fast]
            if k_poly.numel() > 0:
                if dv_all is None:
                    dv_all = sb - sa
                    len2_all = (dv_all * dv_all).sum(dim=-1)
                    inv_len2_all = 1.0 / len2_all.clamp(min=1e-8)
                    seg_u_all = dv_all * inv_len2_all.sqrt()[..., None]
                    has_dir_all = seg_valid & (len2_all > 1e-6)
                M_p = int(k_poly.numel())
                for st in range(0, M_p, chunk_edges):
                    sel = k_poly[st : min(st + chunk_edges, M_p)]
                    ac = dir_a[sel]
                    bc = dir_b[sel]
                    slc = dir_sl[sel]
                    sa_b = sa[bc]
                    dv_b = dv_all[bc]
                    sv_b = seg_valid[bc]
                    q_end = ep_end[ac]
                    u_end = u_end_all[ac]
                    t_proj = (((q_end[:, None, :] - sa_b) * dv_b).sum(dim=-1) * inv_len2_all[bc]).clamp(0.0, 1.0)
                    proj = sa_b + t_proj[..., None] * dv_b
                    d2 = ((q_end[:, None, :] - proj) ** 2).sum(dim=-1)
                    d2 = torch.where(sv_b, d2, torch.full_like(d2, 1e12))
                    near = d2 <= tol2
                    is_hit = near.any(dim=-1)
                    cos_ab = (u_end[:, None, :] * seg_u_all[bc]).sum(dim=-1).abs()
                    is_ortho = (near & has_dir_all[bc] & (cos_ab < 0.35)).any(dim=-1)
                    ep_touch_same[:, end_k].index_add_(0, ac, (is_hit & slc).float())
                    ep_ortho_same[:, end_k].index_add_(0, ac, (is_ortho & slc).float())
                    ep_touch_fg[:, end_k].index_add_(0, ac, is_hit.float() * pf[bc])

    # Gap-facing soft endpoint selection -> strictly path-reversal & (i<->j)-swap invariant
    ts_i = w_i0 * ep_touch_same[gi, 0] + w_i1 * ep_touch_same[gi, 1]
    ts_j = w_j0 * ep_touch_same[gj, 0] + w_j1 * ep_touch_same[gj, 1]
    os_i = w_i0 * ep_ortho_same[gi, 0] + w_i1 * ep_ortho_same[gi, 1]
    os_j = w_j0 * ep_ortho_same[gj, 0] + w_j1 * ep_ortho_same[gj, 1]
    tf_i = w_i0 * ep_touch_fg[gi, 0] + w_i1 * ep_touch_fg[gi, 1]
    tf_j = w_j0 * ep_touch_fg[gj, 0] + w_j1 * ep_touch_fg[gj, 1]

    ep_topo6 = torch.stack(
        [
            torch.log1p(torch.minimum(ts_i, ts_j)) / 2.5,
            torch.log1p(torch.maximum(ts_i, ts_j)) / 2.5,
            torch.log1p(torch.minimum(os_i, os_j)) / 2.5,
            torch.log1p(torch.maximum(os_i, os_j)) / 2.5,
            torch.minimum(tf_i, tf_j).clamp(0.0, 4.0) / 4.0,
            torch.maximum(tf_i, tf_j).clamp(0.0, 4.0) / 4.0,
        ],
        dim=-1,
    )

    # Window-local visual-pen dashiness (5D per pen -> 10D symmetric edge feature; 0 PDF layers!)
    gap_deg_same = torch.zeros(BN, device=dev, dtype=torch.float32)
    is_gap_same = (((gk & 2) > 0) & same_l1).float()
    gap_deg_same.index_add_(0, gi, is_gap_same)
    gap_deg_same.index_add_(0, gj, is_gap_same)

    ind5 = torch.stack(
        [
            ((ep_touch_same[:, 0] < 0.5) & (ep_touch_same[:, 1] < 0.5) & (~is_closed)).float(),
            (gap_deg_same > 0.5).float(),
            ((ep_ortho_same[:, 0] > 0.5) | (ep_ortho_same[:, 1] > 0.5)).float(),
            (L <= 12.0).float(),
            (torch.log1p(L) / 6.0).clamp(0.0, 1.5),
        ],
        dim=-1,
    ) * mf[:, None]

    b_node = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, N).reshape(BN)
    n_pens = 128
    s_key = b_node * n_pens + sid.reshape(BN).clamp(0, n_pens - 1)
    pen_cnt = torch.zeros(B * n_pens, device=dev, dtype=torch.float32).index_add_(0, s_key, mf).clamp(min=1.0)
    pen_sum = torch.zeros((B * n_pens, 5), device=dev, dtype=torch.float32).index_add_(0, s_key, ind5)
    pen5 = (pen_sum / pen_cnt[:, None])[s_key]  # (BN, 5)

    pi, pj = pen5[gi], pen5[gj]
    pen_dash10 = torch.cat([0.5 * (pi + pj), (pi - pj).abs()], dim=-1)
    return ep_topo6, pen_dash10


@torch.no_grad()
def _gap_ray_barrier_v64(
    b: dict,
    poly: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    seg_valid: torch.Tensor,
    gi: torch.Tensor,
    gj: torch.Tensor,
    qa: torch.Tensor,
    qb: torch.Tensor,
    gap: torch.Tensor,
    p_s: torch.Tensor,
    q_s: torch.Tensor | None = None,
    *,
    gk: torch.Tensor | None = None,
    min_gap: float = 1.5,
    max_gap: float = 45.0,
    ray_chunk: int = 256,
    pair_chunk: int = 32768,
) -> torch.Tensor:
    """Exact vector gap-ray barrier detector `ray_bar4 (E, 4)` (0 params, 0 PDF layers, 100% GPU).

    For every non-touching gap edge (`(gk & 2) > 0` and `(gk & (1 | 4 | 16)) == 0`, with `min_gap < gap <= max_gap`),
    finds all valid strokes in the same window (excluding `i, j`) whose exact full-span polyline crosses the interior
    `t in (0.04, 0.96)` of the gap ray `(qa -> qb)`, counting each crossing stroke at most once. Touching `TEE` /
    `CONTACT` / `EP` edges and `FACING` edges receive `0` (preventing bogus `500+ pt` chord crossings on long T-pipes
    and cutting dense-page ray count by `100x-600x`). Strictly invariant under `(i<->j)` swap, path reversal, & `D_4`.

    Outputs `[log1p(n_cross_any)/3, log1p(n_cross_diff_l1)/3, fg_cross_sum/4, diff_cls_cross_sum/4]`.
    """
    B, N = b["mask0"].shape
    BN = B * N
    E = gi.numel()
    dev = b["x"].device
    out = torch.zeros((E, 4), device=dev, dtype=torch.float32)
    if E == 0 or BN == 0:
        return out

    is_gap_ray = (gap > float(min_gap)) & (gap <= float(max_gap))
    if gk is not None:
        is_gap_ray = is_gap_ray & ((gk & 2) > 0) & ((gk & (1 | 4 | 16)) == 0)
    g_idx = torch.nonzero(is_gap_ray, as_tuple=False).flatten()
    if g_idx.numel() == 0:
        return out

    mask_f = (b["mask0"] > 0).reshape(BN)
    xf = b["x"].reshape(BN, -1).float()
    hs = xf[:, HAS_STROKE] > 0.5
    hf = xf[:, HAS_FILL] > 0.5
    rgb = torch.where(hs[:, None], xf[:, STROKE], xf[:, FILL])
    lw = xf[:, LOG_WIDTH]
    pf = p_s.detach().float()
    qf = q_s.detach().float() if q_s is not None else None

    b_idx_g = torch.div(gi[g_idx], max(N, 1), rounding_mode="floor")
    s_ids = torch.arange(N, device=dev, dtype=torch.long)

    n_any = torch.zeros(E, device=dev, dtype=torch.float32)
    n_diff_pen = torch.zeros(E, device=dev, dtype=torch.float32)
    fg_sum = torch.zeros(E, device=dev, dtype=torch.float32)
    diff_cls_sum = torch.zeros(E, device=dev, dtype=torch.float32)

    for bi in range(B):
        sel_b = g_idx[b_idx_g == bi]
        if sel_b.numel() == 0:
            continue
        base = bi * N
        m_tok = mask_f[base : base + N]
        if not bool(m_tok.any()):
            continue

        poly_b = poly[base : base + N]  # (N, P, 2)
        sa_b = sa[base : base + N]
        sb_b = sb[base : base + N]
        sv_b = seg_valid[base : base + N]
        s_xmin = poly_b[..., 0].amin(dim=-1)
        s_xmax = poly_b[..., 0].amax(dim=-1)
        s_ymin = poly_b[..., 1].amin(dim=-1)
        s_ymax = poly_b[..., 1].amax(dim=-1)

        E_b = int(sel_b.numel())
        for r0 in range(0, E_b, ray_chunk):
            r1 = min(r0 + ray_chunk, E_b)
            e_sub = sel_b[r0:r1]
            qa_c = qa[e_sub]  # (R, 2)
            qb_c = qb[e_sub]
            li_c = gi[e_sub] - base
            lj_c = gj[e_sub] - base

            rx_min = torch.minimum(qa_c[:, 0], qb_c[:, 0]) - 1e-3
            rx_max = torch.maximum(qa_c[:, 0], qb_c[:, 0]) + 1e-3
            ry_min = torch.minimum(qa_c[:, 1], qb_c[:, 1]) - 1e-3
            ry_max = torch.maximum(qa_c[:, 1], qb_c[:, 1]) + 1e-3

            ov = (
                m_tok[None, :]
                & (rx_min[:, None] <= s_xmax[None, :])
                & (rx_max[:, None] >= s_xmin[None, :])
                & (ry_min[:, None] <= s_ymax[None, :])
                & (ry_max[:, None] >= s_ymin[None, :])
                & (s_ids[None, :] != li_c[:, None])
                & (s_ids[None, :] != lj_c[:, None])
            )
            cr, cs = torch.nonzero(ov, as_tuple=True)
            M_pairs = int(cr.numel())
            if M_pairs == 0:
                continue

            for p0 in range(0, M_pairs, pair_chunk):
                p1 = min(p0 + pair_chunk, M_pairs)
                pr = cr[p0:p1]
                ps = cs[p0:p1]

                p_ray = qa_c[pr]  # (M, 2)
                rv = qb_c[pr] - p_ray  # (M, 2)
                r_len = rv.norm(dim=-1)  # (M,)

                q0 = sa_b[ps]  # (M, P, 2)
                sv = sb_b[ps] - q0  # (M, P, 2)
                s_len = sv.norm(dim=-1)  # (M, P)
                valid_seg = sv_b[ps]

                rxs = rv[:, None, 0] * sv[..., 1] - rv[:, None, 1] * sv[..., 0]
                qmp = q0 - p_ray[:, None, :]
                t_num = qmp[..., 0] * sv[..., 1] - qmp[..., 1] * sv[..., 0]
                u_num = qmp[..., 0] * rv[:, None, 1] - qmp[..., 1] * rv[:, None, 0]

                non_par = rxs.abs() > (1e-4 * r_len[:, None] * s_len).clamp(min=1e-8)
                denom = torch.where(non_par, rxs, torch.ones_like(rxs))
                t = t_num / denom
                u = u_num / denom
                hit_pair = (
                    valid_seg
                    & non_par
                    & (t > 0.04)
                    & (t < 0.96)
                    & (u >= -1e-4)
                    & (u <= 1.0 + 1e-4)
                ).any(dim=-1)
                if not bool(hit_pair.any()):
                    continue

                he = e_sub[pr[hit_pair]]
                hs_g = base + ps[hit_pair]
                hi_g = gi[he]
                hj_g = gj[he]

                ones = torch.ones(he.numel(), device=dev, dtype=torch.float32)
                n_any.index_add_(0, he, ones)

                same_si = (
                    (hs[hs_g] == hs[hi_g])
                    & (hf[hs_g] == hf[hi_g])
                    & ((lw[hs_g] - lw[hi_g]).abs() <= 0.15)
                    & ((rgb[hs_g] - rgb[hi_g]).abs().amax(dim=-1) <= 0.08)
                )
                same_sj = (
                    (hs[hs_g] == hs[hj_g])
                    & (hf[hs_g] == hf[hj_g])
                    & ((lw[hs_g] - lw[hj_g]).abs() <= 0.15)
                    & ((rgb[hs_g] - rgb[hj_g]).abs().amax(dim=-1) <= 0.08)
                )
                n_diff_pen.index_add_(0, he, (~(same_si & same_sj)).float())

                ps_hit = pf[hs_g]
                fg_sum.index_add_(0, he, ps_hit)
                if qf is not None:
                    q_edge = 0.5 * (qf[hi_g] + qf[hj_g])
                    disagree = (1.0 - (q_edge * qf[hs_g]).sum(dim=-1)).clamp(0.0, 1.0)
                    diff_cls_sum.index_add_(0, he, ps_hit * disagree)

    out[:, 0] = torch.log1p(n_any) / 3.0
    out[:, 1] = torch.log1p(n_diff_pen) / 3.0
    out[:, 2] = fg_sum.clamp(0.0, 4.0) / 4.0
    out[:, 3] = diff_cls_sum.clamp(0.0, 4.0) / 4.0
    return out


# ---------------------------------------------------------------------------
# 2. UnifiedObjectRefinerV64 (+6,631 zero-init params over v63)
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV64(UnifiedObjectRefinerV63):
    """OpenStroke64-Line Stage-3 refiner (+6,631 params over v63; bit-exact Step-0 parity `< 1e-5` from `E184`).

    Adds a strictly symmetric, zero-initialized barrier- & topology-aware residual edge refiner (`edge_v64_mlp`)
    receiving:
      - `gap_ray_f (16D)`: `K=5` symmetric LoIAlign gap-ray projection on `/2` `cad_hi` (`gap_ray_proj`),
      - `ep_topo6 (6D)`: gap-facing endpoint touch / `90°`-corner / FG-neighbor topology,
      - `ray_bar4 (4D)`: exact vector gap-ray crossing barrier (any stroke, diff-pen, FG pipe, diff-class pipe),
      - `pen_dash10 (10D)`: window-local visual-pen dashiness (`live_visual_style_ids`, 0 PDF layers),
      - `cls_edge4 (4D)`: fixed-width class-probability agreement (multi-class FIRE; zeros on binary PLUMBING so
        `gap_ray_proj` & `edge_v64_mlp` transfer bit-for-bit from FIRE -> PLUMBING!),
      - `gap_flag3 (3D)`: `[log1p(gap)/4, (gap > 5.0), same_l1]`, and
      - `e_hid (32D)`: inherited v62/v63 trunk-aware edge representation.
    """

    def __init__(
        self,
        dim: int = 64,
        emb_dim: int = 16,
        edge_h_dim: int = 32,
        hi_dim: int = 32,
        gap_proj_dim: int = 16,
        e_state_dim: int = 32,
        e_state_proj_dim: int = 16,
        edge_ctx_dim: int = 32,
        obj_ctx_dim: int = 16,
        sv_iters: int = 16,
        obj_mask_p: float = 0.30,
        max_pull_cc: int = 2048,
        stroke_classes: int = 1,
        dash_bridge: bool = True,
        gap_ray_proj_dim: int = 16,
    ):
        super().__init__(
            dim=dim,
            emb_dim=emb_dim,
            edge_h_dim=edge_h_dim,
            hi_dim=hi_dim,
            gap_proj_dim=gap_proj_dim,
            e_state_dim=e_state_dim,
            e_state_proj_dim=e_state_proj_dim,
            edge_ctx_dim=edge_ctx_dim,
            obj_ctx_dim=obj_ctx_dim,
            sv_iters=sv_iters,
            obj_mask_p=obj_mask_p,
            max_pull_cc=max_pull_cc,
            stroke_classes=stroke_classes,
            dash_bridge=dash_bridge,
        )
        self.gap_ray_proj_dim = int(gap_ray_proj_dim)
        # Symmetric K=5 LoIAlign ray projection: [f_inner, f_outer, f_max] (3 * hi_dim = 96 -> 16; +1,552 params)
        self.gap_ray_proj = nn.Linear(3 * int(hi_dim), self.gap_ray_proj_dim)
        # Zero-init residual edge refiner:
        # [gap_ray_f(16), ep_topo6(6), ray_bar4(4), pen_dash10(10), cls_edge4(4), gap_flag3(3), e_hid(32)] = 75D
        v64_in_dim = self.gap_ray_proj_dim + 6 + 4 + 10 + 4 + 3 + int(edge_ctx_dim)
        self.edge_v64_mlp = nn.Sequential(
            nn.LayerNorm(v64_in_dim),
            nn.Linear(v64_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.gap_ray_proj.apply(_init_weights)
        self.edge_v64_mlp.apply(_init_weights)
        _zero_linear(self.edge_v64_mlp[-1])

    def forward(
        self,
        h: torch.Tensor,
        z_stroke: torch.Tensor,
        b: dict,
        links,
        ep_meta: dict[str, torch.Tensor] | None,
        *,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        stroke_classes: int = 1,
        v62_ctx: dict | None = None,
        z_stage1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        B, N, C = h.shape
        BN = B * N
        dev = h.device
        if BN == 0:
            return z_stroke, {}

        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()

        is_mc = stroke_classes > 1 and z_stroke.ndim == 3 and z_stroke.shape[-1] > 1
        if is_mc:
            zsf = z_stroke.float()
            lse_fg = torch.logsumexp(zsf[..., 1:], dim=-1)
            b_s = (lse_fg - zsf[..., 0]).reshape(BN)
            u_s = (zsf[..., 1:] - lse_fg[..., None]).reshape(BN, -1)
            q_s = torch.softmax(u_s.detach(), dim=-1)
            if z_stage1 is not None and z_stage1.shape == z_stroke.shape:
                zs1f = z_stage1.float()
                lse1 = torch.logsumexp(zs1f[..., 1:], dim=-1)
                b_s1 = (lse1 - zs1f[..., 0]).reshape(BN)
                u_s1 = (zs1f[..., 1:] - lse1[..., None]).reshape(BN, -1)
            else:
                b_s1, u_s1 = b_s, u_s
            q_s1 = torch.softmax(u_s1.detach(), dim=-1)
        else:
            b_s = z_stroke.float().reshape(BN)
            b_s1 = z_stage1.float().reshape(BN) if (z_stage1 is not None and z_stage1.shape == z_stroke.shape) else b_s
            u_s = u_s1 = q_s = q_s1 = None

        p_s = torch.sigmoid(b_s.detach()) * mf
        p_s1 = torch.sigmoid(b_s1.detach()) * mf
        p_seed = torch.maximum(p_s, p_s1)

        hn = self.h_norm(h).reshape(BN, C)
        w_dt = self.edge_h.weight.dtype
        h_e = self.edge_h(hn.to(w_dt))
        emb = F.normalize(self.emb_proj(hn.to(w_dt)).float(), dim=-1, eps=1e-6)

        if links is not None and len(links[0]) > 0:
            i0, j0, k0 = links
            e_keep = ((k0 & 31) > 0) & mask_f[i0] & mask_f[j0]
            gi, gj, gk = i0[e_keep], j0[e_keep], k0[e_keep]
        else:
            k0 = torch.zeros(0, device=dev, dtype=torch.long)
            e_keep = torch.zeros(0, device=dev, dtype=torch.bool)
            gi = gj = gk = torch.zeros(0, device=dev, dtype=torch.long)

        with torch.no_grad():
            sid = v62_ctx.get("sid") if isinstance(v62_ctx, dict) else None
            if sid is None or sid.shape != (B, N):
                sid, _ = live_visual_style_ids(b["x"], b["length"], b["mask0"], max_styles=128)

        # GPU same-visual-style collinear long-dash bridge (<= 42 pt; covers 99.84% of PLUMBING dash gaps!)
        n_extra = 0
        if self.dash_bridge and BN >= 2:
            with torch.no_grad():
                ba, bb = gpu_same_style_dash_links(b, sid, max_gap=42.0, k_win=16)
                if ba.numel() > 0:
                    if gi.numel() > 0:
                        exist_k = torch.minimum(gi, gj) * BN + torch.maximum(gi, gj)
                        new_k = ba * BN + bb
                        is_new = ~torch.isin(new_k, exist_k)
                        ba, bb = ba[is_new], bb[is_new]
                    if ba.numel() > 0:
                        n_extra = int(ba.numel())
                        gi = torch.cat([gi, ba], dim=0)
                        gj = torch.cat([gj, bb], dim=0)
                        gk = torch.cat([gk, torch.full((n_extra,), 2, device=dev, dtype=gk.dtype)], dim=0)

        # Stage 1: v63 trunk-aware edge encoding + v64 barrier/topology/ray/class residual refiner
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            with torch.no_grad():
                ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
                ep0 = ep0.reshape(BN, 2).float()
                ep1 = ep1.reshape(BN, 2).float()
                qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0, ep1, gi, gj)
                poly, sa, sb, seg_valid, is_closed = _build_full_polylines_v64(b, ep0, ep1)
                is_gap_ray = ((gk & 2) > 0) & ((gk & (1 | 4 | 16)) == 0) & (gap > 1.5) & (gap <= 45.0)
                is_long_gap = is_gap_ray & (gap > 5.0)

            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw, ray_raw = _sample_gap_ray_v64(hi_info, qa, qb, mid_ij, b_idx, self.hi_dim, gap_ray_mask=is_gap_ray)
            gap_f = self.gap_img_proj(gap_raw.to(w_dt)).float()
            gap_ray_f = self.gap_ray_proj(ray_raw.to(w_dt)).float()

            r_ext_e, r_gl1_e, aff1_e, es_e = self._align_trunk_edge_feats(
                e_keep, k0, v62_ctx, dev, n_edges=gi.numel() - n_extra
            )
            if n_extra > 0:
                r_ext_e = F.pad(r_ext_e, (0, 0, 0, n_extra))
                r_gl1_e = F.pad(r_gl1_e, (0, 0, 0, n_extra))
                aff1_e = F.pad(aff1_e, (0, 0, 0, n_extra))
                es_e = F.pad(es_e, (0, 0, 0, n_extra))
            es_f = self.e_state_proj(es_e.to(w_dt)).float()

            deg = torch.zeros(BN, device=dev, dtype=torch.float32)
            ones_e = torch.ones(gi.numel(), device=dev, dtype=torch.float32)
            deg.index_add_(0, gi, ones_e)
            deg.index_add_(0, gj, ones_e)
            di, dj = deg[gi], deg[gj]
            deg2 = torch.stack(
                [torch.log1p(torch.minimum(di, dj)) / 3.0, torch.log1p(torch.maximum(di, dj)) / 3.0], dim=-1
            )

            ui, uj = h_e[gi].float(), h_e[gj].float()
            cos_ij = (emb[gi] * emb[gj]).sum(dim=-1, keepdim=True)
            flags5 = torch.stack(
                [
                    same_l1.float(),
                    ((gk & 1) > 0).float(),
                    ((gk & 2) > 0).float(),
                    ((gk & 4) > 0).float(),
                    ((gk & 16) > 0).float(),
                ],
                dim=-1,
            )
            e_in = torch.cat(
                [0.5 * (ui + uj), (ui - uj).abs(), cos_ij, flags5, geo10, gap_f, r_ext_e, r_gl1_e, deg2, aff1_e, es_f],
                dim=-1,
            )
            e_hid = norm_first(self.edge_enc, e_in.to(w_dt)).float()

            node_sum = torch.zeros((BN, self.edge_ctx_dim), device=dev, dtype=torch.float32)
            node_sum.index_add_(0, gi, e_hid)
            node_sum.index_add_(0, gj, e_hid)
            nbr_i = ((node_sum[gi] - e_hid) / (di - 1.0).clamp(min=1.0)[:, None]) * (di > 1.5).float()[:, None]
            nbr_j = ((node_sum[gj] - e_hid) / (dj - 1.0).clamp(min=1.0)[:, None]) * (dj > 1.5).float()[:, None]
            ctx_in = torch.cat([e_hid, 0.5 * (nbr_i + nbr_j), (nbr_i - nbr_j).abs()], dim=-1)

            same_obj_v63 = norm_first(self.edge_mlp, ctx_in.to(w_dt)).float().squeeze(-1)

            # v64 barrier + endpoint topology + visual-pen dashiness + class agreement residual
            ep_topo6, pen_dash10 = _endpoint_and_pen_dash_v64(
                b, ep0, ep1, poly, sa, sb, seg_valid, is_closed,
                gi, gj, gk, same_l1, p_s, w_i0, w_i1, w_j0, w_j1, sid,
            )
            ray_bar4 = _gap_ray_barrier_v64(
                b, poly, sa, sb, seg_valid, gi, gj, qa, qb, gap, p_s, q_s=q_s, gk=gk,
            )
            if q_s is not None:
                qi, qj = q_s[gi], q_s[gj]
                q1i = q_s1[gi] if q_s1 is not None else qi
                q1j = q_s1[gj] if q_s1 is not None else qj
                cls_edge4 = torch.stack(
                    [
                        (qi * qj).sum(dim=-1),
                        0.5 * (qi - qj).abs().sum(dim=-1),
                        (q1i * q1j).sum(dim=-1),
                        torch.minimum(qi.amax(dim=-1), qj.amax(dim=-1)),
                    ],
                    dim=-1,
                )
            else:
                cls_edge4 = torch.zeros((gi.numel(), 4), device=dev, dtype=torch.float32)

            gap_flag3 = torch.stack(
                [torch.log1p(gap) / 4.0, is_long_gap.float(), same_l1.float()],
                dim=-1,
            )
            v64_in = torch.cat(
                [gap_ray_f, ep_topo6, ray_bar4, pen_dash10, cls_edge4, gap_flag3, e_hid],
                dim=-1,
            )
            delta_edge = self.edge_v64_mlp(v64_in.to(w_dt)).float().squeeze(-1)
            same_obj_logit = same_obj_v63 + delta_edge
            same_p = torch.sigmoid(same_obj_logit.detach())
        else:
            same_l1 = torch.zeros(0, device=dev, dtype=torch.bool)
            gap = torch.zeros(0, device=dev, dtype=torch.float32)
            is_long_gap = torch.zeros(0, device=dev, dtype=torch.bool)
            same_obj_logit = torch.zeros(0, device=dev, dtype=torch.float32)
            same_p = same_obj_logit

        # Stage 2: Stage-1-anchored candidate entry + wide multi-hop same_l1 CC pull-in (inherited from v63)
        with torch.no_grad():
            in_cand = ((p_s >= 0.08) | (p_s1 >= 0.50)) & mask_f
            if gi.numel() > 0:
                cc_e = same_l1 & (same_p >= 0.65)
                if bool(cc_e.any()):
                    pull_root = shiloach_vishkin_cc(BN, gi[cc_e], gj[cc_e], iters=self.sv_iters)
                    comp_max_p = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                        0, pull_root, p_seed, reduce="amax", include_self=True
                    )
                    comp_cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, pull_root, mf)
                    pull_mh = (
                        (comp_max_p[pull_root] >= 0.35)
                        & (comp_cnt[pull_root] >= 1.5)
                        & (comp_cnt[pull_root] <= float(self.max_pull_cc) + 0.5)
                    )
                    in_cand = (in_cand | pull_mh) & mask_f

                strong_1h = (same_p >= 0.85) & ((gk & 15) > 0)
                pull_i = gi[strong_1h & (p_seed[gj] >= 0.35)]
                pull_j = gj[strong_1h & (p_seed[gi] >= 0.35)]
                if pull_i.numel() > 0 or pull_j.numel() > 0:
                    pull1 = torch.zeros(BN, device=dev, dtype=torch.bool)
                    if pull_i.numel() > 0:
                        pull1[pull_i] = True
                    if pull_j.numel() > 0:
                        pull1[pull_j] = True
                    in_cand = (in_cand | pull1) & mask_f

                g_on = (same_p >= 0.50) & in_cand[gi] & in_cand[gj]
                obj_root = shiloach_vishkin_cc(BN, gi[g_on], gj[g_on], iters=self.sv_iters)
            else:
                obj_root = torch.arange(BN, device=dev, dtype=torch.long)

        # Stage 3 & 4: Score candidate objects (+ object class consensus) & broadcast cleanly onto CLEAN logits
        z_obj_slot, obj_ctx_slot, z_cls_slot, cnt_slot, int_same_slot, ext_fg_slot, active_roots = self.score_clusters_v63(
            h_e, b, obj_root, in_cand, p_s, gi, gj, gk, same_p, q_s=q_s, q_s1=q_s1
        )
        delta_obj = self._broadcast_delta_v63(
            b_s, b_s1, z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, ext_fg_slot, obj_root, in_cand
        )

        if is_mc:
            b_fin = (b_s + delta_obj).reshape(B, N)
            if self.bc_cls_mlp is not None and z_cls_slot is not None and u_s is not None and u_s1 is not None:
                delta_cls = self._broadcast_cls_delta(
                    u_s, u_s1, z_cls_slot, z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, obj_root, in_cand
                )
                u_fin = u_s + delta_cls
                u_fin = (u_fin - torch.logsumexp(u_fin, dim=-1, keepdim=True)).reshape(B, N, -1)
            else:
                u_fin = u_s.reshape(B, N, -1)
            z_bg = z_stroke.float()[..., :1]
            z_fg = z_bg + b_fin[..., None] + u_fin
            z_final = torch.where(mask[..., None], torch.cat([z_bg, z_fg], dim=-1), z_stroke.float()).to(z_stroke.dtype)
        else:
            z_final = torch.where(mask, (b_s + delta_obj).reshape(B, N), z_stroke.float()).to(z_stroke.dtype)

        obj_state = {
            "h_e": h_e,
            "emb": emb,
            "b_s": b_s,
            "b_s1": b_s1,
            "u_s": u_s,
            "u_s1": u_s1,
            "q_s": q_s,
            "q_s1": q_s1,
            "gi": gi,
            "gj": gj,
            "gk": gk,
            "same_l1": same_l1,
            "gap": gap.detach(),
            "is_long_gap": is_long_gap.detach(),
            "edge_logit": same_obj_logit,
            "same_p": same_p,
            "p_s": p_s,
            "in_cand": in_cand,
            "obj_root": obj_root,
            "z_obj_slot": z_obj_slot,
            "z_cls_slot": z_cls_slot,
            "active_roots": active_roots,
            "n_bridged": n_extra,
        }
        return z_final, obj_state


# ---------------------------------------------------------------------------
# 3. Separated Long-Gap Hard-Negative Object-Centric Loss (`object_centric_loss_v64`)
# ---------------------------------------------------------------------------


def _edge_regime_loss_v64(
    gl: torch.Tensor,
    is_pos: torch.Tensor,
    is_diff_same: torch.Tensor,
    is_diff_cross: torch.Tensor,
    is_bg_neg: torch.Tensor,
    zero_t: torch.Tensor,
    *,
    diff_w: float = 0.65,
    same_diff_w: float = 0.70,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced pos vs (diff_obj_same, diff_obj_cross, bg_neg) edge BCE for one geometric gap regime."""
    if gl.numel() == 0:
        return zero_t, torch.tensor(False, device=gl.device)
    per = F.binary_cross_entropy_with_logits(gl.float(), is_pos.float(), reduction="none")
    np_ = is_pos.float().sum()
    nds = is_diff_same.float().sum()
    ndc = is_diff_cross.float().sum()
    nb_ = is_bg_neg.float().sum()

    lp = (per * is_pos.float()).sum() / np_.clamp(min=1.0)
    lds = (per * is_diff_same.float()).sum() / nds.clamp(min=1.0)
    ldc = (per * is_diff_cross.float()).sum() / ndc.clamp(min=1.0)
    has_ds, has_dc = nds > 0.5, ndc > 0.5
    ld = torch.where(has_ds & has_dc, same_diff_w * lds + (1.0 - same_diff_w) * ldc, torch.where(has_ds, lds, ldc))
    lb = (per * is_bg_neg.float()).sum() / nb_.clamp(min=1.0)
    has_d = has_ds | has_dc
    has_b = nb_ > 0.5
    l_neg = torch.where(has_d & has_b, diff_w * ld + (1.0 - diff_w) * lb, torch.where(has_d, ld, lb))
    has_p = np_ > 0.5
    has_n = has_d | has_b
    loss = torch.where(
        has_p & has_n,
        0.5 * lp + 0.5 * l_neg,
        torch.where(has_p, lp, torch.where(has_n, l_neg, zero_t)),
    )
    return loss, (has_p | has_n)


def object_centric_loss_v64(
    refiner: UnifiedObjectRefinerV64,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.50,
    obj_w: float = 0.40,
    emb_w: float = 0.10,
    obj_cls_w: float = 0.30,
    denoise_w: float = 0.25,
    long_gap_thr: float = 5.0,
    long_gap_share: float = 0.35,
) -> torch.Tensor:
    """Unified loss for OpenStroke64-Line (100% dataset `oinst` via `resolve_gt_instances_v61`, 0 6cls, 0 syncs).

    Upgrades ``object_centric_loss_v63`` by explicitly decoupling edge supervision into two geometric regimes:
      - **Near / Touching (`gap <= 5.0 pt`, weight `0.65`)**: balanced same-obj vs touching diff-obj (`main<->branch`
        T-junctions, adjacent pipes) vs BG negatives (`65%` diff-obj / `35%` BG).
      - **Long-Gap (`gap > 5.0 pt`, weight `0.35`)**: dedicated balanced supervision on `(5..42] pt` collinear gaps
        putting **`75%`** of negative weight on diff-object FG<->FG gaps (cross-apartment branch bridges!) while
        equally rewarding true long-dash links (`is_pos_g`, e.g. PLUMBING & dashed FIRE mains). Eliminates gradient
        dilution where rare long-gap FPs were previously drowned by 30x more touching edges.
    """
    if not obj_state or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)

    B, N = b["mask0"].shape
    BN = B * N
    dev = b["x"].device
    gi = obj_state["gi"]
    gj = obj_state["gj"]
    gk = obj_state["gk"]
    same_l1 = obj_state["same_l1"]
    edge_logit = obj_state["edge_logit"]
    gap = obj_state.get("gap")
    if gap is None:
        gap = torch.zeros_like(edge_logit)
    is_long_gap = obj_state.get("is_long_gap")
    if is_long_gap is None:
        is_long_gap = ((gk & 2) > 0) & ((gk & (1 | 4 | 16)) == 0) & (gap > float(long_gap_thr))
    emb = obj_state["emb"]
    h_e = obj_state["h_e"]
    p_s = obj_state["p_s"]
    q_s = obj_state.get("q_s")
    q_s1 = obj_state.get("q_s1")
    in_cand = obj_state["in_cand"]
    obj_root = obj_state["obj_root"]
    z_obj_slot = obj_state["z_obj_slot"]
    active_roots = obj_state["active_roots"]
    same_p = obj_state["same_p"]

    mask_f = (b["mask0"] > 0).reshape(BN)
    lw_ok = (b["lw"].reshape(BN) > 0) if "lw" in b else torch.ones_like(mask_f)
    y_cls_raw = b["label"].reshape(BN).long()
    y_fg = (y_cls_raw > 0) & mask_f & lw_ok
    gt_inst, gt_valid = resolve_gt_instances_v61(b, gi, gj, gk, same_l1)

    zero_t = (edge_logit.sum() + emb.sum() + z_obj_slot.sum()) * 0.0
    if obj_state.get("z_cls_slot") is not None:
        zero_t = zero_t + obj_state["z_cls_slot"].sum() * 0.0

    # --- 1. Separated Near (<= 5 pt) + Long-Gap (> 5 pt) same_obj Edge Loss + Contrastive Embedding Loss ---
    l_edge = zero_t
    l_emb = zero_t
    if gi.numel() > 0:
        yi, yj = y_fg[gi], y_fg[gj]
        ok_e = lw_ok[gi] & lw_ok[gj]
        hard_bg = (~yi) & (~yj) & ((p_s[gi] >= 0.35) | (p_s[gj] >= 0.35))
        active_e = ok_e & (yi | yj | hard_bg)
        if bool(active_e.any()):
            gl = edge_logit[active_e].float()
            ai, aj = gi[active_e], gj[active_e]
            sl_a = same_l1[active_e]
            gap_a = gap[active_e]
            both_gt = gt_valid[ai] & gt_valid[aj]
            is_pos = both_gt & (gt_inst[ai] == gt_inst[aj])
            is_diff_fg = both_gt & (gt_inst[ai] != gt_inst[aj])
            is_diff_same = is_diff_fg & sl_a
            is_diff_cross = is_diff_fg & (~sl_a)
            is_bg_neg = ~both_gt

            m_gap = is_long_gap[active_e]
            m_near = ~m_gap
            l_near, has_near = _edge_regime_loss_v64(
                gl[m_near], is_pos[m_near], is_diff_same[m_near], is_diff_cross[m_near], is_bg_neg[m_near],
                zero_t, diff_w=0.65, same_diff_w=0.70,
            )
            l_gap, has_gap = _edge_regime_loss_v64(
                gl[m_gap], is_pos[m_gap], is_diff_same[m_gap], is_diff_cross[m_gap], is_bg_neg[m_gap],
                zero_t, diff_w=0.75, same_diff_w=0.80,
            )
            g_w = float(long_gap_share)
            l_edge = torch.where(
                has_near & has_gap,
                (1.0 - g_w) * l_near + g_w * l_gap,
                torch.where(has_near, l_near, torch.where(has_gap, l_gap, zero_t)),
            )

            cos_e = (emb[ai] * emb[aj]).sum(dim=-1)
            np_ = is_pos.float().sum()
            has_p = np_ > 0.5
            emb_pos = ((1.0 - cos_e) * is_pos.float()).sum() / np_.clamp(min=1.0)
            neg_m = (is_diff_fg | is_bg_neg).float()
            nn_ = neg_m.sum()
            emb_neg = ((F.relu(cos_e - 0.10) ** 2) * neg_m).sum() / nn_.clamp(min=1.0)
            l_emb = torch.where(has_p & (nn_ > 0.5), 0.5 * emb_pos + 0.5 * emb_neg, torch.where(has_p, emb_pos, emb_neg))

    # --- 2. Binary Objectness Loss + Object-Level Class Consensus Loss (inherited from v63) ---
    l_gt_obj = zero_t
    l_obj_cls = zero_t
    has_gt_obj = torch.tensor(False, device=dev)
    pure_gt_tok = torch.zeros(BN, device=dev, dtype=torch.bool)
    gt_unique = None   # (u_gt, gt_inv) reused by the objectness IoU below (same gt_inst / gt_valid)
    if bool(gt_valid.any()):
        u_gt, gt_inv = torch.unique(gt_inst[gt_valid], return_inverse=True)
        gt_unique = (u_gt, gt_inv)
        n_gt = len(u_gt)
        gt_root_full = torch.zeros(BN, device=dev, dtype=torch.long)
        gt_idx = torch.nonzero(gt_valid, as_tuple=False).flatten()
        gt_rep = torch.full((n_gt,), BN, device=dev, dtype=torch.long).scatter_reduce(
            0, gt_inv, gt_idx, reduce="amin", include_self=True
        )
        gt_root_full[gt_valid] = gt_rep[gt_inv]
        z_gt_slot, _, z_gt_cls_slot, _, _, _, gt_ar = refiner.score_clusters_v63(
            h_e, b, gt_root_full, gt_valid, p_s, gi, gj, gk, same_p, q_s=q_s, q_s1=q_s1
        )
        if gt_ar.numel() > 0:
            l_gt_obj = F.binary_cross_entropy_with_logits(z_gt_slot[gt_ar], torch.ones(len(gt_ar), device=dev))
            has_gt_obj = torch.tensor(True, device=dev)

        if refiner.obj_cls_head is not None and z_gt_cls_slot is not None:
            y_gt_v = y_cls_raw[gt_valid]
            c_min = torch.full((n_gt,), 10**6, device=dev, dtype=torch.long).scatter_reduce(
                0, gt_inv, y_gt_v, reduce="amin", include_self=True
            )
            c_max = torch.full((n_gt,), -1, device=dev, dtype=torch.long).scatter_reduce(
                0, gt_inv, y_gt_v, reduce="amax", include_self=True
            )
            is_pure_g = (c_min == c_max) & (c_min >= 1) & (c_min <= refiner.k_fg)
            pure_gt_tok[gt_valid] = is_pure_g[gt_inv]
            if bool(is_pure_g.any()):
                pure_reps = gt_rep[is_pure_g]
                pure_tgt = (c_min[is_pure_g] - 1).clamp(0, refiner.k_fg - 1)
                l_obj_cls = _balanced_class_ce(z_gt_cls_slot[pure_reps], pure_tgt, refiner.k_fg)

    l_pr_obj = zero_t
    has_pr_obj = torch.tensor(False, device=dev)
    if active_roots.numel() > 0:
        L = b["length"].reshape(BN).float().clamp(min=1e-3)
        pr_len = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, L * in_cand.float())
        best_iou = torch.zeros(BN, device=dev, dtype=torch.float32)

        both_cand_gt = in_cand & gt_valid
        if bool(both_cand_gt.any()):
            u_g, g_inv = gt_unique if gt_unique is not None else torch.unique(gt_inst[gt_valid], return_inverse=True)
            n_g = len(u_g)
            gt_len = torch.zeros(n_g, device=dev, dtype=torch.float32).index_add_(0, g_inv, L[gt_valid])
            g_id_full = torch.full((BN,), -1, device=dev, dtype=torch.long)
            g_id_full[gt_valid] = g_inv

            r_b = obj_root[both_cand_gt]
            g_b = g_id_full[both_cand_gt]
            L_b = L[both_cand_gt]
            pair_k = r_b * n_g + g_b
            u_pk, pk_inv = torch.unique(pair_k, return_inverse=True)
            inter = torch.zeros(len(u_pk), device=dev, dtype=torch.float32).index_add_(0, pk_inv, L_b)
            pr_r = torch.div(u_pk, n_g, rounding_mode="floor")
            gt_g = u_pk - pr_r * n_g
            union = (pr_len[pr_r] + gt_len[gt_g] - inter).clamp(min=1e-6)
            ious = inter / union
            best_iou.scatter_reduce_(0, pr_r, ious, reduce="amax", include_self=True)

        ign_fg = (y_cls_raw > 0) & mask_f & (~lw_ok) & in_cand
        ign_len = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, L * ign_fg.float())
        not_ign = ign_len[active_roots] < 0.35 * pr_len[active_roots].clamp(min=1e-6)

        bi_ar = best_iou[active_roots]
        is_pos_o = (bi_ar >= 0.50) & not_ign
        is_neg_o = (bi_ar < 0.30) & not_ign
        keep_o = is_pos_o | is_neg_o
        if bool(keep_o.any()):
            l_pr_obj, has_pr_obj = _balanced_edge_bce(
                z_obj_slot[active_roots[keep_o]], is_pos_o[keep_o].float()
            )

    l_obj = torch.where(
        has_gt_obj & has_pr_obj,
        0.5 * l_gt_obj + 0.5 * l_pr_obj,
        torch.where(has_gt_obj, l_gt_obj, l_pr_obj),
    )

    # --- 3. Auxiliary Multi-Hop + Stage-2-Drowning + Object Role-Flip Denoising Loss (inherited from v63) ---
    l_den = zero_t
    if refiner.training and refiner.obj_mask_p > 0.0 and "b_s" in obj_state:
        b_s_det = obj_state["b_s"].detach()
        b_s1_det = obj_state.get("b_s1", b_s_det).detach()
        u_s_det = obj_state.get("u_s")
        u_s1_det = obj_state.get("u_s1")
        with torch.no_grad():
            trig_w = torch.rand(B, device=dev) < refiner.obj_mask_p
            p_drop_w = 0.30 + 0.40 * torch.rand(B, device=dev)
            trig_bn = trig_w[:, None].expand(B, N).reshape(BN)
            p_drop_bn = p_drop_w[:, None].expand(B, N).reshape(BN)
            drop_mem = trig_bn & gt_valid & (torch.rand(BN, device=dev) < p_drop_bn)
            drown_s2 = drop_mem & (torch.rand(BN, device=dev) < 0.25)
            spike_bg = trig_bn & (~y_fg) & mask_f & lw_ok & (torch.rand(BN, device=dev) < 0.04)
            m_den = (drop_mem | spike_bg) & lw_ok

            if refiner.bc_cls_mlp is not None and u_s_det is not None:
                flip_mem = trig_bn & pure_gt_tok & lw_ok & (torch.rand(BN, device=dev) < p_drop_bn)
            else:
                flip_mem = torch.zeros(BN, device=dev, dtype=torch.bool)

        if bool(m_den.any()) or bool(flip_mem.any()):
            with torch.no_grad():
                fake_neg = -4.5 + 4.0 * torch.rand(BN, device=dev, dtype=torch.float32)
                fake_pos = 0.5 + 3.5 * torch.rand(BN, device=dev, dtype=torch.float32)
                fake_s1_hi = 1.5 + 3.5 * torch.rand(BN, device=dev, dtype=torch.float32)
                b_cor = torch.where(drop_mem, fake_neg, torch.where(spike_bg, fake_pos, b_s_det))
                b_s1_cor = torch.where(drown_s2, fake_s1_hi, torch.where(drop_mem, fake_neg, torch.where(spike_bg, fake_pos, b_s1_det)))
                p_cor = torch.sigmoid(b_cor) * mask_f.float()
                in_c = ((p_cor >= 0.08) | (torch.sigmoid(b_s1_cor) >= 0.50) | (gt_valid & trig_bn)) & mask_f
                if gi.numel() > 0:
                    gt_same_e = gt_valid[gi] & gt_valid[gj] & (gt_inst[gi] == gt_inst[gj]) & trig_bn[gi]
                    g_on_c = ((same_p >= 0.50) | gt_same_e) & in_c[gi] & in_c[gj]
                    root_c = shiloach_vishkin_cc(BN, gi[g_on_c], gj[g_on_c], iters=refiner.sv_iters)
                else:
                    root_c = torch.arange(BN, device=dev, dtype=torch.long)

                if refiner.bc_cls_mlp is not None and u_s_det is not None:
                    u_det = u_s_det.detach()
                    u1_det = u_s1_det.detach() if u_s1_det is not None else u_det
                    u_rand = -3.0 + 6.0 * torch.rand_like(u_det)
                    u_inv = -u_det
                    u_fake = torch.where(torch.rand((BN, 1), device=dev) < 0.6, u_inv, u_rand)
                    u_fake = u_fake - torch.logsumexp(u_fake, dim=-1, keepdim=True)
                    u_cor = torch.where(flip_mem[:, None], u_fake, u_det)
                    u1_cor = torch.where(flip_mem[:, None], u_fake, u1_det)
                    q_cor = torch.softmax(u_cor, dim=-1)
                    q1_cor = torch.softmax(u1_cor, dim=-1)
                else:
                    u_cor = u1_cor = q_cor = q1_cor = None

            zc_s, octx_c, zcls_c, cnt_c, ints_c, extf_c, _ = refiner.score_clusters_v63(
                h_e.detach(), b, root_c, in_c, p_cor, gi, gj, gk, same_p, q_s=q_cor, q_s1=q1_cor
            )
            if bool(m_den.any()):
                delta_c = refiner._broadcast_delta_v63(
                    b_cor, b_s1_cor, zc_s, octx_c, cnt_c, ints_c, extf_c, root_c, in_c
                )
                l_den_fg, _ = _balanced_edge_bce((b_cor + delta_c)[m_den], y_fg[m_den].float())
                l_den = l_den + l_den_fg
            if bool(flip_mem.any()) and refiner.bc_cls_mlp is not None and zcls_c is not None and u_cor is not None:
                d_cls_c = refiner._broadcast_cls_delta(
                    u_cor, u1_cor, zcls_c, zc_s, octx_c, cnt_c, ints_c, root_c, in_c
                )
                tgt_c = (y_cls_raw[flip_mem] - 1).clamp(0, refiner.k_fg - 1)
                l_den_cls = _balanced_class_ce((u_cor + d_cls_c)[flip_mem], tgt_c, refiner.k_fg)
                l_den = l_den + l_den_cls

    return (
        float(edge_w) * l_edge
        + float(obj_w) * l_obj
        + float(emb_w) * l_emb
        + float(obj_cls_w) * l_obj_cls
        + float(denoise_w) * l_den
    )


# ---------------------------------------------------------------------------
# 4. Full OpenStroke64Line Model
# ---------------------------------------------------------------------------


class OpenStroke64Line(OpenStroke60Line):
    """OpenStroke60-Line upgraded to OpenStroke64 Barrier- & Topology-Aware Gap-Ray Grouping (`openstroke64-line`)."""

    def __init__(self, n_features: int, *args, obj_v64: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v64 = bool(obj_v64)
        self.last_obj_v64: dict | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))

        if self.obj_v64 and isinstance(self.belief_refiner, LineBeliefRefinerV60):
            old_ref = self.belief_refiner
            new_ref = LineBeliefRefinerV63(
                dim=old_ref.dim,
                morph_dim=old_ref.morph_dim,
                steps=old_ref.steps,
                sv_iters=old_ref.sv_iters,
                belief_mask_p=old_ref.belief_mask_p,
                bal_grad_v58=self.bal_grad_v58,
                tpl_belief_v58=self.tpl_belief_v58,
                tpl_drop_p=self.tpl_drop_p,
                enable_role_refiner=old_ref.enable_role_refiner,
            )
            new_ref.load_state_dict(old_ref.state_dict(), strict=False)
            self.belief_refiner = new_ref

        if self.obj_v64:
            self.obj_refiner_v64 = UnifiedObjectRefinerV64(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=True,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v64 = None

        self.config.update(arch="openstroke64-line", obj_v64=self.obj_v64)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v64 or self.obj_refiner_v64 is None:
            self.last_obj_v64 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v64(
            h,
            logit,
            b,
            links_use,
            r_meta,
            hi_info=hi_info,
            stroke_classes=self.stroke_classes,
            v62_ctx=v62_ctx,
            z_stage1=getattr(self, "last_stage1_logit", None),
        )
        self.last_obj_v64 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out
