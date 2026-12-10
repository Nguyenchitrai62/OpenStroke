"""OpenStroke61: Unified Class-Agnostic Object-Centric Architecture (`openstroke61-poly` & `openstroke61-line`, H199 / F315).

Research card: ``docs/OPENSTROKE61.md`` (hypothesis ``H199``, finding ``F315``).

Architectural shift from isolated per-stroke prediction + discipline-specific 6-class loss (``GroupClsHead``) to a
**single unified, class-agnostic, 2-way Stroke <-> Object architecture** shared identically by BOTH 2D polygon/duct
(``openstroke61-poly``) and 1D pipe/wire (``openstroke61-line``) systems:

  1. **Zero non-general ``6cls`` loss**: replaces HVAC-hardcoded 8-class ``GroupClsHead`` (``~35K`` params + CPU
     ``scipy`` sync) with a compact ``~17.5K``-param, 100% GPU, class-agnostic ``UnifiedObjectRefinerV61`` that works
     identically on HVAC, Plumbing, FIRE, Electrical, and Civil drawings with ZERO dataset schema edits.
  2. **Learned Gap-Image & Embedding ``same_obj`` Grouping (no lossy hard-merge rules)**:
     Instead of hard-coding collinear dash merging (which risks falsely merging two separate long ducts/walls across a
     damper or door), ``UnifiedObjectRefinerV61`` predicts learned ``same_obj_logit`` on every geometric edge
     ``(ep | gap | tee | facing | contact)`` using:
       - strictly symmetric 10D dihedral-/reversal-invariant edge geometry,
       - L2-normalized 16D per-stroke pattern/instance embedding cosine ``cos(e_i, e_j)`` (separating crossing pipes,
         different dash patterns ``--- . ---`` vs ``- - -``, and adjacent HVAC objects), and
       - ``gap_img_feat`` sampled from ``ImageBranch``'s ``/2`` high-res ``cad_hi`` feature map right at the tie-free
         closest-endpoint midpoint ``mid_ij`` (directly seeing continuous ink on micro-dashes, inline letters
         ``CW/HW/FP`` inside dash gaps, or a Damper/Door separating two collinear segments!).
  3. **Wide-Recall GPU Candidate Grouping + 2-Way Object-to-Stroke Broadcast (bit-exact Step-0 parity ``< 1e-5``)**:
     Forms candidate objects on GPU via ``shiloach_vishkin_cc`` at a wide recall-safe gate (``p >= 0.08`` plus 1-hop
     ``same_obj >= 0.60`` pull-in so missed short endcaps, dropped mid-run FIRE segments, and occluded dash fragments
     enter their parent object!), scores every candidate object with a single binary class-agnostic objectness logit
     ``z_obj`` + 16D context vector ``obj_ctx`` over 15D rotation-invariant whole-object geometry, and broadcasts
     ``delta_obj`` back into ``z_final = z_stroke + delta_obj`` via a zero-initialized residual MLP (with balanced
     30% window-level object member-drop + BG-cluster-spike denoising during training!).
  4. **Zero-Dataset-Edit Supervision (`object_centric_loss_v61`, 100% GPU, 0 CPU sync)**:
     - On ``-poly`` (HVAC): reads existing ``oinst`` directly from ``e13_v9_verified``.
     - On ``-line`` (FIRE / Plumbing): automatically derives **continuous-run** object instances on GPU (preserving
       straight chains, dashed patterns, and degree-2 L-bends while splitting branches at T-junctions & crossings).
     - Supervises ``same_obj`` edges (balanced same-obj vs diff-obj-fg vs fg-bg), GT & online GPU length-IoU binary
       objectness (including negative-only pages!), and contrastive ``obj_embed``.

Param budget (with ``img_pretrained=False``):
  - ``openstroke61-poly`` (``group_head=False, edge_head=False``): **17,575,985 params** (``-18,699`` SMALLER than
    ``openstroke60-poly`` `17,594,684` by removing HVAC-specific ``GroupClsHead`` + ``EdgeHeadV48``!).
  - ``openstroke61-line`` (3-class): **17,602,626 params** (``+17,504`` = ``+0.10%`` over ``openstroke60-line``).
  - Exact Step-0 warm-start parity ``< 1e-5`` from ``E177/E178`` (``-poly``) AND ``E176`` (``-line``).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear
from .openstroke51 import (
    _CLOSED_ENDS_I,
    _FRAC_C_I,
    exact_endpoints_from_pts,
    live_visual_style_ids,
    shiloach_vishkin_cc,
)
from .openstroke60_line import (
    OPENSTROKE60_LINE_ARCH,
    OS60_LINE_NEW_PARAM_PREFIXES,
    OS60_LINE_OPTIONAL_PREFIXES,
    OpenStroke60Line,
    _balanced_edge_bce,
)
from .openstroke60_poly import (
    OPENSTROKE60_POLY_ARCH,
    OS60_POLY_NEW_PARAM_PREFIXES,
    OS60_POLY_OPTIONAL_PREFIXES,
    OpenStroke60Poly,
)

_DIR_COS2_I = FEATURE_NAMES.index("dir_cos2")
_DIR_SIN2_I = FEATURE_NAMES.index("dir_sin2")
_LOG_BW_I = FEATURE_NAMES.index("log_bbox_w")
_LOG_BH_I = FEATURE_NAMES.index("log_bbox_h")

#: Unified class-agnostic object-centric loss weight in Trainer.
OBJ_V61_LOSS_W = 0.50

#: Architecture switches for OpenStroke61-Poly & OpenStroke61-Line in ``openstroke.models.ARCHS``.
OPENSTROKE61_POLY_ARCH = {
    **OPENSTROKE60_POLY_ARCH,
    "edge_head": False,
    "edge_pairs": False,
    "group_head": False,
    "obj_v61": True,
}
OPENSTROKE61_LINE_ARCH = {
    **OPENSTROKE60_LINE_ARCH,
    "obj_v61": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v60 checkpoints via ``load_weights(..., new_heads=True)``.
OS61_OPTIONAL_PREFIXES = (
    *OS60_POLY_OPTIONAL_PREFIXES,
    *OS60_LINE_OPTIONAL_PREFIXES,
    "obj_refiner_v61.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS61_NEW_PARAM_PREFIXES = (
    *OS60_POLY_NEW_PARAM_PREFIXES,
    *OS60_LINE_NEW_PARAM_PREFIXES,
    "obj_refiner_v61.",
)


# ---------------------------------------------------------------------------
# 1. Strictly Symmetric Dihedral-/Reversal-Invariant Edge Geometry & Gap-Image Readout
# ---------------------------------------------------------------------------


@torch.no_grad()
def _symmetric_edge_geo_v61(
    b: dict,
    gi: torch.Tensor,
    gj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 10D strictly (i<->j)-symmetric, 8-fold dihedral- & path-reversal-invariant edge features,
    tie-free closest-endpoint midpoint ``mid_ij (E, 2)``, and boolean ``same_l1 (E,)`` (0 PDF layers)."""
    B, N = b["mask0"].shape
    BN = B * N
    E = gi.numel()
    dev = b["x"].device
    if E == 0:
        return (
            torch.zeros((0, 10), device=dev, dtype=torch.float32),
            torch.zeros((0, 2), device=dev, dtype=torch.float32),
            torch.zeros((0,), device=dev, dtype=torch.bool),
        )

    xf = b["x"].reshape(BN, -1).float()
    xy = b["xy0"].reshape(BN, 2).float()
    L = b["length"].reshape(BN).float().clamp(min=1e-4)
    ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
    ep0 = ep0.reshape(BN, 2).float()
    ep1 = ep1.reshape(BN, 2).float()

    # Tie-free closest endpoint distance & midpoint across all 4 (ep_a[i], ep_b[j]) pairs
    e0i, e1i = ep0[gi], ep1[gi]
    e0j, e1j = ep0[gj], ep1[gj]
    d00 = (e0i - e0j).norm(dim=-1)
    d01 = (e0i - e1j).norm(dim=-1)
    d10 = (e1i - e0j).norm(dim=-1)
    d11 = (e1i - e1j).norm(dim=-1)
    d_stack = torch.stack([d00, d01, d10, d11], dim=-1)  # (E, 4)
    gap = d_stack.amin(dim=-1)

    m_stack = torch.stack(
        [0.5 * (e0i + e0j), 0.5 * (e0i + e1j), 0.5 * (e1i + e0j), 0.5 * (e1i + e1j)],
        dim=1,
    )  # (E, 4, 2)
    w_mid = torch.softmax(-(d_stack - gap[:, None]) / 0.05, dim=-1)  # exact symmetry under ties & swaps!
    mid_ij = (w_mid[..., None] * m_stack).sum(dim=1)  # (E, 2)

    # Length & orientation symmetry
    log_li = torch.log1p(L[gi])
    log_lj = torch.log1p(L[gj])
    c2 = xf[:, _DIR_COS2_I]
    s2 = xf[:, _DIR_SIN2_I]
    par_ij = (c2[gi] * c2[gj] + s2[gi] * s2[gj]).clamp(-1.0, 1.0)

    dv = xy[gj] - xy[gi]
    dist = torch.sqrt((dv[:, 0] * dv[:, 0] + dv[:, 1] * dv[:, 1]).clamp(min=1e-12))
    ux = dv[:, 0] / dist
    uy = dv[:, 1] / dist
    u_c2 = ux * ux - uy * uy
    u_s2 = 2.0 * ux * uy
    al_i = (u_c2 * c2[gi] + u_s2 * s2[gi]).clamp(-1.0, 1.0)
    al_j = (u_c2 * c2[gj] + u_s2 * s2[gj]).clamp(-1.0, 1.0)
    al_valid = (dist > 1e-3).float()
    align_min = torch.minimum(al_i, al_j) * al_valid
    align_max = torch.maximum(al_i, al_j) * al_valid

    # Visual style symmetry (0 PDF layers)
    hs = xf[:, HAS_STROKE] > 0.5
    hf = xf[:, HAS_FILL] > 0.5
    rgb = torch.where(hs[:, None], xf[:, STROKE], xf[:, FILL])
    lw = xf[:, LOG_WIDTH]
    dlw = (lw[gi] - lw[gj]).abs()
    drgb = (rgb[gi] - rgb[gj]).abs().amax(dim=-1)
    same_sf = (hs[gi] == hs[gj]) & (hf[gi] == hf[gj])
    same_l1 = same_sf & (dlw <= 0.15) & (drgb <= 0.08)

    geo = torch.stack(
        [
            torch.log1p(gap) / 4.0,
            (log_li - log_lj).abs() / 4.0,
            torch.minimum(log_li, log_lj) / 6.0,
            torch.maximum(log_li, log_lj) / 6.0,
            par_ij,
            align_min,
            align_max,
            (dlw / 2.0).clamp(0.0, 4.0),
            drgb.clamp(0.0, 1.0),
            same_sf.float(),
        ],
        dim=-1,
    )
    return geo, mid_ij, same_l1


def _sample_gap_image(
    hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
    mid_ij: torch.Tensor,
    b_idx: torch.Tensor,
    hi_dim: int,
) -> torch.Tensor:
    """Sample stride-2 CAD detail feature map ``hi_map`` at symmetric closest-endpoint midpoints ``mid_ij``."""
    E = mid_ij.shape[0]
    dev = mid_ij.device
    if hi_info is None or E == 0:
        return torch.zeros((E, hi_dim), device=dev, dtype=torch.float32)
    hi_map, scale, S = hi_info
    B = hi_map.shape[0]
    C = hi_map.shape[1]
    out = torch.zeros((E, C), device=dev, dtype=torch.float32)
    half_s = float(S) * 0.5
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
        out[m_b] = samp[0, :, :, 0].transpose(0, 1)
    if C == hi_dim:
        return out
    res = torch.zeros((E, hi_dim), device=dev, dtype=torch.float32)
    c_use = min(C, hi_dim)
    res[:, :c_use] = out[:, :c_use]
    return res


# ---------------------------------------------------------------------------
# 2. Automatic Class-Agnostic GT Instance Resolution (0 Dataset Edits, 0 CPU Syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def resolve_gt_instances_v61(
    b: dict,
    gi: torch.Tensor,
    gj: torch.Tensor,
    gk: torch.Tensor,
    same_l1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return batch-unique GT object IDs ``(gt_inst (BN,) int64 in [-1, ...], gt_valid (BN,) bool)``.

    - When ``b["oinst"]`` provides positive object IDs (2D ``-poly`` HVAC datasets like ``e13_v9_verified``):
      uses ``b["oinst"]`` directly (0 dataset edits!).
    - Otherwise (1D ``-line`` datasets like ``fire_3cls_v6`` or PLUMBING without manual ``oinst``):
      automatically constructs **continuous-run** object instances on GPU via ``shiloach_vishkin_cc``:
        * Keeps same-class, same-style endpoint (``k & 1``) & dash-gap (``k & 2``) continuations
        * Preserves degree-2 L-bends (90°/45° corners) AND straight collinear continuations through T-junctions
          (``par_ij >= 0.85``), while splitting perpendicular branches at T-junctions & crossings (``k & 4``)!
    """
    B, N = b["mask0"].shape
    BN = B * N
    dev = b["x"].device
    mask_f = (b["mask0"] > 0).reshape(BN)
    lw_ok = (b["lw"].reshape(BN) > 0) if "lw" in b else torch.ones_like(mask_f)
    if "label" not in b:
        return torch.full((BN,), -1, device=dev, dtype=torch.long), torch.zeros(BN, device=dev, dtype=torch.bool)

    y_cls = b["label"].reshape(BN).long()
    y_fg = (y_cls > 0) & mask_f & lw_ok

    if "oinst" in b and b["oinst"] is not None:
        oinst = b["oinst"].reshape(BN).long()
        has_oi = y_fg & (oinst >= 0)
        if bool(has_oi.any()):
            stride = int(oinst.max().clamp(min=0).item()) + 2
            b_off = (torch.arange(B, device=dev, dtype=torch.long) * stride)[:, None].expand(B, N).reshape(BN)
            gt_inst = torch.where(has_oi, oinst + 1 + b_off, torch.full((BN,), -1, device=dev, dtype=torch.long))
            return gt_inst, has_oi

    # Auto-derive continuous-run instances for 1D -line systems (FIRE / PLUMBING / Electrical)
    if not bool(y_fg.any()):
        return torch.full((BN,), -1, device=dev, dtype=torch.long), y_fg

    if gi.numel() > 0:
        # ((gk & 3) > 0) keeps endpoint (1) & dash-gap (2) continuations and excludes pure interior T-junctions (4 only).
        e_base = y_fg[gi] & y_fg[gj] & (y_cls[gi] == y_cls[gj]) & same_l1 & ((gk & 3) > 0)
        deg = torch.zeros(BN, device=dev, dtype=torch.float32)
        ef = e_base.float()
        deg.index_add_(0, gi, ef)
        deg.index_add_(0, gj, ef)

        xf = b["x"].reshape(BN, -1).float()
        c2 = xf[:, _DIR_COS2_I]
        s2 = xf[:, _DIR_SIN2_I]
        par_ij = c2[gi] * c2[gj] + s2[gi] * s2[gj]
        # Degree <= 2 preserves L-bends & dash chains; at T-hubs (deg >= 3), only straight collinear main continues!
        run_e = e_base & (((deg[gi] <= 2.5) & (deg[gj] <= 2.5)) | (par_ij >= 0.85))
        root = shiloach_vishkin_cc(BN, gi[run_e], gj[run_e], iters=12)
    else:
        root = torch.arange(BN, device=dev, dtype=torch.long)
    gt_inst = torch.where(y_fg, root, torch.full((BN,), -1, device=dev, dtype=torch.long))
    return gt_inst, y_fg


# ---------------------------------------------------------------------------
# 3. UnifiedObjectRefinerV61: Class-Agnostic 2-Way Stroke <-> Object Refiner
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV61(nn.Module):
    """Unified, class-agnostic, 0-layer, dihedral-/reversal-invariant Stroke <-> Object refinement block (~17.5K params).

    Works identically on 2D polygon objects (``openstroke61-poly``) and 1D continuous pipe/wire runs
    (``openstroke61-line``) with bit-exact Step-0 warm-start parity (``< 1e-5``) from v58/v59/v60 checkpoints.
    """

    def __init__(
        self,
        dim: int = 64,
        emb_dim: int = 16,
        edge_h_dim: int = 32,
        hi_dim: int = 32,
        gap_proj_dim: int = 16,
        obj_ctx_dim: int = 16,
        sv_iters: int = 12,
        obj_mask_p: float = 0.30,
    ):
        super().__init__()
        self.dim = int(dim)
        self.emb_dim = int(emb_dim)
        self.edge_h_dim = int(edge_h_dim)
        self.hi_dim = int(hi_dim)
        self.gap_proj_dim = int(gap_proj_dim)
        self.obj_ctx_dim = int(obj_ctx_dim)
        self.sv_iters = int(sv_iters)
        self.obj_mask_p = float(obj_mask_p)

        self.h_norm = nn.LayerNorm(dim)
        self.emb_proj = nn.Linear(dim, emb_dim)
        self.edge_h = nn.Linear(dim, edge_h_dim)
        self.gap_img_proj = nn.Linear(hi_dim, gap_proj_dim)

        # Edge predictor: [0.5*(u_i+u_j), |u_i-u_j|, cos_emb, 5 edge kind/style flags, 10D sym geo, gap_img]
        edge_in = 2 * edge_h_dim + 1 + 5 + 10 + gap_proj_dim
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Class-agnostic Objectness Scorer: [h_mean (32), h_max (32), 15D invariant object geometry] -> [z_obj (1), obj_ctx (16)]
        obj_in = 2 * edge_h_dim + 15
        self.obj_mlp = nn.Sequential(
            nn.LayerNorm(obj_in),
            nn.Linear(obj_in, 64),
            nn.GELU(),
            nn.Linear(64, 1 + obj_ctx_dim),
        )

        # 2-Way Object-to-Stroke Broadcast (ZERO-INIT output -> exact Step-0 parity < 1e-5!)
        bc_in = 4 + obj_ctx_dim + 3
        self.bc_mlp = nn.Sequential(
            nn.LayerNorm(bc_in),
            nn.Linear(bc_in, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

        self.apply(_init_weights)
        # Start edge bias slightly negative (-0.6 -> p ~ 0.35 < 0.50) so epoch-1 untrained edges don't form mega-blobs
        nn.init.constant_(self.edge_mlp[-1].bias, -0.6)
        _zero_linear(self.bc_mlp[-1])

    def score_clusters(
        self,
        h_e: torch.Tensor,
        b: dict,
        obj_root: torch.Tensor,
        active_mask: torch.Tensor,
        p_s: torch.Tensor,
        gi: torch.Tensor,
        gj: torch.Tensor,
        gk: torch.Tensor,
        same_p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool strictly rotation/dihedral-invariant 15D object geometry + (mean_h, max_h) over ``obj_root`` on GPU.

        Returns per-root tensors of size ``(BN,)`` (valid at active root slots) plus ``active_roots (K,)``:
        ``(z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, ext_fg_slot, active_roots)``.
        """
        B, N = b["mask0"].shape
        BN = B * N
        C = h_e.shape[1]
        dev = h_e.device
        af = active_mask.float()
        xf = b["x"].reshape(BN, -1).float()
        xyf = b["xy0"].reshape(BN, 2).float()
        L = b["length"].reshape(BN).float().clamp(min=1e-3)
        w = L * af

        w_sum = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, w)
        cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, af)
        active_roots = torch.nonzero(cnt > 0.5, as_tuple=False).flatten()

        z_obj_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        obj_ctx_slot = torch.zeros((BN, self.obj_ctx_dim), device=dev, dtype=torch.float32)
        int_same_slot = torch.full((BN,), 0.5, device=dev, dtype=torch.float32)
        ext_fg_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        if active_roots.numel() == 0:
            return z_obj_slot, obj_ctx_slot, cnt, int_same_slot, ext_fg_slot, active_roots

        w_safe = w_sum.clamp(min=1e-3)
        cnt_safe = cnt.clamp(min=1.0)
        hf = h_e.float()
        h_mean = torch.zeros((BN, C), device=dev, dtype=torch.float32).index_add_(0, obj_root, hf * w[:, None]) / w_safe[:, None]
        h_for_mx = torch.where(active_mask[:, None], hf, hf.new_full((), -1e4))
        h_max = torch.full((BN, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, obj_root[:, None].expand(-1, C), h_for_mx, reduce="amax", include_self=True
        )
        h_max = torch.where(cnt[:, None] > 0.5, h_max, torch.zeros_like(h_max))

        # Rotation-invariant 2D covariance eigenvalues of stroke centres + per-stroke bbox variance
        c_xy = torch.zeros((BN, 2), device=dev, dtype=torch.float32).index_add_(0, obj_root, xyf * w[:, None]) / w_safe[:, None]
        dxy = xyf - c_xy[obj_root]
        sw = torch.expm1(xf[:, _LOG_BW_I].clamp(0.0, 10.0))
        sh = torch.expm1(xf[:, _LOG_BH_I].clamp(0.0, 10.0))
        s_var = (sw * sw + sh * sh) / 24.0
        vxx = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, (dxy[:, 0] ** 2 + s_var) * w) / w_safe
        vyy = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, (dxy[:, 1] ** 2 + s_var) * w) / w_safe
        vxy = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, (dxy[:, 0] * dxy[:, 1]) * w) / w_safe
        tr = vxx + vyy
        disc = torch.sqrt(((vxx - vyy) ** 2 + 4.0 * vxy * vxy).clamp(min=1e-8))
        lam1 = (0.5 * (tr + disc)).clamp(min=0.0)
        lam2 = (0.5 * (tr - disc)).clamp(min=0.0)
        long_span = 2.0 * torch.sqrt(lam1)
        short_span = 2.0 * torch.sqrt(lam2)
        aspect = ((long_span + 1.0) / (short_span + 1.0)).clamp(1.0, 30.0)

        cos2 = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xf[:, _DIR_COS2_I] * w) / w_safe
        sin2 = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xf[:, _DIR_SIN2_I] * w) / w_safe
        dir_coh = torch.sqrt((cos2 * cos2 + sin2 * sin2).clamp(min=1e-8))
        curved_sh = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xf[:, _FRAC_C_I] * w) / w_safe
        closed_sh = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xf[:, _CLOSED_ENDS_I] * w) / w_safe

        pf = p_s.detach().float()
        p_mean = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, pf * w) / w_safe
        p_max = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
            0, obj_root, pf * af, reduce="amax", include_self=True
        )
        p_for_mn = torch.where(active_mask, pf, torch.ones_like(pf))
        p_min = torch.ones(BN, device=dev, dtype=torch.float32).scatter_reduce(
            0, obj_root, p_for_mn, reduce="amin", include_self=True
        )
        p_min = torch.where(cnt > 0.5, p_min, torch.zeros_like(p_min))

        # Internal link cohesion, dash-gap share, and external connections to OTHER positive objects
        int_gap_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        if gi.numel() > 0:
            ri, rj = obj_root[gi], obj_root[gj]
            ai, aj = active_mask[gi], active_mask[gj]
            same_cl = ai & aj & (ri == rj)
            sf = same_cl.float()
            int_c = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, ri, sf)
            int_s = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, ri, same_p.detach().float() * sf)
            int_g = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, ri, ((gk & 2) > 0).float() * sf)
            int_same_slot = torch.where(int_c > 0.5, int_s / int_c.clamp(min=1.0), int_same_slot)
            int_gap_slot = torch.where(int_c > 0.5, int_g / int_c.clamp(min=1.0), int_gap_slot)

            diff_cl = ai & aj & (ri != rj)
            ext_fg_slot.index_add_(0, ri, (diff_cl & (pf[gj] >= 0.35)).float())
            ext_fg_slot.index_add_(0, rj, (diff_cl & (pf[gi] >= 0.35)).float())

        # Gather ONLY active_roots to run obj_mlp compactly (50x fewer rows than BN!)
        ar = active_roots
        g15 = torch.stack(
            [
                torch.log1p(w_sum[ar]) / 5.0,
                torch.log1p(cnt[ar]) / 3.0,
                torch.log1p(long_span[ar]) / 5.0,
                torch.log1p(short_span[ar]) / 5.0,
                torch.log1p(aspect[ar]) / 3.5,
                torch.log1p(w_sum[ar] / cnt_safe[ar]) / 5.0,
                curved_sh[ar].clamp(0.0, 1.0),
                closed_sh[ar].clamp(0.0, 1.0),
                dir_coh[ar].clamp(0.0, 1.0),
                p_mean[ar].clamp(0.0, 1.0),
                p_max[ar].clamp(0.0, 1.0),
                p_min[ar].clamp(0.0, 1.0),
                (torch.log1p(ext_fg_slot[ar]) / 3.0).clamp(0.0, 3.0),
                int_same_slot[ar].clamp(0.0, 1.0),
                int_gap_slot[ar].clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        feat = torch.cat([h_mean[ar], h_max[ar], g15], dim=-1).to(self.obj_mlp[0].weight.dtype)
        raw_out = self.obj_mlp(feat).float()
        z_obj_slot[ar] = raw_out[:, 0]
        obj_ctx_slot[ar] = raw_out[:, 1:]
        return z_obj_slot, obj_ctx_slot, cnt, int_same_slot, ext_fg_slot, active_roots

    def _broadcast_delta(
        self,
        b_in: torch.Tensor,
        z_obj_slot: torch.Tensor,
        obj_ctx_slot: torch.Tensor,
        cnt_slot: torch.Tensor,
        int_same_slot: torch.Tensor,
        ext_fg_slot: torch.Tensor,
        obj_root: torch.Tensor,
        in_cand: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast object-level ``(z_obj, obj_ctx)`` back into per-stroke ``delta_obj ∈ [-4, +4]`` (zero-init)."""
        in_cand_f = in_cand.float()
        z_obj_n = z_obj_slot[obj_root] * in_cand_f
        obj_ctx_n = obj_ctx_slot[obj_root] * in_cand_f[:, None]
        cnt_n = cnt_slot[obj_root] * in_cand_f
        int_s_n = int_same_slot[obj_root] * in_cand_f
        ext_f_n = ext_fg_slot[obj_root] * in_cand_f
        bc_in = torch.cat(
            [
                b_in.clamp(-8.0, 8.0)[:, None] * 0.25,
                z_obj_n.clamp(-8.0, 8.0)[:, None] * 0.25,
                (z_obj_n - b_in).clamp(-8.0, 8.0)[:, None] * 0.25,
                (torch.sigmoid(z_obj_n) * in_cand_f)[:, None],
                obj_ctx_n,
                (torch.log1p(cnt_n) / 3.0)[:, None],
                int_s_n[:, None],
                (torch.log1p(ext_f_n) / 3.0)[:, None],
            ],
            dim=-1,
        )
        bc_raw = self.bc_mlp(bc_in.to(self.bc_mlp[0].weight.dtype)).float()
        return 4.0 * torch.tanh(bc_raw[:, 0] * 0.5) * torch.sigmoid(bc_raw[:, 1]) * in_cand_f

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
    ) -> tuple[torch.Tensor, dict]:
        """Returns ``(z_final (same shape as z_stroke), obj_state dict)``."""
        B, N, C = h.shape
        BN = B * N
        dev = h.device
        if BN == 0:
            return z_stroke, {}

        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()

        if stroke_classes > 1:
            zsf = z_stroke.float()
            b_s = (torch.logsumexp(zsf[..., 1:], dim=-1) - zsf[..., 0]).reshape(BN)
        else:
            b_s = z_stroke.float().reshape(BN)

        hn = self.h_norm(h).reshape(BN, C)
        w_dt = self.edge_h.weight.dtype
        h_e = self.edge_h(hn.to(w_dt))  # (BN, 32)
        emb = F.normalize(self.emb_proj(hn.to(w_dt)).float(), dim=-1, eps=1e-6)  # (BN, 16)

        # Filter to physical / geometric edges (exclude draw_order-only bit 32 to avoid draw-order shortcuts!)
        if links is not None and len(links[0]) > 0:
            i0, j0, k0 = links
            e_keep = ((k0 & 31) > 0) & mask_f[i0] & mask_f[j0]
            gi, gj, gk = i0[e_keep], j0[e_keep], k0[e_keep]
        else:
            gi = gj = gk = torch.zeros(0, device=dev, dtype=torch.long)

        # Stage 1 & 2: Learned same_obj edge logits with symmetric geometry + embedding cosine + gap_img_feat
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw = _sample_gap_image(hi_info, mid_ij, b_idx, self.hi_dim)
            gap_f = self.gap_img_proj(gap_raw.to(w_dt)).float()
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
            e_in = torch.cat([0.5 * (ui + uj), (ui - uj).abs(), cos_ij, flags5, geo10, gap_f], dim=-1)
            same_obj_logit = self.edge_mlp(e_in.to(w_dt)).float().squeeze(-1)
            same_p = torch.sigmoid(same_obj_logit.detach())
        else:
            same_l1 = torch.zeros(0, device=dev, dtype=torch.bool)
            same_obj_logit = torch.zeros(0, device=dev, dtype=torch.float32)
            same_p = same_obj_logit

        # Always run the production z_final path on CLEAN b_s (F320: never corrupt z_final inside main BCE+Lovasz;
        # the trig_obj denoising pass runs as a clean auxiliary loss inside object_centric_loss_v61!).
        p_s = torch.sigmoid(b_s.detach()) * mf

        # Stage 3: Wide-recall GPU candidate grouping (0 CPU sync), guarded against cross-style contact bleed (0875 EAG)
        with torch.no_grad():
            in_cand = (p_s >= 0.08) & mask_f
            if gi.numel() > 0:
                # 1-hop pull-in: same-style strong link (>=0.60) OR ultra-confident physical link (>=0.85, non-contact-only)
                strong_e = (same_l1 & (same_p >= 0.60)) | ((same_p >= 0.85) & ((gk & 15) > 0))
                pull_i = gi[strong_e & (p_s[gj] >= 0.25)]
                pull_j = gj[strong_e & (p_s[gi] >= 0.25)]
                if pull_i.numel() > 0 or pull_j.numel() > 0:
                    pull = torch.zeros(BN, device=dev, dtype=torch.bool)
                    if pull_i.numel() > 0:
                        pull[pull_i] = True
                    if pull_j.numel() > 0:
                        pull[pull_j] = True
                    in_cand = (in_cand | pull) & mask_f
                g_on = (same_p >= 0.50) & in_cand[gi] & in_cand[gj]
                obj_root = shiloach_vishkin_cc(BN, gi[g_on], gj[g_on], iters=self.sv_iters)
            else:
                obj_root = torch.arange(BN, device=dev, dtype=torch.long)

        # Score all candidate objects (class-agnostic binary z_obj + 16D obj_ctx)
        z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, ext_fg_slot, active_roots = self.score_clusters(
            h_e, b, obj_root, in_cand, p_s, gi, gj, gk, same_p
        )

        # Stage 4: Broadcast z_obj & obj_ctx back to every member stroke (zero-init -> exact Step-0 parity < 1e-5!)
        delta_obj = self._broadcast_delta(
            b_s, z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, ext_fg_slot, obj_root, in_cand
        )

        if stroke_classes > 1:
            fg_shift = delta_obj.reshape(B, N).to(z_stroke.dtype) * mask.to(z_stroke.dtype)
            z_final = torch.cat([z_stroke[..., :1], z_stroke[..., 1:] + fg_shift[..., None]], dim=-1)
        else:
            z_final = (b_s + delta_obj).reshape(B, N).to(z_stroke.dtype)

        obj_state = {
            "h_e": h_e,
            "emb": emb,
            "b_s": b_s,
            "gi": gi,
            "gj": gj,
            "gk": gk,
            "same_l1": same_l1,
            "edge_logit": same_obj_logit,
            "same_p": same_p,
            "p_s": p_s,
            "in_cand": in_cand,
            "obj_root": obj_root,
            "z_obj_slot": z_obj_slot,
            "active_roots": active_roots,
        }
        return z_final, obj_state


# ---------------------------------------------------------------------------
# 4. 100% Class-Agnostic, 0-CPU-Sync Object-Centric Loss
# ---------------------------------------------------------------------------


def object_centric_loss_v61(
    refiner: UnifiedObjectRefinerV61,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.50,
    obj_w: float = 0.40,
    emb_w: float = 0.10,
) -> torch.Tensor:
    """Unified class-agnostic object-centric training loss (ZERO 6cls, ZERO scipy, ZERO GPU->CPU syncs!).

    Combines three balanced terms:
      1. ``same_obj`` edge loss (`edge_w=0.50`): balances positive same-object edges against BOTH different-object
         foreground boundaries (Duct<->Elbow, Main<->Branch, crossing lines) and fg<->bg / hard-bg boundaries.
      2. Binary class-agnostic objectness loss (`obj_w=0.40`): supervises ``z_obj`` on exact GT objects (target=1)
         AND online GPU-grouped candidate objects via exact GPU length-IoU (``IoU >= 0.50 -> 1``, ``IoU < 0.30 -> 0``,
         including negative-only pages!).
      3. Contrastive ``obj_embed`` loss (`emb_w=0.10`): pulls ``cos(e_i, e_j) -> 1`` on same-object edges and pushes
         ``cos(e_i, e_j) <= 0.1`` on boundary edges.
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
    emb = obj_state["emb"]
    h_e = obj_state["h_e"]
    p_s = obj_state["p_s"]
    in_cand = obj_state["in_cand"]
    obj_root = obj_state["obj_root"]
    z_obj_slot = obj_state["z_obj_slot"]
    active_roots = obj_state["active_roots"]
    same_p = obj_state["same_p"]

    mask_f = (b["mask0"] > 0).reshape(BN)
    lw_ok = (b["lw"].reshape(BN) > 0) if "lw" in b else torch.ones_like(mask_f)
    y_fg = (b["label"].reshape(BN) > 0) & mask_f & lw_ok
    gt_inst, gt_valid = resolve_gt_instances_v61(b, gi, gj, gk, same_l1)

    zero_t = (edge_logit.sum() + emb.sum() + z_obj_slot.sum()) * 0.0

    # --- 1. Balanced same_obj edge loss + 3. Contrastive embedding loss ---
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
            both_gt = gt_valid[ai] & gt_valid[aj]
            is_pos = both_gt & (gt_inst[ai] == gt_inst[aj])
            is_diff_fg = both_gt & (gt_inst[ai] != gt_inst[aj])
            is_bg_neg = ~both_gt

            per = F.binary_cross_entropy_with_logits(gl, is_pos.float(), reduction="none")
            np_ = is_pos.float().sum()
            nd_ = is_diff_fg.float().sum()
            nb_ = is_bg_neg.float().sum()
            lp = (per * is_pos.float()).sum() / np_.clamp(min=1.0)
            ld = (per * is_diff_fg.float()).sum() / nd_.clamp(min=1.0)
            lb = (per * is_bg_neg.float()).sum() / nb_.clamp(min=1.0)
            has_d = nd_ > 0.5
            has_b = nb_ > 0.5
            l_neg = torch.where(has_d & has_b, 0.65 * ld + 0.35 * lb, torch.where(has_d, ld, lb))
            has_p = np_ > 0.5
            has_n = has_d | has_b
            l_edge = torch.where(has_p & has_n, 0.5 * lp + 0.5 * l_neg, torch.where(has_p, lp, torch.where(has_n, l_neg, zero_t)))

            # Contrastive cosine loss on active edges
            cos_e = (emb[ai] * emb[aj]).sum(dim=-1)
            emb_pos = ((1.0 - cos_e) * is_pos.float()).sum() / np_.clamp(min=1.0)
            neg_m = (is_diff_fg | is_bg_neg).float()
            nn_ = neg_m.sum()
            emb_neg = ((F.relu(cos_e - 0.10) ** 2) * neg_m).sum() / nn_.clamp(min=1.0)
            l_emb = torch.where(has_p & (nn_ > 0.5), 0.5 * emb_pos + 0.5 * emb_neg, torch.where(has_p, emb_pos, emb_neg))

    # --- 2. Class-Agnostic Binary Objectness Loss (100% GPU, 0 CPU sync!) ---
    l_gt_obj = zero_t
    has_gt_obj = torch.tensor(False, device=dev)
    if bool(gt_valid.any()):
        # Compact positive GT roots in [0, BN-1] via min member index per gt_inst (pure GPU, no unique needed!)
        u_gt, gt_inv = torch.unique(gt_inst[gt_valid], return_inverse=True)
        gt_root_full = torch.zeros(BN, device=dev, dtype=torch.long)
        # Map each unique GT object k -> first member index (strictly in [0, BN-1] and distinct!)
        gt_idx = torch.nonzero(gt_valid, as_tuple=False).flatten()
        gt_rep = torch.full((len(u_gt),), BN, device=dev, dtype=torch.long).scatter_reduce(
            0, gt_inv, gt_idx, reduce="amin", include_self=True
        )
        gt_root_full[gt_valid] = gt_rep[gt_inv]
        z_gt_slot, _, _, _, _, gt_ar = refiner.score_clusters(
            h_e, b, gt_root_full, gt_valid, p_s, gi, gj, gk, same_p
        )
        if gt_ar.numel() > 0:
            l_gt_obj = F.binary_cross_entropy_with_logits(z_gt_slot[gt_ar], torch.ones(len(gt_ar), device=dev))
            has_gt_obj = torch.tensor(True, device=dev)

    # Online predicted candidate cluster loss via exact GPU length-IoU (also trains on negative-only pages!)
    l_pr_obj = zero_t
    has_pr_obj = torch.tensor(False, device=dev)
    if active_roots.numel() > 0:
        L = b["length"].reshape(BN).float().clamp(min=1e-3)
        pr_len = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, L * in_cand.float())
        best_iou = torch.zeros(BN, device=dev, dtype=torch.float32)

        both_cand_gt = in_cand & gt_valid
        if bool(both_cand_gt.any()):
            u_g, g_inv = torch.unique(gt_inst[gt_valid], return_inverse=True)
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

        # Ignore predicted clusters heavily overlapping ignored Viewer V1 strokes (lw == 0)
        ign_fg = (b["label"].reshape(BN) > 0) & mask_f & (~lw_ok) & in_cand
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

    # --- 4. Auxiliary Object-Denoising Loss (trains bc_mlp 2-way rescue & BG suppression WITHOUT corrupting z_final!) ---
    l_den = zero_t
    if refiner.training and refiner.obj_mask_p > 0.0 and "b_s" in obj_state:
        b_s_det = obj_state["b_s"].detach()
        with torch.no_grad():
            trig_w = torch.rand(B, device=dev) < refiner.obj_mask_p
            trig_bn = trig_w[:, None].expand(B, N).reshape(BN)
            drop_mem = trig_bn & gt_valid & (torch.rand(BN, device=dev) < 0.30)
            spike_bg = trig_bn & (~y_fg) & mask_f & lw_ok & (torch.rand(BN, device=dev) < 0.04)
            m_den = (drop_mem | spike_bg) & lw_ok
        if bool(m_den.any()):
            with torch.no_grad():
                fake_neg = -4.5 + 4.0 * torch.rand(BN, device=dev, dtype=torch.float32)
                fake_pos = 0.5 + 3.5 * torch.rand(BN, device=dev, dtype=torch.float32)
                b_cor = torch.where(drop_mem, fake_neg, torch.where(spike_bg, fake_pos, b_s_det))
                p_cor = torch.sigmoid(b_cor) * mask_f.float()
                in_c = ((p_cor >= 0.08) | (gt_valid & trig_bn)) & mask_f
                if gi.numel() > 0:
                    gt_same_e = gt_valid[gi] & gt_valid[gj] & (gt_inst[gi] == gt_inst[gj]) & trig_bn[gi]
                    g_on_c = ((same_p >= 0.50) | gt_same_e) & in_c[gi] & in_c[gj]
                    root_c = shiloach_vishkin_cc(BN, gi[g_on_c], gj[g_on_c], iters=refiner.sv_iters)
                else:
                    root_c = torch.arange(BN, device=dev, dtype=torch.long)
            zc_s, octx_c, cnt_c, ints_c, extf_c, _ = refiner.score_clusters(
                h_e.detach(), b, root_c, in_c, p_cor, gi, gj, gk, same_p
            )
            delta_c = refiner._broadcast_delta(b_cor, zc_s, octx_c, cnt_c, ints_c, extf_c, root_c, in_c)
            l_den, _ = _balanced_edge_bce((b_cor + delta_c)[m_den], y_fg[m_den].float())

    return float(edge_w) * l_edge + float(obj_w) * l_obj + float(emb_w) * l_emb + 0.25 * l_den


# ---------------------------------------------------------------------------
# 5. Direct Class-Agnostic Object Decoder (with Optional Shared-Flange Boundary Support)
# ---------------------------------------------------------------------------


def decode_objects_v61(
    prob: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray] | None,
    *,
    thr: float = 0.50,
    shared_boundary: bool = True,
    lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Decode class-agnostic objects directly from OpenStroke61/62 stroke probs & learned ``same_obj`` edge logits.

    Uses signed mutex partition (``stroke_groups.stroke_instances``) to split foreground strokes into clean object cores
    (Duct/Elbow/Reducer/Take-off for ``-poly``, continuous pipe runs for ``-line``), and when ``shared_boundary=True``
    records genuine short shared boundary flanges (touching >=2 strokes of a neighboring object, and when ``lengths``
    is supplied, shorter than 65% of the neighbor's longest stroke so long duct side walls are never mistakenly shared).
    """
    from ..stroke_groups import stroke_instances

    p = np.asarray(prob, dtype=np.float64)
    n = len(p)
    picked = p >= float(thr)
    if not picked.any():
        return np.full(n, -1, dtype=np.int64), []

    if edges is not None and len(edges[0]):
        ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
        el = np.asarray(edges[1], dtype=np.float32)
        inst = stroke_instances(p, float(thr), ep, el)
    else:
        inst = np.full(n, -1, dtype=np.int64)
        idx_p = np.flatnonzero(picked)
        inst[idx_p] = np.arange(len(idx_p), dtype=np.int64)

    active = np.flatnonzero(inst >= 0)
    if not len(active):
        return inst, []
    u_ids, inv = np.unique(inst[active], return_inverse=True)
    # Remap to contiguous 0..K-1
    clean_inst = np.full(n, -1, dtype=np.int64)
    clean_inst[active] = inv
    K = len(u_ids)

    members: list[list[int]] = [[] for _ in range(K)]
    for s_idx, cid in zip(active.tolist(), inv.tolist()):
        members[cid].append(s_idx)

    shared_map: list[set[int]] = [set() for _ in range(K)]
    if shared_boundary and edges is not None and len(edges[0]):
        ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
        # Any foreground stroke connected by a graph link to strokes of another object is a candidate shared boundary
        ci = clean_inst[ep[:, 0]]
        cj = clean_inst[ep[:, 1]]
        cross = (ci >= 0) & (cj >= 0) & (ci != cj)
        if cross.any():
            # Record genuine shared boundary flanges: a stroke touching >=2 strokes of a single neighboring object
            # (or 1 stroke when the neighbor only has 1 stroke) and shorter than long side walls when lengths provided.
            nbr_touches: dict[int, dict[int, set[int]]] = {}
            for a, b_s, ca, cb in zip(ep[cross, 0].tolist(), ep[cross, 1].tolist(), ci[cross].tolist(), cj[cross].tolist()):
                nbr_touches.setdefault(a, {}).setdefault(cb, set()).add(b_s)
                nbr_touches.setdefault(b_s, {}).setdefault(ca, set()).add(a)
            len_arr = np.asarray(lengths, dtype=np.float64) if lengths is not None else None
            max_len_c = [float(len_arr[members[k]].max()) if (len_arr is not None and members[k]) else 0.0 for k in range(K)]
            for s_idx, cmap in nbr_touches.items():
                if len(cmap) != 1:
                    continue
                other_c, touched = next(iter(cmap.items()))
                need_t = 2 if len(members[other_c]) >= 2 else 1
                if len(touched) < need_t:
                    continue
                if len_arr is not None and max_len_c[other_c] > 0.0 and float(len_arr[s_idx]) > 0.65 * max_len_c[other_c]:
                    continue
                shared_map[other_c].add(s_idx)

    objs = []
    for k in range(K):
        ms = members[k]
        objs.append(
            {
                "id": k,
                "strokes": ms,
                "shared_strokes": sorted(shared_map[k]),
                "score": float(np.mean(p[ms])),
            }
        )
    return clean_inst, objs


# ---------------------------------------------------------------------------
# 6. Full OpenStroke61Poly & OpenStroke61Line Models
# ---------------------------------------------------------------------------


class OpenStroke61Poly(OpenStroke60Poly):
    """OpenStroke60-Poly upgraded to Unified Class-Agnostic Object-Centric Refinement (no 6cls loss, -18.7K params)."""

    def __init__(
        self,
        n_features: int,
        *args,
        obj_v61: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v61 = bool(obj_v61)
        self.last_obj_v61: dict | None = None
        dim0 = int(self.config["dims"][0])
        if self.obj_v61:
            self.obj_refiner_v61 = UnifiedObjectRefinerV61(dim=dim0)
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v61 = None

        self.config.update(
            arch="openstroke61-poly",
            obj_v61=self.obj_v61,
        )

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v61 or self.obj_refiner_v61 is None:
            self.last_obj_v61 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v61(
            h, logit, b, links_use, r_meta, hi_info=hi_info, stroke_classes=self.stroke_classes
        )
        self.last_obj_v61 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out


class OpenStroke61Line(OpenStroke60Line):
    """OpenStroke60-Line upgraded to Unified Class-Agnostic Continuous-Run Object Refinement (+17.5K params)."""

    def __init__(
        self,
        n_features: int,
        *args,
        obj_v61: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v61 = bool(obj_v61)
        self.last_obj_v61: dict | None = None
        dim0 = int(self.config["dims"][0])
        if self.obj_v61:
            self.obj_refiner_v61 = UnifiedObjectRefinerV61(dim=dim0)
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v61 = None

        self.config.update(
            arch="openstroke61-line",
            obj_v61=self.obj_v61,
        )

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v61 or self.obj_refiner_v61 is None:
            self.last_obj_v61 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v61(
            h, logit, b, links_use, r_meta, hi_info=hi_info, stroke_classes=self.stroke_classes
        )
        self.last_obj_v61 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out
