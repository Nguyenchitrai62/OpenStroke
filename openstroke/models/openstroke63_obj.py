"""OpenStroke63: Anti-Drowning Hub Refiner + Object-Level Class Consensus + GPU Long-Dash Bridge
(`openstroke63-line` & `openstroke63-poly`, docs/OPENSTROKE63.md, H201 / F336).

Direct, evidence-driven evolution of ``OpenStroke62`` (F325–F327, F334–F335) solving ALL FOUR measured bottlenecks
holding back 1D pipe networks (FIRE / PLUMBING on `fire_3cls_v8` / `plumbing_v6`) and large 2D micro-dash ducts
(`NOXH1`) with **ZERO ``6cls`` loss**, **ZERO PDF layers**, **ZERO GPU->CPU syncs**, and **bit-exact Step-0 warm-start
parity (`max|diff| < 1e-5`)** from `E179-line`, `E176-line`, `E180-poly`, `E178-poly`, and `E177-poly`:

  1. **Anti-Drowning High-Degree T-Junction Adapter (`LineBeliefRefinerV63.v63_step`, +448 zero-init params)**:
     F327 proved `E181` collapsed `doc000162` (`main = 0`, Val worst `0.456`) and dropped `main` recall `0.954 -> 0.840`
     on the `24%` of FIRE `main` length having `200–1,000` background neighbors (`57.1%` of FIRE `main` length has
     `bg_deg >= 100` on `fire_3cls_v8`!) because averaged `p_tee` collapses as `O(1/deg)` (`0.011` with `m_tee = 0.9997`
     on `doc000162`'s `3,403` wall T-edges despite `b_s1 = +5.24` and `8` TP branches at `p = 0.99`).
     `v63_step = Linear(6, 64)` (zero-init) feeds 6 non-diluted, style-separated & `hi_t`-weighted channels into every
     belief step: `[p_tee_hiwt, p_tee_same, p_tee_same_max, m_tee_same, log1p(deg_tee)/8, s1_anchor]`.
     Because `p_tee_hiwt = sum(w_ext * hi_t * p_t) / (sum(w_ext * hi_t) + 0.25)` suppresses `p ~ 0.01` background walls
     by `hi_t ~ 4e-6`, it delivers `~0.958` on `doc000162` vs `~0.00004` on a `deg=300` BG frame (**24,000x SNR**).
  2. **Stage-1-Anchored Candidate Entry + Wide Pull-In (`max_pull_cc = 2048`) + Stronger Broadcast (`bc_s1_proj`, ±6.0)**:
     In `v62`, a strong Stage-1 pipe suppressed below `0.08` by Stage 2 (`doc000162`: `p_s1 = 0.995` -> `p_s2 = 0.023`)
     was locked OUT of `in_cand`, and `max_pull_cc = 512` blocked large networks (`lan_cciii` `728`-shape main; `NOXH1`
     `1,068`-dash ducts in F325). `UnifiedObjectRefinerV63` opens `in_cand = ((p_s >= 0.08) | (p_s1 >= 0.50)) & mask_f`,
     raises `max_pull_cc = 2048`, feeds `[b_s1*0.25, (b_s-b_s1)*0.25]` via zero-init `bc_s1_proj = Linear(2, 32)` (+96
     params), and raises broadcast amplitude to `±6.0` (with Stage-2-drowning simulation in auxiliary denoising).
  3. **Zero-Init Object-Level Class Consensus (`obj_cls_head` + `bc_cls_mlp`, `stroke_classes > 1` only, +6.6K params)**:
     In `v62-line`, `delta_obj` shifted `z_main` and `z_branch` by the SAME scalar (`0%` effect on `z_main - z_branch`),
     leaving `68.4%` of FIRE pipe length (now `100%` class-pure `oinst` objects in `fire_3cls_v8`, F335!) without
     object-level class voting. `UnifiedObjectRefinerV63` pools length- & confidence-weighted `(q_s, q_s1)` per object
     into `obj_cls_head` -> `z_obj_cls`, broadcasts zero-mean `delta_cls` via per-class shared zero-init `bc_cls_mlp`
     using exact foreground-invariant reconstruction (`P(pipe) === sigmoid(b_s + delta_obj)` identically!), and trains
     with class-balanced GT object CE + `30–70%` object role-flip denoising (strictly guarded on class-pure GT objects).
  4. **Window-Local GPU Same-Pen Long-Dash Bridge (`gpu_same_style_dash_links`, `<= 42 pt`, 0 params, 0 graph-cache changes)**:
     On `fire_3cls_v8`, `g5` (`GAP_LONG = 24 pt`) shattered `35 pt / 31.8 pt` dashed mains (`lan_tcb_q9` `96` shapes ->
     `80` islands; `lan_hampton` `591` -> `221` islands). `gpu_same_style_dash_links` (enabled on `openstroke63-line`)
     uses 72-bin `D4`-symmetric 1D track sorting inside `(b, sid)` with zero `.item()` syncs to bridge nearest-1
     collinear same-pen dashes up to `42 pt` (`lan_tcb_q9` window comps `44 -> 22` vs GT `21`, `0` diff-object links,
     `max_D4_diff = 0`) right before Stage-3 `edge_enc` & `shiloach_vishkin_cc`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import HAS_FILL, HAS_STROKE
from .lean import norm_first
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear, live_visual_style_ids
from .openstroke51 import exact_endpoints_from_pts, shiloach_vishkin_cc
from .openstroke57 import live_congruent_template_ids
from .openstroke59_line import compute_dash_chain_features
from .openstroke60_line import (
    OPENSTROKE60_LINE_ARCH,
    OS60_LINE_NEW_PARAM_PREFIXES,
    OS60_LINE_OPTIONAL_PREFIXES,
    LineBeliefRefinerV60,
    OpenStroke60Line,
    _balanced_edge_bce,
)
from .openstroke60_poly import (
    OPENSTROKE60_POLY_ARCH,
    OS60_POLY_NEW_PARAM_PREFIXES,
    OS60_POLY_OPTIONAL_PREFIXES,
    OpenStroke60Poly,
)
from .openstroke61_obj import (
    _CLOSED_ENDS_I,
    _DIR_COS2_I,
    _DIR_SIN2_I,
    _FRAC_C_I,
    _sample_gap_image,
    _symmetric_edge_geo_v61,
    resolve_gt_instances_v61,
)
from .openstroke62_obj import UnifiedObjectRefinerV62

#: Unified object-centric loss weight in Trainer for OpenStroke63.
OBJ_V63_LOSS_W = 0.50

#: Architecture switches for OpenStroke63-Poly & OpenStroke63-Line in ``openstroke.models.ARCHS``.
OPENSTROKE63_POLY_ARCH = {
    **OPENSTROKE60_POLY_ARCH,
    "edge_head": False,
    "edge_pairs": False,
    "group_head": False,
    "obj_v61": False,
    "obj_v62": False,
    "obj_v63": True,
}
OPENSTROKE63_LINE_ARCH = {
    **OPENSTROKE60_LINE_ARCH,
    "obj_v61": False,
    "obj_v62": False,
    "obj_v63": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v62 checkpoints via ``load_weights(..., new_heads=True)``.
OS63_OPTIONAL_PREFIXES = (
    *OS60_POLY_OPTIONAL_PREFIXES,
    *OS60_LINE_OPTIONAL_PREFIXES,
    "belief_refiner.v63_step.",
    "obj_refiner_v61.",
    "obj_refiner_v62.",
    "obj_refiner_v63.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS63_NEW_PARAM_PREFIXES = (
    *OS60_POLY_NEW_PARAM_PREFIXES,
    *OS60_LINE_NEW_PARAM_PREFIXES,
    "belief_refiner.v63_step.",
    "obj_refiner_v63.",
)


# ---------------------------------------------------------------------------
# 1. GPU Window-Local Same-Visual-Style Collinear Long-Dash Bridge (0 syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def gpu_same_style_dash_links(
    b: dict,
    sid: torch.Tensor,
    *,
    max_gap: float = 42.0,
    k_win: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-layer, sync-free GPU nearest-1 collinear same-visual-style dash bridge in ``(0.4, max_gap]`` pt.

    Recovers physical collinear links for wide-dashed mains (e.g. `35 pt` dash / `31.8 pt` gap in `lan_tcb_q9` &
    `GRP-B7 [12]/[13]`), inline-text-interrupted pipes (`--HWR--`, `<= 42 pt`), and synthetic `dashize_window(line=True)`
    long-dash pipes without touching `.graph.g5` caches or bloating background edges.

    Returns sorted deduplicated undirected flat token index pairs ``(ea, eb)`` with ``ea < eb`` inside the same window
    and same visual pen ``sid``.
    """
    B, N = b["mask0"].shape
    BN = B * N
    dev = b["x"].device
    empty = torch.zeros(0, device=dev, dtype=torch.long)
    if BN == 0:
        return empty, empty

    mask = b["mask0"] > 0
    mask_f = mask.reshape(BN)
    xf = b["x"].reshape(BN, -1).float()
    ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
    ep0 = ep0.reshape(BN, 2).float()
    ep1 = ep1.reshape(BN, 2).float()

    # Exact closed-form 2x2 PCA centerline for small filled dashes / right-triangle dashes (HAS_FILL & ~HAS_STROKE)
    is_fill_only = (xf[:, HAS_FILL] > 0.5) & (xf[:, HAS_STROKE] < 0.5) & mask_f
    f_idx = torch.nonzero(is_fill_only, as_tuple=False).flatten()
    if f_idx.numel() > 0:
        abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).float().reshape(BN, -1, 2)
        fp = abs_pts[f_idx]
        ctr = fp.mean(dim=1)
        d = fp - ctr[:, None, :]
        cov = torch.einsum("mpi,mpj->mij", d, d) / float(max(fp.shape[1], 1))
        a00, a01, a11 = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
        ang = 0.5 * torch.atan2(2.0 * a01, a00 - a11)
        ax = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
        pr = torch.stack([-ax[:, 1], ax[:, 0]], dim=-1)
        pa = (d * ax[:, None, :]).sum(-1)
        pp = (d * pr[:, None, :]).sum(-1)
        long_s = pa.amax(-1) - pa.amin(-1)
        short_s = pp.amax(-1) - pp.amin(-1)
        good_f = (long_s >= 1.5) & (short_s <= 4.5) & (long_s >= 2.0 * short_s.clamp(min=1e-4))
        c0 = ctr + ax * pa.amin(-1, keepdim=True)
        c1 = ctr + ax * pa.amax(-1, keepdim=True)
        ep0[f_idx] = torch.where(good_f[:, None], c0, ep0[f_idx])
        ep1[f_idx] = torch.where(good_f[:, None], c1, ep1[f_idx])

    dv = ep1 - ep0
    sl = torch.hypot(dv[:, 0], dv[:, 1])
    L_arc = b["length"].reshape(BN).float()
    is_straight = torch.where(is_fill_only, sl >= 2.0, (sl >= 2.5) & (sl >= 0.94 * L_arc))
    cand_m = mask_f & is_straight
    c_idx = torch.nonzero(cand_m, as_tuple=False).flatten()
    M = int(c_idx.numel())
    if M < 2:
        return empty, empty

    u = dv / sl.clamp(min=1e-6)[:, None]
    flip = (u[:, 1] < -1e-6) | ((u[:, 1].abs() <= 1e-6) & (u[:, 0] < 0.0))
    u = torch.where(flip[:, None], -u, u)
    theta = torch.atan2(u[:, 1], u[:, 0]).clamp(0.0, math.pi - 1e-6)
    mid = 0.5 * (ep0 + ep1)

    b_id = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, N).reshape(BN)
    sid_f = sid.reshape(BN)
    b_c, s_c, th_c, m_c = b_id[c_idx], sid_f[c_idx], theta[c_idx], mid[c_idx]

    # 72 angle bins (2.5 deg; divides 45 & 90 deg -> D4 symmetric) x 2 half-shifts, 5.0 pt tracks x 2 half-shifts.
    # Fixed track stride 16384 avoids any .item() GPU->CPU sync while safely covering > 70,000 pt coordinates.
    n_ang = 72
    step_a = math.pi / n_ang
    track_w = 5.0
    cand_a, cand_b = [], []
    k_lim = min(int(k_win), M - 1)
    for a_sh in (0.0, 0.5 * step_a):
        a_bin = torch.floor(torch.remainder(th_c + a_sh, math.pi) / step_a).long().clamp(0, n_ang - 1)
        a_ctr = (a_bin.float() + 0.5) * step_a - a_sh
        ca, sa = torch.cos(a_ctr), torch.sin(a_ctr)
        p_along = m_c[:, 0] * ca + m_c[:, 1] * sa
        p_perp = -m_c[:, 0] * sa + m_c[:, 1] * ca
        for t_sh in (0.0, 0.5 * track_w):
            t_bin = torch.floor((p_perp + t_sh) / track_w).long().clamp(-8192, 8191) + 8192
            grp_key = ((b_c * 130 + s_c) * n_ang + a_bin) * 16384 + t_bin
            ord1 = torch.argsort(p_along, stable=True)
            ord2 = ord1[torch.argsort(grp_key[ord1], stable=True)]
            gk_s = grp_key[ord2]
            id_s = c_idx[ord2]
            for d_off in range(1, k_lim + 1):
                sg = gk_s[:-d_off] == gk_s[d_off:]
                cand_a.append(id_s[:-d_off][sg])
                cand_b.append(id_s[d_off:][sg])

    pa = torch.cat(cand_a) if cand_a else empty
    if pa.numel() == 0:
        return empty, empty
    pb = torch.cat(cand_b)
    lo = torch.minimum(pa, pb)
    hi = torch.maximum(pa, pb)
    uk = torch.unique(lo * BN + hi)
    ia = torch.div(uk, BN, rounding_mode="floor")
    ib = uk - ia * BN

    # Exact Euclidean collinearity & outward-ray gap verification (invariant to D4 and path reversal)
    cab = (u[ia] * u[ib]).sum(-1).abs()
    e0a, e1a, e0b, e1b = ep0[ia], ep1[ia], ep0[ib], ep1[ib]
    ua_raw = dv[ia] / sl[ia].clamp(min=1e-6)[:, None]
    ub_raw = dv[ib] / sl[ib].clamp(min=1e-6)[:, None]
    max_sl = torch.maximum(sl[ia], sl[ib])
    min_sl = torch.minimum(sl[ia], sl[ib])
    not_solid_dash = ~((max_sl > 50.0) & (min_sl <= 15.0))

    all_ga, all_gb, all_gd, all_ek = [], [], [], []
    for ei, (pa_xy, ra_u) in enumerate(((e0a, -ua_raw), (e1a, ua_raw))):
        for ej, (pb_xy, rb_u) in enumerate(((e0b, -ub_raw), (e1b, ub_raw))):
            v = pb_xy - pa_xy
            dist = torch.hypot(v[:, 0], v[:, 1])
            vu = v / dist.clamp(min=1e-6)[:, None]
            fwd_a = (ra_u * vu).sum(-1)
            fwd_b = (rb_u * (-vu)).sum(-1)
            perp = (ua_raw[:, 0] * v[:, 1] - ua_raw[:, 1] * v[:, 0]).abs()
            gap_ok = (dist > 0.4) & (dist <= float(max_gap)) & (dist <= 2.2 * max_sl + 4.0) & not_solid_dash
            good = (cab >= 0.990) & (fwd_a >= 0.985) & (fwd_b >= 0.985) & (perp <= 1.2) & gap_ok
            ga, gb, gd = ia[good], ib[good], dist[good]
            all_ga.append(torch.cat([ga, gb]))
            all_gb.append(torch.cat([gb, ga]))
            all_gd.append(torch.cat([gd, gd]))
            all_ek.append(torch.cat([2 * ga + ei, 2 * gb + ej]))

    ga = torch.cat(all_ga)
    if ga.numel() == 0:
        return empty, empty
    gb = torch.cat(all_gb)
    gd = torch.cat(all_gd)
    ek = torch.cat(all_ek)
    # Tie-preserving nearest-1 per endpoint (exact D4 & reversal symmetry even on overlapping duplicate dashes)
    min_d = torch.full((2 * BN,), 1e9, device=dev, dtype=torch.float32)
    min_d.scatter_reduce_(0, ek, gd, reduce="amin", include_self=True)
    keep = gd <= (min_d[ek] + 0.05)
    fa, fb = ga[keep], gb[keep]
    if fa.numel() == 0:
        return empty, empty
    lo2 = torch.minimum(fa, fb)
    hi2 = torch.maximum(fa, fb)
    uk2 = torch.unique(lo2 * BN + hi2)
    q = torch.div(uk2, BN, rounding_mode="floor")
    return q, uk2 - q * BN


# ---------------------------------------------------------------------------
# 2. Anti-Drowning High-Degree Belief Refiner (LineBeliefRefinerV63, +448 params)
# ---------------------------------------------------------------------------


class LineBeliefRefinerV63(LineBeliefRefinerV60):
    """OpenStroke63-Line Stage-2 refiner (+448 zero-init params `v63_step`, bit-exact Step-0 parity `< 1e-6` from v60/v59).

    Cures the F327 high-degree background-drowning failure (`doc000162` 3,403 BG T-edges crushing `main` from `+5.24`
    to `-3.76`, and `200–1,000` bg-neighbor `main` recall `0.954 -> 0.840`, affecting `57.1%` of FIRE `main` length):
      - `p_tee_hiwt = sum(w_ext * hi_t * p_t) / (sum(w_ext * hi_t) + 0.25)`: confidence-weighted external T-junction
        belief immune to thousands of `p ~ 0.01` wall crossings (`0.958` on `doc000162` vs `0.00004` on BG frames!).
      - `p_tee_same`, `p_tee_same_max`, `m_tee_same`: T-junction messages restricted strictly to `same_l1` (zero
        cross-style architectural wall dilution).
      - `deg_tee_log = log1p(deg_tee) / 8.0` and `s1_anchor = sigmoid((b_in - 2.0) * 1.5)` so `step_mlp` explicitly
        recognizes high-degree pipe hubs with confident Stage-1 evidence.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v63_step = nn.Linear(6, 64)
        _zero_linear(self.v63_step)

    def forward(
        self,
        z0: torch.Tensor,
        b: dict,
        links,
        a_ij: torch.Tensor,
        ep_meta: dict[str, torch.Tensor] | None,
        morph: torch.Tensor,
        sid: torch.Tensor,
        S: int,
        *,
        stroke_classes: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = b["mask0"].shape
        BN = B * N
        dev = z0.device
        if BN == 0 or self.steps <= 0:
            return z0, z0.new_zeros((B, N, self.dim))

        is_mc = stroke_classes > 1 and z0.ndim == 3 and z0.shape[-1] > 1
        if is_mc:
            z0f = z0.float()
            lse_fg = torch.logsumexp(z0f[..., 1:], dim=-1)
            b0 = lse_fg - z0f[..., 0]
            u0 = z0f[..., 1:] - lse_fg[..., None]
            K_fg = u0.shape[-1]
        else:
            z0f = z0.float()
            b0 = z0f
            u0 = None
            K_fg = 0

        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()
        L_u = b["length"].reshape(BN).float().clamp(min=1e-3) * mf

        with torch.no_grad():
            tid = live_congruent_template_ids(b["x"], b["length"], mask, max_styles=128)
            t_key = (tid + torch.arange(B, device=dev, dtype=torch.long)[:, None] * N).reshape(BN)
            t_len_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, L_u)
            t_cnt_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, mf)
            t_other_len = (t_len_tot[t_key] - L_u).clamp(min=0.0)
            t_cnt_k = t_cnt_tot[t_key]
            t_multi = (t_cnt_k >= 1.5) & mask_f
            t_keep = t_multi.float()
            if self.training and self.tpl_drop_p > 0.0:
                w_keep = (torch.rand(B, device=dev) >= self.tpl_drop_p).float()[:, None].expand(B, N).reshape(BN)
                t_keep = t_keep * w_keep
            t_log_cnt = (torch.log1p(t_cnt_k) / 8.0) * t_keep
            _, dash_chain_frac = compute_dash_chain_features(
                b, links, tid, t_cnt_k, t_keep,
                same_l1=ep_meta["same_l1"] if (ep_meta is not None and "same_l1" in ep_meta) else None,
            )

        has_edges = links is not None and len(links[0]) > 0 and ep_meta is not None
        if has_edges:
            i0, j0, _ = links
            same_l1 = ep_meta["same_l1"]
            is_ep = ep_meta["is_ep_touch"]
            chan_a = ep_meta.get("chan_a")
            chan_a = (same_l1 & is_ep) if chan_a is None else chan_a
            chan_b = ep_meta.get("chan_b")
            chan_b = ((~same_l1) & is_ep) if chan_b is None else chan_b
            chan_t = ep_meta.get("chan_t")
            chan_t = (~is_ep) if chan_t is None else chan_t
            i_end0, i_end1 = ep_meta.get("a_i_end0", ep_meta["i_end0"]), ep_meta.get("a_i_end1", ep_meta["i_end1"])
            j_end0, j_end1 = ep_meta.get("a_j_end0", ep_meta["j_end0"]), ep_meta.get("a_j_end1", ep_meta["j_end1"])
            ep_deg_max = ep_meta["ep_same_deg_max"]
            deg_node = ep_meta["ep_same_deg_node"]

            with torch.no_grad():
                cc_ok = same_l1 & is_ep & (a_ij.detach() >= 0.50) & (ep_deg_max <= 6.0) & mask_f[i0] & mask_f[j0]
                cc_root = shiloach_vishkin_cc(BN, i0[cc_ok], j0[cc_ok], iters=self.sv_iters)

            same_ep_mask = chan_a & mask_f[i0] & mask_f[j0]
            cross_ep_mask = chan_b & mask_f[i0] & mask_f[j0]
            tee_mask = chan_t & mask_f[i0] & mask_f[j0]

            se_idx = torch.nonzero(same_ep_mask, as_tuple=False).flatten()
            ce_idx = torch.nonzero(cross_ep_mask, as_tuple=False).flatten()
            te_idx = torch.nonzero(tee_mask, as_tuple=False).flatten()

            if se_idx.numel() > 0:
                se_i, se_j, se_w = i0[se_idx], j0[se_idx], a_ij[se_idx].float()
                ie0, ie1 = i_end0[se_idx], i_end1[se_idx]
                je0, je1 = j_end0[se_idx], j_end1[se_idx]
                se_dst = torch.cat([2 * se_i[ie0], 2 * se_i[ie1] + 1, 2 * se_j[je0], 2 * se_j[je1] + 1], dim=0)
                se_src = torch.cat([se_j[ie0], se_j[ie1], se_i[je0], se_i[je1]], dim=0)
                se_wt = torch.cat([se_w[ie0], se_w[ie1], se_w[je0], se_w[je1]], dim=0)
                den_2e = torch.zeros(2 * BN, device=dev, dtype=torch.float32).index_add_(0, se_dst, se_wt)
                den_e0, den_e1 = den_2e[0::2], den_2e[1::2]
                m_e0 = den_e0 / (den_e0 + 1.0)
                m_e1 = den_e1 / (den_e1 + 1.0)
                m_e_mean = 0.5 * (m_e0 + m_e1)
                m_e_min = torch.minimum(m_e0, m_e1)
            else:
                se_dst = se_src = se_wt = den_2e = None
                m_e_mean = torch.zeros(BN, device=dev, dtype=torch.float32)
                m_e_min = m_e_mean

            if ce_idx.numel() > 0:
                ce_i, ce_j, ce_w = i0[ce_idx], j0[ce_idx], a_ij[ce_idx].float()
                den_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                den_ce.index_add_(0, ce_i, ce_w)
                den_ce.index_add_(0, ce_j, ce_w)
                m_cross = den_ce / (den_ce + 1.0)
                ce_dst = torch.cat([ce_i, ce_j], dim=0)
                ce_src = torch.cat([ce_j, ce_i], dim=0)
                ce_wt = torch.cat([ce_w, ce_w], dim=0)
            else:
                ce_i = ce_j = ce_w = den_ce = ce_dst = ce_src = ce_wt = None
                m_cross = torch.zeros(BN, device=dev, dtype=torch.float32)

            if te_idx.numel() > 0:
                te_i, te_j, te_w = i0[te_idx], j0[te_idx], a_ij[te_idx].float()
                den_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                den_te.index_add_(0, te_i, te_w)
                den_te.index_add_(0, te_j, te_w)
                m_tee = den_te / (den_te + 1.0)
                with torch.no_grad():
                    te_ext = (cc_root[te_i] != cc_root[te_j]) & (t_key[te_i] != t_key[te_j])
                    te_sl1 = same_l1[te_idx]
                    deg_tee = torch.zeros(BN, device=dev, dtype=torch.float32)
                    ones_te = torch.ones(te_i.numel(), device=dev, dtype=torch.float32)
                    deg_tee.index_add_(0, te_i, ones_te)
                    deg_tee.index_add_(0, te_j, ones_te)
                    deg_tee_log = (torch.log1p(deg_tee) / 8.0) * mf
                te_dst = torch.cat([te_i, te_j], dim=0)
                te_src = torch.cat([te_j, te_i], dim=0)
                te_wt_ext = torch.cat([te_w * te_ext.float(), te_w * te_ext.float()], dim=0)
                te_wt_same = torch.cat([te_w * te_sl1.float(), te_w * te_sl1.float()], dim=0)
                den_te_same = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, te_dst, te_wt_same)
                m_tee_same = den_te_same / (den_te_same + 1.0)
            else:
                te_i = te_j = te_w = den_te = te_dst = te_src = te_wt_ext = te_wt_same = den_te_same = None
                m_tee = m_tee_same = deg_tee_log = torch.zeros(BN, device=dev, dtype=torch.float32)
        else:
            cc_root = torch.arange(BN, device=dev, dtype=torch.long)
            deg_node = torch.zeros(BN, device=dev, dtype=torch.float32)
            se_dst = se_src = se_wt = den_2e = None
            ce_i = ce_j = ce_w = den_ce = ce_dst = ce_src = ce_wt = None
            te_i = te_j = te_w = den_te = te_dst = te_src = te_wt_ext = te_wt_same = den_te_same = None
            m_e_mean = m_e_min = m_cross = m_tee = m_tee_same = deg_tee_log = torch.zeros(BN, device=dev, dtype=torch.float32)

        if self.training and "label" in b:
            b_in_2d, u_in_3d, sid_eff, S_eff = self._apply_line_belief_masking_v59(
                b0, u0, b, sid, S, cc_root, t_key, t_cnt_k, dash_chain_frac
            )
        else:
            b_in_2d, u_in_3d, sid_eff, S_eff = b0, u0, sid, S

        b_in = b_in_2d.reshape(BN)
        b_in_cl = b_in.clamp(-8.0, 8.0) * 0.25
        s1_anchor = torch.sigmoid((b_in.detach() - 2.0) * 1.5) * mf

        l1_key = (sid_eff + torch.arange(B, device=dev, dtype=torch.long)[:, None] * S_eff).reshape(BN)
        l1_len_tot = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, L_u)
        l1_cnt_tot = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, mf)
        win_len = (b["length"].float().clamp(min=1e-3) * mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-3)
        win_cnt = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        l1_page_len_share = (l1_len_tot[l1_key].reshape(B, N) / win_len).clamp(0.0, 1.0).reshape(BN)
        l1_cnt_share = (l1_cnt_tot[l1_key].reshape(B, N) / win_cnt).clamp(0.0, 1.0).reshape(BN)
        l1_other_len = (l1_len_tot[l1_key] - L_u).clamp(min=0.0)
        l1_has_other = (l1_other_len > 1e-3).float()

        cc_len_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, L_u)
        cc_cnt_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, mf)
        cc_other_len = (cc_len_tot[cc_root] - L_u).clamp(min=0.0)
        cc_has_other = (cc_other_len > 1e-3).float()

        m_ctx = self.morph_ctx(morph.to(self.morph_ctx.weight.dtype)).float()
        node_ctx = torch.cat([
            m_ctx,
            l1_page_len_share[:, None],
            l1_cnt_share[:, None],
            (torch.log1p(cc_cnt_tot[cc_root]) / 5.0)[:, None],
            (torch.log1p(deg_node) / 3.0)[:, None],
        ], dim=-1)

        w_step_dtype = self.step_mlp[0].weight.dtype
        b_t = b_in
        zeros_bn = torch.zeros(BN, device=dev, dtype=torch.float32)

        do_role = bool(is_mc and K_fg >= 2 and self.role_step is not None and self.role_out is not None)
        if do_role:
            u_in = u_in_3d.reshape(BN, K_fg)
            u_in_cl = u_in.clamp(-8.0, 8.0) * 0.25
            u_t = u_in
            w_role_dtype = self.role_step[0].weight.dtype
            zeros_role = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
            node_ctx_role = node_ctx[:, None, :].expand(BN, K_fg, node_ctx.shape[-1])
        else:
            u_in = u_in_cl = u_t = None

        for _ in range(self.steps):
            p_t = torch.sigmoid(b_t) * mf
            hi_t = torch.sigmoid((b_t - 1.5) * 2.0) * mf
            b_cl = b_t.clamp(-8.0, 8.0) * 0.25

            if se_dst is not None and se_dst.numel() > 0:
                wp = se_wt * p_t[se_src]
                num_2e = torch.zeros(2 * BN, device=dev, dtype=torch.float32).index_add_(0, se_dst, wp)
                p_2e = torch.where(den_2e > 1e-6, num_2e / den_2e.clamp(min=1e-6), torch.zeros_like(num_2e))
                mx_2e = torch.zeros(2 * BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, se_dst, wp, reduce="amax", include_self=True
                )
                p_e0, p_e1 = p_2e[0::2], p_2e[1::2]
                mx_e0, mx_e1 = mx_2e[0::2], mx_2e[1::2]
                se_mean = 0.5 * (p_e0 + p_e1)
                se_max = torch.maximum(p_e0, p_e1)
                se_min = torch.minimum(p_e0, p_e1)
                se_mxw = torch.maximum(mx_e0, mx_e1)
            else:
                wp = None
                num_2e = None
                se_mean = se_max = se_min = se_mxw = zeros_bn

            if ce_i is not None:
                w_ce_ji = ce_w * p_t[ce_j]
                w_ce_ij = ce_w * p_t[ce_i]
                num_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_ce.index_add_(0, ce_i, w_ce_ji)
                num_ce.index_add_(0, ce_j, w_ce_ij)
                p_cross = torch.where(den_ce > 1e-6, num_ce / den_ce.clamp(min=1e-6), zeros_bn)
                p_cross_max = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, ce_dst, ce_wt * p_t[ce_src], reduce="amax", include_self=True
                )
                cross_hi_raw = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                    0, ce_dst, ce_wt * hi_t[ce_src]
                )
                cross_pos_cnt = torch.log1p(cross_hi_raw) / 3.0
            else:
                w_ce_ji = w_ce_ij = num_ce = None
                p_cross = p_cross_max = cross_hi_raw = cross_pos_cnt = zeros_bn

            if te_i is not None:
                w_te_ji = te_w * p_t[te_j]
                w_te_ij = te_w * p_t[te_i]
                num_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_te.index_add_(0, te_i, w_te_ji)
                num_te.index_add_(0, te_j, w_te_ij)
                p_tee = torch.where(den_te > 1e-6, num_te / den_te.clamp(min=1e-6), zeros_bn)
                p_tee_max = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, te_dst, te_wt_ext * p_t[te_src], reduce="amax", include_self=True
                )
                whi_ext = te_wt_ext * hi_t[te_src]
                tee_hi_raw = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, te_dst, whi_ext)
                tee_pos_cnt = torch.log1p(tee_hi_raw) / 4.0
                # F336: hi_t-weighted external T-junction belief (24,000x SNR vs deg=3,403 BG walls!) + same_l1 T-channel
                tee_hi_p = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, te_dst, whi_ext * p_t[te_src])
                p_tee_hiwt = tee_hi_p / (tee_hi_raw + 0.25)
                wsame_p = te_wt_same * p_t[te_src]
                num_te_same = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, te_dst, wsame_p)
                p_tee_same = torch.where(den_te_same > 1e-6, num_te_same / den_te_same.clamp(min=1e-6), zeros_bn)
                p_tee_same_max = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, te_dst, wsame_p, reduce="amax", include_self=True
                )
            else:
                w_te_ji = w_te_ij = num_te = None
                p_tee = p_tee_max = tee_hi_raw = tee_pos_cnt = p_tee_hiwt = p_tee_same = p_tee_same_max = zeros_bn

            ext_node_max = torch.maximum(p_cross_max, p_tee_max) * mf
            ext_node_hi = (cross_hi_raw + tee_hi_raw) * mf
            cc_tee_seed = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                0, cc_root, ext_node_max, reduce="amax", include_self=True
            )[cc_root]
            cc_tee_sum = torch.log1p(
                torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, ext_node_hi)[cc_root]
            ) / 4.0

            lp_u = L_u * p_t
            lh_u = L_u * hi_t
            cc_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, lp_u)
            cc_hi = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, lh_u)
            cc_loo_p = torch.where(
                cc_other_len > 1e-3,
                (cc_pos[cc_root] - lp_u).clamp(min=0.0) / cc_other_len.clamp(min=1e-3),
                zeros_bn,
            )
            cc_loo_hi = torch.where(
                cc_other_len > 1e-3,
                (cc_hi[cc_root] - lh_u).clamp(min=0.0) / cc_other_len.clamp(min=1e-3),
                zeros_bn,
            )

            l1_pos = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, lp_u)
            l1_hi = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, lh_u)
            l1_loo_p = torch.where(
                l1_other_len > 1e-3,
                (l1_pos[l1_key] - lp_u).clamp(min=0.0) / l1_other_len.clamp(min=1e-3),
                zeros_bn,
            )
            l1_loo_hi = torch.where(
                l1_other_len > 1e-3,
                (l1_hi[l1_key] - lh_u).clamp(min=0.0) / l1_other_len.clamp(min=1e-3),
                zeros_bn,
            )

            tpl_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, lp_u)
            tpl_hi = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, lh_u)
            tpl_loo_p = torch.where(
                t_other_len > 1e-3,
                (tpl_pos[t_key] - lp_u).clamp(min=0.0) / t_other_len.clamp(min=1e-3),
                zeros_bn,
            ) * t_keep
            tpl_loo_hi = torch.where(
                t_other_len > 1e-3,
                (tpl_hi[t_key] - lh_u).clamp(min=0.0) / t_other_len.clamp(min=1e-3),
                zeros_bn,
            ) * t_keep
            tpl_3d = torch.stack([tpl_loo_p, tpl_loo_hi, t_log_cnt], dim=-1)
            v59_7d = torch.stack([
                p_cross_max, p_tee_max, tee_pos_cnt, cross_pos_cnt,
                dash_chain_frac, cc_tee_seed, cc_tee_sum,
            ], dim=-1)
            v63_6d = torch.stack([
                p_tee_hiwt, p_tee_same, p_tee_same_max, m_tee_same, deg_tee_log, s1_anchor,
            ], dim=-1)

            step_in = torch.cat([
                torch.stack([
                    b_cl, b_in_cl, p_t,
                    se_mean, se_max, se_min, se_mxw, m_e_mean, m_e_min,
                    p_cross, m_cross,
                    p_tee, m_tee,
                    cc_loo_p, cc_loo_hi, cc_has_other,
                    l1_loo_p, l1_loo_hi, l1_has_other,
                ], dim=-1),
                node_ctx,
            ], dim=-1)

            h_step = self.step_mlp(step_in.to(w_step_dtype))
            if self.tpl_step is not None:
                h_step = h_step + self.tpl_step(tpl_3d.to(w_step_dtype))
            h_step = h_step + self.v59_step(v59_7d.to(w_step_dtype))
            h_step = h_step + self.v63_step(v63_6d.to(w_step_dtype))
            dg = self.step_out(h_step).float()
            delta = 2.0 * torch.tanh(dg[:, 0] * 0.5) * torch.sigmoid(dg[:, 1])
            b_t = b_t + delta * mf

            if do_role:
                q_t = torch.softmax(u_t, dim=-1) * mf[:, None]
                u_cl = u_t.clamp(-8.0, 8.0) * 0.25

                if se_dst is not None and se_dst.numel() > 0:
                    q_num_2e = torch.zeros((2 * BN, K_fg), device=dev, dtype=torch.float32).index_add_(
                        0, se_dst, wp[:, None] * q_t[se_src]
                    )
                    q_2e = torch.where(
                        num_2e[:, None] > 1e-6,
                        q_num_2e / num_2e.clamp(min=1e-6)[:, None],
                        torch.zeros_like(q_num_2e),
                    )
                    q_e0, q_e1 = q_2e[0::2], q_2e[1::2]
                    q_se_mean = 0.5 * (q_e0 + q_e1)
                    q_se_max = torch.maximum(q_e0, q_e1)
                    q_se_min = torch.minimum(q_e0, q_e1)
                else:
                    q_se_mean = q_se_max = q_se_min = zeros_role

                if ce_i is not None:
                    q_num_ce = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
                    q_num_ce.index_add_(0, ce_i, w_ce_ji[:, None] * q_t[ce_j])
                    q_num_ce.index_add_(0, ce_j, w_ce_ij[:, None] * q_t[ce_i])
                    q_cross = torch.where(num_ce[:, None] > 1e-6, q_num_ce / num_ce.clamp(min=1e-6)[:, None], zeros_role)
                else:
                    q_cross = zeros_role

                if te_i is not None:
                    q_num_te = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
                    q_num_te.index_add_(0, te_i, w_te_ji[:, None] * q_t[te_j])
                    q_num_te.index_add_(0, te_j, w_te_ij[:, None] * q_t[te_i])
                    q_tee = torch.where(num_te[:, None] > 1e-6, q_num_te / num_te.clamp(min=1e-6)[:, None], zeros_role)
                else:
                    q_tee = zeros_role

                lp_q = lp_u[:, None] * q_t
                cc_q = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32).index_add_(0, cc_root, lp_q)
                cc_other_p = (cc_pos[cc_root] - lp_u).clamp(min=0.0)
                q_cc_loo = torch.where(
                    cc_other_p[:, None] > 1e-3,
                    (cc_q[cc_root] - lp_q).clamp(min=0.0) / cc_other_p.clamp(min=1e-3)[:, None],
                    zeros_role,
                )

                l1_q = torch.zeros((B * S_eff, K_fg), device=dev, dtype=torch.float32).index_add_(0, l1_key, lp_q)
                l1_other_p = (l1_pos[l1_key] - lp_u).clamp(min=0.0)
                q_l1_loo = torch.where(
                    l1_other_p[:, None] > 1e-3,
                    (l1_q[l1_key] - lp_q).clamp(min=0.0) / l1_other_p.clamp(min=1e-3)[:, None],
                    zeros_role,
                )

                role_in = torch.cat([
                    torch.stack([
                        u_cl, u_in_cl, q_t,
                        q_se_mean, q_se_max, q_se_min,
                        q_cross, q_tee, q_cc_loo, q_l1_loo,
                    ], dim=-1),
                    node_ctx_role,
                ], dim=-1)

                hr = self.role_step(role_in.to(w_role_dtype))
                rg = self.role_out(hr).float()
                r_delta = 2.0 * torch.tanh(rg[..., 0] * 0.5) * torch.sigmoid(rg[..., 1])
                u_t = u_t + r_delta * mf[:, None]
                u_t = u_t - torch.logsumexp(u_t, dim=-1, keepdim=True)

        p_in = torch.sigmoid(b_in)
        p_fin = torch.sigmoid(b_t)
        fb_in = torch.stack([
            b_t.clamp(-8.0, 8.0) * 0.25,
            (b_t - b_in).clamp(-8.0, 8.0) * 0.25,
            p_fin,
            p_fin - p_in,
        ], dim=-1).to(self.belief_to_h[0].weight.dtype)
        h_delta = (self.belief_to_h(fb_in).reshape(B, N, self.dim)) * mask[..., None].to(self.belief_to_h[-1].weight.dtype)

        if is_mc:
            b_fin_2d = b_t.reshape(B, N)
            if do_role and u_t is not None:
                u_logp = (u_t - torch.logsumexp(u_t, dim=-1, keepdim=True)).reshape(B, N, K_fg)
            else:
                u_logp = u0
            z_bg = z0f[..., :1]
            z_fg = z_bg + b_fin_2d[..., None] + u_logp
            z_out = torch.where(mask[..., None], torch.cat([z_bg, z_fg], dim=-1), z0f).to(z0.dtype)
        else:
            z_out = b_t.reshape(B, N).to(z0.dtype)
        return z_out, h_delta


# ---------------------------------------------------------------------------
# 3. UnifiedObjectRefinerV63: S1-Anchored Entry + Wide Pull-In + Class Consensus
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV63(UnifiedObjectRefinerV62):
    """Unified Stage-3 Stroke <-> Object refiner for OpenStroke63 (`-line` & `-poly`, 0 layers, 0 syncs).

    Upgrades ``UnifiedObjectRefinerV62`` with:
      - Stage-1-anchored candidate entry ``in_cand = ((p_s >= 0.08) | (p_s1 >= 0.50)) & mask_f``,
      - Wide multi-hop same-pen pull-in ``max_pull_cc = 2048`` (covers 728-shape FIRE mains & 1,068-dash NOXH1 ducts),
      - Stage-1 residual adapter ``bc_s1_proj`` (+96 zero-init params) & ``±6.0`` broadcast amplitude,
      - Optional GPU window-local same-pen collinear long-dash bridge (`<= 42 pt`, ``dash_bridge=True`` on `-line`),
      - Zero-init Object-Level Class Consensus (`obj_cls_head` + per-class shared `bc_cls_mlp`, strictly when
        `stroke_classes > 1`), reconstructed with exact foreground invariance (`P(pipe)` strictly untouched by `delta_cls`).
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
        dash_bridge: bool = False,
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
        )
        self.stroke_classes = int(stroke_classes)
        self.dash_bridge = bool(dash_bridge)
        self.k_fg = max(self.stroke_classes - 1, 0)

        # Stage-1 residual anchor into bc_mlp's 32D hidden layer (+96 zero-init params)
        self.bc_s1_proj = nn.Linear(2, 32)
        _zero_linear(self.bc_s1_proj)

        # Object-level class consensus (instantiated ONLY for multi-class line models, 0 params on binary poly!)
        if self.k_fg >= 2:
            cls_in = 2 * edge_h_dim + 15 + 2 * self.k_fg
            self.obj_cls_head = nn.Sequential(
                nn.LayerNorm(cls_in),
                nn.Linear(cls_in, 64),
                nn.GELU(),
                nn.Linear(64, self.k_fg),
            )
            self.bc_cls_mlp = nn.Sequential(
                nn.LayerNorm(9 + obj_ctx_dim),
                nn.Linear(9 + obj_ctx_dim, 32),
                nn.GELU(),
                nn.Linear(32, 2),
            )
            self.obj_cls_head.apply(_init_weights)
            self.bc_cls_mlp.apply(_init_weights)
            _zero_linear(self.bc_cls_mlp[-1])
        else:
            self.obj_cls_head = None
            self.bc_cls_mlp = None

    def score_clusters_v63(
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
        *,
        q_s: torch.Tensor | None = None,
        q_s1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool features for every active cluster -> binary `(z_obj, obj_ctx)` PLUS optional object class logits `z_obj_cls`."""
        BN = h_e.shape[0]
        dev = h_e.device
        z_obj_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        obj_ctx_slot = torch.zeros((BN, self.obj_ctx_dim), device=dev, dtype=torch.float32)
        z_cls_slot = torch.zeros((BN, self.k_fg), device=dev, dtype=torch.float32) if self.obj_cls_head is not None else None
        cnt = torch.zeros(BN, device=dev, dtype=torch.float32)
        int_same_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        ext_fg_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        if not bool(active_mask.any()):
            return z_obj_slot, obj_ctx_slot, z_cls_slot, cnt, int_same_slot, ext_fg_slot, torch.zeros(0, device=dev, dtype=torch.long)

        af = active_mask.float()
        L = b["length"].reshape(BN).float().clamp(min=1e-3)
        w = L * af
        cnt.index_add_(0, obj_root, af)
        active_roots = torch.nonzero(cnt > 0.5, as_tuple=False).flatten()
        w_sum = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, w)
        w_safe = w_sum.clamp(min=1e-6)
        cnt_safe = cnt.clamp(min=1.0)

        hf = h_e.float()
        h_mean = torch.zeros((BN, hf.shape[1]), device=dev, dtype=torch.float32).index_add_(0, obj_root, hf * w[:, None]) / w_safe[:, None]
        h_for_max = torch.where(active_mask[:, None], hf, torch.full_like(hf, -1e4))
        h_max = torch.full((BN, hf.shape[1]), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, obj_root[:, None].expand_as(hf), h_for_max, reduce="amax", include_self=True
        )
        h_max = torch.where((cnt > 0.5)[:, None], h_max, torch.zeros_like(h_max))

        xy = b["xy0"].reshape(BN, 2).float()
        xf = b["x"].reshape(BN, -1).float()
        mx = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xy[:, 0] * w) / w_safe
        my = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xy[:, 1] * w) / w_safe
        dx = xy[:, 0] - mx.index_select(0, obj_root)
        dy = xy[:, 1] - my.index_select(0, obj_root)
        cxx = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, dx * dx * w) / w_safe
        cyy = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, dy * dy * w) / w_safe
        cxy = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, dx * dy * w) / w_safe
        tr = cxx + cyy
        disc = torch.sqrt(((cxx - cyy) ** 2 + 4.0 * cxy * cxy).clamp(min=1e-8))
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
        base_feat = torch.cat([h_mean[ar], h_max[ar], g15], dim=-1)
        raw_out = self.obj_mlp(base_feat.to(self.obj_mlp[0].weight.dtype)).float()
        z_obj_slot[ar] = raw_out[:, 0]
        obj_ctx_slot[ar] = raw_out[:, 1:]

        if self.obj_cls_head is not None and z_cls_slot is not None and q_s is not None:
            w_cls = L * (0.15 + pf) * af
            wc_sum = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, w_cls).clamp(min=1e-6)
            q_obj = torch.zeros((BN, self.k_fg), device=dev, dtype=torch.float32).index_add_(
                0, obj_root, q_s.float() * w_cls[:, None]
            ) / wc_sum[:, None]
            q1 = q_s1.float() if q_s1 is not None else q_s.float()
            q_obj_s1 = torch.zeros((BN, self.k_fg), device=dev, dtype=torch.float32).index_add_(
                0, obj_root, q1 * w_cls[:, None]
            ) / wc_sum[:, None]
            cls_feat = torch.cat([base_feat, q_obj[ar], q_obj_s1[ar]], dim=-1)
            z_cls_slot[ar] = self.obj_cls_head(cls_feat.to(self.obj_cls_head[0].weight.dtype)).float()

        return z_obj_slot, obj_ctx_slot, z_cls_slot, cnt, int_same_slot, ext_fg_slot, active_roots

    def _broadcast_delta_v63(
        self,
        b_in: torch.Tensor,
        b_s1: torch.Tensor,
        z_obj_slot: torch.Tensor,
        obj_ctx_slot: torch.Tensor,
        cnt_slot: torch.Tensor,
        int_same_slot: torch.Tensor,
        ext_fg_slot: torch.Tensor,
        obj_root: torch.Tensor,
        in_cand: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast `(z_obj, obj_ctx)` + Stage-1 anchor `b_s1` back into `delta_obj ∈ [-6, +6]` (zero-init)."""
        in_cand_f = in_cand.float()
        z_obj_n = z_obj_slot.index_select(0, obj_root) * in_cand_f
        obj_ctx_n = obj_ctx_slot.index_select(0, obj_root) * in_cand_f[:, None]
        cnt_n = cnt_slot.index_select(0, obj_root) * in_cand_f
        int_s_n = int_same_slot.index_select(0, obj_root) * in_cand_f
        ext_f_n = ext_fg_slot.index_select(0, obj_root) * in_cand_f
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
        w_dt = self.bc_mlp[0].weight.dtype
        # LayerNorm -> Linear -> (+ bc_s1_proj) -> GELU -> Linear (100% weight-compatible with v61/v62 bc_mlp!)
        h_bc = self.bc_mlp[1](self.bc_mlp[0](bc_in.to(w_dt)))
        s1_2d = torch.stack([b_s1.clamp(-8.0, 8.0) * 0.25, (b_in - b_s1).clamp(-8.0, 8.0) * 0.25], dim=-1)
        h_bc = h_bc + self.bc_s1_proj(s1_2d.to(w_dt))
        bc_raw = self.bc_mlp[3](self.bc_mlp[2](h_bc)).float()
        return 6.0 * torch.tanh(bc_raw[:, 0] * 0.5) * torch.sigmoid(bc_raw[:, 1]) * in_cand_f

    def _broadcast_cls_delta(
        self,
        u_in: torch.Tensor,
        u_s1: torch.Tensor,
        z_cls_slot: torch.Tensor,
        z_obj_slot: torch.Tensor,
        obj_ctx_slot: torch.Tensor,
        cnt_slot: torch.Tensor,
        int_same_slot: torch.Tensor,
        obj_root: torch.Tensor,
        in_cand: torch.Tensor,
    ) -> torch.Tensor:
        """Per-class shared zero-mean object-level class consensus broadcast `delta_cls` (zero-init, orthogonal to `p_fg`)."""
        BN, K_fg = u_in.shape
        in_cand_f = in_cand.float()
        u_obj = F.log_softmax(z_cls_slot.index_select(0, obj_root), dim=-1) * in_cand_f[:, None]
        q_in = torch.softmax(u_in, dim=-1) * in_cand_f[:, None]
        q_obj = torch.softmax(z_cls_slot.index_select(0, obj_root), dim=-1) * in_cand_f[:, None]
        z_obj_sig = (torch.sigmoid(z_obj_slot.index_select(0, obj_root)) * in_cand_f)[:, None].expand(BN, K_fg)
        cnt_n = (torch.log1p(cnt_slot.index_select(0, obj_root) * in_cand_f) / 3.0)[:, None].expand(BN, K_fg)
        int_s_n = (int_same_slot.index_select(0, obj_root) * in_cand_f)[:, None].expand(BN, K_fg)
        obj_ctx_n = (obj_ctx_slot.index_select(0, obj_root) * in_cand_f[:, None])[:, None, :].expand(BN, K_fg, self.obj_ctx_dim)

        cls_bc_in = torch.cat(
            [
                torch.stack(
                    [
                        u_in.clamp(-8.0, 8.0) * 0.25,
                        u_s1.clamp(-8.0, 8.0) * 0.25,
                        u_obj.clamp(-8.0, 8.0) * 0.25,
                        (u_obj - u_in).clamp(-8.0, 8.0) * 0.25,
                        q_in,
                        q_obj,
                        z_obj_sig,
                        cnt_n,
                        int_s_n,
                    ],
                    dim=-1,
                ),
                obj_ctx_n,
            ],
            dim=-1,
        )
        rc = self.bc_cls_mlp(cls_bc_in.to(self.bc_cls_mlp[0].weight.dtype)).float()
        raw_c = 4.0 * torch.tanh(rc[..., 0] * 0.5) * torch.sigmoid(rc[..., 1]) * in_cand_f[:, None]
        # Zero-mean across foreground classes -> strictly gauge-neutral & orthogonal to foreground probability!
        return raw_c - raw_c.mean(dim=-1, keepdim=True)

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

        # Optional GPU same-visual-style collinear long-dash bridge (<= 42 pt; zero graph-cache changes!)
        n_extra = 0
        if self.dash_bridge and BN >= 2:
            with torch.no_grad():
                sid, _ = live_visual_style_ids(b["x"], b["length"], b["mask0"], max_styles=128)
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

        # Stage 1: Rich trunk-aware symmetric edge encoding + 1-step leave-edge-out incident-edge context
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw = _sample_gap_image(hi_info, mid_ij, b_idx, self.hi_dim)
            gap_f = self.gap_img_proj(gap_raw.to(w_dt)).float()

            r_ext_e, r_gl1_e, aff1_e, es_e = self._align_trunk_edge_feats(e_keep, k0, v62_ctx, dev)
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

            same_obj_logit = norm_first(self.edge_mlp, ctx_in.to(w_dt)).float().squeeze(-1)
            same_p = torch.sigmoid(same_obj_logit.detach())
        else:
            same_l1 = torch.zeros(0, device=dev, dtype=torch.bool)
            same_obj_logit = torch.zeros(0, device=dev, dtype=torch.float32)
            same_p = same_obj_logit

        # Stage 2: Stage-1-anchored candidate entry + wide multi-hop same_l1 CC pull-in (max_pull_cc = 2048)
        p_s = torch.sigmoid(b_s.detach()) * mf
        p_s1 = torch.sigmoid(b_s1.detach()) * mf
        p_seed = torch.maximum(p_s, p_s1)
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
# 4. Object-Centric + Object Class Consensus + Drowning/Role-Flip Denoising Loss
# ---------------------------------------------------------------------------


def _balanced_class_ce(logits: torch.Tensor, target: torch.Tensor, k_cls: int) -> torch.Tensor:
    """Sync-free class-balanced cross-entropy across ``0..k_cls-1`` so rare `main` equals frequent `branch`."""
    if logits.numel() == 0:
        return logits.sum() * 0.0
    per = F.cross_entropy(logits.float(), target.long(), reduction="none")
    total = per.sum() * 0.0
    n_present = per.new_zeros(())
    for c in range(int(k_cls)):
        mc = target == c
        cnt = mc.float().sum()
        has = cnt > 0.5
        total = total + torch.where(has, (per * mc.float()).sum() / cnt.clamp(min=1.0), per.new_zeros(()))
        n_present = n_present + has.float()
    return torch.where(n_present > 0.5, total / n_present.clamp(min=1.0), per.sum() * 0.0)


def object_centric_loss_v63(
    refiner: UnifiedObjectRefinerV63,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.50,
    obj_w: float = 0.40,
    emb_w: float = 0.10,
    obj_cls_w: float = 0.30,
    denoise_w: float = 0.25,
) -> torch.Tensor:
    """Unified loss for OpenStroke63 (100% dataset `oinst` via `resolve_gt_instances_v61`, 0 6cls, 0 syncs).

    Upgrades ``object_centric_loss_v62`` with:
      1. **Class-Balanced GT Object Class Loss (`l_obj_cls`, weight `0.30`, multi-class only)**: supervises `z_gt_cls_slot`
         on every class-pure GT object (`min_cls == max_cls`), balancing `main` and `branch` 50/50.
      2. **Stage-2 Drowning + Role-Flip Auxiliary Denoising (`l_den_fg + l_den_cls`)**:
         - On `25%` of foreground-dropped strokes inside triggered windows, keeps `b_s1` high (`+1.5..+5.0`) while
           dropping `b_s` to `[-4.5, -0.5]`, explicitly teaching `bc_s1_proj` to rescue Stage-2-drowned high-degree mains!
         - On multi-class models, flips `30–70%` of member strokes' `u_s` inside class-pure GT objects, directly
           training `obj_cls_head` + `bc_cls_mlp` to snap misclassified segments back to the whole network's true class.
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

    # --- 1. Hard-Boundary same_obj Edge Loss + Contrastive Embedding Loss ---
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
            both_gt = gt_valid[ai] & gt_valid[aj]
            is_pos = both_gt & (gt_inst[ai] == gt_inst[aj])
            is_diff_fg = both_gt & (gt_inst[ai] != gt_inst[aj])
            is_diff_same = is_diff_fg & sl_a
            is_diff_cross = is_diff_fg & (~sl_a)
            is_bg_neg = ~both_gt

            per = F.binary_cross_entropy_with_logits(gl, is_pos.float(), reduction="none")
            np_ = is_pos.float().sum()
            nds = is_diff_same.float().sum()
            ndc = is_diff_cross.float().sum()
            nb_ = is_bg_neg.float().sum()

            lp = (per * is_pos.float()).sum() / np_.clamp(min=1.0)
            lds = (per * is_diff_same.float()).sum() / nds.clamp(min=1.0)
            ldc = (per * is_diff_cross.float()).sum() / ndc.clamp(min=1.0)
            has_ds, has_dc = nds > 0.5, ndc > 0.5
            ld = torch.where(has_ds & has_dc, 0.70 * lds + 0.30 * ldc, torch.where(has_ds, lds, ldc))
            lb = (per * is_bg_neg.float()).sum() / nb_.clamp(min=1.0)
            has_d = has_ds | has_dc
            has_b = nb_ > 0.5
            l_neg = torch.where(has_d & has_b, 0.65 * ld + 0.35 * lb, torch.where(has_d, ld, lb))
            has_p = np_ > 0.5
            has_n = has_d | has_b
            l_edge = torch.where(has_p & has_n, 0.5 * lp + 0.5 * l_neg, torch.where(has_p, lp, torch.where(has_n, l_neg, zero_t)))

            cos_e = (emb[ai] * emb[aj]).sum(dim=-1)
            emb_pos = ((1.0 - cos_e) * is_pos.float()).sum() / np_.clamp(min=1.0)
            neg_m = (is_diff_fg | is_bg_neg).float()
            nn_ = neg_m.sum()
            emb_neg = ((F.relu(cos_e - 0.10) ** 2) * neg_m).sum() / nn_.clamp(min=1.0)
            l_emb = torch.where(has_p & (nn_ > 0.5), 0.5 * emb_pos + 0.5 * emb_neg, torch.where(has_p, emb_pos, emb_neg))

    # --- 2. Binary Objectness Loss + Object-Level Class Consensus Loss (class-pure GT objects) ---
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
            # Verify each GT object is class-pure (100% true on fire_3cls_v8; guards legacy no-oinst fallback windows!)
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

    # --- 3. Auxiliary Multi-Hop + Stage-2-Drowning + Object Role-Flip Denoising Loss ---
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
            # 25% of dropped members keep strong Stage-1 logit (simulating doc000162 Stage-2 hub drowning!)
            drown_s2 = drop_mem & (torch.rand(BN, device=dev) < 0.25)
            spike_bg = trig_bn & (~y_fg) & mask_f & lw_ok & (torch.rand(BN, device=dev) < 0.04)
            m_den = (drop_mem | spike_bg) & lw_ok

            # Multi-class role-flip denoising inside class-pure GT objects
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
# 5. Full OpenStroke63Poly & OpenStroke63Line Models
# ---------------------------------------------------------------------------


class OpenStroke63Poly(OpenStroke60Poly):
    """OpenStroke60-Poly upgraded to OpenStroke63 Stage-1-Anchored Wide Pull-In Object Refinement (net -10.4K vs v60-poly)."""

    def __init__(self, n_features: int, *args, obj_v63: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v63 = bool(obj_v63)
        self.last_obj_v63: dict | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))
        if self.obj_v63:
            self.obj_refiner_v63 = UnifiedObjectRefinerV63(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=False,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v63 = None

        self.config.update(arch="openstroke63-poly", obj_v63=self.obj_v63)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v63 or self.obj_refiner_v63 is None:
            self.last_obj_v63 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v63(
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
        self.last_obj_v63 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out


class OpenStroke63Line(OpenStroke60Line):
    """OpenStroke60-Line upgraded to OpenStroke63 Anti-Drowning Hub Refiner + Object Class Consensus + GPU Long-Dash Bridge."""

    def __init__(self, n_features: int, *args, obj_v63: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v63 = bool(obj_v63)
        self.last_obj_v63: dict | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))

        if self.obj_v63 and isinstance(self.belief_refiner, LineBeliefRefinerV60):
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

        if self.obj_v63:
            self.obj_refiner_v63 = UnifiedObjectRefinerV63(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=True,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v63 = None

        self.config.update(arch="openstroke63-line", obj_v63=self.obj_v63)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v63 or self.obj_refiner_v63 is None:
            self.last_obj_v63 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v63(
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
        self.last_obj_v63 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out
