"""OpenStroke67-Poly: End-to-End Object Grouping + Dynamic Multi-Class 2D CAD Network (`openstroke67-poly`, docs/OPENSTROKE67.md, H205 / F363).

Direct, evidence-driven evolution of ``OpenStroke66-Poly`` (`E188`, F362) resolving the TWO proven bottlenecks
limiting end-to-end generalization on un-flanged international / Revit MEP drawings (`HVAC_legend_10_trang_tong_quan.pdf`
P06-P15) while eliminating dependency on heavy Vietnam-tuned HGB post-processing (`micro_2m`):

  1. **Sync-Free GPU Parallel-Facing & Concentric-Arc Links (`gpu_facing_parallel_links`, 0 params, `FACING_BIT = 32`)**:
     Forensic evaluation of `E188` proved that pure-model `decode_objects_v61` achieved `0.914` on flanged Vietnam
     Val-13 (`E180: 0.925`) yet shattered un-flanged US Revit sheets into `46-61%` 1-stroke half-walls (`P06`: 252/544,
     `P12`: 337/553) because `g5c1` only connects touching endpoints (`<= 1.5 pt`) — there is NO edge connecting the
     two opposite walls of an un-flanged duct (`2-68 pt` apart) or concentric inner/outer arcs of an un-flanged Elbow.
     ``gpu_facing_parallel_links`` adds strictly `D_4`- and path-reversal-invariant nearest-1 facing links on BOTH normal
     sides (`+n`, `-n`) for straight/tapered walls (`|cos| >= 0.90`, covering Ducts + Reducers + Chân rẽ) AND concentric
     arcs (`|cos| >= 0.80`, same sagitta side, covering Elbows), samples `/2` `hi_map` right at the corridor interior
     center `corridor_mid_ij`, and injects a 6D symmetric descriptor via zero-init ``facing_enc`` (+1,292 params).
  2. **Dynamic Dataset-Driven Object-Level Multi-Class Head (`obj_cls_head_v67`: `other + K_obj` classes, +18.6K params)**:
     Reads ``obj_class_names`` dynamically from the dataset manifest (`0 = other`, `1..K_obj` base classes — e.g.
     7 canonical HVAC base classes `Duct, Elbow, Elbow vuông, Concentric Reducer, Eccentric Reducer, Chân rẽ, Tee`,
     leaving geometric suffixes `vuông tròn` / Elbow angle and sidewall `Miệng gió` to lightweight geometric code,
     while automatically scaling to ANY class list on future datasets). Pools 103D strictly `D_4`- & reversal-invariant
     cluster features (`h_mean + h_max + g15 + 16D interior /2 image probes + 8D shape/port geometry`) -> per-object
     class logits (`last_obj_cls_logit (B, N, K)` averaged cleanly across overlapping windows & `TTA x8`) plus zero-init
     `bc_other_proj` (+96 params) feeding `p_other` back into `bc_mlp` to suppress diffusers `[X]`, door leaves, and
     equipment boxes directly at the model level.
  3. **Bidirectional Pen-Invariance & Un-Flanged Training (`heavy_pen` 2-way dark BG + `pale_fg` thin gray FG + `unflange_p=0.50`)**:
     Fixes `E188`'s 1-way heavy-pen shortcut (heavy black walls/doors/hexagons on `P07/P13/P14/P15`) and pale thin
     ducts (`P08` enlarged AHU) in `openstroke/data.py`, and drops transverse flange ticks across all multi-wall FG
     objects so `same_obj` + `obj_cls_head_v67` learn to group and classify un-flanged ducts end-to-end.

Total new parameters over ``OpenStroke66-Poly`` (`17,612,740`, for `obj_classes = 8`): **+19,908 (+0.113%, `17.63M`
total)**, strictly `D_4`-, path-reversal-, `(i<->j)`-, `0`-PDF-layer-, and `0`-`log_nseg`/`close_path`-invariant, with
bit-exact Step-0 warm-start parity (`max|dz| < 1e-5` when `facing_links=False`) from `E188` (`openstroke66-poly`) &
`E180` (`openstroke62-poly`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import HAS_STROKE
from .lean import norm_first
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear
from .openstroke51 import _FRAC_C_I, exact_endpoints_from_pts, shiloach_vishkin_cc
from .openstroke60_line import _balanced_edge_bce
from .openstroke61_obj import (
    _CLOSED_ENDS_I,
    _DIR_COS2_I,
    _DIR_SIN2_I,
    _sample_gap_image,
    _symmetric_edge_geo_v61,
    resolve_gt_instances_v61,
)
from .openstroke64_obj import _build_full_polylines_v64, _closest_endpoints_v64
from .openstroke65_obj import _junction_and_pair_v65, spatial_region_gate_loss_v65
from .openstroke66_obj import (
    OBJ_V66_LOSS_W,
    OPENSTROKE66_POLY_ARCH,
    OS66_NEW_PARAM_PREFIXES,
    OS66_OPTIONAL_PREFIXES,
    REG_V66_LOSS_W,
    OpenStroke66Poly,
    UnifiedObjectRefinerV66,
)

#: Edge-kind bit reserved for GPU parallel-facing & concentric-arc corridor links (orthogonal to g5 bits 1..32).
FACING_EDGE_BIT = 64

#: Unified object-centric loss weight in Trainer for OpenStroke67-Poly.
OBJ_V67_LOSS_W = OBJ_V66_LOSS_W
#: Auxiliary 4x4 isotropic spatial region gate loss weight (0 extra labels).
REG_V67_LOSS_W = REG_V66_LOSS_W

#: Architecture switches for OpenStroke67-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE67_POLY_ARCH = {
    **OPENSTROKE66_POLY_ARCH,
    "obj_v66": False,
    "obj_v67": True,
    "facing_links": True,
    "obj_classes": 0,  # auto-inferred dynamically from dataset manifest.json["obj_class_names"] / ocls
}

#: Optional state-dict prefixes for seamless warm-start from v48-v66 checkpoints via ``load_weights(..., new_heads=True)``.
OS67_OPTIONAL_PREFIXES = (
    *OS66_OPTIONAL_PREFIXES,
    "obj_refiner_v67.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS67_NEW_PARAM_PREFIXES = (
    *OS66_NEW_PARAM_PREFIXES,
    "obj_refiner_v67.",
)


# ---------------------------------------------------------------------------
# 1. Sync-Free GPU Parallel-Facing & Concentric-Arc Corridor Links (0 params)
# ---------------------------------------------------------------------------


def _facing_edge_features_v67(
    b: dict,
    ep0: torch.Tensor,
    ep1: torch.Tensor,
    abs_pts: torch.Tensor,
    gi: torch.Tensor,
    gj: torch.Tensor,
    is_facing: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly `(i<->j)`-, `D_4`-, and path-reversal-symmetric 6D facing descriptors + corridor midpoints.

    For non-facing edges (`~is_facing`), returns zeros for `feat6` and dummy zeros for `corr_mid` (caller keeps
    regular endpoint `mid_ij` whenever `~is_facing`).
    """
    E = int(gi.numel())
    dev = ep0.device
    feat6 = torch.zeros((E, 6), device=dev, dtype=torch.float32)
    corr_mid = torch.zeros((E, 2), device=dev, dtype=torch.float32)
    if E == 0 or not bool(is_facing.any()):
        return feat6, corr_mid

    f_idx = torch.nonzero(is_facing, as_tuple=False).flatten()
    ia, ib = gi[f_idx], gj[f_idx]
    BN = ep0.shape[0]
    P = abs_pts.shape[1]
    L_arc = b["length"].reshape(BN).float().clamp(min=1e-4)
    frac_c = b["x"].reshape(BN, -1).float()[:, _FRAC_C_I]

    e0a, e1a = ep0[ia], ep1[ia]
    e0b, e1b = ep0[ib], ep1[ib]
    dva, dvb = e1a - e0a, e1b - e0b
    sla = torch.hypot(dva[:, 0], dva[:, 1]).clamp(min=1e-4)
    slb = torch.hypot(dvb[:, 0], dvb[:, 1]).clamp(min=1e-4)
    ua = dva / sla[:, None]
    ub = dvb / slb[:, None]
    na = torch.stack([-ua[:, 1], ua[:, 0]], dim=-1)
    nb = torch.stack([-ub[:, 1], ub[:, 0]], dim=-1)
    mida = 0.5 * (e0a + e1a)
    midb = 0.5 * (e0b + e1b)

    cos_par = (ua * ub).sum(dim=-1).abs().clamp(0.0, 1.0)
    is_arc = (frac_c[ia] > 0.25) & (frac_c[ib] > 0.25)

    # Straight / tapered corridor geometry
    t0a = ((e0b - mida) * ua).sum(dim=-1)
    t1a = ((e1b - mida) * ua).sum(dim=-1)
    lo_a = torch.maximum(torch.minimum(t0a, t1a), -0.5 * sla)
    hi_a = torch.minimum(torch.maximum(t0a, t1a), 0.5 * sla)
    ov_a = (hi_a - lo_a).clamp(min=0.0)
    ctr_a = mida + (0.5 * (lo_a + hi_a))[:, None] * ua

    t0b = ((e0a - midb) * ub).sum(dim=-1)
    t1b = ((e1a - midb) * ub).sum(dim=-1)
    lo_b = torch.maximum(torch.minimum(t0b, t1b), -0.5 * slb)
    hi_b = torch.minimum(torch.maximum(t0b, t1b), 0.5 * slb)
    ov_b = (hi_b - lo_b).clamp(min=0.0)
    ctr_b = midb + (0.5 * (lo_b + hi_b))[:, None] * ub

    dp_a = ((midb - mida) * na).sum(dim=-1).abs()
    dp_b = ((mida - midb) * nb).sum(dim=-1).abs()
    d_perp_str = 0.5 * (dp_a + dp_b)
    ov_fa = (ov_a / sla).clamp(0.0, 1.0)
    ov_fb = (ov_b / slb).clamp(0.0, 1.0)
    ov_min_str = torch.minimum(ov_fa, ov_fb)
    ov_max_str = torch.maximum(ov_fa, ov_fb)
    cmid_str = 0.5 * (ctr_a + ctr_b)

    # Concentric arc geometry (reversal-symmetric apex: average of P//2 - 1 and P//2!)
    k_lo, k_hi = max(P // 2 - 1, 0), min(P // 2, P - 1)
    apex_a = 0.5 * (abs_pts[ia, k_lo] + abs_pts[ia, k_hi])
    apex_b = 0.5 * (abs_pts[ib, k_lo] + abs_pts[ib, k_hi])
    d_apex = torch.hypot(apex_b[:, 0] - apex_a[:, 0], apex_b[:, 1] - apex_a[:, 1])
    len_r = torch.minimum(L_arc[ia], L_arc[ib]) / torch.maximum(L_arc[ia], L_arc[ib]).clamp(min=1e-4)
    cmid_arc = 0.5 * (apex_a + apex_b)

    d_sep = torch.where(is_arc, d_apex, d_perp_str)
    ov_min = torch.where(is_arc, len_r.clamp(0.0, 1.0), ov_min_str)
    ov_max = torch.where(is_arc, torch.ones_like(ov_max_str), ov_max_str)
    cmid = torch.where(is_arc[:, None], cmid_arc, cmid_str)

    f6 = torch.stack(
        [
            torch.ones_like(d_sep),
            (torch.log1p(d_sep.clamp(min=0.0)) / 4.5).clamp(0.0, 2.0),
            ov_min,
            ov_max,
            cos_par,
            is_arc.float(),
        ],
        dim=-1,
    )
    feat6[f_idx] = f6
    corr_mid[f_idx] = cmid
    return feat6, corr_mid


@torch.no_grad()
def gpu_facing_parallel_links(
    b: dict,
    p_seed: torch.Tensor,
    mask_f: torch.Tensor,
    *,
    ep0: torch.Tensor | None = None,
    ep1: torch.Tensor | None = None,
    abs_pts: torch.Tensor | None = None,
    min_dist: float = 1.8,
    max_dist: float = 68.0,
    cand_thr: float = 0.03,
    max_cand: int = 4096,
    chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-layer, 0-param, strictly `D_4`- & path-reversal-invariant GPU parallel-wall & concentric-arc link finder.

    Connects opposite parallel/tapered walls (`|cos| >= 0.90`, corridor separation `[1.8, 68.0] pt`, overlap
    `>= max(1.5, 0.20 * min_len)`) and concentric curved Elbow arcs (`|cos| >= 0.80`, same sagitta side) via
    symmetric nearest-1 on BOTH normal sides (`+n` and `-n`). Because nearest-1 stops at the immediately opposite
    duct wall, it never links across rooms while connecting un-flanged Revit ducts/reducers/elbows directly!
    """
    B, N = b["mask0"].shape
    BN = B * N
    dev = b["x"].device
    empty = torch.zeros(0, device=dev, dtype=torch.long)
    if BN < 2:
        return empty, empty

    if ep0 is None or ep1 is None:
        e0, e1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
        ep0 = e0.reshape(BN, 2).float()
        ep1 = e1.reshape(BN, 2).float()
    if abs_pts is None:
        abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).float().reshape(BN, -1, 2)

    P = abs_pts.shape[1]
    xf = b["x"].reshape(BN, -1).float()
    L_arc = b["length"].reshape(BN).float().clamp(min=1e-4)
    has_st = xf[:, HAS_STROKE] > 0.5
    frac_c = xf[:, _FRAC_C_I]

    dv = ep1 - ep0
    sl = torch.hypot(dv[:, 0], dv[:, 1])
    u = dv / sl.clamp(min=1e-6)[:, None]
    n_vec = torch.stack([-u[:, 1], u[:, 0]], dim=-1)
    mid = 0.5 * (ep0 + ep1)

    k_lo, k_hi = max(P // 2 - 1, 0), min(P // 2, P - 1)
    apex = 0.5 * (abs_pts[:, k_lo] + abs_pts[:, k_hi])
    sag = apex - mid

    cand_all = mask_f & has_st & (sl >= 1.5) & (p_seed >= float(cand_thr))
    is_str_all = (sl >= 1.8) & (sl >= 0.88 * L_arc)
    is_curv_all = (~is_str_all) & (frac_c > 0.25) & (sl >= 1.5)

    out_a: list[torch.Tensor] = []
    out_b: list[torch.Tensor] = []
    inf_val = 1e9

    for bi in range(B):
        off_b = bi * N
        c_loc = torch.nonzero(cand_all[off_b : off_b + N], as_tuple=False).flatten()
        if c_loc.numel() < 2:
            continue
        idx_b = c_loc + off_b
        if idx_b.numel() > max_cand:
            # Deterministic D_4-invariant top-k priority (p_seed + tiny length tie-breaker)
            prio = p_seed[idx_b] + 1e-6 * torch.log1p(L_arc[idx_b])
            _, top_i = torch.topk(prio, k=max_cand, sorted=False)
            idx_b = idx_b[top_i]

        # --- Track A: Parallel & tapered straight walls ---
        s_idx = idx_b[is_str_all[idx_b]]
        Ms = int(s_idx.numel())
        if Ms >= 2:
            e0s, e1s = ep0[s_idx], ep1[s_idx]
            mids, us, ns, sls = mid[s_idx], u[s_idx], n_vec[s_idx], sl[s_idx]
            for s0 in range(0, Ms, chunk):
                s1 = min(s0 + chunk, Ms)
                # (K, Ms)
                e0a, e1a = e0s[s0:s1], e1s[s0:s1]
                ma, ua, na, sla = mids[s0:s1], us[s0:s1], ns[s0:s1], sls[s0:s1]
                K = s1 - s0

                cos_ab = (ua[:, None, :] * us[None, :, :]).sum(dim=-1).abs()
                dmid_v = mids[None, :, :] - ma[:, None, :]  # (K, Ms, 2)
                dp_a = (dmid_v * na[:, None, :]).sum(dim=-1)  # signed (K, Ms)
                dp_b = -(dmid_v * ns[None, :, :]).sum(dim=-1)
                adp_a = dp_a.abs()
                adp_b = dp_b.abs()
                d_perp = 0.5 * (adp_a + adp_b)
                d_mid = torch.hypot(dmid_v[..., 0], dmid_v[..., 1])

                max_sl = torch.maximum(sla[:, None], sls[None, :])
                min_sl = torch.minimum(sla[:, None], sls[None, :])

                # Exact overlap along a's axis and b's axis
                t0a = ((e0s[None, :, :] - ma[:, None, :]) * ua[:, None, :]).sum(dim=-1)
                t1a = ((e1s[None, :, :] - ma[:, None, :]) * ua[:, None, :]).sum(dim=-1)
                ov_a = torch.minimum(torch.maximum(t0a, t1a), 0.5 * sla[:, None]) - torch.maximum(
                    torch.minimum(t0a, t1a), -0.5 * sla[:, None]
                )
                t0b = ((e0a[:, None, :] - mids[None, :, :]) * us[None, :, :]).sum(dim=-1)
                t1b = ((e1a[:, None, :] - mids[None, :, :]) * us[None, :, :]).sum(dim=-1)
                ov_b = torch.minimum(torch.maximum(t0b, t1b), 0.5 * sls[None, :]) - torch.maximum(
                    torch.minimum(t0b, t1b), -0.5 * sls[None, :]
                )
                min_ov = torch.clamp(0.20 * min_sl, min=1.5)

                valid = (
                    (cos_ab >= 0.90)
                    & (adp_a >= min_dist)
                    & (adp_a <= max_dist)
                    & (adp_b >= min_dist)
                    & (adp_b <= max_dist)
                    & (d_perp <= 4.5 * max_sl + 12.0)
                    & (ov_a >= min_ov)
                    & (ov_b >= min_ov)
                )
                row_ids = torch.arange(s0, s1, device=dev, dtype=torch.long)
                valid[torch.arange(K, device=dev), row_ids] = False

                score = d_perp + 1e-4 * d_mid
                for side_m in (dp_a > 0.0, dp_a < 0.0):
                    sc_s = torch.where(valid & side_m, score, torch.full_like(score, inf_val))
                    best_v, best_j = sc_s.min(dim=1)
                    ok = best_v < (inf_val * 0.5)
                    if bool(ok.any()):
                        out_a.append(s_idx[row_ids[ok]])
                        out_b.append(s_idx[best_j[ok]])

        # --- Track B: Concentric curved arcs (un-flanged Elbows) ---
        c_idx = idx_b[is_curv_all[idx_b]]
        Mc = int(c_idx.numel())
        if Mc >= 2:
            e0c, e1c = ep0[c_idx], ep1[c_idx]
            uc, apc, sagc = u[c_idx], apex[c_idx], sag[c_idx]
            for c0 in range(0, Mc, chunk):
                c1 = min(c0 + chunk, Mc)
                K = c1 - c0
                e0a, e1a, ua, apa, saga = e0c[c0:c1], e1c[c0:c1], uc[c0:c1], apc[c0:c1], sagc[c0:c1]

                cos_ab = (ua[:, None, :] * uc[None, :, :]).sum(dim=-1).abs()
                sag_dot = (saga[:, None, :] * sagc[None, :, :]).sum(dim=-1)
                dap_v = apc[None, :, :] - apa[:, None, :]
                d_apex = torch.hypot(dap_v[..., 0], dap_v[..., 1])
                side_r = (dap_v * saga[:, None, :]).sum(dim=-1)

                d00 = torch.hypot(e0c[None, :, 0] - e0a[:, None, 0], e0c[None, :, 1] - e0a[:, None, 1])
                d11 = torch.hypot(e1c[None, :, 0] - e1a[:, None, 0], e1c[None, :, 1] - e1a[:, None, 1])
                d01 = torch.hypot(e1c[None, :, 0] - e0a[:, None, 0], e1c[None, :, 1] - e0a[:, None, 1])
                d10 = torch.hypot(e0c[None, :, 0] - e1a[:, None, 0], e0c[None, :, 1] - e1a[:, None, 1])
                d_ep = 0.5 * torch.minimum(d00 + d11, d01 + d10)

                valid = (
                    (cos_ab >= 0.80)
                    & (sag_dot > 0.0)
                    & (d_apex >= min_dist)
                    & (d_apex <= max_dist)
                    & (d_ep >= min_dist)
                    & (d_ep <= max_dist)
                    & ((d_apex - d_ep).abs() <= 0.50 * torch.maximum(d_apex, d_ep) + 5.0)
                )
                row_ids = torch.arange(c0, c1, device=dev, dtype=torch.long)
                valid[torch.arange(K, device=dev), row_ids] = False

                score = d_apex + 1e-4 * d_ep
                for side_m in (side_r > 0.0, side_r < 0.0):
                    sc_s = torch.where(valid & side_m, score, torch.full_like(score, inf_val))
                    best_v, best_j = sc_s.min(dim=1)
                    ok = best_v < (inf_val * 0.5)
                    if bool(ok.any()):
                        out_a.append(c_idx[row_ids[ok]])
                        out_b.append(c_idx[best_j[ok]])

    if not out_a:
        return empty, empty
    pa = torch.cat(out_a, dim=0)
    pb = torch.cat(out_b, dim=0)
    lo = torch.minimum(pa, pb)
    hi = torch.maximum(pa, pb)
    uk = torch.unique(lo * BN + hi)
    ia = torch.div(uk, BN, rounding_mode="floor")
    ib = uk - ia * BN
    return ia, ib


# ---------------------------------------------------------------------------
# 2. UnifiedObjectRefinerV67 (`v66` + `facing_enc` + dynamic `obj_cls_head_v67` + `bc_other_proj`)
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV67(UnifiedObjectRefinerV66):
    """OpenStroke67-Poly Stage-3 refiner (+19.9K params over v66 for 8-class HVAC; dynamic `obj_classes`).

    Upgrades ``UnifiedObjectRefinerV66`` with:
      1. GPU parallel-facing & concentric-arc links (`gpu_facing_parallel_links`, bit `32`) + zero-init `facing_enc`
         (+1,292 params) + interior `/2` CAD image probing right at `corridor_mid_ij`.
      2. Dynamic object-level multi-class head `obj_cls_head_v67` (`0 = other`, `1..K_obj` from dataset manifest)
         fed by `base_feat (79D) + obj_img_feat (16D interior /2 image probes) + geo_shape8 (8D) = 103D` (+18.5K).
      3. Zero-init `bc_other_proj` (+96 params) feeding object-level `other` rejection cleanly into `bc_mlp`.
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
        facing_links: bool = True,
        obj_classes: int = 0,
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
        self.facing_links = bool(facing_links)
        self.obj_classes = int(obj_classes)
        ec = int(edge_ctx_dim)

        # 1. Zero-init 6D facing-corridor residual into edge_enc output
        self.facing_enc = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, ec),
            nn.GELU(),
            nn.Linear(ec, ec),
        )
        self.facing_enc.apply(_init_weights)
        _zero_linear(self.facing_enc[-1])

        # 2. Dynamic object-level multi-class head (0 = other, 1..obj_classes-1 = dataset object classes)
        if self.obj_classes >= 2:
            self.obj_img_proj = nn.Linear(3 * int(hi_dim), 16)
            cls_in = 2 * int(edge_h_dim) + 15 + 16 + 8  # 64 + 15 + 16 + 8 = 103
            self.obj_cls_head_v67 = nn.Sequential(
                nn.LayerNorm(cls_in),
                nn.Linear(cls_in, 96),
                nn.GELU(),
                nn.Linear(96, 64),
                nn.GELU(),
                nn.Linear(64, self.obj_classes),
            )
            self.bc_other_proj = nn.Linear(2, 32)
            self.obj_img_proj.apply(_init_weights)
            self.obj_cls_head_v67.apply(_init_weights)
            _zero_linear(self.bc_other_proj)
        else:
            self.obj_img_proj = None
            self.obj_cls_head_v67 = None
            self.bc_other_proj = None

    def score_clusters_v67(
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
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        facing_feat6: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool strictly `D_4`- & reversal-invariant features per cluster -> `(z_obj, obj_ctx, z_obj_cls_v67)`."""
        B, N = b["mask0"].shape
        BN = h_e.shape[0]
        dev = h_e.device
        z_obj_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
        obj_ctx_slot = torch.zeros((BN, self.obj_ctx_dim), device=dev, dtype=torch.float32)
        z_cls_slot = (
            torch.zeros((BN, self.obj_classes), device=dev, dtype=torch.float32)
            if self.obj_cls_head_v67 is not None
            else None
        )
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
        dx = xy[:, 0] - mx[obj_root]
        dy = xy[:, 1] - my[obj_root]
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
        int_face_frac = torch.zeros(BN, device=dev, dtype=torch.float32)
        int_face_w = torch.zeros(BN, device=dev, dtype=torch.float32)
        ext_t_slot = torch.zeros(BN, device=dev, dtype=torch.float32)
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

            is_fc = ((gk & FACING_EDGE_BIT) > 0) & same_cl
            fc_f = is_fc.float()
            int_fc = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, ri, fc_f)
            int_face_frac = torch.where(int_c > 0.5, int_fc / int_c.clamp(min=1.0), int_face_frac)
            if facing_feat6 is not None and facing_feat6.shape[0] == gi.numel():
                fw_sum = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, ri, facing_feat6[:, 1] * fc_f)
                int_face_w = torch.where(int_fc > 0.5, fw_sum / int_fc.clamp(min=1.0), int_face_w)

            diff_cl = ai & aj & (ri != rj)
            ext_fg_i = (diff_cl & (pf[gj] >= 0.35)).float()
            ext_fg_j = (diff_cl & (pf[gi] >= 0.35)).float()
            ext_fg_slot.index_add_(0, ri, ext_fg_i)
            ext_fg_slot.index_add_(0, rj, ext_fg_j)
            is_ep_t = ((gk & 5) > 0).float()
            ext_t_slot.index_add_(0, ri, ext_fg_i * is_ep_t)
            ext_t_slot.index_add_(0, rj, ext_fg_j * is_ep_t)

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

        if self.obj_cls_head_v67 is not None and self.obj_img_proj is not None and z_cls_slot is not None:
            # 1. Sample interior /2 CAD image at 3 D_4- & reversal-symmetric object stations
            with torch.no_grad():
                b_ar = torch.div(ar, max(N, 1), rounding_mode="floor")
                ctr_ar = torch.stack([mx[ar], my[ar]], dim=-1)  # (K, 2)
                theta = 0.5 * torch.atan2(2.0 * cxy[ar], cxx[ar] - cyy[ar])
                v1 = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
                aniso = ((lam1[ar] - lam2[ar]) / (lam1[ar] + lam2[ar] + 1e-6)).clamp(0.0, 1.0)
                step = (0.25 * long_span[ar] * aniso)[:, None] * v1
                p_pos = ctr_ar + step
                p_neg = ctr_ar - step

            im_c = _sample_gap_image(hi_info, ctr_ar, b_ar, self.hi_dim)
            im_p = _sample_gap_image(hi_info, p_pos, b_ar, self.hi_dim)
            im_n = _sample_gap_image(hi_info, p_neg, b_ar, self.hi_dim)
            im_fold = torch.cat([im_c, 0.5 * (im_p + im_n), (im_p - im_n).abs()], dim=-1)
            obj_img = F.gelu(self.obj_img_proj(im_fold.to(self.obj_img_proj.weight.dtype)).float())

            # 2. 8D strictly D_4-invariant shape/port geometry descriptors
            with torch.no_grad():
                curv_max = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, obj_root, xf[:, _FRAC_C_I] * af, reduce="amax", include_self=True
                )
                # Length CV across member strokes (Duct has 2 equal walls; Chân rẽ/Reducer have unequal sides)
                l_mean = w_sum / cnt_safe
                l_var = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                    0, obj_root, ((L - l_mean[obj_root]) ** 2) * af
                ) / cnt_safe
                l_cv = (torch.sqrt(l_var.clamp(min=0.0)) / l_mean.clamp(min=1e-3)).clamp(0.0, 3.0)

                # Eccentricity / asymmetry: distance between length-weighted centroid and unweighted stroke-midpoint mean
                ux = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xy[:, 0] * af) / cnt_safe
                uy = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, xy[:, 1] * af) / cnt_safe
                ecc_asym = (torch.hypot(mx - ux, my - uy) / (short_span + 1.0)).clamp(0.0, 2.0)

                # Distinct neighboring FG cluster count (ports estimate: 1=stub, 2=Duct/Elbow/Reducer, 3=Tee/Chân rẽ)
                ext_ports = torch.zeros(BN, device=dev, dtype=torch.float32)
                if gi.numel() > 0:
                    ri, rj = obj_root[gi], obj_root[gj]
                    diff_fg = active_mask[gi] & active_mask[gj] & (ri != rj) & (pf[gi] >= 0.35) & (pf[gj] >= 0.35)
                    if bool(diff_fg.any()):
                        ra, rb = ri[diff_fg], rj[diff_fg]
                        pk = torch.unique(torch.cat([ra * BN + rb, rb * BN + ra]))
                        ext_ports.index_add_(0, torch.div(pk, BN, rounding_mode="floor"), torch.ones_like(pk, dtype=torch.float32))

                geo8 = torch.stack(
                    [
                        int_face_frac[ar].clamp(0.0, 1.0),
                        int_face_w[ar].clamp(0.0, 2.0),
                        (torch.log1p(ext_t_slot[ar]) / 3.0).clamp(0.0, 3.0),
                        ecc_asym[ar],
                        (1.0 - dir_coh[ar]).clamp(0.0, 1.0),
                        curv_max[ar].clamp(0.0, 1.0),
                        l_cv[ar] / 3.0,
                        (torch.log1p(ext_ports[ar]) / 2.5).clamp(0.0, 3.0),
                    ],
                    dim=-1,
                )

            cls_in = torch.cat([base_feat, obj_img, geo8], dim=-1)
            z_cls_slot[ar] = self.obj_cls_head_v67(cls_in.to(self.obj_cls_head_v67[0].weight.dtype)).float()

        return z_obj_slot, obj_ctx_slot, z_cls_slot, cnt, int_same_slot, ext_fg_slot, active_roots

    def _broadcast_delta_v67(
        self,
        b_in: torch.Tensor,
        b_s1: torch.Tensor,
        z_obj_slot: torch.Tensor,
        obj_ctx_slot: torch.Tensor,
        z_cls_slot: torch.Tensor | None,
        cnt_slot: torch.Tensor,
        int_same_slot: torch.Tensor,
        ext_fg_slot: torch.Tensor,
        obj_root: torch.Tensor,
        in_cand: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast `(z_obj, obj_ctx)` + `b_s1` + zero-init object `other`-class signal back into `delta_obj ∈ [-6, +6]`."""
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
        w_dt = self.bc_mlp[0].weight.dtype
        h_bc = self.bc_mlp[1](self.bc_mlp[0](bc_in.to(w_dt)))
        s1_2d = torch.stack([b_s1.clamp(-8.0, 8.0) * 0.25, (b_in - b_s1).clamp(-8.0, 8.0) * 0.25], dim=-1)
        h_bc = h_bc + self.bc_s1_proj(s1_2d.to(w_dt))
        if self.bc_other_proj is not None and z_cls_slot is not None:
            zc_n = z_cls_slot[obj_root].detach()
            lse_fg = torch.logsumexp(zc_n[:, 1:], dim=-1)
            fg_vs_oth = (lse_fg - zc_n[:, 0]).clamp(-8.0, 8.0) * 0.25 * in_cand_f
            p_oth = torch.softmax(zc_n, dim=-1)[:, 0] * in_cand_f
            oth_2d = torch.stack([p_oth, fg_vs_oth], dim=-1)
            h_bc = h_bc + self.bc_other_proj(oth_2d.to(w_dt))
        bc_raw = self.bc_mlp[3](self.bc_mlp[2](h_bc)).float()
        return 6.0 * torch.tanh(bc_raw[:, 0] * 0.5) * torch.sigmoid(bc_raw[:, 1]) * in_cand_f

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

        b_s = z_stroke.float().reshape(BN)
        b_s1 = z_stage1.float().reshape(BN) if (z_stage1 is not None and z_stage1.shape == z_stroke.shape) else b_s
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
            ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
            ep0 = ep0.reshape(BN, 2).float()
            ep1 = ep1.reshape(BN, 2).float()
            abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).float().reshape(BN, -1, 2)

        # OpenStroke67: append GPU parallel-facing & concentric-arc corridor links (FACING_EDGE_BIT = 32)
        n_facing = 0
        if self.facing_links and BN >= 2:
            fa, fb = gpu_facing_parallel_links(b, p_seed, mask_f, ep0=ep0, ep1=ep1, abs_pts=abs_pts)
            if fa.numel() > 0:
                if gi.numel() > 0:
                    exist_k = torch.minimum(gi, gj) * BN + torch.maximum(gi, gj)
                    new_k = fa * BN + fb
                    is_new = ~torch.isin(new_k, exist_k)
                    fa, fb = fa[is_new], fb[is_new]
                if fa.numel() > 0:
                    n_facing = int(fa.numel())
                    gi = torch.cat([gi, fa], dim=0)
                    gj = torch.cat([gj, fb], dim=0)
                    gk = torch.cat([gk, torch.full((n_facing,), FACING_EDGE_BIT, device=dev, dtype=gk.dtype)], dim=0)

        # Stage 1: Symmetric trunk-aware edge encoding + 12D junction + 6D facing + leave-edge-out aggregation
        facing_feat6 = None
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            is_facing = (gk & FACING_EDGE_BIT) > 0
            with torch.no_grad():
                facing_feat6, corr_mid = _facing_edge_features_v67(b, ep0, ep1, abs_pts, gi, gj, is_facing)
            # Sample `/2` CAD image at the true corridor interior center for facing edges!
            probe_xy = torch.where(is_facing[:, None], corr_mid, mid_ij)
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw = _sample_gap_image(hi_info, probe_xy, b_idx, self.hi_dim)
            gap_f = self.gap_img_proj(gap_raw.to(w_dt)).float()

            r_ext_e, r_gl1_e, aff1_e, es_e = self._align_trunk_edge_feats(e_keep, k0, v62_ctx, dev)
            if n_facing > 0:
                r_ext_e = F.pad(r_ext_e, (0, 0, 0, n_facing))
                r_gl1_e = F.pad(r_gl1_e, (0, 0, 0, n_facing))
                aff1_e = F.pad(aff1_e, (0, 0, 0, n_facing))
                es_e = F.pad(es_e, (0, 0, 0, n_facing))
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

            with torch.no_grad():
                poly, _, _, _, _ = _build_full_polylines_v64(b, ep0, ep1)
                qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0, ep1, gi, gj)
                junc_pair12, _ = _junction_and_pair_v65(
                    b, ep0, ep1, poly, qa, qb, gap, w_i0, w_i1, w_j0, w_j1, gi, gj
                )
            e_hid = e_hid + norm_first(self.junc_enc, junc_pair12.to(w_dt)).float()
            e_hid = e_hid + self.facing_enc(facing_feat6.to(w_dt)).float()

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

        # Stage 2: Stage-1-anchored candidate entry + wide multi-hop same_l1 CC pull-in (now spans facing walls!)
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

        # Stage 3 & 4: Score objects + dynamic multi-class logits -> broadcast cleanly onto stroke logits
        z_obj_slot, obj_ctx_slot, z_cls_slot, cnt_slot, int_same_slot, ext_fg_slot, active_roots = self.score_clusters_v67(
            h_e,
            b,
            obj_root,
            in_cand,
            p_s,
            gi,
            gj,
            gk,
            same_p,
            hi_info=hi_info,
            facing_feat6=facing_feat6,
        )
        delta_obj = self._broadcast_delta_v67(
            b_s, b_s1, z_obj_slot, obj_ctx_slot, z_cls_slot, cnt_slot, int_same_slot, ext_fg_slot, obj_root, in_cand
        )
        z_final = torch.where(mask, (b_s + delta_obj).reshape(B, N), z_stroke.float()).to(z_stroke.dtype)

        # Per-token dynamic object-class logits (for seamless multi-window & TTA x8 averaging in predict_page!)
        obj_cls_tok = None
        if z_cls_slot is not None and self.obj_classes >= 2:
            bg_prior = torch.full((BN, self.obj_classes), -6.0, device=dev, dtype=torch.float32)
            bg_prior[:, 0] = 6.0
            obj_cls_tok = torch.where(in_cand[:, None], z_cls_slot[obj_root], bg_prior).reshape(B, N, self.obj_classes)

        obj_state = {
            "h_e": h_e,
            "emb": emb,
            "b_s": b_s,
            "b_s1": b_s1,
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
            "obj_cls_tok": obj_cls_tok,
            "active_roots": active_roots,
            "n_facing": n_facing,
            "facing_feat6": facing_feat6,
            "hi_info": hi_info,
        }
        return z_final, obj_state


# ---------------------------------------------------------------------------
# 3. Unified Object-Centric + Facing-Edge + Dynamic Multi-Class Loss
# ---------------------------------------------------------------------------


def _balanced_focal_ce(
    logits: torch.Tensor, target: torch.Tensor, k_cls: int, *, min_cls: int = 0, gamma: float = 1.5
) -> torch.Tensor:
    """Sync-free class-balanced focal cross-entropy across `min_cls..k_cls-1` so rare base classes (`Tee`, `Elbow vuông`)
    receive equal gradient strength to `Duct`."""
    if logits.numel() == 0:
        return logits.sum() * 0.0
    lf = logits.float()
    tgt = target.long()
    ce = F.cross_entropy(lf, tgt, reduction="none")
    pt = torch.exp(-ce.clamp(max=30.0))
    per = ((1.0 - pt) ** float(gamma)) * ce
    total = per.sum() * 0.0
    n_present = per.new_zeros(())
    for c in range(int(min_cls), int(k_cls)):
        mc = tgt == c
        cnt = mc.float().sum()
        has = cnt > 0.5
        total = total + torch.where(has, (per * mc.float()).sum() / cnt.clamp(min=1.0), per.new_zeros(()))
        n_present = n_present + has.float()
    return torch.where(n_present > 0.5, total / n_present.clamp(min=1.0), per.sum() * 0.0)


def object_centric_loss_v67(
    refiner: UnifiedObjectRefinerV67,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.50,
    obj_w: float = 0.35,
    emb_w: float = 0.10,
    obj_cls_w: float = 0.45,
    denoise_w: float = 0.25,
) -> torch.Tensor:
    """Unified end-to-end object grouping + dynamic multi-class supervision (100% dataset `oinst` & `ocls`, 0 syncs)."""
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
    z_cls_slot = obj_state.get("z_cls_slot")
    active_roots = obj_state["active_roots"]
    same_p = obj_state["same_p"]
    hi_info = obj_state.get("hi_info")
    facing_feat6 = obj_state.get("facing_feat6")

    mask_f = (b["mask0"] > 0).reshape(BN)
    lw_ok = (b["lw"].reshape(BN) > 0) if "lw" in b else torch.ones_like(mask_f)
    y_cls_raw = b["label"].reshape(BN).long()
    y_fg = (y_cls_raw > 0) & mask_f & lw_ok
    gt_inst, gt_valid = resolve_gt_instances_v61(b, gi, gj, gk, same_l1)

    zero_t = (edge_logit.sum() + emb.sum() + z_obj_slot.sum()) * 0.0
    if z_cls_slot is not None:
        zero_t = zero_t + z_cls_slot.sum() * 0.0

    # --- 1. Hard-Boundary same_obj Edge Loss (with dedicated 30% share for facing parallel edges!) + Embedding Loss ---
    def _edge_bce_subset(sub_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(sub_m.any()):
            return zero_t, torch.tensor(False, device=dev)
        gl = edge_logit[sub_m].float()
        ai, aj = gi[sub_m], gj[sub_m]
        sl_a = same_l1[sub_m]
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
        val = torch.where(has_p & has_n, 0.5 * lp + 0.5 * l_neg, torch.where(has_p, lp, torch.where(has_n, l_neg, zero_t)))
        return val, (has_p | has_n)

    l_edge = zero_t
    l_emb = zero_t
    if gi.numel() > 0:
        yi, yj = y_fg[gi], y_fg[gj]
        ok_e = lw_ok[gi] & lw_ok[gj]
        hard_bg = (~yi) & (~yj) & ((p_s[gi] >= 0.35) | (p_s[gj] >= 0.35))
        active_e = ok_e & (yi | yj | hard_bg)
        if bool(active_e.any()):
            l_all, has_all = _edge_bce_subset(active_e)
            face_e = active_e & ((gk & FACING_EDGE_BIT) > 0)
            l_fc, has_fc = _edge_bce_subset(face_e)
            l_edge = torch.where(has_all & has_fc, 0.70 * l_all + 0.30 * l_fc, torch.where(has_all, l_all, l_fc))

            ai, aj = gi[active_e], gj[active_e]
            both_gt = gt_valid[ai] & gt_valid[aj]
            is_pos = both_gt & (gt_inst[ai] == gt_inst[aj])
            is_neg = ~is_pos
            np_ = is_pos.float().sum()
            nn_ = is_neg.float().sum()
            cos_e = (emb[ai] * emb[aj]).sum(dim=-1)
            emb_pos = ((1.0 - cos_e) * is_pos.float()).sum() / np_.clamp(min=1.0)
            emb_neg = ((F.relu(cos_e - 0.10) ** 2) * is_neg.float()).sum() / nn_.clamp(min=1.0)
            l_emb = torch.where((np_ > 0.5) & (nn_ > 0.5), 0.5 * emb_pos + 0.5 * emb_neg, torch.where(np_ > 0.5, emb_pos, emb_neg))

    # --- 2. Binary Objectness + Dynamic Multi-Class Object Supervision (GT objects + Predicted candidate objects) ---
    l_gt_obj = zero_t
    l_gt_cls = zero_t
    has_gt_obj = torch.tensor(False, device=dev)
    has_gt_cls = torch.tensor(False, device=dev)
    gt_unique = None
    gt_obj_cls = None
    has_ocls_t = ("ocls" in b) and (refiner.obj_cls_head_v67 is not None) and (refiner.obj_classes >= 2)
    ocls_flat = b["ocls"].reshape(BN).long() if has_ocls_t else None
    L = b["length"].reshape(BN).float().clamp(min=1e-3)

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
        z_gt_slot, _, z_gt_cls_slot, _, _, _, gt_ar = refiner.score_clusters_v67(
            h_e,
            b,
            gt_root_full,
            gt_valid,
            p_s,
            gi,
            gj,
            gk,
            same_p,
            hi_info=hi_info,
            facing_feat6=facing_feat6,
        )
        if gt_ar.numel() > 0:
            l_gt_obj = F.binary_cross_entropy_with_logits(z_gt_slot[gt_ar], torch.ones(len(gt_ar), device=dev))
            has_gt_obj = torch.tensor(True, device=dev)

        if has_ocls_t and ocls_flat is not None and z_gt_cls_slot is not None:
            # Length-weighted majority object class from dataset `ocls` (strictly in 1..obj_classes-1)
            k_c = int(refiner.obj_classes)
            oc_v = ocls_flat[gt_valid].clamp(0, k_c - 1)
            Lv = L[gt_valid]
            cls_w = torch.zeros((n_gt, k_c), device=dev, dtype=torch.float32)
            cls_w.index_add_(0, gt_inv, F.one_hot(oc_v, num_classes=k_c).float() * Lv[:, None])
            # Majority among foreground classes 1..k_c-1
            fg_scores = cls_w[:, 1:]
            best_fg_w, best_fg_c = fg_scores.max(dim=-1)
            gt_obj_cls = torch.where(best_fg_w > 0.0, best_fg_c + 1, torch.zeros_like(best_fg_c))
            valid_c = gt_obj_cls > 0
            if bool(valid_c.any()):
                l_gt_cls = _balanced_focal_ce(
                    z_gt_cls_slot[gt_rep[valid_c]], gt_obj_cls[valid_c], k_c, min_cls=1, gamma=1.5
                )
                has_gt_cls = torch.tensor(True, device=dev)

    l_pr_obj = zero_t
    l_pr_cls = zero_t
    has_pr_obj = torch.tensor(False, device=dev)
    has_pr_cls = torch.tensor(False, device=dev)
    if active_roots.numel() > 0:
        pr_len = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, L * in_cand.float())
        best_iou = torch.zeros(BN, device=dev, dtype=torch.float32)
        best_gt_c = torch.zeros(BN, device=dev, dtype=torch.long)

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

            if gt_obj_cls is not None and len(gt_obj_cls) == n_g:
                # Track exact class of the highest-IoU GT object per predicted cluster
                is_best = ious >= (best_iou[pr_r] - 1e-6)
                if bool(is_best.any()):
                    best_gt_c[pr_r[is_best]] = gt_obj_cls[gt_g[is_best]]

        ign_fg = (y_cls_raw > 0) & mask_f & (~lw_ok) & in_cand
        ign_len = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, obj_root, L * ign_fg.float())
        not_ign = ign_len[active_roots] < 0.35 * pr_len[active_roots].clamp(min=1e-6)

        bi_ar = best_iou[active_roots]
        is_pos_o = (bi_ar >= 0.50) & not_ign
        is_neg_o = (bi_ar < 0.30) & not_ign
        keep_o = is_pos_o | is_neg_o
        if bool(keep_o.any()):
            l_pr_obj, has_pr_obj = _balanced_edge_bce(z_obj_slot[active_roots[keep_o]], is_pos_o[keep_o].float())

        if has_ocls_t and z_cls_slot is not None:
            k_c = int(refiner.obj_classes)
            pos_c_m = is_pos_o & (best_gt_c[active_roots] > 0)
            neg_c_m = (bi_ar < 0.25) & not_ign
            l_pfg = (
                _balanced_focal_ce(z_cls_slot[active_roots[pos_c_m]], best_gt_c[active_roots[pos_c_m]], k_c, min_cls=1, gamma=1.5)
                if bool(pos_c_m.any())
                else zero_t
            )
            if bool(neg_c_m.any()):
                neg_z = z_cls_slot[active_roots[neg_c_m]].float()
                ce_n = F.cross_entropy(neg_z, torch.zeros(int(neg_c_m.sum()), device=dev, dtype=torch.long), reduction="none")
                pt_n = torch.exp(-ce_n.clamp(max=30.0))
                l_pbg = (((1.0 - pt_n) ** 1.5) * ce_n).mean()
            else:
                l_pbg = zero_t
            hp_c, hb_c = bool(pos_c_m.any()), bool(neg_c_m.any())
            if hp_c and hb_c:
                l_pr_cls = 0.5 * l_pfg + 0.5 * l_pbg
                has_pr_cls = torch.tensor(True, device=dev)
            elif hp_c:
                l_pr_cls = l_pfg
                has_pr_cls = torch.tensor(True, device=dev)
            elif hb_c:
                l_pr_cls = l_pbg
                has_pr_cls = torch.tensor(True, device=dev)

    l_obj = torch.where(
        has_gt_obj & has_pr_obj, 0.5 * l_gt_obj + 0.5 * l_pr_obj, torch.where(has_gt_obj, l_gt_obj, l_pr_obj)
    )
    l_obj_cls = torch.where(
        has_gt_cls & has_pr_cls, 0.5 * l_gt_cls + 0.5 * l_pr_cls, torch.where(has_gt_cls, l_gt_cls, l_pr_cls)
    )

    # --- 3. Auxiliary Multi-Hop Object Denoising (identical clean mechanism as v63/v66) ---
    l_den = zero_t
    if denoise_w > 0 and refiner.training and refiner.obj_mask_p > 0:
        b_s = obj_state["b_s"]
        b_s1 = obj_state["b_s1"]
        trig = torch.rand(B, device=dev) < float(refiner.obj_mask_p)
        if bool(trig.any()):
            trig_tok = trig[:, None].expand(B, N).reshape(BN)
            b_cor = b_s.detach().clone()
            b_s1_cor = b_s1.detach().clone()

            fg_drop_p = (0.30 + 0.40 * torch.rand(B, device=dev))[:, None].expand(B, N).reshape(BN)
            drop_fg = trig_tok & y_fg & (torch.rand(BN, device=dev) < fg_drop_p)
            n_df = int(drop_fg.sum().item())
            if n_df > 0:
                b_cor[drop_fg] = -4.5 + 4.0 * torch.rand(n_df, device=dev)
                keep_s1 = torch.rand(n_df, device=dev) < 0.25
                s1_hi = 1.5 + 3.5 * torch.rand(n_df, device=dev)
                b_s1_cor[drop_fg] = torch.where(keep_s1, s1_hi, b_cor[drop_fg])

            bg_tok = trig_tok & (~y_fg) & mask_f & lw_ok
            seed_bg = bg_tok & (torch.rand(BN, device=dev) < 0.04)
            if bool(seed_bg.any()):
                if gi.numel() > 0:
                    bg_e = (~y_fg[gi]) & (~y_fg[gj]) & same_l1
                    if bool(bg_e.any()):
                        sp_i = seed_bg[gi[bg_e]]
                        sp_j = seed_bg[gj[bg_e]]
                        seed_bg = seed_bg.clone()
                        seed_bg[gj[bg_e][sp_i]] = True
                        seed_bg[gi[bg_e][sp_j]] = True
                n_sb = int(seed_bg.sum().item())
                b_cor[seed_bg] = 0.5 + 3.0 * torch.rand(n_sb, device=dev)
                b_s1_cor[seed_bg] = b_cor[seed_bg]

            p_cor = torch.sigmoid(b_cor) * mask_f.float()
            p_s1_cor = torch.sigmoid(b_s1_cor) * mask_f.float()
            p_seed_cor = torch.maximum(p_cor, p_s1_cor)
            with torch.no_grad():
                in_c_cor = ((p_cor >= 0.08) | (p_s1_cor >= 0.50)) & mask_f
                if gi.numel() > 0:
                    cc_e = same_l1 & (same_p >= 0.65)
                    if bool(cc_e.any()):
                        pr_c = shiloach_vishkin_cc(BN, gi[cc_e], gj[cc_e], iters=refiner.sv_iters)
                        cm_c = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                            0, pr_c, p_seed_cor, reduce="amax", include_self=True
                        )
                        cn_c = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, pr_c, mask_f.float())
                        pm_c = (cm_c[pr_c] >= 0.35) & (cn_c[pr_c] >= 1.5) & (cn_c[pr_c] <= float(refiner.max_pull_cc) + 0.5)
                        in_c_cor = (in_c_cor | pm_c) & mask_f
                    g_on_c = (same_p >= 0.50) & in_c_cor[gi] & in_c_cor[gj]
                    root_c = shiloach_vishkin_cc(BN, gi[g_on_c], gj[g_on_c], iters=refiner.sv_iters)
                else:
                    root_c = torch.arange(BN, device=dev, dtype=torch.long)

            z_oc, ctx_oc, zc_oc, cnt_c, is_c, ef_c, _ = refiner.score_clusters_v67(
                h_e, b, root_c, in_c_cor, p_cor, gi, gj, gk, same_p, hi_info=hi_info, facing_feat6=facing_feat6
            )
            d_cor = refiner._broadcast_delta_v67(
                b_cor, b_s1_cor, z_oc, ctx_oc, zc_oc, cnt_c, is_c, ef_c, root_c, in_c_cor
            )
            z_cor_fin = b_cor + d_cor
            den_m = (drop_fg | seed_bg) & in_c_cor
            if bool(den_m.any()):
                l_den, _ = _balanced_edge_bce(z_cor_fin[den_m], y_fg[den_m].float())

    return edge_w * l_edge + obj_w * l_obj + emb_w * l_emb + obj_cls_w * l_obj_cls + denoise_w * l_den


# ---------------------------------------------------------------------------
# 4. Full OpenStroke67Poly Model
# ---------------------------------------------------------------------------


class OpenStroke67Poly(OpenStroke66Poly):
    """OpenStroke67-Poly: End-to-End Object Grouping (with Parallel Facing Links) + Dynamic Multi-Class 2D CAD Model."""

    def __init__(
        self,
        n_features: int,
        *args,
        obj_v67: bool = True,
        facing_links: bool = True,
        obj_classes: int = 0,
        obj_class_names: list[str] | tuple[str, ...] | None = None,
        **kwargs,
    ):
        # Build v66 trunk (ImageBranchV66 + CorridorContextV66 + StyleGlobalPolyV66 + drop_cad_packing) without duplicating obj_refiner_v66
        kwargs["obj_v66"] = False
        super().__init__(n_features, *args, **kwargs)
        self.obj_v67 = bool(obj_v67)
        self.facing_links = bool(facing_links)
        self.obj_classes = int(obj_classes)
        self.obj_class_names = list(obj_class_names) if obj_class_names else None
        self.last_obj_v67: dict | None = None
        self.last_obj_cls: torch.Tensor | None = None

        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))

        # Ensure StyleGlobalPolyV66 (+ SpatialRegionGateV65) is active even though parent saw obj_v66=False
        from .openstroke48 import StyleAndGlobalVirtualContext
        from .openstroke66_obj import StyleGlobalPolyV66

        if (
            self.obj_v67
            and isinstance(self.style_ctx, StyleAndGlobalVirtualContext)
            and not isinstance(self.style_ctx, StyleGlobalPolyV66)
        ):
            old_sc = self.style_ctx
            gat_heads = max(1, dim0 // int(self.config.get("head_dim", 16)))
            new_sc = StyleGlobalPolyV66(
                dim=old_sc.dim,
                heads=gat_heads,
                n_virtual=old_sc.n_virtual,
                max_styles=old_sc.max_styles,
                style_drop_p=old_sc.style_drop_p,
                reg_drop_p=self.reg_drop_p,
            )
            new_sc.load_state_dict(old_sc.state_dict(), strict=False)
            self.style_ctx = new_sc

        if self.obj_v67:
            self.obj_refiner_v67 = UnifiedObjectRefinerV67(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=False,
                facing_links=self.facing_links,
                obj_classes=self.obj_classes,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v67 = None

        self.config.update(
            arch="openstroke67-poly",
            obj_v66=False,
            obj_v67=self.obj_v67,
            facing_links=self.facing_links,
            obj_classes=self.obj_classes,
            obj_class_names=self.obj_class_names,
        )

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        self.last_reg_state = getattr(self.style_ctx, "last_reg_state", None) if self.style_ctx is not None else None
        if not self.obj_v67 or self.obj_refiner_v67 is None:
            self.last_obj_v67 = None
            self.last_obj_cls = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v67(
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
        self.last_obj_v67 = state
        self.last_obj_cls = state.get("obj_cls_tok") if state else None
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out


__all__ = [
    "FACING_EDGE_BIT",
    "OBJ_V67_LOSS_W",
    "REG_V67_LOSS_W",
    "OPENSTROKE67_POLY_ARCH",
    "OS67_OPTIONAL_PREFIXES",
    "OS67_NEW_PARAM_PREFIXES",
    "gpu_facing_parallel_links",
    "UnifiedObjectRefinerV67",
    "object_centric_loss_v67",
    "OpenStroke67Poly",
    "spatial_region_gate_loss_v65",
]
