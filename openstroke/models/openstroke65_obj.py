"""OpenStroke65-Line: Spatial Region Gate + Junction-Topology & Line-Graph Edge Consensus (`openstroke65-line`, docs/OPENSTROKE65.md, H203 / F359).

Evidence-driven evolution of ``OpenStroke64-Line`` (`E186d` PLUMBING `Val-81 0.892 / Test OOD-73 0.945 / OKR 0.972`,
RAW Object `0.427 Val / 0.435 Test` vs Graph Ceiling `0.876 Val / 0.927 Test`), solving BOTH remaining architectural
bottlenecks for 1D pipe networks (PLUMBING binary AND FIRE 3-class, including dashed mains and monochrome plans):

  1. **`SpatialRegionGateV65` inside `StyleGlobalV65` (~+17.7K zero-init params, strictly `D_4`-invariant)**:
     Replaces blind reliance on whole-page `PageGate` (`1x1` global scalar, which both killed sparse storm-drain plan
     `p111` to `0.000` AND could not suppress a 3D isometric inset sitting next to a 2D plan on the same sheet) with
     a smooth, tie-free, 100% `D_4`-equivariant `4x4` isotropic soft spatial grid (`16` anchors in `{-0.75,-0.25,
     +0.25,+0.75}^2`). Each cell pools stroke features plus `D_4`-invariant orientation statistics (`|cos(2θ)|` vs
     `|sin(2θ)|` — cleanly separating `0°/90°` 2D floor plans from `30°/150°` 3D isometric diagrams!), runs 1
     position-free self-attention block across non-empty cells, predicts per-cell positivity `reg_logit (B, 16)`
     (`spatial_region_gate_loss_v65`, zero extra labels), and adds a zero-init residual modulation back to `h` while
     raising whole-page `page_gate_drop_p` to `0.40`.
  2. **Exact Symmetric Junction & Pair Features (`_junction_and_pair_v65`, 12D, 0 params, 100% GPU)**:
     Directly targets the exact forensic causes of `v64` RAW object errors (`6,650` same-color touching `DIFF_FP` edges
     on Test OOD with `78.5%` `ep <= 2 pt` / `48.4%` perpendicular, plus `17,492` Val & `29,436` Test `SAME_FN` edges on
     short `0.8-3.5 pt` segments and `tc=0 <-> tc=2` same-color dot attachments):
       - Exact endpoint-to-segment distance `[min, max]`, cleanly separating `L/collinear` (`ep-ep`), `T-junction`
         (one endpoint on the other's interior), and true mid-to-mid `X-crossing` (`+` pipe crossings!).
       - True local endpoint tangent alignment `|u_gap_i . u_gap_j|` & gap-ray collinearity `cos_ray_min` (works on
         curved arcs and `0.8-3.5 pt` pieces where whole-stroke `dir_cos2` is noisy!).
       - Explicit `is_perp_touch`, `same_rgb_any_sf` + `is_fill_dot_touch` (connects `tc=2` same-color dots/valves to
         `tc=0` pipes!), sharp width-step indicator `(dlw > 0.22)` (`163x` `diff_tn / same_tp` separation!), and
         symmetric length ratio `min(L_i, L_j) / max(L_i, L_j)`.
  3. **2-Step Foreground-Gated Line-Graph Edge Consensus (`UnifiedObjectRefinerV65`, ~+19.5K zero-init params)**:
     Adapted from Line-Graph GNN / Dual-Primal Graph CNN (Chen et al., ICLR 2019; Monti et al., 2018). Instead of
     scoring each edge in 0-hop isolation (or drowning edge context under 15 background wall neighbors), runs 2 fast
     GPU message-passing steps over incident foreground-weighted edges (`w_uv = p_s[v] * (0.15 + 0.85 * p_e)`):
       - Pulls weak `0.8-3.5 pt` micro-edges UP along clean 2-way continuation chains (fixing fragmented dashed/curved
         pipes on BOTH PLUMBING and dashed FIRE mains!), AND
       - Feeds self-excluded collinear-continuation strength `other_col` at each endpoint so competing `90°` `T/X`
         monochrome crossing edges get pushed DOWN!
  4. **Calibrated Hard-Boundary + Junction-Margin Object Loss (`object_centric_loss_v65`, 0 extra labels)**:
     - Normalized focal (`gamma=1.0`, weight clamped `[0.25, 4.0]`) inside near (`diff_w=0.75, same_diff_w=0.80`) &
       long-gap (`diff_w=0.70, same_diff_w=0.75`) regimes with `0.75 / 0.25` deep supervision on `(s_final, s_v64)`.
     - **Junction Transitive Margin Loss (`l_trans`, weight `0.15`)**: at every node `u` having both GT `SAME_obj` and
       GT `DIFF_obj` edges, enforces `min_same_u - max_diff_u >= 2.0` via 6-line GPU `scatter_reduce`!
     - **Separated Contrastive `l_emb`**: allocates `70%` of negative weight to touching `is_diff_fg` pipes instead of
       letting `15x` more background wall edges drown `is_diff_fg`.

All new operators are strictly 8-fold dihedral (`D_4`), path-reversal, `(i<->j)` edge-swap, and 0-PDF-layer invariant,
with **bit-exact Step-0 warm-start parity (`max|dz| = 0, max|de| = 0`)** from `OpenStroke64-Line` (`E186d` & `E185`)
and **100% weight transfer compatibility** between 3-class FIRE and binary PLUMBING.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .lean import norm_first
from .openstroke2 import flat_links
from .openstroke48 import _GlobalBlock, _init_weights, _zero_linear, live_visual_style_ids
from .openstroke49 import StyleGlobalV49
from .openstroke51 import exact_endpoints_from_pts, shiloach_vishkin_cc
from .openstroke60_line import _balanced_edge_bce
from .openstroke61_obj import _FRAC_C_I, _symmetric_edge_geo_v61, resolve_gt_instances_v61
from .openstroke63_obj import _balanced_class_ce, gpu_same_style_dash_links
from .openstroke64_obj import (
    OPENSTROKE64_LINE_ARCH,
    OS64_NEW_PARAM_PREFIXES,
    OS64_OPTIONAL_PREFIXES,
    OpenStroke64Line,
    UnifiedObjectRefinerV64,
    _build_full_polylines_v64,
    _closest_endpoints_v64,
    _endpoint_and_pen_dash_v64,
    _gap_ray_barrier_v64,
    _sample_gap_ray_v64,
)

_DIR_COS2_I = FEATURE_NAMES.index("dir_cos2")
_DIR_SIN2_I = FEATURE_NAMES.index("dir_sin2")

#: Unified object-centric loss weight in Trainer for OpenStroke65-Line.
OBJ_V65_LOSS_W = 0.55
#: Auxiliary spatial region gate loss weight (zero extra labels; 4x4 isotropic D4-invariant grid).
REG_V65_LOSS_W = 0.15

#: Architecture switches for OpenStroke65-Line in ``openstroke.models.ARCHS``.
OPENSTROKE65_LINE_ARCH = {
    **OPENSTROKE64_LINE_ARCH,
    "obj_v64": False,
    "obj_v65": True,
    "page_gate_drop_p": 0.40,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v64 checkpoints via ``load_weights(..., new_heads=True)``.
OS65_OPTIONAL_PREFIXES = (
    *OS64_OPTIONAL_PREFIXES,
    "obj_refiner_v65.",
    "style_ctx.reg_gate.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS65_NEW_PARAM_PREFIXES = (
    *OS64_NEW_PARAM_PREFIXES,
    "obj_refiner_v65.",
    "style_ctx.reg_gate.",
)


# ---------------------------------------------------------------------------
# 1. D_4-Invariant Soft 4x4 Spatial Region Gate (`SpatialRegionGateV65` + `StyleGlobalV65`)
# ---------------------------------------------------------------------------


def _sum_cells(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``sum_n w[b, n, k] * x[b, n, c]``. A sum over a whole window (lengths in pt) passes 65,504, the largest fp16 number: this one
    overflow made GPUs without bf16 (T4, RTX 20xx) run the entire model in fp32. fp16 autocast sums it in fp32; bf16 and fp32 unchanged."""
    dev = w.device.type
    if torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == torch.float16:
        with torch.autocast(dev, enabled=False):
            return torch.einsum("bnk,bnc->bkc", w.float(), x.float())
    return torch.einsum("bnk,bnc->bkc", w, x)


class SpatialRegionGateV65(nn.Module):
    """Smooth, tie-free, 100% `D_4`-equivariant 4x4 spatial region gate (~17.7K zero-init params).

    Assigns strokes softly to 16 `D_4`-closed anchor centers `{-0.75, -0.25, +0.25, +0.75}^2` inside the window's
    isotropic bounding square, pools `h` plus `D_4`-invariant orientation/density cues (`|cos(2θ)|` vs `|sin(2θ)|` —
    separating `0°/90°` 2D floor plans from `30°/150°` 3D isometric insets!), runs 1 position-free self-attention block
    over active cells, predicts per-cell positivity `reg_logit (B, 16)`, and modulates `h` via a zero-initialized head.
    """

    def __init__(self, dim: int, reg_dim: int = 32, heads: int = 4, sigma: float = 0.30, drop_p: float = 0.20):
        super().__init__()
        self.dim = int(dim)
        self.reg_dim = int(reg_dim)
        self.sigma = float(sigma)
        self.drop_p = float(drop_p)

        coords = torch.tensor([-0.75, -0.25, 0.25, 0.75], dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        anchors = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (16, 2) — closed under all 8 D_4 ops!
        self.register_buffer("anchors", anchors, persistent=False)

        self.norm_in = nn.LayerNorm(self.dim)
        self.reg_in = nn.Sequential(
            nn.Linear(self.dim + 7, self.reg_dim),
            nn.GELU(),
            nn.Linear(self.reg_dim, self.reg_dim),
        )
        self.block = _GlobalBlock(self.reg_dim, heads=heads)
        self.norm_out = nn.LayerNorm(self.reg_dim)
        self.reg_head = nn.Sequential(
            nn.LayerNorm(self.reg_dim),
            nn.Linear(self.reg_dim, self.reg_dim // 2),
            nn.GELU(),
            nn.Linear(self.reg_dim // 2, 1),
        )
        self.reg_mod = nn.Linear(self.reg_dim + 1, self.dim)

        self.apply(_init_weights)
        _zero_linear(self.reg_mod)
        self.last_reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        B, N, C = h.shape
        self.last_reg_state = None
        if N == 0:
            return h
        dev = h.device
        mask = b["mask0"] > 0  # (B, N)
        mf = mask.float()

        with torch.no_grad():
            xy = b["xy0"].float()  # (B, N, 2)
            big = xy.new_full((), 1e9)
            xy_lo = torch.where(mask[..., None], xy, big).amin(dim=1)  # (B, 2)
            xy_hi = torch.where(mask[..., None], xy, -big).amax(dim=1)  # (B, 2)
            has_any = mask.any(dim=1)  # (B,)
            ctr = torch.where(has_any[:, None], 0.5 * (xy_lo + xy_hi), torch.zeros_like(xy_lo))
            span = torch.where(has_any[:, None], (xy_hi - xy_lo).clamp(min=0.0), torch.ones_like(xy_lo))
            half_span = (0.5 * span.amax(dim=-1, keepdim=True)).clamp(min=1.0)  # isotropic square -> exact D_4!
            p = ((xy - ctr[:, None, :]) / half_span[:, None, :]).clamp(-1.2, 1.2)  # (B, N, 2)

            anc = self.anchors.to(device=dev, dtype=torch.float32)  # (16, 2)
            d2 = ((p[:, :, None, :] - anc[None, None, :, :]) ** 2).sum(dim=-1)  # (B, N, 16)
            inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
            w = torch.softmax(-d2 * inv_2s2, dim=-1) * mf[:, :, None]  # (B, N, 16)

            L = b["length"].float().clamp(min=1e-3) * mf  # (B, N)
            wL = w * L[:, :, None]  # (B, N, 16)
            cell_cnt = w.sum(dim=1)  # (B, 16)
            cell_len = wL.sum(dim=1)  # (B, 16)
            inv_len = 1.0 / cell_len.clamp(min=1e-3)

            xf = b["x"].float()
            abs_c2 = xf[..., _DIR_COS2_I].abs().clamp(0.0, 1.0)
            abs_s2 = xf[..., _DIR_SIN2_I].abs().clamp(0.0, 1.0)
            is_c = (xf[..., _FRAC_C_I] > 0.05).float()
            is_f = (xf[..., HAS_FILL] > 0.5).float()
            lw = xf[..., LOG_WIDTH].clamp(0.0, 5.0) / 3.0

            # Length-weighted D_4-invariant spatial cell descriptors (B, 16, 7)
            feats5 = torch.stack([abs_c2, abs_s2, is_c, is_f, lw], dim=-1)  # (B, N, 5)
            cell_f5 = _sum_cells(wL, feats5) * inv_len[:, :, None]
            cell_g7 = torch.cat(
                [
                    (torch.log1p(cell_cnt) / 8.0)[..., None],
                    (torch.log1p(cell_len) / 9.0)[..., None],
                    cell_f5,
                ],
                dim=-1,
            )  # (B, 16, 7)

        hn = self.norm_in(h).float() * mf[:, :, None]
        cell_h = _sum_cells(w, hn) / cell_cnt.clamp(min=1e-4)[:, :, None]  # (B, 16, C)

        w_dt = self.reg_in[0].weight.dtype
        r_tok = self.reg_in(torch.cat([cell_h, cell_g7], dim=-1).to(w_dt))  # (B, 16, reg_dim)
        empty_c = cell_cnt < 0.25  # (B, 16)
        # Ensure at least 1 unmasked cell per batch item so multi-head attention never produces NaN
        all_empty = empty_c.all(dim=1, keepdim=True)
        kpm = empty_c & (~all_empty)
        r_tok = self.norm_out(self.block(r_tok, key_padding_mask=kpm))

        reg_logit = self.reg_head(r_tok).squeeze(-1).float()  # (B, 16)
        self.last_reg_state = (reg_logit, w.detach(), cell_cnt.detach())

        reg_prob = torch.sigmoid(reg_logit)  # (B, 16)
        tok_n = torch.einsum("bnk,bkd->bnd", w.to(r_tok.dtype), r_tok)  # (B, N, reg_dim)
        prob_n = torch.einsum("bnk,bk->bn", w, reg_prob)[..., None].to(r_tok.dtype)  # (B, N, 1)

        upd = self.reg_mod(torch.cat([tok_n, prob_n], dim=-1).to(self.reg_mod.weight.dtype))
        if self.training and self.drop_p > 0.0:
            keep = (torch.rand(B, device=dev) >= self.drop_p).to(upd.dtype)[:, None, None]
            upd = upd * keep
        return h + upd.to(h.dtype) * mask[..., None].to(h.dtype)


class StyleGlobalV65(StyleGlobalV49):
    """StyleGlobalV49 + zero-init `SpatialRegionGateV65` (100% weight compatible with v49-v64 checkpoints)."""

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_virtual: int = 4,
        max_styles: int = 128,
        style_drop_p: float = 0.45,
        page_gate: bool = True,
        page_gate_drop_p: float = 0.40,
        reg_drop_p: float = 0.20,
    ):
        super().__init__(
            dim=dim,
            heads=heads,
            n_virtual=n_virtual,
            max_styles=max_styles,
            style_drop_p=style_drop_p,
            page_gate=page_gate,
            page_gate_drop_p=page_gate_drop_p,
        )
        self.reg_gate = SpatialRegionGateV65(dim=dim, reg_dim=32, heads=heads, drop_p=reg_drop_p)
        self.last_reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        h = super().forward(h, b)
        h = self.reg_gate(h, b)
        self.last_reg_state = self.reg_gate.last_reg_state
        return h


def spatial_region_gate_loss_v65(
    reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    b: dict,
    *,
    pos_weight: float = 2.0,
    label_smoothing: float = 0.05,
    logit_cap: float = 4.0,
) -> torch.Tensor:
    """Recall-safe calibrated spatial 4x4 cell positivity loss (0 extra labels; suppresses 3D insets & rescues sparse plans)."""
    if reg_state is None or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)
    reg_logit, w, cell_cnt = reg_state  # (B, 16), (B, N, 16), (B, 16)
    mask = b["mask0"] > 0
    lw_ok = (b["lw"] > 0) if "lw" in b else torch.ones_like(mask)
    y_fg = (b["label"] > 0) & mask & lw_ok  # (B, N)
    cell_fg = (w * y_fg[:, :, None].float()).sum(dim=1)  # (B, 16)
    has_strokes = cell_cnt >= 0.5
    is_pos = has_strokes & (cell_fg >= 0.5)
    is_neg = has_strokes & (cell_fg < 0.05)
    keep = is_pos | is_neg
    if not bool(keep.any()):
        return reg_logit.sum() * 0.0

    z = float(logit_cap) * torch.tanh(reg_logit[keep].float() / float(logit_cap))
    yf = is_pos[keep].float()
    eps = float(label_smoothing)
    tgt = yf * (1.0 - eps) + (1.0 - yf) * eps
    pw = torch.where(yf > 0.5, torch.full_like(yf, float(pos_weight)), torch.ones_like(yf))
    per = F.binary_cross_entropy_with_logits(z, tgt, reduction="none") * pw
    return per.sum() / pw.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# 2. Exact Symmetric Junction, Crossing & Pair Style Features (0 params, 100% GPU)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _junction_and_pair_v65(
    b: dict,
    ep0: torch.Tensor,
    ep1: torch.Tensor,
    poly: torch.Tensor,
    qa: torch.Tensor,
    qb: torch.Tensor,
    gap: torch.Tensor,
    w_i0: torch.Tensor,
    w_i1: torch.Tensor,
    w_j0: torch.Tensor,
    w_j1: torch.Tensor,
    gi: torch.Tensor,
    gj: torch.Tensor,
    *,
    touch_tol: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly `(i<->j)`-symmetric, path-reversal- & `D_4`-invariant 12D junction/pair features `junc_pair12`
    and local endpoint tangent cosine `cos_ep_tan (E,)` (0 params, 0 PDF layers, 100% GPU).

    Separates:
      - `ep-ep` L-bend / collinear continuation vs `T-junction` (one endpoint terminates on the other's interior)
        vs true mid-to-mid `X-crossing` (`+` pipe intersections!),
      - true local endpoint tangent continuity (crucial for curved arcs & `0.8-3.5 pt` short fragments!),
      - monochrome width steps (`dlw > 0.22`) and `tc=0 <-> tc=2` same-color dot/valve attachments!
    """
    B, N = b["mask0"].shape
    BN = B * N
    E = gi.numel()
    dev = b["x"].device
    if E == 0 or BN == 0:
        return (
            torch.zeros((0, 12), device=dev, dtype=torch.float32),
            torch.zeros((0,), device=dev, dtype=torch.float32),
        )

    xf = b["x"].reshape(BN, -1).float()
    L = b["length"].reshape(BN).float().clamp(min=1e-4)

    # Exact local end tangents (sign flips cleanly under path reversal -> |dot| is bit-exact invariant!)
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

    # Soft-selected gap-facing local tangents (tie-free, path-reversal sign-equivariant)
    ug_i = w_i0[:, None] * u0[gi] + w_i1[:, None] * u1[gi]
    ug_j = w_j0[:, None] * u0[gj] + w_j1[:, None] * u1[gj]
    ug_i = ug_i / ug_i.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ug_j = ug_j / ug_j.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_ep_tan = (ug_i * ug_j).sum(dim=-1).abs().clamp(0.0, 1.0)

    # Local tangent alignment with gap ray (qa -> qb)
    rv_gap = qb - qa
    r_gap_len = rv_gap.norm(dim=-1, keepdim=True)
    u_ray = rv_gap / r_gap_len.clamp(min=1e-6)
    has_ray = (r_gap_len.squeeze(-1) > 0.5).float()
    c_ri = (ug_i * u_ray).sum(dim=-1).abs().clamp(0.0, 1.0)
    c_rj = (ug_j * u_ray).sum(dim=-1).abs().clamp(0.0, 1.0)
    cos_ray_min = torch.minimum(c_ri, c_rj) * has_ray + cos_ep_tan * (1.0 - has_ray)

    # Exact endpoint-to-chord distance (both directions) & mid-to-mid X-crossing test
    ai, bi_p = ep0[gi], ep1[gi]
    aj, bj_p = ep0[gj], ep1[gj]
    di_v = bi_p - ai
    dj_v = bj_p - aj
    li2 = (di_v * di_v).sum(dim=-1).clamp(min=1e-8)
    lj2 = (dj_v * dj_v).sum(dim=-1).clamp(min=1e-8)

    # Min distance from i's endpoints (ai, bi_p) onto chord j (aj -> bj_p), and vice versa
    t_a_j = (((ai - aj) * dj_v).sum(dim=-1) / lj2).clamp(0.0, 1.0)
    t_b_j = (((bi_p - aj) * dj_v).sum(dim=-1) / lj2).clamp(0.0, 1.0)
    d_i_to_j = torch.minimum(
        (ai - (aj + t_a_j[:, None] * dj_v)).norm(dim=-1),
        (bi_p - (aj + t_b_j[:, None] * dj_v)).norm(dim=-1),
    )
    t_a_i = (((aj - ai) * di_v).sum(dim=-1) / li2).clamp(0.0, 1.0)
    t_b_i = (((bj_p - ai) * di_v).sum(dim=-1) / li2).clamp(0.0, 1.0)
    d_j_to_i = torch.minimum(
        (aj - (ai + t_a_i[:, None] * di_v)).norm(dim=-1),
        (bj_p - (ai + t_b_i[:, None] * di_v)).norm(dim=-1),
    )
    ep_seg_min = torch.minimum(d_i_to_j, d_j_to_i)
    ep_seg_max = torch.maximum(d_i_to_j, d_j_to_i)

    # True interior segment-segment X-crossing test (`t, q in (0.06, 0.94)` & neither endpoint at intersection)
    denom = di_v[:, 0] * dj_v[:, 1] - di_v[:, 1] * dj_v[:, 0]
    non_par = denom.abs() > (1e-4 * li2.sqrt() * lj2.sqrt()).clamp(min=1e-8)
    safe_den = torch.where(non_par, denom, torch.ones_like(denom))
    diff_a = aj - ai
    t_x = (diff_a[:, 0] * dj_v[:, 1] - diff_a[:, 1] * dj_v[:, 0]) / safe_den
    q_x = (diff_a[:, 0] * di_v[:, 1] - diff_a[:, 1] * di_v[:, 0]) / safe_den
    is_x_cross = non_par & (t_x > 0.06) & (t_x < 0.94) & (q_x > 0.06) & (q_x < 0.94) & (gap > float(touch_tol))

    tol = float(touch_tol)
    is_ep_ep = gap <= tol
    is_t_junc = (ep_seg_min <= tol) & (~is_ep_ep) & (ep_seg_max > tol)
    is_perp_touch = ((ep_seg_min <= tol) | is_x_cross) & (cos_ep_tan < 0.35)

    # Visual style pair cues: same-color mixed fill/stroke (`tc=0 <-> tc=2` dots!), width step, length ratio
    hs = xf[:, HAS_STROKE] > 0.5
    hf = xf[:, HAS_FILL] > 0.5
    rgb = torch.where(hs[:, None], xf[:, STROKE], xf[:, FILL])
    lw = xf[:, LOG_WIDTH]
    drgb = (rgb[gi] - rgb[gj]).abs().amax(dim=-1)
    dlw = (lw[gi] - lw[gj]).abs()

    same_rgb_any_sf = drgb <= 0.08
    li_s, lj_s = L[gi], L[gj]
    l_min = torch.minimum(li_s, lj_s)
    l_max = torch.maximum(li_s, lj_s).clamp(min=1e-4)
    is_fill_dot_touch = (hf[gi] != hf[gj]) & same_rgb_any_sf & (l_min <= 18.0) & (ep_seg_min <= tol)
    diff_w_step = dlw > 0.22
    len_ratio = (l_min / l_max).clamp(0.0, 1.0)

    junc_pair12 = torch.stack(
        [
            torch.log1p(ep_seg_min) / 4.0,
            torch.log1p(ep_seg_max) / 4.0,
            is_ep_ep.float(),
            is_t_junc.float(),
            is_x_cross.float(),
            cos_ep_tan,
            cos_ray_min,
            is_perp_touch.float(),
            same_rgb_any_sf.float(),
            is_fill_dot_touch.float(),
            diff_w_step.float(),
            len_ratio,
        ],
        dim=-1,
    )
    return junc_pair12, cos_ep_tan


# ---------------------------------------------------------------------------
# 3. UnifiedObjectRefinerV65 (+19.5K zero-init params over v64; 2-step FG Line-Graph Consensus)
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV65(UnifiedObjectRefinerV64):
    """OpenStroke65-Line Stage-3 refiner (+19.5K params over v64; bit-exact Step-0 parity `< 1e-5` from `E185`/`E186d`).

    Keeps 100% of `UnifiedObjectRefinerV64` (`same_obj_v64` intact) and stacks:
      1. `junc_pair12` (12D exact symmetric crossing / T-junction / local endpoint tangent / width-step / dot-touch),
      2. **2-Step Foreground-Gated Line-Graph Edge Consensus** (`lg_steps`, `lg_heads` zero-init): aggregates incident
         foreground edge states & self-excluded collinear-continuation cues (`other_col`) without wall drowning!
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
        lg_steps: int = 2,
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
            gap_ray_proj_dim=gap_ray_proj_dim,
        )
        self.lg_num_steps = int(lg_steps)
        ec = int(edge_ctx_dim)  # 32

        # Fuse v64 edge embedding + junction/crossing/tangent/pair cues -> 32D line-graph edge state
        # [e_hid(32), junc_pair12(12), ep_topo6(6), ray_bar4(4), cls_edge4(4), gap_flag3(3)] = 61D
        lg_in_dim = ec + 12 + 6 + 4 + 4 + 3
        self.edge_v65_in = nn.Sequential(
            nn.LayerNorm(lg_in_dim),
            nn.Linear(lg_in_dim, ec),
            nn.GELU(),
        )
        # 2-step foreground-gated line-graph message passing:
        # [e_curr(32), 0.5*(other_i+other_j)(32), |other_i-other_j|(32), graph_ctx6(6), s_curr(1)] = 103D -> 32D
        step_in_dim = 3 * ec + 6 + 1
        self.lg_steps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(step_in_dim),
                    nn.Linear(step_in_dim, 48),
                    nn.GELU(),
                    nn.Linear(48, ec),
                )
                for _ in range(self.lg_num_steps)
            ]
        )
        self.lg_heads = nn.ModuleList([nn.Linear(ec, 1) for _ in range(self.lg_num_steps)])

        self.edge_v65_in.apply(_init_weights)
        self.lg_steps.apply(_init_weights)
        for head in self.lg_heads:
            _zero_linear(head)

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

        # Stage 1: v64 edge score + v65 junction/pair features + 2-step foreground-gated line-graph edge consensus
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
            same_obj_v64 = same_obj_v63 + self.edge_v64_mlp(v64_in.to(w_dt)).float().squeeze(-1)

            # --- OpenStroke65: exact junction/pair features + 2-step foreground-gated line-graph edge consensus ---
            junc_pair12, cos_ep_tan = _junction_and_pair_v65(
                b, ep0, ep1, poly, qa, qb, gap, w_i0, w_i1, w_j0, w_j1, gi, gj,
            )
            e_curr = e_hid + self.edge_v65_in(
                torch.cat([e_hid, junc_pair12, ep_topo6, ray_bar4, cls_edge4, gap_flag3], dim=-1).to(w_dt)
            ).float()
            s_curr = same_obj_v64

            # Precompute foreground neighbor degree per node (wall edges automatically get ~0 weight!)
            pi_fg = p_s[gi]
            pj_fg = p_s[gj]
            fg_deg = torch.zeros(BN, device=dev, dtype=torch.float32)
            fg_deg.index_add_(0, gi, pj_fg)
            fg_deg.index_add_(0, gj, pi_fg)
            other_fg_deg_i = (fg_deg[gi] - pj_fg).clamp(min=0.0)
            other_fg_deg_j = (fg_deg[gj] - pi_fg).clamp(min=0.0)
            fg_deg2 = torch.stack(
                [
                    torch.log1p(torch.minimum(other_fg_deg_i, other_fg_deg_j)) / 2.5,
                    torch.log1p(torch.maximum(other_fg_deg_i, other_fg_deg_j)) / 2.5,
                ],
                dim=-1,
            )
            is_col_e = (cos_ep_tan > 0.80).float()

            for step_mlp, step_head in zip(self.lg_steps, self.lg_heads):
                pe_det = torch.sigmoid(s_curr.detach())
                gate_e = 0.15 + 0.85 * pe_det
                # Edge (i, j) contributes weight pj_fg * gate_e to node i, and pi_fg * gate_e to node j
                wi_e = pj_fg * gate_e
                wj_e = pi_fg * gate_e

                msg_sum = torch.zeros((BN, self.edge_ctx_dim), device=dev, dtype=torch.float32)
                w_sum = torch.zeros(BN, device=dev, dtype=torch.float32)
                msg_sum.index_add_(0, gi, e_curr * wi_e[:, None])
                msg_sum.index_add_(0, gj, e_curr * wj_e[:, None])
                w_sum.index_add_(0, gi, wi_e)
                w_sum.index_add_(0, gj, wj_e)

                # Strict self-exclusion: other FG edges incident to i and j
                rem_wi = (w_sum[gi] - wi_e).clamp(min=0.0)
                rem_wj = (w_sum[gj] - wj_e).clamp(min=0.0)
                other_i = ((msg_sum[gi] - e_curr * wi_e[:, None]) / rem_wi.clamp(min=1e-3)[:, None]) * (rem_wi > 1e-3).float()[:, None]
                other_j = ((msg_sum[gj] - e_curr * wj_e[:, None]) / rem_wj.clamp(min=1e-3)[:, None]) * (rem_wj > 1e-3).float()[:, None]

                # Self-excluded foreground same-object degree & collinear-continuation strength (T/X mutex signal!)
                fg_same_deg = torch.zeros(BN, device=dev, dtype=torch.float32)
                fg_same_deg.index_add_(0, gi, pj_fg * pe_det)
                fg_same_deg.index_add_(0, gj, pi_fg * pe_det)
                os_i = (fg_same_deg[gi] - pj_fg * pe_det).clamp(min=0.0)
                os_j = (fg_same_deg[gj] - pi_fg * pe_det).clamp(min=0.0)

                fg_col_sum = torch.zeros(BN, device=dev, dtype=torch.float32)
                fg_col_sum.index_add_(0, gi, pj_fg * pe_det * is_col_e)
                fg_col_sum.index_add_(0, gj, pi_fg * pe_det * is_col_e)
                oc_i = (fg_col_sum[gi] - pj_fg * pe_det * is_col_e).clamp(0.0, 4.0) / 4.0
                oc_j = (fg_col_sum[gj] - pi_fg * pe_det * is_col_e).clamp(0.0, 4.0) / 4.0

                graph_ctx6 = torch.cat(
                    [
                        fg_deg2,
                        torch.stack(
                            [
                                torch.log1p(torch.minimum(os_i, os_j)) / 2.5,
                                torch.log1p(torch.maximum(os_i, os_j)) / 2.5,
                                torch.minimum(oc_i, oc_j),
                                torch.maximum(oc_i, oc_j),
                            ],
                            dim=-1,
                        ),
                    ],
                    dim=-1,
                )
                step_in = torch.cat(
                    [
                        e_curr,
                        0.5 * (other_i + other_j),
                        (other_i - other_j).abs(),
                        graph_ctx6,
                        (s_curr.detach().clamp(-6.0, 6.0) / 6.0)[:, None],
                    ],
                    dim=-1,
                )
                e_curr = e_curr + step_mlp(step_in.to(w_dt)).float()
                s_curr = s_curr + step_head(e_curr.to(w_dt)).float().squeeze(-1)

            same_obj_logit = s_curr
            same_p = torch.sigmoid(same_obj_logit.detach())
        else:
            same_l1 = torch.zeros(0, device=dev, dtype=torch.bool)
            gap = torch.zeros(0, device=dev, dtype=torch.float32)
            is_long_gap = torch.zeros(0, device=dev, dtype=torch.bool)
            same_obj_v64 = torch.zeros(0, device=dev, dtype=torch.float32)
            same_obj_logit = same_obj_v64
            same_p = same_obj_logit

        # Stage 2: Stage-1-anchored candidate entry + wide multi-hop same_l1 CC pull-in (inherited from v63/v64)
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

        # Stage 3 & 4: Score candidate objects (+ object class consensus) & broadcast onto CLEAN logits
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
            "edge_logit_v64": same_obj_v64,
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
# 4. Hard-Boundary + Junction-Margin Object-Centric Loss (`object_centric_loss_v65`)
# ---------------------------------------------------------------------------


def _focal_bucket_mean(per: torch.Tensor, pt: torch.Tensor, mask: torch.Tensor, gamma: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-normalized focal bucket mean (`w = (1 - p_t)^gamma` normalized to mean 1, clamped `[0.25, 4.0]`)."""
    mf = mask.float()
    cnt = mf.sum()
    has = cnt > 0.5
    raw_w = ((1.0 - pt.detach()).clamp(min=0.05) ** float(gamma)) * mf
    mean_w = (raw_w.sum() / cnt.clamp(min=1.0)).clamp(min=1e-4)
    norm_w = (raw_w / mean_w).clamp(0.25, 4.0) * mf
    val = (per * norm_w).sum() / norm_w.sum().clamp(min=1.0)
    return val, has


def _edge_regime_loss_v65(
    gl: torch.Tensor,
    is_pos: torch.Tensor,
    is_diff_same: torch.Tensor,
    is_diff_cross: torch.Tensor,
    is_bg_neg: torch.Tensor,
    zero_t: torch.Tensor,
    *,
    diff_w: float = 0.75,
    same_diff_w: float = 0.80,
    gamma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard-boundary focal balanced pos vs (diff_obj_same, diff_obj_cross, bg_neg) BCE for one gap regime."""
    if gl.numel() == 0:
        return zero_t, torch.tensor(False, device=gl.device)
    yf = is_pos.float()
    per = F.binary_cross_entropy_with_logits(gl.float(), yf, reduction="none")
    prob = torch.sigmoid(gl.float().detach())
    pt = torch.where(is_pos, prob, 1.0 - prob)

    lp, has_p = _focal_bucket_mean(per, pt, is_pos, gamma=gamma)
    lds, has_ds = _focal_bucket_mean(per, pt, is_diff_same, gamma=gamma)
    ldc, has_dc = _focal_bucket_mean(per, pt, is_diff_cross, gamma=gamma)
    lb, has_b = _focal_bucket_mean(per, pt, is_bg_neg, gamma=0.5 * gamma)

    ld = torch.where(has_ds & has_dc, same_diff_w * lds + (1.0 - same_diff_w) * ldc, torch.where(has_ds, lds, ldc))
    has_d = has_ds | has_dc
    l_neg = torch.where(has_d & has_b, diff_w * ld + (1.0 - diff_w) * lb, torch.where(has_d, ld, lb))
    has_n = has_d | has_b
    loss = torch.where(
        has_p & has_n,
        0.5 * lp + 0.5 * l_neg,
        torch.where(has_p, lp, torch.where(has_n, l_neg, zero_t)),
    )
    return loss, (has_p | has_n)


def _edge_loss_2regime_v65(
    gl: torch.Tensor,
    is_pos: torch.Tensor,
    is_diff_same: torch.Tensor,
    is_diff_cross: torch.Tensor,
    is_bg_neg: torch.Tensor,
    m_gap: torch.Tensor,
    zero_t: torch.Tensor,
    long_gap_share: float = 0.35,
) -> torch.Tensor:
    m_near = ~m_gap
    l_near, has_near = _edge_regime_loss_v65(
        gl[m_near], is_pos[m_near], is_diff_same[m_near], is_diff_cross[m_near], is_bg_neg[m_near],
        zero_t, diff_w=0.75, same_diff_w=0.80, gamma=1.0,
    )
    l_gap, has_gap = _edge_regime_loss_v65(
        gl[m_gap], is_pos[m_gap], is_diff_same[m_gap], is_diff_cross[m_gap], is_bg_neg[m_gap],
        zero_t, diff_w=0.70, same_diff_w=0.75, gamma=1.0,
    )
    g_w = float(long_gap_share)
    return torch.where(
        has_near & has_gap,
        (1.0 - g_w) * l_near + g_w * l_gap,
        torch.where(has_near, l_near, torch.where(has_gap, l_gap, zero_t)),
    )


def object_centric_loss_v65(
    refiner: UnifiedObjectRefinerV65,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.55,
    trans_w: float = 0.15,
    obj_w: float = 0.35,
    emb_w: float = 0.12,
    obj_cls_w: float = 0.30,
    denoise_w: float = 0.25,
    long_gap_thr: float = 5.0,
    long_gap_share: float = 0.35,
    junc_margin: float = 2.0,
) -> torch.Tensor:
    """Unified loss for OpenStroke65-Line (100% dataset `oinst`, 0 extra labels, 0 CPU syncs).

    Upgrades `object_centric_loss_v64` on all 3 edge-grouping failure modes proven on PLUMBING Val-81 + Test OOD-73
    and FIRE Val-13:
      1. **Normalized-focal 2-regime edge loss + deep supervision (`0.75 * s_final + 0.25 * s_v64`)**: amplifies
         gradient on hard `0.8-3.5 pt` `SAME_FN` chain links and monochrome `T/X` `DIFF_FP` edges instead of drowning
         them under `450k` easy interior edges.
      2. **Junction Transitive Margin Loss (`l_trans`, weight `0.15`)**: on every node `u` incident to both GT
         `SAME_obj` and GT `DIFF_obj` edges, enforces `min_same_u - max_diff_u >= 2.0` (`softplus`), sharpening every
         multi-object junction (`T`, `X`, FIRE `main<->branch`, monochrome plumbing crossings).
      3. **Separated Contrastive Embedding (`l_emb`)**: puts `70%` of negative weight directly on touching `DIFF_obj`
         pipe pairs (`is_diff_fg`) instead of letting `15x` more wall edges (`is_bg_neg`) drown them!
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
    edge_logit_v64 = obj_state.get("edge_logit_v64", edge_logit)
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

    zero_t = (edge_logit.sum() + edge_logit_v64.sum() + emb.sum() + z_obj_slot.sum()) * 0.0
    if obj_state.get("z_cls_slot") is not None:
        zero_t = zero_t + obj_state["z_cls_slot"].sum() * 0.0

    # --- 1. Deep-Supervised Hard-Boundary Edge Loss + Junction Margin Loss + Separated Contrastive Embedding ---
    l_edge = zero_t
    l_trans = zero_t
    l_emb = zero_t
    if gi.numel() > 0:
        yi, yj = y_fg[gi], y_fg[gj]
        ok_e = lw_ok[gi] & lw_ok[gj]
        hard_bg = (~yi) & (~yj) & ((p_s[gi] >= 0.35) | (p_s[gj] >= 0.35))
        active_e = ok_e & (yi | yj | hard_bg)
        if bool(active_e.any()):
            gl = edge_logit[active_e].float()
            gl64 = edge_logit_v64[active_e].float()
            ai, aj = gi[active_e], gj[active_e]
            sl_a = same_l1[active_e]
            both_gt = gt_valid[ai] & gt_valid[aj]
            is_pos = both_gt & (gt_inst[ai] == gt_inst[aj])
            is_diff_fg = both_gt & (gt_inst[ai] != gt_inst[aj])
            is_diff_same = is_diff_fg & sl_a
            is_diff_cross = is_diff_fg & (~sl_a)
            is_bg_neg = ~both_gt
            m_gap = is_long_gap[active_e]

            le_fin = _edge_loss_2regime_v65(
                gl, is_pos, is_diff_same, is_diff_cross, is_bg_neg, m_gap, zero_t, long_gap_share=long_gap_share,
            )
            le_s0 = _edge_loss_2regime_v65(
                gl64, is_pos, is_diff_same, is_diff_cross, is_bg_neg, m_gap, zero_t, long_gap_share=long_gap_share,
            )
            l_edge = 0.75 * le_fin + 0.25 * le_s0

            # Junction Transitive Margin Loss: on every node u touching BOTH a SAME_obj edge and a DIFF_obj edge
            if bool(is_pos.any()) and bool(is_diff_fg.any()):
                inf_p = torch.full((BN,), 1e4, device=dev, dtype=torch.float32)
                inf_n = torch.full((BN,), -1e4, device=dev, dtype=torch.float32)
                has_pos_u = torch.zeros(BN, device=dev, dtype=torch.bool)
                has_diff_u = torch.zeros(BN, device=dev, dtype=torch.bool)

                pi_u, pj_u, pl_u = ai[is_pos], aj[is_pos], gl[is_pos]
                p_idx = torch.cat([pi_u, pj_u], dim=0)
                p_val = torch.cat([pl_u, pl_u], dim=0)
                min_same = inf_p.scatter_reduce(0, p_idx, p_val, reduce="amin", include_self=True)
                has_pos_u[p_idx] = True

                di_u, dj_u, dl_u = ai[is_diff_fg], aj[is_diff_fg], gl[is_diff_fg]
                d_idx = torch.cat([di_u, dj_u], dim=0)
                d_val = torch.cat([dl_u, dl_u], dim=0)
                max_diff = inf_n.scatter_reduce(0, d_idx, d_val, reduce="amax", include_self=True)
                has_diff_u[d_idx] = True

                junc_u = has_pos_u & has_diff_u
                if bool(junc_u.any()):
                    gap_margin = (min_same[junc_u] - max_diff[junc_u]).clamp(-12.0, 12.0)
                    l_trans = F.softplus(float(junc_margin) - gap_margin).mean()

            # Separated Contrastive Embedding: 70% touching DIFF_obj pipes vs 30% BG walls!
            cos_e = (emb[ai] * emb[aj]).sum(dim=-1)
            np_ = is_pos.float().sum()
            ndf_ = is_diff_fg.float().sum()
            nbg_ = is_bg_neg.float().sum()
            has_p = np_ > 0.5
            has_df = ndf_ > 0.5
            has_bg = nbg_ > 0.5
            emb_pos = ((1.0 - cos_e) * is_pos.float()).sum() / np_.clamp(min=1.0)
            emb_df = ((F.relu(cos_e - 0.05) ** 2) * is_diff_fg.float()).sum() / ndf_.clamp(min=1.0)
            emb_bg = ((F.relu(cos_e - 0.15) ** 2) * is_bg_neg.float()).sum() / nbg_.clamp(min=1.0)
            emb_neg = torch.where(has_df & has_bg, 0.70 * emb_df + 0.30 * emb_bg, torch.where(has_df, emb_df, emb_bg))
            has_n = has_df | has_bg
            l_emb = torch.where(has_p & has_n, 0.5 * emb_pos + 0.5 * emb_neg, torch.where(has_p, emb_pos, torch.where(has_n, emb_neg, zero_t)))

    # --- 2. Binary Objectness Loss + Object-Level Class Consensus Loss (inherited from v63/v64) ---
    l_gt_obj = zero_t
    l_obj_cls = zero_t
    has_gt_obj = torch.tensor(False, device=dev)
    pure_gt_tok = torch.zeros(BN, device=dev, dtype=torch.bool)
    gt_unique = None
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

    # --- 3. Auxiliary Multi-Hop + Stage-2-Drowning + Object Role-Flip Denoising Loss (inherited from v63/v64) ---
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
        + float(trans_w) * l_trans
        + float(obj_w) * l_obj
        + float(emb_w) * l_emb
        + float(obj_cls_w) * l_obj_cls
        + float(denoise_w) * l_den
    )


# ---------------------------------------------------------------------------
# 5. Full OpenStroke65Line Model
# ---------------------------------------------------------------------------


class OpenStroke65Line(OpenStroke64Line):
    """OpenStroke64-Line upgraded to OpenStroke65 Spatial Region Gate + Junction-Topology & Line-Graph Edge Consensus."""

    def __init__(self, n_features: int, *args, obj_v65: bool = True, **kwargs):
        # Pass obj_v64=False to parent so we don't allocate a redundant obj_refiner_v64 module,
        # while still upgrading belief_refiner to LineBeliefRefinerV63 cleanly below.
        kwargs_parent = dict(kwargs)
        kwargs_parent["obj_v64"] = False
        super().__init__(n_features, *args, **kwargs_parent)
        self.obj_v65 = bool(obj_v65)
        self.last_obj_v65: dict | None = None
        self.last_reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))

        # Upgrade belief_refiner to LineBeliefRefinerV63 (same as OpenStroke64Line!)
        from .openstroke60_line import LineBeliefRefinerV60
        from .openstroke63_obj import LineBeliefRefinerV63

        if self.obj_v65 and isinstance(self.belief_refiner, LineBeliefRefinerV60):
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

        # Upgrade style_ctx to StyleGlobalV65 (+ zero-init SpatialRegionGateV65) preserving 100% of v49-v64 weights!
        if self.obj_v65 and isinstance(self.style_ctx, StyleGlobalV49) and not isinstance(self.style_ctx, StyleGlobalV65):
            old_sc = self.style_ctx
            gat_heads = max(1, dim0 // int(self.config.get("head_dim", 16)))
            new_sc = StyleGlobalV65(
                dim=old_sc.dim,
                heads=gat_heads,
                n_virtual=old_sc.n_virtual,
                max_styles=old_sc.max_styles,
                style_drop_p=old_sc.style_drop_p,
                page_gate=old_sc.page_gate,
                page_gate_drop_p=old_sc.page_gate_drop_p,
            )
            new_sc.load_state_dict(old_sc.state_dict(), strict=False)
            self.style_ctx = new_sc

        if self.obj_v65:
            self.obj_refiner_v65 = UnifiedObjectRefinerV65(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=True,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v65 = None

        self.config.update(arch="openstroke65-line", obj_v64=False, obj_v65=self.obj_v65)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        self.last_reg_state = getattr(self.style_ctx, "last_reg_state", None) if self.style_ctx is not None else None
        if not self.obj_v65 or self.obj_refiner_v65 is None:
            self.last_obj_v65 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v65(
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
        self.last_obj_v65 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out
