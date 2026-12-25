"""OpenStroke59-Poly: Collinear Dash-Chain Guard + Instant Dash-CC Seed Propagation + Dash-Augmented 2D Poly Training (F309 / H197).

Research card: ``docs/OPENSTROKE59_POLY.md`` (hypothesis ``H197``, finding ``F309`` + ``F304``).

Direct root-cause diagnosis of ``E173`` (``OpenStroke58-Poly ep14_deploy.pt``) on unseen CAD drawings with
exploded dashed / micro-dashed ducts attached to solid elbows (e.g. ``1.TKCS-NOXH1-HVAC`` pages 9-14):

  1. **Real CAD PDFs explode duct walls into ultra-short micro-dashes (`0.30-0.36 pt`, `gap = 0.18 pt`,
     `width = 1.14 pt`) as well as standard dashes (`2-8 pt`)**, while connected elbows stay solid.
     In ``e13_v7_clean`` / ``e13_v9_verified`` only ``0.54-0.58%`` of ducts are exploded dashes (``0.01%``
     micro-dashes ``<= 1.0 pt``, ``0.00%`` at ``0.36 pt``) and Val13 has only ``1 / 1,518`` (``0.07%``).
     Oracle post-processing on ``NOXH1`` recovers ``4 -> 10`` ducts immediately with 0 FP — proving the
     failure is 100% in the raw model.
  2. **Congruent Template Collapse (`t_cnt = 1,220`)**: ``live_congruent_template_ids`` places ``1,220 / 1,369``
     identical ``0.36 pt`` micro-dashes into a single giant template bucket indistinguishable from parallel
     background grids (``0875 EAG``, ``ke vach``), pushing Stage-1 ``z0 med = -5.28`` and suppressing even
     ``hop = 1`` dashes directly touching picked elbows (``delta = +0.38``, ``z_final = -5.08``).
  3. **Local 6-step belief horizon vs 135-dash wall**: ``g5c1`` links ``86.9%`` of micro-dashes into the
     same connected component as the picked elbows, yet ``K = 6`` local steps only reach ``~3 pt`` along
     a 135-dash wall without instant chain-level seed propagation.
  4. **F304 residual completeness gap on Val13**: ``E173`` beat every OOD7 benchmark but missed ``Val13 FULL``
     (``0.651-0.682`` vs ``0.705``) because ``oc_final = 0.15`` was conservative and repeated non-dash BG
     templates lacked calibrated partial-seed spiking in the refiner.

Three targeted, strictly dihedral- & reversal-invariant, 0-PDF-layer upgrades over ``OpenStroke58-Poly``
(**+576 zero-init params = +0.0033%**, bit-exact Step-0 warm-start parity ``< 1e-5`` from ``E173`` & ``E155``):

  1. **Collinear Dash-Chain Context in Trunk (`compute_dash_chain_poly` + `tpl_dash_proj = Linear(2, dim)`, +192 params)**:
     Detects end-to-end collinear same-style dash chains (covering BOTH ``kind & 2`` standard/skip dashes AND
     ultra-close ``kind & 1`` micro-dashes with ``gap <= 0.5 pt`` while strictly rejecting parallel grids/slats
     where center-to-center vector is orthogonal to stroke direction ``align ~ -1.0``). Feeds
     ``[is_dash_node, dash_chain_frac]`` right after ``tpl_ctx`` via a zero-init residual projection.
  2. **Instant Dash-CC External Seed Propagation (`Layer1BeliefRefinerV59Poly.v59_step = Linear(5, 64)`, +384 params)**:
     Runs GPU Shiloach-Vishkin CC (0 CPU sync) strictly over collinear dash edges to form chain components,
     pools external physical-contact seeds (``chan_a | chan_b``, strictly different CC & template) from
     attached solid elbows/fittings onto every member of the chain in step 1 (``[is_dash_node, dash_chain_frac,
     dc_seed_max, dc_seed_sum, dc_len_log]``), trained with Mode D whole-dash-chain masking inside ``trig``
     plus calibrated non-dash BG template spiking (exempting ``dash_chain_frac >= 0.35``).
  3. **Calibrated completeness (`oc_final = 0.25`, `oc_s1 = 0.05 @ tau = 1.0`) + `dash_aug = 0.35`** (in
     ``openstroke.data.dashize_window``): covers standard & micro-dashes, mixed duct-dash/solid-elbow runs,
     and balanced dashed background negatives with zero label shortcut.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .openstroke2 import flat_links
from .openstroke48 import _zero_linear
from .openstroke51 import _CLOSED_ENDS_I, _FRAC_C_I, shiloach_vishkin_cc
from .openstroke52 import SHORT_SHARE
from .openstroke57 import live_congruent_template_ids
from .openstroke58 import (
    OPENSTROKE58_ARCH,
    OS58_NEW_PARAM_PREFIXES,
    OS58_OPTIONAL_PREFIXES,
    Layer1BeliefRefinerV58,
    OpenStroke58,
)

_DIR_COS2_I = FEATURE_NAMES.index("dir_cos2")
_DIR_SIN2_I = FEATURE_NAMES.index("dir_sin2")
_LOG_LEN_I = FEATURE_NAMES.index("log_len")

#: Calibrated OpenStroke59-Poly object-completeness weights (F304: lifts Val13 FULL above 0.705 without hurting P).
OBJ_COMPLETE_V59_POLY_FINAL_W = 0.25
OBJ_COMPLETE_V59_POLY_S1_W = 0.05
OBJ_COMPLETE_V59_POLY_TAU = 1.0

#: Architecture switches defining OpenStroke59-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE59_POLY_ARCH = {
    **OPENSTROKE58_ARCH,
    "poly_v59": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48/v54/v57/v58-poly via ``load_weights(..., new_heads=True)``.
OS59_POLY_OPTIONAL_PREFIXES = (
    *OS58_OPTIONAL_PREFIXES,
    "tpl_dash_proj.",
    "belief_refiner.v59_step.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS59_POLY_NEW_PARAM_PREFIXES = (
    *OS58_NEW_PARAM_PREFIXES,
    "tpl_dash_proj.",
    "belief_refiner.v59_step.",
)


# ---------------------------------------------------------------------------
# 1. Dihedral- & Reversal-Invariant Collinear Dash-Chain Detector (Standard + Micro-Dash)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_dash_chain_poly(
    b: dict,
    links,
    tid: torch.Tensor,
    t_cnt_k: torch.Tensor,
    t_keep: torch.Tensor,
    same_l1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly 8-fold dihedral- & path-reversal-invariant collinear dash-chain features (0 PDF layers, 0 syncs).

    Covers BOTH standard CAD exploded dashes (``2-24 pt``, ``kind & 2``) AND ultra-short micro-dashes
    (``0.30-1.4 pt``, ``gap <= 0.5 pt``, linked via ``kind & 1`` endpoint snapping and/or ``kind & 2`` skip bridges)
    while strictly rejecting parallel repeated background templates (louver slats ``0875 EAG``, parking stripes
    ``ke vach``, titleblock hatch ticks, table grids) whose center-to-center vector is orthogonal to their stroke axis
    (``cos(2 * angle_diff) ~ -1.0``).

    Returns:
      - ``is_dash_node`` ``(BN,)`` float32: ``1.0`` iff the stroke participates in a same-style collinear dash chain.
      - ``dash_chain_frac`` ``(BN,)`` float32: share of congruent template peers in ``tid`` with ``is_dash_node == 1``.
      - ``dash_edge_mask`` ``(E,)`` bool: mask of collinear dash-chain edges in ``links`` for GPU dash-CC pooling.
    """
    B, N = b["mask0"].shape
    BN = B * N
    dev = b["x"].device
    zeros = torch.zeros(BN, device=dev, dtype=torch.float32)
    empty_e = torch.zeros(0, device=dev, dtype=torch.bool)
    if BN == 0 or links is None or len(links[0]) == 0:
        return zeros, zeros, empty_e

    i0, j0, k0 = links
    mask_f = (b["mask0"] > 0).reshape(BN)
    mf = mask_f.float()
    xf = b["x"].reshape(BN, -1).float()
    xy = b["xy0"].reshape(BN, 2).float()
    L = b["length"].reshape(BN).float()

    if same_l1 is None:
        hs = xf[:, HAS_STROKE] > 0.5
        hf = xf[:, HAS_FILL] > 0.5
        rgb = torch.where(hs[:, None], xf[:, STROKE], xf[:, FILL])
        lw = xf[:, LOG_WIDTH]
        same_sf = (hs[i0] == hs[j0]) & (hf[i0] == hf[j0])
        same_w = (lw[i0] - lw[j0]).abs() <= 0.15
        same_c = (rgb[i0] - rgb[j0]).abs().amax(dim=-1) <= 0.08
        same_l1 = same_sf & same_w & same_c

    # Open straight short/medium dashes (<= 24 pt excludes long structural walls/borders)
    open_straight = (xf[:, _CLOSED_ENDS_I] < 0.5) & (xf[:, _FRAC_C_I] < 0.05) & (L <= 24.0) & (L > 1e-3)
    c2 = xf[:, _DIR_COS2_I]
    s2 = xf[:, _DIR_SIN2_I]

    # Dihedral- & reversal-invariant collinearity test using double-angle inner products:
    #   par_ij  = cos(2*(theta_i - theta_j)) >= 0.90  (|dtheta| <= 12.9 deg)
    #   align_i = cos(2*(phi_ij  - theta_i)) >= 0.85  (center-to-center along stroke axis, vs -1.0 for parallel slats!)
    dv = xy[j0] - xy[i0]
    dist2 = dv[:, 0] * dv[:, 0] + dv[:, 1] * dv[:, 1]
    dist = torch.sqrt(dist2.clamp(min=1e-12))
    ux = dv[:, 0] / dist
    uy = dv[:, 1] / dist
    u_c2 = ux * ux - uy * uy
    u_s2 = 2.0 * ux * uy

    par_ij = c2[i0] * c2[j0] + s2[i0] * s2[j0]
    align_i = u_c2 * c2[i0] + u_s2 * s2[i0]
    align_j = u_c2 * c2[j0] + u_s2 * s2[j0]
    collinear = (dist > 1e-3) & (par_ij >= 0.90) & (align_i >= 0.85) & (align_j >= 0.85)

    # Link-type gate with matched dash-length guard (prevents swallowing attached solid elbows/ducts into dash_cc_root!):
    #   - standard & skip-1 dash links: (k0 & 2) > 0 with length ratio <= 3.0 (allows partial end-dashes, excludes solid walls)
    #   - ultra-close micro-dashes (gap <= 0.5 pt): (k0 & 1) > 0 with short lengths <= 12 pt and length ratio <= 2.0
    log_l = xf[:, _LOG_LEN_I]
    l_hi = torch.maximum(L[i0], L[j0])
    l_lo = torch.minimum(L[i0], L[j0]).clamp(min=1e-4)
    l_ratio = l_hi / l_lo
    is_gap_dash = ((k0 & 2) > 0) & (l_ratio <= 3.0) & ((log_l[i0] - log_l[j0]).abs() <= 0.70)
    is_micro_ep = ((k0 & 1) > 0) & (l_ratio <= 2.0) & ((log_l[i0] - log_l[j0]).abs() <= 0.35) & (L[i0] <= 12.0) & (L[j0] <= 12.0)

    dash_edge_mask = same_l1 & mask_f[i0] & mask_f[j0] & open_straight[i0] & open_straight[j0] & collinear & (is_gap_dash | is_micro_ep)

    deg_dash = torch.zeros(BN, device=dev, dtype=torch.float32)
    de_f = dash_edge_mask.float()
    deg_dash.index_add_(0, i0, de_f)
    deg_dash.index_add_(0, j0, de_f)
    is_dash_node = (deg_dash > 0.5).float() * mf

    t_key = (tid + torch.arange(B, device=dev, dtype=torch.long)[:, None] * N).reshape(BN)
    t_dash_cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, is_dash_node)
    dash_chain_frac = (t_dash_cnt[t_key] / t_cnt_k.clamp(min=1.0)).clamp(0.0, 1.0) * t_keep
    return is_dash_node, dash_chain_frac, dash_edge_mask


# ---------------------------------------------------------------------------
# 2. Layer1BeliefRefinerV59Poly: Dash-CC External Seed + Mode D Dash Masking + Non-Dash BG Template Spikes
# ---------------------------------------------------------------------------


class Layer1BeliefRefinerV59Poly(Layer1BeliefRefinerV58):
    """OpenStroke59-Poly Belief Refiner (+384 zero-init params over ``Layer1BeliefRefinerV58``, exact Step-0 parity).

    Adds three targeted mechanisms without disturbing any ``OpenStroke58-Poly`` weight:
      1. **Instant Dash-CC External Seed Propagation (`v59_step = Linear(5, 64)`, zero-init)**:
         Builds GPU connected components strictly along collinear same-style dash edges (``dash_edge_mask``).
         At every belief step ``t = 1..6``, pools external physical-contact seeds (``chan_a | chan_b`` from
         different CC AND different template, e.g. solid elbows/reducers touching a dashed duct wall) onto the
         entire dash chain instantaneously — overcoming the 6-hop horizon on 135-dash micro-dashed walls while
         supplying exact ``0.0`` to parallel background grids/slats (``is_dash_node == 0``).
      2. **Mode D Whole-Dash-Chain Masking (`25%` of `trig` windows with positive dash chains)**:
         Drops 100% of positive dash-chain members to ``Uniform(-7.5, -0.5)`` while keeping touching solid
         elbows/fittings bright, directly teaching instant multi-dash rescue from solid fittings.
      3. **Calibrated Non-Dash BG Template Spiking (F304 / F306)**:
         Elevates FP spikes on repeated non-dash background templates (``t_cnt >= 4 & dash_chain_frac < 0.35``)
         including partial-seed template spikes (20-40% of a pure-BG template spiked together) while strictly
         exempting ``dash_chain_frac >= 0.35`` so dashed ducts are never penalized as background grids.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v59_step = nn.Linear(5, 64)
        _zero_linear(self.v59_step)

    def _apply_belief_masking_v59(
        self,
        b0: torch.Tensor,
        b: dict,
        sid: torch.Tensor,
        S: int,
        t_key: torch.Tensor,
        t_cnt_k: torch.Tensor,
        in_dash_chain: torch.Tensor,
        dash_chain_frac: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Balanced 50/50 window gradient + Mode D whole-dash-chain drop + calibrated non-dash BG template spikes."""
        B, N = b0.shape
        BN = B * N
        dev = b0.device
        with torch.no_grad():
            mask = b["mask0"] > 0
            y = b["label"] > 0

            # 1. Monochrome layer_1 cohort collapse on 20% of windows
            sid_eff = sid
            S_eff = S
            if S > 1:
                mono = torch.rand(B, device=dev) < 0.20
                sid_eff = torch.where(mono[:, None], torch.zeros_like(sid), sid)

            if self.belief_mask_p <= 0.0:
                return b0, sid_eff, S_eff

            trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]  # (B, 1)
            is_straight = b["x"][..., _FRAC_C_I].float() < 0.05
            pos_m = y & mask & trig
            u_tok = torch.rand((B, N), device=dev)

            # 2. Structured positive drops (identical base to v58 + Mode D whole-dash-chain drop)
            p_wall = torch.where(is_straight, torch.full_like(u_tok, 0.45), torch.full_like(u_tok, 0.20))
            drop_wall = pos_m & (u_tok < p_wall)

            has_oinst = "oinst" in b and b["oinst"] is not None
            if has_oinst:
                mode_inst = (torch.rand(B, device=dev) < 0.50)[:, None]
                oinst = b["oinst"].to(torch.int64)
                rmult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
                radd = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
                h_inst = ((oinst.clamp(min=0) * rmult + radd) & 1023).float() / 1024.0
                drop_inst = pos_m & (oinst >= 0) & (h_inst < 0.30)
                drop_pos = torch.where(mode_inst, drop_inst, drop_wall)
            else:
                oinst = None
                drop_pos = drop_wall

            # Mode D (25% of trig windows with positive dash chains): drop ALL positive dash-chain tokens
            # while leaving solid connected fittings (elbows/reducers) untouched -> direct dash-CC rescue signal!
            in_dc_2d = in_dash_chain.reshape(B, N)
            has_pos_dc = (pos_m & in_dc_2d).any(dim=1, keepdim=True)
            mode_dash = (torch.rand(B, 1, device=dev) < 0.25) & has_pos_dc
            drop_dash_only = pos_m & in_dc_2d
            drop_pos = torch.where(mode_dash, drop_dash_only, drop_pos)

            # 3. Short-member masking inside trig windows (disabled when Mode D is active so solid elbows stay lit)
            drop_short = torch.zeros((B, N), device=dev, dtype=torch.bool)
            if has_oinst and oinst is not None:
                L = b["length"].float()
                pos_oi = pos_m & (oinst >= 0) & (~mode_dash)
                if bool(pos_oi.any()):
                    stride = int(oinst.max().clamp(min=0)) + 2
                    key = torch.where(pos_oi, oinst + 1 + torch.arange(B, device=dev)[:, None] * stride, torch.zeros_like(oinst)).reshape(-1)
                    n_key = B * stride + 1
                    lmax = torch.zeros(n_key, device=dev).scatter_reduce(
                        0, key, torch.where(pos_oi.reshape(-1), L.reshape(-1), 0.0), reduce="amax", include_self=True
                    )
                    cnt = torch.zeros(n_key, device=dev).index_add_(0, key, pos_oi.reshape(-1).float())
                    short = pos_oi & ((L < SHORT_SHARE * lmax[key].reshape(B, N)) & (cnt[key].reshape(B, N) >= 2))
                    win = (torch.rand(B, device=dev) < self.short_window_p_in_trig)[:, None]
                    drop_short = short & win & (torch.rand((B, N), device=dev) < self.short_drop_p)

            drop_all = drop_pos | drop_short
            fake_neg = (-7.5 + 7.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # 4. Calibrated wide-range hard-negative FP spikes (F304 + F309):
            #    - Closed boxes / louvers: 5%, open bg: 2.5%, non-dash repeated BG templates (t_cnt>=4): 8%
            #    - Partial-seed pure-BG non-dash template spikes on 20% of trig windows (20-40% members spiked)
            #      so tpl_step never amplifies a few noisy grid slats into an entire background louver/parking block!
            #    - Strictly EXEMPT dash_chain_frac >= 0.35 so dashed ducts are never conflated with BG templates.
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
            neg_m = (~y) & mask & trig
            t_cnt_2d = t_cnt_k.reshape(B, N)
            dcf_2d = dash_chain_frac.reshape(B, N)
            non_dash_tpl = (t_cnt_2d >= 3.5) & (dcf_2d < 0.35)
            p_fp = torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.025))
            p_fp = torch.where(non_dash_tpl, torch.maximum(p_fp, torch.full_like(u_tok, 0.08)), p_fp)
            spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)

            # Pure-BG non-dash template partial-seed spike (20% of trig windows, 0 CPU sync)
            t_has_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                0, t_key, (y & mask).reshape(BN).float()
            )
            pure_bg_tpl = ((t_has_pos[t_key] < 0.5).reshape(B, N)) & non_dash_tpl & neg_m
            trig_ptpl = (torch.rand(B, 1, device=dev) < 0.20) & trig
            th_mult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
            th_add = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
            h_tpl = (((t_key.reshape(B, N) * th_mult + th_add) & 1023).float() / 1024.0)
            chosen_tpl = pure_bg_tpl & trig_ptpl & (h_tpl < 0.25)
            seed_frac = (0.20 + 0.20 * torch.rand((B, 1), device=dev))
            spike_ptpl = chosen_tpl & (torch.rand((B, N), device=dev) < seed_frac)
            spike_neg = spike_neg | spike_ptpl

            fake_pos = (0.5 + 5.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)
            b_corrupted = torch.where(drop_all, fake_neg, torch.where(spike_neg, fake_pos, b0.detach()))

        # Balanced 50/50 window-level gradient routing OUTSIDE torch.no_grad()
        b_in = torch.where(trig, b_corrupted, b0)
        return b_in, sid_eff, S_eff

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
        """Returns ``(z_final (same shape as z0), h_delta (B, N, dim))``."""
        if self.tpl_step is None:
            return super().forward(z0, b, links, a_ij, ep_meta, morph, sid, S, stroke_classes=stroke_classes)

        B, N = b["mask0"].shape
        BN = B * N
        dev = z0.device
        if BN == 0 or self.steps <= 0:
            return z0, z0.new_zeros((B, N, self.dim))

        if stroke_classes > 1:
            z0f = z0.float()
            b0 = torch.logsumexp(z0f[..., 1:], dim=-1) - z0f[..., 0]
        else:
            b0 = z0.float()

        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()
        L_u = b["length"].reshape(BN).float().clamp(min=1e-3) * mf

        # Congruent CAD template cohort metadata (needed before masking for non-dash template spikes)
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

        # Graph channel setup + collinear dash-chain CC (0 CPU sync)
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
                is_dash_node, dash_chain_frac, dash_edge_mask = compute_dash_chain_poly(
                    b, links, tid, t_cnt_k, t_keep, same_l1=same_l1
                )
                dash_cc_root = shiloach_vishkin_cc(BN, i0[dash_edge_mask], j0[dash_edge_mask], iters=self.sv_iters)
                dc_cnt_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, dash_cc_root, mf)
                dc_len_tot = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, dash_cc_root, L_u)
                in_dash_chain = (dc_cnt_tot[dash_cc_root] >= 2.5) & (is_dash_node > 0.5) & mask_f
                dc_len_log = (torch.log1p(dc_len_tot[dash_cc_root]) / 6.0) * in_dash_chain.float()

                # External physical-contact edges touching a dash chain (strictly different CC & different template!)
                phys_contact = (chan_a | chan_b) & mask_f[i0] & mask_f[j0]
                diff_cc_tpl = (dash_cc_root[i0] != dash_cc_root[j0]) & (t_key[i0] != t_key[j0])
                i_in_dc = in_dash_chain[i0]
                j_in_dc = in_dash_chain[j0]
                ext_i_mask = phys_contact & diff_cc_tpl & i_in_dc & (~j_in_dc)
                ext_j_mask = phys_contact & diff_cc_tpl & j_in_dc & (~i_in_dc)
                # Also allow a dash chain touching ANOTHER different-template dash chain (e.g. different dash pitch)
                ext_both_mask = phys_contact & diff_cc_tpl & i_in_dc & j_in_dc
                ei_idx = torch.nonzero(ext_i_mask | ext_both_mask, as_tuple=False).flatten()
                ej_idx = torch.nonzero(ext_j_mask | ext_both_mask, as_tuple=False).flatten()
                if ei_idx.numel() > 0 or ej_idx.numel() > 0:
                    dc_ext_dst = torch.cat([dash_cc_root[i0[ei_idx]], dash_cc_root[j0[ej_idx]]], dim=0)
                    dc_ext_src = torch.cat([j0[ei_idx], i0[ej_idx]], dim=0)
                    dc_ext_eidx = torch.cat([ei_idx, ej_idx], dim=0)
                else:
                    dc_ext_dst = dc_ext_src = dc_ext_eidx = None

                cc_ok = same_l1 & is_ep & (a_ij.detach() >= 0.50) & (ep_deg_max <= 6.0) & mask_f[i0] & mask_f[j0]
                cc_root = shiloach_vishkin_cc(BN, i0[cc_ok], j0[cc_ok], iters=self.sv_iters)

            dc_ext_w = a_ij[dc_ext_eidx].float() if dc_ext_eidx is not None else None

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
            else:
                ce_i = ce_j = ce_w = den_ce = None
                m_cross = torch.zeros(BN, device=dev, dtype=torch.float32)

            if te_idx.numel() > 0:
                te_i, te_j, te_w = i0[te_idx], j0[te_idx], a_ij[te_idx].float()
                den_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                den_te.index_add_(0, te_i, te_w)
                den_te.index_add_(0, te_j, te_w)
                m_tee = den_te / (den_te + 1.0)
            else:
                te_i = te_j = te_w = den_te = None
                m_tee = torch.zeros(BN, device=dev, dtype=torch.float32)
        else:
            cc_root = torch.arange(BN, device=dev, dtype=torch.long)
            dash_cc_root = cc_root
            deg_node = torch.zeros(BN, device=dev, dtype=torch.float32)
            is_dash_node = torch.zeros(BN, device=dev, dtype=torch.float32)
            dash_chain_frac = torch.zeros(BN, device=dev, dtype=torch.float32)
            in_dash_chain = torch.zeros(BN, device=dev, dtype=torch.bool)
            dc_len_log = torch.zeros(BN, device=dev, dtype=torch.float32)
            dc_ext_dst = dc_ext_src = dc_ext_w = None
            se_dst = se_src = se_wt = den_2e = None
            ce_i = ce_j = ce_w = den_ce = None
            te_i = te_j = te_w = den_te = None
            m_e_mean = m_e_min = m_cross = m_tee = torch.zeros(BN, device=dev, dtype=torch.float32)

        if self.training and "label" in b:
            b_in_2d, sid_eff, S_eff = self._apply_belief_masking_v59(
                b0, b, sid, S, t_key, t_cnt_k, in_dash_chain, dash_chain_frac
            )
        else:
            b_in_2d, sid_eff, S_eff = b0, sid, S

        b_in = b_in_2d.reshape(BN)
        b_in_cl = b_in.clamp(-8.0, 8.0) * 0.25

        # Whole-window visual layer_1 cohort metadata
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
        in_dc_f = in_dash_chain.float()

        for _ in range(self.steps):
            p_t = torch.sigmoid(b_t) * mf
            hi_t = torch.sigmoid((b_t - 1.5) * 2.0) * mf
            b_cl = b_t.clamp(-8.0, 8.0) * 0.25

            if se_dst is not None and se_dst.numel() > 0:
                wp = se_wt * p_t.index_select(0, se_src)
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
                se_mean = se_max = se_min = se_mxw = zeros_bn

            if ce_i is not None:
                num_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_ce.index_add_(0, ce_i, ce_w * p_t.index_select(0, ce_j))
                num_ce.index_add_(0, ce_j, ce_w * p_t.index_select(0, ce_i))
                p_cross = torch.where(den_ce > 1e-6, num_ce / den_ce.clamp(min=1e-6), zeros_bn)
            else:
                p_cross = zeros_bn

            if te_i is not None:
                num_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_te.index_add_(0, te_i, te_w * p_t.index_select(0, te_j))
                num_te.index_add_(0, te_j, te_w * p_t.index_select(0, te_i))
                p_tee = torch.where(den_te > 1e-6, num_te / den_te.clamp(min=1e-6), zeros_bn)
            else:
                p_tee = zeros_bn

            lp_u = L_u * p_t
            lh_u = L_u * hi_t
            cc_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, lp_u)
            cc_hi = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, cc_root, lh_u)
            cc_loo_p = torch.where(
                cc_other_len > 1e-3,
                (cc_pos.index_select(0, cc_root) - lp_u).clamp(min=0.0) / cc_other_len.clamp(min=1e-3),
                zeros_bn,
            )
            cc_loo_hi = torch.where(
                cc_other_len > 1e-3,
                (cc_hi.index_select(0, cc_root) - lh_u).clamp(min=0.0) / cc_other_len.clamp(min=1e-3),
                zeros_bn,
            )

            l1_pos = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, lp_u)
            l1_hi = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, lh_u)
            l1_loo_p = torch.where(
                l1_other_len > 1e-3,
                (l1_pos.index_select(0, l1_key) - lp_u).clamp(min=0.0) / l1_other_len.clamp(min=1e-3),
                zeros_bn,
            )
            l1_loo_hi = torch.where(
                l1_other_len > 1e-3,
                (l1_hi.index_select(0, l1_key) - lh_u).clamp(min=0.0) / l1_other_len.clamp(min=1e-3),
                zeros_bn,
            )

            tpl_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, lp_u)
            tpl_hi = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, t_key, lh_u)
            tpl_loo_p = torch.where(
                t_other_len > 1e-3,
                (tpl_pos.index_select(0, t_key) - lp_u).clamp(min=0.0) / t_other_len.clamp(min=1e-3),
                zeros_bn,
            ) * t_keep
            tpl_loo_hi = torch.where(
                t_other_len > 1e-3,
                (tpl_hi.index_select(0, t_key) - lh_u).clamp(min=0.0) / t_other_len.clamp(min=1e-3),
                zeros_bn,
            ) * t_keep
            tpl_3d = torch.stack([tpl_loo_p, tpl_loo_hi, t_log_cnt], dim=-1)

            # (7) Instant Dash-CC External Seed (5D, zero-init residual adapter -> exact Step-0 parity!)
            if dc_ext_dst is not None and dc_ext_dst.numel() > 0:
                sw = dc_ext_w * p_t.index_select(0, dc_ext_src)
                dc_mx = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                    0, dc_ext_dst, sw, reduce="amax", include_self=True
                )
                dc_sm = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, dc_ext_dst, sw)
                dc_seed_max = dc_mx.index_select(0, dash_cc_root) * in_dc_f
                dc_seed_sum = (torch.log1p(dc_sm.index_select(0, dash_cc_root)) / 3.0) * in_dc_f
            else:
                dc_seed_max = zeros_bn
                dc_seed_sum = zeros_bn
            v59_5d = torch.stack([is_dash_node, dash_chain_frac, dc_seed_max, dc_seed_sum, dc_len_log], dim=-1)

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

            h_step = (
                self.step_mlp(step_in.to(w_step_dtype))
                + self.tpl_step(tpl_3d.to(w_step_dtype))
                + self.v59_step(v59_5d.to(w_step_dtype))
            )
            dg = self.step_out(h_step).float()
            delta = 2.0 * torch.tanh(dg[:, 0] * 0.5) * torch.sigmoid(dg[:, 1])
            b_t = b_t + delta * mf

        p_in = torch.sigmoid(b_in)
        p_fin = torch.sigmoid(b_t)
        fb_in = torch.stack([
            b_t.clamp(-8.0, 8.0) * 0.25,
            (b_t - b_in).clamp(-8.0, 8.0) * 0.25,
            p_fin,
            p_fin - p_in,
        ], dim=-1).to(self.belief_to_h[0].weight.dtype)
        h_delta = (self.belief_to_h(fb_in).reshape(B, N, self.dim)) * mask[..., None].to(self.belief_to_h[-1].weight.dtype)

        if stroke_classes > 1:
            fg_delta = (b_t - b_in).reshape(B, N).to(z0.dtype) * mask.to(z0.dtype)
            z_final = torch.cat([z0[..., :1], z0[..., 1:] + fg_delta[..., None]], dim=-1)
        else:
            z_final = b_t.reshape(B, N).to(z0.dtype)
        return z_final, h_delta


# ---------------------------------------------------------------------------
# 3. Full OpenStroke59Poly Model
# ---------------------------------------------------------------------------


class OpenStroke59Poly(OpenStroke58):
    """OpenStroke58-Poly + collinear dash-chain trunk guard + instant dash-CC seed propagation in refiner (+576 params)."""

    def __init__(
        self,
        n_features: int,
        *args,
        poly_v59: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.poly_v59 = bool(poly_v59)
        dim0 = int(self.config["dims"][0])

        if self.poly_v59:
            self.tpl_dash_proj = nn.Linear(2, dim0)
            _zero_linear(self.tpl_dash_proj)
            if self.belief_refiner is not None:
                old_ref = self.belief_refiner
                new_ref = Layer1BeliefRefinerV59Poly(
                    dim=old_ref.dim,
                    morph_dim=old_ref.morph_dim,
                    steps=old_ref.steps,
                    sv_iters=old_ref.sv_iters,
                    belief_mask_p=old_ref.belief_mask_p,
                    bal_grad_v58=self.bal_grad_v58,
                    tpl_belief_v58=self.tpl_belief_v58,
                    tpl_drop_p=self.tpl_drop_p,
                )
                new_ref.load_state_dict(old_ref.state_dict(), strict=False)
                self.belief_refiner = new_ref
        else:
            self.tpl_dash_proj = None

        self.config.update(
            arch="openstroke59-poly",
            poly_v59=self.poly_v59,
        )

    def _after_trunk(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        h = super()._after_trunk(h, b)
        if not self.poly_v59 or self.tpl_dash_proj is None:
            return h
        B, N = b["mask0"].shape
        BN = B * N
        if BN == 0:
            return h
        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()
        with torch.no_grad():
            links = flat_links(b, full=True) if self.contact_links else flat_links(b)
            if links is None:
                links = flat_links(b)
            tid = live_congruent_template_ids(b["x"], b["length"], mask, max_styles=128)
            t_key = (tid + torch.arange(B, device=h.device, dtype=torch.long)[:, None] * N).reshape(BN)
            t_cnt_tot = torch.zeros(BN, device=h.device, dtype=torch.float32).index_add_(0, t_key, mf)
            t_cnt_k = t_cnt_tot[t_key]
            t_keep = ((t_cnt_k >= 1.5) & mask_f).float()
            if self.training and self.tpl_drop_p > 0.0:
                w_keep = (torch.rand(B, device=h.device) >= self.tpl_drop_p).float()[:, None].expand(B, N).reshape(BN)
                t_keep = t_keep * w_keep
            is_dash_node, dash_chain_frac, _ = compute_dash_chain_poly(b, links, tid, t_cnt_k, t_keep)
        df = torch.stack([is_dash_node, dash_chain_frac], dim=-1).reshape(B, N, 2).to(self.tpl_dash_proj.weight.dtype)
        upd = self.tpl_dash_proj(df).to(h.dtype) * mask[..., None].to(h.dtype)
        return h + upd
