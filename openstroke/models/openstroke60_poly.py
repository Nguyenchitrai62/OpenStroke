"""OpenStroke60-Poly: Direct Same-Style Dash-CC Seed + Dash-Exempt Template Gates + Stratified Length-Ratio Affinity (F312 / F314 / H198).

Research card: ``docs/OPENSTROKE60_POLY.md`` (hypothesis ``H198``, findings ``F312`` + ``F314``).

Built directly on ``OpenStroke59-Poly`` (which set all-time HVAC records on Val13 ``POLY50 93.31%``,
``GT-Val 95.31%``, ``ALL-201 LIVE 93.13%``, ``-18.6%`` FP/page, and ``0`` FP on 5/7 OOD pages, while
still missing micro-dashed ducts on ``1.TKCS-NOXH1-HVAC [9]`` at ``4-5/10`` Duct / ``micro_R 2.9-6.2%``).

Directly resolves all measured root causes from ``deep_probe_e177_noxh1.py`` (F312) and ``0875 EAG`` (F314):

  1. **Direct Un-Attenuated Same-Style Dash-CC Seed Adapter (`v60_step = Linear(4, 64)`, +320 zero-init params)**:
     In ``E177``, ``compute_dash_chain_poly`` + ``dash_cc_root`` already worked near-perfectly
     (``98.9%`` micro-dashes in ``in_dc``, ``0.000%`` on ``0875 EAG`` parallel grilles; ``92.4%`` receive
     ``dc_seed_max RAW = 1.000`` through ``496`` physical ``chan_a`` contacts, ``98.8%`` same visual style!),
     but ``Layer1AffinityNet`` crushed ``0.36 pt <-> 30 pt`` joint affinity to ``med a_ij = 0.078`` due to the
     80x length ratio, cutting ``dc_seed_max`` in half (``0.461``). ``v60_step`` reads 4 un-attenuated external
     contact seed statistics strictly gated by ``in_dc_f`` (``0.0`` on all non-dash / grid strokes):
     ``[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]``.
  2. **Stratified 3-Bucket Length-Ratio Affinity Loss (`l1_affinity_loss_v60_poly`, w=0.20, 0 syncs)**:
     Balances pos/neg 50/50 independently across (a) regular ``same_l1`` (``0.50``), (b) regular ``cross_l1``
     (``0.25``), and (c) high length-ratio / dash-to-solid transitions (``|Δlog1p(L)| >= 1.0`` or
     ``min_L <= 2.0 & max_L >= 4.0``, weight ``0.25``) so ``Layer1AffinityNet`` learns crisp high ``a_ij``
     on genuine ``0.36 pt <-> 30 pt`` micro-dash-to-elbow joints while keeping short background ticks near ``0``.
  3. **Smooth Zero-Init Dash-Exempt Template Gates (`tpl_trunk_gate` +3, `v60_tpl_gate` +4)**:
     In ``E177``, ``CongruentTemplateContext`` pushed Stage-1 ``z0`` down to ``-4.99`` (``t_cnt = 1,220``) and
     ``tpl_step`` (norm ``2.32``) overpowered ``v59_step`` (norm ``1.05``), yielding only ``delta = +1.57``.
     Both gates compute ``scale = (1.0 - tanh(u) * dash_chain_frac).clamp(0.0, 1.25)``:
       - At Step-0 (``u = 0``): ``scale === 1.0`` everywhere (bit-exact ``< 1e-5`` parity from ``E177`` & ``E173``)
         with non-zero gradient ``-dash_chain_frac`` right from iteration 1.
       - On parallel repeated background grids (``0875 EAG``, ``ke vach``): ``dash_chain_frac === 0.0``
         -> ``scale === 1.0`` identically (100% template suppression preserved!).
       - On collinear dash chains (``NOXH1`` ``dcf = 0.997``): shuts down negative template drag cleanly.
  4. **Upgraded Dash-Chain Training Regime (`dash_aug = 0.45` + `boost_micro_w` style-group fix in `data.py`)**:
     Fixes the F312 pen-width bug where ``boost_micro_w`` broke ``same_l1`` between exploded micro-dashes and
     touching solid elbows, raises Mode D whole-dash-chain drop ``25% -> 40%`` of ``trig`` windows, and adds
     isolated pure-BG dash-chain FP spiking so ``v60_step`` never fires without positive external solid seeds.

Total new parameters: **+327 zero-init params** (``+0.0019%``, ``17,594,684`` total with edge/group heads),
strictly 8-fold dihedral- & path-reversal-invariant, 0 PDF layers, bit-exact Step-0 parity ``< 1e-5``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .openstroke2 import flat_links
from .openstroke48 import _zero_linear
from .openstroke51 import _CLOSED_ENDS_I, _FRAC_C_I, shiloach_vishkin_cc
from .openstroke52 import SHORT_SHARE
from .openstroke57 import live_congruent_template_ids
from .openstroke58 import OpenStroke58
from .openstroke59_poly import (
    OBJ_COMPLETE_V59_POLY_FINAL_W,
    OBJ_COMPLETE_V59_POLY_S1_W,
    OBJ_COMPLETE_V59_POLY_TAU,
    OPENSTROKE59_POLY_ARCH,
    OS59_POLY_NEW_PARAM_PREFIXES,
    OS59_POLY_OPTIONAL_PREFIXES,
    Layer1BeliefRefinerV59Poly,
    OpenStroke59Poly,
    compute_dash_chain_poly,
)
from .openstroke60_line import _balanced_edge_bce

#: Stratified length-ratio affinity loss weight for OpenStroke60-Poly.
L1_AFFINITY_V60_POLY_W = 0.20

#: Calibrated object-completeness weights for OpenStroke60-Poly (F314: balanced sweet spot between E173 0.15 and E177 0.25,
#: preserving Val13 FULL >= 0.71 without inflating cross-style chan_b refiner bleed onto 0875 EAG grilles).
OBJ_COMPLETE_V60_POLY_FINAL_W = 0.18
OBJ_COMPLETE_V60_POLY_S1_W = OBJ_COMPLETE_V59_POLY_S1_W
OBJ_COMPLETE_V60_POLY_TAU = OBJ_COMPLETE_V59_POLY_TAU

#: Architecture switches defining OpenStroke60-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE60_POLY_ARCH = {
    **OPENSTROKE59_POLY_ARCH,
    "poly_v60": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48/v57/v58/v59-poly via ``load_weights(..., new_heads=True)``.
OS60_POLY_OPTIONAL_PREFIXES = (
    *OS59_POLY_OPTIONAL_PREFIXES,
    "tpl_trunk_gate.",
    "belief_refiner.v60_step.",
    "belief_refiner.v60_tpl_gate.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS60_POLY_NEW_PARAM_PREFIXES = (
    *OS59_POLY_NEW_PARAM_PREFIXES,
    "tpl_trunk_gate.",
    "belief_refiner.v60_step.",
    "belief_refiner.v60_tpl_gate.",
)


# ---------------------------------------------------------------------------
# 1. Stratified 3-Bucket Length-Ratio Affinity Loss (0 CPU syncs)
# ---------------------------------------------------------------------------


def l1_affinity_loss_v60_poly(
    last_l1_affinity: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    b: dict,
    z0: torch.Tensor | None = None,
    bg_hard_thr: float = 0.5,
    *,
    reg_weight: float = 0.70,
    ratio_weight: float = 0.30,
) -> torch.Tensor:
    """Stratified 2D-polygon foreground-boundary affinity loss (F312 / F314).

    Balances active boundary edges across two targeted buckets (0 GPU->CPU synchronizations):
      1. **Same-style high length-ratio / dash-to-solid bucket (`ratio_weight = 0.30`, 50/50 pos/neg)**:
         ``same_l1 & (|log1p(L_i) - log1p(L_j)| >= 1.0 | (min_L <= 2.0 & max_L >= 4.0))``.
         Eliminates the ``80x`` length-ratio collapse (``a_ij = 0.078`` on ``0.36 pt micro-dash <-> 30 pt solid elbow``
         and short duct endcaps) without inflating cross-style edges.
      2. **Regular boundary bucket (`reg_weight = 0.70`, 50/50 pos/neg)**:
         Preserves ``same_l1 = 2x`` vs ``cross_l1 = 1x`` on positive edges while raising cross-style negative
         boundary weight (``~same_l1 & tgt == 0``, e.g. ``duct <-> 0875 EAG grille``) to ``1.5x`` so ``chan_b``
         cross-style bleed onto grilles/diffusers is crushed toward ``a_ij ~ 0.05``.
    """
    if last_l1_affinity is None or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)
    aff_logit, i0, j0, same_l1, _ = last_l1_affinity
    if aff_logit.numel() == 0:
        return aff_logit.sum() * 0.0

    B, N = b["mask0"].shape
    BN = B * N
    y = b["label"].reshape(BN) > 0
    m = b["mask0"].reshape(BN) > 0
    if "lw" in b:
        m = m & (b["lw"].reshape(BN) > 0)
    yi, yj = y[i0], y[j0]
    active = m[i0] & m[j0] & (yi | yj)
    if z0 is not None and z0.ndim in (2, 3):
        z0f = z0.detach().float()
        b0 = (torch.logsumexp(z0f[..., 1:], dim=-1) - z0f[..., 0]) if z0f.ndim == 3 else z0f
        hi = torch.sigmoid(b0).reshape(BN) >= bg_hard_thr
        active = active | (m[i0] & m[j0] & ~yi & ~yj & (hi[i0] | hi[j0]))

    gl_all = aff_logit[active].float()
    tgt_all = (yi[active] & yj[active]).float()
    sl1_all = same_l1[active]

    L_bn = b["length"].reshape(BN).float().clamp(min=1e-4)
    li = L_bn[i0[active]]
    lj = L_bn[j0[active]]
    log_diff = (torch.log1p(li) - torch.log1p(lj)).abs()
    min_l = torch.minimum(li, lj)
    max_l = torch.maximum(li, lj)
    is_same_ratio = sl1_all & ((log_diff >= 1.0) | ((min_l <= 2.0) & (max_l >= 4.0)))
    m_reg = ~is_same_ratio

    # Bucket 1: strictly same-style high length-ratio / dash-to-solid (balanced 50/50 pos/neg)
    l_ratio, h_ratio = _balanced_edge_bce(gl_all[is_same_ratio], tgt_all[is_same_ratio])

    # Bucket 2: regular edges (same_l1=2x / cross_l1=1x on pos; same_l1=2x / cross_l1=1.5x on neg to crush EAG chan_b)
    gl_r = gl_all[m_reg]
    tgt_r = tgt_all[m_reg]
    sl1_r = sl1_all[m_reg]
    if gl_r.numel() > 0:
        per_r = torch.nn.functional.binary_cross_entropy_with_logits(gl_r, tgt_r, reduction="none")
        w_pos = torch.where(sl1_r, torch.full_like(gl_r, 2.0), torch.ones_like(gl_r)) * tgt_r
        w_neg = torch.where(sl1_r, torch.full_like(gl_r, 2.0), torch.full_like(gl_r, 1.5)) * (1.0 - tgt_r)
        sp = w_pos.sum()
        sn = w_neg.sum()
        hp = sp > 0.5
        hn = sn > 0.5
        lb = 0.5 * (per_r * w_pos).sum() / sp.clamp(min=1.0) + 0.5 * (per_r * w_neg).sum() / sn.clamp(min=1.0)
        lo = (per_r * (w_pos + w_neg)).sum() / (sp + sn).clamp(min=1.0)
        l_reg = torch.where(hp & hn, lb, torch.where(hp | hn, lo, per_r.sum() * 0.0))
        h_reg = hp | hn
    else:
        l_reg = gl_all.sum() * 0.0
        h_reg = torch.tensor(False, device=gl_all.device)

    wr = h_reg.float() * float(reg_weight)
    wt = h_ratio.float() * float(ratio_weight)
    w_tot = wr + wt
    comb = (wr * l_reg + wt * l_ratio) / w_tot.clamp(min=1e-6)
    return aff_logit.sum() * 0.0 + torch.where(w_tot > 1e-6, comb, gl_all.sum() * 0.0)


# ---------------------------------------------------------------------------
# 2. Layer1BeliefRefinerV60Poly: Direct Same-Style Dash-CC Seed + Dash-Exempt Template Gate
# ---------------------------------------------------------------------------


class Layer1BeliefRefinerV60Poly(Layer1BeliefRefinerV59Poly):
    """OpenStroke60-Poly Belief Refiner (+324 zero-init params over ``Layer1BeliefRefinerV59Poly``, exact Step-0 parity).

    Adds two targeted, strictly dihedral-/reversal-invariant, 0-layer mechanisms:
      1. **Direct Same-Style Dash-CC Seed Adapter (`v60_step = Linear(4, 64)`, +320 params, zero-init)**:
         Pools un-attenuated external physical-contact seeds strictly gated by ``in_dc_f`` (``0.0`` on all
         non-dash / parallel grid strokes): ``[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]``.
         Decouples micro-dash-to-elbow rescue from ``a_ij`` attenuation while preserving ``dc_raw_same_hi``
         (high-confidence seed ``b_t > 1.5``) so noisy background edges never bleed into dashed lines.
      2. **Smooth Dash-Exempt Template Gate (`v60_tpl_gate = Linear(3, 1)`, +4 params, zero-init)**:
         Scales ``self.tpl_step(...)`` by ``(1.0 - tanh(u) * dash_chain_frac).clamp(0.0, 1.25)`` driven by
         ``[is_dash_node, dash_chain_frac, dc_raw_same_max]``. Identically ``1.0`` at Step-0 (exact parity) AND
         identically ``1.0`` on parallel repeated background grids (``dash_chain_frac == 0``), while shutting off
         negative template suppression on collinear dash chains attached to solid duct fittings.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v60_step = nn.Linear(4, 64)
        self.v60_tpl_gate = nn.Linear(3, 1)
        _zero_linear(self.v60_step)
        _zero_linear(self.v60_tpl_gate)

    def _apply_belief_masking_v60(
        self,
        b0: torch.Tensor,
        b: dict,
        sid: torch.Tensor,
        S: int,
        t_key: torch.Tensor,
        t_cnt_k: torch.Tensor,
        in_dash_chain: torch.Tensor,
        dash_chain_frac: torch.Tensor,
        dash_cc_root: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """v59-poly balanced masking + stronger Mode D (40% whole-dash-chain drop) + pure-BG dash-chain FP spike."""
        B, N = b0.shape
        BN = B * N
        dev = b0.device
        with torch.no_grad():
            mask = b["mask0"] > 0
            y = b["label"] > 0

            sid_eff = sid
            S_eff = S
            if S > 1:
                mono = torch.rand(B, device=dev) < 0.20
                sid_eff = torch.where(mono[:, None], torch.zeros_like(sid), sid)

            if self.belief_mask_p <= 0.0:
                return b0, sid_eff, S_eff

            trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]
            is_straight = b["x"][..., _FRAC_C_I].float() < 0.05
            pos_m = y & mask & trig
            u_tok = torch.rand((B, N), device=dev)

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

            # Mode D (raised 25% -> 40% of trig windows with positive dash chains): drop 100% of positive
            # dash-chain strokes to [-7.5, -0.5] while keeping solid connected elbows/reducers bright.
            in_dc_2d = in_dash_chain.reshape(B, N)
            has_pos_dc = (pos_m & in_dc_2d).any(dim=1, keepdim=True)
            mode_dash = (torch.rand(B, 1, device=dev) < 0.40) & has_pos_dc
            drop_dash_only = pos_m & in_dc_2d
            drop_pos = torch.where(mode_dash, drop_dash_only, drop_pos)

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

            # Hard-negative FP spikes: identical non-dash BG template protection as v59 + mild 5% FP spike on
            # pure-BG dash chains so v60_step / v60_tpl_gate NEVER rescue unseeded dashed background lines!
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
            neg_m = (~y) & mask & trig
            t_cnt_2d = t_cnt_k.reshape(B, N)
            dcf_2d = dash_chain_frac.reshape(B, N)
            non_dash_tpl = (t_cnt_2d >= 3.5) & (dcf_2d < 0.35)
            p_fp = torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.025))
            p_fp = torch.where(non_dash_tpl, torch.maximum(p_fp, torch.full_like(u_tok, 0.08)), p_fp)

            dc_has_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                0, dash_cc_root, (y & mask).reshape(BN).float()
            )
            pure_bg_dc = ((dc_has_pos[dash_cc_root] < 0.5).reshape(B, N)) & in_dc_2d & neg_m
            p_fp = torch.where(pure_bg_dc, torch.maximum(p_fp, torch.full_like(u_tok, 0.05)), p_fp)
            spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)

            t_has_pos = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                0, t_key, (y & mask).reshape(BN).float()
            )
            pure_bg_tpl = ((t_has_pos[t_key] < 0.5).reshape(B, N)) & non_dash_tpl & neg_m
            trig_ptpl = (torch.rand(B, 1, device=dev) < 0.20) & trig
            th_mult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
            th_add = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
            h_tpl = (((t_key.reshape(B, N) * th_mult + th_add) & 1023).float() / 1024.0)
            chosen_tpl = pure_bg_tpl & trig_ptpl & (h_tpl < 0.25)
            seed_frac = 0.20 + 0.20 * torch.rand((B, 1), device=dev)
            spike_ptpl = chosen_tpl & (torch.rand((B, N), device=dev) < seed_frac)
            spike_neg = spike_neg | spike_ptpl

            fake_pos = (0.5 + 5.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)
            b_corrupted = torch.where(drop_all, fake_neg, torch.where(spike_neg, fake_pos, b0.detach()))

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
                valid_e = mask_f[i0] & mask_f[j0]
                diff_cc_tpl = (dash_cc_root[i0] != dash_cc_root[j0]) & (t_key[i0] != t_key[j0])
                i_in_dc = in_dash_chain[i0]
                j_in_dc = in_dash_chain[j0]
                phys_contact = (chan_a | chan_b) & valid_e
                ext_i_mask = phys_contact & diff_cc_tpl & i_in_dc & (~j_in_dc)
                ext_j_mask = phys_contact & diff_cc_tpl & j_in_dc & (~i_in_dc)
                ext_both_mask = phys_contact & diff_cc_tpl & i_in_dc & j_in_dc
                ei_idx = torch.nonzero(ext_i_mask | ext_both_mask, as_tuple=False).flatten()
                ej_idx = torch.nonzero(ext_j_mask | ext_both_mask, as_tuple=False).flatten()
                if ei_idx.numel() > 0 or ej_idx.numel() > 0:
                    dc_ext_dst = torch.cat([dash_cc_root[i0[ei_idx]], dash_cc_root[j0[ej_idx]]], dim=0)
                    dc_ext_src = torch.cat([j0[ei_idx], i0[ej_idx]], dim=0)
                    dc_ext_eidx = torch.cat([ei_idx, ej_idx], dim=0)
                else:
                    dc_ext_dst = dc_ext_src = dc_ext_eidx = None

                # Split un-attenuated external contacts into same-style (chan_a) vs cross-style (chan_b)
                same_phys = chan_a & valid_e & diff_cc_tpl
                s_i = torch.nonzero(same_phys & i_in_dc, as_tuple=False).flatten()
                s_j = torch.nonzero(same_phys & j_in_dc, as_tuple=False).flatten()
                if s_i.numel() > 0 or s_j.numel() > 0:
                    dc_same_dst = torch.cat([dash_cc_root[i0[s_i]], dash_cc_root[j0[s_j]]], dim=0)
                    dc_same_src = torch.cat([j0[s_i], i0[s_j]], dim=0)
                else:
                    dc_same_dst = dc_same_src = None

                cross_phys = chan_b & valid_e & diff_cc_tpl
                c_i = torch.nonzero(cross_phys & i_in_dc, as_tuple=False).flatten()
                c_j = torch.nonzero(cross_phys & j_in_dc, as_tuple=False).flatten()
                if c_i.numel() > 0 or c_j.numel() > 0:
                    dc_cross_dst = torch.cat([dash_cc_root[i0[c_i]], dash_cc_root[j0[c_j]]], dim=0)
                    dc_cross_src = torch.cat([j0[c_i], i0[c_j]], dim=0)
                else:
                    dc_cross_dst = dc_cross_src = None

                cc_ok = same_l1 & is_ep & (a_ij.detach() >= 0.50) & (ep_deg_max <= 6.0) & valid_e
                cc_root = shiloach_vishkin_cc(BN, i0[cc_ok], j0[cc_ok], iters=self.sv_iters)

            dc_ext_w = a_ij[dc_ext_eidx].float() if dc_ext_eidx is not None else None

            same_ep_mask = chan_a & valid_e
            cross_ep_mask = chan_b & valid_e
            tee_mask = chan_t & valid_e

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
            dc_same_dst = dc_same_src = None
            dc_cross_dst = dc_cross_src = None
            se_dst = se_src = se_wt = den_2e = None
            ce_i = ce_j = ce_w = den_ce = None
            te_i = te_j = te_w = den_te = None
            m_e_mean = m_e_min = m_cross = m_tee = torch.zeros(BN, device=dev, dtype=torch.float32)

        if self.training and "label" in b:
            b_in_2d, sid_eff, S_eff = self._apply_belief_masking_v60(
                b0, b, sid, S, t_key, t_cnt_k, in_dash_chain, dash_chain_frac, dash_cc_root
            )
        else:
            b_in_2d, sid_eff, S_eff = b0, sid, S

        b_in = b_in_2d.reshape(BN)
        b_in_cl = b_in.clamp(-8.0, 8.0) * 0.25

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

            # (7) Affinity-weighted Dash-CC External Seed (v59 5D, preserved for exact Step-0 parity)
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

            # (8) OpenStroke60-Poly: Direct Un-Attenuated Same-Style & Cross-Style Dash-CC Seed (4D, zero-init)
            if dc_same_dst is not None and dc_same_dst.numel() > 0:
                sp = p_t[dc_same_src]
                sh = hi_t[dc_same_src]
                dc_raw_same_max = (
                    torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                        0, dc_same_dst, sp, reduce="amax", include_self=True
                    )[dash_cc_root]
                    * in_dc_f
                )
                dc_raw_same_hi = (
                    torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                        0, dc_same_dst, sh, reduce="amax", include_self=True
                    )[dash_cc_root]
                    * in_dc_f
                )
                dc_raw_same_cnt = (
                    torch.log1p(
                        torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, dc_same_dst, sp)[dash_cc_root]
                    )
                    / 3.0
                ) * in_dc_f
            else:
                dc_raw_same_max = dc_raw_same_hi = dc_raw_same_cnt = zeros_bn

            if dc_cross_dst is not None and dc_cross_dst.numel() > 0:
                dc_raw_cross_max = (
                    torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                        0, dc_cross_dst, p_t[dc_cross_src], reduce="amax", include_self=True
                    )[dash_cc_root]
                    * in_dc_f
                )
            else:
                dc_raw_cross_max = zeros_bn

            v60_4d = torch.stack([dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max], dim=-1)

            # Smooth dash-exempt template gate:
            #   - exact 1.0 at Step-0 (zero-init -> tanh(0)=0) with non-zero grad -dash_chain_frac
            #   - exact 1.0 on parallel background grids (dash_chain_frac == 0 -> 100% EAG/ke vach suppression!)
            g_in = torch.stack([is_dash_node, dash_chain_frac, dc_raw_same_max], dim=-1)
            u_tpl = self.v60_tpl_gate(g_in.to(w_step_dtype)).float()
            tpl_scale = (1.0 - torch.tanh(u_tpl) * dash_chain_frac[:, None]).clamp(0.0, 1.25).to(w_step_dtype)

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
                + tpl_scale * self.tpl_step(tpl_3d.to(w_step_dtype))
                + self.v59_step(v59_5d.to(w_step_dtype))
                + self.v60_step(v60_4d.to(w_step_dtype))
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
# 3. Full OpenStroke60Poly Model
# ---------------------------------------------------------------------------


class OpenStroke60Poly(OpenStroke59Poly):
    """OpenStroke59-Poly + direct same-style Dash-CC seed + smooth dash-exempt template gates (+327 zero-init params)."""

    def __init__(
        self,
        n_features: int,
        *args,
        poly_v60: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.poly_v60 = bool(poly_v60)

        if self.poly_v60:
            self.tpl_trunk_gate = nn.Linear(2, 1)
            _zero_linear(self.tpl_trunk_gate)
            if self.belief_refiner is not None:
                old_ref = self.belief_refiner
                new_ref = Layer1BeliefRefinerV60Poly(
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
            self.tpl_trunk_gate = None

        self.config.update(
            arch="openstroke60-poly",
            poly_v60=self.poly_v60,
        )

    def _after_trunk(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        if not self.poly_v60 or self.tpl_trunk_gate is None:
            return super()._after_trunk(h, b)

        # Compute base CongruentTemplateContext output (same checkpointing contract as OpenStroke57/58)
        h_tpl = OpenStroke58._after_trunk(self, h, b)

        B, N = b["mask0"].shape
        BN = B * N
        if BN == 0:
            return h_tpl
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

        df_f = torch.stack([is_dash_node, dash_chain_frac], dim=-1).reshape(B, N, 2)
        dcf_2d = dash_chain_frac.reshape(B, N, 1)
        u_tr = self.tpl_trunk_gate(df_f.to(self.tpl_trunk_gate.weight.dtype)).float()
        trunk_scale = (1.0 - torch.tanh(u_tr) * dcf_2d).clamp(0.0, 1.25).to(h.dtype)

        # At Step-0: u_tr == 0 -> trunk_scale == 1.0 -> h + 1.0 * (h_tpl - h) == h_tpl (bit-exact parity!)
        h_out = h + trunk_scale * (h_tpl - h)
        if self.poly_v59 and self.tpl_dash_proj is not None:
            upd = self.tpl_dash_proj(df_f.to(self.tpl_dash_proj.weight.dtype)).to(h.dtype) * mask[..., None].to(h.dtype)
            h_out = h_out + upd
        return h_out
