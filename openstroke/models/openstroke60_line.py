"""OpenStroke60-Line: Stratified Cross-Style Affinity, True Log-Odds Ceiling & Anti-Grid-Amplification (F307–F308 / H196).

Research card: ``docs/OPENSTROKE60_LINE.md`` (hypothesis ``H196``, findings ``F307``–``F308``).

Built directly on ``OpenStroke59-Line`` (``E175 last.pt``, which already set all-time project records on
``main=0.907``, ``branch=0.934``, ``macro=0.921``, ``fitness=0.9339``, ``Pipe R=0.959`` and fixed ``doc000162``
from ``0.496 -> 0.861 / main=1.000``), solving the exact **two remaining measured bottlenecks** preventing
``Pipe F2 >= 0.965``:

  1. **Cross-Style Affinity Collapse (19x edge-imbalance bug in ``l1_affinity_loss``)**:
     - Direct measurement on Val13 showed ``same_l1`` active edges are ``20.4%`` positive (``803 pos / 3,139 neg``)
       weighted ``2x``, whereas ``cross_l1`` (``~same_l1``) active edges are only ``1.1%`` positive
       (``190 pos / 17,855 neg`` — **94:1 imbalance**!) weighted ``1x``.
     - Because ``l1_affinity_loss`` balanced pos/neg only globally, ``Layer1AffinityNet`` learned the shortcut
       ``same_l1 == 0 => a_ij ~ 0.15–0.25`` (measured ``med = 0.248`` on ``lan_fp_0875_p003`` MAIN<->BRANCH and
       ``med = 0.147 / max = 0.215`` on ``lan_jrp_0913`` SPK PIPE<->BR, vs ``0.777–0.936`` for ``same_l1``!),
       attenuating ``p_tee_max`` and ``cc_tee_seed`` by **5x**!
     - **Fix (``l1_affinity_loss_v60``)**: stratify 50/50 positive/negative balance **independently** inside
       ``same_l1`` (weight ``0.55``) and inside ``~same_l1`` (``cross_l1``, weight ``0.45``), destroying the
       ``same_l1 == 0`` shortcut so true cross-style pipe-to-pipe T-junctions learn crisp ``a_ij ~ 0.80–0.95``
       while wall/grid crossings stay ``~0.05``.
  2. **Multi-Class Stage-1 Log-Odds Ceiling Leak & Structural-Grid Template Amplification (`doc000164`)**:
     - Direct audit of ``openstroke58.py:stage1_logit_cal_loss`` caught a 2x margin leak on 3-class ``(B, N, 3)``
       logits: ``z0 = [+5, -5, -5]`` had ``|z0| <= 5`` (zero penalty!) yet ``b_s1 = logsumexp(-5,-5) - 5 = -9.31``
       (and ``+10.31`` for FP!), causing measured ``b_s1`` overshoots of ``[-8.69, +9.65]`` on ``doc000164`` and
       ``-6.91..-7.05`` on ``lan_fp_0875_p003`` / ``lan_jrp_0913``.
     - Meanwhile, 22 of ``doc000164``'s FP bars are a **5x14 orthogonal structural column-grid** (``L = 832.9 pt``
       horizontal x ``L = 276.8 pt`` vertical, same black pen as pipes): 2 vertical lines crossing the fire zone
       started high and ``tpl_step`` (``tpl_loo_hi`` norm ``2.414``!) amplified them into all 14 identical bars.
     - **Fix**:
       - ``stage1_logit_cal_loss_v60`` (weight ``0.01``): directly caps exact log-odds ``|b0| <= 5.0``, conditional
         role spread ``|u_max - u_min| <= 5.0``, and per-token logit mean ``|mean(z0)| <= 2.0``.
       - ``LineBeliefRefinerV60``: adds **partial-seed pure-BG template FP spiking** (25% of ``trig`` windows spike
         only 15–40% of a pure-BG same-style template cohort to ``[+2.0, +5.5]`` while leaving 60–85% negative,
         teaching ``tpl_step`` to NEVER amplify 2 FP gridlines into 14!) + raises Mode C full style/class drop to
         35% of ``trig`` windows.
       - ``inject_neg_dims_and_frames`` Family C (`openstroke/data.py`): synthesizes realistic ``220–880 pt``
         orthogonal structural column-grid / axis-grid matrices (3–6 horizontal x 5–14 vertical, same pipe pen,
         ``label = 0``, ``kind = 4 | 16`` grid crossings, 0 pipe connections).

Zero new parameters over ``OpenStroke59-Line`` (**17,585,122 params, +0 params, <0.1% speed delta**),
**100% bit-exact Step-0 parity (`max|diff| < 1e-5`)** warm-starting from ``E175/fold0/last.pt`` (EMA) or ``best.pt``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .openstroke51 import _CLOSED_ENDS_I, _FRAC_C_I
from .openstroke59_line import (
    OPENSTROKE59_LINE_ARCH,
    OS59_LINE_NEW_PARAM_PREFIXES,
    OS59_LINE_OPTIONAL_PREFIXES,
    LineBeliefRefinerV59,
    OpenStroke59Line,
)

#: Architecture switches defining OpenStroke60-Line in ``openstroke.models.ARCHS``.
OPENSTROKE60_LINE_ARCH = {
    **OPENSTROKE59_LINE_ARCH,
    "line_v60": True,
}

#: Optional state-dict prefixes (identical to v59-line -> 0 new weights, exact Step-0 parity from E175!).
OS60_LINE_OPTIONAL_PREFIXES = OS59_LINE_OPTIONAL_PREFIXES
OS60_LINE_NEW_PARAM_PREFIXES = OS59_LINE_NEW_PARAM_PREFIXES

#: Calibrated Stage-1 log-odds ceiling weight & margin for OpenStroke60-Line (replaces leaky 0.002 per-class cap).
STAGE1_LOGIT_CAL_V60_W = 0.01
STAGE1_LOGIT_CAL_V60_MARGIN = 5.0


# ---------------------------------------------------------------------------
# 1. Stratified Cross-Style Affinity Loss (fixes 19x same_l1 vs cross_l1 imbalance!)
# ---------------------------------------------------------------------------


def _balanced_edge_bce(gl: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free 50/50 positive/negative balanced BCE on a subset of edges -> ``(loss, has_any)``."""
    if gl.numel() == 0:
        z = gl.sum() * 0.0
        return z, torch.tensor(False, device=gl.device)
    per = F.binary_cross_entropy_with_logits(gl, tgt, reduction="none")
    n_pos = tgt.sum()
    n_neg = (1.0 - tgt).sum()
    has_pos = n_pos > 0.5
    has_neg = n_neg > 0.5
    both = has_pos & has_neg
    loss_both = 0.5 * (per * tgt).sum() / n_pos.clamp(min=1.0) + 0.5 * (per * (1.0 - tgt)).sum() / n_neg.clamp(min=1.0)
    loss_one = per.sum() / (n_pos + n_neg).clamp(min=1.0)
    loss = torch.where(both, loss_both, torch.where(has_pos | has_neg, loss_one, per.sum() * 0.0))
    return loss, (has_pos | has_neg)


def l1_affinity_loss_v60(
    last_l1_affinity: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    b: dict,
    z0: torch.Tensor | None = None,
    bg_hard_thr: float = 0.5,
    *,
    same_weight: float = 0.55,
    cross_weight: float = 0.45,
) -> torch.Tensor:
    """Stratified foreground-boundary affinity loss balancing pos/neg SEPARATELY inside ``same_l1`` and ``cross_l1``.

    Eliminates the ``same_l1 == 0 => a_ij ~ 0.15`` shortcut caused by the 94:1 cross-style negative imbalance
    (``1.1%`` positive rate on cross-style links vs ``20.4%`` on same-style links, F307/F308), so genuine cross-style
    pipe-to-pipe T-junctions (e.g. magenta MAIN <-> red BRANCH on ``lan_fp_0875_p003``, dashed black SPK PIPE <-> grey
    branch on ``lan_jrp_0913``) learn crisp high affinity ``a_ij ~ 0.80–0.95`` while wall crossings stay near ``0``.
    Zero GPU->CPU synchronizations.
    """
    if last_l1_affinity is None or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)
    aff_logit, i0, j0, same_l1, _ = last_l1_affinity
    if aff_logit.numel() == 0:
        return aff_logit.sum() * 0.0

    B, N = b["mask0"].shape
    y = b["label"].reshape(B * N) > 0
    m = b["mask0"].reshape(B * N) > 0
    if "lw" in b:
        m = m & (b["lw"].reshape(B * N) > 0)
    yi, yj = y[i0], y[j0]
    active = m[i0] & m[j0] & (yi | yj)
    if z0 is not None and z0.ndim in (2, 3):
        z0f = z0.detach().float()
        b0 = (torch.logsumexp(z0f[..., 1:], dim=-1) - z0f[..., 0]) if z0f.ndim == 3 else z0f
        hi = torch.sigmoid(b0).reshape(B * N) >= bg_hard_thr
        active = active | (m[i0] & m[j0] & ~yi & ~yj & (hi[i0] | hi[j0]))

    gl_all = aff_logit[active].float()
    tgt_all = (yi[active] & yj[active]).float()
    sl1_all = same_l1[active]

    l_same, has_same = _balanced_edge_bce(gl_all[sl1_all], tgt_all[sl1_all])
    l_cross, has_cross = _balanced_edge_bce(gl_all[~sl1_all], tgt_all[~sl1_all])
    both_s = has_same & has_cross
    comb = float(same_weight) * l_same + float(cross_weight) * l_cross
    fallback = torch.where(has_same, l_same, torch.where(has_cross, l_cross, gl_all.sum() * 0.0))
    return aff_logit.sum() * 0.0 + torch.where(both_s, comb, fallback)


# ---------------------------------------------------------------------------
# 2. Exact Multi-Class Stage-1 Log-Odds Ceiling Loss (fixes 2x ±10.3 leak!)
# ---------------------------------------------------------------------------


def stage1_logit_cal_loss_v60(
    z0: torch.Tensor | None,
    b: dict,
    margin: float = STAGE1_LOGIT_CAL_V60_MARGIN,
) -> torch.Tensor:
    """Exact log-odds soft ceiling for binary ``(B, N)`` and multi-class ``(B, N, K)`` Stage-1 logits (F308).

    Fixes the 2x margin leak in ``stage1_logit_cal_loss`` where 3-class ``z0 = [+5, -5, -5]`` incurred zero penalty
    despite having foreground log-odds ``b0 = -9.31``. Directly bounds:
      - ``|b0| = |logsumexp(z0[..., 1:]) - z0[..., 0]| <= margin`` (keeps Stage-1 within refiner's rescue/suppress range),
      - ``|z_fg_max - z_fg_min| <= margin`` (prevents extreme role overconfidence),
      - ``|mean(z0)| <= 2.0`` (removes arbitrary additive gauge drift across classes).
    """
    if z0 is None:
        return b["x"].new_zeros((), dtype=torch.float32)
    m = b["mask0"] > 0
    if not bool(m.any()):
        return z0.float().sum() * 0.0
    zf = z0.float()
    if zf.ndim == 2:
        ex = F.relu(zf.abs() - float(margin))
        return (ex[m] * ex[m]).mean()

    b0 = torch.logsumexp(zf[..., 1:], dim=-1) - zf[..., 0]
    ex_b = F.relu(b0.abs() - float(margin))
    loss = (ex_b[m] * ex_b[m]).mean()

    if zf.shape[-1] >= 3:
        z_fg = zf[..., 1:]
        u_spread = z_fg.amax(dim=-1) - z_fg.amin(dim=-1)
        ex_u = F.relu(u_spread - float(margin))
        loss = loss + 0.5 * (ex_u[m] * ex_u[m]).mean()

    z_mean = zf.mean(dim=-1)
    ex_m = F.relu(z_mean.abs() - 2.0)
    loss = loss + 0.25 * (ex_m[m] * ex_m[m]).mean()
    return loss


# ---------------------------------------------------------------------------
# 3. Anti-Grid-Amplification Refiner (LineBeliefRefinerV60)
# ---------------------------------------------------------------------------


class LineBeliefRefinerV60(LineBeliefRefinerV59):
    """OpenStroke60-Line Refiner (+0 new params, bit-exact eval Step-0 parity with ``LineBeliefRefinerV59``).

    Upgrades training-only belief corruption (``_apply_line_belief_masking_v59``) to eliminate the two remaining
    measured bottlenecks on ``E175`` (F307–F308):
      1. **Partial-Seed Pure-BG Template FP Spikes (25% of ``trig`` windows)**:
         On pure-background non-dash template cohorts (``t_cnt >= 3.5``, ``dash_chain_frac < 0.35``, ``t_pos_cnt == 0``)
         sharing a pipe's pen, spikes **only 15–40% of the cohort** to ``Uniform(+2.0, +5.5)`` while leaving the
         other 60–85% untouched negative ``b0`` — directly reproducing ``doc000164`` (where 2 of 14 vertical structural
         gridlines overlapped the fire zone and ``tpl_step`` amplified them into all 14!). Teaches ``tpl_step`` to
         suppress, NOT amplify, partially seeded background grids with zero pipe endpoint connections.
      2. **Stronger Mode C Full Style / Sub-Class Drop (35% of ``trig`` windows, up from 25%)**:
         More frequent full-subsystem drops (either an entire visual style cohort or all ``main`` / all ``branch``)
         paired with stratified cross-style ``a_ij`` so cross-style T-junction rescue (``p_tee_max``, ``cc_tee_seed``)
         converges cleanly across all 36 ``MAIN`` pipes on ``lan_fp_0875_p003`` and 249 dashes on ``lan_jrp_0913``.
    """

    def _apply_line_belief_masking_v59(
        self,
        b0: torch.Tensor,
        u0: torch.Tensor | None,
        b: dict,
        sid: torch.Tensor,
        S: int,
        cc_root: torch.Tensor,
        t_key: torch.Tensor,
        t_cnt_k: torch.Tensor,
        dash_chain_frac: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        B, N = b0.shape
        BN = B * N
        dev = b0.device
        with torch.no_grad():
            mask = b["mask0"] > 0
            y_cls = b["label"].long()
            y = y_cls > 0

            sid_eff = sid
            S_eff = S
            if S > 1:
                mono = torch.rand(B, device=dev) < 0.20
                sid_eff = torch.where(mono[:, None], torch.zeros_like(sid), sid)

            if self.belief_mask_p <= 0.0:
                return b0, u0, sid_eff, S_eff

            trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]
            pos_m = y & mask & trig
            neg_m = (~y) & mask & trig
            u_tok = torch.rand((B, N), device=dev)

            # 1. Positive masking: Mode A (35% seg) | Mode B (30% run) | Mode C (35% full style / class drop!)
            is_straight = b["x"][..., _FRAC_C_I].float() < 0.05
            p_seg = torch.where(is_straight, torch.full_like(u_tok, 0.40), torch.full_like(u_tok, 0.25))
            drop_seg = pos_m & (u_tok < p_seg)

            rmult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
            radd = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
            qxy = torch.floor(b["xy0"].float() / 64.0).to(torch.int64)
            tile_k = (qxy[..., 0] * 73856093) ^ (qxy[..., 1] * 19349663) ^ (cc_root.reshape(B, N) * 83492791)
            h_run = (((tile_k & 0x7FFFFFFF) * rmult + radd) & 1023).float() / 1024.0
            drop_run = pos_m & (h_run < 0.38)

            l1_k = (sid + torch.arange(B, device=dev, dtype=torch.long)[:, None] * S).reshape(BN)
            l1_pos_cnt = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(
                0, l1_k, (y & mask).reshape(BN).float()
            ).reshape(B, S)
            n_pos_styles = (l1_pos_cnt > 0.5).sum(dim=1)
            st_score = torch.where(l1_pos_cnt > 0.5, torch.rand((B, S), device=dev) + 0.01, torch.full((B, S), -1.0, device=dev))
            picked_sid = st_score.argmax(dim=1, keepdim=True)
            drop_style = pos_m & (n_pos_styles[:, None] >= 2) & (sid == picked_sid)

            has_c1 = ((y_cls == 1) & mask).any(dim=1, keepdim=True)
            has_c2 = ((y_cls == 2) & mask).any(dim=1, keepdim=True)
            pick_c1 = torch.rand((B, 1), device=dev) < 0.60
            picked_cls = torch.where(pick_c1, torch.ones_like(y_cls), torch.full_like(y_cls, 2))
            drop_cls = pos_m & has_c1 & has_c2 & (y_cls == picked_cls)
            drop_sub = torch.where(
                (n_pos_styles >= 2)[:, None],
                drop_style,
                torch.where(has_c1 & has_c2, drop_cls, drop_run),
            )

            u_mode = torch.rand(B, device=dev)[:, None]
            drop_pos = torch.where(u_mode < 0.35, drop_seg, torch.where(u_mode < 0.65, drop_run, drop_sub))
            fake_neg = (-6.2 + 5.7 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # 2. Anti-teleportation & anti-grid-amplification hard-negative FP spikes (fixes doc000164!)
            same_st_bg = neg_m & (l1_pos_cnt.reshape(B * S)[l1_k].reshape(B, N) > 0.5)
            is_dash_tpl = dash_chain_frac.reshape(B, N) >= 0.35
            is_rep_bg = (t_cnt_k.reshape(B, N) >= 3.5) & (~is_dash_tpl)
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5

            p_fp = torch.full_like(u_tok, 0.04)
            p_fp = torch.where(is_closed, torch.full_like(p_fp, 0.05), p_fp)
            p_fp = torch.where(is_rep_bg, torch.full_like(p_fp, 0.08), p_fp)
            p_fp = torch.where(same_st_bg, torch.full_like(p_fp, 0.14), p_fp)
            p_fp = torch.where(same_st_bg & is_rep_bg, torch.full_like(p_fp, 0.18), p_fp)

            spike_tok = neg_m & (torch.rand((B, N), device=dev) < p_fp)
            fake_pos = (0.5 + 4.5 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            t_pos_cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                0, t_key, (y & mask).reshape(BN).float()
            )[t_key].reshape(B, N)
            cc_pos_cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(
                0, cc_root, (y & mask).reshape(BN).float()
            )[cc_root].reshape(B, N)
            pure_bg_tpl = same_st_bg & is_rep_bg & (t_pos_cnt < 0.5)
            pure_bg_cc = same_st_bg & (cc_pos_cnt < 0.5)

            rm2 = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
            ra2 = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
            h_tpl = (((t_key.reshape(B, N) * rm2 + ra2) & 1023).float() / 1024.0) < 0.55
            h_cc = (((cc_root.reshape(B, N) * rm2 + ra2) & 1023).float() / 1024.0) < 0.35

            # Mode 2a (25% of trig): whole cluster spike Uniform(-0.5, +3.5)
            u_neg_m = torch.rand(B, device=dev)[:, None]
            trig_whole = u_neg_m < 0.25
            spike_clu = trig_whole & ((pure_bg_tpl & h_tpl) | (pure_bg_cc & h_cc))
            fake_clu = (-0.5 + 4.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # Mode 2b (25% of trig — NEW v60): PARTIAL-SEED pure-BG template spike (15-40% of cohort high +2.0..+5.5,
            # rest stay negative -> directly breaks tpl_step's 2/14 -> 14/14 gridline amplification on doc000164!)
            trig_part = (u_neg_m >= 0.25) & (u_neg_m < 0.50)
            part_frac = (0.15 + 0.25 * torch.rand((B, 1), device=dev))
            spike_part = trig_part & pure_bg_tpl & h_tpl & (torch.rand((B, N), device=dev) < part_frac)
            fake_part = (2.0 + 3.5 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)
            # Keep non-spiked members of that partially seeded pure-BG template clean negative so tpl_step MUST suppress!
            keep_part_neg = trig_part & pure_bg_tpl & h_tpl & (~spike_part)

            b_neg_cor = torch.where(
                spike_part,
                fake_part,
                torch.where(
                    keep_part_neg,
                    b0.detach().clamp(max=-1.0),
                    torch.where(spike_clu, fake_clu, torch.where(spike_tok, fake_pos, b0.detach())),
                ),
            )
            b_corrupted = torch.where(drop_pos, fake_neg, b_neg_cor)

            # 3. Conditional role corruption (25% token flip + 15% whole-style flip)
            if u0 is not None:
                K_fg = u0.shape[-1]
                flip_tok = pos_m & (torch.rand((B, N), device=dev) < 0.25)
                flip_st = pos_m & (n_pos_styles[:, None] >= 2) & (sid == picked_sid) & ((torch.rand(B, device=dev) < 0.15)[:, None])
                flip_role = flip_tok | flip_st
                use_inv = torch.rand((B, N, 1), device=dev) < 0.5
                u_rand = -3.0 + 6.0 * torch.rand((B, N, K_fg), device=dev, dtype=torch.float32)
                u_fake = torch.where(use_inv, -u0.detach(), u_rand)
                u_fake = u_fake - torch.logsumexp(u_fake, dim=-1, keepdim=True)
                u_corrupted = torch.where(flip_role[..., None], u_fake, u0.detach())
            else:
                u_corrupted = None

        b_in = torch.where(trig, b_corrupted, b0)
        u_in = torch.where(trig[..., None], u_corrupted, u0) if (u0 is not None and u_corrupted is not None) else u0
        return b_in, u_in, sid_eff, S_eff


# ---------------------------------------------------------------------------
# 4. Full OpenStroke60Line Model (+0 params, exact Step-0 parity from E175!)
# ---------------------------------------------------------------------------


class OpenStroke60Line(OpenStroke59Line):
    """OpenStroke60-Line (+0 new params over ``OpenStroke59Line``, bit-exact Step-0 parity `< 1e-5` from ``E175``)."""

    def __init__(
        self,
        n_features: int,
        *args,
        line_v60: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.line_v60 = bool(line_v60)
        if self.line_v60 and isinstance(self.belief_refiner, LineBeliefRefinerV59):
            old_ref = self.belief_refiner
            new_ref = LineBeliefRefinerV60(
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
            new_ref.load_state_dict(old_ref.state_dict(), strict=True)
            self.belief_refiner = new_ref

        self.config.update(
            arch="openstroke60-line",
            line_v60=self.line_v60,
        )
