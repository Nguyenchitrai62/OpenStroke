"""OpenStroke58: Balanced Trunk-Refiner Gradient + Wide-Range Denoising + Style-Separated Rescue Channels + Template LOO Belief (F302 / H193).

Research card: ``docs/OPENSTROKE58_POLY.md`` (hypothesis ``H193``, finding ``F302``).

Root-cause diagnosis of E172 (``OpenStroke57 v0.57.1`` ep8, ``val_f2=0.9533, fitness=0.9193``) vs E169 (``OpenStroke54``)
on 7 unseen OOD HVAC pages (``0875``, ``PDF da ghep``, ``M-MH``, ``VME p2/p3``, ``9062``, ``MB TH4``):

  1. **Unblocking trunk gradients WORKED on the trunk**: ``E172 Z0_ONLY`` beat ``E169 Z0_ONLY`` on every OOD
     page (``VME p2 +173 pt``, ``VME p3 +67 pt``, ``0875 +0.013 R``, ``0875 EAG = 0 pt``), and ``E172 FULL``
     crushed ``0875 EAG`` louver FP from ``4,882 pt / 20 obj`` to ``0 pt / 0 obj`` (even at ``@0.15``!).
  2. **Why E172's refiner lost OOD duct recall (``VME p2/p3``, ``M-MH``)**:
     - **Asymmetric masking gradient bias & trunk over-confidence**: In ``Layer1BeliefRefinerV57``, on the 50%
       masked windows (``trig=True``), 35-45% of positive walls/short caps were detached (``fake_neg``) while
       97.5% of negative background tokens remained attached to ``z0``, pushing trunk ``z0`` extreme
       (``Both-picked med +8.21`` vs E169 ``+5.62``; lost OOD duct ``z0`` median ``-5.65 / -5.75 / -5.41``).
     - **``fake_neg`` ceiling at ``-4.5``**: **91.7% (VME p2), 97.5% (VME p3), and 96.8% (M-MH)** of lost real
       duct strokes had ``z0 < -4.5`` (vs only 5.3-14.6% in E169), even though ``l1_aff`` already scored their
       contact edges ``a_ij = 0.815-0.908``! Because v57's ``fake_neg`` stopped at ``-4.5``, ``b_in < -4.5``
       meant "never rescue" -> refiner delta shrank from ``+5.4..+7.1`` (E169) to ``+1.4..+2.2`` (E172).
  3. **Why E169 blew up ``0875 EAG`` (``0 pt -> 4,882 pt``) when its refiner rescued strongly**:
     - Lost real ducts on ``VME p2/p3`` (``100.0%``), ``0875`` (``100.0%``), and ``M-MH`` (``86.3%``) touch picked
       ducts with the **SAME visual style** (``same_l1 = True``), whereas ``0875 EAG`` touches picked ducts
       (``99.5%``) with **``0.0%`` same visual style** (``same_l1 = False``) AND **``100.0%`` repeated template**
       (``cnt >= 5``, 751 other identical slats on the page at ``p_t ~ 0``).
     - ``openstroke52`` dumped both same-style and cross-style contacts into ``chan_a`` (leaving ``chan_b = 0``),
       and ``Layer1BeliefRefiner`` never saw ``tpl_loo`` (congruent template cohort LOO belief).

Four targeted, zero-data-rebuild fixes over ``OpenStroke57`` (+256 params = +0.0015%, exact Step-0 parity ``< 1e-5``):

  1. **Balanced Window-Level Trunk Gradient + Wide-Range Denoising (``bal_grad_v58``)**:
     - On 50% unmasked windows (``~trig``): **100% of positives AND 100% of negatives** pass ``b_in = b0`` with
       exact 1:1 balanced gradients into the 17.5M trunk (zero asymmetric masking bias!).
     - On 50% denoising windows (``trig``): ``b0`` is detached before injecting wide-range ``fake_neg ~ Uniform(-7.5, -0.5)``
       (covering real OOD missed-duct ``z0`` down to ``-7.5``!) and ``fake_pos ~ Uniform(+0.5, +5.5)``, with short-member
       masking gated inside ``trig`` (``short_window_p_in_trig = 0.70`` -> identical ``0.35`` overall share).
     - Smooth stage-1 logit soft-ceiling calibration (``stage1_logit_cal_loss``: ``0.002 * mean(relu(|z0| - 5.0)^2)``)
       prevents trunk over-confidence from out-running the refiner while adding zero penalty inside ``[-5.0, +5.0]``.
     - Precision-safe completeness weights: ``0.15`` final + ``0.05`` stage-1 at ``tau = 1.0`` (``closure = 0.0``).
  2. **Style-Separated Rescue Channels (``split_chan_v58``)**:
     - ``directed_junction_geometry_v58`` preserves v57's exact open-end + closed-shape half-perimeter slots
       (``has_slot = a_i0 | a_i1 | a_j0 | a_j1``) and splits ``chan_a = has_slot & same_l1`` (2-End same-style
       rescue, 100% unpolluted by cross-style ``EAG`` slats!) vs ``chan_b = has_slot & ~same_l1`` (waking up
       ``Layer1EndpointBlock`` Channel B & ``p_cross / m_cross`` for cross-style short caps/flanges), ``chan_t = ~has_slot``.
  3. **Congruent Template LOO Belief inside the Refiner (``tpl_belief_v58``)**:
     - ``Layer1BeliefRefinerV58`` tracks live length-weighted Leave-One-Out template belief ``(tpl_loo_p, tpl_loo_hi,
       log_tpl_cnt)`` across every belief step ``t = 1..6`` via a zero-initialized residual adapter ``tpl_step``
       (``3 -> 64``, +256 params, training window dropout ``tpl_drop_p = 0.25``). Repeated background blocks
       (``0875 EAG``, ``ke vach``) see 40-750 background peers at ``tpl_loo_p ~ 0`` and block bleed even on touch,
       while repeated duct collars see ``tpl_loo_p > 0.5`` and reinforce!
  4. **Retains all proven OpenStroke57 modules**: ``ImageBranchV57`` (stride-2 ``cad_hi`` at exact true endpoints),
     ``CongruentTemplateContext`` in ``_after_trunk``, ``closed_contact_v57``, ``aff_bg_pairs``, ``neg_parking=0.35``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .openstroke2 import flat_links
from .openstroke48 import _zero_linear
from .openstroke51 import _CLOSED_ENDS_I, _FRAC_C_I, shiloach_vishkin_cc
from .openstroke52 import SHORT_SHARE
from .openstroke57 import (
    OPENSTROKE57_ARCH,
    OS57_NEW_PARAM_PREFIXES,
    OS57_OPTIONAL_PREFIXES,
    Layer1BeliefRefinerV57,
    OpenStroke57,
    directed_junction_geometry_v57,
    live_congruent_template_ids,
)

#: Calibrated OpenStroke58 object-completeness & stage-1 logit soft-ceiling constants (F302).
OBJ_COMPLETE_V58_FINAL_W = 0.15
OBJ_COMPLETE_V58_S1_W = 0.05
OBJ_COMPLETE_V58_TAU = 1.0
STAGE1_LOGIT_CAL_W = 0.002
STAGE1_LOGIT_CAL_MARGIN = 5.0

#: Architecture switches defining OpenStroke58 in ``openstroke.models.ARCHS``.
OPENSTROKE58_ARCH = {
    **OPENSTROKE57_ARCH,
    "bal_grad_v58": True,
    "split_chan_v58": True,
    "tpl_belief_v58": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48/v54/v56/v57 via ``load_weights(..., new_heads=True)``.
OS58_OPTIONAL_PREFIXES = (
    *OS57_OPTIONAL_PREFIXES,
    "belief_refiner.tpl_step.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS58_NEW_PARAM_PREFIXES = (
    *OS57_NEW_PARAM_PREFIXES,
    "belief_refiner.tpl_step.",
)


# ---------------------------------------------------------------------------
# 1. Stage-1 Logit Soft-Ceiling Calibration (prevents trunk over-confidence!)
# ---------------------------------------------------------------------------


def stage1_logit_cal_loss(
    z0: torch.Tensor | None,
    b: dict,
    margin: float = STAGE1_LOGIT_CAL_MARGIN,
) -> torch.Tensor:
    """Quadratic soft ceiling ``mean(relu(|z0| - margin)^2)`` on valid tokens (0 penalty inside ``[-margin, +margin]``).

    Prevents an unblocked stage-1 trunk from pushing logits to ``+-8..+-10`` on train pages (which leaves unseen
    OOD duct walls below the refiner's rescue range) while leaving all normal probabilities ``p in [0.007, 0.993]``
    completely untouched. Supports both binary ``(B, N)`` and multi-class ``(B, N, K)`` stage-1 logits.
    """
    if z0 is None:
        return b["x"].new_zeros((), dtype=torch.float32)
    m = b["mask0"] > 0
    if not bool(m.any()):
        return z0.float().sum() * 0.0
    zf = z0.float()
    excess = F.relu(zf.abs() - float(margin))
    if zf.ndim == 3:
        m = m[..., None].expand_as(excess)
    return (excess[m] * excess[m]).mean()


# ---------------------------------------------------------------------------
# 2. Style-Separated Rescue Channels (same-style chan_a vs cross-style chan_b)
# ---------------------------------------------------------------------------


@torch.no_grad()
def directed_junction_geometry_v58(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    kind: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
):
    """OpenStroke57 geometry (open ends + closed-shape mirror half-perimeter slots) with style-separated rescue channels.

    Splits physical contact edges (``has_slot = a_i0 | a_i1 | a_j0 | a_j1``) cleanly by live visual style:
      - ``chan_a = has_slot & same_l1``: same-visual-style 2-End rescue (unpolluted by cross-style background slats)
      - ``chan_b = has_slot & (~same_l1)``: cross-visual-style physical contact (dedicated ``p_cross / m_cross`` &
        ``Layer1EndpointBlock`` Channel B for cross-style short caps & flanges)
      - ``chan_t = ~has_slot``: interior crossings / non-end contacts
    Strictly 8-fold dihedral- and path-reversal-invariant, zero PDF OCG layer usage.
    """
    geo6, geo_ext6, geo_dir4, geo_l1, ep_meta = directed_junction_geometry_v57(b, i, j, kind, x_raw, style=style)
    if i.numel() == 0:
        return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta
    has_slot = ep_meta["chan_a"]
    same_l1 = ep_meta["same_l1"]
    ep_meta.update(
        chan_a=has_slot & same_l1,
        chan_b=has_slot & (~same_l1),
        chan_t=~has_slot,
    )
    return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta


# ---------------------------------------------------------------------------
# 3. Layer1BeliefRefinerV58: Balanced Trunk Gradient + Wide Denoising + Template LOO Belief
# ---------------------------------------------------------------------------


class Layer1BeliefRefinerV58(Layer1BeliefRefinerV57):
    """Balanced-gradient, wide-dynamic-range, template-aware iterative scalar belief refiner (F302).

    Preserves 100% of ``Layer1BeliefRefiner`` / ``Layer1BeliefRefinerV52`` / ``Layer1BeliefRefinerV57`` parameter
    names verbatim and adds only ``tpl_step = Linear(3, 64)`` (zero-init, +256 params -> exact Step-0 parity).
    """

    #: Within masked windows (``trig=True``), probability of also dropping short GT object members
    #: (0.50 * 0.70 = 0.35 overall window share, matching v52-v57 while keeping 100% of ``~trig`` windows clean).
    short_window_p_in_trig = 0.70

    def __init__(
        self,
        dim: int,
        morph_dim: int = 32,
        steps: int = 6,
        sv_iters: int = 16,
        belief_mask_p: float = 0.50,
        *,
        bal_grad_v58: bool = True,
        tpl_belief_v58: bool = True,
        tpl_drop_p: float = 0.25,
    ):
        super().__init__(
            dim=dim,
            morph_dim=morph_dim,
            steps=steps,
            sv_iters=sv_iters,
            belief_mask_p=belief_mask_p,
        )
        self.bal_grad_v58 = bool(bal_grad_v58)
        self.tpl_belief_v58 = bool(tpl_belief_v58)
        self.tpl_drop_p = float(tpl_drop_p)
        if self.tpl_belief_v58:
            self.tpl_step = nn.Linear(3, 64)
            _zero_linear(self.tpl_step)
        else:
            self.tpl_step = None

    def _apply_belief_masking(
        self,
        b0: torch.Tensor,
        b: dict,
        sid: torch.Tensor,
        S: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if not self.bal_grad_v58:
            return super()._apply_belief_masking(b0, b, sid, S)

        B, N = b0.shape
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

            # 2. Structured positive drops (ONLY inside trig windows so ~trig windows stay 100% pos/neg balanced!)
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

            # 3. Short-member masking gated strictly inside trig windows (0.50 * 0.70 = 0.35 overall share)
            drop_short = torch.zeros((B, N), device=dev, dtype=torch.bool)
            if has_oinst and oinst is not None:
                L = b["length"].float()
                pos_oi = pos_m & (oinst >= 0)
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
            # Wide-dynamic-range fake_neg Uniform(-7.5, -0.5) covers real OOD missed-duct z0 (-5.4..-6.5)!
            fake_neg = (-7.5 + 7.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # 4. Wide-range hard-negative FP spikes Uniform(+0.5, +5.5) (5% closed boxes/louvers, 2.5% open bg)
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
            neg_m = (~y) & mask & trig
            p_fp = torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.025))
            spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)
            fake_pos = (0.5 + 5.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            b_corrupted = torch.where(drop_all, fake_neg, torch.where(spike_neg, fake_pos, b0.detach()))

        # Balanced window-level routing OUTSIDE torch.no_grad():
        #   - ~trig windows (50%): 100% pos + 100% neg flow differentiable straight into trunk b0!
        #   -  trig windows (50%): strictly detached pure denoising for the refiner (zero asymmetric bias!)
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

        if self.training and "label" in b:
            b_in_2d, sid_eff, S_eff = self._apply_belief_masking(b0, b, sid, S)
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

        # Congruent CAD template cohort metadata (0 PDF layers, exact dihedral & reversal invariant, 0 syncs)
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

        # Unbiased geometric same-layer_1 EP connected components + compact channel indexing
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
            deg_node = torch.zeros(BN, device=dev, dtype=torch.float32)
            se_dst = se_src = se_wt = den_2e = None
            ce_i = ce_j = ce_w = den_ce = None
            te_i = te_j = te_w = den_te = None
            m_e_mean = m_e_min = m_cross = m_tee = torch.zeros(BN, device=dev, dtype=torch.float32)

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
                se_mean = se_max = se_min = se_mxw = zeros_bn

            if ce_i is not None:
                num_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_ce.index_add_(0, ce_i, ce_w * p_t[ce_j])
                num_ce.index_add_(0, ce_j, ce_w * p_t[ce_i])
                p_cross = torch.where(den_ce > 1e-6, num_ce / den_ce.clamp(min=1e-6), zeros_bn)
            else:
                p_cross = zeros_bn

            if te_i is not None:
                num_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_te.index_add_(0, te_i, te_w * p_t[te_j])
                num_te.index_add_(0, te_j, te_w * p_t[te_i])
                p_tee = torch.where(den_te > 1e-6, num_te / den_te.clamp(min=1e-6), zeros_bn)
            else:
                p_tee = zeros_bn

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

            # (6) Live Congruent CAD Template Cohort LOO Belief (3D, zero-init residual adapter -> exact Step-0 parity!)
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
            ], dim=-1)  # (BN, 31)

            h_step = self.step_mlp(step_in.to(w_step_dtype)) + self.tpl_step(tpl_3d.to(w_step_dtype))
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
# 4. Full OpenStroke58 Model
# ---------------------------------------------------------------------------


class OpenStroke58(OpenStroke57):
    """OpenStroke57 + balanced trunk/refiner gradient & wide denoising + style-separated channels + template LOO belief."""

    def __init__(
        self,
        n_features: int,
        *args,
        bal_grad_v58: bool = True,
        split_chan_v58: bool = True,
        tpl_belief_v58: bool = True,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.bal_grad_v58 = bool(bal_grad_v58)
        self.split_chan_v58 = bool(split_chan_v58)
        self.tpl_belief_v58 = bool(tpl_belief_v58)

        # Upgrade Layer1BeliefRefinerV57 -> Layer1BeliefRefinerV58 (exact weight copy + zero-init tpl_step)
        if (self.bal_grad_v58 or self.tpl_belief_v58) and self.belief_refiner is not None:
            old_ref = self.belief_refiner
            new_ref = Layer1BeliefRefinerV58(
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

        self.config.update(
            arch="openstroke58-poly",
            bal_grad_v58=self.bal_grad_v58,
            split_chan_v58=self.split_chan_v58,
            tpl_belief_v58=self.tpl_belief_v58,
        )

    def _junction_geometry(self, b: dict, links):
        if not self.contact_links and self.split_chan_v58:
            return directed_junction_geometry_v58(b, links[0], links[1], links[2], b["x"], style=self.edge_style)
        return super()._junction_geometry(b, links)

    def _rescue_inputs(self, b: dict, links, link_geo, link_ext, geo_l1, ep_meta):
        if not self.split_chan_v58:
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        if not self.contact_links:
            return links, link_geo, link_ext, geo_l1, ep_meta
        full = flat_links(b, full=True)
        if full is None:
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        g6, ext, _, gl1, meta = directed_junction_geometry_v58(b, full[0], full[1], full[2], b["x"], style=self.edge_style)
        if not self.edge_geo_v2:
            ext = None
        return full, g6, ext, gl1, meta
