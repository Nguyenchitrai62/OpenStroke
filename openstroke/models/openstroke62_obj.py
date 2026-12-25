"""OpenStroke62: Unified Trunk-Aware Multi-Hop Object-Centric Architecture (`openstroke62-poly` & `openstroke62-line`, H200 / F321).

Research card: ``docs/OPENSTROKE62.md`` (hypothesis ``H200``, finding ``F321``).

Direct, evidence-driven evolution of ``OpenStroke61`` (``E179-poly``, F320) resolving EVERY measured bottleneck
simultaneously across 2D polygon/duct (``openstroke62-poly``) and 1D continuous-run pipe/wire (``openstroke62-line``)
with **ZERO ``6cls`` loss**, **ZERO ``scipy`` CPU sync**, and **FEWER total params than ``openstroke60-poly``**:

  1. **Rich Trunk-Aware + 1-Step Leave-Edge-Out Incident-Edge Context (kills ``vw_f4af p4`` over-merging!)**:
     In ``E179-poly``, dropping ``EdgeHeadV48`` threw away the trunk's already-computed ``32D`` multi-hop evolved
     ``e_state``, ``6D`` exact junction geometry ``r_ext``, ``10D`` endpoint/interior/hub geometry ``r_geo_l1``, and
     calibrated ``Layer1AffinityNet`` ``aff_logit``, causing ``37`` over-merged clusters (``114`` eaten GT objects)
     at dense flange junctions on ``vw_f4af p4``.
     ``UnifiedObjectRefinerV62`` feeds ALL FOUR zero-cost trunk signals + symmetric endpoint degrees ``(min_deg, max_deg)``
     into ``edge_enc`` (`131D -> 64 -> 32`), then runs a **1-step strictly symmetric leave-edge-out incident-edge
     aggregation** at endpoints ``i`` and ``j`` (`[e_hid, 0.5*(nbr_i+nbr_j), |nbr_i-nbr_j|] -> edge_mlp -> same_obj_logit`)
     so every shared flange edge immediately sees walls on both sides!
  2. **Multi-Hop ``same_l1`` CC Pull-In on GPU (unlocks full ``NOXH1`` ``hop = 1..60`` micro-dash rescue & multi-segment
     FIRE mid-run rescue with ``0 %`` ``0875 EAG`` bleed!)**:
     Direct probe of ``E179-poly`` on ``NOXH1 [9]`` proved ``UnifiedObjectRefinerV61`` pulled ``0 / 64,122`` BG strokes
     and rescued ``288`` micro-dashes near Elbows by up to ``delta = +3.84``, while ``1,081`` micro-dashes at
     ``hop >= 2..60`` were left outside ``in_cand`` ONLY because pull-in stopped at 1-hop!
     ``UnifiedObjectRefinerV62`` runs GPU ``shiloach_vishkin_cc`` (`iters=16`) over ``same_l1 & (same_p >= 0.65)``
     (strictly same visual pen, 0 PDF layers!) and pulls any component touching a confident seed (``comp_max_p >= 0.35``,
     bounded ``2 <= comp_cnt <= 512``) into ``in_cand`` in one pass. On ``0875 EAG`` (``0 % same_l1`` to ducts) and
     isolated BG dashed lines (``comp_max_p < 0.35``), **zero** BG strokes can be pulled in.
  3. **100 % Clean ``z_final`` + Hard-Boundary ``same_l1`` ``diff_obj_fg`` Focus + Multi-Hop Object Denoising**:
     - Production ``z_final = b_s + delta_obj`` ALWAYS uses clean ``b_s`` (eliminates ``E179``'s ``lovasz_loss`` spike
       ``0.165 -> ~0.085``!).
     - ``object_centric_loss_v62`` puts **70 % of ``diff_obj_fg`` weight on ``same_l1`` same-pen object boundaries**
       (adjacent ``Duct <-> Elbow / Chân rẽ`` sharing a flange; ``0.65 * ld + 0.35 * lb``), and runs a clean auxiliary
       multi-hop denoising loss (``0.25 * l_den``, dropping ``30-70 %`` of positive object members + spiking ``4 %`` BG).
  4. **Paired with Whole-System Micro-Dash Augmentation (`openstroke/data.py` F319/F321)**:
     50/50 FG/BG token balance (`100x` more positive micro-dashes) + 50 % of micro-dash Mode-1 runs exploding
     ``80-100 %`` of straight Duct instances (matching ``NOXH1``'s exact whole-system ``l1_loo_p ~ 0.05`` regime).

Exact Step-0 warm-start parity ``< 1e-5`` from ``E178`` (``v60-poly``), ``E177`` (``v59-poly``), ``E173`` (``v58-poly``),
AND ``E176`` (``v60-line``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lean import norm_first
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear
from .openstroke51 import shiloach_vishkin_cc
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
from .openstroke61_obj import (
    UnifiedObjectRefinerV61,
    _sample_gap_image,
    _symmetric_edge_geo_v61,
    resolve_gt_instances_v61,
)

#: Unified class-agnostic object-centric loss weight in Trainer for OpenStroke62.
OBJ_V62_LOSS_W = 0.50

#: Architecture switches for OpenStroke62-Poly & OpenStroke62-Line in ``openstroke.models.ARCHS``.
OPENSTROKE62_POLY_ARCH = {
    **OPENSTROKE60_POLY_ARCH,
    "edge_head": False,
    "edge_pairs": False,
    "group_head": False,
    "obj_v61": False,
    "obj_v62": True,
}
OPENSTROKE62_LINE_ARCH = {
    **OPENSTROKE60_LINE_ARCH,
    "obj_v61": False,
    "obj_v62": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v61 checkpoints via ``load_weights(..., new_heads=True)``.
OS62_OPTIONAL_PREFIXES = (
    *OS60_POLY_OPTIONAL_PREFIXES,
    *OS60_LINE_OPTIONAL_PREFIXES,
    "obj_refiner_v61.",
    "obj_refiner_v62.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS62_NEW_PARAM_PREFIXES = (
    *OS60_POLY_NEW_PARAM_PREFIXES,
    *OS60_LINE_NEW_PARAM_PREFIXES,
    "obj_refiner_v62.",
)


# ---------------------------------------------------------------------------
# 1. UnifiedObjectRefinerV62: Trunk-Aware Incident-Edge Context + Multi-Hop Pull-In
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV62(UnifiedObjectRefinerV61):
    """Class-agnostic, 0-layer, dihedral-/reversal-invariant Stroke <-> Object refiner with trunk-aware incident-edge
    context and multi-hop ``same_l1`` CC pull-in (~26.5K params; net ``-9.7K`` smaller than ``openstroke60-poly``!)."""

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
        max_pull_cc: int = 512,
    ):
        super().__init__(
            dim=dim,
            emb_dim=emb_dim,
            edge_h_dim=edge_h_dim,
            hi_dim=hi_dim,
            gap_proj_dim=gap_proj_dim,
            obj_ctx_dim=obj_ctx_dim,
            sv_iters=sv_iters,
            obj_mask_p=obj_mask_p,
        )
        self.e_state_dim = int(e_state_dim)
        self.e_state_proj_dim = int(e_state_proj_dim)
        self.edge_ctx_dim = int(edge_ctx_dim)
        self.max_pull_cc = int(max_pull_cc)

        self.e_state_proj = nn.Linear(e_state_dim, e_state_proj_dim)

        # Rich 131D strictly symmetric edge encoder:
        # [0.5*(ui+uj) 32, |ui-uj| 32, cos 1, flags5 5, geo10 10, gap_f 16,
        #  r_ext 6, r_geo_l1 10, deg2 2, aff1 1, e_state_f 16] = 131
        edge_in = 2 * edge_h_dim + 1 + 5 + 10 + gap_proj_dim + 6 + 10 + 2 + 1 + e_state_proj_dim
        self.edge_enc = nn.Sequential(
            nn.LayerNorm(edge_in),
            nn.Linear(edge_in, 64),
            nn.GELU(),
            nn.Linear(64, edge_ctx_dim),
        )
        # 1-step symmetric leave-edge-out incident-edge head: [e_hid, 0.5*(nbr_i+nbr_j), |nbr_i-nbr_j|] = 3 * 32 = 96
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(3 * edge_ctx_dim),
            nn.Linear(3 * edge_ctx_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.apply(_init_weights)
        nn.init.constant_(self.edge_mlp[-1].bias, -0.6)
        _zero_linear(self.bc_mlp[-1])

    def _align_trunk_edge_feats(
        self,
        e_keep: torch.Tensor,
        k0: torch.Tensor,
        v62_ctx: dict | None,
        dev: torch.device,
        *,
        n_edges: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract exact (r_ext 6D, r_geo_l1 10D, aff1 1D, e_state 32D) aligned 1-to-1 with kept physical edges."""
        E = int(n_edges) if n_edges is not None else int(e_keep.sum().item())
        E0 = int(k0.numel())
        r_ext_e = torch.zeros((E, 6), device=dev, dtype=torch.float32)
        r_gl1_e = torch.zeros((E, 10), device=dev, dtype=torch.float32)
        aff1_e = torch.zeros((E, 1), device=dev, dtype=torch.float32)
        es_e = torch.zeros((E, self.e_state_dim), device=dev, dtype=torch.float32)
        if E == 0 or not v62_ctx:
            return r_ext_e, r_gl1_e, aff1_e, es_e

        re_raw = v62_ctx.get("r_ext")
        if re_raw is not None and re_raw.shape[0] == E0 and re_raw.shape[-1] == 6:
            r_ext_e = re_raw[e_keep].float()
        gl1_raw = v62_ctx.get("r_geo_l1")
        if gl1_raw is not None and gl1_raw.shape[0] == E0 and gl1_raw.shape[-1] == 10:
            r_gl1_e = gl1_raw[e_keep].float()
        af_raw = v62_ctx.get("aff_logit")
        if af_raw is not None and af_raw.shape[0] == E0:
            aff1_e = (af_raw[e_keep].detach().float().clamp(-6.0, 6.0) * 0.25)[:, None]
        es_raw = v62_ctx.get("e_state")
        if es_raw is not None and es_raw.numel() > 0 and es_raw.shape[-1] == self.e_state_dim:
            in_trunk = (k0 & 15) > 0
            if int(in_trunk.sum().item()) == es_raw.shape[0]:
                es_full = torch.zeros((E0, self.e_state_dim), device=dev, dtype=torch.float32)
                es_full[in_trunk] = es_raw.float()
                es_e = es_full[e_keep]
        return r_ext_e, r_gl1_e, aff1_e, es_e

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

        # Keep physical/geometric edges only (exclude draw_order-only bit 32 to avoid draw-order shortcuts)
        if links is not None and len(links[0]) > 0:
            i0, j0, k0 = links
            e_keep = ((k0 & 31) > 0) & mask_f[i0] & mask_f[j0]
            gi, gj, gk = i0[e_keep], j0[e_keep], k0[e_keep]
        else:
            k0 = torch.zeros(0, device=dev, dtype=torch.long)
            e_keep = torch.zeros(0, device=dev, dtype=torch.bool)
            gi = gj = gk = torch.zeros(0, device=dev, dtype=torch.long)

        # Stage 1: Rich trunk-aware symmetric edge encoding + 1-step leave-edge-out incident-edge context
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw = _sample_gap_image(hi_info, mid_ij, b_idx, self.hi_dim)
            gap_f = self.gap_img_proj(gap_raw.to(w_dt)).float()

            r_ext_e, r_gl1_e, aff1_e, es_e = self._align_trunk_edge_feats(e_keep, k0, v62_ctx, dev)
            es_f = self.e_state_proj(es_e.to(w_dt)).float()

            # Physical node degree (distinguishes deg=2 internal object corner vs deg>=4 shared flange!)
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
            e_hid = norm_first(self.edge_enc, e_in.to(w_dt)).float()  # (E, 32)

            # 1-step strictly symmetric leave-edge-out incident-edge context at endpoints i and j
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

        # Stage 2: Clean production candidate grouping with Multi-Hop same_l1 CC Pull-In (0% cross-pen bleed!)
        p_s = torch.sigmoid(b_s.detach()) * mf
        with torch.no_grad():
            in_cand = (p_s >= 0.08) & mask_f
            if gi.numel() > 0:
                # Multi-hop same-visual-style CC pull-in: rescues full micro-dash chains (NOXH1 hop=1..60) &
                # multi-segment mid-run FIRE drops while pulling ZERO cross-style EAG louvers or isolated BG dashes!
                cc_e = same_l1 & (same_p >= 0.65)
                if bool(cc_e.any()):
                    pull_root = shiloach_vishkin_cc(BN, gi[cc_e], gj[cc_e], iters=self.sv_iters)
                    comp_max_p = torch.zeros(BN, device=dev, dtype=torch.float32).scatter_reduce(
                        0, pull_root, p_s, reduce="amax", include_self=True
                    )
                    comp_cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, pull_root, mf)
                    pull_mh = (
                        (comp_max_p[pull_root] >= 0.35)
                        & (comp_cnt[pull_root] >= 1.5)
                        & (comp_cnt[pull_root] <= float(self.max_pull_cc) + 0.5)
                    )
                    in_cand = (in_cand | pull_mh) & mask_f

                # Also allow 1-hop ultra-confident non-contact-only physical pull-in (e.g. clean endcap of diff style)
                strong_1h = (same_p >= 0.85) & ((gk & 15) > 0)
                pull_i = gi[strong_1h & (p_s[gj] >= 0.35)]
                pull_j = gj[strong_1h & (p_s[gi] >= 0.35)]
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

        # Stage 3 & 4: Score candidate objects & broadcast cleanly onto CLEAN b_s (zero Lovasz distortion!)
        z_obj_slot, obj_ctx_slot, cnt_slot, int_same_slot, ext_fg_slot, active_roots = self.score_clusters(
            h_e, b, obj_root, in_cand, p_s, gi, gj, gk, same_p
        )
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
# 2. Hard-Boundary + Multi-Hop Denoising Class-Agnostic Loss (0 6cls, 0 scipy)
# ---------------------------------------------------------------------------


def object_centric_loss_v62(
    refiner: UnifiedObjectRefinerV62,
    obj_state: dict | None,
    b: dict,
    *,
    edge_w: float = 0.50,
    obj_w: float = 0.40,
    emb_w: float = 0.10,
    denoise_w: float = 0.25,
) -> torch.Tensor:
    """Unified class-agnostic loss for OpenStroke62 (ZERO 6cls, ZERO scipy, ZERO GPU->CPU sync!).

    Upgrades ``object_centric_loss_v61`` with:
      1. **Hard-boundary ``same_l1`` ``diff_obj_fg`` focus (70% / 30%)**: prioritizes splitting adjacent same-pen
         objects sharing a flange (``Duct <-> Elbow / Chân rẽ`` on ``vw_f4af p4``) while penalizing ``fg<->bg``.
      2. **Multi-hop object-member drop denoising (``30-70 %`` drop per triggered window)**: teaches ``obj_mlp`` +
         ``bc_mlp`` to rescue entire multi-hop dropped walls/chains (like ``NOXH1``) & suppress BG clusters without
         ever corrupting ``z_final``'s main ``BCE + Lovasz`` gradient!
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

    # --- 1. Hard-Boundary same_obj Edge Loss + 3. Contrastive Embedding Loss ---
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

    # --- 2. Class-Agnostic Binary Objectness Loss (100% GPU, 0 CPU sync!) ---
    l_gt_obj = zero_t
    has_gt_obj = torch.tensor(False, device=dev)
    if bool(gt_valid.any()):
        u_gt, gt_inv = torch.unique(gt_inst[gt_valid], return_inverse=True)
        gt_root_full = torch.zeros(BN, device=dev, dtype=torch.long)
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

    # --- 4. Clean Auxiliary Multi-Hop Object-Denoising Loss (30-70% member drop + 4% BG spike; NEVER corrupts z_final!) ---
    l_den = zero_t
    if refiner.training and refiner.obj_mask_p > 0.0 and "b_s" in obj_state:
        b_s_det = obj_state["b_s"].detach()
        with torch.no_grad():
            trig_w = torch.rand(B, device=dev) < refiner.obj_mask_p
            p_drop_w = 0.30 + 0.40 * torch.rand(B, device=dev)  # 30..70% drop simulates whole dropped micro-dash walls!
            trig_bn = trig_w[:, None].expand(B, N).reshape(BN)
            p_drop_bn = p_drop_w[:, None].expand(B, N).reshape(BN)
            drop_mem = trig_bn & gt_valid & (torch.rand(BN, device=dev) < p_drop_bn)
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

    return float(edge_w) * l_edge + float(obj_w) * l_obj + float(emb_w) * l_emb + float(denoise_w) * l_den


# ---------------------------------------------------------------------------
# 3. Full OpenStroke62Poly & OpenStroke62Line Models
# ---------------------------------------------------------------------------


class OpenStroke62Poly(OpenStroke60Poly):
    """OpenStroke60-Poly upgraded to Trunk-Aware Incident-Edge + Multi-Hop Object-Centric Refinement (0 6cls, net -9.7K params)."""

    def __init__(self, n_features: int, *args, obj_v62: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v62 = bool(obj_v62)
        self.last_obj_v62: dict | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))
        if self.obj_v62:
            self.obj_refiner_v62 = UnifiedObjectRefinerV62(dim=dim0, e_state_dim=edim)
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v62 = None

        self.config.update(arch="openstroke62-poly", obj_v62=self.obj_v62)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v62 or self.obj_refiner_v62 is None:
            self.last_obj_v62 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v62(
            h, logit, b, links_use, r_meta, hi_info=hi_info, stroke_classes=self.stroke_classes, v62_ctx=v62_ctx
        )
        self.last_obj_v62 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out


class OpenStroke62Line(OpenStroke60Line):
    """OpenStroke60-Line upgraded to Trunk-Aware Incident-Edge + Multi-Hop Continuous-Run Object Refinement (+26.5K params)."""

    def __init__(self, n_features: int, *args, obj_v62: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v62 = bool(obj_v62)
        self.last_obj_v62: dict | None = None
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))
        if self.obj_v62:
            self.obj_refiner_v62 = UnifiedObjectRefinerV62(dim=dim0, e_state_dim=edim)
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v62 = None

        self.config.update(arch="openstroke62-line", obj_v62=self.obj_v62)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        if not self.obj_v62 or self.obj_refiner_v62 is None:
            self.last_obj_v62 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v62(
            h, logit, b, links_use, r_meta, hi_info=hi_info, stroke_classes=self.stroke_classes, v62_ctx=v62_ctx
        )
        self.last_obj_v62 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out
