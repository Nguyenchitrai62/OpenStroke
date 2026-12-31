"""OpenStroke69-Poly: Two-Phase Clean-Graph Neural 2D CAD B-Rep Network (`openstroke69-poly`, docs/OPENSTROKE69.md, H207 / F367).

Evidence-driven evolution of ``OpenStroke68-Poly`` (`E190`, `89.50%` Val-13 vs `E180 + Micro-Suite v3.1` `94.51%`),
closing EVERY causally measured bottleneck so ONE single neural `.pt` checkpoint (`~40 MB` fp16, `0` HGB) surpasses
the legacy `E180 + Micro-Suite v3.1` stack on standard HVAC drawings while retaining full international/Revit
generalization (`HVAC_legend_10`):

  1. **Clean Class-Agnostic Stage 1 (`OpenStroke66Poly` + `facing_links`, NO `obj_v67` shared-stroke conflict)**:
     Forensic trace across `E180 -> E188 -> E189 -> E190` proved that `E189`'s per-stroke multi-class `obj_v67`
     head (which forced contradictory single-class labels onto shared flanges touching 2 different classes) plus
     harsh `heavy_pen=0.35 / pale_fg=0.25` dropped `vw_f4af` stroke recall from `97.5% -> 93.8% (E188) -> 88.5% (E189)`.
     `OpenStroke69Poly` inherits cleanly from `OpenStroke66Poly` (`drop_cad_packing=True`, `corridor_v66=True`,
     `dedup_coincident=True`), adds only zero-init `facing_enc` (+1.3K params) for un-flanged Revit corridors,
     detaches Stage-2 gradients from the Stage-1 trunk (zero destructive tug-of-war!), and uses calibrated
     `heavy_pen=0.20, pale_fg=0.10`. Bit-exact Step-0 parity (`max|dz_s1| < 1e-5`) from `E188` (`openstroke66-poly`)!
  2. **Rich 76D Strictly `D_4`-Invariant Pure-CAD Node Features + Dedicated Binary Objectness Head (`fg_head_1`)**:
     Replaces `v68`'s crude 28D geometry with full vectorized `hf.FEATURES_63` (interior unpicked/picked ink ratios,
     `ink_density_ratio`, `stroke_cov_frac`, `SCALE_REL_6`, `V19_TOPO_12`) + 13D exact v69 morphology (`v_fan`,
     `x_diag`, vertex-count-invariant `taper_any` / `asym_any`, reflex/bevel corners, `is_open`) and separates
     calibrated binary objectness (`fg_head_1`, zero rare-class distortion) from fine-grained class logits (`cls_head_1`).
  3. **Upgraded 20D Strictly Antisymmetric Overlap Head (`ov_head`: `12D sym + 8D anti`)**:
     Injects `is_nested`, `is_crossing_ortho`, `picked_ink_in_diff`, and exact Orphan-Parent remainder coverage
     `rem_cov_a/b` directly into the antisymmetric `[KEEP_BOTH, A_WINS, B_WINS]` overlap resolver.
  4. **Two-Phase Clean-Graph Neural Refinement (`PolyCleanRefineStage`, 2x `PolyGraphLayer` AFTER NMS — Neural `M5`!)**:
     In `v68`, all graph layers ran BEFORE NMS on a graph contaminated by dead background pockets and nested splits.
     Phase 2B runs strictly on the surviving post-NMS clean subgraph (`E_adj_clean` ONLY!), computes exact 14D
     GPU clean-graph port & connected-component topology (`clean_deg`, `clean_end_match_cnt`, `clean_sidewall_tap`,
     `clean_end_width_ratio`, `clean_cc_size`, `clean_cc_max_aspect`, `clean_is_isolated`), and outputs zero-init
     residual refinements `(delta_cls, delta_fg)` — lifting `Tee`, `Elbow vuông`, `Reducer`, and rejecting isolated
     stray background boxes with **0 HGB**.

Total new parameters over ``OpenStroke66-Poly`` (`17.61M`, for `K_obj = 8`): **~1.54M (+8.7%, `~19.15M` total,
`~38.5 MB` fp16 deploy)**, strictly `D_4`-, path-reversal-, `a <-> b` antisymmetric, `0`-PDF-layer, and `0`-HGB.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .image_branch import FPN_DIM
from .lean import by_links, norm_first, scatter_sum
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear
from .openstroke51 import exact_endpoints_from_pts, grad_ckpt_max_on, maybe_checkpoint, shiloach_vishkin_cc
from .openstroke63_obj import gpu_same_style_dash_links, object_centric_loss_v63
from .openstroke64_obj import _build_full_polylines_v64, _closest_endpoints_v64
from .openstroke65_obj import _junction_and_pair_v65
from .openstroke66_obj import (
    OBJ_V66_LOSS_W,
    OPENSTROKE66_POLY_ARCH,
    OS66_NEW_PARAM_PREFIXES,
    OS66_OPTIONAL_PREFIXES,
    REG_V66_LOSS_W,
    OpenStroke66Poly,
    UnifiedObjectRefinerV66,
)
from .openstroke67_obj import (
    FACING_EDGE_BIT,
    _facing_edge_features_v67,
    gpu_facing_parallel_links,
)
from .openstroke68_poly import (
    POLY_ROI_N,
    PolyGraphLayer,
    SymRoI5x5,
    _sqrt_balanced_focal_ce,
)

# Pure tensor-dimension constants matching ``openstroke.poly_brep_v69`` (torch-only import hygiene: never pull
# shapely / hvac_faces at module import time on stroke-only models).
POLY69_GEO_DIM = 76
POLY69_ADJ_DIM = 12
POLY69_OV_SYM_DIM = 12
POLY69_OV_ANTI_DIM = 8
POLY69_OV_DIM = POLY69_OV_SYM_DIM + POLY69_OV_ANTI_DIM  # 20
POLY69_CLEAN_TOPO_DIM = 14

# Indices inside poly_geo[:, :76] needed inside GPU forward without importing hvac_faces
_GEO69_ASP_COL = 3
_GEO69_V_FAN_COL = 63
_GEO69_X_DIAG_COL = 64
_GEO69_IS_OPEN_COL = 69
_GEO69_LARGE_COLS = (
    3, 6, 10, 12, 14, 15, 16, 18, 19, 20, 21, 22, 24, 27, 28,
    32, 36, 42, 45, 46, 47, 50, 53, 60, 61, 62,
)

#: Weight of Stage-2 two-phase B-Rep loss in Trainer.
POLY_V69_LOSS_W = 0.90

#: Architecture switches for OpenStroke69-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE69_POLY_ARCH = {
    **OPENSTROKE66_POLY_ARCH,
    "facing_links": True,
    "obj_classes": 0,      # auto-inferred dynamically from dataset manifest.json["obj_class_names"] / ocls
    "poly_v69": True,
}

#: Optional state-dict prefixes for seamless warm-start from E188 (v66), E180 (v62), E189 (v67), E190 (v68).
OS69_OPTIONAL_PREFIXES = (
    *OS66_OPTIONAL_PREFIXES,
    "obj_refiner_v66.facing_enc.",
    "poly_head_v69.",
)

#: Newly initialized parameter prefixes receiving elevated LR in ``trainer.param_groups``.
OS69_NEW_PARAM_PREFIXES = (
    "obj_refiner_v66.facing_enc.",
    "poly_head_v69.",
)


# ---------------------------------------------------------------------------
# 1. Stage-1 Class-Agnostic Object Refiner + Zero-Init Facing Corridor Links
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV69(UnifiedObjectRefinerV66):
    """Class-agnostic ``UnifiedObjectRefinerV66`` + zero-init ``facing_enc`` for un-flanged Revit corridors.

    Keeps the exact attribute structure of ``UnifiedObjectRefinerV66`` (stored on ``model.obj_refiner_v66``)
    so ``E188`` (`openstroke66-poly`) weights load 100% directly with bit-exact Step-0 parity and ZERO
    contradictory per-stroke multi-class gradients on shared flanges.
    """

    def __init__(self, *args, facing_links: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.facing_links = bool(facing_links)
        # Zero-init 6D facing-corridor residual into edge_enc hidden dim (1,292 params)
        self.facing_enc = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, self.edge_ctx_dim),
        )
        self.facing_enc.apply(_init_weights)
        _zero_linear(self.facing_enc[-1])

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
        """Same exact math as ``UnifiedObjectRefinerV66`` plus zero-init facing links when ``facing_links=True``."""
        if not self.facing_links:
            return super().forward(
                h, z_stroke, b, links, ep_meta,
                hi_info=hi_info, stroke_classes=stroke_classes, v62_ctx=v62_ctx, z_stage1=z_stage1,
            )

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

        p_s = torch.sigmoid(b_s.detach()) * mf
        p_s1 = torch.sigmoid(b_s1.detach()) * mf
        p_seed = torch.maximum(p_s, p_s1)

        n_extra = 0
        if self.dash_bridge and BN >= 2:
            from .openstroke48 import live_visual_style_ids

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
                        n_d = int(ba.numel())
                        n_extra += n_d
                        gi = torch.cat([gi, ba], dim=0)
                        gj = torch.cat([gj, bb], dim=0)
                        gk = torch.cat([gk, torch.full((n_d,), 2, device=dev, dtype=gk.dtype)], dim=0)

        # Sync-free GPU parallel-facing & concentric-arc corridor links (FACING_EDGE_BIT = 64)
        ep0_all = ep1_all = abs_pts_all = None
        if BN >= 2:
            with torch.no_grad():
                ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
                ep0_all = ep0_t.reshape(BN, 2)
                ep1_all = ep1_t.reshape(BN, 2)
                abs_pts_all = (b["xy0"][:, :, None, :] + b["pts"]).reshape(BN, b["pts"].shape[2], 2)
                fa, fb = gpu_facing_parallel_links(b, p_seed, mask_f, ep0=ep0_all, ep1=ep1_all, abs_pts=abs_pts_all)
                if fa.numel() > 0:
                    if gi.numel() > 0:
                        exist_k = torch.minimum(gi, gj) * BN + torch.maximum(gi, gj)
                        new_k = torch.minimum(fa, fb) * BN + torch.maximum(fa, fb)
                        is_new = ~torch.isin(new_k, exist_k)
                        fa, fb = fa[is_new], fb[is_new]
                    if fa.numel() > 0:
                        n_f = int(fa.numel())
                        n_extra += n_f
                        gi = torch.cat([gi, fa], dim=0)
                        gj = torch.cat([gj, fb], dim=0)
                        gk = torch.cat([gk, torch.full((n_f,), FACING_EDGE_BIT, device=dev, dtype=gk.dtype)], dim=0)

        from .openstroke61_obj import _sample_gap_image, _symmetric_edge_geo_v61

        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            is_facing = (gk & FACING_EDGE_BIT) > 0
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")

            with torch.no_grad():
                if ep0_all is None:
                    ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
                    ep0_all = ep0_t.reshape(BN, 2)
                    ep1_all = ep1_t.reshape(BN, 2)
                    abs_pts_all = (b["xy0"][:, :, None, :] + b["pts"]).reshape(BN, b["pts"].shape[2], 2)
                poly, _, _, _, _ = _build_full_polylines_v64(b, ep0_all, ep1_all)
                qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0_all, ep1_all, gi, gj)
                junc_pair12, _ = _junction_and_pair_v65(
                    b, ep0_all, ep1_all, poly, qa, qb, gap, w_i0, w_i1, w_j0, w_j1, gi, gj
                )
                face_feat6, corr_mid = _facing_edge_features_v67(b, ep0_all, ep1_all, abs_pts_all, gi, gj, is_facing)
                sample_mid = torch.where(is_facing[:, None], corr_mid, mid_ij)

            gap_raw = _sample_gap_image(hi_info, sample_mid, b_idx, self.hi_dim)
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

            facing_f = is_facing.float()[:, None]

            def hidden(s, h_e, emb, gap_f, es_f):   # the widest table of this block: 131 columns per link
                i, j = gi[s], gj[s]
                ui, uj = h_e.index_select(0, i).float(), h_e.index_select(0, j).float()
                cos_ij = (emb.index_select(0, i) * emb.index_select(0, j)).sum(dim=-1, keepdim=True)
                e_in = torch.cat(
                    [0.5 * (ui + uj), (ui - uj).abs(), cos_ij, flags5[s], geo10[s], gap_f[s], r_ext_e[s], r_gl1_e[s], deg2[s], aff1_e[s],
                     es_f[s]],
                    dim=-1,
                )
                e_hid = norm_first(self.edge_enc, e_in.to(w_dt)).float()
                e_hid = e_hid + norm_first(self.junc_enc, junc_pair12[s].to(w_dt)).float()
                return e_hid + self.facing_enc(face_feat6[s].to(w_dt)).float() * facing_f[s]

            e_hid = by_links(self, hidden, len(gi), h_e, emb, gap_f, es_f)
            node_sum = scatter_sum(e_hid, gi, BN) + scatter_sum(e_hid, gj, BN)

            def logits(s, e_hid, node_sum):         # leave-one-link-out mean of the neighbours at both ends
                e, a, c = e_hid[s], di[s], dj[s]
                nbr_i = ((node_sum.index_select(0, gi[s]) - e) / (a - 1.0).clamp(min=1.0)[:, None]) * (a > 1.5).float()[:, None]
                nbr_j = ((node_sum.index_select(0, gj[s]) - e) / (c - 1.0).clamp(min=1.0)[:, None]) * (c > 1.5).float()[:, None]
                ctx_in = torch.cat([e, 0.5 * (nbr_i + nbr_j), (nbr_i - nbr_j).abs()], dim=-1)
                return norm_first(self.edge_mlp, ctx_in.to(w_dt)).float().squeeze(-1)

            same_obj_logit = by_links(self, logits, len(gi), e_hid, node_sum)
            same_p = torch.sigmoid(same_obj_logit.detach())
        else:
            same_l1 = torch.zeros(0, device=dev, dtype=torch.bool)
            same_obj_logit = torch.zeros(0, device=dev, dtype=torch.float32)
            same_p = same_obj_logit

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

                strong_1h = (same_p >= 0.85) & ((gk & (15 | FACING_EDGE_BIT)) > 0)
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
        }
        return z_final, obj_state


# ---------------------------------------------------------------------------
# 2. GPU Clean-Graph Port & Network Topology (14D, strictly D4-invariant, 0 CPU sync!)
# ---------------------------------------------------------------------------


def _compute_clean_graph_topo_gpu(
    n_clean: int,
    c_src: torch.Tensor,
    c_dst: torch.Tensor,
    c_adj_f: torch.Tensor,
    p_fg_clean: torch.Tensor,
    geo_clean: torch.Tensor,
) -> torch.Tensor:
    """Compute 14D strictly ``D_4``-invariant clean-graph port & CC topology on GPU strictly over surviving objects.

    Note on ``adj_feat`` (12D) columns from ``build_poly_brep_graph_v69`` for directed edge ``u -> v`` (``c_src -> c_dst``):
      col 3: ``ax_cos``, col 4: ``ss_rat = log(short_v/short_u)/3``, col 6: ``ar_rat = log(area_v/area_u)/4``,
      col 10: ``is_end``, col 11: ``is_side`` (1 when ``u`` taps into ``v``'s wider sidewall).
    Therefore for destination node ``dst = v`` aggregating incoming edges from neighbors ``u = src``:
      - ``ss_u / ss_v = exp(-3 * col4)`` (relative short side of neighbor ``u`` vs ``dst``)
      - ``ar_u / ar_v = exp(-4 * col6)`` (relative area of neighbor ``u`` vs ``dst``)
      - ``col 10 == 1``: flush width-matched end neighbor!
      - ``col 11 == 1``: neighbor ``u`` taps into ``dst``'s wider sidewall (`is_tapped_by_smaller`)!
      - outgoing ``u -> v`` with ``col 11 == 1`` means ``u`` itself is a sidewall tap (`sidewall_tap_cnt`)!
    """
    dev = p_fg_clean.device
    out = torch.zeros((n_clean, POLY69_CLEAN_TOPO_DIM), device=dev, dtype=torch.float32)
    if n_clean == 0:
        return out

    deg = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    end_cnt = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    side_out_cnt = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    side_in_cnt = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    coax_cnt = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    ortho_cnt = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    end_ss_min = torch.full((n_clean,), 1e6, device=dev, dtype=torch.float32)
    end_ss_max = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    ar_nb_max = torch.full((n_clean,), -4.0, device=dev, dtype=torch.float32)
    ar_nb_min = torch.full((n_clean,), 4.0, device=dev, dtype=torch.float32)
    pfg_nb_sum = torch.zeros(n_clean, device=dev, dtype=torch.float32)
    pfg_nb_max = torch.zeros(n_clean, device=dev, dtype=torch.float32)

    if c_src.numel() > 0:
        ones = torch.ones(c_src.numel(), device=dev, dtype=torch.float32)
        deg.index_add_(0, c_dst, ones)

        ax_cos = c_adj_f[:, 3].float()
        ss_rat_u_vs_v = (-c_adj_f[:, 4].float()).clamp(-1.0, 1.0)
        ar_rat_u_vs_v = (-c_adj_f[:, 6].float()).clamp(-1.0, 1.0)
        is_end = (c_adj_f[:, 10].float() > 0.5).float()
        is_side = (c_adj_f[:, 11].float() > 0.5).float()

        end_cnt.index_add_(0, c_dst, is_end)
        # c_src -> c_dst with is_side=1 means c_src taps perpendicularly into c_dst's wider sidewall
        side_out_cnt.index_add_(0, c_src, is_side)
        side_in_cnt.index_add_(0, c_dst, is_side)
        coax_cnt.index_add_(0, c_dst, (ax_cos >= 0.85).float())
        ortho_cnt.index_add_(0, c_dst, (ax_cos <= 0.25).float())

        # Width ratio among end-matched neighbors (e.g. Reducer has 2 end neighbors of different widths!)
        end_m = is_end > 0.5
        if bool(end_m.any()):
            ed = c_dst[end_m]
            rel_ss = torch.exp((3.0 * ss_rat_u_vs_v[end_m]).clamp(-3.0, 3.0))
            end_ss_min.scatter_reduce_(0, ed, rel_ss, reduce="amin", include_self=True)
            end_ss_max.scatter_reduce_(0, ed, rel_ss, reduce="amax", include_self=True)

        ar_nb_max.scatter_reduce_(0, c_dst, ar_rat_u_vs_v, reduce="amax", include_self=True)
        ar_nb_min.scatter_reduce_(0, c_dst, ar_rat_u_vs_v, reduce="amin", include_self=True)

        psrc = p_fg_clean[c_src].float()
        pfg_nb_sum.index_add_(0, c_dst, psrc)
        pfg_nb_max.scatter_reduce_(0, c_dst, psrc, reduce="amax", include_self=True)

        # Fast GPU connected components on the surviving clean graph (exact CC size + max aspect ratio!)
        cc_root = shiloach_vishkin_cc(n_clean, c_src, c_dst, iters=8)
        cc_size = torch.zeros(n_clean, device=dev, dtype=torch.float32).index_add_(
            0, cc_root, torch.ones(n_clean, device=dev, dtype=torch.float32)
        )[cc_root]
        asp = geo_clean[:, _GEO69_ASP_COL].float().clamp(0.0, 20.0)
        cc_max_asp = torch.zeros(n_clean, device=dev, dtype=torch.float32).scatter_reduce(
            0, cc_root, asp, reduce="amax", include_self=True
        )[cc_root]
    else:
        cc_size = torch.ones(n_clean, device=dev, dtype=torch.float32)
        cc_max_asp = geo_clean[:, _GEO69_ASP_COL].float().clamp(0.0, 20.0)

    has_nb = deg > 0.5
    has_2end = end_cnt >= 1.5
    end_w_ratio = torch.where(
        has_2end,
        (end_ss_min / end_ss_max.clamp(min=1e-4)).clamp(0.0, 1.0),
        torch.ones(n_clean, device=dev, dtype=torch.float32),
    )

    out[:, 0] = torch.log1p(deg) / 2.5
    out[:, 1] = (~has_nb).float()
    out[:, 2] = (end_cnt / 4.0).clamp(0.0, 2.0)
    out[:, 3] = (side_out_cnt / 3.0).clamp(0.0, 2.0)
    out[:, 4] = (side_in_cnt > 0.5).float()
    out[:, 5] = (coax_cnt / 3.0).clamp(0.0, 2.0)
    out[:, 6] = (ortho_cnt / 3.0).clamp(0.0, 2.0)
    out[:, 7] = end_w_ratio
    out[:, 8] = torch.where(has_nb, ar_nb_max, torch.zeros_like(ar_nb_max))
    out[:, 9] = torch.where(has_nb, ar_nb_min, torch.zeros_like(ar_nb_min))
    out[:, 10] = torch.where(has_nb, pfg_nb_sum / deg.clamp(min=1.0), torch.zeros_like(pfg_nb_sum))
    out[:, 11] = pfg_nb_max
    out[:, 12] = torch.log1p(cc_size) / 4.0
    out[:, 13] = torch.log1p(cc_max_asp) / 3.0
    return out


# ---------------------------------------------------------------------------
# 3. PolyBRepHeadV69: Two-Phase Multimodal Clean-Graph Neural B-Rep Head
# ---------------------------------------------------------------------------


def transfer_poly_classes_v69(
    state: dict[str, torch.Tensor],
    src_names: list[str] | tuple[str, ...],
    dst_names: list[str] | tuple[str, ...],
    poly_dim: int,
) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
    """Carry a trained polygon head over to another class list, by class NAME -> ``(state, kept names, new names)``.

    Only the rows / columns that belong to one class change: a class present in both lists keeps what it learned wherever it
    sits, a new class starts from zero evidence. Everything that is not class-specific (outline, image, neighbours, objectness,
    overlap) is kept as is. Before v0.69.6 another class count threw the whole head away, and another list of the same length
    kept the old meanings under the new names.
    """
    pre = "poly_head_v69."
    low = {str(n).strip().lower(): i for i, n in enumerate(src_names)}
    ks, kd, d = len(src_names), len(dst_names), int(poly_dim)
    src_of = [0] + [low.get(str(n).strip().lower(), -1) for n in dst_names[1:]]
    kept = [str(n) for n, i in zip(dst_names[1:], src_of[1:]) if i > 0]
    new = [str(n) for n, i in zip(dst_names[1:], src_of[1:]) if i <= 0]

    def pick(v: torch.Tensor, dim: int, blocks: list[tuple[int, bool]], fill: float = 0.0) -> torch.Tensor:
        parts, at = [], 0
        for size, is_cls in blocks:
            b = v.narrow(dim, at, size)
            at += size
            if is_cls:
                shape = list(v.shape)
                shape[dim] = 1
                b = torch.cat([b.narrow(dim, i, 1) if i >= 0 else v.new_full(shape, fill) for i in src_of], dim=dim)
            parts.append(b)
        if at < v.shape[dim]:
            parts.append(v.narrow(dim, at, v.shape[dim] - at))
        return torch.cat(parts, dim=dim)

    out = dict(state)
    rows = [(ks, True)]
    for name in ("cls_head_1.2", "cls_delta_2b.2", "geo_skip.5"):
        for part in ("weight", "bias"):
            k = f"{pre}{name}.{part}"
            if k in out:
                out[k] = pick(out[k], 0, rows)
    cols = {
        "ov_sym_mlp": [(2 * d, False), (ks, True), (ks, True)],      # mean, |diff| | mean probs, |diff| probs | ...
        "ov_dir_mlp": [(3 * d, False), (ks, True), (ks, True)],      # a, b, a - b | probs of a, of b | ...
        "clean_in_proj": [(d, False), (ks, True)],                   # node | probs | ...
    }
    for name, blocks in cols.items():
        for part, dim, fill in (("0.weight", 0, 1.0), ("0.bias", 0, 0.0), ("1.weight", 1, 0.0)):
            k = f"{pre}{name}.{part}"
            if k in out:
                out[k] = pick(out[k], dim, blocks, fill)
    assert kd == len(src_of)
    return out, kept, new


BELIEF_SWAP_POS = 0.15   # share of true objects shown with the stroke evidence of a background face
BELIEF_SWAP_NEG = 0.30   # share of background faces shown with the stroke evidence of a true object


@torch.no_grad()
def _belief_swap_index(y_cls: torch.Tensor, p_pos: float = BELIEF_SWAP_POS, p_neg: float = BELIEF_SWAP_NEG) -> torch.Tensor:
    """Row index that hands some faces the Stage-1 evidence (stroke features and scores) of a face of the other kind.

    On training pages Stage 1 is almost always right, so the head learned "low stroke score = background" and ignored the
    shape: E191 rejected ducts whose outline matched the label exactly because their strokes scored 0.04-0.22, and accepted
    note tags whose strokes scored high. Outline, image and neighbours stay the face's own, and so does the label.
    """
    idx = torch.arange(y_cls.numel(), device=y_cls.device)
    pos, neg = torch.nonzero(y_cls > 0).flatten(), torch.nonzero(y_cls == 0).flatten()
    if pos.numel() == 0 or neg.numel() == 0:
        return idx
    r = torch.rand(y_cls.numel(), device=y_cls.device)
    sp, sn = pos[r[pos] < p_pos], neg[r[neg] < p_neg]
    out = idx.clone()
    out[sp] = neg[torch.randint(neg.numel(), (sp.numel(),), device=y_cls.device)]
    out[sn] = pos[torch.randint(pos.numel(), (sn.numel(),), device=y_cls.device)]
    return out


class PolyBRepHeadV69(nn.Module):
    """Two-phase neural closed-polygon B-Rep head (`~1.54M` params for `K_obj = 8`, 0 HGB).

    Phase 2A (Full Candidate Graph, `3 x PolyGraphLayer`):
      - Fuses multi-membership boundary strokes (`69D`), interior strokes (`35D`), strictly `D_4`-invariant
        `SymRoI5x5` (`/2 hi_map` + `/4 fpn_map`, `64D`), and rich `76D` pure-CAD B-Rep descriptor (`96D`).
      - Predicts dedicated binary objectness `fg_logit_1`, dynamic `K_obj`-class `cls_logits_1`, continuous
        `iou_pred`, and strictly antisymmetric `20D`-feature `ov_logits [KEEP_BOTH, A_WINS, B_WINS]`.

    Phase 2B (Clean Surviving Graph AFTER NMS, `2 x PolyGraphLayer` — 100% Neural `M5`!):
      - Operates strictly on surviving clean objects & clean shared-flange edges `E_adj_clean` (zero dead
        background or nested duplicate contamination!).
      - Computes 14D GPU clean-graph port & CC topology (`_compute_clean_graph_topo_gpu`) and outputs
        zero-init residual refinements `cls_logits_2 = cls_logits_1 + delta_cls`, `fg_logit_2 = fg_logit_1 + delta_fg`.
    """

    def __init__(
        self,
        stroke_dim: int = 64,
        obj_classes: int = 8,
        poly_dim: int = 128,
        depth_2a: int = 3,
        depth_2b: int = 2,
        heads: int = 4,
        hi_dim: int = 32,
        fpn_dim: int = FPN_DIM,
        drop_path: float = 0.10,
        geo_skip: bool = False,
    ):
        super().__init__()
        self.stroke_dim = int(stroke_dim)
        self.obj_classes = max(int(obj_classes), 2)
        self.poly_dim = int(poly_dim)

        self.bdry_proj = nn.Linear(2 * self.stroke_dim, 64)
        self.int_proj = nn.Linear(self.stroke_dim, 32)
        self.sym_roi = SymRoI5x5(hi_dim=hi_dim, fpn_dim=fpn_dim, sub_dim=16, out_dim=64)
        self.geo_enc = nn.Sequential(
            nn.LayerNorm(POLY69_GEO_DIM),
            nn.Linear(POLY69_GEO_DIM, 96),
            nn.GELU(),
            nn.Linear(96, 96),
            nn.GELU(),
        )

        # Node fusion: bdry(64) + b_prob(5) + int(32) + i_stat(3) + roi(64) + geo(96) = 264
        in_dim = 64 + 5 + 32 + 3 + 64 + 96
        self.node_enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )

        # Phase 2A edge encoders (self + E_adj 12D + E_ov 20D)
        self.self_edge_emb = nn.Parameter(torch.zeros(1, self.poly_dim))
        self.adj_enc = nn.Sequential(
            nn.LayerNorm(POLY69_ADJ_DIM),
            nn.Linear(POLY69_ADJ_DIM, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )
        self.ov_enc = nn.Sequential(
            nn.LayerNorm(POLY69_OV_DIM),
            nn.Linear(POLY69_OV_DIM, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )

        self.layers_2a = nn.ModuleList(
            [
                PolyGraphLayer(dim=self.poly_dim, heads=heads, ffn_dim=2 * self.poly_dim, drop_path=drop_path)
                for _ in range(int(depth_2a))
            ]
        )
        self.norm_2a = nn.LayerNorm(self.poly_dim)

        # Phase 2A Heads: dedicated calibrated binary fg_head_1 + dynamic cls_head_1 + iou_head + antisymmetric ov_head
        self.fg_head_1 = nn.Sequential(
            nn.Linear(self.poly_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.cls_head_1 = nn.Sequential(
            nn.Linear(self.poly_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.obj_classes),
        )
        self.iou_head = nn.Sequential(
            nn.Linear(self.poly_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Strictly antisymmetric 20D overlap resolver [KEEP_BOTH, A_WINS, B_WINS]
        ov_sym_in = 2 * self.poly_dim + 2 * self.obj_classes + 4 + POLY69_OV_SYM_DIM
        self.ov_sym_mlp = nn.Sequential(
            nn.LayerNorm(ov_sym_in),
            nn.Linear(ov_sym_in, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        ov_dir_in = 3 * self.poly_dim + 2 * self.obj_classes + 4 + POLY69_OV_DIM
        self.ov_dir_mlp = nn.Sequential(
            nn.LayerNorm(ov_dir_in),
            nn.Linear(ov_dir_in, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Phase 2B: Clean-Graph Post-NMS Neural Refinement (strictly on surviving objects & E_adj_clean!)
        clean_in_dim = self.poly_dim + self.obj_classes + 2 + POLY69_CLEAN_TOPO_DIM + 2
        self.clean_in_proj = nn.Sequential(
            nn.LayerNorm(clean_in_dim),
            nn.Linear(clean_in_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )
        self.clean_self_emb = nn.Parameter(torch.zeros(1, self.poly_dim))
        self.clean_adj_enc = nn.Sequential(
            nn.LayerNorm(POLY69_ADJ_DIM),
            nn.Linear(POLY69_ADJ_DIM, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )
        self.layers_2b = nn.ModuleList(
            [
                PolyGraphLayer(dim=self.poly_dim, heads=heads, ffn_dim=2 * self.poly_dim, drop_path=drop_path)
                for _ in range(int(depth_2b))
            ]
        )
        self.norm_2b = nn.LayerNorm(self.poly_dim)

        # Zero-init residual refinement heads (at Step-0, Phase 2B = exact identity on Phase 2A!)
        self.cls_delta_2b = nn.Sequential(
            nn.Linear(self.poly_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.obj_classes),
        )
        self.fg_delta_2b = nn.Sequential(
            nn.Linear(self.poly_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # v0.69.5 (F371): outline-only class + objectness evidence, added to the Phase-2A logits. After three rounds of
        # neighbour attention the node forgets its own shape: E191 named 85 % of the Tees it kept, while a 96-96 MLP on these
        # 76 outline features names 94 %. Trained by its own loss term as well; zero output at step 0 (exact E191 parity).
        self.geo_skip = (
            nn.Sequential(
                nn.LayerNorm(POLY69_GEO_DIM),
                nn.Linear(POLY69_GEO_DIM, 96),
                nn.GELU(),
                nn.Linear(96, 96),
                nn.GELU(),
                nn.Linear(96, self.obj_classes + 1),
            )
            if geo_skip
            else None
        )

        self.apply(_init_weights)
        if self.geo_skip is not None:
            nn.init.zeros_(self.geo_skip[-1].weight)
            nn.init.zeros_(self.geo_skip[-1].bias)
        # Re-zero the residual head output layers after _init_weights
        nn.init.zeros_(self.cls_delta_2b[-1].weight)
        nn.init.zeros_(self.cls_delta_2b[-1].bias)
        nn.init.zeros_(self.fg_delta_2b[-1].weight)
        nn.init.zeros_(self.fg_delta_2b[-1].bias)
        nn.init.normal_(self.self_edge_emb, std=0.02)
        nn.init.normal_(self.clean_self_emb, std=0.02)

    @staticmethod
    def _compress_geo(geo: torch.Tensor) -> torch.Tensor:
        out = geo.float().clone()
        if out.shape[0] == 0:
            return out
        for c in _GEO69_LARGE_COLS:
            if c < out.shape[1]:
                v = out[:, c]
                out[:, c] = torch.sign(v) * torch.log1p(v.abs())
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)

    def forward_phase2a(
        self,
        h_stroke: torch.Tensor,
        prob_stroke: torch.Tensor,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        poly_data: dict[str, torch.Tensor],
        *,
        n_batch: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Run Phase 2A over all M candidate polygons -> ``(u_2a, fg_logit_1, cls_logits_1, iou_pred, ov_logits, geo_raw)``."""
        dev = h_stroke.device
        geo_raw = poly_data["p68_geo"].to(dev, non_blocking=True).float()
        M = int(geo_raw.shape[0])
        if M == 0:
            z = self.cls_head_1[-1].weight.sum() * 0.0
            return {
                "u_2a": z.new_zeros((0, self.poly_dim), dtype=torch.float32),
                "fg_logit_1": z.new_zeros((0,), dtype=torch.float32),
                "cls_logits_1": z.new_zeros((0, self.obj_classes), dtype=torch.float32),
                "iou_pred": z.new_zeros((0,), dtype=torch.float32),
                "ov_logits": z.new_zeros((0, 3), dtype=torch.float32),
                "geo_raw": geo_raw,
                "b_idx": z.new_zeros((0,), dtype=torch.long),
                "adj_ij": z.new_zeros((0, 2), dtype=torch.long),
                "adj_f": z.new_zeros((0, POLY69_ADJ_DIM), dtype=torch.float32),
            }

        roi_xy = poly_data["p68_roi"].to(dev, non_blocking=True).float()
        b_idx = poly_data["p68_bidx"].to(dev, non_blocking=True).long()
        bp = poly_data["p68_bdry_p"].to(dev, non_blocking=True).long()
        bs = poly_data["p68_bdry_s"].to(dev, non_blocking=True).long()
        bw = poly_data["p68_bdry_w"].to(dev, non_blocking=True).float()
        ip = poly_data["p68_int_p"].to(dev, non_blocking=True).long()
        is_ = poly_data["p68_int_s"].to(dev, non_blocking=True).long()
        iw = poly_data["p68_int_w"].to(dev, non_blocking=True).float()
        adj_ij = poly_data["p68_adj_ij"].to(dev, non_blocking=True).long()
        adj_f = poly_data["p68_adj_f"].to(dev, non_blocking=True).float()
        ov_ij = poly_data["p68_ov_ij"].to(dev, non_blocking=True).long()
        ov_f = poly_data["p68_ov_f"].to(dev, non_blocking=True).float()

        # v0.69.2: candidate edges (strokes Stage 1 missed) of rescued faces. Their trunk features are left out of the
        # pooling and, in training, their score is drawn from one "missed stroke" range for true and junk faces alike,
        # so the score itself never gives the label away.
        bm = poly_data.get("p68_bdry_m")
        bm = bm.to(dev, non_blocking=True).float() if (bm is not None and bm.numel() == bp.numel()) else None

        w_dt = self.bdry_proj.weight.dtype
        # Strictly detach Stage-1 trunk so Stage 2 NEVER degrades Stage-1 stroke recall!
        hs_eff = h_stroke.detach().float()
        ps_f = prob_stroke.detach().float()

        # Stream A: Multi-membership boundary stroke pooling
        b_mean = torch.zeros((M, self.stroke_dim), device=dev, dtype=torch.float32)
        b_max = torch.full((M, self.stroke_dim), -1e4, device=dev, dtype=torch.float32)
        b_has = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmean = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmax = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmin = torch.ones(M, device=dev, dtype=torch.float32)
        b_p2 = torch.zeros(M, device=dev, dtype=torch.float32)
        b_phi = torch.zeros(M, device=dev, dtype=torch.float32)
        if bp.numel() > 0:
            w_tot = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, bp, bw)
            w_safe = w_tot.clamp(min=1e-6)
            b_has = (w_tot > 1e-4).float()
            hs_b = hs_eff[bs]
            if bm is None:
                b_mean.index_add_(0, bp, hs_b * bw[:, None])
                b_mean = b_mean / w_safe[:, None]
            else:
                bw_h = bw * (1.0 - bm)
                b_mean.index_add_(0, bp, hs_b * bw_h[:, None])
                w_h = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, bp, bw_h)
                b_mean = b_mean / w_h.clamp(min=1e-6)[:, None]
                b_has_h = (w_h > 1e-4).float()
                hs_b = torch.where(bm[:, None] > 0.5, torch.full_like(hs_b, -1e4), hs_b)
            b_max.scatter_reduce_(0, bp[:, None].expand_as(hs_b), hs_b, reduce="amax", include_self=True)
            b_max = torch.where((b_has if bm is None else b_has_h)[:, None] > 0.5, b_max, torch.zeros_like(b_max))

            pb = ps_f[bs]
            if bm is not None and self.training:
                pb = torch.where(bm > 0.5, 0.35 * torch.rand_like(pb).square(), pb)
            b_pmean.index_add_(0, bp, pb * bw)
            b_pmean = b_pmean / w_safe
            b_p2.index_add_(0, bp, (pb * pb) * bw)
            b_p2 = b_p2 / w_safe
            b_pmax.scatter_reduce_(0, bp, pb, reduce="amax", include_self=True)
            b_pmin.scatter_reduce_(0, bp, pb, reduce="amin", include_self=True)
            b_pmin = torch.where(b_has > 0.5, b_pmin, torch.zeros_like(b_pmin))
            b_phi.index_add_(0, bp, (pb >= 0.40).float() * bw)
            b_phi = b_phi / w_safe
        else:
            b_max.zero_()
            b_pmin.zero_()
        b_pstd = torch.sqrt((b_p2 - b_pmean * b_pmean).clamp(min=0.0))

        # Stream B: Interior stroke pooling + unpicked interior fraction
        i_mean = torch.zeros((M, self.stroke_dim), device=dev, dtype=torch.float32)
        i_pmean = torch.zeros(M, device=dev, dtype=torch.float32)
        i_unp = torch.zeros(M, device=dev, dtype=torch.float32)
        i_has = torch.zeros(M, device=dev, dtype=torch.float32)
        if ip.numel() > 0:
            iw_tot = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, ip, iw)
            iw_safe = iw_tot.clamp(min=1e-6)
            i_has = (iw_tot > 1e-4).float()
            i_mean.index_add_(0, ip, hs_eff[is_] * iw[:, None])
            i_mean = i_mean / iw_safe[:, None]
            pi_s = ps_f[is_]
            i_pmean.index_add_(0, ip, pi_s * iw)
            i_pmean = i_pmean / iw_safe
            i_unp.index_add_(0, ip, (pi_s < 0.35).float() * iw)
            i_unp = i_unp / iw_safe

        # Calibrated Exposure-Bias Guard (TRAINING ONLY, no fake class corruption!)
        if self.training and "p68_y_cls" in poly_data:
            with torch.no_grad():
                yc_t = poly_data["p68_y_cls"].to(dev, non_blocking=True).long()
                # 40% of negative polygons simulate live Stage-1 FP leakage (high boundary prob!)
                resc = torch.zeros(M, device=dev, dtype=torch.bool)
                if bm is not None and bm.numel() > 0:
                    resc = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, bp, bm) > 0.5
                cor_neg = (yc_t == 0) & (torch.rand(M, device=dev) < 0.40) & ~resc
                if bool(cor_neg.any()):
                    nc = int(cor_neg.sum().item())
                    fp = 0.38 + 0.56 * torch.rand(nc, device=dev)
                    fsp = 0.02 + 0.16 * torch.rand(nc, device=dev)
                    b_pmean = b_pmean.clone()
                    b_pmax = b_pmax.clone()
                    b_pmin = b_pmin.clone()
                    b_pstd = b_pstd.clone()
                    b_phi = b_phi.clone()
                    b_pmean[cor_neg] = fp
                    b_pmax[cor_neg] = (fp + fsp).clamp(max=0.995)
                    b_pmin[cor_neg] = (fp - fsp).clamp(min=0.05)
                    b_pstd[cor_neg] = fsp * 0.5
                    b_phi[cor_neg] = (0.45 + 0.55 * torch.rand(nc, device=dev)).clamp(0.0, 1.0)
                # 25% of positive polygons simulate weak-prob OOD ducts
                cor_pos = (yc_t > 0) & (torch.rand(M, device=dev) < 0.25) & ~resc
                if bool(cor_pos.any()):
                    npc = int(cor_pos.sum().item())
                    fac = 0.45 + 0.45 * torch.rand(npc, device=dev)
                    b_pmean = b_pmean.clone()
                    b_pmax = b_pmax.clone()
                    b_pmin = b_pmin.clone()
                    b_pmean[cor_pos] = (b_pmean[cor_pos] * fac).clamp(min=0.25)
                    b_pmax[cor_pos] = (b_pmax[cor_pos] * (fac + 0.15).clamp(max=1.0)).clamp(min=0.35)
                    b_pmin[cor_pos] = (b_pmin[cor_pos] * fac).clamp(min=0.05)

        b_emb = F.gelu(self.bdry_proj(torch.cat([b_mean, b_max], dim=-1).to(w_dt)).float())
        i_emb = F.gelu(self.int_proj(i_mean.to(w_dt)).float())
        b_prob5 = torch.stack([b_pmean, b_pmax, b_pmin, b_pstd, b_phi], dim=-1)
        i_stat3 = torch.stack([i_pmean, i_unp, i_has], dim=-1)
        if self.training and "p68_y_cls" in poly_data:
            src = _belief_swap_index(poly_data["p68_y_cls"].to(dev, non_blocking=True).long())
            b_emb, i_emb, b_prob5, i_stat3 = b_emb[src], i_emb[src], b_prob5[src], i_stat3[src]
        hi_det = (hi_info[0].detach(), hi_info[1], hi_info[2]) if hi_info is not None else None
        fpn_det = (fpn_info[0].detach(), fpn_info[1], fpn_info[2]) if fpn_info is not None else None
        roi_emb = self.sym_roi(hi_det, fpn_det, roi_xy, b_idx)
        geo_c = self._compress_geo(geo_raw)
        geo_emb = self.geo_enc(geo_c.to(w_dt)).float()

        # Modality dropout (keeps CAD geometry, image RoI, and strokes all independently sharp)
        if self.training:
            m_st = (torch.rand((M, 1), device=dev) >= 0.20).float()
            m_ro = (torch.rand((M, 1), device=dev) >= 0.15).float()
            b_emb = b_emb * m_st
            i_emb = i_emb * m_st
            roi_emb = roi_emb * m_ro

        node_in = torch.cat([b_emb, b_prob5, i_emb, i_stat3, roi_emb, geo_emb], dim=-1)
        u = self.node_enc(node_in.to(w_dt)).float()

        # Phase 2A full-graph message passing (self + E_adj + bidirectional antisymmetric E_ov)
        self_idx = torch.arange(M, device=dev, dtype=torch.long)
        src_parts = [self_idx]
        dst_parts = [self_idx]
        emb_parts = [self.self_edge_emb.float().expand(M, -1)]

        if adj_ij.numel() > 0:
            src_parts.append(adj_ij[:, 0])
            dst_parts.append(adj_ij[:, 1])
            emb_parts.append(self.adj_enc(adj_f.to(w_dt)).float())

        if ov_ij.numel() > 0:
            ov_f_rev = torch.cat([ov_f[:, :POLY69_OV_SYM_DIM], -ov_f[:, POLY69_OV_SYM_DIM:]], dim=-1)
            src_parts.append(ov_ij[:, 0])
            dst_parts.append(ov_ij[:, 1])
            emb_parts.append(self.ov_enc(ov_f.to(w_dt)).float())
            src_parts.append(ov_ij[:, 1])
            dst_parts.append(ov_ij[:, 0])
            emb_parts.append(self.ov_enc(ov_f_rev.to(w_dt)).float())

        src_all = torch.cat(src_parts, dim=0)
        dst_all = torch.cat(dst_parts, dim=0)
        e_all = torch.cat(emb_parts, dim=0)

        for layer in self.layers_2a:
            u = maybe_checkpoint(grad_ckpt_max_on(self), layer, u, src_all, dst_all, e_all, b_idx, max(int(n_batch), 1))

        u_2a = self.norm_2a(u.to(w_dt)).float()
        fg_logit_1 = self.fg_head_1(u_2a.to(w_dt)).float().squeeze(-1)
        cls_logits_1 = self.cls_head_1(u_2a.to(w_dt)).float()
        iou_pred = torch.sigmoid(self.iou_head(u_2a.to(w_dt)).float().squeeze(-1))
        geo_logits = None
        if self.geo_skip is not None:
            geo_logits = self.geo_skip(geo_c.to(w_dt)).float()
            cls_logits_1 = cls_logits_1 + geo_logits[:, :-1]
            fg_logit_1 = fg_logit_1 + geo_logits[:, -1]

        # Strictly antisymmetric 20D overlap head: [KEEP_BOTH, A_WINS, B_WINS]
        if ov_ij.numel() > 0:
            ia, ib = ov_ij[:, 0], ov_ij[:, 1]
            ua, ub = u_2a[ia], u_2a[ib]
            ca, cb = torch.softmax(cls_logits_1[ia].detach(), dim=-1), torch.softmax(cls_logits_1[ib].detach(), dim=-1)
            fa, fb = torch.sigmoid(fg_logit_1[ia].detach())[:, None], torch.sigmoid(fg_logit_1[ib].detach())[:, None]
            qa, qb = iou_pred[ia].detach()[:, None], iou_pred[ib].detach()[:, None]
            f_sym = ov_f[:, :POLY69_OV_SYM_DIM]
            f_anti = ov_f[:, POLY69_OV_SYM_DIM:]

            sym_in = torch.cat(
                [
                    0.5 * (ua + ub),
                    (ua - ub).abs(),
                    0.5 * (ca + cb),
                    (ca - cb).abs(),
                    0.5 * (fa + fb),
                    (fa - fb).abs(),
                    0.5 * (qa + qb),
                    (qa - qb).abs(),
                    f_sym,
                ],
                dim=-1,
            )
            z_kb = self.ov_sym_mlp(sym_in.to(w_dt)).float().squeeze(-1)

            dir_ab = torch.cat([ua, ub, ua - ub, ca, cb, fa, fb, qa, qb, f_sym, f_anti], dim=-1)
            dir_ba = torch.cat([ub, ua, ub - ua, cb, ca, fb, fa, qb, qa, f_sym, -f_anti], dim=-1)
            z_a = self.ov_dir_mlp(dir_ab.to(w_dt)).float().squeeze(-1)
            z_b = self.ov_dir_mlp(dir_ba.to(w_dt)).float().squeeze(-1)
            ov_logits = torch.stack([z_kb, z_a, z_b], dim=-1)
        else:
            ov_logits = (self.ov_sym_mlp[-1].weight.sum() + self.ov_dir_mlp[-1].weight.sum()) * 0.0 + u_2a.new_zeros((0, 3))

        return {
            "u_2a": u_2a,
            "fg_logit_1": fg_logit_1,
            "cls_logits_1": cls_logits_1,
            "iou_pred": iou_pred,
            "ov_logits": ov_logits,
            **({"geo_logits": geo_logits} if geo_logits is not None else {}),
            "geo_raw": geo_raw,
            "b_idx": b_idx,
            "adj_ij": adj_ij,
            "adj_f": adj_f,
        }

    def forward_phase2b(
        self,
        p2a: dict[str, torch.Tensor],
        keep_idx: torch.Tensor,
        *,
        n_batch: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Run Phase 2B strictly on the clean surviving subgraph ``keep_idx`` (zero dead/overlap clutter!)."""
        u_2a = p2a["u_2a"]
        fg_logit_1 = p2a["fg_logit_1"]
        cls_logits_1 = p2a["cls_logits_1"]
        iou_pred = p2a["iou_pred"]
        geo_raw = p2a["geo_raw"]
        b_idx = p2a["b_idx"]
        adj_ij = p2a["adj_ij"]
        adj_f = p2a["adj_f"]

        M = int(u_2a.shape[0])
        dev = u_2a.device
        keep_idx = keep_idx.to(dev, non_blocking=True).long().reshape(-1)
        Mc = int(keep_idx.numel())
        if Mc == 0 or M == 0:
            z = (self.cls_delta_2b[-1].weight.sum() + self.fg_delta_2b[-1].weight.sum()) * 0.0
            return {
                "keep_idx": keep_idx,
                "cls_logits_2": z.new_zeros((0, self.obj_classes), dtype=torch.float32),
                "fg_logit_2": z.new_zeros((0,), dtype=torch.float32),
            }

        w_dt = self.clean_in_proj[1].weight.dtype

        # Slice clean subgraph adjacency edges (strictly edges where BOTH endpoints survive!)
        old2c = torch.full((M,), -1, device=dev, dtype=torch.long)
        old2c[keep_idx] = torch.arange(Mc, device=dev, dtype=torch.long)
        if adj_ij.numel() > 0:
            cs = old2c[adj_ij[:, 0]]
            cd = old2c[adj_ij[:, 1]]
            cm = (cs >= 0) & (cd >= 0)
            c_src = cs[cm]
            c_dst = cd[cm]
            c_af = adj_f[cm]
        else:
            c_src = torch.zeros(0, device=dev, dtype=torch.long)
            c_dst = torch.zeros(0, device=dev, dtype=torch.long)
            c_af = torch.zeros((0, POLY69_ADJ_DIM), device=dev, dtype=torch.float32)

        uc = u_2a[keep_idx]
        c1_c = cls_logits_1[keep_idx]
        f1_c = fg_logit_1[keep_idx]
        q_c = iou_pred[keep_idx].detach()
        g_c = geo_raw[keep_idx]
        b_c = b_idx[keep_idx]

        p_cls1 = torch.softmax(c1_c.detach(), dim=-1)
        p_fg1 = torch.sigmoid(f1_c.detach())
        # Compute 14D exact clean-graph port & CC topology strictly over surviving objects
        with torch.no_grad():
            clean_topo14 = _compute_clean_graph_topo_gpu(Mc, c_src, c_dst, c_af, p_fg1, g_c)
            vx2 = torch.stack([g_c[:, _GEO69_V_FAN_COL], g_c[:, _GEO69_X_DIAG_COL]], dim=-1)

        # Gentle 0.5x gradient into u_2a while keeping Phase-2A logits calibrated
        uc_in = (0.5 * uc + 0.5 * uc.detach()) if self.training else uc
        c_in = torch.cat([uc_in, p_cls1, p_fg1[:, None], q_c[:, None], clean_topo14, vx2], dim=-1)
        h = uc_in + self.clean_in_proj(c_in.to(w_dt)).float()

        self_c = torch.arange(Mc, device=dev, dtype=torch.long)
        if c_src.numel() > 0:
            src_c = torch.cat([self_c, c_src], dim=0)
            dst_c = torch.cat([self_c, c_dst], dim=0)
            e_c = torch.cat(
                [self.clean_self_emb.float().expand(Mc, -1), self.clean_adj_enc(c_af.to(w_dt)).float()],
                dim=0,
            )
        else:
            src_c = self_c
            dst_c = self_c
            e_c = self.clean_self_emb.float().expand(Mc, -1)

        for layer in self.layers_2b:
            h = maybe_checkpoint(grad_ckpt_max_on(self), layer, h, src_c, dst_c, e_c, b_c, max(int(n_batch), 1))

        h_fin = self.norm_2b(h.to(w_dt)).float()
        delta_cls = self.cls_delta_2b(h_fin.to(w_dt)).float()
        delta_fg = self.fg_delta_2b(h_fin.to(w_dt)).float().squeeze(-1)
        return {
            "keep_idx": keep_idx,
            "cls_logits_2": c1_c.detach() + delta_cls,
            "fg_logit_2": f1_c.detach() + delta_fg,
        }

    def forward(
        self,
        h_stroke: torch.Tensor,
        prob_stroke: torch.Tensor,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        poly_data: dict[str, torch.Tensor],
        *,
        n_batch: int = 1,
        keep_idx_2b: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run Phase 2A + Phase 2B end-to-end."""
        p2a = self.forward_phase2a(h_stroke, prob_stroke, hi_info, fpn_info, poly_data, n_batch=n_batch)
        M = int(p2a["u_2a"].shape[0])
        dev = p2a["u_2a"].device

        if keep_idx_2b is None:
            if self.training and "p68_y_cls" in poly_data and M > 0:
                with torch.no_grad():
                    yc = poly_data["p68_y_cls"].to(dev, non_blocking=True).long()
                    p_fg1 = torch.sigmoid(p2a["fg_logit_1"].detach())
                    # Positive objects with 8% random drop (robust to imperfect Phase 2A recall)
                    pos_keep = (yc > 0) & (torch.rand(M, device=dev) >= 0.08)
                    # Realistic Phase-2A FP survivors + random hard negatives so Phase 2B learns delta_fg rejection!
                    neg_hi = ((yc == 0) | (yc == -2)) & (p_fg1 >= 0.25) & (torch.rand(M, device=dev) < 0.60)
                    neg_rnd = (yc == 0) & (torch.rand(M, device=dev) < 0.12)
                    km = pos_keep | neg_hi | neg_rnd
                    if not bool(km.any()):
                        km[0] = True
                    keep_idx_2b = torch.nonzero(km, as_tuple=False).flatten()
            else:
                keep_idx_2b = torch.arange(M, device=dev, dtype=torch.long)

        p2b = self.forward_phase2b(p2a, keep_idx_2b, n_batch=n_batch)
        return {**p2a, **p2b}


# ---------------------------------------------------------------------------
# 4. Calibrated Two-Phase B-Rep Loss (Dedicated Binary Objectness + Gentle Class Balance + Phase-2B Clean Loss)
# ---------------------------------------------------------------------------


def _binary_focal_bce(
    logits: torch.Tensor, targets: torch.Tensor, *, gamma: float = 1.5, pos_w: float = 1.0, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum() * 0.0
    lf = logits.float()
    tf = targets.float()
    bce = F.binary_cross_entropy_with_logits(lf, tf, reduction="none")
    pt = torch.where(tf > 0.5, torch.sigmoid(lf), 1.0 - torch.sigmoid(lf)).clamp(1e-6, 1.0)
    w = ((1.0 - pt) ** float(gamma)) * torch.where(tf > 0.5, torch.full_like(tf, float(pos_w)), torch.ones_like(tf))
    if weight is not None:
        w = w * weight.to(w.dtype)
    return (bce * w).sum() / w.sum().clamp(min=1.0)


def _unlabelled_weight(y_cls: torch.Tensor, fg_logit: torch.Tensor, floor: float = 0.1) -> torch.Tensor:
    """Loss weight per face: 1, except faces whose label may be missing (``y_cls == -2``) that the model already takes for an
    object. Full weight up to p = 0.5, falling to ``floor`` at p = 0.9. No label is made up: the target stays "background".

    The focal loss did the reverse, it pushed hardest exactly where a confident model disagreed with a missing label, and the
    head answered by rejecting labelled objects that look the same (2.4 % of all labels, the largest group of misses)."""
    p = torch.sigmoid(fg_logit.detach().float())
    w = ((0.9 - p) / 0.4).clamp(float(floor), 1.0)
    return torch.where(y_cls == -2, w, torch.ones_like(w))


def poly_brep_loss_v69(
    poly_out: dict[str, torch.Tensor] | None,
    b: dict,
    *,
    fg1_w: float = 1.0,
    cls1_w: float = 0.85,
    iou_w: float = 1.25,
    ov_w: float = 0.65,
    fg2_w: float = 0.85,
    cls2_w: float = 1.00,
    geo_w: float = 0.50,
) -> torch.Tensor:
    """Joint Two-Phase B-Rep supervision (Phase 2A calibrated filter+NMS + Phase 2B clean-graph refinement)."""
    if not poly_out or "p68_y_cls" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)

    fg1 = poly_out["fg_logit_1"]
    cls1 = poly_out["cls_logits_1"]
    iou_p = poly_out["iou_pred"]
    ov_l = poly_out["ov_logits"]
    keep_idx = poly_out["keep_idx"]
    cls2 = poly_out["cls_logits_2"]
    fg2 = poly_out["fg_logit_2"]

    dev = cls1.device
    zero_t = (fg1.sum() + cls1.sum() + iou_p.sum() + ov_l.sum() + cls2.sum() + fg2.sum()) * 0.0
    M = int(cls1.shape[0])
    if M == 0:
        return zero_t

    y_cls = b["p68_y_cls"].to(dev, non_blocking=True).long()
    y_iou = b["p68_y_iou"].to(dev, non_blocking=True).float()
    y_ov = b["p68_y_ov"].to(dev, non_blocking=True).long()
    k_cls = int(cls1.shape[1])

    # Phase 2A — 1. Dedicated calibrated binary objectness (0 rare-class distortion!)
    ok_c = (y_cls >= 0) | (y_cls == -2)
    w_u = _unlabelled_weight(y_cls, fg1)
    if bool(ok_c.any()):
        l_fg1 = _binary_focal_bce(fg1[ok_c], (y_cls[ok_c] > 0).float(), gamma=1.5, pos_w=1.0, weight=w_u[ok_c])
        # Mild class balancing (max_w=2.5 instead of 4.0) so rare classes sharpen WITHOUT FP bursts!
        l_cls1 = _sqrt_balanced_focal_ce(
            cls1[ok_c], y_cls[ok_c].clamp(0, k_cls - 1), k_cls,
            min_cls=0, gamma=1.5, w_other=1.0, max_w=2.5, label_smoothing=0.015, weight=w_u[ok_c],
        )
    else:
        l_fg1 = zero_t
        l_cls1 = zero_t

    # Phase 2A — 2. Continuous IoU regression across ALL proposals
    l_iou = (F.smooth_l1_loss(iou_p.float(), y_iou.clamp(0.0, 1.0), beta=0.10, reduction="none") * w_u).mean()

    # Phase 2A — 3. Antisymmetric overlap resolution CE (1.35x weight on KEEP_BOTH for 3D duct crossings without nesting bias)
    if ov_l.shape[0] > 0 and y_ov.numel() == ov_l.shape[0]:
        ok_o = (y_ov >= 0) & (y_ov <= 2)
        if bool(ok_o.any()):
            ov_cw = torch.tensor([1.35, 1.0, 1.0], device=dev, dtype=torch.float32)
            l_ov = F.cross_entropy(ov_l[ok_o].float(), y_ov[ok_o], weight=ov_cw)
        else:
            l_ov = zero_t
    else:
        l_ov = zero_t

    # Phase 2B — Clean-Graph Residual Refinement Losses (strictly on surviving clean subgraph!)
    if keep_idx.numel() > 0 and cls2.shape[0] == keep_idx.numel():
        yc2 = y_cls[keep_idx]
        ok2 = (yc2 >= 0) | (yc2 == -2)
        w2 = w_u[keep_idx]
        if bool(ok2.any()):
            l_fg2 = _binary_focal_bce(fg2[ok2], (yc2[ok2] > 0).float(), gamma=1.5, pos_w=1.0, weight=w2[ok2])
            l_cls2 = _sqrt_balanced_focal_ce(
                cls2[ok2], yc2[ok2].clamp(0, k_cls - 1), k_cls,
                min_cls=0, gamma=1.5, w_other=1.0, max_w=2.5, label_smoothing=0.015, weight=w2[ok2],
            )
        else:
            l_fg2 = zero_t
            l_cls2 = zero_t
    else:
        l_fg2 = zero_t
        l_cls2 = zero_t

    # Outline-only evidence learns the class on its own, so the shape is never lost behind the neighbours
    l_geo = zero_t
    geo_l = poly_out.get("geo_logits")
    if geo_l is not None:
        l_geo = geo_l.sum() * 0.0
        if bool(ok_c.any()):
            l_geo = _sqrt_balanced_focal_ce(
                geo_l[ok_c, :-1], y_cls[ok_c].clamp(0, k_cls - 1), k_cls,
                min_cls=0, gamma=1.5, w_other=1.0, max_w=4.0, label_smoothing=0.0, weight=w_u[ok_c],
            ) + 0.5 * _binary_focal_bce(geo_l[ok_c, -1], (y_cls[ok_c] > 0).float(), gamma=1.5, pos_w=1.0, weight=w_u[ok_c])

    return (
        float(geo_w) * l_geo
        + float(fg1_w) * l_fg1
        + float(cls1_w) * l_cls1
        + float(iou_w) * l_iou
        + float(ov_w) * l_ov
        + float(fg2_w) * l_fg2
        + float(cls2_w) * l_cls2
    )


# ---------------------------------------------------------------------------
# 5. OpenStroke69Poly: Full End-to-End Two-Phase Neural Closed-Polygon B-Rep Model
# ---------------------------------------------------------------------------


class OpenStroke69Poly(OpenStroke66Poly):
    """OpenStroke69-Poly (`openstroke69-poly`): Clean Class-Agnostic Stage-1 (`v66` + `facing_links`) +
    Two-Phase Clean-Graph Neural Closed-Polygon B-Rep Stage-2 (`PolyBRepHeadV69`, 76D CAD + 20D overlap + Neural M5).
    """

    def __init__(
        self,
        *args,
        facing_links: bool = True,
        obj_classes: int = 8,
        obj_class_names: list[str] | tuple[str, ...] | None = None,
        poly_v69: bool = True,
        poly_dim: int = 128,
        poly_depth_2a: int = 3,
        poly_depth_2b: int = 2,
        poly_heads: int = 4,
        poly_geo_skip: bool = False,
        nested_objects: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.facing_links = bool(facing_links)
        self.obj_classes = max(int(obj_classes or 8), 2)
        self.obj_class_names = (
            [str(x) for x in obj_class_names]
            if obj_class_names and len(obj_class_names) >= 2
            else (["other"] + [f"obj_{k}" for k in range(1, self.obj_classes)])
        )
        self.obj_classes = len(self.obj_class_names)
        self.poly_v69 = bool(poly_v69)

        # Upgrade self.obj_refiner_v66 in-place to UnifiedObjectRefinerV69 (preserves 100% E188 keys!)
        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))
        if self.obj_v66 and getattr(self, "obj_refiner_v66", None) is not None and self.facing_links:
            old_r = self.obj_refiner_v66
            new_r = UnifiedObjectRefinerV69(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=old_r.max_pull_cc,
                stroke_classes=old_r.stroke_classes,
                dash_bridge=old_r.dash_bridge,
                facing_links=True,
            )
            new_r.load_state_dict(old_r.state_dict(), strict=False)
            self.obj_refiner_v66 = new_r

        if self.poly_v69:
            self.poly_head_v69: PolyBRepHeadV69 | None = PolyBRepHeadV69(
                stroke_dim=dim0,
                obj_classes=self.obj_classes,
                poly_dim=int(poly_dim),
                depth_2a=int(poly_depth_2a),
                depth_2b=int(poly_depth_2b),
                heads=int(poly_heads),
                hi_dim=32,
                fpn_dim=FPN_DIM,
                drop_path=0.10,
                geo_skip=bool(poly_geo_skip),
            )
            if self.img is not None:
                self.img.keep_hi_map = True
                self.img.keep_fpn_map = True
        else:
            self.poly_head_v69 = None

        self.last_poly_v69: dict[str, torch.Tensor] | None = None
        self._capture_v68_ctx: bool = False
        self._last_v68_ctx: dict[str, Any] | None = None
        self.config.update({
            "arch": "openstroke69-poly",
            "facing_links": self.facing_links,
            "obj_classes": self.obj_classes,
            "obj_class_names": list(self.obj_class_names),
            "poly_v69": self.poly_v69,
            "poly_dim": int(poly_dim),
            "poly_depth_2a": int(poly_depth_2a),
            "poly_depth_2b": int(poly_depth_2b),
            "poly_heads": int(poly_heads),
            "poly_geo_skip": bool(poly_geo_skip),
            "nested_objects": bool(nested_objects),   # the training labels put objects inside objects: no fixed nesting rule
        })

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        # Capture hi_info & fpn_info BEFORE OpenStroke66Poly._after_belief clears img.last_hi_info!
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        fpn_info = getattr(self.img, "last_fpn_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_fpn_info = None

        z_out = super()._after_belief(h, logit, b, r_links, r_meta)

        if self._capture_v68_ctx:
            self._last_v68_ctx = {
                "h": h.detach(),
                "hi_info": hi_info,
                "fpn_info": fpn_info,
            }

        if self.poly_v69 and self.poly_head_v69 is not None and "p68_geo" in b:
            B, N, C = h.shape
            prob_s = torch.sigmoid(z_out.detach().float()).reshape(B * N)
            self.last_poly_v69 = self.poly_head_v69(
                h.reshape(B * N, C),
                prob_s,
                hi_info,
                fpn_info,
                b,
                n_batch=B,
            )
        else:
            self.last_poly_v69 = None
        return z_out

    @torch.no_grad()
    def predict_poly_v69(
        self,
        h_stroke: torch.Tensor,
        prob: np.ndarray,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        segs,
        curved: np.ndarray | None,
        *,
        center_xy: tuple[float, float] | np.ndarray,
        edges: tuple[np.ndarray, np.ndarray] | None = None,
        edges_are_probs: bool = True,
        length: np.ndarray | None = None,
        attrs: dict | None = None,
        prop_thr: float | None = None,
        pre_fg_thr: float = 0.28,
        fg_thr: float = 0.45,
        keep_both_thr: float = 0.45,
        iou_min: float = 0.30,
        max_polys: int = 12000,
        proposals: tuple | None = None,
        second_look: bool = True,
    ) -> dict[str, Any]:
        """Run full Two-Phase ``OpenStroke69-Poly`` closed-polygon extraction + Phase 2A + Phase 2B on one page.

        Returns both final closed ``objects`` AND raw candidate predictions (with Phase-2B refined scores
        merged onto the surviving clean nodes) so the Web Viewer can slide ``fg_thr`` interactively in < 2 ms!
        """
        from ..poly_brep_v69 import (
            POLY69_PROP_THR,
            build_poly_brep_graph_v69,
            covered_faces,
            decode_v69_objects,
            decode_v69_stage2a_keep,
            propose_with_candidate_edges_v69,
            subset_poly_graph,
        )

        prop_thr = POLY69_PROP_THR if prop_thr is None else float(prop_thr)
        names = list(self.obj_class_names) if self.obj_class_names else (
            ["other"] + [f"obj_{k}" for k in range(1, max(int(self.obj_classes), 2))]
        )
        empty = {
            "prop_thr": prop_thr,
            "objects": [],
            "polys": [],
            "is_open": np.zeros(0, dtype=bool),
            "cls_probs": np.zeros((0, len(names)), dtype=np.float32),
            "fg_probs": np.zeros(0, dtype=np.float32),
            "iou_pred": np.zeros(0, dtype=np.float32),
            "ov_ij": np.zeros((0, 2), dtype=np.int64),
            "ov_feat": np.zeros((0, POLY69_OV_DIM), dtype=np.float32),
            "ov_probs": np.zeros((0, 3), dtype=np.float32),
            "bdry_p": np.zeros(0, dtype=np.int64),
            "bdry_s": np.zeros(0, dtype=np.int64),
            "bdry_w": np.zeros(0, dtype=np.float32),
            "bdry_m": np.zeros(0, dtype=np.uint8),
            "bdry_b": np.zeros(0, dtype=np.uint8),
            "pre_kept_idx": np.zeros(0, dtype=np.int64),
            "over_idx": np.zeros(0, dtype=np.int64),
            "obj_class_names": names,
        }
        if self.poly_head_v69 is None or len(prob) == 0:
            return empty

        nest_guard = not bool(self.config.get("nested_objects", False))
        if proposals is not None:   # built in a worker process (engine.poly_pool)
            polys, is_open, graph = proposals
        else:
            polys, is_open, picked, rescued, is_rescue = propose_with_candidate_edges_v69(
                segs,
                prob,
                curved,
                thr=prop_thr,
                edges=edges,
                edges_are_probs=edges_are_probs,
                length=length,
                attrs=attrs,
                allow_open_corridors=True,
                use_promote_dash=True,
                use_f261=True,
                max_polys=max_polys,
            )
            graph = None if not polys else build_poly_brep_graph_v69(
                polys,
                is_open,
                segs,
                picked,
                curved,
                center_xy=center_xy,
                n_shapes=len(prob),
                rescued=rescued,
                is_rescue=is_rescue,
            )
        if not polys:
            return empty
        dev = next(self.poly_head_v69.parameters()).device
        hs_t = h_stroke.to(dev, non_blocking=True)
        pr_t = torch.from_numpy(np.asarray(prob, dtype=np.float32)).to(dev, non_blocking=True)

        def score(graph: dict[str, np.ndarray], is_open: np.ndarray):
            """Both phases on one face graph -> ``(cls_probs, fg_probs, iou_pred, ov_probs, survivors)``."""
            poly_t = {
                "p68_geo": torch.from_numpy(graph["poly_geo"]),
                "p68_roi": torch.from_numpy(graph["poly_roi_xy"]),
                "p68_bidx": torch.zeros(len(graph["poly_geo"]), dtype=torch.long),
                "p68_bdry_p": torch.from_numpy(graph["bdry_p"]),
                "p68_bdry_s": torch.from_numpy(graph["bdry_s"]),
                "p68_bdry_w": torch.from_numpy(graph["bdry_w"]),
                "p68_bdry_m": torch.from_numpy(graph["bdry_m"]),
                "p68_int_p": torch.from_numpy(graph["int_p"]),
                "p68_int_s": torch.from_numpy(graph["int_s"]),
                "p68_int_w": torch.from_numpy(graph["int_w"]),
                "p68_adj_ij": torch.from_numpy(graph["adj_ij"]),
                "p68_adj_f": torch.from_numpy(graph["adj_feat"]),
                "p68_ov_ij": torch.from_numpy(graph["ov_ij"]),
                "p68_ov_f": torch.from_numpy(graph["ov_feat"]),
            }
            # Phase 2A: full candidate graph filtering + antisymmetric overlap NMS
            p2a = self.poly_head_v69.forward_phase2a(hs_t, pr_t, hi_info, fpn_info, poly_t, n_batch=1)
            cls_probs = torch.softmax(p2a["cls_logits_1"].float(), dim=-1).cpu().numpy().astype(np.float32)
            fg_probs = torch.sigmoid(p2a["fg_logit_1"].float()).cpu().numpy().astype(np.float32)
            iou_pred = p2a["iou_pred"].float().cpu().numpy().astype(np.float32)
            ov_probs = (
                torch.softmax(p2a["ov_logits"].float(), dim=-1).cpu().numpy().astype(np.float32)
                if p2a["ov_logits"].shape[0] > 0
                else np.zeros((0, 3), dtype=np.float32)
            )
            # Blend Phase-2A binary fg & non-other for clean Phase-2A survival mask
            keep_2a = decode_v69_stage2a_keep(
                0.60 * fg_probs + 0.40 * (1.0 - cls_probs[:, 0]),
                iou_pred,
                graph["ov_ij"],
                ov_probs,
                ov_feat=graph["ov_feat"],
                is_open=is_open,
                pre_fg_thr=pre_fg_thr,
                pre_iou_min=min(iou_min, 0.25),
                keep_both_thr=keep_both_thr,
                nest_guard=nest_guard,
            )
            # Phase 2B: Clean-Graph Neural Refinement strictly on surviving post-NMS objects!
            if len(keep_2a) > 0:
                p2b = self.poly_head_v69.forward_phase2b(p2a, torch.from_numpy(keep_2a).to(dev), n_batch=1)
                cls_probs[keep_2a] = torch.softmax(p2b["cls_logits_2"].float(), dim=-1).cpu().numpy().astype(np.float32)
                fg_probs[keep_2a] = torch.sigmoid(p2b["fg_logit_2"].float()).cpu().numpy().astype(np.float32)
            return cls_probs, fg_probs, iou_pred, ov_probs, keep_2a

        was_train = self.poly_head_v69.training
        self.poly_head_v69.eval()
        over_idx = np.zeros(0, dtype=np.int64)
        try:
            cls_probs, fg_probs, iou_pred, ov_probs, keep_2a = score(graph, is_open)
            if second_look and len(keep_2a):
                # Ducts drawn over each other: a refused face with an outline of its own is judged again without the objects over it
                fg_k = 0.60 * fg_probs[keep_2a] + 0.40 * (1.0 - cls_probs[keep_2a, 0])
                kept = keep_2a[(fg_k >= fg_thr) & (iou_pred[keep_2a] >= iou_min)]
                again, covers = covered_faces(polys, kept, segs, np.asarray(prob) >= prop_thr)
                if len(again):
                    nodes = np.concatenate([np.setdiff1d(kept, covers), again])
                    c2, f2, i2, _, k2 = score(subset_poly_graph(graph, nodes), np.asarray(is_open)[nodes])
                    k2 = k2[k2 >= len(nodes) - len(again)]
                    over_idx = nodes[k2]
                    cls_probs[over_idx], fg_probs[over_idx], iou_pred[over_idx] = c2[k2], f2[k2], i2[k2]
                    keep_2a = np.union1d(keep_2a, over_idx)
        finally:
            if was_train:
                self.poly_head_v69.train()

        objs = decode_v69_objects(
            polys,
            cls_probs,
            fg_probs,
            iou_pred,
            graph["ov_ij"],
            ov_probs,
            names,
            ov_feat=graph["ov_feat"],
            bdry_p=graph["bdry_p"],
            bdry_s=graph["bdry_s"],
            bdry_w=graph["bdry_w"],
            prob=prob,
            bdry_prob_thr=min(0.25, prop_thr),   # a stroke that drew the face belongs to it
            fg_thr=fg_thr,
            keep_both_thr=keep_both_thr,
            iou_min=iou_min,
            is_open=is_open,
            pre_kept_idx=keep_2a,
            bdry_m=graph["bdry_m"],
            bdry_b=graph["bdry_b"],
            nest_guard=nest_guard,
            over_idx=over_idx,
        )
        return {
            "prop_thr": prop_thr,
            "nest_guard": nest_guard,
            "objects": objs,
            "polys": polys,
            "is_open": is_open,
            "cls_probs": cls_probs,
            "fg_probs": fg_probs,
            "iou_pred": iou_pred,
            "ov_ij": graph["ov_ij"],
            "ov_feat": graph["ov_feat"],
            "ov_probs": ov_probs,
            "bdry_p": graph["bdry_p"],
            "bdry_s": graph["bdry_s"],
            "bdry_w": graph["bdry_w"],
            "bdry_m": graph["bdry_m"],
            "bdry_b": graph["bdry_b"],
            "pre_kept_idx": keep_2a,
            "over_idx": over_idx,
            "obj_class_names": names,
        }


__all__ = [
    "POLY69_GEO_DIM",
    "POLY69_ADJ_DIM",
    "POLY69_OV_SYM_DIM",
    "POLY69_OV_ANTI_DIM",
    "POLY69_OV_DIM",
    "POLY69_CLEAN_TOPO_DIM",
    "POLY_V69_LOSS_W",
    "OPENSTROKE69_POLY_ARCH",
    "OS69_OPTIONAL_PREFIXES",
    "OS69_NEW_PARAM_PREFIXES",
    "UnifiedObjectRefinerV69",
    "PolyBRepHeadV69",
    "poly_brep_loss_v69",
    "transfer_poly_classes_v69",
    "OpenStroke69Poly",
]
