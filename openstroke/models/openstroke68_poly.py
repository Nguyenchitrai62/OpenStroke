"""OpenStroke68-Poly: End-to-End Neural Closed-Polygon B-Rep Network (`openstroke68-poly`, docs/OPENSTROKE68.md, H206 / F365).

Direct architectural leap over ``OpenStroke67-Poly`` (`E189`, F364): instead of stopping at disjoint stroke
clusters (`oinst`), which fundamentally cannot close CAD objects because **43.7% of FG strokes** belong to
`>= 2` adjacent polygons simultaneously (shared flanges/walls touching `88.8%` of all GT objects), Stage 2
(``PolyBRepHeadV68``) reasons directly on the **2D CAD B-Rep polygon graph** with **multi-membership shared
strokes**, **strictly ``D_4``-invariant 5x5 oriented RoI image pooling (`SymRoI5x5`)**, **4-layer edge-biased
heterogeneous Polygon Graph Transformer (`E_adj` + `E_ov`)**, and **3 joint dynamic heads**:

  1. ``cls_head`` `(M, K_obj)`: dynamic multi-class polygon classification (`0 = other`, `1..K-1` read
     strictly from dataset ``manifest.json["obj_class_names"]`` — zero hardcoded discipline class names).
  2. ``iou_head`` `(M,)`: continuous predicted IoU in `[0, 1]` against true CAD object geometry.
  3. ``ov_head`` `(E_ov, 3)`: strictly antisymmetric `[KEEP_BOTH, A_WINS, B_WINS]` overlap resolver so
     3D crossing ducts both survive while nested/split duplicates collapse deterministically — **zero HGB /
     external `.joblib` post-processing**.

Also fixes the two calibrated Stage-1 loss issues diagnosed on `E189` (`F364`):
  - `0.80 * l_pfg + 0.20 * l_pbg` (eliminating `E189`'s 50/50 `other`-prior inflation),
  - sqrt inverse-frequency class balancing `freq^-0.5` capped in `[0.5, 4.0]` (eliminating `E189`'s 72x
    rare-class over-weighting on `Elbow vuông` / `Tee`).

Total new parameters over ``OpenStroke67-Poly`` (`17.64M`, for `K_obj = 8`): **1.07M (+6.07%, `18.71M`
total)**, bit-exact Stage-1 Step-0 parity (`max|dz_s1| == 0.0`) from `E189` (`openstroke67-poly`), and
strictly `D_4`-invariant & `a <-> b` antisymmetric by construction.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .image_branch import FPN_DIM
from .openstroke2 import flat_links
from .openstroke48 import _init_weights
from .openstroke60_line import _balanced_edge_bce
from .openstroke61_obj import resolve_gt_instances_v61
from .openstroke67_obj import (
    FACING_EDGE_BIT,
    OBJ_V67_LOSS_W,
    OPENSTROKE67_POLY_ARCH,
    OS67_NEW_PARAM_PREFIXES,
    OS67_OPTIONAL_PREFIXES,
    REG_V67_LOSS_W,
    OpenStroke67Poly,
    UnifiedObjectRefinerV67,
)

# Pure tensor-dimension constants matching ``openstroke.poly_brep`` (kept local so importing
# ``openstroke.models`` never pulls in geometry/post-processing dependencies on stroke-only models).
POLY_GEO_DIM = 28
POLY_ROI_N = 25
POLY_ADJ_DIM = 12
POLY_OV_SYM_DIM = 8
POLY_OV_ANTI_DIM = 6
POLY_OV_DIM = POLY_OV_SYM_DIM + POLY_OV_ANTI_DIM

#: Weight of Stage-2 closed-polygon B-Rep loss in Trainer.
POLY_V68_LOSS_W = 0.85

#: Architecture switches for OpenStroke68-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE68_POLY_ARCH = {
    **OPENSTROKE67_POLY_ARCH,
    "poly_v68": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v67 checkpoints via ``load_weights(..., new_heads=True)``.
OS68_OPTIONAL_PREFIXES = (
    *OS67_OPTIONAL_PREFIXES,
    "poly_head_v68.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS68_NEW_PARAM_PREFIXES = (
    "poly_head_v68.",
)


# ---------------------------------------------------------------------------
# 1. Strictly D_4-Invariant 5x5 Oriented MRR RoI Image Pooler (SymRoI5x5)
# ---------------------------------------------------------------------------


class SymRoI5x5(nn.Module):
    """Sample stride-2 ``hi_map`` (32ch) and stride-4 ``fpn_map`` (128ch) on each polygon's oriented 5x5 MRR grid
    and pool across the 8 strictly ``D_4``-invariant orbits of the square group ``D_4`` (invariant to ``u -> -u``,
    ``v -> -v``, AND ``u <-> v`` axis swap on exact squares).
    """

    def __init__(self, hi_dim: int = 32, fpn_dim: int = FPN_DIM, sub_dim: int = 16, out_dim: int = 64):
        super().__init__()
        self.hi_dim = int(hi_dim)
        self.fpn_dim = int(fpn_dim)
        self.sub_dim = int(sub_dim)
        self.out_dim = int(out_dim)
        self.hi_proj = nn.Linear(self.hi_dim, self.sub_dim)
        self.fpn_proj = nn.Linear(self.fpn_dim, self.sub_dim)
        d_pt = 2 * self.sub_dim  # 32
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(8 * d_pt),
            nn.Linear(8 * d_pt, self.out_dim),
            nn.GELU(),
        )
        self.apply(_init_weights)

    @staticmethod
    def _sample_grid(
        map_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        roi_xy: torch.Tensor,
        b_idx: torch.Tensor,
        expect_c: int,
    ) -> torch.Tensor:
        M, K = roi_xy.shape[0], roi_xy.shape[1]
        dev = roi_xy.device
        if map_info is None or M == 0:
            return torch.zeros((M, K, expect_c), device=dev, dtype=torch.float32)
        fmap, scale, S = map_info
        B, C = fmap.shape[0], fmap.shape[1]
        out = torch.zeros((M, K, C), device=dev, dtype=torch.float32)
        half_s = float(S) * 0.5
        for bi in range(B):
            mb = b_idx == bi
            if not bool(mb.any()):
                continue
            sc = scale[bi].float() / half_s
            g = (roi_xy[mb].float() * sc).clamp(-1.0, 1.0)  # (Mb, K, 2)
            samp = F.grid_sample(
                fmap[bi : bi + 1].float(),
                g[None],  # (1, Mb, K, 2)
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # (1, C, Mb, K)
            out[mb] = samp[0].permute(1, 2, 0)
        if C == expect_c:
            return out
        res = torch.zeros((M, K, expect_c), device=dev, dtype=torch.float32)
        cu = min(C, expect_c)
        res[..., :cu] = out[..., :cu]
        return res

    def forward(
        self,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        roi_xy: torch.Tensor,
        b_idx: torch.Tensor,
    ) -> torch.Tensor:
        M = roi_xy.shape[0]
        if M == 0:
            return roi_xy.new_zeros((0, self.out_dim), dtype=torch.float32)
        w_dt = self.hi_proj.weight.dtype
        s_hi = self._sample_grid(hi_info, roi_xy, b_idx, self.hi_dim)
        s_fp = self._sample_grid(fpn_info, roi_xy, b_idx, self.fpn_dim)
        h_pt = F.gelu(
            torch.cat(
                [self.hi_proj(s_hi.to(w_dt)).float(), self.fpn_proj(s_fp.to(w_dt)).float()],
                dim=-1,
            )
        )  # (M, 25, 2*sub_dim)
        f5 = h_pt.reshape(M, 5, 5, -1)

        # 8 strictly D_4-invariant orbits of the 5x5 square grid
        o_ctr = f5[:, 2, 2]
        o_in_ax = 0.25 * (f5[:, 1, 2] + f5[:, 3, 2] + f5[:, 2, 1] + f5[:, 2, 3])
        o_in_dg = 0.25 * (f5[:, 1, 1] + f5[:, 1, 3] + f5[:, 3, 1] + f5[:, 3, 3])
        o_in_mx = f5[:, 1:4, 1:4].amax(dim=(1, 2))
        o_bd_mid = 0.25 * (f5[:, 0, 2] + f5[:, 4, 2] + f5[:, 2, 0] + f5[:, 2, 4])
        o_bd_asym = 0.5 * ((f5[:, 0, 2] - f5[:, 4, 2]).abs() + (f5[:, 2, 0] - f5[:, 2, 4]).abs())
        o_bd_crn = 0.25 * (f5[:, 0, 0] + f5[:, 0, 4] + f5[:, 4, 0] + f5[:, 4, 4])
        o_bd_qtr = 0.125 * (
            f5[:, 0, 1] + f5[:, 0, 3] + f5[:, 4, 1] + f5[:, 4, 3]
            + f5[:, 1, 0] + f5[:, 3, 0] + f5[:, 1, 4] + f5[:, 3, 4]
        )
        cat = torch.cat([o_ctr, o_in_ax, o_in_dg, o_in_mx, o_bd_mid, o_bd_asym, o_bd_crn, o_bd_qtr], dim=-1)
        return self.out_mlp(cat.to(w_dt)).float()


# ---------------------------------------------------------------------------
# 2. Sparse Edge-Biased Heterogeneous Polygon Graph Transformer Layer
# ---------------------------------------------------------------------------


def _sparse_segment_softmax(scores: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Numerically stable sync-free sparse softmax over incoming edges per destination node ``dst``."""
    # scores: (E, H), dst: (E,) in [0, n_nodes)
    H = scores.shape[1]
    idx = dst[:, None].expand(-1, H)
    m = torch.full((n_nodes, H), -1e9, device=scores.device, dtype=torch.float32)
    m.scatter_reduce_(0, idx, scores.float(), reduce="amax", include_self=True)
    ex = torch.exp((scores.float() - m[dst]).clamp(min=-30.0, max=0.0))
    denom = torch.zeros((n_nodes, H), device=scores.device, dtype=torch.float32)
    denom.index_add_(0, dst, ex)
    return ex / denom[dst].clamp(min=1e-9)


class PolyGraphLayer(nn.Module):
    """Edge-biased sparse multi-head attention over ``E_adj`` (shared-wall neighbors) + ``E_ov`` (overlaps/crossings)
    + self-loops + per-page global context gate + Pre-LN FFN.
    """

    def __init__(
        self,
        dim: int = 128,
        heads: int = 4,
        ffn_dim: int = 256,
        drop_path: float = 0.10,
    ):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.scale = self.head_dim ** -0.5
        self.drop_path = float(drop_path)

        self.norm1 = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)

        # Edge-conditioned attention bias + value modulation (from pre-encoded dim-D edge embeddings)
        self.e_bias = nn.Linear(self.dim, self.heads)
        self.e_val = nn.Linear(self.dim, self.dim)

        # Lightweight per-page global context gate
        self.ctx_norm = nn.LayerNorm(self.dim)
        self.ctx_proj = nn.Linear(2 * self.dim, self.dim)
        self.ctx_gate = nn.Linear(2 * self.dim, self.dim)

        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, self.dim),
        )
        self.apply(_init_weights)

    def _drop_res(self, r: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path <= 0.0:
            return r
        keep = 1.0 - self.drop_path
        mask = (torch.rand((r.shape[0], 1), device=r.device, dtype=r.dtype) < keep).to(r.dtype) / keep
        return r * mask

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        e_emb: torch.Tensor,
        b_idx: torch.Tensor,
        n_batch: int,
    ) -> torch.Tensor:
        M, D = x.shape
        if M == 0:
            return x
        w_dt = self.q_proj.weight.dtype
        xn = self.norm1(x.to(w_dt))
        q = self.q_proj(xn).float().reshape(M, self.heads, self.head_dim)
        k = self.k_proj(xn).float().reshape(M, self.heads, self.head_dim)
        v = self.v_proj(xn).float().reshape(M, self.heads, self.head_dim)

        eb = self.e_bias(e_emb.to(w_dt)).float()  # (E, H)
        ev = self.e_val(e_emb.to(w_dt)).float().reshape(-1, self.heads, self.head_dim)

        scores = (q[dst] * k[src]).sum(dim=-1) * self.scale + eb  # (E, H)
        alpha = _sparse_segment_softmax(scores, dst, M)  # (E, H)
        msg = alpha[..., None] * (v[src] + ev)  # (E, H, dh)
        agg = torch.zeros((M, self.heads, self.head_dim), device=x.device, dtype=torch.float32)
        agg.index_add_(0, dst, msg)
        out_a = self.out_proj(agg.reshape(M, D).to(w_dt)).float()
        x = x + self._drop_res(out_a)

        # Per-page global context residual (zero cross-batch leakage!)
        xc = self.ctx_norm(x.to(w_dt)).float()
        bsum = torch.zeros((n_batch, D), device=x.device, dtype=torch.float32).index_add_(0, b_idx, xc)
        bcnt = torch.zeros(n_batch, device=x.device, dtype=torch.float32).index_add_(
            0, b_idx, torch.ones(M, device=x.device, dtype=torch.float32)
        )
        g_ctx = (bsum / bcnt.clamp(min=1.0)[:, None])[b_idx]
        cat_g = torch.cat([xc, g_ctx], dim=-1).to(w_dt)
        x = x + self._drop_res((torch.sigmoid(self.ctx_gate(cat_g)) * self.ctx_proj(cat_g)).float())

        # Pre-LN FFN
        x = x + self._drop_res(self.ffn(self.norm2(x.to(w_dt))).float())
        return x


# ---------------------------------------------------------------------------
# 3. PolyBRepHeadV68: Multimodal Closed-Polygon Graph Transformer & 3 Joint Heads
# ---------------------------------------------------------------------------


class PolyBRepHeadV68(nn.Module):
    """End-to-end Stage-2 neural closed-polygon B-Rep head (`~575K` params for `K_obj = 8`).

    Fuses 4 complementary streams per closed candidate polygon:
      1. Multi-membership boundary strokes (`h_stroke` mean+max + Stage-1 `prob` stats + Stage-1 `oprob`),
      2. Interior strokes (`h_stroke` mean + interior `prob` + presence),
      3. Strictly `D_4`-invariant oriented 5x5 RoI image pooling (`SymRoI5x5` on `/2 hi_map` + `/4 fpn_map`),
      4. Strictly `D_4`-invariant 28D polygon geometry (`poly_geo`).

    Processes the heterogeneous B-Rep graph (`E_adj` + bidirectional `E_ov`) through `depth` `PolyGraphLayer`
    blocks and predicts `(cls_logits (M, K_obj), iou_pred (M,), ov_logits (E_ov, 3))` jointly.
    """

    def __init__(
        self,
        stroke_dim: int = 64,
        obj_classes: int = 8,
        poly_dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        hi_dim: int = 32,
        fpn_dim: int = FPN_DIM,
        drop_path: float = 0.10,
    ):
        super().__init__()
        self.stroke_dim = int(stroke_dim)
        self.obj_classes = max(int(obj_classes), 2)
        self.poly_dim = int(poly_dim)

        self.bdry_proj = nn.Linear(2 * self.stroke_dim, 64)
        self.int_proj = nn.Linear(self.stroke_dim, 32)
        self.sym_roi = SymRoI5x5(hi_dim=hi_dim, fpn_dim=fpn_dim, sub_dim=16, out_dim=64)
        self.geo_enc = nn.Sequential(
            nn.LayerNorm(POLY_GEO_DIM),
            nn.Linear(POLY_GEO_DIM, 48),
            nn.GELU(),
        )

        # Node fusion: bdry(64) + b_prob(5) + b_oprob(K_obj) + int(32) + i_stat(2) + roi(64) + geo(48) = 215 + K_obj
        in_dim = 64 + 5 + self.obj_classes + 32 + 2 + 64 + 48
        self.node_enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )

        # Shared edge encoders across all graph layers (self, adjacency, directional overlap)
        self.self_edge_emb = nn.Parameter(torch.zeros(1, self.poly_dim))
        self.adj_enc = nn.Sequential(
            nn.LayerNorm(POLY_ADJ_DIM),
            nn.Linear(POLY_ADJ_DIM, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )
        self.ov_enc = nn.Sequential(
            nn.LayerNorm(POLY_OV_DIM),
            nn.Linear(POLY_OV_DIM, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.poly_dim),
        )

        self.layers = nn.ModuleList(
            [
                PolyGraphLayer(dim=self.poly_dim, heads=heads, ffn_dim=2 * self.poly_dim, drop_path=drop_path)
                for _ in range(int(depth))
            ]
        )
        self.final_norm = nn.LayerNorm(self.poly_dim)

        # Head 1: Dynamic multi-class polygon classification (0=other, 1..K-1 from dataset manifest)
        self.cls_head = nn.Sequential(
            nn.Linear(self.poly_dim, self.poly_dim),
            nn.GELU(),
            nn.Linear(self.poly_dim, self.obj_classes),
        )
        # Head 2: Continuous predicted IoU in [0, 1]
        self.iou_head = nn.Sequential(
            nn.Linear(self.poly_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Head 3: Strictly antisymmetric overlap resolver [KEEP_BOTH, A_WINS, B_WINS]
        ov_sym_in = 2 * self.poly_dim + 2 * self.obj_classes + 2 + POLY_OV_SYM_DIM
        self.ov_sym_mlp = nn.Sequential(
            nn.LayerNorm(ov_sym_in),
            nn.Linear(ov_sym_in, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        ov_dir_in = 3 * self.poly_dim + 2 * self.obj_classes + 2 + POLY_OV_DIM
        self.ov_dir_mlp = nn.Sequential(
            nn.LayerNorm(ov_dir_in),
            nn.Linear(ov_dir_in, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.apply(_init_weights)
        nn.init.normal_(self.self_edge_emb, std=0.02)

    def forward(
        self,
        h_stroke: torch.Tensor,
        prob_stroke: torch.Tensor,
        oprob_stroke: torch.Tensor | None,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        poly_data: dict[str, torch.Tensor],
        *,
        n_batch: int = 1,
    ) -> dict[str, torch.Tensor]:
        dev = h_stroke.device
        geo = poly_data["p68_geo"].to(dev, non_blocking=True).float()
        M = int(geo.shape[0])
        if M == 0:
            z = self.cls_head[-1].weight.sum() * 0.0
            return {
                "cls_logits": z.new_zeros((0, self.obj_classes), dtype=torch.float32),
                "iou_pred": z.new_zeros((0,), dtype=torch.float32),
                "ov_logits": z.new_zeros((0, 3), dtype=torch.float32),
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

        w_dt = self.bdry_proj.weight.dtype
        # Gentle 0.25x gradient coupling into Stage-1 trunk so Stage 2 enriches features without destabilizing E189
        hs_f = h_stroke.float()
        hs_eff = (0.25 * hs_f + 0.75 * hs_f.detach()) if self.training else hs_f
        ps_f = prob_stroke.detach().float()
        if oprob_stroke is not None and oprob_stroke.shape[1] == self.obj_classes:
            op_f = oprob_stroke.detach().float()
        else:
            op_f = torch.zeros((hs_f.shape[0], self.obj_classes), device=dev, dtype=torch.float32)

        # --- Stream A: Multi-membership boundary stroke pooling (shared flanges belong to BOTH polygons!) ---
        b_mean = torch.zeros((M, self.stroke_dim), device=dev, dtype=torch.float32)
        b_max = torch.full((M, self.stroke_dim), -1e4, device=dev, dtype=torch.float32)
        b_has = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmean = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmax = torch.zeros(M, device=dev, dtype=torch.float32)
        b_pmin = torch.ones(M, device=dev, dtype=torch.float32)
        b_p2 = torch.zeros(M, device=dev, dtype=torch.float32)
        b_phi = torch.zeros(M, device=dev, dtype=torch.float32)
        b_op = torch.zeros((M, self.obj_classes), device=dev, dtype=torch.float32)
        if bp.numel() > 0:
            w_tot = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, bp, bw)
            w_safe = w_tot.clamp(min=1e-6)
            b_has = (w_tot > 1e-4).float()
            hs_b = hs_eff[bs]
            b_mean.index_add_(0, bp, hs_b * bw[:, None])
            b_mean = b_mean / w_safe[:, None]
            b_max.scatter_reduce_(0, bp[:, None].expand_as(hs_b), hs_b, reduce="amax", include_self=True)
            b_max = torch.where(b_has[:, None] > 0.5, b_max, torch.zeros_like(b_max))

            pb = ps_f[bs]
            b_pmean.index_add_(0, bp, pb * bw)
            b_pmean = b_pmean / w_safe
            b_p2.index_add_(0, bp, (pb * pb) * bw)
            b_p2 = b_p2 / w_safe
            b_pmax.scatter_reduce_(0, bp, pb, reduce="amax", include_self=True)
            b_pmin.scatter_reduce_(0, bp, pb, reduce="amin", include_self=True)
            b_pmin = torch.where(b_has > 0.5, b_pmin, torch.zeros_like(b_pmin))
            b_phi.index_add_(0, bp, (pb >= 0.35).float() * bw)
            b_phi = b_phi / w_safe
            b_op.index_add_(0, bp, op_f[bs] * bw[:, None])
            b_op = b_op / w_safe[:, None]
        else:
            b_max.zero_()
            b_pmin.zero_()
        b_pstd = torch.sqrt((b_p2 - b_pmean * b_pmean).clamp(min=0.0))

        # --- Stream B: Interior stroke pooling ---
        i_mean = torch.zeros((M, self.stroke_dim), device=dev, dtype=torch.float32)
        i_pmean = torch.zeros(M, device=dev, dtype=torch.float32)
        i_has = torch.zeros(M, device=dev, dtype=torch.float32)
        if ip.numel() > 0:
            iw_tot = torch.zeros(M, device=dev, dtype=torch.float32).index_add_(0, ip, iw)
            iw_safe = iw_tot.clamp(min=1e-6)
            i_has = (iw_tot > 1e-4).float()
            i_mean.index_add_(0, ip, hs_eff[is_] * iw[:, None])
            i_mean = i_mean / iw_safe[:, None]
            i_pmean.index_add_(0, ip, ps_f[is_] * iw)
            i_pmean = i_pmean / iw_safe

        # --- Exposure-Bias Guard (TRAINING ONLY): break Stage-1 probability shortcut so Stage 2 uses geometry+RoI+graph! ---
        if self.training and "p68_y_cls" in poly_data:
            with torch.no_grad():
                yc_t = poly_data["p68_y_cls"].to(dev, non_blocking=True).long()
                # 55% of negative polygons get fake high Stage-1 prob + fake FG oprob
                cor_neg = (yc_t == 0) & (torch.rand(M, device=dev) < 0.55)
                if bool(cor_neg.any()):
                    nc = int(cor_neg.sum().item())
                    fp = 0.45 + 0.54 * torch.rand(nc, device=dev)
                    fspread = 0.02 + 0.18 * torch.rand(nc, device=dev)
                    b_pmean = b_pmean.clone()
                    b_pmax = b_pmax.clone()
                    b_pmin = b_pmin.clone()
                    b_pstd = b_pstd.clone()
                    b_phi = b_phi.clone()
                    b_pmean[cor_neg] = fp
                    b_pmax[cor_neg] = (fp + fspread).clamp(max=0.995)
                    b_pmin[cor_neg] = (fp - fspread).clamp(min=0.05)
                    b_pstd[cor_neg] = fspread * 0.5
                    b_phi[cor_neg] = (0.50 + 0.50 * torch.rand(nc, device=dev)).clamp(0.0, 1.0)
                    # Fake FG oprob on a random class 1..K-1
                    fake_c = torch.randint(1, self.obj_classes, (nc,), device=dev)
                    fake_hi = 0.40 + 0.55 * torch.rand(nc, device=dev)
                    fake_op = torch.full((nc, self.obj_classes), 0.0, device=dev)
                    fake_op.scatter_(1, fake_c[:, None], fake_hi[:, None])
                    rem = (1.0 - fake_hi) / max(self.obj_classes - 1, 1)
                    fake_op = fake_op + rem[:, None] * (1.0 - F.one_hot(fake_c, self.obj_classes).float())
                    b_op = b_op.clone()
                    b_op[cor_neg] = fake_op
                # 30% of positive polygons get weakened Stage-1 prob (simulating low-conf OOD ducts)
                cor_pos = (yc_t > 0) & (torch.rand(M, device=dev) < 0.30)
                if bool(cor_pos.any()):
                    np_c = int(cor_pos.sum().item())
                    fac = 0.35 + 0.50 * torch.rand(np_c, device=dev)
                    b_pmean = b_pmean.clone()
                    b_pmax = b_pmax.clone()
                    b_pmin = b_pmin.clone()
                    b_pmean[cor_pos] = (b_pmean[cor_pos] * fac).clamp(min=0.20)
                    b_pmax[cor_pos] = (b_pmax[cor_pos] * (fac + 0.15).clamp(max=1.0)).clamp(min=0.25)
                    b_pmin[cor_pos] = (b_pmin[cor_pos] * fac).clamp(min=0.05)

        b_emb = F.gelu(self.bdry_proj(torch.cat([b_mean, b_max], dim=-1).to(w_dt)).float())
        i_emb = F.gelu(self.int_proj(i_mean.to(w_dt)).float())
        roi_emb = self.sym_roi(hi_info, fpn_info, roi_xy, b_idx)
        geo_emb = self.geo_enc(geo.to(w_dt)).float()

        # Modality dropout during training (never let Stage 2 collapse onto a single modality)
        if self.training:
            m_st = (torch.rand((M, 1), device=dev) >= 0.25).float()
            m_ro = (torch.rand((M, 1), device=dev) >= 0.20).float()
            b_emb = b_emb * m_st
            i_emb = i_emb * m_st
            roi_emb = roi_emb * m_ro

        b_prob5 = torch.stack([b_pmean, b_pmax, b_pmin, b_pstd, b_phi], dim=-1)
        i_stat2 = torch.stack([i_pmean, i_has], dim=-1)
        node_in = torch.cat([b_emb, b_prob5, b_op, i_emb, i_stat2, roi_emb, geo_emb], dim=-1)
        u = self.node_enc(node_in.to(w_dt)).float()

        # --- Build unified directed edge list (self + E_adj + bidirectional antisymmetric E_ov) ---
        self_idx = torch.arange(M, device=dev, dtype=torch.long)
        src_parts = [self_idx]
        dst_parts = [self_idx]
        emb_parts = [self.self_edge_emb.float().expand(M, -1)]

        if adj_ij.numel() > 0:
            src_parts.append(adj_ij[:, 0])
            dst_parts.append(adj_ij[:, 1])
            emb_parts.append(self.adj_enc(adj_f.to(w_dt)).float())

        if ov_ij.numel() > 0:
            ov_f_rev = torch.cat([ov_f[:, :POLY_OV_SYM_DIM], -ov_f[:, POLY_OV_SYM_DIM:]], dim=-1)
            src_parts.append(ov_ij[:, 0])
            dst_parts.append(ov_ij[:, 1])
            emb_parts.append(self.ov_enc(ov_f.to(w_dt)).float())
            src_parts.append(ov_ij[:, 1])
            dst_parts.append(ov_ij[:, 0])
            emb_parts.append(self.ov_enc(ov_f_rev.to(w_dt)).float())

        src_all = torch.cat(src_parts, dim=0)
        dst_all = torch.cat(dst_parts, dim=0)
        e_all = torch.cat(emb_parts, dim=0)

        for layer in self.layers:
            u = layer(u, src_all, dst_all, e_all, b_idx, max(int(n_batch), 1))

        u_fin = self.final_norm(u.to(w_dt)).float()
        cls_logits = self.cls_head(u_fin.to(w_dt)).float()
        iou_pred = torch.sigmoid(self.iou_head(u_fin.to(w_dt)).float().squeeze(-1))

        # --- Strictly Antisymmetric Overlap Head: [KEEP_BOTH, A_WINS, B_WINS] ---
        if ov_ij.numel() > 0:
            ia, ib = ov_ij[:, 0], ov_ij[:, 1]
            ua, ub = u_fin[ia], u_fin[ib]
            ca, cb = torch.softmax(cls_logits[ia].detach(), dim=-1), torch.softmax(cls_logits[ib].detach(), dim=-1)
            qa, qb = iou_pred[ia].detach()[:, None], iou_pred[ib].detach()[:, None]
            f_sym = ov_f[:, :POLY_OV_SYM_DIM]
            f_anti = ov_f[:, POLY_OV_SYM_DIM:]

            sym_in = torch.cat(
                [
                    0.5 * (ua + ub),
                    (ua - ub).abs(),
                    0.5 * (ca + cb),
                    (ca - cb).abs(),
                    0.5 * (qa + qb),
                    (qa - qb).abs(),
                    f_sym,
                ],
                dim=-1,
            )
            z_kb = self.ov_sym_mlp(sym_in.to(w_dt)).float().squeeze(-1)

            dir_ab = torch.cat([ua, ub, ua - ub, ca, cb, qa, qb, f_sym, f_anti], dim=-1)
            dir_ba = torch.cat([ub, ua, ub - ua, cb, ca, qb, qa, f_sym, -f_anti], dim=-1)
            z_a = self.ov_dir_mlp(dir_ab.to(w_dt)).float().squeeze(-1)
            z_b = self.ov_dir_mlp(dir_ba.to(w_dt)).float().squeeze(-1)
            ov_logits = torch.stack([z_kb, z_a, z_b], dim=-1)
        else:
            ov_logits = (self.ov_sym_mlp[-1].weight.sum() + self.ov_dir_mlp[-1].weight.sum()) * 0.0 + u_fin.new_zeros((0, 3))

        return {
            "cls_logits": cls_logits,
            "iou_pred": iou_pred,
            "ov_logits": ov_logits,
        }


# ---------------------------------------------------------------------------
# 4. Calibrated Sqrt-Balanced Losses (Stage-1 Fix + Stage-2 Joint B-Rep Loss)
# ---------------------------------------------------------------------------


def _sqrt_balanced_focal_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    k_cls: int,
    *,
    min_cls: int = 0,
    gamma: float = 1.5,
    w_other: float = 1.0,
    max_w: float = 4.0,
    label_smoothing: float = 0.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sync-free sqrt inverse-frequency class-balanced focal cross-entropy.

    Replaces `E189`'s harsh `freq^-1.0` (which gave `72x` weight to rare `Elbow vuông`/`Tee` and caused
    false `Elbow vuông` bursts) with smooth `clip((mean_fg_cnt / cnt_c)^0.5, 0.5, max_w)` while keeping
    ``other`` calibrated at weight ``w_other``.
    """
    if logits.numel() == 0:
        return logits.sum() * 0.0
    lf = logits.float()
    tgt = target.long()
    ce = F.cross_entropy(lf, tgt, reduction="none", label_smoothing=float(label_smoothing))
    # Focal modulator from raw true-class probability
    log_p = F.log_softmax(lf, dim=-1).gather(1, tgt[:, None]).squeeze(1)
    pt = torch.exp(log_p.clamp(min=-30.0, max=0.0))
    per = ((1.0 - pt) ** float(gamma)) * ce

    # Count present classes without CPU syncs
    counts = torch.zeros(int(k_cls), device=lf.device, dtype=torch.float32)
    counts.scatter_add_(0, tgt, torch.ones_like(per))
    fg_start = max(1, int(min_cls))
    fg_cnts = counts[fg_start:]
    fg_pres = fg_cnts > 0.5
    mean_fg = (fg_cnts * fg_pres.float()).sum() / fg_pres.float().sum().clamp(min=1.0)

    cw = torch.ones(int(k_cls), device=lf.device, dtype=torch.float32)
    cw[0] = float(w_other)
    if fg_start < int(k_cls):
        raw_fg = torch.sqrt((mean_fg / fg_cnts.clamp(min=1.0)).clamp(min=1e-4)).clamp(0.5, float(max_w))
        cw[fg_start:] = torch.where(fg_pres, raw_fg, torch.ones_like(raw_fg))
        # Normalize present FG weights around 1.0 so other weight stays calibrated
        fg_avg = (cw[fg_start:] * fg_pres.float()).sum() / fg_pres.float().sum().clamp(min=1.0)
        cw[fg_start:] = cw[fg_start:] / fg_avg.clamp(min=1e-4)

    w_tok = cw[tgt]
    if weight is not None:
        w_tok = w_tok * weight.to(w_tok.dtype)
    return (per * w_tok).sum() / w_tok.sum().clamp(min=1.0)


def poly_brep_loss_v68(
    poly_out: dict[str, torch.Tensor] | None,
    b: dict,
    *,
    cls_w: float = 1.0,
    iou_w: float = 1.5,
    ov_w: float = 0.60,
) -> torch.Tensor:
    """Joint Stage-2 closed-polygon supervision (`cls_head` + `iou_head` + antisymmetric `ov_head`)."""
    if not poly_out or "p68_y_cls" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)

    cls_logits = poly_out["cls_logits"]
    iou_pred = poly_out["iou_pred"]
    ov_logits = poly_out["ov_logits"]
    dev = cls_logits.device
    zero_t = (cls_logits.sum() + iou_pred.sum() + ov_logits.sum()) * 0.0
    M = int(cls_logits.shape[0])
    if M == 0:
        return zero_t

    y_cls = b["p68_y_cls"].to(dev, non_blocking=True).long()
    y_iou = b["p68_y_iou"].to(dev, non_blocking=True).float()
    y_ov = b["p68_y_ov"].to(dev, non_blocking=True).long()
    k_cls = int(cls_logits.shape[1])

    # 1. Dynamic multi-class focal CE on non-ignored polygons (y_cls >= 0; -1 is the [0.30, 0.55) IoU band)
    ok_c = y_cls >= 0
    if bool(ok_c.any()):
        l_cls = _sqrt_balanced_focal_ce(
            cls_logits[ok_c], y_cls[ok_c].clamp(0, k_cls - 1), k_cls,
            min_cls=0, gamma=1.5, w_other=1.0, max_w=4.0, label_smoothing=0.02,
        )
    else:
        l_cls = zero_t

    # 2. Continuous IoU regression across ALL M proposals (including ambiguous partial polygons!)
    l_iou = F.smooth_l1_loss(iou_pred.float(), y_iou.clamp(0.0, 1.0), beta=0.10)

    # 3. Antisymmetric overlap resolution CE (2.0x weight on KEEP_BOTH for 3D duct crossings!)
    if ov_logits.shape[0] > 0 and y_ov.numel() == ov_logits.shape[0]:
        ok_o = (y_ov >= 0) & (y_ov <= 2)
        if bool(ok_o.any()):
            ov_cw = torch.tensor([2.0, 1.0, 1.0], device=dev, dtype=torch.float32)
            l_ov = F.cross_entropy(ov_logits[ok_o].float(), y_ov[ok_o], weight=ov_cw)
        else:
            l_ov = zero_t
    else:
        l_ov = zero_t

    return float(cls_w) * l_cls + float(iou_w) * l_iou + float(ov_w) * l_ov


def object_centric_loss_v68(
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
    """Calibrated Stage-1 ``UnifiedObjectRefinerV67`` loss fixing `E189`'s two verified bugs (`F364`):
      1. ``0.80 * l_pfg + 0.20 * l_pbg`` instead of 50/50 (stops inflating `p_other` prior on true objects),
      2. ``_sqrt_balanced_focal_ce`` (`freq^-0.5`, cap `4.0`) instead of `freq^-1.0` (`72x` rare-class distortion).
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
            h_e, b, gt_root_full, gt_valid, p_s, gi, gj, gk, same_p, hi_info=hi_info, facing_feat6=facing_feat6,
        )
        if gt_ar.numel() > 0:
            l_gt_obj = F.binary_cross_entropy_with_logits(z_gt_slot[gt_ar], torch.ones(len(gt_ar), device=dev))
            has_gt_obj = torch.tensor(True, device=dev)
        if has_ocls_t and ocls_flat is not None and z_gt_cls_slot is not None:
            k_c = int(refiner.obj_classes)
            oc_v = ocls_flat[gt_valid].clamp(0, k_c - 1)
            Lv = L[gt_valid]
            cls_w = torch.zeros((n_gt, k_c), device=dev, dtype=torch.float32)
            cls_w.index_add_(0, gt_inv, F.one_hot(oc_v, num_classes=k_c).float() * Lv[:, None])
            best_fg_w, best_fg_c = cls_w[:, 1:].max(dim=-1)
            gt_obj_cls = torch.where(best_fg_w > 0.0, best_fg_c + 1, torch.zeros_like(best_fg_c))
            valid_c = gt_obj_cls > 0
            if bool(valid_c.any()):
                l_gt_cls = _sqrt_balanced_focal_ce(
                    z_gt_cls_slot[gt_rep[valid_c]], gt_obj_cls[valid_c], k_c, min_cls=1, gamma=1.5, max_w=4.0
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
                _sqrt_balanced_focal_ce(
                    z_cls_slot[active_roots[pos_c_m]], best_gt_c[active_roots[pos_c_m]], k_c, min_cls=1, gamma=1.5, max_w=4.0
                )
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
                # Calibrated 80/20 weighting (fixes E189's 50/50 p_other prior inflation!)
                l_pr_cls = 0.80 * l_pfg + 0.20 * l_pbg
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

    # Keep Stage-1 denoising untouched (reuse clean v67 denoising branch via lightweight inline pass)
    l_den = zero_t
    if denoise_w > 0 and refiner.training and refiner.obj_mask_p > 0:
        from .openstroke51 import shiloach_vishkin_cc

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
# 5. Full OpenStroke68Poly Model (Stage-1 v67 + Stage-2 PolyBRepHeadV68)
# ---------------------------------------------------------------------------


class OpenStroke68Poly(OpenStroke67Poly):
    """OpenStroke68-Poly: End-to-End Neural Closed-Polygon B-Rep 2D CAD Architecture."""

    def __init__(
        self,
        n_features: int,
        *args,
        poly_v68: bool = True,
        poly_dim: int = 128,
        poly_depth: int = 4,
        poly_heads: int = 4,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.poly_v68 = bool(poly_v68)
        self.poly_dim = int(poly_dim)
        self.poly_depth = int(poly_depth)
        self.poly_heads = int(poly_heads)
        self.last_poly_v68: dict[str, torch.Tensor] | None = None
        self._capture_v68_ctx: bool = False
        self._last_v68_ctx: dict[str, Any] | None = None

        dim0 = int(self.config["dims"][0])
        k_obj = max(int(self.obj_classes), 2)
        if self.poly_v68:
            self.poly_head_v68 = PolyBRepHeadV68(
                stroke_dim=dim0,
                obj_classes=k_obj,
                poly_dim=self.poly_dim,
                depth=self.poly_depth,
                heads=self.poly_heads,
                hi_dim=32,
                fpn_dim=FPN_DIM,
                drop_path=0.10,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
                self.img.keep_fpn_map = True
        else:
            self.poly_head_v68 = None

        self.config.update(
            arch="openstroke68-poly",
            poly_v68=self.poly_v68,
            poly_dim=self.poly_dim,
            poly_depth=self.poly_depth,
            poly_heads=self.poly_heads,
        )

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        # Capture hi_info & fpn_info BEFORE super()._after_belief clears img.last_hi_info!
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

        if self.poly_v68 and self.poly_head_v68 is not None and "p68_geo" in b:
            B, N, C = h.shape
            prob_s = torch.sigmoid(z_out.detach().float()).reshape(B * N)
            if self.last_obj_cls is not None:
                oprob_s = torch.softmax(self.last_obj_cls.detach().float(), dim=-1).reshape(B * N, -1)
            else:
                oprob_s = None
            self.last_poly_v68 = self.poly_head_v68(
                h.reshape(B * N, C),
                prob_s,
                oprob_s,
                hi_info,
                fpn_info,
                b,
                n_batch=B,
            )
        else:
            self.last_poly_v68 = None
        return z_out

    @torch.no_grad()
    def predict_poly_v68(
        self,
        h_stroke: torch.Tensor,
        prob: np.ndarray,
        oprob: np.ndarray | None,
        hi_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        fpn_info: tuple[torch.Tensor, torch.Tensor, int] | None,
        segs,
        curved: np.ndarray | None,
        *,
        center_xy: tuple[float, float] | np.ndarray,
        edges: np.ndarray | None = None,
        length: np.ndarray | None = None,
        prop_thr: float = 0.25,
        fg_thr: float = 0.45,
        keep_both_thr: float = 0.45,
        iou_min: float = 0.30,
        max_polys: int = 1200,
    ) -> dict[str, Any]:
        """Run Stage-2 closed-polygon proposal + ``PolyBRepHeadV68`` + deterministic decoder on one full page.

        Returns both final closed ``objects`` AND raw candidate predictions (``polys``, ``cls_probs``,
        ``iou_pred``, ``ov_ij``, ``ov_probs``, ``bdry_p``, ``bdry_s``, ``is_open``) so the Web Viewer can
        adjust ``fg_thr`` interactively in < 2 ms without re-running the neural network.
        """
        names = list(self.obj_class_names) if self.obj_class_names else (
            ["other"] + [f"obj_{k}" for k in range(1, max(int(self.obj_classes), 2))]
        )
        if self.poly_head_v68 is None or len(prob) == 0:
            return {
                "objects": [],
                "polys": [],
                "is_open": np.zeros(0, dtype=bool),
                "cls_probs": np.zeros((0, len(names)), dtype=np.float32),
                "iou_pred": np.zeros(0, dtype=np.float32),
                "ov_ij": np.zeros((0, 2), dtype=np.int64),
                "ov_probs": np.zeros((0, 3), dtype=np.float32),
                "bdry_p": np.zeros(0, dtype=np.int64),
                "bdry_s": np.zeros(0, dtype=np.int64),
                "obj_class_names": names,
            }

        from ..poly_brep import build_poly_brep_graph, decode_v68_objects, propose_closed_polygons

        polys, is_open = propose_closed_polygons(
            segs,
            prob,
            curved,
            thr=prop_thr,
            edges=edges,
            edges_are_probs=True,
            length=length,
            allow_open_corridors=True,
            use_f261=False,
            max_polys=max_polys,
        )
        if not polys:
            return {
                "objects": [],
                "polys": [],
                "is_open": np.zeros(0, dtype=bool),
                "cls_probs": np.zeros((0, len(names)), dtype=np.float32),
                "iou_pred": np.zeros(0, dtype=np.float32),
                "ov_ij": np.zeros((0, 2), dtype=np.int64),
                "ov_probs": np.zeros((0, 3), dtype=np.float32),
                "bdry_p": np.zeros(0, dtype=np.int64),
                "bdry_s": np.zeros(0, dtype=np.int64),
                "obj_class_names": names,
            }

        graph = build_poly_brep_graph(
            polys,
            is_open,
            segs,
            curved,
            center_xy=center_xy,
            n_shapes=len(prob),
        )
        dev = next(self.poly_head_v68.parameters()).device
        M = len(polys)
        poly_t = {
            "p68_geo": torch.from_numpy(graph["poly_geo"]),
            "p68_roi": torch.from_numpy(graph["poly_roi_xy"]),
            "p68_bidx": torch.zeros(M, dtype=torch.long),
            "p68_bdry_p": torch.from_numpy(graph["bdry_p"]),
            "p68_bdry_s": torch.from_numpy(graph["bdry_s"]),
            "p68_bdry_w": torch.from_numpy(graph["bdry_w"]),
            "p68_int_p": torch.from_numpy(graph["int_p"]),
            "p68_int_s": torch.from_numpy(graph["int_s"]),
            "p68_int_w": torch.from_numpy(graph["int_w"]),
            "p68_adj_ij": torch.from_numpy(graph["adj_ij"]),
            "p68_adj_f": torch.from_numpy(graph["adj_feat"]),
            "p68_ov_ij": torch.from_numpy(graph["ov_ij"]),
            "p68_ov_f": torch.from_numpy(graph["ov_feat"]),
        }
        hs_t = h_stroke.to(dev, non_blocking=True)
        pr_t = torch.from_numpy(np.asarray(prob, dtype=np.float32)).to(dev, non_blocking=True)
        op_t = (
            torch.from_numpy(np.asarray(oprob, dtype=np.float32)).to(dev, non_blocking=True)
            if oprob is not None
            else None
        )
        was_train = self.poly_head_v68.training
        self.poly_head_v68.eval()
        try:
            out = self.poly_head_v68(hs_t, pr_t, op_t, hi_info, fpn_info, poly_t, n_batch=1)
        finally:
            if was_train:
                self.poly_head_v68.train()

        cls_probs = torch.softmax(out["cls_logits"].float(), dim=-1).cpu().numpy().astype(np.float32)
        iou_pred = out["iou_pred"].float().cpu().numpy().astype(np.float32)
        ov_probs = (
            torch.softmax(out["ov_logits"].float(), dim=-1).cpu().numpy().astype(np.float32)
            if out["ov_logits"].shape[0] > 0
            else np.zeros((0, 3), dtype=np.float32)
        )
        objs = decode_v68_objects(
            polys,
            cls_probs,
            iou_pred,
            graph["ov_ij"],
            ov_probs,
            names,
            bdry_p=graph["bdry_p"],
            bdry_s=graph["bdry_s"],
            bdry_w=graph["bdry_w"],
            prob=prob,
            fg_thr=fg_thr,
            keep_both_thr=keep_both_thr,
            iou_min=iou_min,
            is_open=is_open,
        )
        return {
            "objects": objs,
            "polys": polys,
            "is_open": is_open,
            "cls_probs": cls_probs,
            "iou_pred": iou_pred,
            "ov_ij": graph["ov_ij"],
            "ov_probs": ov_probs,
            "bdry_p": graph["bdry_p"],
            "bdry_s": graph["bdry_s"],
            "bdry_w": graph["bdry_w"],
            "obj_class_names": names,
        }


__all__ = [
    "POLY_V68_LOSS_W",
    "OPENSTROKE68_POLY_ARCH",
    "OS68_OPTIONAL_PREFIXES",
    "OS68_NEW_PARAM_PREFIXES",
    "SymRoI5x5",
    "PolyGraphLayer",
    "PolyBRepHeadV68",
    "poly_brep_loss_v68",
    "object_centric_loss_v68",
    "OpenStroke68Poly",
]
