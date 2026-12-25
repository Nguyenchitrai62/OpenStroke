"""OpenStroke48: Universal CAD Vector+Image Backbone (docs/OPENSTROKE48.md).

Grounded in primary vector-CAD and Graph Transformer literature (AGENTS.md §0.10):
  1. **BidirectionalPathEncoder** (VecFormer, Wei et al., NeurIPS 2025): reversal- and dihedral-invariant 1D path
     convolution over local segment lengths, turning angles, and curvature sign-coherence along the 16 arc-length
     samples of each primitive, fixing ``ShapeEncoder``'s unordered point-bag blindness to arcs/circles/zigzags/bars.
  2. **EndpointImageFusion** (``ImageBranchV48``): reversal-invariant symmetric/antisymmetric FPN stride-4 readout
     at stroke endpoints ``[0.5*(f0+f1), |f0-f1|]`` (P=2, 8x cheaper than 16-pt mean), curing 16x mean dilution of
     localized endpoint symbols (sprinklers, valves, flanges, arrowheads, DN/size callouts) without ``StrokeContext``'s
     scale-brittle perpendicular offsets.
  3. **DirectedJunctionGeo + EdgeEvolvingGraphAttention** (GAT-CADNet RSE/CEE, Zheng et al., CVPR 2022; GATv2,
     Brody et al., ICLR 2022; EGT, Hussain et al., KDD 2022; Graphormer centrality, Ying et al., NeurIPS 2021):
     expands static 6D symmetric edge geometry with 6D symmetric junction features (collinearity vs parallel walls,
     T-junction asymmetry, exact endpoint-to-endpoint gap, relative gap ratio, degree centrality/contrast) + 4D
     antisymmetric directed edge features (T-stem vs main, signed length/width/degree contrast), plus a 32D
     evolving edge channel updated across GAT layers with query-conditioned dynamic edge attention and cascaded
     attention summary feeding ``EdgeHeadV48`` (while preserving 6D ``edge_mlp.geo`` parity for ``supplement_fg_edges``).
  4. **StyleAndGlobalVirtualContext** (SymPoint-V2 LFE, Liu et al., arXiv:2407.01928; Exphormer virtual global nodes,
     Shirzad et al., ICML 2023; GraphGPS, Rampasek et al., NeurIPS 2022): computes LIVE post-augment visual style IDs
     strictly from ``b['x']`` (0 PDF layers, 0 pre-restyle shortcut leak) with stochastic style-collapse regularization,
     runs self-attention across style cohorts + K=4 learnable global page virtual tokens, and broadcasts back via a
     per-stroke gate.
  5. **ComponentVirtualBridge + EdgeGatedDiffusion** (Exphormer virtual nodes + APPNP Personalized PageRank,
     Gasteiger et al., ICLR 2019): sync-free pure-PyTorch Shiloach-Vishkin connected components on style-consistent
     links with learned attention-weighted component pooling (infinite-hop propagation of CNN+vector landmarks) plus
     an 8-step learned edge-gated APPNP diffusion block (expanding selective topological reach from 4 to 12+ hops
     with zero over-smoothing and zero cross-boundary bleeding).

Every new residual branch is zero-initialized on its output projection only, guaranteeing exact Step-0 warm-start
equivalence (atol <= 1e-5) when loading OpenStroke46 (E151 HVAC) or OpenStroke47 (E154 FIRE) checkpoints, and
cleanly supporting dynamic ``stroke_classes=1`` (HVAC + edge/group heads), ``stroke_classes=3`` (FIRE), and
``stroke_classes=K`` (PLUMBING / electrical / general multi-service CAD).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LEVEL_CELLS, LOG_WIDTH, STROKE, TYPE_COLS
from ..features import FEATURE_NAMES
from .image_branch import FPN_DIM, ImageBranch, _proj_map, _sample_ep, _sample_mean, render, render_multi
from .lean import exchange, light_recompute, norm_first
from .openstroke2 import (
    DIR_COS_I,
    DIR_SIN_I,
    LOG_LEN_I,
    EdgeHead,
    GraphAttention,
    OpenStroke2,
    _init_weights,
    compute_graph_topo,
    edge_geometry,
    flat_links,
    gather_tokens,
    link_context,
    precompute_sdpa_splits,
    topo_mode_of,
)

_FRAC_C_I = FEATURE_NAMES.index("frac_c")

#: New module prefixes added by OpenStroke48 (for seamless warm-start from OpenStroke41..47 checkpoints).
OS48_OPTIONAL_PREFIXES = (
    "path_enc.",
    "edge_init.",
    "style_ctx.",
    "comp_ctx.",
    "topo_diff.",
    "img.proj_ep_",
    "gat.",
    "edge_mlp.",
)

#: Canonical architecture switch dict for registration in ``openstroke.models.ARCHS["openstroke48"]``.
OPENSTROKE48_ARCH = dict(
    image_branch=True,
    img_lum=True,
    img_fpn=True,
    img_cad_v2=True,
    img_max_px=2048,
    no_layers=True,
    rel_attn=4,
    edge_style=True,
    graph_topo_uni=True,
    path_conv=True,
    ep_img=True,
    edge_geo_v2=True,
    edge_evol=True,
    style_global=True,
    topo_diffuse=True,
)


def _zero_linear(lin: nn.Linear) -> None:
    nn.init.zeros_(lin.weight)
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)


# ---------------------------------------------------------------------------
# 1. VecFormer-inspired Bidirectional Path/Curvature Sequence Encoder
# ---------------------------------------------------------------------------


class BidirectionalPathEncoder(nn.Module):
    """Reversal- and dihedral-invariant 1D path convolution along a shape's P arc-length samples.

    Computes 8 invariant per-point geometric path descriptors:
      [r_k, ell_avg_k, cos_turn_k, abs_sin_turn_k, coh_turn_k, sym_t_k, d_end, log1p(scale)/5]
    plus 2 global turning summaries [total_abs_turn/4, net_turn_coherence], runs a symmetrized
    forward+reverse 1D conv stack, pools [mean, max], and projects through a zero-init residual.
    """

    def __init__(self, dim: int, n_points: int = 16, hidden: int = 32):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.conv1 = nn.Conv1d(8, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(2 * hidden + 2)
        self.out = nn.Linear(2 * hidden + 2, dim)
        t = torch.linspace(0.0, 1.0, n_points)
        self.register_buffer("sym_t", torch.minimum(t, 1.0 - t), persistent=False)
        self.apply(_init_weights)
        _zero_linear(self.out)

    def _encode_chunk(self, pts_c: torch.Tensor) -> torch.Tensor:
        """pts_c: (B, M, P, 2) -> (B, M, dim)."""
        B, M, P, _ = pts_c.shape
        with torch.no_grad():
            pf = pts_c.float()
            # Euclidean max radius is invariant to arbitrary SO(2) rotations & reflections
            rad = pf.norm(dim=-1)  # (B, M, P)
            scale = rad.amax(dim=-1, keepdim=True).clamp(min=1e-3)  # (B, M, 1)
            p = pf / scale[..., None]  # (B, M, P, 2)
            r_k = rad / scale  # (B, M, P)

            # Consecutive directed segments (P - 1)
            seg = p[:, :, 1:, :] - p[:, :, :-1, :]  # (B, M, P-1, 2)
            ell = seg.norm(dim=-1)  # (B, M, P-1)
            u = seg / ell.clamp(min=1e-6)[..., None]

            # Symmetric per-point average adjacent segment length (P)
            ell_pad = F.pad(ell, (1, 1), mode="replicate")
            ell_avg = 0.5 * (ell_pad[:, :, :-1] + ell_pad[:, :, 1:])  # (B, M, P)

            # Interior vertex turning angles (P - 2 -> padded to P with 0 at endpoints)
            u0, u1 = u[:, :, :-1, :], u[:, :, 1:, :]
            valid_turn = (ell[:, :, :-1] > 1e-5) & (ell[:, :, 1:] > 1e-5)
            cos_t = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0) * valid_turn
            cross_t = (u0[..., 0] * u1[..., 1] - u0[..., 1] * u1[..., 0]).clamp(-1.0, 1.0) * valid_turn
            abs_sin_t = cross_t.abs()

            # Reflection- & reversal-invariant curvature sign-coherence:
            # Both reflection and reversal flip the sign of EVERY cross_t -> product with net_turn is invariant!
            net_turn = cross_t.sum(dim=-1, keepdim=True)  # (B, M, 1)
            net_dir = net_turn / torch.sqrt(net_turn * net_turn + 1e-4)
            coh_t = cross_t * net_dir  # >0: convex arc/circle/box; <0: zigzag/S-curve inflection

            cos_p = F.pad(cos_t, (1, 1), value=0.0)
            abs_sin_p = F.pad(abs_sin_t, (1, 1), value=0.0)
            coh_p = F.pad(coh_t, (1, 1), value=0.0)

            sym_t = self.sym_t.to(device=pf.device, dtype=pf.dtype)
            if sym_t.shape[0] != P:
                t_dyn = torch.linspace(0.0, 1.0, P, device=pf.device, dtype=pf.dtype)
                sym_t = torch.minimum(t_dyn, 1.0 - t_dyn)
            sym_t_b = sym_t.view(1, 1, P).expand(B, M, P)
            d_end = (p[:, :, -1, :] - p[:, :, 0, :]).norm(dim=-1, keepdim=True).expand(B, M, P)
            lscale = (torch.log1p(scale) / 5.0).expand(B, M, P)

            # (B*M, 8, P)
            seq = torch.stack([r_k, ell_avg, cos_p, abs_sin_p, coh_p, sym_t_b, d_end, lscale], dim=-2)
            seq_flat = seq.reshape(B * M, 8, P).to(self.conv1.weight.dtype)
            tot_turn = abs_sin_t.sum(dim=-1)  # (B, M)
            net_ratio = net_turn.squeeze(-1).abs() / tot_turn.clamp(min=1e-3)
            net_ratio = torch.where(tot_turn > 1e-3, net_ratio.clamp(0.0, 1.0), torch.zeros_like(net_ratio))
            g_turn = torch.stack([tot_turn.clamp(max=8.0) / 4.0, net_ratio], dim=-1).reshape(B * M, 2)

        # Exact reversal-symmetry fast-path during no_grad inference/val (zero backward scatter/gather cost):
        # when grad is enabled, direct batched fwd+rev stays fastest and avoids index_copy_backward overhead.
        if not torch.is_grad_enabled():
            BM = seq_flat.shape[0]
            seq_rev = seq_flat.flip(-1)
            asym_idx = torch.nonzero((seq_flat - seq_rev).abs().amax(dim=(1, 2)) > 1e-5, as_tuple=False).flatten()
            n_asym = int(asym_idx.numel())
            if n_asym == 0:
                y_fwd = F.gelu(self.conv2(F.gelu(self.conv1(seq_flat))))
                y = 0.5 * (y_fwd + y_fwd.flip(-1))
            elif n_asym < (BM * 3) // 4:
                y_all = F.gelu(self.conv2(F.gelu(self.conv1(torch.cat([seq_flat, seq_rev[asym_idx]], dim=0)))))
                y_fwd, y_rev_a = y_all[:BM], y_all[BM:]
                y = 0.5 * (y_fwd + y_fwd.flip(-1))
                y = y.index_copy(0, asym_idx, 0.5 * (y_fwd[asym_idx] + y_rev_a.flip(-1)))
            else:
                y_fwd, y_rev = F.gelu(self.conv2(F.gelu(self.conv1(torch.cat([seq_flat, seq_rev], dim=0))))).chunk(2, dim=0)
                y = 0.5 * (y_fwd + y_rev.flip(-1))
        else:
            seq_both = torch.cat([seq_flat, seq_flat.flip(-1)], dim=0)
            y_fwd, y_rev = F.gelu(self.conv2(F.gelu(self.conv1(seq_both)))).chunk(2, dim=0)
            y = 0.5 * (y_fwd + y_rev.flip(-1))  # (B*M, H, P)

        pooled = torch.cat([y.mean(dim=-1), y.amax(dim=-1), g_turn.to(y.dtype)], dim=-1)
        return self.out(self.norm(pooled)).reshape(B, M, self.dim)

    def forward(self, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, P, _ = pts.shape
        if N == 0 or P < 3:
            return pts.new_zeros((B, N, self.dim))
        if torch.is_grad_enabled():
            chunk = 16384
        elif pts.device.type == "cpu":
            chunk = 8192
        else:
            chunk = 65536
        if N <= chunk:
            out = light_recompute(self, self._encode_chunk, pts)
        else:
            out = torch.cat([light_recompute(self, self._encode_chunk, pts[:, s:s + chunk]) for s in range(0, N, chunk)], dim=1)
        return out * mask[..., None].to(out.dtype)


# ---------------------------------------------------------------------------
# 2. Endpoint-Aware FPN Image Branch (exact ImageBranch state_dict parity)
# ---------------------------------------------------------------------------


class ImageBranchV48(ImageBranch):
    """Subclass of ``ImageBranch`` adding zero-init reversal-invariant endpoint FPN sampling.

    Keeps 100% of ``ImageBranch`` parameter names identical (``stem``, ``layer2/3/4``, ``lat``,
    ``smooth``, ``cad_stem``, ``proj``, ``proj_fpn``) and prefixes new layers with ``proj_ep_``
    so ``trainer.param_groups`` assigns lr_scale=1.0 automatically and ``load_weights`` warm-starts
    directly from OpenStroke46/47 checkpoints with exact Step-0 parity.
    """

    def __init__(self, dim: int, *args, ep_img: bool = True, ep_dim: int = 32, **kwargs):
        super().__init__(dim, *args, **kwargs)
        self.ep_img = bool(ep_img and self.use_fpn)
        if self.ep_img:
            self.proj_ep_map = nn.Linear(FPN_DIM, ep_dim, bias=False)
            self.proj_ep_out = nn.Linear(2 * ep_dim, dim)
            nn.init.xavier_uniform_(self.proj_ep_map.weight)
            _zero_linear(self.proj_ep_out)
        else:
            self.proj_ep_map = None
            self.proj_ep_out = None

    def forward(self, b: dict) -> torch.Tensor:
        if not self.ep_img:
            return super().forward(b)
        mask = b["mask0"] > 0
        drawn = mask & ~b["mae"] if "mae" in b else mask
        dark = None
        xf = b["x"].float() if (self.lum or self.cad_stem is not None) else None
        if self.lum:
            rgb = torch.where(xf[..., HAS_STROKE:HAS_STROKE + 1] > 0.5, xf[..., STROKE], xf[..., FILL])
            dark = (1.0 - (rgb * self.lum_w).sum(-1)).clamp(0.05, 1.0)
        abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).float()
        need_aux = self.use_fpn and self.aux_head is not None and self.training and "label" in b and "mae" not in b
        c_map = None
        if self.use_fpn and self.cad_stem is not None:
            w_val = (xf[..., LOG_WIDTH] / 3.0).clamp(0.0, 1.0) * (xf[..., HAS_STROKE] > 0.5).float()
            f_val = xf[..., HAS_FILL]
            chans = [(dark, False), (w_val, False), (f_val, True)]
            if self.img_cad_v2:
                c_val = (xf[..., _FRAC_C_I] > 0.05).float()
                chans.append((c_val, True))
            if need_aux:
                chans.append((b["label"].float(), False))
            maps, scale, S = render_multi(b["xy0"], b["pts"], drawn, chans, self.ppt, self.max_px, abs_pts=abs_pts)
            ink, w_map, f_map = maps[0], maps[1], maps[2]
            if self.img_cad_v2:
                c_map = maps[3]
                lab_map = maps[4] if need_aux else None
            else:
                lab_map = maps[3] if need_aux else None
        elif need_aux:
            maps, scale, S = render_multi(
                b["xy0"], b["pts"], drawn, [(dark, False), (b["label"].float(), False)],
                self.ppt, self.max_px, abs_pts=abs_pts,
            )
            ink, lab_map = maps[0], maps[1]
            w_map = f_map = None
        else:
            ink, scale, S = render(b["xy0"], b["pts"], drawn, self.ppt, self.max_px, ink=dark, abs_pts=abs_pts)
            w_map = f_map = lab_map = None

        x = (1.0 - ink).expand(-1, 3, -1, -1)
        use_cl = bool(getattr(self, "_channels_last", False))
        f4 = None
        if self.backbone_name == "hgnetv2_b5":
            if use_cl:
                x = x.contiguous(memory_format=torch.channels_last)
            f1, f2, f3, f4 = self.hg(x)
        else:
            x = (x - self.mean) / self.std
            if use_cl:
                x = x.contiguous(memory_format=torch.channels_last)
            f1 = self.stem(x)
            f2 = self.layer2(f1)
            f3 = self.layer3(f2)

        grid = (abs_pts * (scale / (S / 2))[:, None, None, None]).clamp(-1, 1)
        c2 = f2.shape[1]
        proj_first = self.proj.out_features < c2
        if proj_first:
            f2p = _proj_map(f2, self.proj.weight[:, :c2])
            f3p = _proj_map(f3, self.proj.weight[:, c2:])
            out = _sample_mean(f2p.float(), grid) + _sample_mean(f3p.float(), grid) + self.proj.bias.float()
        else:
            g = torch.cat([_sample_mean(f2.float(), grid), _sample_mean(f3.float(), grid)], dim=-1)
            out = self.proj(g)

        p = self.lat[3](f4 if f4 is not None else self.layer4(f3))
        for lat, f in zip(self.lat[2::-1], (f3, f2, f1)):
            p = lat(f) + F.interpolate(p, size=f.shape[-2:], mode="nearest")
        p = self.smooth(p)
        if self.cad_stem is not None:
            cad_in = torch.cat([w_map, f_map, c_map], dim=1) if self.img_cad_v2 else torch.cat([w_map, f_map], dim=1)
            cad_in = cad_in.to(p.dtype)
            if use_cl:
                cad_in = cad_in.contiguous(memory_format=torch.channels_last)
            p = p + self.cad_stem(cad_in, p.shape[-2:])
        if proj_first and self.proj_fpn.out_features < p.shape[1]:
            pp = _proj_map(p, self.proj_fpn.weight)
            out = out + _sample_mean(pp.float(), grid) + self.proj_fpn.bias.float()
        else:
            gp = _sample_mean(p.float(), grid)
            out = out + self.proj_fpn(gp)

        # Endpoint-specific symmetric/antisymmetric FPN readout (P=2, reversal-invariant, 0 fixed pt offsets)
        if grid.shape[2] >= 2 and grid.shape[1] > 0:
            ep_map = _proj_map(p, self.proj_ep_map.weight).float()  # (B, ep_dim, H, W)
            g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)  # (B, N, 2, 2)
            f0, f1 = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1), (f0 - f1).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        if self.stroke_context is not None:
            out = out + self.stroke_context(p, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)
        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]


# ---------------------------------------------------------------------------
# 3. Directed Junction Geometry + Edge-Evolving Dynamic Graph Attention
# ---------------------------------------------------------------------------


@torch.no_grad()
def directed_junction_geometry(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 6D base edge geometry + 6D symmetric junction geometry + 4D antisymmetric directed geometry.

    All features are strictly dihedral-invariant (flip/rot90 TTA x8) and reversal-invariant:
      - ``geo6`` (E, 6): exact OpenStroke46 ``edge_geometry(..., style=True)``
      - ``geo_ext6`` (E, 6):
          [0] mutual collinearity 0.5*(align_ij + align_ji)  (+1 collinear run, -1 parallel walls/louvers)
          [1] T-junction asymmetry 0.5*|align_ij - align_ji| (~1 T-junction, ~0 collinear/L-bend/parallel)
          [2] log1p(min_endpoint_dist) / 4.0                 (~0 true joint/L-bend, large T-interior/crossing)
          [3] clamp(min_ep_dist / max(min(L_i, L_j), 1), 0, 2) / 2.0 (scale-invariant relative gap)
          [4] 0.5 * (log1p(deg_i) + log1p(deg_j)) / 3.0      (Graphormer centrality)
          [5] |log1p(deg_i) - log1p(deg_j)| / 3.0            (Graphormer centrality contrast)
      - ``geo_dir4`` (E, 4) for direction i -> j (negated for j -> i):
          [0] 0.5 * (align_ij - align_ji)                    (+1: i points into j's flank; -1: j points into i)
          [1] clamp((log_len_j - log_len_i) / 5.0, -1, 1)    (+1: neighbor j is longer trunk)
          [2] clamp((log_w_j - log_w_i) / 2.0, -1, 1)        (+1: neighbor j is thicker main/duct)
          [3] clamp((log1p(deg_j) - log1p(deg_i)) / 3.0, -1, 1) (+1: neighbor j is higher-degree hub)
    """
    geo6 = edge_geometry(b, i, j, x_raw, style=style)
    B, N = b["mask0"].shape
    BN = B * N
    xr = x_raw.reshape(BN, -1).float()
    xy = b["xy0"].reshape(BN, 2).float()

    # Doubled-angle displacement cos(2*phi), sin(2*phi) between centres xy[j] - xy[i]
    dxy = xy[j] - xy[i]
    dist = dxy.norm(dim=-1).clamp(min=1e-4)
    ux, uy = dxy[:, 0] / dist, dxy[:, 1] / dist
    c2d = ux * ux - uy * uy
    s2d = 2.0 * ux * uy
    ci, si = xr[i, DIR_COS_I], xr[i, DIR_SIN_I]
    cj, sj = xr[j, DIR_COS_I], xr[j, DIR_SIN_I]
    align_ij = (c2d * ci + s2d * si).clamp(-1.0, 1.0)
    align_ji = (c2d * cj + s2d * sj).clamp(-1.0, 1.0)

    # Exact minimum endpoint-to-endpoint distance over the 4 endpoint pairs (using b["pts"][:, :, [0, -1]])
    pts = b["pts"].reshape(BN, -1, 2).float()
    ep0 = xy + pts[:, 0, :]
    ep1 = xy + pts[:, -1, :]
    d00 = (ep0[i] - ep0[j]).norm(dim=-1)
    d01 = (ep0[i] - ep1[j]).norm(dim=-1)
    d10 = (ep1[i] - ep0[j]).norm(dim=-1)
    d11 = (ep1[i] - ep1[j]).norm(dim=-1)
    d_ep = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11))

    L = b["length"].reshape(BN).float().clamp(min=0.0)
    min_L = torch.minimum(L[i], L[j]).clamp(min=1.0)
    rel_gap = (d_ep / min_L).clamp(0.0, 2.0) * 0.5

    # Node degree centrality in the batch link graph (Graphormer)
    deg = torch.zeros(BN, device=i.device, dtype=torch.float32)
    ones = torch.ones_like(i, dtype=torch.float32)
    deg.index_add_(0, i, ones)
    deg.index_add_(0, j, ones)
    ld_i = torch.log1p(deg[i]) / 3.0
    ld_j = torch.log1p(deg[j]) / 3.0

    geo_ext6 = torch.stack([
        0.5 * (align_ij + align_ji),
        0.5 * (align_ij - align_ji).abs(),
        torch.log1p(d_ep) / 4.0,
        rel_gap,
        0.5 * (ld_i + ld_j),
        (ld_i - ld_j).abs(),
    ], dim=-1)

    geo_dir4 = torch.stack([
        0.5 * (align_ij - align_ji),
        ((xr[j, LOG_LEN_I] - xr[i, LOG_LEN_I]) / 5.0).clamp(-1.0, 1.0),
        ((xr[j, LOG_WIDTH] - xr[i, LOG_WIDTH]) / 2.0).clamp(-1.0, 1.0),
        (ld_j - ld_i).clamp(-1.0, 1.0),
    ], dim=-1)
    return geo6, geo_ext6, geo_dir4


class EdgeStateInit(nn.Module):
    """Initialize compact 32D evolving edge state from link kind + 12D symmetric junction geometry."""

    def __init__(self, edge_dim: int = 32, n_kinds: int = 8, geo_dim: int = 12):
        super().__init__()
        self.kind = nn.Embedding(n_kinds, edge_dim)
        self.geo = nn.Linear(geo_dim, edge_dim)
        self.norm = nn.LayerNorm(edge_dim)
        self.apply(_init_weights)

    def forward(self, kind: torch.Tensor, geo_sym: torch.Tensor) -> torch.Tensor:
        kc = kind.clamp(0, self.kind.num_embeddings - 1)
        return self.norm(self.kind(kc) + self.geo(geo_sym.to(self.geo.weight.dtype)))


class GraphAttentionV48(GraphAttention):
    """Edge-evolving, query-conditioned dynamic Graph Attention (GAT-CADNet RSE/CEE + GATv2 + EGT).

    Preserves 100% of ``GraphAttention`` parameters (``norm, q, k, v, kind_b, geo_b, kind_v, geo_v,
    out, norm2, ffn``) at exact 6D ``geo_b/geo_v`` shapes so OpenStroke46/47 checkpoints load verbatim.
    All new modulation projections are zero-initialized -> exact Step-0 identity with OpenStroke46/47.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_kinds: int = 8,
        geo_dim: int = 6,
        *,
        edge_geo_v2: bool = True,
        edge_evol: bool = True,
        edge_dim: int = 32,
    ):
        super().__init__(dim, heads=heads, n_kinds=n_kinds, geo_dim=geo_dim)
        self.edge_geo_v2 = bool(edge_geo_v2)
        self.edge_evol = bool(edge_evol)
        self.edge_dim = int(edge_dim)
        if self.edge_geo_v2:
            self.geo_ext_b = nn.Linear(6, heads, bias=False)
            self.geo_ext_v = nn.Linear(6, dim, bias=False)
            self.dir_b = nn.Linear(4, heads, bias=False)
            self.dir_v = nn.Linear(4, dim, bias=False)
            for lin in (self.geo_ext_b, self.geo_ext_v, self.dir_b, self.dir_v):
                _zero_linear(lin)
        else:
            self.geo_ext_b = self.geo_ext_v = self.dir_b = self.dir_v = None

        if self.edge_evol:
            # Query-conditioned dynamic edge key (GATv2/EGT): q_edge (BN, H, d_qe) * k_edge (E, H, d_qe)
            self.d_qe = 4
            self.e_norm = nn.LayerNorm(edge_dim)
            self.eb_evol = nn.Linear(edge_dim, heads, bias=False)
            self.ev_evol = nn.Linear(edge_dim, dim, bias=False)
            self.q_edge = nn.Linear(dim, heads * self.d_qe, bias=False)
            self.k_edge = nn.Linear(edge_dim, heads * self.d_qe, bias=False)
            # Node-to-edge compressed update (EGT + GAT-CADNet Cascaded Edge Encoding from attention weights)
            self.eu_node = nn.Linear(dim, 16, bias=False)
            self.ev_node = nn.Linear(dim, 16, bias=False)
            self.e_upd = nn.Sequential(
                nn.LayerNorm(edge_dim + 32 + 2),
                nn.Linear(edge_dim + 32 + 2, edge_dim),
                nn.GELU(),
                nn.Linear(edge_dim, edge_dim),
            )
            for mod in (self.q_edge, self.eu_node, self.ev_node, self.e_upd):
                mod.apply(_init_weights)
            # ONLY the output-facing edge-to-node couplings are zero-init (never double zero-init!)
            for lin in (self.eb_evol, self.ev_evol, self.k_edge):
                _zero_linear(lin)
        else:
            self.e_norm = self.eb_evol = self.ev_evol = self.q_edge = self.k_edge = None
            self.eu_node = self.ev_node = self.e_upd = None

    def forward(
        self,
        h: torch.Tensor,
        b: dict,
        x_raw: torch.Tensor,
        links,
        geo=None,
        bidir=None,
        *,
        geo_ext: torch.Tensor | None = None,
        geo_dir: torch.Tensor | None = None,
        e_state: torch.Tensor | None = None,
        i_both: torch.Tensor | None = None,
        kind0_c: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if links is None:
            return h, e_state
        B, N, C = h.shape
        BN = B * N
        i0, j0, kind0 = links
        if kind0_c is None:
            kind0_c = kind0.clamp(0, self.kind_b.num_embeddings - 1)
        if geo is None:
            geo = edge_geometry(b, i0, j0, x_raw, style=(self.geo_b.in_features >= 6))
        flat = self.norm(h).reshape(BN, C)
        w_qkv = torch.cat([self.q.weight, self.k.weight, self.v.weight], dim=0)
        b_qkv = torch.cat([self.q.bias, self.k.bias, self.v.bias], dim=0)
        q, k, v = F.linear(flat, w_qkv, b_qkv).split(C, dim=-1)
        q = q.view(BN, self.h, self.dh)
        k = k.view(BN, self.h, self.dh)
        inv_sq = 1.0 / math.sqrt(self.dh)

        gb, gv = F.linear(
            geo.to(self.geo_b.weight.dtype),
            torch.cat([self.geo_b.weight, self.geo_v.weight], dim=0),
        ).split([self.h, C], dim=-1)
        eb0 = (self.kind_b(kind0_c) + gb).float()
        ev0 = (self.kind_v(kind0_c) + gv).to(v.dtype)
        eb_dir = None
        ev_dir = None
        if self.edge_geo_v2 and geo_ext is not None:
            geb, gev = F.linear(
                geo_ext.to(self.geo_ext_b.weight.dtype),
                torch.cat([self.geo_ext_b.weight, self.geo_ext_v.weight], dim=0),
            ).split([self.h, C], dim=-1)
            eb0 = eb0 + geb.float()
            ev0 = ev0 + gev.to(v.dtype)
            if geo_dir is not None:
                db, dv = F.linear(
                    geo_dir.to(self.dir_b.weight.dtype),
                    torch.cat([self.dir_b.weight, self.dir_v.weight], dim=0),
                ).split([self.h, C], dim=-1)
                eb_dir = db.float()
                ev_dir = dv.to(v.dtype)

        qe_n = ke_e = None
        if self.edge_evol and e_state is not None:
            en = self.e_norm(e_state.to(self.eb_evol.weight.dtype))
            eb_e, ev_e, ke_t = F.linear(
                en,
                torch.cat([self.eb_evol.weight, self.ev_evol.weight, self.k_edge.weight], dim=0),
            ).split([self.h, C, self.h * self.d_qe], dim=-1)
            eb0 = eb0 + eb_e.float()
            ev0 = ev0 + ev_e.to(v.dtype)
            qe_n = self.q_edge(flat).view(BN, self.h, self.d_qe).float()
            ke_e = ke_t.view(-1, self.h, self.d_qe).float()

        E = len(i0)
        cpu_chunk = (not torch.is_grad_enabled()) and (h.device.type == "cpu") and (E > 32768)
        if cpu_chunk:
            s_ij = torch.empty((E, self.h), device=h.device, dtype=torch.float32)
            s_ji = torch.empty((E, self.h), device=h.device, dtype=torch.float32)
            for s0 in range(0, E, 32768):
                s1 = min(s0 + 32768, E)
                ia, ja = i0[s0:s1], j0[s0:s1]
                ebc = eb0[s0:s1]
                si_c = (q[ia] * k[ja]).sum(-1).float() * inv_sq + ebc
                sj_c = (q[ja] * k[ia]).sum(-1).float() * inv_sq + ebc
                if eb_dir is not None:
                    si_c = si_c + eb_dir[s0:s1]
                    sj_c = sj_c - eb_dir[s0:s1]
                if qe_n is not None:
                    kec = ke_e[s0:s1]
                    si_c = si_c + (qe_n[ia] * kec).sum(-1) * 0.5
                    sj_c = sj_c + (qe_n[ja] * kec).sum(-1) * 0.5
                s_ij[s0:s1] = si_c
                s_ji[s0:s1] = sj_c
        else:
            s_ij = (q[i0] * k[j0]).sum(-1).float() * inv_sq + eb0
            s_ji = (q[j0] * k[i0]).sum(-1).float() * inv_sq + eb0
            if eb_dir is not None:
                s_ij = s_ij + eb_dir
                s_ji = s_ji - eb_dir
            if qe_n is not None:
                s_ij = s_ij + (qe_n[i0] * ke_e).sum(-1) * 0.5
                s_ji = s_ji + (qe_n[j0] * ke_e).sum(-1) * 0.5

        if i_both is None:
            i_both = torch.cat([i0, j0])
        s_both = torch.cat([s_ij, s_ji])
        smax = torch.full((BN, self.h), -1e4, device=h.device, dtype=s_both.dtype).scatter_reduce(
            0, i_both[:, None].expand(-1, self.h), s_both, reduce="amax", include_self=True
        )
        a_ij_f = torch.exp(s_ij - smax[i0])
        a_ji_f = torch.exp(s_ji - smax[j0])
        den = torch.zeros(BN, self.h, device=h.device, dtype=a_ij_f.dtype)
        den.index_add_(0, i0, a_ij_f)
        den.index_add_(0, j0, a_ji_f)
        den = den.clamp(min=1e-9)
        a_ij_n = a_ij_f / den[i0]
        a_ji_n = a_ji_f / den[j0]
        a_ij = a_ij_n.to(v.dtype)
        a_ji = a_ji_n.to(v.dtype)

        agg = torch.zeros(BN, self.h, self.dh, device=h.device, dtype=v.dtype)
        if cpu_chunk:
            for s0 in range(0, E, 32768):
                s1 = min(s0 + 32768, E)
                ia, ja = i0[s0:s1], j0[s0:s1]
                evc = ev0[s0:s1]
                ev_ij = evc + ev_dir[s0:s1] if ev_dir is not None else evc
                ev_ji = evc - ev_dir[s0:s1] if ev_dir is not None else evc
                agg.index_add_(0, ia, (v[ja] + ev_ij).view(-1, self.h, self.dh) * a_ij[s0:s1, :, None])
                agg.index_add_(0, ja, (v[ia] + ev_ji).view(-1, self.h, self.dh) * a_ji[s0:s1, :, None])
        else:
            ev_ij = ev0 + ev_dir if ev_dir is not None else ev0
            ev_ji = ev0 - ev_dir if ev_dir is not None else ev0
            agg.index_add_(0, i0, (v[j0] + ev_ij).view(-1, self.h, self.dh) * a_ij[..., None])
            agg.index_add_(0, j0, (v[i0] + ev_ji).view(-1, self.h, self.dh) * a_ji[..., None])

        m = b["mask0"][..., None].to(h.dtype)
        h = h + self.out(agg.reshape(BN, C)).reshape(B, N, C).to(h.dtype) * m
        h = h + self.ffn(self.norm2(h)).to(h.dtype) * m

        # Evolving edge channel update (EGT + GAT-CADNet CEE from multi-head attention weights)
        if self.edge_evol and e_state is not None:
            h_flat = h.reshape(BN, C).to(self.eu_node.weight.dtype)
            u_n, v_n = F.linear(h_flat, torch.cat([self.eu_node.weight, self.ev_node.weight], dim=0)).split(16, dim=-1)
            am_ij = a_ij_n.mean(dim=-1, keepdim=True)
            am_ji = a_ji_n.mean(dim=-1, keepdim=True)
            att2 = torch.cat([0.5 * (am_ij + am_ji), (am_ij - am_ji).abs()], dim=-1).to(e_state.dtype)
            if cpu_chunk:
                e_next = torch.empty_like(e_state)
                for s0 in range(0, E, 32768):
                    s1 = min(s0 + 32768, E)
                    ia, ja = i0[s0:s1], j0[s0:s1]
                    ein = torch.cat([e_state[s0:s1], u_n[ia] + u_n[ja], (v_n[ia] - v_n[ja]).abs(), att2[s0:s1]], dim=-1)
                    e_next[s0:s1] = e_state[s0:s1] + self.e_upd(ein).to(e_state.dtype)
                e_state = e_next
            else:
                ein = torch.cat([e_state, u_n[i0] + u_n[j0], (v_n[i0] - v_n[j0]).abs(), att2], dim=-1)
                e_state = e_state + self.e_upd(ein).to(e_state.dtype)

        return h, e_state


class EdgeHeadV48(EdgeHead):
    """Subclass of ``EdgeHead`` adding zero-init junction geometry + evolved edge state inputs.

    Keeps ``self.geo`` strictly 6D so ``group_head.supplement_fg_edges`` runs with zero modification
    and OpenStroke46 checkpoints warm-start with exact Step-0 parity.
    """

    def __init__(self, dim: int, n_kinds: int = 8, geo_dim: int = 6, *, edge_geo_v2: bool = True,
                 edge_evol: bool = True, edge_dim: int = 32):
        super().__init__(dim, n_kinds=n_kinds, geo_dim=geo_dim)
        self.geo_ext = nn.Linear(6, dim, bias=False) if edge_geo_v2 else None
        self.e_evol = nn.Linear(edge_dim, dim, bias=False) if edge_evol else None
        if self.geo_ext is not None:
            _zero_linear(self.geo_ext)
        if self.e_evol is not None:
            _zero_linear(self.e_evol)

    def forward(self, h, b, x_raw, links, geo=None, *, geo_ext=None, e_state=None):
        B, N, C = h.shape
        i, j, kind = links
        flat = h.reshape(B * N, C)
        if geo is None:
            geo = edge_geometry(b, i, j, x_raw, style=(self.geo.in_features >= 6))
        kmax = self.kind.num_embeddings - 1
        E = len(i)
        if not torch.is_grad_enabled() and h.device.type == "cpu" and E > 16384:
            out = None
            for s0 in range(0, E, 16384):
                s1 = min(s0 + 16384, E)
                hi, hj = flat[i[s0:s1]], flat[j[s0:s1]]
                ec = self.kind(kind[s0:s1].clamp(0, kmax)) + self.geo(geo[s0:s1].to(self.geo.weight.dtype))
                if self.geo_ext is not None and geo_ext is not None:
                    ec = ec + self.geo_ext(geo_ext[s0:s1].to(self.geo_ext.weight.dtype))
                if self.e_evol is not None and e_state is not None:
                    ec = ec + self.e_evol(e_state[s0:s1].to(self.e_evol.weight.dtype))
                zc = self.mlp(torch.cat([hi + hj, (hi - hj).abs(), ec.to(flat.dtype)], -1))[..., 0]
                if out is None:
                    out = torch.empty(E, device=h.device, dtype=zc.dtype)
                out[s0:s1] = zc
            return out if out is not None else flat.new_zeros(0)
        ec = self.kind(kind.clamp(0, kmax)) + self.geo(geo.to(self.geo.weight.dtype))
        if self.geo_ext is not None and geo_ext is not None:
            ec = ec + self.geo_ext(geo_ext.to(self.geo_ext.weight.dtype))
        if self.e_evol is not None and e_state is not None:
            ec = ec + self.e_evol(e_state.to(self.e_evol.weight.dtype))
        return self.mlp(torch.cat([flat[i] + flat[j], (flat[i] - flat[j]).abs(), ec.to(flat.dtype)], -1))[..., 0]


# ---------------------------------------------------------------------------
# 4. Live Post-Augment Style-Cohort + Global Virtual-Token Context
# ---------------------------------------------------------------------------


@torch.no_grad()
def live_visual_style_ids(
    x_raw: torch.Tensor,
    length: torch.Tensor,
    mask: torch.Tensor,
    max_styles: int = 128,
) -> tuple[torch.Tensor, int]:
    """Compute LIVE post-augment visual style IDs directly from ``b['x']`` (0 PDF layers, 0 pre-restyle leak!).

    Packs quantized (stroke_rgb, fill_rgb, log_width, has_stroke, has_fill, draw_type) losslessly into a
    42-bit positive int64 key. When a window has > ``max_styles`` styles (e.g. gradient fills), keeps the
    top ``max_styles - 1`` styles by total stroke length and maps tail styles to bucket 0.
    Returns ``(sid (B, N) int64 in [0, S-1], S)``.
    """
    B, N = mask.shape
    dev = x_raw.device
    xf = x_raw.float()
    sr = (xf[..., STROKE[0]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    sg = (xf[..., STROKE[1]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    sb = (xf[..., STROKE[2]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    fr = (xf[..., FILL[0]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    fg = (xf[..., FILL[1]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    fb = (xf[..., FILL[2]].clamp(0.0, 1.0) * 31.0).round().to(torch.int64)
    lw = (xf[..., LOG_WIDTH].clamp(0.0, 5.0) * 40.0).round().to(torch.int64).clamp(0, 255)
    hs = (xf[..., HAS_STROKE] > 0.5).to(torch.int64)
    hf = (xf[..., HAS_FILL] > 0.5).to(torch.int64)
    tc = (
        (xf[..., TYPE_COLS[1]] > 0.5).to(torch.int64)
        + 2 * (xf[..., TYPE_COLS[2]] > 0.5).to(torch.int64)
    )
    key = (
        (sr << 37) | (sg << 32) | (sb << 27)
        | (fr << 22) | (fg << 17) | (fb << 12)
        | (lw << 4) | (hs << 3) | (hf << 2) | tc
    )

    sid = torch.zeros((B, N), device=dev, dtype=torch.long)
    if N == 0:
        return sid, 1

    # Batched radix sort across all B rows simultaneously (0 per-batch syncs!).
    _BIG = 1 << 62
    m_b = mask.bool()
    k_masked = torch.where(m_b, key, key.new_full((), _BIG))
    ks, order = torch.sort(k_masked, dim=1)
    valid_s = ks < _BIG
    is_new = torch.zeros_like(valid_s)
    if N > 1:
        is_new[:, 1:] = (ks[:, 1:] != ks[:, :-1]) & valid_s[:, 1:]
    rank = torch.cumsum(is_new.to(torch.int64), dim=1)
    max_r = int(rank.max().item())

    if max_r < max_styles:
        sid.scatter_(1, order, rank)
        sid = torch.where(m_b, sid, torch.zeros_like(sid))
        return sid, max_r + 1

    # Rare tail-compaction path when a batch item has > max_styles distinct styles (e.g. gradient fills)
    S_max = 1
    Lf = length.float().clamp(min=0.0)
    for bi in range(B):
        m = m_b[bi]
        if not bool(m.any()):
            continue
        k_valid = key[bi, m]
        u, inv = torch.unique(k_valid, return_inverse=True)
        n_u = int(u.shape[0])
        if n_u > max_styles:
            len_u = torch.zeros(n_u, device=dev, dtype=torch.float32).index_add_(0, inv, Lf[bi, m])
            top_idx = torch.topk(len_u, k=max_styles - 1, largest=True).indices
            remap = torch.zeros(n_u, device=dev, dtype=torch.long)
            remap[top_idx] = torch.arange(1, max_styles, device=dev, dtype=torch.long)
            inv = remap[inv]
            n_u = max_styles
        sid[bi, m] = inv
        if n_u > S_max:
            S_max = n_u
    return sid, S_max


class _GlobalBlock(nn.Module):
    """Pre-norm self-attention + FFN block over compact style + virtual global tokens (<= 132 tokens)."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        q = self.n1(x)
        a, _ = self.attn(q, q, q, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        return x + self.ffn(self.n2(x))


class StyleAndGlobalVirtualContext(nn.Module):
    """Live Visual Style-Cohort Attention + Exphormer Global Virtual Page Tokens (0 PDF layers, 0 restyle leak).

    Groups strokes strictly by post-augment visual style from ``b['x']``, summarizes each style cohort
    with length-weighted mean + max + 7D dihedral-invariant geometry, prepends ``n_virtual`` learnable
    global page tokens, runs 2 Transformer layers, and broadcasts [style_ctx, global_ctx] back through
    a per-stroke gate and zero-init residual projection.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_virtual: int = 4,
        max_styles: int = 128,
        style_drop_p: float = 0.30,
    ):
        super().__init__()
        self.dim = dim
        self.n_virtual = int(n_virtual)
        self.max_styles = int(max_styles)
        self.style_drop_p = float(style_drop_p)

        self.norm_in = nn.LayerNorm(dim)
        self.inp = nn.Linear(dim, dim)
        self.tok = nn.Sequential(nn.Linear(2 * dim + 7, dim), nn.GELU(), nn.Linear(dim, dim))
        self.v_tokens = nn.Parameter(torch.zeros(1, self.n_virtual, dim))
        self.blocks = nn.ModuleList([_GlobalBlock(dim, heads=heads) for _ in range(2)])
        self.norm_out = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(2 * dim, dim)

        self.apply(_init_weights)
        nn.init.normal_(self.v_tokens, std=0.02)
        _zero_linear(self.out)

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        B, N, C = h.shape
        mask = b["mask0"]
        if N == 0:
            return h
        dev = h.device
        sid, S = live_visual_style_ids(b["x"], b["length"], mask, max_styles=self.max_styles)

        # Stochastic style-cohort regularization during training (branchless & zero GPU->CPU sync):
        if self.training and self.style_drop_p > 0.0 and S > 1:
            u_drop = torch.rand(B, device=dev)
            full_drop = u_drop < (0.5 * self.style_drop_p)
            mix_drop = (u_drop >= (0.5 * self.style_drop_p)) & (u_drop < self.style_drop_p)
            k_mix = torch.randint(2, min(7, S + 1), (B, 1), device=dev)
            perm = torch.rand(B, S, device=dev).argsort(dim=1) % k_mix
            sid_mix = torch.gather(perm, 1, sid)
            sid = torch.where(
                full_drop[:, None],
                torch.zeros_like(sid),
                torch.where(mix_drop[:, None], sid_mix, sid),
            )

        key = (sid + torch.arange(B, device=dev, dtype=torch.long)[:, None] * S).reshape(-1)
        m = mask.reshape(-1).float()
        L = b["length"].reshape(-1).float().clamp(min=1e-3) * m
        v = F.gelu(self.inp(self.norm_in(h))).float().reshape(-1, C) * m[:, None]

        cnt = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, m)
        wsum = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, L)
        mean_h = torch.zeros(B * S, C, device=dev, dtype=torch.float32).index_add_(0, key, v * L[:, None]) / wsum.clamp(min=1e-3)[:, None]
        mx_h = torch.full((B * S, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, C), torch.where(m[:, None] > 0, v, v.new_full((), -1e4)),
            reduce="amax", include_self=True,
        )
        mx_h = torch.where(cnt[:, None] > 0, mx_h, torch.zeros_like(mx_h))

        # 7D dihedral-invariant style geometry: [log_len, log_cnt, log_span_max, log_span_min, curved_sh, fill_sh, mean_lw]
        xy = b["xy0"].reshape(-1, 2).float()
        xy_hi = torch.full((B * S, 2), -1e6, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, 2), torch.where(m[:, None] > 0, xy, xy.new_full((), -1e6)),
            reduce="amax", include_self=True,
        )
        xy_lo = torch.full((B * S, 2), 1e6, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, 2), torch.where(m[:, None] > 0, xy, xy.new_full((), 1e6)),
            reduce="amin", include_self=True,
        )
        span_xy = torch.where(cnt[:, None] > 0, (xy_hi - xy_lo).clamp(min=0.0), torch.zeros_like(xy_hi))
        span_max = torch.maximum(span_xy[:, 0], span_xy[:, 1])
        span_min = torch.minimum(span_xy[:, 0], span_xy[:, 1])

        xr = b["x"].reshape(-1, b["x"].shape[-1]).float()
        cur_sh = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, (xr[:, _FRAC_C_I] > 0.05).float() * L) / wsum.clamp(min=1e-3)
        fill_sh = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, (xr[:, HAS_FILL] > 0.5).float() * L) / wsum.clamp(min=1e-3)
        mean_lw = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, xr[:, LOG_WIDTH].clamp(0.0, 5.0) * L) / wsum.clamp(min=1e-3)

        g7 = torch.stack([
            torch.log1p(wsum) / 9.0,
            torch.log1p(cnt) / 8.0,
            torch.log1p(span_max) / 6.0,
            torch.log1p(span_min) / 6.0,
            cur_sh.clamp(0.0, 1.0),
            fill_sh.clamp(0.0, 1.0),
            mean_lw / 3.0,
        ], dim=-1)

        s_tok = self.tok(torch.cat([mean_h, mx_h, g7], dim=-1).to(self.tok[0].weight.dtype)).reshape(B, S, C)
        v_tok = self.v_tokens.to(s_tok.dtype).expand(B, -1, -1)
        seq = torch.cat([v_tok, s_tok], dim=1)  # (B, K_v + S, C)

        empty_s = (cnt.reshape(B, S) == 0)
        empty_v = torch.zeros((B, self.n_virtual), device=dev, dtype=torch.bool)
        kpm = torch.cat([empty_v, empty_s], dim=1)

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm)
        seq = self.norm_out(seq)

        v_out = seq[:, :self.n_virtual, :].mean(dim=1, keepdim=True).expand(B, N, C)  # global page context
        s_out = torch.gather(seq[:, self.n_virtual:, :], 1, sid[..., None].expand(B, N, C))  # per-style context
        ctx = torch.cat([s_out, v_out], dim=-1)  # (B, N, 2C)
        gate = torch.sigmoid(self.gate(self.norm_in(h).to(self.gate.weight.dtype)))
        upd = self.out(ctx * gate)
        return h + upd.to(h.dtype) * mask[..., None].to(h.dtype)


# ---------------------------------------------------------------------------
# 5. Infinite-Hop Style-CC Virtual Bridge + 8-Step Edge-Gated APPNP Diffusion
# ---------------------------------------------------------------------------


@torch.no_grad()
def shiloach_vishkin_cc(n_nodes: int, u: torch.Tensor, v: torch.Tensor, iters: int = 16) -> torch.Tensor:
    """Sync-free exact parallel connected components via Shiloach-Vishkin hooking + double pointer-jumping.

    Converges in <= 14 steps even on a random-ID 65,536-node chain (0 CPU<->GPU transfer, 0 sync stalls).
    Returns ``root`` (n_nodes,) int64 where all nodes in the same connected component share the smallest node ID.
    """
    parent = torch.arange(n_nodes, device=u.device, dtype=torch.long)
    if u.numel() == 0:
        return parent
    for _ in range(iters):
        pu = parent[u]
        pv = parent[v]
        hi = torch.maximum(pu, pv)
        lo = torch.minimum(pu, pv)
        parent.scatter_reduce_(0, hi, lo, reduce="amin", include_self=True)
        parent = parent[parent]
        parent = parent[parent]
    return parent


class ComponentVirtualBridge(nn.Module):
    """Infinite-hop topological propagation via attention-pooled Style-Consistent Connected Component virtual nodes.

    Filters links to style-consistent edges (|d_log_w| <= 0.25 & max|d_rgb| <= 0.15, identical to OpenStroke45/46
    so touching thin furniture never merges with thick ducts), computes exact connected components on-device,
    pools learned features ``h`` with learned per-stroke attention + max, and applies a role-conditioned gated
    residual readout (zero-init output -> exact Step-0 identity).
    """

    def __init__(self, dim: int, sv_iters: int = 16, cc_drop_p: float = 0.20):
        super().__init__()
        self.dim = dim
        self.sv_iters = int(sv_iters)
        self.cc_drop_p = float(cc_drop_p)
        self.norm = nn.LayerNorm(dim)
        self.imp = nn.Linear(dim, 1)
        self.len_beta = nn.Parameter(torch.tensor(0.25))
        self.cc_in = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.GELU())
        self.role_gate = nn.Linear(2 * dim, dim)
        self.out = nn.Linear(dim, dim)
        self.apply(_init_weights)
        _zero_linear(self.out)

    def forward(self, h: torch.Tensor, b: dict, links) -> torch.Tensor:
        B, N, C = h.shape
        BN = B * N
        mask_f = b["mask0"].reshape(BN)
        if BN == 0:
            return h
        dev = h.device
        if links is not None and len(links[0]):
            i0, j0, k0 = links
            xr = b["x"].reshape(BN, -1).float()
            dw = (xr[i0, LOG_WIDTH] - xr[j0, LOG_WIDTH]).abs()
            rgb = xr[:, STROKE]
            dc = (rgb[i0] - rgb[j0]).abs().amax(dim=-1)
            sw_ok = (dw <= 0.25) & (dc <= 0.15) & mask_f[i0] & mask_f[j0]
            if self.training and self.cc_drop_p > 0.0:
                u_e = torch.rand(sw_ok.shape, device=dev)
                drop_thr = torch.where(
                    k0 == 4,
                    torch.full_like(u_e, min(2.0 * self.cc_drop_p, 0.50)),
                    torch.full_like(u_e, self.cc_drop_p),
                )
                sw_ok = sw_ok & (u_e >= drop_thr)
            # Compact active edges (avoids 10-20x wasted atomic scatter_reduce writes on dropped/non-SW edges)
            root = shiloach_vishkin_cc(BN, i0[sw_ok], j0[sw_ok], iters=self.sv_iters)
        else:
            root = torch.arange(BN, device=dev, dtype=torch.long)

        hn = self.norm(h).reshape(BN, C)
        hf = hn.float()
        L_log = torch.log1p(b["length"].reshape(BN).float().clamp(min=0.0)) / 5.0
        imp = self.imp(hn).float().squeeze(-1) + self.len_beta.float() * L_log
        imp = torch.where(mask_f, imp, imp.new_full((), -1e4))

        # Segmented softmax over each CC root (zero torch.unique, zero GPU->CPU sync!)
        amax = torch.full((BN,), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, root, imp, reduce="amax", include_self=True
        )
        w = torch.exp((imp - amax.index_select(0, root)).clamp(-20.0, 0.0)) * mask_f.float()
        den = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, root, w).clamp(min=1e-9)
        alpha = w / den.index_select(0, root)

        c_attn = torch.zeros((BN, C), device=dev, dtype=torch.float32).index_add_(0, root, hf * alpha[:, None])
        c_max = torch.full((BN, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, root[:, None].expand(-1, C), torch.where(mask_f[:, None], hf, hf.new_full((), -1e4)),
            reduce="amax", include_self=True,
        )
        cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, root, mask_f.float())
        c_max = torch.where(cnt[:, None] > 0, c_max, torch.zeros_like(c_max))

        # Gather per-stroke CC summary + role-conditioned gate (prevents mixing main vs branch on equal-width trees!)
        ca_s = c_attn.index_select(0, root)
        cm_s = c_max.index_select(0, root)
        c_sz = (torch.log1p(cnt[root]) / 5.0)[:, None]
        cc_val = self.cc_in(torch.cat([ca_s, cm_s, c_sz], dim=-1).to(hn.dtype))
        r_gate = torch.sigmoid(self.role_gate(torch.cat([hn, ca_s.to(hn.dtype)], dim=-1)))
        upd = self.out(cc_val * r_gate).reshape(B, N, C)
        return h + upd.to(h.dtype) * b["mask0"][..., None].to(h.dtype)


class EdgeGatedDiffusion(nn.Module):
    """8-step Learned Edge-Gated APPNP Personalized PageRank Diffusion (Gasteiger et al., ICLR 2019).

    Expands selective topological reach from 4 GAT hops to 12+ hops with:
      - Per-edge directional multi-head gates g_{i<-j} in (0, 1) predicted from evolved edge states & node pairs
      - Self-loop denominator anchor (1 + sum_k g_{i<-k}) so zero-gate boundaries (louver/wall touches) block bleed
      - Personalized PageRank restart alpha_i * z^(0) mathematically preventing over-smoothing
      - Zero-init output projection -> exact Step-0 identity with OpenStroke46/47.
    """

    def __init__(
        self,
        dim: int,
        edge_dim: int = 32,
        diff_dim: int = 32,
        heads: int = 4,
        steps: int = 8,
        edge_geo_v2: bool = True,
        edge_evol: bool = True,
        geo_dim: int = 6,
    ):
        super().__init__()
        assert diff_dim % heads == 0
        self.dim = dim
        self.diff_dim = diff_dim
        self.heads = heads
        self.dh = diff_dim // heads
        self.steps = int(steps)

        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, diff_dim)
        self.alpha_lin = nn.Linear(dim, heads)
        self.u_proj = nn.Linear(dim, 16, bias=False)
        self.v_proj = nn.Linear(dim, 16, bias=False)
        in_e = 32 + (edge_dim if edge_evol else geo_dim) + (4 if edge_geo_v2 else 0)
        self.gate_mlp = nn.Sequential(nn.LayerNorm(in_e), nn.Linear(in_e, 32), nn.GELU(), nn.Linear(32, heads))
        self.out_proj = nn.Linear(diff_dim, dim)
        self.apply(_init_weights)
        # Multi-scale APPNP restart biases (Gasteiger et al. ICLR 2019: alpha ~ 0.10-0.36 across heads)
        with torch.no_grad():
            self.alpha_lin.bias.copy_(torch.linspace(-2.2, 0.5, heads))
        _zero_linear(self.out_proj)

    def forward(
        self,
        h: torch.Tensor,
        b: dict,
        links,
        geo6: torch.Tensor | None = None,
        geo_dir: torch.Tensor | None = None,
        e_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if links is None or len(links[0]) == 0 or self.steps <= 0:
            return h
        B, N, C = h.shape
        BN = B * N
        i0, j0, _ = links
        hn = self.norm(h).reshape(BN, C)
        z0 = self.in_proj(hn).float().view(BN, self.heads, self.dh)
        # Multi-scale APPNP teleport probability alpha_i in [0.05, 0.65] (initial ~0.10..0.42 across heads)
        alpha = (0.05 + 0.60 * torch.sigmoid(self.alpha_lin(hn).float()))[..., None]  # (BN, H, 1)

        u = self.u_proj(hn)
        v = self.v_proj(hn)
        ef = e_state.to(hn.dtype) if e_state is not None else geo6.to(hn.dtype)

        def gates(u, v, ef):
            sym_e = torch.cat([
                u.index_select(0, i0) + u.index_select(0, j0),
                (v.index_select(0, i0) - v.index_select(0, j0)).abs(),
                ef,
            ], dim=-1)
            if geo_dir is None:
                return torch.sigmoid(norm_first(self.gate_mlp, sym_e).float())
            gd = geo_dir.to(hn.dtype)
            e_both = torch.cat([torch.cat([sym_e, gd], dim=-1), torch.cat([sym_e, -gd], dim=-1)], dim=0)
            return torch.sigmoid(norm_first(self.gate_mlp, e_both).float())

        g = light_recompute(self, gates, u, v, ef)
        g_ij, g_ji = g.chunk(2, dim=0) if geo_dir is not None else (g, g)

        # Soft-isolation anchor (+0.10): preserves ~95% propagation on open pipe chains while blocking closed gates (~0)
        den = torch.full((BN, self.heads), 0.10, device=h.device, dtype=torch.float32)
        den.index_add_(0, i0, g_ij)
        den.index_add_(0, j0, g_ji)
        w_ij = (g_ij / den[i0])[..., None]  # (E, H, 1)
        w_ji = (g_ji / den[j0])[..., None]

        one_m_a = 1.0 - alpha
        az0 = alpha * z0
        z = z0
        for _ in range(self.steps):
            z = one_m_a * exchange(z, w_ij, w_ji, i0, j0) + az0

        upd = self.out_proj(z.reshape(BN, self.diff_dim).to(self.out_proj.weight.dtype)).reshape(B, N, C)
        return h + upd.to(h.dtype) * b["mask0"][..., None].to(h.dtype)


# ---------------------------------------------------------------------------
# 6. Full OpenStroke48 Universal CAD Vector+Image Backbone
# ---------------------------------------------------------------------------


class OpenStroke48(OpenStroke2):
    """Universal multi-discipline CAD vector+image backbone (HVAC, FIRE, PLUMBING, Electrical, General CAD).

    Inherits ``OpenStroke2`` with exact parameter-name preservation for the PTv3 U-Net, ``ShapeEncoder``,
    ``topo_mlp``, ``ImageBranch`` trunk, ``GraphAttention`` base layers, ``EdgeHead`` base layers,
    ``GroupClsHead``, and dynamic K-class ``head``, adding 5 modular zero-init vector-native upgrades:
      - ``path_conv``: BidirectionalPathEncoder (VecFormer)
      - ``ep_img``: EndpointImageFusion in ImageBranchV48
      - ``edge_geo_v2``: 6D symmetric + 4D antisymmetric directed junction geometry
      - ``edge_evol``: 32D evolving edge state + GATv2/EGT dynamic attention + CEE into EdgeHeadV48
      - ``style_global``: Live post-augment Style-Cohort + Exphormer Global Virtual-Token Context
      - ``topo_diffuse``: Infinite-hop SW-CC ComponentVirtualBridge + 8-step EdgeGatedDiffusion (APPNP)
    """

    def __init__(
        self,
        n_features: int,
        n_points: int = 16,
        dims=(64, 96, 128, 192, 256),
        enc_depths=(2, 2, 2, 4, 2),
        dec_depths=(1, 1, 1, 1),
        head_dim: int = 16,
        patch: int = 1024,
        drop_path: float = 0.3,
        layer_pool: bool = True,
        shuffle_orders: bool = True,
        mode_input: bool = False,
        layer_names: bool = False,
        group_context: bool = False,
        relations: int = 0,
        mixers=None,
        feature_drop=None,
        pretrain: bool = False,
        layer_head: bool = False,
        layer_head_names: bool = False,
        image_branch: bool = True,
        img_pretrained: bool = True,
        img_lum: bool = True,
        pool_by: str = "layer",
        img_ppt: float = 1.0,
        img_max_px: int = 2048,
        img_fpn: bool = True,
        img_aux: bool = False,
        img_backbone: str = "resnet18",
        obj_head: bool = False,
        img_weights: str | None = None,
        rel_attn: int = 4,
        edge_head: bool = False,
        edge_pairs: bool = False,
        piece_head: bool = False,
        region_head: bool = False,
        continuation: bool = False,
        stroke_context: bool = False,
        group_head: bool = False,
        facing_edges: bool = False,
        img_cad: bool = False,
        img_cad_v2: bool = True,
        graph_topo: bool = False,
        graph_topo_v2: bool = False,
        graph_topo_v3: bool = False,
        graph_topo_fire: bool = False,
        graph_topo_uni: bool = True,
        edge_style: bool = True,
        stroke_classes: int = 1,
        class_names=None,
        # --- OpenStroke48 modular ablation switches ---
        path_conv: bool = True,
        ep_img: bool = True,
        edge_geo_v2: bool = True,
        edge_evol: bool = True,
        style_global: bool = True,
        topo_diffuse: bool = True,
        edge_dim: int = 32,
        diff_steps: int = 8,
        style_drop_p: float = 0.30,
    ):
        super().__init__(
            n_features=n_features,
            n_points=n_points,
            dims=dims,
            enc_depths=enc_depths,
            dec_depths=dec_depths,
            head_dim=head_dim,
            patch=patch,
            drop_path=drop_path,
            layer_pool=layer_pool,
            shuffle_orders=shuffle_orders,
            mode_input=mode_input,
            layer_names=layer_names,
            group_context=group_context,
            relations=relations,
            mixers=mixers,
            feature_drop=feature_drop,
            pretrain=pretrain,
            layer_head=layer_head,
            layer_head_names=layer_head_names,
            image_branch=False,  # Built below as ImageBranchV48 to avoid double ResNet download/init
            img_pretrained=img_pretrained,
            img_lum=img_lum,
            pool_by=pool_by,
            img_ppt=img_ppt,
            img_max_px=img_max_px,
            img_fpn=img_fpn,
            img_aux=img_aux,
            img_backbone=img_backbone,
            obj_head=obj_head,
            img_weights=img_weights,
            rel_attn=0,  # Built below as GraphAttentionV48
            edge_head=False,  # Built below as EdgeHeadV48
            edge_pairs=edge_pairs,
            piece_head=piece_head,
            region_head=region_head,
            continuation=continuation,
            stroke_context=False,
            group_head=group_head,
            facing_edges=facing_edges,
            img_cad=False,
            img_cad_v2=False,
            graph_topo=graph_topo,
            graph_topo_v2=graph_topo_v2,
            graph_topo_v3=graph_topo_v3,
            graph_topo_fire=graph_topo_fire,
            graph_topo_uni=graph_topo_uni,
            edge_style=edge_style,
            stroke_classes=stroke_classes,
            class_names=class_names,
        )
        d0 = dims[0]
        self.path_conv = bool(path_conv)
        self.ep_img = bool(ep_img and image_branch and img_fpn)
        self.edge_geo_v2 = bool(edge_geo_v2)
        self.edge_evol = bool(edge_evol)
        self.style_global = bool(style_global)
        self.topo_diffuse = bool(topo_diffuse)
        self.edge_dim = int(edge_dim)
        self.diff_steps = int(diff_steps)

        # 1. Bidirectional Path/Curvature Encoder (VecFormer)
        self.path_enc = BidirectionalPathEncoder(d0, n_points=n_points, hidden=32) if self.path_conv else None

        # 2. Endpoint-aware ImageBranchV48 (exact ImageBranch state_dict parity)
        if image_branch:
            self.img = ImageBranchV48(
                d0,
                pretrained=img_pretrained,
                lum=img_lum,
                ppt=img_ppt,
                max_px=img_max_px,
                fpn=img_fpn,
                aux=img_aux,
                backbone=img_backbone,
                weights=img_weights,
                stroke_context=stroke_context,
                img_cad=img_cad,
                img_cad_v2=img_cad_v2,
                ep_img=self.ep_img,
            )

        # 3. Directed Junction Geometry + Edge-Evolving GraphAttentionV48 + EdgeHeadV48
        n_edge_kinds = 16 if facing_edges else 8
        n_edge_geo = 6 if edge_style else 4
        gat_heads = max(min(4, d0 // 4), 1) if d0 < 16 else 4
        if self.edge_evol and (int(rel_attn) > 0 or edge_head or self.topo_diffuse):
            e_in_geo = (n_edge_geo + 6) if self.edge_geo_v2 else n_edge_geo
            self.edge_init = EdgeStateInit(edge_dim=self.edge_dim, n_kinds=n_edge_kinds, geo_dim=e_in_geo)
        else:
            self.edge_init = None

        self.gat = nn.ModuleList(
            GraphAttentionV48(
                d0,
                heads=gat_heads,
                n_kinds=n_edge_kinds,
                geo_dim=n_edge_geo,
                edge_geo_v2=self.edge_geo_v2,
                edge_evol=self.edge_evol,
                edge_dim=self.edge_dim,
            )
            for _ in range(int(rel_attn))
        )
        for ga in self.gat:
            ga.apply(_init_weights)
            # Re-apply zero-inits cleanly (both base OpenStroke46 residual zero-inits & new OS48 couplings)
            for lin in (ga.out, ga.ffn[-1]):
                _zero_linear(lin)
            if ga.edge_geo_v2:
                for lin in (ga.geo_ext_b, ga.geo_ext_v, ga.dir_b, ga.dir_v):
                    _zero_linear(lin)
            if ga.edge_evol:
                for lin in (ga.eb_evol, ga.ev_evol, ga.k_edge):
                    _zero_linear(lin)

        self.edge_mlp = (
            EdgeHeadV48(
                d0,
                n_kinds=n_edge_kinds,
                geo_dim=n_edge_geo,
                edge_geo_v2=self.edge_geo_v2,
                edge_evol=self.edge_evol,
                edge_dim=self.edge_dim,
            )
            if edge_head else None
        )
        if self.edge_mlp is not None:
            self.edge_mlp.apply(_init_weights)
            if self.edge_mlp.geo_ext is not None:
                _zero_linear(self.edge_mlp.geo_ext)
            if self.edge_mlp.e_evol is not None:
                _zero_linear(self.edge_mlp.e_evol)

        # 4. Live Style-Cohort + Exphormer Global Virtual-Token Context (interleaved mid-GAT)
        self.style_ctx = (
            StyleAndGlobalVirtualContext(d0, heads=gat_heads, n_virtual=4, max_styles=128, style_drop_p=style_drop_p)
            if self.style_global else None
        )

        # 5. Infinite-hop SW-CC Virtual Bridge + 8-step Learned Edge-Gated APPNP Diffusion
        self.comp_ctx = ComponentVirtualBridge(d0) if self.topo_diffuse else None
        diff_dim = min(32, max(d0, gat_heads))
        if diff_dim % gat_heads != 0:
            diff_dim = (diff_dim // gat_heads) * gat_heads
        self.topo_diff = (
            EdgeGatedDiffusion(
                d0,
                edge_dim=self.edge_dim,
                diff_dim=diff_dim,
                heads=gat_heads,
                steps=self.diff_steps,
                edge_geo_v2=self.edge_geo_v2,
                edge_evol=self.edge_evol,
                geo_dim=n_edge_geo,
            )
            if self.topo_diffuse else None
        )

        # Update config cleanly with all OpenStroke48 fields
        self.config.update(
            arch="openstroke48",
            image_branch=bool(image_branch),
            img_cad=bool(img_cad),
            img_cad_v2=bool(img_cad_v2),
            stroke_context=bool(stroke_context),
            rel_attn=int(rel_attn),
            edge_head=bool(edge_head),
            path_conv=self.path_conv,
            ep_img=self.ep_img,
            edge_geo_v2=self.edge_geo_v2,
            edge_evol=self.edge_evol,
            style_global=self.style_global,
            topo_diffuse=self.topo_diffuse,
            edge_dim=self.edge_dim,
            diff_steps=self.diff_steps,
            style_drop_p=float(style_drop_p),
        )

    def forward(self, b: dict) -> torch.Tensor:
        self._shift = int(torch.randint(0, 4, (1,))) if self.training and self.shuffle_orders else 0
        x = ((b["x"] - self.feat_mean) / self.feat_std).clamp(-10, 10) * self.feat_keep
        h = self.embed(x, b["pts"])
        if self.path_enc is not None:
            h = h + self.path_enc(b["pts"], b["mask0"]).to(h.dtype)
        if self.name_embed is not None and "ltok" in b:
            tok = b["ltok"]
            m = (tok > 0).to(h.dtype)[..., None]
            v = (self.name_embed(tok).to(h.dtype) * m).sum(2) / m.sum(2).clamp(min=1)
            per = gather_tokens(self.name_proj(v), b["layer"].clamp(max=tok.shape[1] - 1))
            h = h + per * b["mask0"][..., None].to(h.dtype)
        if self.mode_embed is not None and "mode" in b:
            h = h + self.mode_embed(b["mode"])[:, None, :] * b["mask0"][..., None].to(h.dtype)
        mae = b.get("mae") if self.mask_token is not None else None
        if mae is not None:
            h = torch.where(mae[..., None], self.mask_token.to(h.dtype), h)
        if self.img is not None:
            h = h + self.img(b).to(h.dtype)
        if self.topo_mlp is not None:
            t_feat = b.get("topo_feat")
            if t_feat is None:
                t_feat = compute_graph_topo(b, topo_mode_of(self))
            h = h + self.topo_mlp(t_feat.to(device=h.device, dtype=h.dtype)) * b["mask0"][..., None].to(h.dtype)

        g = link_context(b) if "graph" in self.mixers else None
        grp = b["style"] if self.pool_by == "style" and "style" in b else b["layer"]
        has_pool0 = (
            any(blk.pool is not None for blk in self.enc[0])
            or (self.levels > 1 and any(blk.pool is not None for blk in self.dec[0]))
        )
        if has_pool0 and grp.numel():
            n_grp = 1 if (self.config.get("no_layers") and self.pool_by != "style") else (int(grp.max()) + 1)
        else:
            n_grp = None

        skips = []
        all_valids = torch.stack([b[f"mask{l}"].all() for l in range(self.levels)]).tolist() if self.levels > 0 else []
        sdpa_splits = precompute_sdpa_splits(
            b, self.levels, self.enc, self.dec, self._order_idx, self.config["patch"], all_valids
        )
        bi = 0
        for l in range(self.levels):
            mask, pos = b[f"mask{l}"], b[f"xy{l}"] / LEVEL_CELLS[l] / 8.0
            av = bool(all_valids[l])
            if l > 0:
                h = self._pool(self.down[l - 1](h), b[f"parent{l}"], b[f"mask{l - 1}"], mask.shape[1])
                if not av:
                    h = h * mask[..., None]
            for blk in self.enc[l]:
                k = self._order_idx(b, l, bi)
                perm = b[f"perm{l}"][:, k]
                h = blk(
                    h, pos, mask, perm,
                    grp if l == 0 else None, g if l == 0 else None, n_grp if l == 0 else None,
                    all_valid=av, id_perm=(l == 0 and k == 0), patch_info=sdpa_splits.get((l, k)),
                )
                bi += 1
            skips.append(h)

        for l in range(self.levels - 2, -1, -1):
            mask, pos = b[f"mask{l}"], b[f"xy{l}"] / LEVEL_CELLS[l] / 8.0
            av = all_valids[l]
            up = gather_tokens(self.up_proj[l](h), b[f"parent{l + 1}"])
            h = up + self.skip_proj[l](skips[l])
            if not av:
                h = h * mask[..., None]
            for blk in self.dec[l]:
                k = self._order_idx(b, l, bi)
                perm = b[f"perm{l}"][:, k]
                h = blk(
                    h, pos, mask, perm,
                    grp if l == 0 else None, g if l == 0 else None, n_grp if l == 0 else None,
                    all_valid=av, id_perm=(l == 0 and k == 0), patch_info=sdpa_splits.get((l, k)),
                )
                bi += 1

        for rb in self.rel:
            if "edges" in b:
                h = rb(h, b, b["x"])

        need_links = (
            len(self.gat) > 0
            or self.edge_mlp is not None
            or self.continuation is not None
            or self.comp_ctx is not None
            or self.topo_diff is not None
        )
        links = flat_links(b) if need_links else None
        link_geo = link_ext = link_dir = e_state = None
        if links is not None:
            if self.edge_geo_v2:
                link_geo, link_ext, link_dir = directed_junction_geometry(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            else:
                link_geo = edge_geometry(b, links[0], links[1], b["x"], style=self.edge_style)
            if self.edge_init is not None:
                geo_sym = torch.cat([link_geo, link_ext], dim=-1) if link_ext is not None else link_geo
                e_state = self.edge_init(links[2], geo_sym)

        i_both = kind0_c = None
        if links is not None and len(links[0]) > 0 and len(self.gat) > 0:
            i_both = torch.cat([links[0], links[1]])
            kind0_c = links[2].clamp(0, self.gat[0].kind_b.num_embeddings - 1)

        # GraphGPS-style Local -> Global (Style + Virtual + SW-CC) -> Local interleaved reasoning
        mid = len(self.gat) // 2
        for idx_g, ga in enumerate(self.gat):
            h, e_state = ga(
                h, b, b["x"], links,
                geo=link_geo, geo_ext=link_ext, geo_dir=link_dir, e_state=e_state,
                i_both=i_both, kind0_c=kind0_c,
            )
            if idx_g + 1 == mid:
                if self.style_ctx is not None:
                    h = self.style_ctx(h, b)
                if self.comp_ctx is not None:
                    h = self.comp_ctx(h, b, links)
        if mid == 0:
            if self.style_ctx is not None:
                h = self.style_ctx(h, b)
            if self.comp_ctx is not None:
                h = self.comp_ctx(h, b, links)

        # Learned Edge-Gated APPNP Diffusion (expands selective topological horizon 4 -> 12+ hops)
        if self.topo_diff is not None:
            h = self.topo_diff(h, b, links, geo6=link_geo, geo_dir=link_dir, e_state=e_state)

        self.last_edge = None
        if self.edge_mlp is not None and links is not None:
            self.last_edge = (
                self.edge_mlp(h, b, b["x"], links, geo=link_geo, geo_ext=link_ext, e_state=e_state),
                links[0],
                links[1],
            )
        if self.gc_layer is not None:
            m0, xy0 = b["mask0"], b["xy0"]
            h = h + self.gc_layer(h, b["layer"], m0, xy0) + self.gc_style(h, b.get("style", b["layer"]), m0, xy0)
        if mae is not None:
            return self.recon(h)
        if self.layer_mlp is not None:
            n_l = int(b["layer"].max()) + 1
            g_l = self._pool(h, b["layer"], b["mask0"], n_l)
            if self.lh_name is not None and "ltok" in b:
                tok = b["ltok"][:, :n_l]
                m = (tok > 0).to(g_l.dtype)[..., None]
                v = (self.lh_name(tok).to(g_l.dtype) * m).sum(2) / m.sum(2).clamp(min=1)
                g_l = g_l + self.lh_name_proj(v)
            self.last_layer = self.layer_mlp(g_l)[..., 0]
        if self.obj_mlp is not None:
            self.last_obj = self.obj_mlp(h)
        self.last_h = h if self.group_head is not None else None
        logit = self.head(h)[..., 0] if self.stroke_classes == 1 else self.head(h)
        if self.continuation is not None:
            logit = self.continuation(h, logit, links, link_geo)
        self.last_piece = self.piece(h, logit, b) if self.piece is not None and "pc_tok" in b else None
        return logit

    def load_from_backbone(self, state: dict) -> tuple[list[str], list[str]]:
        """Warm-start ``OpenStroke48`` cleanly from an OpenStroke41 / 44 / 45 / 46 / 47 state dict."""
        return load_openstroke48_weights(self, state, new_heads=True)


def load_openstroke48_weights(
    model: nn.Module,
    state: dict,
    *,
    new_heads: bool = True,
) -> tuple[list[str], list[str]]:
    """Load an OpenStroke41..48 state dict into ``OpenStroke48``, preserving exact Step-0 parity.

    Handles:
      - Exact 1:1 copy of PTv3 U-Net, ShapeEncoder, ResNet18-FPN, CADStemV2, 18D topo_mlp,
        base 6D GraphAttention, EdgeHead, GroupClsHead, and matching-class stroke head.
      - Safe 4D -> 6D zero-padding if warm-starting from OpenStroke41/44/45.
      - Dropping mismatched dynamic class heads (``head.3.*``), old ``topo_mlp`` / ``cad_stem``,
        and unused task-specific heads (e.g. HVAC ``group_head``/``edge_mlp`` -> multi-class FIRE/PLUMBING).
    """
    from . import _DROPPABLE_SRC_PREFIXES, _OPTIONAL_HEAD_PREFIXES, _RESIZE_HEAD_PREFIXES

    own = model.state_dict()
    if "feat_keep" in own and "feat_keep" not in state:
        state = {**state, "feat_keep": own["feat_keep"]}
    if not new_heads:
        model.load_state_dict(state)
        return [], []

    allowed_missing = _OPTIONAL_HEAD_PREFIXES + OS48_OPTIONAL_PREFIXES
    cleaned = {}
    for k, v in state.items():
        if k not in own and k.startswith(_DROPPABLE_SRC_PREFIXES):
            continue
        if (
            k in own
            and k.endswith(("kind.weight", "kind_b.weight", "kind_v.weight"))
            and v.ndim == 2 and own[k].ndim == 2
            and v.shape[1] == own[k].shape[1] and v.shape[0] < own[k].shape[0]
        ):
            padded = own[k].new_zeros(own[k].shape)
            padded[:v.shape[0]] = v.to(padded.dtype)
            cleaned[k] = padded
        elif (
            k in own
            and k.endswith(("geo_b.weight", "geo_v.weight", "edge_mlp.geo.weight"))
            and v.ndim == 2 and own[k].ndim == 2
            and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1]
        ):
            padded = own[k].new_zeros(own[k].shape)
            padded[:, :v.shape[1]] = v.to(padded.dtype)
            cleaned[k] = padded
        elif k in own and k.startswith(_RESIZE_HEAD_PREFIXES) and tuple(v.shape) != tuple(own[k].shape):
            continue
        else:
            cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    bad = [k for k in missing if not k.startswith(allowed_missing)]
    if bad or unexpected:
        raise RuntimeError(f"OpenStroke48 checkpoint mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")
    return list(missing), list(unexpected)
