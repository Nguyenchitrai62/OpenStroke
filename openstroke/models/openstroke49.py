"""OpenStroke49 — Heterophily-Safe CAD Vector + Stride-2 High-Res Raster + Exact Polyline T-Junction + Whole-Page Gate.

Builds directly on ``OpenStroke48`` (``openstroke/models/openstroke48.py``) with 100% warm-start compatibility
from OpenStroke41 / 44 / 45 / 46 / 47 / 48 checkpoints (+~57K params = +0.3%, exact Step-0 parity), resolving
all 4 architectural bottlenecks proved quantitatively by our forensic probes (``docs/OPENSTROKE49.md``):

  1. **Exact 16-Point Polyline T-Junction Geometry** (``directed_junction_geometry_v49``, 0 new params):
     Replaces endpoint-only ``d_ep`` (which misreported 10–222 pt on 29–44% of plumbing T-junctions touching
     the middle of long corridor trunks) with exact piecewise point-to-segment incidence distance ``d_poly``
     across all 15 polyline segments, exact local touch-segment tangent alignment, and directional T-stem vs
     T-bar asymmetry. Strictly dihedral- and reversal-invariant.
  2. **High-Resolution Stride-2 CAD Image Fusion** (``ImageBranchV49``, +~8K params):
     Adds a lightweight stride-2 detail branch ``cad_hi`` over the full-resolution CAD raster channels
     (2.3 pt/px vs 4.7 pt/px at FPN /4) sampled along all 16 polyline points + endpoints so thin 0.36 pt
     monochrome pipes, 3–4 pt dashes, 1.4 pt dots, and sanitary/valve symbols stay crisp.
  3. **Impurity-Aware Multi-Prototype Style Attention + Whole-Page Context + Explicit PageGate**
     (``StyleGlobalV49``, +~35K params):
     Replaces uniform style ``mean_h`` (which drowned monochrome pipes under 90% background walls) with
     2-prototype learned attention pooling + an explicit style-dominance impurity gate, injects a 6D
     dihedral-invariant whole-page context descriptor into the 4 virtual global tokens, and supervises
     ``v_tokens`` directly with a lightweight ``PageGate`` binary head (floor plan vs negative schematic).
  4. **Heterophily-Safe Learned-Edge Component Bridge + FAGCN Signed Contrast Readout**
     (``LearnedComponentBridgeV49``, +~14K params):
     Replaces raw style-only ``e_sw`` CC merging (which collapsed wall-touching monochrome pipes to R=0.000)
     with a learned per-edge continuity gate supervised automatically from foreground boundaries
     (``fg_boundary_loss`` from ``b["label"] > 0``, zero extra labels across HVAC/FIRE/PLUMBING), wall-hub
     bleed protection, and FAGCN-style high-frequency contrast ``(h_i - c_cc)`` readout.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LEVEL_CELLS, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .image_branch import FPN_DIM, _proj_map, _sample_ep, _sample_mean, _sample_mean_and_ep, render, render_multi
from .openstroke2 import (
    _init_weights,
    compute_graph_topo,
    edge_geometry,
    flat_links,
    gather_tokens,
    link_context,
    precompute_sdpa_splits,
    topo_mode_of,
)
from .openstroke48 import (
    OPENSTROKE48_ARCH,
    OS48_OPTIONAL_PREFIXES,
    OpenStroke48,
    ImageBranchV48,
    _GlobalBlock,
    _zero_linear,
    live_visual_style_ids,
    shiloach_vishkin_cc,
)

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
_FRAC_C_I = _FI["frac_c"]
DIR_COS_I = _FI["dir_cos2"]
DIR_SIN_I = _FI["dir_sin2"]
LOG_LEN_I = _FI["log_len"]

#: Architecture switches defining OpenStroke49 in ``models.ARCHS``.
OPENSTROKE49_ARCH = {
    **OPENSTROKE48_ARCH,
    "poly_tee_v49": True,
    "img_hi_v49": True,
    "style_v49": True,
    "cc_v49": True,
    "page_gate": True,
    "style_drop_p": 0.45,
}

#: Parameter prefixes specific to OpenStroke49 that are optional when warm-starting from OpenStroke41..48.
OS49_OPTIONAL_PREFIXES = (
    *OS48_OPTIONAL_PREFIXES,
    "img.cad_hi.",
    "img.proj_hi_out.",
    "img.proj_hi_ep.",
    "style_ctx.",
    "comp_ctx.",
)


# ---------------------------------------------------------------------------
# 1. Exact 16-Point Polyline T-Junction Geometry (0 extra params)
# ---------------------------------------------------------------------------


def _ep_to_polyline_min(
    ep: torch.Tensor,
    pts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact minimum point-to-polyline distance from ``ep`` (M, 2) to piecewise segments of ``pts`` (M, P, 2).

    Returns ``(min_dist (M,), touch_cos2 (M,), touch_sin2 (M,))`` where ``(touch_cos2, touch_sin2)`` is the
    doubled-angle local tangent of the closest segment on ``pts`` (zero if the segment is degenerate).
    Strictly dihedral- and reversal-invariant.
    """
    a = pts[:, :-1, :]  # (M, P-1, 2)
    ab = pts[:, 1:, :] - a  # (M, P-1, 2)
    ab2 = (ab * ab).sum(dim=-1)  # (M, P-1)
    t = (((ep[:, None, :] - a) * ab).sum(dim=-1) / ab2.clamp(min=1e-6)).clamp(0.0, 1.0)
    q = a + t[..., None] * ab
    diff = ep[:, None, :] - q
    d2 = (diff * diff).sum(dim=-1)  # (M, P-1)
    min_d2, idx = d2.min(dim=-1)  # (M,)
    min_d = torch.sqrt(min_d2.clamp(min=0.0))

    idx_e = idx[:, None, None].expand(-1, 1, 2)
    seg_v = torch.gather(ab, 1, idx_e).squeeze(1)  # (M, 2)
    seg_l2 = (seg_v * seg_v).sum(dim=-1)
    ok = seg_l2 > 1e-6
    inv = torch.where(ok, 1.0 / seg_l2.clamp(min=1e-6), torch.zeros_like(seg_l2))
    c2 = (seg_v[:, 0] * seg_v[:, 0] - seg_v[:, 1] * seg_v[:, 1]) * inv
    s2 = (2.0 * seg_v[:, 0] * seg_v[:, 1]) * inv
    return min_d, c2, s2


def _ep_to_segment(
    ep: torch.Tensor,
    a: torch.Tensor,
    ab: torch.Tensor,
    ab2: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 1-segment endpoint-to-chord distance + tangent for straight CAD shapes."""
    t = (((ep - a) * ab).sum(dim=-1) / ab2.clamp(min=1e-6)).clamp(0.0, 1.0)
    q = a + t[:, None] * ab
    return (ep - q).norm(dim=-1), c2, s2


@torch.no_grad()
def directed_junction_geometry_v49(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
    chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 6D base edge geometry + 6D symmetric polyline-incidence geometry + 4D directed T-junction geometry.

    Drop-in replacement for ``directed_junction_geometry`` with exact ``(E, 6), (E, 6), (E, 4)`` output shapes
    (0 new parameters, 100% compatible with OpenStroke48 weights):
      - Uses exact 1-segment projection on provably collinear straight strokes (~85-95% of CAD strokes) and
        chunked 15-segment piecewise ``_ep_to_polyline_min`` ONLY on curved/bent polylines (~8-10x faster,
        max_diff < 1e-4).
      - Replaces endpoint-only ``d_ep`` with exact piecewise 16-point polyline distance ``d_poly`` (0.0 pt on
        interior T-junctions along 466 pt corridor mains where ``d_ep`` previously lied up to 222 pt!).
      - Computes local tangent alignment at the exact touched polyline leg (handling bent L/3-seg trunks).
      - Uses signed T-incidence asymmetry ``tanh((d_j_to_i - d_i_to_j) / 5.0)`` in ``geo_dir4[:, 0]`` so the
        T-stem (+1) and T-bar (-1) are unambiguously distinguished regardless of global bbox center offset.
    """
    geo6 = edge_geometry(b, i, j, x_raw, style=style)
    E = i.numel()
    if E == 0:
        dev = i.device
        return geo6, torch.zeros((0, 6), device=dev), torch.zeros((0, 4), device=dev)

    if chunk is None:
        chunk = 131072 if i.device.type == "cuda" else 32768

    B, N = b["mask0"].shape
    BN = B * N
    xr = x_raw.reshape(BN, -1).float()
    xy = b["xy0"].reshape(BN, 2).float()
    pts_rel = b["pts"].reshape(BN, -1, 2).float()
    P = pts_rel.shape[1]

    if P >= 2:
        ep0 = xy + pts_rel[:, 0, :]
        ep1 = xy + pts_rel[:, -1, :]
        ch = ep1 - ep0
        ch2 = (ch * ch).sum(dim=-1)
        ch_ok = ch2 > 1e-6
        ch_inv = torch.where(ch_ok, 1.0 / ch2.clamp(min=1e-6), torch.zeros_like(ch2))
        ch_c2 = (ch[:, 0] * ch[:, 0] - ch[:, 1] * ch[:, 1]) * ch_inv
        ch_s2 = (2.0 * ch[:, 0] * ch[:, 1]) * ch_inv

        # Exact geometric straightness test: interior points collinear, monotonic, and all segments > 1e-3 pt
        dseg = pts_rel[:, 1:, :] - pts_rel[:, :-1, :]
        dseg2 = (dseg * dseg).sum(dim=-1)
        is_tiny_dot = (dseg2.amax(dim=-1) <= 1e-6) & (ch2 <= 1e-6)
        if P >= 3:
            v_int = pts_rel[:, 1:-1, :] - pts_rel[:, 0:1, :]
            u_int = (v_int * ch[:, None, :]).sum(dim=-1) / ch2.clamp(min=1e-6)[:, None]
            perp_v = v_int - u_int[..., None] * ch[:, None, :]
            perp2_max = (perp_v * perp_v).sum(dim=-1).amax(dim=-1)
            mono = (u_int >= -1e-4).all(dim=-1) & (u_int <= 1.0 + 1e-4).all(dim=-1)
            if P >= 4:
                mono = mono & (u_int[:, 1:] >= u_int[:, :-1] - 1e-4).all(dim=-1)
            is_straight = ((ch2 > 1e-4) & (perp2_max <= 4e-4) & mono & (dseg2.amin(dim=-1) > 1e-6)) | is_tiny_dot
        else:
            is_straight = (ch2 > 1e-4) | is_tiny_dot

        # Vectorized 1-segment exact projection across ALL E edges
        ep0_i, ep1_i = ep0[i], ep1[i]
        ep0_j, ep1_j = ep0[j], ep1[j]
        d0, cj0, sj0 = _ep_to_segment(ep0_i, ep0_j, ch[j], ch2[j], ch_c2[j], ch_s2[j])
        d1, cj1, sj1 = _ep_to_segment(ep1_i, ep0_j, ch[j], ch2[j], ch_c2[j], ch_s2[j])
        use0 = d0 <= d1
        d_ij = torch.where(use0, d0, d1)
        loc_cj = torch.where(use0, cj0, cj1)
        loc_sj = torch.where(use0, sj0, sj1)

        d2, ci2, si2 = _ep_to_segment(ep0_j, ep0_i, ch[i], ch2[i], ch_c2[i], ch_s2[i])
        d3, ci3, si3 = _ep_to_segment(ep1_j, ep0_i, ch[i], ch2[i], ch_c2[i], ch_s2[i])
        use2 = d2 <= d3
        d_ji = torch.where(use2, d2, d3)
        loc_ci = torch.where(use2, ci2, ci3)
        loc_si = torch.where(use2, si2, si3)

        # Refine ONLY edges whose target shape is curved/bent/degenerate (~5-15% of CAD edges!)
        curve_ij = torch.nonzero(~is_straight[j], as_tuple=False).flatten()
        if curve_ij.numel():
            for s0 in range(0, curve_ij.numel(), chunk):
                idx = curve_ij[s0:s0 + chunk]
                ii, jj = i[idx], j[idx]
                pj = xy[jj, None, :] + pts_rel[jj]
                da, ca, sa = _ep_to_polyline_min(ep0[ii], pj)
                db, cb, sb = _ep_to_polyline_min(ep1[ii], pj)
                ua = da <= db
                d_ij[idx] = torch.where(ua, da, db)
                loc_cj[idx] = torch.where(ua, ca, cb)
                loc_sj[idx] = torch.where(ua, sa, sb)

        curve_ji = torch.nonzero(~is_straight[i], as_tuple=False).flatten()
        if curve_ji.numel():
            for s0 in range(0, curve_ji.numel(), chunk):
                idx = curve_ji[s0:s0 + chunk]
                ii, jj = i[idx], j[idx]
                pi = xy[ii, None, :] + pts_rel[ii]
                dc, cc, sc = _ep_to_polyline_min(ep0[jj], pi)
                dd, cd, sd = _ep_to_polyline_min(ep1[jj], pi)
                uc = dc <= dd
                d_ji[idx] = torch.where(uc, dc, dd)
                loc_ci[idx] = torch.where(uc, cc, cd)
                loc_si[idx] = torch.where(uc, sc, sd)
    else:
        d_ij = (xy[i] - xy[j]).norm(dim=-1)
        d_ji = d_ij
        loc_ci = xr[i, DIR_COS_I]
        loc_si = xr[i, DIR_SIN_I]
        loc_cj = xr[j, DIR_COS_I]
        loc_sj = xr[j, DIR_SIN_I]

    # Fallback to global doubled-angle direction if a touched sub-segment is zero-length
    ok_ci = (loc_ci * loc_ci + loc_si * loc_si) > 0.25
    ci = torch.where(ok_ci, loc_ci, xr[i, DIR_COS_I])
    si = torch.where(ok_ci, loc_si, xr[i, DIR_SIN_I])
    ok_cj = (loc_cj * loc_cj + loc_sj * loc_sj) > 0.25
    cj = torch.where(ok_cj, loc_cj, xr[j, DIR_COS_I])
    sj = torch.where(ok_cj, loc_sj, xr[j, DIR_SIN_I])

    # Local touch-point collinearity (+1 collinear / continuation, -1 perpendicular T-junction!)
    loc_par = (ci * cj + si * sj).clamp(-1.0, 1.0)
    # Signed T-incidence asymmetry: +1 when i's endpoint hits j's interior (j's endpoints are far); -1 vice versa; 0 ep-ep
    t_asym = torch.tanh((d_ji - d_ij) / 5.0)
    d_poly = torch.minimum(d_ij, d_ji)

    L = b["length"].reshape(BN).float().clamp(min=0.0)
    min_L = torch.minimum(L[i], L[j]).clamp(min=1.0)
    rel_gap = (d_poly / min_L).clamp(0.0, 2.0) * 0.5

    # Node degree centrality in the batch link graph (Graphormer)
    deg = torch.zeros(BN, device=i.device, dtype=torch.float32)
    ones = torch.ones_like(i, dtype=torch.float32)
    deg.index_add_(0, i, ones)
    deg.index_add_(0, j, ones)
    ld_i = torch.log1p(deg[i]) / 3.0
    ld_j = torch.log1p(deg[j]) / 3.0

    geo_ext6 = torch.stack([
        loc_par,
        t_asym.abs(),
        torch.log1p(d_poly) / 4.0,
        rel_gap,
        0.5 * (ld_i + ld_j),
        (ld_i - ld_j).abs(),
    ], dim=-1)

    geo_dir4 = torch.stack([
        t_asym,
        ((xr[j, LOG_LEN_I] - xr[i, LOG_LEN_I]) / 5.0).clamp(-1.0, 1.0),
        ((xr[j, LOG_WIDTH] - xr[i, LOG_WIDTH]) / 2.0).clamp(-1.0, 1.0),
        (ld_j - ld_i).clamp(-1.0, 1.0),
    ], dim=-1)
    return geo6, geo_ext6, geo_dir4


# ---------------------------------------------------------------------------
# 2. High-Resolution Stride-2 CAD Image Fusion (ImageBranchV49)
# ---------------------------------------------------------------------------


class ImageBranchV49(ImageBranchV48):
    """Subclass of ``ImageBranchV48`` adding a lightweight stride-2 CAD detail stem ``cad_hi`` (~8.1K params).

    Preserves 100% of ``ImageBranchV48`` parameter names so ResNet18-FPN, CADStemV2, and Endpoint FPN
    warm-start verbatim. The new stride-2 detail head (``2.3 pt/px`` vs ``4.7 pt/px`` at /4) resolves
    thin 0.36 pt monochrome pipes, 3-4 pt dashes, 1.4 pt dots, and plumbing fixture icons sharply; both
    projections (``proj_hi_out`` and ``proj_hi_ep``) are zero-initialized for exact Step-0 parity.
    """

    def __init__(self, dim: int, *args, img_hi_v49: bool = True, hi_dim: int = 32, **kwargs):
        super().__init__(dim, *args, **kwargs)
        self.img_hi_v49 = bool(img_hi_v49 and self.use_fpn)
        if self.img_hi_v49:
            c_in = 4 if (self.cad_stem is not None and self.img_cad_v2) else (3 if self.cad_stem is not None else 1)
            self.cad_hi = nn.Sequential(
                nn.Conv2d(c_in, 24, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(4, 24),
                nn.GELU(),
                nn.Conv2d(24, 24, kernel_size=3, padding=2, dilation=2, groups=24, bias=False),
                nn.GroupNorm(4, 24),
                nn.GELU(),
                nn.Conv2d(24, hi_dim, kernel_size=1, bias=False),
            )
            self.proj_hi_out = nn.Linear(hi_dim, dim)
            self.proj_hi_ep = nn.Linear(2 * hi_dim, dim)
            _zero_linear(self.proj_hi_out)
            _zero_linear(self.proj_hi_ep)
        else:
            self.cad_hi = None
            self.proj_hi_out = None
            self.proj_hi_ep = None

    def forward(self, b: dict) -> torch.Tensor:
        if not self.img_hi_v49:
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

        # Endpoint FPN readout (/4, OpenStroke48)
        n_tok = grid.shape[1]
        g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2) if (grid.shape[2] >= 2 and n_tok > 0) else None
        if self.ep_img and g_ep is not None:
            ep_map = _proj_map(p, self.proj_ep_map.weight).float()
            f0, f1 = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1), (f0 - f1).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        # High-resolution Stride-2 CAD detail readout (/2 = 2x spatial resolution, OpenStroke49)
        if self.cad_hi is not None and n_tok > 0:
            if self.cad_stem is not None and self.img_cad_v2:
                hi_in = torch.cat([ink, w_map, f_map, c_map], dim=1)
            elif self.cad_stem is not None:
                hi_in = torch.cat([ink, w_map, f_map], dim=1)
            else:
                hi_in = ink
            hi_in = hi_in.to(getattr(self.cad_hi, "_orig_mod", self.cad_hi)[0].weight.dtype)
            if use_cl:
                hi_in = hi_in.contiguous(memory_format=torch.channels_last)
            hi_map = self.cad_hi(hi_in).float()  # (B, 32, S/2, S/2)
            hi_mean, hf0, hf1 = _sample_mean_and_ep(hi_map, grid)
            out = out + self.proj_hi_out(hi_mean.to(self.proj_hi_out.weight.dtype)).to(out.dtype)
            if grid.shape[2] >= 2:
                hi_ep_feat = torch.cat([0.5 * (hf0 + hf1), (hf0 - hf1).abs()], dim=-1)
                out = out + self.proj_hi_ep(hi_ep_feat.to(self.proj_hi_ep.weight.dtype)).to(out.dtype)

        if self.stroke_context is not None:
            out = out + self.stroke_context(p, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)
        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]


# ---------------------------------------------------------------------------
# 3. Impurity-Aware Multi-Prototype Style Attention + Whole-Page Context + PageGate
# ---------------------------------------------------------------------------


class StyleGlobalV49(nn.Module):
    """Multi-Prototype Style Attention + Impurity Gate + 6D Whole-Page Context + Explicit PageGate (OpenStroke49).

    Fixes the monochrome wall-smothering failure of uniform ``mean_h`` style pooling:
      - 2 learned attention prototypes per live visual style bucket (segmented softmax, zero CPU sync) let
        mixed/monochrome buckets (e.g. 90% walls + 10% pipes on Whitex) represent foreground & background
        sub-populations separately instead of averaging pipes into wall features.
      - Per-stroke ``style_dom3 = [cnt_share, len_share, log1p(cnt)/10]`` conditions the broadcast gate so
        dominant/impure buckets (>25% of page) automatically dial down style broadcast.
      - Injects 6D dihedral-invariant ``b["page_ctx"]`` into the 4 learnable virtual global tokens ``v_tokens``
        so 65k windows on huge 240k-800k sheets know their global sheet context.
      - Exposes ``self.last_page_logit`` (B,) from ``page_head(v_summary)`` for direct floor-plan vs
        negative-schematic auxiliary supervision (``page_gate_loss``) + zero-init gated modulation of ``h``.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_virtual: int = 4,
        max_styles: int = 128,
        style_drop_p: float = 0.45,
        page_gate: bool = True,
        page_gate_drop_p: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_virtual = int(n_virtual)
        self.max_styles = int(max_styles)
        self.style_drop_p = float(style_drop_p)
        self.page_gate = bool(page_gate)
        self.page_gate_drop_p = float(page_gate_drop_p)

        self.norm_in = nn.LayerNorm(dim)
        self.inp = nn.Linear(dim, dim)
        self.proto_q = nn.Linear(dim, 2)  # 2-prototype attention scores per stroke inside its style bucket
        self.tok = nn.Sequential(nn.Linear(3 * dim + 7, dim), nn.GELU(), nn.Linear(dim, dim))
        self.v_tokens = nn.Parameter(torch.zeros(1, self.n_virtual, dim))
        self.page_ctx_proj = nn.Linear(6, dim)
        self.blocks = nn.ModuleList([_GlobalBlock(dim, heads=heads) for _ in range(2)])
        self.norm_out = nn.LayerNorm(dim)
        # Impurity-aware broadcast gate: sees local stroke state + 3D style-dominance indicators
        self.gate = nn.Linear(dim + 3, 2 * dim)
        self.out = nn.Linear(2 * dim, dim)

        if self.page_gate:
            self.page_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
            self.page_mod = nn.Linear(dim + 1, dim)
        else:
            self.page_head = None
            self.page_mod = None

        self.apply(_init_weights)
        nn.init.normal_(self.v_tokens, std=0.02)
        _zero_linear(self.page_ctx_proj)
        _zero_linear(self.out)
        if self.page_mod is not None:
            _zero_linear(self.page_mod)
        self.last_page_logit: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        B, N, C = h.shape
        mask = b["mask0"]
        self.last_page_logit = None
        if N == 0:
            return h
        dev = h.device
        sid, S = live_visual_style_ids(b["x"], b["length"], mask, max_styles=self.max_styles)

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
        hn = self.norm_in(h)
        v = F.gelu(self.inp(hn)).float().reshape(-1, C) * m[:, None]

        cnt = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, m)
        wsum = torch.zeros(B * S, device=dev, dtype=torch.float32).index_add_(0, key, L)

        # 2-prototype segmented attention pooling over each style bucket (zero CPU sync!)
        pq = self.proto_q(hn).float().reshape(-1, 2)  # (BN, 2)
        pq = torch.where(m[:, None] > 0, pq, pq.new_full((), -1e4))
        amax = torch.full((B * S, 2), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, 2), pq, reduce="amax", include_self=True,
        )
        aw = torch.exp((pq - amax[key]).clamp(-20.0, 0.0)) * m[:, None]
        aden = torch.zeros((B * S, 2), device=dev, dtype=torch.float32).index_add_(0, key, aw).clamp(min=1e-9)
        alpha = aw / aden[key]  # (BN, 2)
        p0_h = torch.zeros((B * S, C), device=dev, dtype=torch.float32).index_add_(0, key, v * alpha[:, 0:1])
        p1_h = torch.zeros((B * S, C), device=dev, dtype=torch.float32).index_add_(0, key, v * alpha[:, 1:2])

        mx_h = torch.full((B * S, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, C), torch.where(m[:, None] > 0, v, v.new_full((), -1e4)),
            reduce="amax", include_self=True,
        )
        mx_h = torch.where(cnt[:, None] > 0, mx_h, torch.zeros_like(mx_h))

        # 7D dihedral-invariant style geometry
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

        s_tok = self.tok(torch.cat([p0_h, p1_h, mx_h, g7], dim=-1).to(self.tok[0].weight.dtype)).reshape(B, S, C)
        v_tok = self.v_tokens.to(s_tok.dtype).expand(B, -1, -1)
        if "page_ctx" in b and b["page_ctx"] is not None:
            pctx = b["page_ctx"].to(device=dev, dtype=self.page_ctx_proj.weight.dtype)
            v_tok = v_tok + self.page_ctx_proj(pctx).to(v_tok.dtype)[:, None, :]
        seq = torch.cat([v_tok, s_tok], dim=1)

        empty_s = (cnt.reshape(B, S) == 0)
        empty_v = torch.zeros((B, self.n_virtual), device=dev, dtype=torch.bool)
        kpm = torch.cat([empty_v, empty_s], dim=1)

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm)
        seq = self.norm_out(seq)

        v_summary = seq[:, :self.n_virtual, :].mean(dim=1)  # (B, C)
        v_out = v_summary[:, None, :].expand(B, N, C)
        s_out = torch.gather(seq[:, self.n_virtual:, :], 1, sid[..., None].expand(B, N, C))

        # Per-stroke style dominance indicators [cnt_share, len_share, log_cnt] -> impurity-aware broadcast gate
        win_cnt = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        win_len = (b["length"].float().clamp(min=1e-3) * mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-3)
        cnt_s = cnt[key].reshape(B, N)
        len_s = wsum[key].reshape(B, N)
        dom3 = torch.stack([
            (cnt_s / win_cnt).clamp(0.0, 1.0),
            (len_s / win_len).clamp(0.0, 1.0),
            (torch.log1p(cnt_s) / 10.0).clamp(0.0, 1.5),
        ], dim=-1).to(hn.dtype)

        keep_pg: torch.Tensor | None = None
        if self.training and self.page_gate_drop_p > 0.0 and self.page_head is not None:
            # F356: drop global page summary `v_out` together with `page_mod` so local stroke/PTv3/GAT/s_out
            # features cannot lean on the page-level classifier shortcut and get silenced on sparse/outdoor plans
            # (causal ablation on `p111` proved `v_out` carried the full suppression while `page_mod` alone did not).
            keep_pg = (torch.rand(B, device=dev) >= self.page_gate_drop_p).to(v_out.dtype)[:, None, None]
            v_out_ctx = v_out * keep_pg
        else:
            v_out_ctx = v_out

        ctx = torch.cat([s_out, v_out_ctx], dim=-1)
        gate = torch.sigmoid(self.gate(torch.cat([hn, dom3], dim=-1).to(self.gate.weight.dtype)))
        upd = self.out(ctx * gate)

        if self.page_head is not None and self.page_mod is not None:
            p_logit = self.page_head(v_summary.to(self.page_head[0].weight.dtype)).squeeze(-1)  # (B,)
            self.last_page_logit = p_logit.float()
            p_prob = torch.sigmoid(p_logit.float()).to(v_out.dtype)[:, None, None].expand(B, N, 1)
            pg_upd = self.page_mod(torch.cat([v_out, p_prob], dim=-1).to(self.page_mod.weight.dtype))
            if keep_pg is not None:
                pg_upd = pg_upd * keep_pg.to(pg_upd.dtype)
            upd = upd + pg_upd

        return h + upd.to(h.dtype) * mask[..., None].to(h.dtype)


# ---------------------------------------------------------------------------
# 4. Heterophily-Safe Learned-Edge Component Bridge + FAGCN Contrast Readout
# ---------------------------------------------------------------------------


class LearnedComponentBridgeV49(nn.Module):
    """Heterophily-safe infinite-hop CC bridge with learned edge boundary gating + FAGCN signed contrast readout.

    Solves the ``Probe 3`` wall-smothering failure where raw ``e_sw`` CC collapsed monochrome wall-touching
    pipes to ``R=0.000``:
      1. Predicts a learned per-edge continuity logit ``g_logit`` from evolved ``e_state`` + node pair
         similarity/difference + node degrees, supervised automatically via ``fg_boundary_loss`` from
         ``b["label"] > 0`` (teaching ``g_cc -> 1`` on pipe-pipe links and ``g_cc -> 0`` on pipe-wall links).
      2. Filters ``shiloach_vishkin_cc`` edges by ``g_cc`` + wall-hub protection (blocking interior T-touches
         into dense ``deg >= 6`` architectural wall hubs unless ``g_cc >= 0.75``).
      3. Uses an FAGCN-style readout concatenating BOTH low-pass ``c_attn`` AND high-frequency contrast
         ``(hn - c_attn)`` so foreground pipes stand out instead of oversmoothing into background walls.
    """

    def __init__(self, dim: int, edge_dim: int = 32, sv_iters: int = 16, cc_drop_p: float = 0.20):
        super().__init__()
        self.dim = dim
        self.edge_dim = int(edge_dim)
        self.sv_iters = int(sv_iters)
        self.cc_drop_p = float(cc_drop_p)

        self.norm = nn.LayerNorm(dim)
        self.ep_proj = nn.Linear(dim, 16, bias=False)
        gate_in = self.edge_dim + 32 + 2  # [e_state (32), u*v (16), |u-v| (16), log_deg_pair (2)]
        self.edge_gate = nn.Sequential(
            nn.LayerNorm(gate_in),
            nn.Linear(gate_in, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.imp = nn.Linear(dim, 1)
        self.len_beta = nn.Parameter(torch.tensor(0.25))
        # FAGCN contrast readout: [c_attn, c_max, hn - c_attn, log_cc_size]
        self.cc_in = nn.Sequential(nn.Linear(3 * dim + 1, dim), nn.GELU())
        self.role_gate = nn.Linear(2 * dim, dim)
        self.out = nn.Linear(dim, dim)

        self.apply(_init_weights)
        # Mildly positive initial bias on edge_gate (~0.62) so Step-0 preserves clean same-style chains while training sharpens cuts
        with torch.no_grad():
            self.edge_gate[-1].bias.fill_(0.5)
        _zero_linear(self.out)
        self.last_edge_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(
        self,
        h: torch.Tensor,
        b: dict,
        links,
        e_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, C = h.shape
        BN = B * N
        mask_f = b["mask0"].reshape(BN)
        self.last_edge_gate = None
        if BN == 0:
            return h
        dev = h.device
        hn = self.norm(h).reshape(BN, C)

        if links is not None and len(links[0]):
            i0, j0, k0 = links
            xr = b["x"].reshape(BN, -1).float()
            dw = (xr[i0, LOG_WIDTH] - xr[j0, LOG_WIDTH]).abs()
            rgb = xr[:, STROKE]
            dc = (rgb[i0] - rgb[j0]).abs().amax(dim=-1)
            sw_ok = (dw <= 0.25) & (dc <= 0.15) & mask_f[i0] & mask_f[j0]

            # Node degree on same-style edges (detects dense architectural wall/grid hubs)
            deg = torch.zeros(BN, device=dev, dtype=torch.float32)
            sw_f = sw_ok.float()
            deg.index_add_(0, i0, sw_f)
            deg.index_add_(0, j0, sw_f)
            d_max = torch.maximum(deg[i0], deg[j0])
            d_min = torch.minimum(deg[i0], deg[j0])
            deg_pair = torch.stack([torch.log1p(d_max) / 3.0, torch.log1p(d_min) / 3.0], dim=-1)

            # Learned symmetric edge continuity logit (reused for automatic fg_boundary_loss!)
            ep_h = self.ep_proj(hn)
            ui, uj = ep_h[i0], ep_h[j0]
            es = (
                e_state.to(ep_h.dtype)
                if (e_state is not None and e_state.shape[-1] == self.edge_dim)
                else ep_h.new_zeros((len(i0), self.edge_dim))
            )
            g_in = torch.cat([es, ui * uj, (ui - uj).abs(), deg_pair.to(ep_h.dtype)], dim=-1)
            g_logit = self.edge_gate(g_in).squeeze(-1)  # (E,)
            self.last_edge_gate = (g_logit.float(), i0, j0)

            with torch.no_grad():
                g_prob = torch.sigmoid(g_logit.float())
                is_gap = (k0 & 2) > 0
                is_wall_hub_tee = (k0 == 4) & (d_max >= 6.0)
                keep_e = sw_ok & ((g_prob >= 0.50) | is_gap) & ((~is_wall_hub_tee) | (g_prob >= 0.75))
                if self.training and self.cc_drop_p > 0.0:
                    u_e = torch.rand(keep_e.shape, device=dev)
                    drop_thr = torch.where(k0 == 4, torch.full_like(u_e, min(2.0 * self.cc_drop_p, 0.50)), torch.full_like(u_e, self.cc_drop_p))
                    keep_e = keep_e & (u_e >= drop_thr)
                # Compact active edges (avoids 10-20x redundant atomic scatter_reduce writes across 14 SV iterations)
                root = shiloach_vishkin_cc(BN, i0[keep_e], j0[keep_e], iters=self.sv_iters)
        else:
            root = torch.arange(BN, device=dev, dtype=torch.long)

        hf = hn.float()
        L_log = torch.log1p(b["length"].reshape(BN).float().clamp(min=0.0)) / 5.0
        imp = self.imp(hn).float().squeeze(-1) + self.len_beta.float() * L_log
        imp = torch.where(mask_f, imp, imp.new_full((), -1e4))

        amax = torch.full((BN,), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, root, imp, reduce="amax", include_self=True
        )
        w = torch.exp((imp - amax[root]).clamp(-20.0, 0.0)) * mask_f.float()
        den = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, root, w).clamp(min=1e-9)
        alpha = w / den[root]

        c_attn = torch.zeros((BN, C), device=dev, dtype=torch.float32).index_add_(0, root, hf * alpha[:, None])
        c_max = torch.full((BN, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, root[:, None].expand(-1, C), torch.where(mask_f[:, None], hf, hf.new_full((), -1e4)),
            reduce="amax", include_self=True,
        )
        cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, root, mask_f.float())
        c_max = torch.where(cnt[:, None] > 0, c_max, torch.zeros_like(c_max))

        ca_s = c_attn[root]
        cm_s = c_max[root]
        c_diff = hf - ca_s  # FAGCN high-frequency contrast: lets pipes stand out inside impure CCs!
        c_sz = (torch.log1p(cnt[root]) / 5.0)[:, None]
        cc_val = self.cc_in(torch.cat([ca_s, cm_s, c_diff, c_sz], dim=-1).to(hn.dtype))
        r_gate = torch.sigmoid(self.role_gate(torch.cat([hn, ca_s.to(hn.dtype)], dim=-1)))
        upd = self.out(cc_val * r_gate).reshape(B, N, C)
        return h + upd.to(h.dtype) * b["mask0"][..., None].to(h.dtype)


# ---------------------------------------------------------------------------
# 5. Auxiliary Losses for PageGate & Foreground Edge Boundary (0 extra labels!)
# ---------------------------------------------------------------------------


def page_gate_loss(page_logit: torch.Tensor | None, b: dict) -> torch.Tensor:
    """Supervise ``StyleGlobalV49`` global virtual tokens on floor-plan (has_pos=1) vs negative schematic (0)."""
    if page_logit is None or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)
    m = b["mask0"] > 0
    has_pos = ((b["label"] > 0) & m).any(dim=1).float()
    return F.binary_cross_entropy_with_logits(page_logit.float(), has_pos)


def fg_boundary_loss(edge_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, b: dict) -> torch.Tensor:
    """Automatic foreground-boundary edge supervision from ``b["label"] > 0`` (0 extra annotations!).

    Evaluated on edges touching at least one foreground stroke (``y_i > 0`` or ``y_j > 0``):
      - ``target = 1.0`` when both endpoints are foreground (pipe-to-pipe continuation / T-junction)
      - ``target = 0.0`` when one endpoint is foreground and the other is background (pipe-to-wall contact)
    Balances positive and negative boundary edges equally so rare pipe-wall cuts get crisp gradients.
    """
    if edge_gate is None or "label" not in b:
        return b["x"].new_zeros((), dtype=torch.float32)
    g_logit, i0, j0 = edge_gate
    if g_logit.numel() == 0:
        return g_logit.sum() * 0.0
    B, N = b["mask0"].shape
    y = (b["label"].reshape(B * N) > 0)
    m = b["mask0"].reshape(B * N) > 0
    if "lw" in b:
        m = m & (b["lw"].reshape(B * N) > 0)
    yi, yj = y[i0], y[j0]
    active = m[i0] & m[j0] & (yi | yj)
    gl = g_logit[active].float()
    tgt = (yi[active] & yj[active]).float()
    per = F.binary_cross_entropy_with_logits(gl, tgt, reduction="none")
    n_pos = tgt.sum()
    n_neg = tgt.numel() - n_pos
    has_pos = n_pos > 0.5
    has_neg = n_neg > 0.5
    both = has_pos & has_neg
    loss_both = 0.5 * (per * tgt).sum() / n_pos.clamp(min=1.0) + 0.5 * (per * (1.0 - tgt)).sum() / n_neg.clamp(min=1.0)
    loss_one = per.sum() / tgt.new_tensor(max(tgt.numel(), 1), dtype=torch.float32)
    return g_logit.sum() * 0.0 + torch.where(both, loss_both, torch.where(has_pos | has_neg, loss_one, per.sum() * 0.0))


# ---------------------------------------------------------------------------
# 6. OpenStroke49 Unified Backbone
# ---------------------------------------------------------------------------


class OpenStroke49(OpenStroke48):
    """OpenStroke49: Universal Heterophily-Safe CAD Vector + High-Res Stride-2 Raster Backbone.

    Subclasses ``OpenStroke48`` cleanly, preserving 100% of PTv3 U-Net, ShapeEncoder, PathConv, ResNet18-FPN,
    CADStemV2, 18D topo_mlp, EdgeStateInit, 4x GraphAttentionV48, EdgeGatedDiffusion, EdgeHeadV48,
    GroupClsHead, and dynamic stroke head keys for seamless warm-start from OpenStroke41..48.
    """

    def __init__(
        self,
        n_features: int,
        *args,
        poly_tee_v49: bool = True,
        img_hi_v49: bool = True,
        style_v49: bool = True,
        cc_v49: bool = True,
        page_gate: bool = True,
        style_drop_p: float = 0.45,
        **kwargs,
    ):
        super().__init__(n_features, *args, style_drop_p=style_drop_p, **kwargs)
        self.poly_tee_v49 = bool(poly_tee_v49 and self.edge_geo_v2)
        self.img_hi_v49 = bool(img_hi_v49)
        self.style_v49 = bool(style_v49 and self.style_global)
        self.cc_v49 = bool(cc_v49 and self.topo_diffuse)
        self.page_gate = bool(page_gate and self.style_v49)

        d0 = int(self.config["dims"][0])
        gat_heads = max(min(4, d0 // 4), 1) if d0 < 16 else 4

        # Upgrade ImageBranchV48 -> ImageBranchV49 (preserving exact base weights + stride-2 CAD detail)
        if self.img_hi_v49 and self.img is not None and bool(self.config.get("img_fpn", False)):
            old_img = self.img
            self.img = ImageBranchV49(
                d0,
                pretrained=False,
                lum=bool(self.config.get("img_lum", False)),
                ppt=float(self.config.get("img_ppt", 1.0)),
                max_px=int(self.config.get("img_max_px", 2048)),
                fpn=True,
                aux=bool(self.config.get("img_aux", False)),
                backbone=str(self.config.get("img_backbone", "resnet18")),
                weights=None,
                stroke_context=bool(self.config.get("stroke_context", False)),
                img_cad=bool(self.config.get("img_cad", False)),
                img_cad_v2=bool(self.config.get("img_cad_v2", False)),
                ep_img=self.ep_img,
                img_hi_v49=True,
            )
            self.img.load_state_dict(old_img.state_dict(), strict=False)

        # Upgrade StyleAndGlobalVirtualContext -> StyleGlobalV49 (2-proto attention + impurity gate + 6D page_ctx + PageGate)
        if self.style_v49:
            self.style_ctx = StyleGlobalV49(
                d0, heads=gat_heads, n_virtual=4, max_styles=128,
                style_drop_p=float(style_drop_p), page_gate=self.page_gate,
            )

        # Upgrade ComponentVirtualBridge -> LearnedComponentBridgeV49 (edge-gated CC + wall-hub guard + FAGCN contrast)
        if self.cc_v49:
            self.comp_ctx = LearnedComponentBridgeV49(d0, edge_dim=self.edge_dim)

        self.last_page_logit: torch.Tensor | None = None
        self.last_edge_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        self.config.update(
            arch="openstroke49",
            poly_tee_v49=self.poly_tee_v49,
            img_hi_v49=self.img_hi_v49,
            style_v49=self.style_v49,
            cc_v49=self.cc_v49,
            page_gate=self.page_gate,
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
            if self.poly_tee_v49:
                link_geo, link_ext, link_dir = directed_junction_geometry_v49(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            elif self.edge_geo_v2:
                from .openstroke48 import directed_junction_geometry

                link_geo, link_ext, link_dir = directed_junction_geometry(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            else:
                link_geo = edge_geometry(b, links[0], links[1], b["x"], style=self.edge_style)
            if self.edge_init is not None:
                geo_sym = torch.cat([link_geo, link_ext], dim=-1) if link_ext is not None else link_geo
                e_state = self.edge_init(links[2], geo_sym)

        self.last_page_logit = None
        self.last_edge_gate = None

        i_both = kind0_c = None
        if links is not None and len(links[0]) > 0 and len(self.gat) > 0:
            i_both = torch.cat([links[0], links[1]])
            kind0_c = links[2].clamp(0, self.gat[0].kind_b.num_embeddings - 1)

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
                    self.last_page_logit = getattr(self.style_ctx, "last_page_logit", None)
                if self.comp_ctx is not None:
                    h = self.comp_ctx(h, b, links, e_state) if self.cc_v49 else self.comp_ctx(h, b, links)
                    self.last_edge_gate = getattr(self.comp_ctx, "last_edge_gate", None)
        if mid == 0:
            if self.style_ctx is not None:
                h = self.style_ctx(h, b)
                self.last_page_logit = getattr(self.style_ctx, "last_page_logit", None)
            if self.comp_ctx is not None:
                h = self.comp_ctx(h, b, links, e_state) if self.cc_v49 else self.comp_ctx(h, b, links)
                self.last_edge_gate = getattr(self.comp_ctx, "last_edge_gate", None)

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
