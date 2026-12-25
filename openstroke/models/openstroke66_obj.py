"""OpenStroke66-Poly: Representation-Invariant, Scale-Generalizing 2D HVAC/Polygon Network (`openstroke66-poly`, docs/OPENSTROKE66.md, H204 / F361).

Evidence-driven evolution of ``OpenStroke62-Poly`` / ``OpenStroke63-Poly`` (`E180` HVAC deploy, `E183`), directly
resolving all 5 causally proven OOD generalization failures discovered on real unseen US Revit / AutoCAD MEP drawings
(`HVAC_legend_10_trang_tong_quan.pdf` P06-P15):

  1. **Zero CAD-Packing Shortcut (`drop_cad_packing=True`, 0 extra params)**:
     Causal ablation on P12 proved that merely clamping `x[..., log_nseg] = log1p(1)` with ZERO geometry, image,
     or graph change collapsed `os62-hvac.pt` (`E180`) from `996` duct strokes (`29,572 pt`) down to `2` (`-99.6%`).
     In `e13_v10_verified`, `73.7%` of foreground strokes have `nseg >= 2` (median `4.0`, `0/201` pages with `>80%`
     `nseg == 1`), whereas Revit / exploded-CAD drawings emit `90-99.6%` `nseg == 1` line primitives.
     ``OpenStroke66Poly.forward`` enforces mathematically `0.0` dependence on `log_nseg` and `close_path` across EVERY
     consumer (`ShapeEncoder`, `compute_graph_topo` col 11, `CongruentTemplateContext` `qnseg`, and `Layer1AffinityNet`),
     paired with exact-segment `explode_polylines_window` + un-flanged duct augmentation in `openstroke/data.py`.
  2. **Multi-Scale Symmetric Perpendicular Corridor Context (`CorridorContextV66` in `ImageBranchV66`, +12.1K zero-init params)**:
     Revit `1/4"=1'-0"` drawings (P13, P15) contain long (`400+ pt`) un-flanged straight duct walls whose opposite
     parallel wall sits `21-51 pt` away with NO transverse flange tick and NO `g5c1` graph edge, while
     ``ImageBranchV57`` samples ONLY along the stroke centerline (`stroke_context=False`).
     ``CorridorContextV66`` probes FPN `/4` (`128 -> 12`) + max-pooled `(ink, w_map)` (`14 ch`) at 4 reversal-symmetric
     arc-length stations (`[10%, 37%, 63%, 90%]`) across 5 perpendicular radii `(4, 10, 22, 44, 72) pt` using strictly
     `D_4`- and path-reversal-invariant symmetric/antisymmetric pairs `[center, 0.5*(lhs+rhs), |lhs-rhs|]`.
  3. **Isotropic `D_4`-Invariant 4x4 Spatial Region Gate (`StyleGlobalPolyV66`, +14.9K zero-init params)**:
     Upgrades ``StyleAndGlobalVirtualContext`` (preserving 100% of `E180`/`E183` `style_ctx.*` weights!) with
     ``SpatialRegionGateV65`` (`reg_logit (B, 16)`, `spatial_region_gate_loss_v65`, 0 extra labels) so multi-view sheets
     cleanly isolate 2D HVAC floor plans from legends, title blocks, details, and 3D isometric insets.
  4. **Junction-Topology Aware Stage-3 Object Refiner (`UnifiedObjectRefinerV66`, +1.5K zero-init params over v63)**:
     Upgrades ``UnifiedObjectRefinerV63`` (Stage-1-anchored `bc_s1_proj` + wide `max_pull_cc=2048` pull-in) with
     exact symmetric 12D `_junction_and_pair_v65` (`ep-ep` vs `T-junction` vs `X-crossing`, local endpoint tangent,
     width-step, length-ratio) injected before leave-edge-out incident-edge aggregation.
  5. **Lossless Coincident Duplicate Collapsing (`dedup_coincident=True` in `config`) + Stipple/White Guard (`geometry.py`)**:
     Revit 3D->2D exports duplicate duct walls `2x` at identical coordinates (`-84.6%` causal recall drop on P12) and
     emit massive white/stipple compound paths (`217K` tokens on P06). Inference deduplicates exact-coincident strokes
     before graph/CNN and scatters predictions losslessly back to every original canonical stroke (`len(prob) == len(canon)`).

Total new parameters over ``OpenStroke62-Poly`` (`17,578,849`): **+28.6K (+0.16%, `~17.61M` total)**, strictly `D_4`-,
path-reversal-, `(i<->j)`-, `0`-PDF-layer-, and `0`-`log_nseg`/`close_path`-invariant, with bit-exact Step-0 warm-start
parity (`max|dz| < 1e-5`, `max|de| < 1e-5` when `drop_cad_packing=False`) from `E180` (`openstroke62-poly`) & `E183`
(`openstroke63-poly`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .image_branch import FPN_DIM, _proj_map, _sample_ep, _sample_mean, render, render_multi
from .lean import light_recompute, norm_first
from .openstroke2 import compute_graph_topo, flat_links, topo_mode_of
from .openstroke48 import StyleAndGlobalVirtualContext, _init_weights, _zero_linear
from .openstroke51 import _FRAC_C_I, exact_endpoints_from_pts, shiloach_vishkin_cc
from .openstroke57 import ImageBranchV57
from .openstroke60_poly import (
    OPENSTROKE60_POLY_ARCH,
    OS60_POLY_NEW_PARAM_PREFIXES,
    OS60_POLY_OPTIONAL_PREFIXES,
    OpenStroke60Poly,
)
from .openstroke61_obj import _sample_gap_image, _symmetric_edge_geo_v61
from .openstroke63_obj import (
    UnifiedObjectRefinerV63,
    gpu_same_style_dash_links,
    object_centric_loss_v63,
)
from .openstroke64_obj import _build_full_polylines_v64, _closest_endpoints_v64
from .openstroke65_obj import (
    SpatialRegionGateV65,
    _junction_and_pair_v65,
    spatial_region_gate_loss_v65,
)

_LOG_NSEG_I = FEATURE_NAMES.index("log_nseg")
_CLOSE_PATH_I = FEATURE_NAMES.index("close_path")

#: Unified object-centric loss weight in Trainer for OpenStroke66-Poly.
OBJ_V66_LOSS_W = 0.50
#: Auxiliary 4x4 isotropic spatial region gate loss weight (0 extra labels).
REG_V66_LOSS_W = 0.15

#: Architecture switches for OpenStroke66-Poly in ``openstroke.models.ARCHS``.
OPENSTROKE66_POLY_ARCH = {
    **OPENSTROKE60_POLY_ARCH,
    "obj_v66": True,
    "corridor_v66": True,
    "drop_cad_packing": True,
    "dedup_coincident": True,
    "edge_head": False,
    "edge_pairs": False,
    "group_head": False,
    "obj_complete": False,
}

#: Optional state-dict prefixes for seamless warm-start from v48-v63 checkpoints via ``load_weights(..., new_heads=True)``.
OS66_OPTIONAL_PREFIXES = (
    *OS60_POLY_OPTIONAL_PREFIXES,
    "img.corridor_v66.",
    "style_ctx.reg_gate.",
    "obj_refiner_v66.",
)

#: Newly initialized parameter prefixes receiving ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS66_NEW_PARAM_PREFIXES = (
    *OS60_POLY_NEW_PARAM_PREFIXES,
    "img.corridor_v66.",
    "style_ctx.reg_gate.",
    "obj_refiner_v66.",
)


# ---------------------------------------------------------------------------
# 1. Multi-Scale Symmetric Perpendicular Corridor Context (`CorridorContextV66` + `ImageBranchV66`)
# ---------------------------------------------------------------------------


class CorridorContextV66(nn.Module):
    """Strictly `D_4`- and path-reversal-invariant multi-scale perpendicular corridor prober (~12.1K zero-init params).

    Samples FPN `/4` (`128 -> 12`) concatenated with max-pooled `(ink, w_map)` (`14 ch`) at 4 mirror-symmetric
    arc-length positions (`[10%, 37%, 63%, 90%]` for `P=16`) across 5 scale-matched perpendicular bands covering
    every continuous duct width from `2 pt` to `74 pt` with ZERO blind gaps:
      - `r = 0, ±4 pt` on sharp `/4` (`1x1`: `[2, 6] pt`),
      - `r = ±10, ±22 pt` on `3x3` pooled `/4` (`±6 pt`: `[4, 16]` & `[16, 28] pt`),
      - `r = ±38 pt` on `5x5` pooled `/4` (`±10 pt`: `[28, 48] pt` — catches `1/4"=1'-0"` 36 pt ducts dead-on),
      - `r = ±60 pt` on `7x7` pooled `/4` (`±14 pt`: `[46, 74] pt` — catches wide trunk ducts).
    Combines opposite normal sides via `[center, 0.5*(lhs+rhs), |lhs-rhs|]`, so:
      - Path reversal & reflections swap `lhs <-> rhs`, leaving both `0.5*(lhs+rhs)` and `|lhs-rhs|` bit-exact invariant.
      - Single straight un-flanged duct walls get a crisp 1-sided parallel-wall signature (`|lhs - rhs|` high at the
        exact corridor width), distinct from isolated architectural lines (both sides empty) and grids (both sides full).
    """

    RADII: tuple[float, ...] = (4.0, 10.0, 22.0, 38.0, 60.0)

    def __init__(self, dim: int, map_ch: int = 12, hidden: int = 32, chunk: int = 4096):
        super().__init__()
        self.dim = int(dim)
        self.map_ch = int(map_ch)
        self.hidden = int(hidden)
        self.chunk = int(chunk)
        self.feat_ch = self.map_ch + 2  # projected FPN /4 + max-pooled (ink, w_map)

        offs = [0.0]
        for r in self.RADII:
            offs.extend([float(r), -float(r)])
        self.register_buffer("offsets", torch.tensor(offs, dtype=torch.float32), persistent=False)  # (11,)
        self.register_buffer("near_end", torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float32), persistent=False)

        self.map_proj = nn.Conv2d(FPN_DIM, self.map_ch, kernel_size=1)
        in_dim = self.feat_ch * (1 + 2 * len(self.RADII)) + 2  # 14 * 11 + 2 = 156
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
        )
        self.out = nn.Linear(2 * self.hidden, self.dim)

        self.apply(_init_weights)
        _zero_linear(self.out)

    def _station_indices(self, P: int) -> tuple[int, int, int, int]:
        m_seg = max(P - 1, 1)
        k0 = min(1, max(0, (m_seg - 1) // 2))
        k1 = min(m_seg // 3, max(0, (m_seg - 1) // 2))
        return (k0, k1, m_seg - 1 - k1, m_seg - 1 - k0)

    def _probe_chunk(
        self,
        feat_levels: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        xy_c: torch.Tensor,
        pts_c: torch.Tensor,
        scale: torch.Tensor,
        S: int,
        k_idx: tuple[int, int, int, int],
    ) -> torch.Tensor:
        B, M, P, _ = pts_c.shape
        feat0, feat1, feat2, feat3 = feat_levels
        dev = feat0.device
        with torch.no_grad():
            abs_c = (xy_c[:, :, None, :] + pts_c).float()  # (B, M, P, 2)
            seg_len = (abs_c[:, :, 1:, :] - abs_c[:, :, :-1, :]).norm(dim=-1).sum(dim=-1)  # (B, M)
            log_l = (torch.log1p(seg_len) / 6.0)[:, :, None, None].expand(B, M, 4, 1)

            idx_a = torch.tensor(k_idx, device=dev, dtype=torch.long)
            pa = abs_c.index_select(2, idx_a)      # (B, M, 4, 2)
            pb = abs_c.index_select(2, idx_a + 1)  # (B, M, 4, 2)
            ctr = 0.5 * (pa + pb)                  # (B, M, 4, 2)

            d_loc = pb - pa
            len_loc = d_loc.norm(dim=-1, keepdim=True)
            ch = (abs_c[:, :, -1, :] - abs_c[:, :, 0, :])[:, :, None, :].expand(B, M, 4, 2)
            len_ch = ch.norm(dim=-1, keepdim=True)
            use_loc = len_loc > 1e-5
            use_ch = (~use_loc) & (len_ch > 1e-5)
            # Degenerate zero-length dots keep zero normal -> bit-exact D_4 invariance even on 0-length dots
            t_vec = torch.where(
                use_loc,
                d_loc / len_loc.clamp(min=1e-6),
                torch.where(use_ch, ch / len_ch.clamp(min=1e-6), torch.zeros_like(d_loc)),
            )
            n_vec = torch.stack([-t_vec[..., 1], t_vec[..., 0]], dim=-1)  # (B, M, 4, 2)

            offs = self.offsets.to(device=dev, dtype=torch.float32).view(1, 1, 1, -1, 1)  # (1, 1, 1, 11, 1)
            pts_samp = ctr[:, :, :, None, :] + offs * n_vec[:, :, :, None, :]             # (B, M, 4, 11, 2)
            inv_half = (scale.float() / (float(S) * 0.5))[:, None, None, None, None]
            g_all = pts_samp * inv_half                                                   # (B, M, 4, 11, 2)

        def _samp(fmap: torch.Tensor, sl: slice) -> torch.Tensor:
            g_s = g_all[:, :, :, sl, :]
            k_s = g_s.shape[3]
            y = F.grid_sample(
                fmap, g_s.reshape(B, M, 4 * k_s, 2), mode="bilinear", padding_mode="zeros", align_corners=False
            )
            return y.permute(0, 2, 3, 1).reshape(B, M, 4, k_s, self.feat_ch)

        # Scale-matched band sampling (0 blind gaps from 2 pt to 74 pt; strictly D_4-equivariant!)
        s0 = _samp(feat0, slice(0, 3))   # 0, +4, -4
        s1 = _samp(feat1, slice(3, 7))   # +10, -10, +22, -22
        s2 = _samp(feat2, slice(7, 9))   # +38, -38
        s3 = _samp(feat3, slice(9, 11))  # +60, -60
        samp = torch.cat([s0, s1, s2, s3], dim=3)  # (B, M, 4, 11, 14)

        f_ctr = samp[:, :, :, 0, :]       # (B, M, 4, 14)
        f_pos = samp[:, :, :, 1::2, :]    # (B, M, 4, 5, 14)
        f_neg = samp[:, :, :, 2::2, :]    # (B, M, 4, 5, 14)
        f_sym = (0.5 * (f_pos + f_neg)).reshape(B, M, 4, len(self.RADII) * self.feat_ch)
        f_asym = (f_pos - f_neg).abs().reshape(B, M, 4, len(self.RADII) * self.feat_ch)
        near = self.near_end.to(device=dev, dtype=torch.float32).view(1, 1, 4, 1).expand(B, M, 4, 1)

        feat = torch.cat([f_ctr, f_sym, f_asym, near, log_l], dim=-1)
        h_pos = self.mlp(feat.to(self.mlp[0].weight.dtype))  # (B, M, 4, hidden)
        h_pool = torch.cat([h_pos.mean(dim=2), h_pos.amax(dim=2)], dim=-1)  # (B, M, 2*hidden)
        return self.out(h_pool)

    def forward(
        self,
        p: torch.Tensor,
        ink: torch.Tensor,
        w_map: torch.Tensor | None,
        xy0: torch.Tensor,
        pts: torch.Tensor,
        mask: torch.Tensor,
        scale: torch.Tensor,
        S: int,
    ) -> torch.Tensor:
        B, N, P, _ = pts.shape
        if N == 0 or P < 2:
            return xy0.new_zeros((B, N, self.dim))

        H4, W4 = int(p.shape[-2]), int(p.shape[-1])
        pm0 = self.map_proj(p.to(self.map_proj.weight.dtype)).float()  # (B, map_ch, H4, W4)
        k = max(1, S // max(H4, 1))
        if S == k * H4 and S == k * W4:
            ink4 = F.max_pool2d(ink.float(), k)
            w4 = F.max_pool2d(w_map.float(), k) if w_map is not None else torch.zeros_like(ink4)
        else:
            ink4 = F.adaptive_max_pool2d(ink.float(), (H4, W4))
            w4 = F.adaptive_max_pool2d(w_map.float(), (H4, W4)) if w_map is not None else torch.zeros_like(ink4)
        iw0 = torch.cat([ink4, w4], dim=1)  # (B, 2, H4, W4)

        # Iterative D_4-equivariant pyramid bands: avg_pool on FPN features + max_pool on thin CAD (ink, w_map)
        pm1 = F.avg_pool2d(pm0, kernel_size=3, stride=1, padding=1)
        pm2 = F.avg_pool2d(pm1, kernel_size=3, stride=1, padding=1)
        pm3 = F.avg_pool2d(pm2, kernel_size=3, stride=1, padding=1)
        iw1 = F.max_pool2d(iw0, kernel_size=3, stride=1, padding=1)
        iw2 = F.max_pool2d(iw1, kernel_size=3, stride=1, padding=1)
        iw3 = F.max_pool2d(iw2, kernel_size=3, stride=1, padding=1)
        feat_levels = (
            torch.cat([pm0, iw0], dim=1),
            torch.cat([pm1, iw1], dim=1),
            torch.cat([pm2, iw2], dim=1),
            torch.cat([pm3, iw3], dim=1),
        )

        k_idx = self._station_indices(P)
        if N <= self.chunk:
            out = light_recompute(self, self._probe_chunk, feat_levels, xy0, pts, scale, S, k_idx)
        else:
            parts = [
                light_recompute(self, self._probe_chunk, feat_levels, xy0[:, s0:s0 + self.chunk], pts[:, s0:s0 + self.chunk],
                                scale, S, k_idx)
                for s0 in range(0, N, self.chunk)
            ]
            out = torch.cat(parts, dim=1)
        return out * mask[..., None].to(out.dtype)


class ImageBranchV66(ImageBranchV57):
    """Subclass of ``ImageBranchV57`` adding zero-init ``CorridorContextV66`` (100% state_dict parity with v57-v63)."""

    def __init__(self, dim: int, *args, corridor_v66: bool = True, **kwargs):
        super().__init__(dim, *args, **kwargs)
        self.use_corridor_v66 = bool(corridor_v66 and self.img_hi_v57 and self.use_fpn)
        self.corridor_v66 = CorridorContextV66(dim) if self.use_corridor_v66 else None

    def forward(self, b: dict) -> torch.Tensor:
        if not self.use_corridor_v66 or self.corridor_v66 is None:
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
        if getattr(self, "keep_fpn_map", False):
            self.last_fpn_info = (p.detach().float().clamp(-6.0e4, 6.0e4).to(torch.float16), scale, S)   # no fp16 overflow
        # every reader of the /4 map takes its own 1x1 projection: one NHWC copy and one matrix product for all of them
        want = {}
        if proj_first and self.proj_fpn.out_features < p.shape[1]:
            want["fpn"] = self.proj_fpn.weight
        if self.ep_img and grid.shape[2] >= 2 and grid.shape[1] > 0:
            want["ep"] = self.proj_ep_map.weight
        if grid.shape[2] >= 2 and grid.shape[1] > 0 and self.exact_ep_v51 and self.proj_true_ep_map is not None:
            want["true_ep"] = self.proj_true_ep_map.weight
        maps_p = {}
        if want:
            maps_p = dict(zip(want, _proj_map(p, torch.cat(list(want.values()))).split([len(w) for w in want.values()], dim=1)))
        if "fpn" in maps_p:
            pp = maps_p["fpn"]
            out = out + _sample_mean(pp.float(), grid) + self.proj_fpn.bias.float()
        else:
            gp = _sample_mean(p.float(), grid)
            out = out + self.proj_fpn(gp)

        n_tok = grid.shape[1]
        if self.ep_img and grid.shape[2] >= 2 and n_tok > 0:
            ep_map = maps_p["ep"].float()
            g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)
            f0, f1_ep = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1_ep), (f0 - f1_ep).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        g_tep = None
        if grid.shape[2] >= 2 and n_tok > 0:
            ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
            abs_ep = torch.stack([ep0_t, ep1_t], dim=2)
            g_tep = (abs_ep * (scale / (S / 2))[:, None, None, None]).clamp(-1, 1)
            if self.exact_ep_v51 and self.proj_true_ep_map is not None:
                tep_map = maps_p["true_ep"].float()
                tf0, tf1 = _sample_ep(tep_map, g_tep)
                tep_feat = torch.cat([0.5 * (tf0 + tf1), (tf0 - tf1).abs()], dim=-1)
                out = out + self.proj_true_ep_out(tep_feat.to(self.proj_true_ep_out.weight.dtype)).to(out.dtype)

        if self.cad_hi is not None and n_tok > 0:
            if self.cad_stem is not None and self.img_cad_v2:
                hi_in = torch.cat([ink, w_map, f_map, c_map], dim=1)
            elif self.cad_stem is not None:
                hi_in = torch.cat([ink, w_map, f_map], dim=1)
            else:
                hi_in = ink
            hi_in = hi_in.to(next(self.cad_hi.parameters()).dtype)
            if use_cl:
                hi_in = hi_in.contiguous(memory_format=torch.channels_last)
            hi_map = self.cad_hi(hi_in).float()
            if getattr(self, "keep_hi_map", False):
                self.last_hi_info = (hi_map.detach().to(torch.float16), scale, S)
            hi_mean = _sample_mean(hi_map, grid)
            out = out + self.proj_hi_out(hi_mean.to(self.proj_hi_out.weight.dtype)).to(out.dtype)
            if g_tep is not None:
                hf0, hf1 = _sample_ep(hi_map, g_tep)
                hi_ep_feat = torch.cat([0.5 * (hf0 + hf1), (hf0 - hf1).abs()], dim=-1)
                out = out + self.proj_hi_ep(hi_ep_feat.to(self.proj_hi_ep.weight.dtype)).to(out.dtype)

        if self.stroke_context is not None:
            out = out + self.stroke_context(p, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)

        # OpenStroke66: Multi-Scale Symmetric Perpendicular Corridor Context (zero-init residual)
        if n_tok > 0:
            out = out + self.corridor_v66(p, ink, w_map, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)

        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]

    @torch.no_grad()
    def extract_feature_maps(
        self,
        xy0: torch.Tensor,
        pts: torch.Tensor,
        x_feat: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, int] | None, tuple[torch.Tensor, torch.Tensor, int] | None]:
        """Fast full-page raster + ResNet18/FPN + stride-2 ``cad_hi`` feature extraction for Stage-2 ``SymRoI5x5``.

        Runs directly on any page size ``N`` (even 300K+ shapes) in a single ``<= 2048x2048`` pass (~25 ms GPU),
        giving exact ``(hi_info, fpn_info)`` with 0.0 px drift and no 65K window boundary cuts.
        """
        if not self.use_fpn:
            return None, None
        drawn = mask > 0
        xf = x_feat.float()
        dark = None
        if self.lum:
            rgb = torch.where(xf[..., HAS_STROKE:HAS_STROKE + 1] > 0.5, xf[..., STROKE], xf[..., FILL])
            dark = (1.0 - (rgb * self.lum_w).sum(-1)).clamp(0.05, 1.0)
        abs_pts = (xy0[:, :, None, :] + pts).float()
        c_map = None
        if self.cad_stem is not None:
            w_val = (xf[..., LOG_WIDTH] / 3.0).clamp(0.0, 1.0) * (xf[..., HAS_STROKE] > 0.5).float()
            f_val = xf[..., HAS_FILL]
            chans = [(dark, False), (w_val, False), (f_val, True)]
            if self.img_cad_v2:
                c_val = (xf[..., _FRAC_C_I] > 0.05).float()
                chans.append((c_val, True))
            maps, scale, S = render_multi(xy0, pts, drawn, chans, self.ppt, self.max_px, abs_pts=abs_pts)
            ink, w_map, f_map = maps[0], maps[1], maps[2]
            c_map = maps[3] if self.img_cad_v2 else None
        else:
            ink, scale, S = render(xy0, pts, drawn, self.ppt, self.max_px, ink=dark, abs_pts=abs_pts)
            w_map = f_map = None

        w_dt = next(self.parameters()).dtype
        img_x = (1.0 - ink).expand(-1, 3, -1, -1).to(w_dt)
        f4 = None
        if self.backbone_name == "hgnetv2_b5":
            f1, f2, f3, f4 = self.hg(img_x)
        else:
            img_x = (img_x - self.mean.to(w_dt)) / self.std.to(w_dt)
            f1 = self.stem(img_x)
            f2 = self.layer2(f1)
            f3 = self.layer3(f2)

        p = self.lat[3](f4 if f4 is not None else self.layer4(f3))
        for lat, f in zip(self.lat[2::-1], (f3, f2, f1)):
            p = lat(f) + F.interpolate(p, size=f.shape[-2:], mode="nearest")
        p = self.smooth(p)
        if self.cad_stem is not None:
            cad_in = torch.cat([w_map, f_map, c_map], dim=1) if self.img_cad_v2 else torch.cat([w_map, f_map], dim=1)
            p = p + self.cad_stem(cad_in.to(p.dtype), p.shape[-2:])
        fpn_info = (p.detach().float().clamp(-6.0e4, 6.0e4).to(torch.float16), scale, S)   # no fp16 overflow

        hi_info = None
        if self.cad_hi is not None:
            if self.cad_stem is not None and self.img_cad_v2:
                hi_in = torch.cat([ink, w_map, f_map, c_map], dim=1)
            elif self.cad_stem is not None:
                hi_in = torch.cat([ink, w_map, f_map], dim=1)
            else:
                hi_in = ink
            hi_in = hi_in.to(next(self.cad_hi.parameters()).dtype)
            hi_map = self.cad_hi(hi_in).float()
            hi_info = (hi_map.detach().to(torch.float16), scale, S)
        return hi_info, fpn_info


# ---------------------------------------------------------------------------
# 2. StyleGlobalPolyV66 (`StyleAndGlobalVirtualContext` + `SpatialRegionGateV65`)
# ---------------------------------------------------------------------------


class StyleGlobalPolyV66(StyleAndGlobalVirtualContext):
    """``StyleAndGlobalVirtualContext`` + zero-init ``SpatialRegionGateV65`` (100% weight parity with v48/v60/v62/v63-poly)."""

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_virtual: int = 4,
        max_styles: int = 128,
        style_drop_p: float = 0.30,
        reg_drop_p: float = 0.20,
    ):
        super().__init__(
            dim=dim,
            heads=heads,
            n_virtual=n_virtual,
            max_styles=max_styles,
            style_drop_p=style_drop_p,
        )
        self.reg_gate = SpatialRegionGateV65(dim=dim, reg_dim=32, heads=heads, drop_p=reg_drop_p)
        self.last_reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        h = super().forward(h, b)
        h = self.reg_gate(h, b)
        self.last_reg_state = self.reg_gate.last_reg_state
        return h


# ---------------------------------------------------------------------------
# 3. UnifiedObjectRefinerV66 (`UnifiedObjectRefinerV63` + zero-init 12D `junc_enc`)
# ---------------------------------------------------------------------------


class UnifiedObjectRefinerV66(UnifiedObjectRefinerV63):
    """OpenStroke66-Poly Stage-3 refiner (+1.5K zero-init params over v63; bit-exact Step-0 parity from E180/E183).

    Preserves 100% of ``UnifiedObjectRefinerV63`` (Stage-1-anchored `bc_s1_proj`, wide `max_pull_cc=2048` pull-in,
    symmetric edge encoding, leave-edge-out incident-edge aggregation, cluster scoring, and broadcast) and injects
    exact symmetric 12D ``_junction_and_pair_v65`` (`ep-ep` / `T-junction` / `X-crossing`, local endpoint tangent,
    width-step, length-ratio) via a zero-init residual ``junc_enc`` right before incident-edge aggregation.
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
        dash_bridge: bool = False,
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
        )
        ec = int(edge_ctx_dim)
        self.junc_enc = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, ec),
            nn.GELU(),
            nn.Linear(ec, ec),
        )
        self.junc_enc.apply(_init_weights)
        _zero_linear(self.junc_enc[-1])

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
                        n_extra = int(ba.numel())
                        gi = torch.cat([gi, ba], dim=0)
                        gj = torch.cat([gj, bb], dim=0)
                        gk = torch.cat([gk, torch.full((n_extra,), 2, device=dev, dtype=gk.dtype)], dim=0)

        # Stage 1: Symmetric trunk-aware edge encoding + exact 12D junction/crossing cues + leave-edge-out aggregation
        if gi.numel() > 0:
            geo10, mid_ij, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
            b_idx = torch.div(gi, max(N, 1), rounding_mode="floor")
            gap_raw = _sample_gap_image(hi_info, mid_ij, b_idx, self.hi_dim)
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

            # OpenStroke66: exact 12D symmetric junction/crossing/tangent/pair residual (zero-init!)
            with torch.no_grad():
                ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
                ep0 = ep0.reshape(BN, 2)
                ep1 = ep1.reshape(BN, 2)
                poly, _, _, _, _ = _build_full_polylines_v64(b, ep0, ep1)
                qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0, ep1, gi, gj)
                junc_pair12, _ = _junction_and_pair_v65(
                    b, ep0, ep1, poly, qa, qb, gap, w_i0, w_i1, w_j0, w_j1, gi, gj
                )
            e_hid = e_hid + norm_first(self.junc_enc, junc_pair12.to(w_dt)).float()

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

        # Stage 2: Stage-1-anchored candidate entry + wide multi-hop same_l1 CC pull-in (max_pull_cc = 2048)
        p_s = torch.sigmoid(b_s.detach()) * mf
        p_s1 = torch.sigmoid(b_s1.detach()) * mf
        p_seed = torch.maximum(p_s, p_s1)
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

        # Stage 3 & 4: Score candidate objects & broadcast cleanly onto clean logits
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
            "n_bridged": n_extra,
        }
        return z_final, obj_state


# ---------------------------------------------------------------------------
# 4. Full OpenStroke66Poly Model
# ---------------------------------------------------------------------------


class OpenStroke66Poly(OpenStroke60Poly):
    """OpenStroke66-Poly: Representation- & Scale-Generalizing 2D HVAC/Polygon Network (+28.6K zero-init params over v62-poly)."""

    def __init__(
        self,
        n_features: int,
        *args,
        obj_v66: bool = True,
        corridor_v66: bool = True,
        drop_cad_packing: bool = True,
        dedup_coincident: bool = True,
        reg_drop_p: float = 0.20,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.obj_v66 = bool(obj_v66)
        self.corridor_v66 = bool(corridor_v66)
        self.drop_cad_packing = bool(drop_cad_packing)
        self.dedup_coincident = bool(dedup_coincident)
        self.reg_drop_p = float(reg_drop_p)
        self.last_obj_v66: dict | None = None
        self.last_reg_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        dim0 = int(self.config["dims"][0])
        edim = int(self.config.get("edge_dim", 32))

        # 1. Upgrade ImageBranchV57 -> ImageBranchV66 (+ zero-init CorridorContextV66) preserving 100% of weights!
        if self.corridor_v66 and isinstance(self.img, ImageBranchV57) and not isinstance(self.img, ImageBranchV66):
            old_img = self.img
            new_img = ImageBranchV66(
                dim0,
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
                exact_ep_v51=self.exact_ep_v51,
                img_hi_v57=self.img_hi_v57,
                corridor_v66=True,
            )
            new_img.load_state_dict(old_img.state_dict(), strict=False)
            self.img = new_img

        # 2. Upgrade StyleAndGlobalVirtualContext -> StyleGlobalPolyV66 (+ zero-init SpatialRegionGateV65)
        if (
            self.obj_v66
            and isinstance(self.style_ctx, StyleAndGlobalVirtualContext)
            and not isinstance(self.style_ctx, StyleGlobalPolyV66)
        ):
            old_sc = self.style_ctx
            gat_heads = max(1, dim0 // int(self.config.get("head_dim", 16)))
            new_sc = StyleGlobalPolyV66(
                dim=old_sc.dim,
                heads=gat_heads,
                n_virtual=old_sc.n_virtual,
                max_styles=old_sc.max_styles,
                style_drop_p=old_sc.style_drop_p,
                reg_drop_p=self.reg_drop_p,
            )
            new_sc.load_state_dict(old_sc.state_dict(), strict=False)
            self.style_ctx = new_sc

        # 3. Stage-3 UnifiedObjectRefinerV66 (+ exact 12D junction/crossing residual)
        if self.obj_v66:
            self.obj_refiner_v66 = UnifiedObjectRefinerV66(
                dim=dim0,
                e_state_dim=edim,
                max_pull_cc=2048,
                stroke_classes=self.stroke_classes,
                dash_bridge=False,
            )
            if self.img is not None:
                self.img.keep_hi_map = True
        else:
            self.obj_refiner_v66 = None

        self.config.update(
            arch="openstroke66-poly",
            obj_v66=self.obj_v66,
            corridor_v66=self.corridor_v66,
            drop_cad_packing=self.drop_cad_packing,
            dedup_coincident=self.dedup_coincident,
            reg_drop_p=self.reg_drop_p,
        )

    def forward(self, b: dict) -> torch.Tensor:
        if self.drop_cad_packing and "x" in b:
            x_clean = b["x"].clone()
            x_clean[..., _LOG_NSEG_I] = self.feat_mean[_LOG_NSEG_I].to(device=x_clean.device, dtype=x_clean.dtype)
            x_clean[..., _CLOSE_PATH_I] = self.feat_mean[_CLOSE_PATH_I].to(device=x_clean.device, dtype=x_clean.dtype)
            b_use = {**b, "x": x_clean}
            if self.topo_mlp is not None:
                t_feat = b.get("topo_feat")
                if t_feat is None:
                    t_feat = compute_graph_topo(b_use, topo_mode_of(self))
                if t_feat.shape[-1] == 18:
                    t_feat = t_feat.clone()
                    t_feat[..., 11] = 0.0
                b_use["topo_feat"] = t_feat
            return super().forward(b_use)
        return super().forward(b)

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        self.last_reg_state = getattr(self.style_ctx, "last_reg_state", None) if self.style_ctx is not None else None
        if not self.obj_v66 or self.obj_refiner_v66 is None:
            self.last_obj_v66 = None
            return logit
        hi_info = getattr(self.img, "last_hi_info", None) if self.img is not None else None
        if self.img is not None:
            self.img.last_hi_info = None
        v62_ctx = getattr(self, "_v62_ctx", None)
        links_use = r_links if r_links is not None else flat_links(b)
        z_out, state = self.obj_refiner_v66(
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
        self.last_obj_v66 = state
        self.last_edge = (state["edge_logit"], state["gi"], state["gj"]) if (state and state["gi"].numel() > 0) else None
        return z_out


__all__ = [
    "OBJ_V66_LOSS_W",
    "REG_V66_LOSS_W",
    "OPENSTROKE66_POLY_ARCH",
    "OS66_OPTIONAL_PREFIXES",
    "OS66_NEW_PARAM_PREFIXES",
    "CorridorContextV66",
    "ImageBranchV66",
    "StyleGlobalPolyV66",
    "UnifiedObjectRefinerV66",
    "OpenStroke66Poly",
    "object_centric_loss_v63",
    "spatial_region_gate_loss_v65",
]
