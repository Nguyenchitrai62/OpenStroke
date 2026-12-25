"""OpenStroke57: Unblocked trunk gradient + Stride-2 CAD detail at true endpoints + Closed-shape contact unlock + Congruent CAD Template Context (F301 / H192).

Research card: ``docs/OPENSTROKE57_POLY.md`` (hypothesis ``H192``, finding ``F301``).

Four verified 0-GPU diagnostic findings on Val13 (1,280 multi-stroke GT objects) and unseen OOD drawings
(``0875-MVAC`` grille boxes ``EAG``, ``PDF da ghep`` parking stripes ``ke vach``):

  1. **Trunk Gradient Severance (F293 / F301)**: ``Layer1BeliefRefiner._apply_belief_masking`` carried
     ``@torch.no_grad()``, detaching ``b_in`` from stage-1 ``z0`` for *all* tokens (even unmasked ones).
     As a result, ``main_loss(logits)`` and ``closure_loss(logits)`` sent zero gradient to the 17.5M trunk
     in v51-v56. ``Layer1BeliefRefinerV57`` computes random masks under ``torch.no_grad()`` but preserves
     gradients through ``b_in = where(masked, fake, b0)`` on all unmasked tokens (zero leak from fake values).
     Preset ``openstroke57`` sets ``closure=0.0`` with ``obj_complete=True`` using calibrated precision-safe
     weights (``0.10`` final + ``0.05`` stage-1 at ``tau=1.0``, guided by E171 ep 1-5 where ``0.25+0.25`` at
     ``tau=0.5`` degraded ``s1_loss`` +29 % and precision to 0.787).
  2. **Stride-2 High-Res CAD Detail at Exact True Endpoints (``ImageBranchV57``)**: 86.2 % of Val13 missed
     partial-object strokes are short (median ``3.8 pt``; open caps ``2.86 pt``, closed flanges ``5.28 pt``)
     — smaller than FPN ``/4`` stride (``~4.7-6.6 pt/cell``) — while ``0875 EAG`` slats are ``6.74 x 0.20 pt``.
     ``ImageBranchV57`` subclasses ``ImageBranchV51`` and adds a lightweight stride-2 stem ``cad_hi`` (``/2`` =
     2x linear / 4x area resolution, ~13.8K params, zero-init ``proj_hi_out`` & ``proj_hi_ep``) sampled along
     each stroke and at its exact recovered true endpoints ``exact_endpoints_from_pts``.
  3. **Closed-Shape Contact Unlock (``directed_junction_geometry_v57``)**: 32.7 % (197 / 603) of Val13 missed
     partial-object strokes are closed shapes, and 88.3 % (174 / 197) have a ``g3 + contact(2.5 pt)`` link
     directly to a picked stroke, yet ``openstroke52`` locked ``closed_ends > 0.5`` out of ``chan_a`` AND set
     ``chan_t = ~chan_a = False`` whenever an open duct touched them — leaving 0 belief messages in any channel.
     ``directed_junction_geometry_v57`` unlocks closed shapes in physical contact (``<= 2.5 pt`` or ``kind & 19``)
     into ``chan_a`` via strictly dihedral- and reversal-invariant mirror half-perimeter slots (``pts[:P//2]`` vs
     ``pts[P//2:]``).
  4. **Congruent CAD Template Cohort Context (``CongruentTemplateContext``)**: In blind user A/B (F300),
     ``E169 @0.5`` lost ``4-18`` (``p=0.004``) on ``0875`` due to louvered ``EAG`` grille boxes. Grouping by
     quantized dihedral- & reversal-invariant ``(live_style, log_len, bmax, bmin, log_nseg, closed, curved)``
     places **100.0 %** of ``0875 EAG`` and **93.8 %** of ``PDF da ghep`` parking-stripe length into pure-BG
     repeated templates (``cnt >= 5, duct_share = 0.0000``, ``0.0000`` duct collision; Val13 FP has ``2.8x``
     higher ``cnt >= 8`` than TRUE). ``CongruentTemplateContext`` (zero-init in ``_after_trunk``, ~22K params)
     broadcasts Leave-One-Out template mean + max + 6D strictly dihedral/SO(2)-invariant spatial spread through a
     role-conditioned gate with ``tpl_drop_p = 0.25`` training dropout.

Total new parameters over ``OpenStroke54/56``: ~35.8K (+0.20 %). Zero dataset rebuild (uses existing
``e13_v7_clean`` and ``g5c1`` cache). Exact Step-0 parity (``max|diff| < 1e-5``) from ``E155`` (``openstroke48``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE
from ..features import FEATURE_NAMES
from .image_branch import (
    FPN_DIM,
    _proj_map,
    _sample_ep,
    _sample_mean,
    render,
    render_multi,
)
from .openstroke2 import flat_links
from .openstroke48 import _init_weights, _zero_linear, live_visual_style_ids
from .openstroke51 import (
    _CLOSED_ENDS_I,
    _FRAC_C_I,
    ImageBranchV51,
    exact_endpoints_from_pts,
    grad_ckpt_on,
    maybe_checkpoint,
)
from .openstroke52 import CONTACT_TOL, SHORT_SHARE, Layer1BeliefRefinerV52, directed_junction_geometry_v52
from .openstroke56 import OPENSTROKE56_ARCH, OpenStroke56

_LOG_LEN_I = FEATURE_NAMES.index("log_len")
_LOG_BW_I = FEATURE_NAMES.index("log_bbox_w")
_LOG_BH_I = FEATURE_NAMES.index("log_bbox_h")
_LOG_NSEG_I = FEATURE_NAMES.index("log_nseg")

#: Calibrated OpenStroke57 object-completeness loss weights (F301b from E171 ep 1-5: 0.25+0.25 @ tau=0.5 over-pushed
#: positive logits and dropped precision to 0.787; 0.10 final + 0.05 stage-1 @ tau=1.0 keeps a 11% ratio vs 1.35 main+s1).
OBJ_COMPLETE_V57_FINAL_W = 0.10
OBJ_COMPLETE_V57_S1_W = 0.05
OBJ_COMPLETE_V57_TAU = 1.0

#: Architecture switches defining OpenStroke57 in ``openstroke.models.ARCHS``.
OPENSTROKE57_ARCH = {
    **OPENSTROKE56_ARCH,
    "grad_belief_v57": True,
    "img_hi_v57": True,
    "closed_contact_v57": True,
    "tpl_ctx_v57": True,
}

#: Optional state-dict prefixes for seamless warm-start / cross-system transfer via ``load_weights(..., new_heads=True)``.
OS57_OPTIONAL_PREFIXES = (
    "img.cad_hi.",
    "img.proj_hi_",
    "tpl_ctx.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS57_NEW_PARAM_PREFIXES = (
    "img.cad_hi.",
    "img.proj_hi_",
    "tpl_ctx.",
)


# ---------------------------------------------------------------------------
# 1. ImageBranchV57: ImageBranchV51 + Stride-2 CAD Detail at Exact True Endpoints
# ---------------------------------------------------------------------------


class ImageBranchV57(ImageBranchV51):
    """Subclass of ``ImageBranchV51`` adding a lightweight stride-2 CAD detail stem ``cad_hi`` (~13.8K params).

    Preserves 100 % of ``ImageBranchV51`` (and ``ImageBranchV48``) parameter names verbatim for exact Step-0
    parity from ``E155`` / ``E166`` / ``E169``. Samples the ``/2`` high-res feature map along every stroke's
    16-pt polyline (``proj_hi_out``) AND at its exact recovered true endpoints ``exact_endpoints_from_pts``
    (``proj_hi_ep``), both zero-initialized and strictly path-reversal invariant.
    """

    def __init__(self, dim: int, *args, img_hi_v57: bool = True, hi_dim: int = 32, **kwargs):
        super().__init__(dim, *args, **kwargs)
        self.img_hi_v57 = bool(img_hi_v57 and self.use_fpn)
        if self.img_hi_v57:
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
        if not self.img_hi_v57:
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

        n_tok = grid.shape[1]
        # Base OpenStroke48 endpoint FPN readout (/4)
        if self.ep_img and grid.shape[2] >= 2 and n_tok > 0:
            ep_map = _proj_map(p, self.proj_ep_map.weight).float()
            g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)
            f0, f1_ep = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1_ep), (f0 - f1_ep).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        # OpenStroke51 exact recovered true-endpoint coordinates + /4 FPN readout
        g_tep = None
        if grid.shape[2] >= 2 and n_tok > 0:
            ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
            abs_ep = torch.stack([ep0_t, ep1_t], dim=2)  # (B, N, 2, 2)
            g_tep = (abs_ep * (scale / (S / 2))[:, None, None, None]).clamp(-1, 1)
            if self.exact_ep_v51 and self.proj_true_ep_map is not None:
                tep_map = _proj_map(p, self.proj_true_ep_map.weight).float()
                tf0, tf1 = _sample_ep(tep_map, g_tep)
                tep_feat = torch.cat([0.5 * (tf0 + tf1), (tf0 - tf1).abs()], dim=-1)
                out = out + self.proj_true_ep_out(tep_feat.to(self.proj_true_ep_out.weight.dtype)).to(out.dtype)

        # OpenStroke57 stride-2 CAD detail readout (/2 = 2x linear resolution) along polyline & exact true endpoints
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
            hi_map = self.cad_hi(hi_in).float()  # (B, hi_dim, S/2, S/2)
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
        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]


# ---------------------------------------------------------------------------
# 2. Congruent CAD Template Cohort Context (0 PDF layers, exact dihedral & reversal invariant)
# ---------------------------------------------------------------------------


@torch.no_grad()
def live_congruent_template_ids(
    x_raw: torch.Tensor,
    length: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_styles: int = 128,
) -> torch.Tensor:
    """Group strokes in each window into exact congruent CAD templates (0 PDF layers, 0 CPU<->GPU syncs).

    Combines post-augment live visual style ``sid`` (from ``live_visual_style_ids``) with quantized
    strictly dihedral- and path-reversal-invariant intrinsic geometry:
    ``(sid[8b], log_len[8b], max(log_bw, log_bh)[8b], min(log_bw, log_bh)[8b], log_nseg[6b], closed[1b], curved[1b])``
    into a 40-bit positive ``int64`` key, then assigns compact per-window template IDs ``tid`` in ``[0, N-1]``.
    """
    B, N = mask.shape
    dev = x_raw.device
    if N == 0:
        return torch.zeros((B, 0), device=dev, dtype=torch.long)
    xf = x_raw.float()
    sid, _ = live_visual_style_ids(x_raw, length, mask, max_styles=max_styles)
    ql = (xf[..., _LOG_LEN_I].clamp(0.0, 12.0) * 20.0).round().to(torch.int64).clamp(0, 255)
    bw = xf[..., _LOG_BW_I].clamp(0.0, 12.0)
    bh = xf[..., _LOG_BH_I].clamp(0.0, 12.0)
    qbmax = (torch.maximum(bw, bh) * 16.0).round().to(torch.int64).clamp(0, 255)
    qbmin = (torch.minimum(bw, bh) * 16.0).round().to(torch.int64).clamp(0, 255)
    qnseg = (xf[..., _LOG_NSEG_I].clamp(0.0, 6.0) * 10.0).round().to(torch.int64).clamp(0, 63)
    cl = (xf[..., _CLOSED_ENDS_I] > 0.5).to(torch.int64)
    cv = (xf[..., _FRAC_C_I] > 0.05).to(torch.int64)
    tkey = (sid << 32) | (ql << 24) | (qbmax << 16) | (qbmin << 8) | (qnseg << 2) | (cl << 1) | cv

    _BIG = 1 << 62
    mb = mask.bool()
    k_masked = torch.where(mb, tkey, tkey.new_full((), _BIG))
    ks, order = torch.sort(k_masked, dim=1)
    valid_s = ks < _BIG
    is_new = torch.zeros_like(valid_s)
    if N > 1:
        is_new[:, 1:] = (ks[:, 1:] != ks[:, :-1]) & valid_s[:, 1:]
    rank = torch.cumsum(is_new.to(torch.int64), dim=1)
    tid = torch.zeros((B, N), device=dev, dtype=torch.long)
    tid.scatter_(1, order, rank)
    return torch.where(mb, tid, torch.zeros_like(tid))


class CongruentTemplateContext(nn.Module):
    """Leave-One-Out Congruent CAD Template Cohort Context (~22K params, zero-init -> exact Step-0 parity).

    For every stroke belonging to a repeated CAD template (``cnt >= 2`` in the window), aggregates the
    Leave-One-Out mean and cohort max of its congruent peers' trunk embeddings plus 6D strictly dihedral-
    and SO(2)-invariant spatial-distribution descriptors (``log_cnt``, ``cnt_share``, ``len_share``,
    ``log_span_max``, ``log_span_min``, ``log_rms_radius``), then broadcasts through a per-stroke gate
    and zero-init residual projection. Unique shapes (``cnt == 1``) receive zero update.
    """

    def __init__(self, dim: int, *, max_styles: int = 128, tpl_drop_p: float = 0.25):
        super().__init__()
        self.dim = int(dim)
        self.max_styles = int(max_styles)
        self.tpl_drop_p = float(tpl_drop_p)
        self.norm_in = nn.LayerNorm(dim)
        self.inp = nn.Linear(dim, dim)
        self.tpl_in = nn.Sequential(nn.Linear(2 * dim + 6, dim), nn.GELU())
        self.gate = nn.Linear(dim + 6, dim)
        self.out = nn.Linear(dim, dim)
        self.apply(_init_weights)
        _zero_linear(self.out)

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        B, N, C = h.shape
        BN = B * N
        if BN == 0:
            return h
        dev = h.device
        mask = b["mask0"].bool()
        m = mask.reshape(BN)
        mf = m.float()

        tid = live_congruent_template_ids(b["x"], b["length"], mask, max_styles=self.max_styles)
        key = (tid + torch.arange(B, device=dev, dtype=torch.long)[:, None] * N).reshape(BN)

        # Template-level count, length, dihedral-invariant span, and SO(2)-invariant RMS radius in float32
        with torch.no_grad():
            cnt = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, key, mf)
            L = b["length"].reshape(BN).float().clamp(min=0.0) * mf
            wsum = torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, key, L)
            win_cnt = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0).expand(B, N).reshape(BN)
            win_len = (b["length"].float().clamp(min=0.0) * mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-3).expand(B, N).reshape(BN)

            xy = b["xy0"].reshape(BN, 2).float()
            xy_hi = torch.full((BN, 2), -1e6, device=dev, dtype=torch.float32).scatter_reduce(
                0, key[:, None].expand(-1, 2), torch.where(m[:, None], xy, xy.new_full((), -1e6)),
                reduce="amax", include_self=True,
            )
            xy_lo = torch.full((BN, 2), 1e6, device=dev, dtype=torch.float32).scatter_reduce(
                0, key[:, None].expand(-1, 2), torch.where(m[:, None], xy, xy.new_full((), 1e6)),
                reduce="amin", include_self=True,
            )
            span_xy = torch.where(cnt[:, None] > 0.5, (xy_hi - xy_lo).clamp(min=0.0), torch.zeros_like(xy_hi))
            span_max = torch.maximum(span_xy[:, 0], span_xy[:, 1])
            span_min = torch.minimum(span_xy[:, 0], span_xy[:, 1])

            c_xy = torch.zeros((BN, 2), device=dev, dtype=torch.float32).index_add_(0, key, xy * mf[:, None]) / cnt.clamp(min=1.0)[:, None]
            r2 = ((xy - c_xy[key]) ** 2).sum(dim=-1) * mf
            rms_r = (torch.zeros(BN, device=dev, dtype=torch.float32).index_add_(0, key, r2) / cnt.clamp(min=1.0)).clamp(min=0.0).sqrt()

            c_k = cnt[key]
            w_k = wsum[key]
            tgeo6 = torch.stack([
                torch.log1p(c_k) / 8.0,
                (c_k / win_cnt).clamp(0.0, 1.0),
                (w_k / win_len).clamp(0.0, 1.0),
                torch.log1p(span_max[key]) / 7.0,
                torch.log1p(span_min[key]) / 7.0,
                torch.log1p(rms_r[key]) / 6.0,
            ], dim=-1)  # (BN, 6)
            c_oth = (c_k - mf).clamp(min=0.0)
            multi = ((c_k >= 1.5) & m)

        hn = self.norm_in(h).reshape(BN, C)
        w_dtype = self.inp.weight.dtype
        v = F.gelu(self.inp(hn.to(w_dtype))).float() * mf[:, None]

        # Leave-One-Out mean + cohort max over congruent template peers
        sum_v = torch.zeros((BN, C), device=dev, dtype=torch.float32).index_add_(0, key, v)
        h_loo = torch.where(
            c_oth[:, None] > 0.5,
            (sum_v.index_select(0, key) - v) / c_oth.clamp(min=1.0)[:, None],
            torch.zeros_like(v),
        )
        v_for_mx = torch.where(m[:, None], v, v.new_full((), -1e4))
        mx_t = torch.full((BN, C), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
            0, key[:, None].expand(-1, C), v_for_mx, reduce="amax", include_self=True,
        )
        h_mx = torch.where(multi[:, None], mx_t.index_select(0, key), torch.zeros_like(v))

        tgeo_d = tgeo6.to(w_dtype)
        ctx = self.tpl_in(torch.cat([h_loo.to(w_dtype), h_mx.to(w_dtype), tgeo_d], dim=-1))
        gate = torch.sigmoid(self.gate(torch.cat([hn.to(w_dtype), tgeo_d], dim=-1)))
        upd = self.out(ctx * gate).reshape(B, N, C).to(h.dtype)

        m_out = multi.reshape(B, N, 1).to(h.dtype)
        if self.training and self.tpl_drop_p > 0.0:
            keep_w = (torch.rand(B, device=dev) >= self.tpl_drop_p).to(h.dtype)[:, None, None]
            m_out = m_out * keep_w
        return h + upd * m_out


# ---------------------------------------------------------------------------
# 3. Closed-Shape Contact Unlock (strictly dihedral- & reversal-invariant mirror halves)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _closed_half_slots(
    xy: torch.Tensor,
    pts: torch.Tensor,
    src_closed: torch.Tensor,
    other: torch.Tensor,
    *,
    tol: float = CONTACT_TOL,
    chunk: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign mirror half-perimeter contact slots ``(h0, h1)`` for closed strokes touching ``other``.

    Splits ``poly = xy + pts`` (P points) into ``half0 = poly[:, :P//2]`` and ``half1 = poly[:, P//2:]``.
    Under path reversal ``pts.flip(-2)``, ``half0`` and ``half1`` swap identically to open-stroke End-0 / End-1,
    while reversing ``other`` leaves the unordered point set identical (strictly dihedral- & reversal-invariant).
    """
    M = src_closed.numel()
    dev = src_closed.device
    if M == 0:
        z = torch.zeros(0, device=dev, dtype=torch.bool)
        return z, z
    P = pts.shape[1]
    half = max(P // 2, 1)
    poly = xy[:, None, :] + pts  # (BN, P, 2)
    h0 = torch.zeros(M, device=dev, dtype=torch.bool)
    h1 = torch.zeros(M, device=dev, dtype=torch.bool)
    for s0 in range(0, M, chunk):
        s1 = min(s0 + chunk, M)
        p_c = poly[src_closed[s0:s1]]  # (m, P, 2)
        p_o = poly[other[s0:s1]]       # (m, P, 2)
        d0 = (p_c[:, :half, None, :] - p_o[:, None, :, :]).norm(dim=-1).amin(dim=(1, 2))
        d1 = (p_c[:, half:, None, :] - p_o[:, None, :, :]).norm(dim=-1).amin(dim=(1, 2))
        thr = torch.maximum(torch.minimum(d0, d1) + 0.5, torch.full_like(d0, float(tol)))
        h0[s0:s1] = d0 <= thr
        h1[s0:s1] = d1 <= thr
    return h0, h1


@torch.no_grad()
def directed_junction_geometry_v57(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    kind: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
):
    """OpenStroke52 geometry + closed-shape boundary contact unlock into ``chan_a`` (F301)."""
    geo6, geo_ext6, geo_dir4, geo_l1, ep_meta = directed_junction_geometry_v52(b, i, j, kind, x_raw, style=style)
    if i.numel() == 0:
        return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta

    B, N = b["mask0"].shape
    BN = B * N
    closed = x_raw.reshape(BN, -1)[:, _CLOSED_ENDS_I].float() > 0.5
    # Physical contact links: g3 endpoint (1), g3 dash (2), contact 2.5pt (16), or exact true-end incidence <= 2.5pt
    # Excludes pure interior crossing (kind=4 without end contact) and draw-order-only links (kind=32).
    phys = (kind & 19) > 0
    if "d_i0" in ep_meta:
        phys = phys | (ep_meta["d_i0"] <= CONTACT_TOL) | (ep_meta["d_i1"] <= CONTACT_TOL) | (ep_meta["d_j0"] <= CONTACT_TOL) | (ep_meta["d_j1"] <= CONTACT_TOL)
    else:
        phys = phys | (torch.expm1(4.0 * geo_l1[:, 4].float()) <= CONTACT_TOL + 0.01)

    need_i = closed[i] & phys
    need_j = closed[j] & phys
    if not (bool(need_i.any()) or bool(need_j.any())):
        return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta

    xy = b["xy0"].reshape(BN, 2).float()
    pts = b["pts"].reshape(BN, -1, 2).float()
    a_i0 = ep_meta["a_i_end0"].clone()
    a_i1 = ep_meta["a_i_end1"].clone()
    a_j0 = ep_meta["a_j_end0"].clone()
    a_j1 = ep_meta["a_j_end1"].clone()

    idx_i = torch.nonzero(need_i, as_tuple=False).flatten()
    if idx_i.numel() > 0:
        c0, c1 = _closed_half_slots(xy, pts, i[idx_i], j[idx_i], tol=CONTACT_TOL)
        a_i0[idx_i] = a_i0[idx_i] | c0
        a_i1[idx_i] = a_i1[idx_i] | c1

    idx_j = torch.nonzero(need_j, as_tuple=False).flatten()
    if idx_j.numel() > 0:
        c0, c1 = _closed_half_slots(xy, pts, j[idx_j], i[idx_j], tol=CONTACT_TOL)
        a_j0[idx_j] = a_j0[idx_j] | c0
        a_j1[idx_j] = a_j1[idx_j] | c1

    chan_a = a_i0 | a_i1 | a_j0 | a_j1
    ep_meta.update(
        chan_a=chan_a,
        chan_b=torch.zeros_like(chan_a),
        chan_t=~chan_a,
        a_i_end0=a_i0,
        a_i_end1=a_i1,
        a_j_end0=a_j0,
        a_j_end1=a_j1,
    )
    return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta


# ---------------------------------------------------------------------------
# 4. Layer1BeliefRefinerV57: Differentiable Unmasked Belief Flow (fixes F293)
# ---------------------------------------------------------------------------


class Layer1BeliefRefinerV57(Layer1BeliefRefinerV52):
    """OpenStroke52's belief refiner with unblocked trunk gradients on all unmasked tokens (fixes F293).

    Identical parameter names and shapes to ``Layer1BeliefRefiner`` / ``Layer1BeliefRefinerV52``.
    Random masking decisions and fake corrupted logits are generated under ``torch.no_grad()``,
    while ``b_in = where(drop_all, fake_neg, where(spike_neg, fake_pos, b0))`` stays differentiable
    with respect to ``b0`` on every unmasked token (and strictly detached on masked tokens).
    """

    def _apply_belief_masking(
        self,
        b0: torch.Tensor,
        b: dict,
        sid: torch.Tensor,
        S: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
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

            trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]
            is_straight = b["x"][..., _FRAC_C_I].float() < 0.05

            # 2. Structured positive drops (straight walls / whole GT instances)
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

            # 3. Short-member masking (F284 / OpenStroke52)
            drop_short = torch.zeros((B, N), device=dev, dtype=torch.bool)
            if has_oinst and oinst is not None:
                L = b["length"].float()
                pos_oi = y & mask & (oinst >= 0)
                if bool(pos_oi.any()):
                    stride = int(oinst.max().clamp(min=0)) + 2
                    key = torch.where(pos_oi, oinst + 1 + torch.arange(B, device=dev)[:, None] * stride, torch.zeros_like(oinst)).reshape(-1)
                    n_key = B * stride + 1
                    lmax = torch.zeros(n_key, device=dev).scatter_reduce(
                        0, key, torch.where(pos_oi.reshape(-1), L.reshape(-1), 0.0), reduce="amax", include_self=True
                    )
                    cnt = torch.zeros(n_key, device=dev).index_add_(0, key, pos_oi.reshape(-1).float())
                    short = pos_oi & ((L < SHORT_SHARE * lmax[key].reshape(B, N)) & (cnt[key].reshape(B, N) >= 2))
                    win = (torch.rand(B, device=dev) < self.short_window_p)[:, None]
                    drop_short = short & win & (torch.rand((B, N), device=dev) < self.short_drop_p)

            drop_all = drop_pos | drop_short
            fake_neg = (-4.5 + 4.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # 4. Hard-negative FP spikes (5% closed boxes/louvers, 2.5% open bg)
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
            neg_m = (~y) & mask & trig
            p_fp = torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.025))
            spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)
            fake_pos = (0.5 + 3.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

        # Differentiable selection OUTSIDE torch.no_grad(): unmasked tokens preserve exact grad to b0 (z0) & trunk!
        b_in = torch.where(drop_all, fake_neg, torch.where(spike_neg, fake_pos, b0))
        return b_in, sid_eff, S_eff


# ---------------------------------------------------------------------------
# 5. Full OpenStroke57 Model
# ---------------------------------------------------------------------------


class OpenStroke57(OpenStroke56):
    """OpenStroke56 + unblocked trunk gradient + stride-2 CAD detail + closed-shape contact unlock + Congruent CAD Template Context."""

    def __init__(
        self,
        n_features: int,
        *args,
        grad_belief_v57: bool = True,
        img_hi_v57: bool = True,
        closed_contact_v57: bool = True,
        tpl_ctx_v57: bool = True,
        tpl_drop_p: float = 0.25,
        **kwargs,
    ):
        super().__init__(n_features, *args, **kwargs)
        self.grad_belief_v57 = bool(grad_belief_v57)
        self.img_hi_v57 = bool(img_hi_v57)
        self.closed_contact_v57 = bool(closed_contact_v57)
        self.tpl_ctx_v57 = bool(tpl_ctx_v57)
        self.tpl_drop_p = float(tpl_drop_p)

        d0 = int(self.config["dims"][0])

        # 1. Upgrade ImageBranchV51 -> ImageBranchV57 (exact weight copy + zero-init stride-2 cad_hi)
        if self.img_hi_v57 and self.img is not None and bool(self.config.get("img_fpn", False)):
            old_img = self.img
            self.img = ImageBranchV57(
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
                exact_ep_v51=self.exact_ep_v51,
                img_hi_v57=True,
            )
            self.img.load_state_dict(old_img.state_dict(), strict=False)

        # 2. Upgrade Layer1BeliefRefinerV52 -> Layer1BeliefRefinerV57 (identical params, unblocked trunk grad)
        if self.grad_belief_v57 and self.belief_refiner is not None:
            old_ref = self.belief_refiner
            new_ref = Layer1BeliefRefinerV57(
                dim=old_ref.dim,
                morph_dim=old_ref.morph_dim,
                steps=old_ref.steps,
                sv_iters=old_ref.sv_iters,
                belief_mask_p=old_ref.belief_mask_p,
            )
            new_ref.load_state_dict(old_ref.state_dict())
            self.belief_refiner = new_ref

        # 3. Zero-init Congruent CAD Template Cohort Context (runs in _after_trunk before GAT)
        self.tpl_ctx = CongruentTemplateContext(d0, tpl_drop_p=self.tpl_drop_p) if self.tpl_ctx_v57 else None

        self.config.update(
            arch="openstroke57-poly",
            grad_belief_v57=self.grad_belief_v57,
            img_hi_v57=self.img_hi_v57,
            closed_contact_v57=self.closed_contact_v57,
            tpl_ctx_v57=self.tpl_ctx_v57,
            tpl_drop_p=self.tpl_drop_p,
        )

    def _after_trunk(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        if self.tpl_ctx is None:
            return h
        return maybe_checkpoint(grad_ckpt_on(self), self.tpl_ctx, h, b)

    def _junction_geometry(self, b: dict, links):
        if not self.contact_links and self.closed_contact_v57:
            return directed_junction_geometry_v57(b, links[0], links[1], links[2], b["x"], style=self.edge_style)
        return super()._junction_geometry(b, links)

    def _rescue_inputs(self, b: dict, links, link_geo, link_ext, geo_l1, ep_meta):
        if not self.closed_contact_v57:
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        if not self.contact_links:
            return links, link_geo, link_ext, geo_l1, ep_meta
        full = flat_links(b, full=True)
        if full is None:
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        g6, ext, _, gl1, meta = directed_junction_geometry_v57(b, full[0], full[1], full[2], b["x"], style=self.edge_style)
        if not self.edge_geo_v2:
            ext = None
        return full, g6, ext, gl1, meta
