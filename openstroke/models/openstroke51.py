"""OpenStroke51: Layer-1 Visual Affinity + Exact True-Endpoint Two-End GAT + Iterative Denoising Belief Refiner.

Research card: ``docs/OPENSTROKE51_POLY.md`` (hypotheses ``H185`` / ``H186``).
Designed specifically to eliminate the broken-wall / half-duct failure mode on unseen HVAC drawings (e.g.
``1. VME-HH1-TAHK.pdf`` pages 2-3, ``PDF da ghep (2)``) while keeping monochrome Val13 bleed-free and
``0875-MVAC`` louver grilles clean (<= 2 pt FP on ``E155``) with **strictly ZERO PDF OCG layer usage**
(``no_layers=True``, ``feature_drop=layer_stats``). Every ``layer_1`` grouping is derived strictly from
live post-augmentation visual style ``(stroke_rgb, fill_rgb, log_width, has_stroke, has_fill, draw_type)``.

Directly inherits the clean ``OpenStroke48`` (``E155``) trunk (+~49K params = +0.28% over E155, all new
output projections zero-initialized for exact Step-0 warm-start parity ``atol <= 1e-5``):
  1. **exact_endpoints_from_pts** (0 params): recovers true stroke endpoints ``1.5*p[0] - 0.5*p[1]`` and
     ``1.5*p[-1] - 0.5*p[-2]`` for open shapes, curing the hidden ``L/32`` midpoint-sampling error in
     ``features.py:251`` (``6.36 pt -> 0.014 pt``, 454x more accurate) with 0 dataset rebuild.
  2. **ImageBranchV51** (+4.2K params, zero-init): preserves 100% of ``ImageBranchV48`` weights verbatim and
     adds FPN readout at the exact recovered endpoints ``(ep0_true, ep1_true)``.
  3. **directed_junction_geometry_v51 + GraphAttentionV51** (+2.7K params, zero-init): keeps ``geo6``,
     ``geo_ext6``, ``geo_dir4`` bit-identical to ``OpenStroke48`` for Step-0 parity and appends 10D
     symmetric ``geo_l1`` encoding visual ``layer_1`` match, exact endpoint contact ``d_ep_true``, exact
     polyline incidence ``d_poly_true``, per-endpoint same-``layer_1`` degree, and clean joint cues.
  4. **Layer1EndpointBlock** (+21.5K params, zero-init): dedicated post-diffusion message passing that
     separates **End-0** and **End-1** over ``same_l1 & is_ep_touch`` edges (zero dilution from interior
     ``kind=4`` crossing background hatches!) plus a lower-priority cross-``layer_1`` endpoint channel,
     fused symmetrically via ``[0.5*(m0+m1), max(m0,m1), |m0-m1|]``.
  5. **Layer1AffinityNet** (+11.1K params, ZERO confirmation bias): predicts pairwise edge continuity
     affinity ``a_ij = sigmoid(aff_logit)`` strictly from dihedral-invariant local CAD morphology + visual
     ``layer_1`` + ``BidirectionalPathEncoder.detach()`` + ``topo_feat`` + ``geo_l1`` — **completely
     disconnected from ``h_unet`` and Stage-1 ``z0``**, eliminating v49's circular confirmation bias.
     Supervised automatically by ``l1_affinity_loss`` (balanced pos/neg BCE with 2x focus on ``same_l1``
     boundaries, 0 extra annotations).
  6. **Layer1BeliefRefiner** (+9.0K params, K=6 steps, zero-init): CRF/C&S-style iterative scalar belief
     propagation on Stage-1 ``z0`` (anchored by ``0.35 * main_loss(z0)``), trained with structured
     **Stochastic Belief Masking** (``belief_mask_p=0.50``: masks walls/instances to ``Uniform(-4.5, -0.5)``,
     injects hard-negative spikes ``+0.5..+3.5`` on 3% bg strokes, collapses ``layer_1`` cohorts on 20% of
     batches for monochrome safety). Each step reads: (a) Same-``layer_1`` 2-End Belief (``max/min/mean``
     across End-0 and End-1), (b) Cross-``layer_1`` EP Belief, (c) Interior T-junction Belief, (d) Unbiased
     Geometric Same-``layer_1`` EP-CC Leave-One-Out Belief, and (e) Whole-Window ``layer_1`` Cohort LOO
     Belief + page dominance/impurity cues. Feeds a zero-init residual back into ``h`` before ``edge_mlp``
     and ``group_head`` so rescued duct walls also group cleanly into 2D objects.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from ..data import FILL, HAS_FILL, HAS_STROKE, LEVEL_CELLS, LOG_WIDTH, STROKE, TYPE_COLS
from ..features import FEATURE_NAMES
from .image_branch import FPN_DIM, _proj_map, _sample_ep, _sample_mean, render, render_multi
from .lean import attn_values, edge_dot, light_recompute, node_edge_dot, norm_first, norm_linear, pool_node_edge, scatter_sum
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
    GraphAttentionV48,
    ImageBranchV48,
    OpenStroke48,
    _zero_linear,
    directed_junction_geometry,
    live_visual_style_ids,
    shiloach_vishkin_cc,
)
from .openstroke49 import _ep_to_polyline_min, _ep_to_segment

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
_LOG_LEN_I = _FI["log_len"]
_LOG_BBW_I = _FI["log_bbox_w"]
_LOG_BBH_I = _FI["log_bbox_h"]
_LOG_BBD_I = _FI["log_bbox_diag"]
_ELONG_I = _FI["elong"]
_FILL_RATIO_I = _FI["fill_ratio"]
_DIR_COH_I = _FI["dir_coherence"]
_LOG_NSEG_I = _FI["log_nseg"]
_FRAC_L_I = _FI["frac_l"]
_FRAC_C_I = _FI["frac_c"]
_FRAC_RE_I = _FI["frac_re"]
_FRAC_QU_I = _FI["frac_qu"]
_CLOSED_ENDS_I = _FI["closed_ends"]
_CLOSE_PATH_I = _FI["close_path"]
_DASHED_I = _FI["dashed"]

#: Architecture switches defining OpenStroke51 in ``openstroke.models.ARCHS``.
OPENSTROKE51_ARCH = {
    **OPENSTROKE48_ARCH,
    "exact_ep_v51": True,
    "l1_ep_gat": True,
    "l1_belief_v51": True,
    "style_drop_p": 0.25,
    "belief_mask_p": 0.50,
}

#: Parameter prefixes specific to OpenStroke51 (optional when warm-starting from OpenStroke41..49).
OS51_OPTIONAL_PREFIXES = (
    *OS48_OPTIONAL_PREFIXES,
    "img.proj_true_ep_",
    "l1_ep_blk.",
    "l1_aff.",
    "belief_refiner.",
)

#: F284: environment switch for activation recompute during training ("0" | "light" | "1" | "max" | "auto"). "max" also recomputes the
#: image branch, the trunk blocks, the object-link encoder and the polygon layers: 16 GB GPUs (Kaggle T4), same math, slower.
GRAD_CKPT_ENV = "OPENSTROKE_GRAD_CKPT"
_AUTO_GRAD_CKPT: str | None = None


def set_auto_grad_ckpt(mode: str | None) -> None:
    """Set Trainer-resolved automatic grad-checkpoint mode (``"0"``, ``"light"``, ``"1"``, ``"max"``, or ``None``).
    An explicit ``OPENSTROKE_GRAD_CKPT`` env var (anything other than empty/``"auto"``) always takes precedence."""
    global _AUTO_GRAD_CKPT
    _AUTO_GRAD_CKPT = None if mode is None else str(mode).strip().lower()


def effective_grad_ckpt() -> str:
    """Return active gradient-checkpointing mode in ``{"0", "light", "1", "max"}``."""
    raw = os.environ.get(GRAD_CKPT_ENV, "").strip().lower()
    if raw in ("0", "off", "false", "none"):
        return "0"
    if raw == "light":
        return "light"
    if raw in ("1", "on", "true", "full"):
        return "1"
    if raw == "max":
        return "max"
    if _AUTO_GRAD_CKPT in ("0", "light", "1", "max"):
        return _AUTO_GRAD_CKPT
    return "1"


def resolve_grad_ckpt(
    gpu_mem_gb: float | None,
    micro_batch: int,
    *,
    window: int = 65536,
    env_val: str | None = None,
) -> tuple[str, str | None]:
    """Select the fastest OOM-safe gradient-checkpointing mode (bit-exact same math & gradients, zero accuracy change).

    Measured peak VRAM on 65,536-shape windows (F284 / E182):
      - ``"1"`` (full recompute): ~40-42 GiB at batch=4 (recomputes 4x GAT + topo_diff + l1_ep + l1_aff + belief_refiner)
      - ``"light"`` (keep 4x GAT activations): +~4.1 GiB / window (~56-59 GiB at batch=4 -> safe on 80 GiB A100/H100)
      - ``"0"`` (no recompute): +~8.2 GiB / window (~72-75 GiB at batch=4 -> safe on 95+ GiB Blackwell/H200)
    """
    raw = (os.environ.get(GRAD_CKPT_ENV, "") if env_val is None else str(env_val)).strip().lower()
    if raw in ("0", "off", "false", "none"):
        return "0", None
    if raw == "light":
        return "light", None
    if raw in ("1", "on", "true", "full"):
        return "1", None
    if raw == "max":
        return "max", None
    if gpu_mem_gb is None or int(window) < 32768:
        return "1", None
    mem = float(gpu_mem_gb)
    mb = max(1, int(micro_batch))
    base_gb = 8.5 + 8.6 * mb
    if base_gb + 8.2 * mb + 14.0 <= mem:
        return "0", f"auto grad_ckpt=0 ({mem:.1f} GiB VRAM, micro_batch={mb}): skipping graph recompute (~35-45% faster, exact math)"
    if base_gb + 4.1 * mb + 14.0 <= mem:
        return "light", f"auto grad_ckpt=light ({mem:.1f} GiB VRAM, micro_batch={mb}): keeping 4x GAT in VRAM (~25-30% faster, exact math)"
    if base_gb > mem:   # one dense window does not fit with "1" (Tesla T4, 14.6 GiB: out of memory at step 5)
        return "max", f"auto grad_ckpt=max ({mem:.1f} GiB VRAM, micro_batch={mb}): recomputing image, trunk and object blocks (exact math)"
    return "1", None


def grad_ckpt_on(module: nn.Module) -> bool:
    """F284: recompute the per-link blocks in backward instead of keeping their activations (same math, less VRAM)."""
    return module.training and torch.is_grad_enabled() and effective_grad_ckpt() != "0"


def grad_ckpt_gat_on(module: nn.Module) -> bool:
    """``OPENSTROKE_GRAD_CKPT=light``: keep the GraphAttention activations (the dearest block to recompute, 4.1 GiB / dense window)
    and recompute only EdgeGatedDiffusion and the OpenStroke51/52 blocks; trades ~16 GiB per batch of 4 for speed."""
    return grad_ckpt_on(module) and effective_grad_ckpt() != "light"


def grad_ckpt_max_on(module: nn.Module) -> bool:
    """``max``: recompute the blocks that ``1`` keeps (image branch, trunk, object links, polygon layers)."""
    return grad_ckpt_on(module) and effective_grad_ckpt() == "max"


def maybe_checkpoint(on: bool, fn, *args, **kwargs):
    """``fn(*args, **kwargs)``, recomputed in backward when ``on`` (non-reentrant: keeps autocast and the RNG state, so a block that
    draws random numbers replays the same ones)."""
    if on:
        return _checkpoint(fn, *args, use_reentrant=False, **kwargs)
    return fn(*args, **kwargs)


#: Parameter name prefixes that receive faster lr_scale (2.0x) on warm-start from OpenStroke48/49.
OS51_NEW_PARAM_PREFIXES = (
    "img.proj_true_ep_",
    "l1_ep_blk.",
    "l1_aff.",
    "belief_refiner.",
)


# ---------------------------------------------------------------------------
# 1. Exact True-Endpoint Recovery (0 params, fixes L/32 features.py offset)
# ---------------------------------------------------------------------------


def exact_endpoints_from_pts(
    xy: torch.Tensor,
    pts: torch.Tensor,
    x_raw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover true stroke endpoints ``(ep0_true, ep1_true)`` from midpoint-sampled arc-length points.

    ``openstroke/features.py:251`` samples ``P = 16`` points at ``t_k = (k + 0.5) / P``, shifting
    ``pts[..., 0]`` and ``pts[..., -1]`` inward by ``L / (2*P) = L / 32`` (e.g. ``6.36 pt`` on a
    ``203 pt`` straight duct wall!). Linear extrapolation ``1.5 * p[0] - 0.5 * p[1]`` and
    ``1.5 * p[-1] - 0.5 * p[-2]`` recovers exact open endpoints to ``0.014 pt`` (454x more accurate)
    with zero dataset rebuild, while keeping closed loops (``closed_ends > 0.5``) at ``p[0], p[-1]``
    to prevent corner overshoot.

    Strictly equivariant under all 8 dihedral transforms and exact swap ``(ep0, ep1) -> (ep1, ep0)``
    under path reversal ``pts.flip(-2)``.
    """
    xyf = xy.float()
    P = pts.shape[-2]
    if P < 2:
        return xyf, xyf
    pf = pts.float()
    p0 = pf[..., 0, :]
    p1 = pf[..., 1, :]
    pm1 = pf[..., -1, :]
    pm2 = pf[..., -2, :]
    ext0 = 1.5 * p0 - 0.5 * p1
    ext1 = 1.5 * pm1 - 0.5 * pm2
    if x_raw is not None:
        is_closed = (x_raw[..., _CLOSED_ENDS_I].float() > 0.5)[..., None]
        rel0 = torch.where(is_closed, p0, ext0)
        rel1 = torch.where(is_closed, pm1, ext1)
    else:
        rel0, rel1 = ext0, ext1
    return xyf + rel0, xyf + rel1


# ---------------------------------------------------------------------------
# 2. ImageBranchV51: Exact ImageBranchV48 + Zero-Init True-Endpoint FPN Readout
# ---------------------------------------------------------------------------


class ImageBranchV51(ImageBranchV48):
    """Subclass of ``ImageBranchV48`` adding zero-init FPN readout at exact recovered endpoints.

    Preserves 100% of ``ImageBranchV48`` parameter names verbatim (exact Step-0 parity with E155).
    Adds ``proj_true_ep_map`` (128 -> 16) and zero-init ``proj_true_ep_out`` (32 -> dim) (~4.2K params).
    """

    def __init__(self, dim: int, *args, exact_ep_v51: bool = True, true_ep_dim: int = 16, **kwargs):
        super().__init__(dim, *args, **kwargs)
        self.exact_ep_v51 = bool(exact_ep_v51 and self.use_fpn)
        if self.exact_ep_v51:
            self.proj_true_ep_map = nn.Linear(FPN_DIM, true_ep_dim, bias=False)
            self.proj_true_ep_out = nn.Linear(2 * true_ep_dim, dim)
            nn.init.xavier_uniform_(self.proj_true_ep_map.weight)
            _zero_linear(self.proj_true_ep_out)
        else:
            self.proj_true_ep_map = None
            self.proj_true_ep_out = None

    def forward(self, b: dict) -> torch.Tensor:
        if not self.exact_ep_v51:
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

        # Base OpenStroke48 endpoint FPN readout (kept bit-exact for Step-0 parity)
        if self.ep_img and grid.shape[2] >= 2 and grid.shape[1] > 0:
            ep_map = _proj_map(p, self.proj_ep_map.weight).float()
            g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)
            f0, f1 = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1), (f0 - f1).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        # OpenStroke51 exact true-endpoint FPN readout (zero-init -> exact Step-0 parity)
        if grid.shape[2] >= 2 and grid.shape[1] > 0:
            ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
            abs_ep = torch.stack([ep0_t, ep1_t], dim=2)  # (B, N, 2, 2)
            g_tep = (abs_ep * (scale / (S / 2))[:, None, None, None]).clamp(-1, 1)
            tep_map = _proj_map(p, self.proj_true_ep_map.weight).float()
            tf0, tf1 = _sample_ep(tep_map, g_tep)
            tep_feat = torch.cat([0.5 * (tf0 + tf1), (tf0 - tf1).abs()], dim=-1)
            out = out + self.proj_true_ep_out(tep_feat.to(self.proj_true_ep_out.weight.dtype)).to(out.dtype)

        if self.stroke_context is not None:
            out = out + self.stroke_context(p, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)
        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]


# ---------------------------------------------------------------------------
# 3. Exact True-Endpoint + Layer-1 Junction Geometry & GraphAttentionV51
# ---------------------------------------------------------------------------


@torch.no_grad()
def directed_junction_geometry_v51(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    kind: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
    ep_tol: float = 2.5,
    chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute exact v48 ``(geo6, geo_ext6, geo_dir4)`` PLUS 10D ``geo_l1`` and endpoint slot metadata.

    Preserves ``geo6``, ``geo_ext6``, ``geo_dir4`` identically to ``directed_junction_geometry`` (v48)
    for exact Step-0 parity with E155, while computing exact recovered-endpoint and live visual ``layer_1``
    (color + width + stroke/fill draw type; ZERO PDF OCG layer!) interaction geometry:
      ``geo_l1`` (E, 10), strictly symmetric in ``(i, j)``, dihedral- and reversal-invariant:
        [0] same_l1          : |d_log_w| <= 0.15 & max|d_vis_rgb| <= 0.08 & same(has_stroke, has_fill)
        [1] near_l1          : smooth visual style similarity exp(-2*dw - 4*dc) * (0.7 + 0.3*same_draw)
        [2] is_ep_touch      : (d_ep_true <= ep_tol) | ((kind & 3) > 0) (true endpoint touch or dash gap)
        [3] log1p(d_ep_true) / 4.0   : exact true endpoint-to-endpoint distance
        [4] log1p(d_poly_true) / 4.0 : exact true endpoint-to-polyline incidence distance
        [5] same_l1 * is_ep_touch    : same visual layer_1 AND touching endpoints
        [6] same_l1 * (1 - is_ep_touch) : same visual layer_1 interior T-junction / crossing
        [7] log1p(ep_same_deg_max) / 3.0 : max incident same-layer_1 endpoint degree (hub detector)
        [8] log1p(ep_same_deg_min) / 3.0 : min incident same-layer_1 endpoint degree
        [9] clean_joint      : same_l1 & is_ep_touch & (ep_same_deg_max <= 6.0)
    """
    geo6, geo_ext6, geo_dir4 = directed_junction_geometry(b, i, j, x_raw, style=style)
    B, N = b["mask0"].shape
    BN = B * N
    E = i.numel()
    dev = i.device
    if E == 0:
        empty_b = torch.zeros(0, device=dev, dtype=torch.bool)
        empty_f = torch.zeros(0, device=dev, dtype=torch.float32)
        ep_meta = {
            "same_l1": empty_b,
            "is_ep_touch": empty_b,
            "i_end0": empty_b,
            "i_end1": empty_b,
            "j_end0": empty_b,
            "j_end1": empty_b,
            "ep_same_deg_max": empty_f,
            "ep_same_deg_node": torch.zeros(BN, device=dev, dtype=torch.float32),
            "d_ep_true": empty_f,
        }
        return geo6, geo_ext6, geo_dir4, torch.zeros((0, 10), device=dev, dtype=torch.float32), ep_meta

    if chunk is None:
        chunk = 131072 if dev.type == "cuda" else 32768

    xr = x_raw.reshape(BN, -1).float()
    xy = b["xy0"].reshape(BN, 2).float()
    pts_rel = b["pts"].reshape(BN, -1, 2).float()
    mask_f = b["mask0"].reshape(BN) > 0
    P = pts_rel.shape[1]

    # Live visual layer_1 match strictly from (stroke/fill RGB, log_width, has_stroke, has_fill) — 0 PDF layers!
    hs = xr[:, HAS_STROKE] > 0.5
    hf = xr[:, HAS_FILL] > 0.5
    vis_rgb = torch.where(hs[:, None], xr[:, STROKE], xr[:, FILL])
    dw = (xr[i, LOG_WIDTH] - xr[j, LOG_WIDTH]).abs()
    dc = (vis_rgb[i] - vis_rgb[j]).abs().amax(dim=-1)
    same_draw = (hs[i] == hs[j]) & (hf[i] == hf[j])
    same_l1 = (dw <= 0.15) & (dc <= 0.08) & same_draw & mask_f[i] & mask_f[j]
    near_l1 = torch.exp((-2.0 * dw - 4.0 * dc).clamp(min=-20.0)) * (0.7 + 0.3 * same_draw.float())

    # Exact recovered true endpoints & all 4 pairwise endpoint distances
    ep0_t, ep1_t = exact_endpoints_from_pts(xy, pts_rel, xr)
    d00 = (ep0_t[i] - ep0_t[j]).norm(dim=-1)
    d01 = (ep0_t[i] - ep1_t[j]).norm(dim=-1)
    d10 = (ep1_t[i] - ep0_t[j]).norm(dim=-1)
    d11 = (ep1_t[i] - ep1_t[j]).norm(dim=-1)

    d_i_end0 = torch.minimum(d00, d01)
    d_i_end1 = torch.minimum(d10, d11)
    d_j_end0 = torch.minimum(d00, d10)
    d_j_end1 = torch.minimum(d01, d11)
    d_ep_true = torch.minimum(d_i_end0, d_i_end1)

    # Strictly reversal-invariant End-0 / End-1 membership (no argmin tie-breaking ambiguity!)
    tol_i = torch.maximum(torch.minimum(d_i_end0, d_i_end1) + 0.5, torch.full_like(d_i_end0, float(ep_tol)))
    tol_j = torch.maximum(torch.minimum(d_j_end0, d_j_end1) + 0.5, torch.full_like(d_j_end0, float(ep_tol)))
    i_end0 = d_i_end0 <= tol_i
    i_end1 = d_i_end1 <= tol_i
    j_end0 = d_j_end0 <= tol_j
    j_end1 = d_j_end1 <= tol_j

    is_ep_touch = (d_ep_true <= float(ep_tol)) | ((kind & 3) > 0)

    # Exact true endpoint-to-polyline incidence distance d_poly_true (1-segment fast path + curved refinement)
    if P >= 2:
        ch = ep1_t - ep0_t
        ch2 = (ch * ch).sum(dim=-1)
        ch_ok = ch2 > 1e-6
        ch_inv = torch.where(ch_ok, 1.0 / ch2.clamp(min=1e-6), torch.zeros_like(ch2))
        ch_c2 = (ch[:, 0] * ch[:, 0] - ch[:, 1] * ch[:, 1]) * ch_inv
        ch_s2 = (2.0 * ch[:, 0] * ch[:, 1]) * ch_inv

        dseg = pts_rel[:, 1:, :] - pts_rel[:, :-1, :]
        dseg2 = (dseg * dseg).sum(dim=-1)
        is_tiny_dot = (dseg2.amax(dim=-1) <= 1e-6) & (ch2 <= 1e-6)
        if P >= 3:
            v_int = (xy[:, None, :] + pts_rel[:, 1:-1, :]) - ep0_t[:, None, :]
            u_int = (v_int * ch[:, None, :]).sum(dim=-1) / ch2.clamp(min=1e-6)[:, None]
            perp_v = v_int - u_int[..., None] * ch[:, None, :]
            perp2_max = (perp_v * perp_v).sum(dim=-1).amax(dim=-1)
            mono = (u_int >= -1e-3).all(dim=-1) & (u_int <= 1.0 + 1e-3).all(dim=-1)
            is_straight = ((ch2 > 1e-4) & (perp2_max <= 1e-3) & mono & (dseg2.amin(dim=-1) > 1e-6)) | is_tiny_dot
        else:
            is_straight = (ch2 > 1e-4) | is_tiny_dot

        d0_p, _, _ = _ep_to_segment(ep0_t[i], ep0_t[j], ch[j], ch2[j], ch_c2[j], ch_s2[j])
        d1_p, _, _ = _ep_to_segment(ep1_t[i], ep0_t[j], ch[j], ch2[j], ch_c2[j], ch_s2[j])
        d_ij = torch.minimum(d0_p, d1_p)
        d_i0, d_i1 = d0_p.clone(), d1_p.clone()   # F289: per-end distances, kept for the OpenStroke52/53 end slots

        d2_p, _, _ = _ep_to_segment(ep0_t[j], ep0_t[i], ch[i], ch2[i], ch_c2[i], ch_s2[i])
        d3_p, _, _ = _ep_to_segment(ep1_t[j], ep0_t[i], ch[i], ch2[i], ch_c2[i], ch_s2[i])
        d_ji = torch.minimum(d2_p, d3_p)
        d_j0, d_j1 = d2_p.clone(), d3_p.clone()

        # Refine curved targets using augmented polyline [ep0_t, pts[1:-1], ep1_t]
        curve_ij = torch.nonzero(~is_straight[j], as_tuple=False).flatten()
        if curve_ij.numel():
            for s0 in range(0, curve_ij.numel(), chunk):
                idx = curve_ij[s0:s0 + chunk]
                ii, jj = i[idx], j[idx]
                pj = xy[jj, None, :] + pts_rel[jj]
                pj = torch.cat([ep0_t[jj, None, :], pj[:, 1:-1, :], ep1_t[jj, None, :]], dim=1) if P >= 3 else torch.stack([ep0_t[jj], ep1_t[jj]], dim=1)
                da, _, _ = _ep_to_polyline_min(ep0_t[ii], pj)
                db, _, _ = _ep_to_polyline_min(ep1_t[ii], pj)
                d_ij[idx] = torch.minimum(da, db)
                d_i0[idx], d_i1[idx] = da, db

        curve_ji = torch.nonzero(~is_straight[i], as_tuple=False).flatten()
        if curve_ji.numel():
            for s0 in range(0, curve_ji.numel(), chunk):
                idx = curve_ji[s0:s0 + chunk]
                ii, jj = i[idx], j[idx]
                pi = xy[ii, None, :] + pts_rel[ii]
                pi = torch.cat([ep0_t[ii, None, :], pi[:, 1:-1, :], ep1_t[ii, None, :]], dim=1) if P >= 3 else torch.stack([ep0_t[ii], ep1_t[ii]], dim=1)
                dc_p, _, _ = _ep_to_polyline_min(ep0_t[jj], pi)
                dd_p, _, _ = _ep_to_polyline_min(ep1_t[jj], pi)
                d_ji[idx] = torch.minimum(dc_p, dd_p)
                d_j0[idx], d_j1[idx] = dc_p, dd_p

        d_poly_true = torch.minimum(torch.minimum(d_ij, d_ji), d_ep_true)
    else:
        d_poly_true = d_ep_true
        d_i0 = d_i1 = d_j0 = d_j1 = None

    # Per-endpoint same-layer_1 degree (reversal-invariant hub detector)
    same_ep = same_l1 & is_ep_touch
    deg_e0 = torch.zeros(BN, device=dev, dtype=torch.float32)
    deg_e1 = torch.zeros(BN, device=dev, dtype=torch.float32)
    deg_e0.index_add_(0, i, (same_ep & i_end0).float())
    deg_e1.index_add_(0, i, (same_ep & i_end1).float())
    deg_e0.index_add_(0, j, (same_ep & j_end0).float())
    deg_e1.index_add_(0, j, (same_ep & j_end1).float())

    deg_node = torch.maximum(deg_e0, deg_e1)
    deg_i_inc = torch.where(
        is_ep_touch,
        torch.where(i_end0 & i_end1, 0.5 * (deg_e0[i] + deg_e1[i]), torch.where(i_end0, deg_e0[i], deg_e1[i])),
        deg_node[i],
    )
    deg_j_inc = torch.where(
        is_ep_touch,
        torch.where(j_end0 & j_end1, 0.5 * (deg_e0[j] + deg_e1[j]), torch.where(j_end0, deg_e0[j], deg_e1[j])),
        deg_node[j],
    )
    ep_same_deg_max = torch.maximum(deg_i_inc, deg_j_inc)
    ep_same_deg_min = torch.minimum(deg_i_inc, deg_j_inc)
    clean_joint = same_ep & (ep_same_deg_max <= 6.0)

    geo_l1 = torch.stack([
        same_l1.float(),
        near_l1,
        is_ep_touch.float(),
        torch.log1p(d_ep_true) / 4.0,
        torch.log1p(d_poly_true) / 4.0,
        same_ep.float(),
        (same_l1 & (~is_ep_touch)).float(),
        torch.log1p(ep_same_deg_max) / 3.0,
        torch.log1p(ep_same_deg_min) / 3.0,
        clean_joint.float(),
    ], dim=-1)

    ep_meta = {
        "same_l1": same_l1,
        "is_ep_touch": is_ep_touch,
        "i_end0": i_end0,
        "i_end1": i_end1,
        "j_end0": j_end0,
        "j_end1": j_end1,
        "ep_same_deg_max": ep_same_deg_max,
        "ep_same_deg_node": deg_node,
        "d_ep_true": d_ep_true,
        **({"d_i0": d_i0, "d_i1": d_i1, "d_j0": d_j0, "d_j1": d_j1} if d_i0 is not None else {}),
    }
    return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta


class GraphAttentionV51(GraphAttentionV48):
    """Subclass of ``GraphAttentionV48`` adding zero-init 10D ``geo_l1`` edge bias & value modulation.

    Preserves 100% of ``GraphAttentionV48`` parameter names and shapes for exact Step-0 parity with E155.
    """

    def __init__(self, dim: int, heads: int = 4, n_kinds: int = 8, geo_dim: int = 6, *,
                 geo_l1_dim: int = 10, **kwargs):
        super().__init__(dim, heads=heads, n_kinds=n_kinds, geo_dim=geo_dim, **kwargs)
        self.geo_l1_dim = int(geo_l1_dim)
        if self.geo_l1_dim > 0:
            self.geo_l1_b = nn.Linear(self.geo_l1_dim, heads, bias=False)
            self.geo_l1_v = nn.Linear(self.geo_l1_dim, dim, bias=False)
            _zero_linear(self.geo_l1_b)
            _zero_linear(self.geo_l1_v)
        else:
            self.geo_l1_b = None
            self.geo_l1_v = None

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
        geo_l1: torch.Tensor | None = None,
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

        if self.geo_l1_b is not None and geo_l1 is not None:
            l1b, l1v = F.linear(
                geo_l1.to(self.geo_l1_b.weight.dtype),
                torch.cat([self.geo_l1_b.weight, self.geo_l1_v.weight], dim=0),
            ).split([self.h, C], dim=-1)
            eb0 = eb0 + l1b.float()
            ev0 = ev0 + l1v.to(v.dtype)

        qe_n = ke_e = None
        if self.edge_evol and e_state is not None:
            eb_e, ev_e, ke_t = norm_linear(
                self.e_norm,
                e_state.to(self.eb_evol.weight.dtype),
                torch.cat([self.eb_evol.weight, self.ev_evol.weight, self.k_edge.weight], dim=0),
                None,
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
            s_ij = edge_dot(q, k, i0, j0).float() * inv_sq + eb0
            s_ji = edge_dot(q, k, j0, i0).float() * inv_sq + eb0
            if eb_dir is not None:
                s_ij = s_ij + eb_dir
                s_ji = s_ji - eb_dir
            if qe_n is not None:
                s_ij = s_ij + node_edge_dot(qe_n, ke_e, i0) * 0.5
                s_ji = s_ji + node_edge_dot(qe_n, ke_e, j0) * 0.5

        if i_both is None:
            i_both = torch.cat([i0, j0])
        s_both = torch.cat([s_ij, s_ji])
        smax = torch.full((BN, self.h), -1e4, device=h.device, dtype=s_both.dtype).scatter_reduce(
            0, i_both[:, None].expand(-1, self.h), s_both, reduce="amax", include_self=True
        )
        a_ij_f = torch.exp(s_ij - smax[i0])
        a_ji_f = torch.exp(s_ji - smax[j0])
        den = scatter_sum(torch.cat([a_ij_f, a_ji_f]), i_both, BN).clamp(min=1e-9)
        a_ij_n = a_ij_f / den[i0]
        a_ji_n = a_ji_f / den[j0]
        a_ij = a_ij_n.to(v.dtype)
        a_ji = a_ji_n.to(v.dtype)

        if cpu_chunk:
            agg = torch.zeros(BN, self.h, self.dh, device=h.device, dtype=v.dtype)
            for s0 in range(0, E, 32768):
                s1 = min(s0 + 32768, E)
                ia, ja = i0[s0:s1], j0[s0:s1]
                evc = ev0[s0:s1]
                ev_ij = evc + ev_dir[s0:s1] if ev_dir is not None else evc
                ev_ji = evc - ev_dir[s0:s1] if ev_dir is not None else evc
                agg.index_add_(0, ia, (v[ja] + ev_ij).view(-1, self.h, self.dh) * a_ij[s0:s1, :, None])
                agg.index_add_(0, ja, (v[ia] + ev_ji).view(-1, self.h, self.dh) * a_ji[s0:s1, :, None])
        else:
            agg = attn_values(v, ev0, ev_dir, a_ij, a_ji, i0, j0)

        m = b["mask0"][..., None].to(h.dtype)
        h = h + self.out(agg.reshape(BN, C)).reshape(B, N, C).to(h.dtype) * m
        h = h + self.ffn(self.norm2(h)).to(h.dtype) * m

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
                def update(e_state, u_n, v_n, att2):
                    ein = torch.cat([
                        e_state,
                        u_n.index_select(0, i0) + u_n.index_select(0, j0),
                        (v_n.index_select(0, i0) - v_n.index_select(0, j0)).abs(),
                        att2,
                    ], dim=-1)
                    return e_state + norm_first(self.e_upd, ein).to(e_state.dtype)

                e_state = light_recompute(self, update, e_state, u_n, v_n, att2)

        return h, e_state


# ---------------------------------------------------------------------------
# 4. Layer1EndpointBlock: Dedicated Two-End Same-Layer-1 Endpoint Aggregation
# ---------------------------------------------------------------------------


def _segmented_attn_pool(
    n_slots: int,
    dst: torch.Tensor,
    score: torch.Tensor,
    node: torch.Tensor,
    edge: torch.Tensor,
    src: torch.Tensor,
    eid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free segmented softmax pooling of the values ``node[src] + edge[eid]`` over ``n_slots`` buckets (float32).

    Returns ``(pooled (n_slots, D) float32, has_any (n_slots,) float32 in {0, 1})``.
    """
    D = node.shape[-1]
    dev = node.device
    if dst.numel() == 0:
        return torch.zeros((n_slots, D), device=dev, dtype=torch.float32), torch.zeros(n_slots, device=dev, dtype=torch.float32)
    sf = score.float()
    smax = torch.full((n_slots,), -1e4, device=dev, dtype=torch.float32).scatter_reduce(
        0, dst, sf, reduce="amax", include_self=True
    )
    w = torch.exp((sf - smax[dst]).clamp(-20.0, 0.0))
    den = scatter_sum(w, dst, n_slots)
    has_any = (den > 1e-8).float()
    alpha = w / den[dst].clamp(min=1e-9)
    out = pool_node_edge(node, edge, alpha, src, eid, dst, n_slots)
    return out, has_any


class Layer1EndpointBlock(nn.Module):
    """Dedicated End-0 / End-1 message passing restricted to true touching endpoints.

    Cures GAT softmax dilution by interior crossing hatches (``kind=4``):
      - Channel A (primary): ``same_l1 & is_ep_touch`` edges, pooled **separately** at End-0 and End-1
        and combined via strictly reversal-invariant ``[0.5*(m0+m1), max(m0,m1), |m0-m1|]`` + 2 end-connectivity flags.
      - Channel B (secondary, lower prior): ``(~same_l1) & is_ep_touch`` edges pooled separately so strokes
        touching a differently-colored fitting/damper still exchange context without diluting same-``layer_1`` joints.
    Zero-initialized output projection -> exact Step-0 parity with E155.
    """

    def __init__(self, dim: int, ep_dim: int = 32, geo_l1_dim: int = 10):
        super().__init__()
        self.dim = int(dim)
        self.ep_dim = int(ep_dim)
        self.qk_dim = 16
        self.norm = nn.LayerNorm(dim)
        self.msg_same = nn.Linear(dim, ep_dim)
        self.msg_cross = nn.Linear(dim, ep_dim)
        self.geo_enc = nn.Linear(geo_l1_dim, ep_dim)
        self.q_same = nn.Linear(dim, self.qk_dim, bias=False)
        self.k_same = nn.Linear(dim, self.qk_dim, bias=False)
        self.k_geo = nn.Linear(geo_l1_dim, self.qk_dim, bias=False)
        self.q_cross = nn.Linear(dim, self.qk_dim, bias=False)
        self.k_cross = nn.Linear(dim, self.qk_dim, bias=False)
        self.fuse = nn.Sequential(
            nn.LayerNorm(4 * ep_dim + 3),
            nn.Linear(4 * ep_dim + 3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.apply(_init_weights)
        _zero_linear(self.fuse[-1])

    def forward(
        self,
        h: torch.Tensor,
        b: dict,
        links,
        geo_l1: torch.Tensor | None,
        ep_meta: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        if links is None or len(links[0]) == 0 or geo_l1 is None or ep_meta is None:
            return h
        B, N, C = h.shape
        BN = B * N
        if BN == 0:
            return h
        i0, j0, _ = links
        same_l1 = ep_meta["same_l1"]
        is_ep = ep_meta["is_ep_touch"]
        # Channel masks / end slots: OpenStroke51 = same visual layer_1 AND endpoint touch; OpenStroke52 passes its own (F284)
        chan_a = ep_meta.get("chan_a")
        chan_a = (same_l1 & is_ep) if chan_a is None else chan_a
        chan_b = ep_meta.get("chan_b")
        chan_b = ((~same_l1) & is_ep) if chan_b is None else chan_b
        i_end0, i_end1 = ep_meta.get("a_i_end0", ep_meta["i_end0"]), ep_meta.get("a_i_end1", ep_meta["i_end1"])
        j_end0, j_end1 = ep_meta.get("a_j_end0", ep_meta["j_end0"]), ep_meta.get("a_j_end1", ep_meta["j_end1"])

        hn = self.norm(h).reshape(BN, C)
        inv_sq = 1.0 / math.sqrt(self.qk_dim)

        # --- Channel A: same_l1 & is_ep_touch, strictly separated by End-0 vs End-1 ---
        same_ep_idx = torch.nonzero(chan_a, as_tuple=False).flatten()
        if same_ep_idx.numel() > 0:
            is_e, js_e = i0[same_ep_idx], j0[same_ep_idx]
            gl_s = geo_l1[same_ep_idx].to(self.geo_enc.weight.dtype)
            ms = self.msg_same(hn)  # (BN, ep_dim)
            gs = self.geo_enc(gl_s).to(ms.dtype)  # (Es, ep_dim)
            qs = self.q_same(hn).float()
            ks = self.k_same(hn).float()
            kg = self.k_geo(gl_s).float()

            def link_scores(qs, ks, kg):
                s_ij = (qs.index_select(0, is_e) * (ks.index_select(0, js_e) + kg)).sum(-1) * inv_sq
                s_ji = (qs.index_select(0, js_e) * (ks.index_select(0, is_e) + kg)).sum(-1) * inv_sq
                return s_ij, s_ji

            s_ij, s_ji = light_recompute(self, link_scores, qs, ks, kg)
            ie0, ie1, je0, je1 = (
                torch.nonzero(m[same_ep_idx], as_tuple=False).flatten() for m in (i_end0, i_end1, j_end0, j_end1)
            )
            dst_parts = [2 * is_e[ie0], 2 * is_e[ie1] + 1, 2 * js_e[je0], 2 * js_e[je1] + 1]
            sc_parts = [s_ij[ie0], s_ij[ie1], s_ji[je0], s_ji[je1]]
            src = torch.cat([js_e[ie0], js_e[ie1], is_e[je0], is_e[je1]])
            eid = torch.cat([ie0, ie1, je0, je1])
            m_2end, has_2end = _segmented_attn_pool(
                2 * BN, torch.cat(dst_parts, dim=0), torch.cat(sc_parts, dim=0), ms, gs, src, eid
            )
            m0 = m_2end[0::2]
            m1 = m_2end[1::2]
            he0 = has_2end[0::2]
            he1 = has_2end[1::2]
        else:
            m0 = torch.zeros((BN, self.ep_dim), device=h.device, dtype=torch.float32)
            m1 = m0
            he0 = torch.zeros(BN, device=h.device, dtype=torch.float32)
            he1 = he0

        # Reversal-invariant End-0 / End-1 fusion
        m_mean = 0.5 * (m0 + m1)
        m_max = torch.maximum(m0, m1)
        m_diff = (m0 - m1).abs()
        end_sum = (he0 + he1)[:, None] * 0.5  # 0, 0.5, or 1.0
        end_both = (he0 * he1)[:, None]       # 1.0 iff BOTH ends connect to same-layer_1

        # --- Channel B: (~same_l1) & is_ep_touch (lower-priority cross-layer_1 endpoint contact) ---
        cross_ep_idx = torch.nonzero(chan_b, as_tuple=False).flatten()
        if cross_ep_idx.numel() > 0:
            ic_e, jc_e = i0[cross_ep_idx], j0[cross_ep_idx]
            gl_c = geo_l1[cross_ep_idx].to(self.geo_enc.weight.dtype)
            mc = self.msg_cross(hn)
            gc = self.geo_enc(gl_c).to(mc.dtype)
            qc = self.q_cross(hn).float()
            kc = self.k_cross(hn).float()
            kgc = self.k_geo(gl_c).float()

            sc_ij = (qc[ic_e] * (kc[jc_e] + kgc)).sum(-1) * inv_sq
            sc_ji = (qc[jc_e] * (kc[ic_e] + kgc)).sum(-1) * inv_sq
            m_cross, has_cross = _segmented_attn_pool(
                BN,
                torch.cat([ic_e, jc_e], dim=0),
                torch.cat([sc_ij, sc_ji], dim=0),
                mc, gc,
                torch.cat([jc_e, ic_e], dim=0),
                torch.arange(len(ic_e), device=h.device).repeat(2),
            )
            has_cross = has_cross[:, None]
        else:
            m_cross = torch.zeros((BN, self.ep_dim), device=h.device, dtype=torch.float32)
            has_cross = torch.zeros((BN, 1), device=h.device, dtype=torch.float32)

        feat = torch.cat([m_mean, m_max, m_diff, m_cross, end_sum, end_both, has_cross], dim=-1)
        upd = self.fuse(feat.to(self.fuse[0].weight.dtype)).reshape(B, N, C)
        return h + upd.to(h.dtype) * b["mask0"][..., None].to(h.dtype)


# ---------------------------------------------------------------------------
# 5. Layer1AffinityNet: Pure Morphology + Visual Style Edge Affinity (0 Confirmation Bias!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _dihedral_morph_features(
    x_raw: torch.Tensor,
    l1_len_share: torch.Tensor,
) -> torch.Tensor:
    """Build 22D strictly dihedral- & reversal-invariant morphology + visual style descriptors (0 PDF layers).

    Never reads ``b["layer"]``, ``layer_stats``, ``h_unet``, or ``z0``; replaces ``(log_bbox_w, log_bbox_h)``
    with ``(max(w, h), min(w, h))`` so 90-degree rotations produce bit-identical features.
    """
    xf = x_raw.float()
    bbw = xf[..., _LOG_BBW_I]
    bbh = xf[..., _LOG_BBH_I]
    return torch.stack([
        xf[..., _LOG_LEN_I] / 5.0,
        torch.maximum(bbw, bbh) / 5.0,
        torch.minimum(bbw, bbh) / 5.0,
        xf[..., _LOG_BBD_I] / 5.0,
        xf[..., _ELONG_I],
        xf[..., _FILL_RATIO_I],
        xf[..., _DIR_COH_I],
        xf[..., _LOG_NSEG_I] / 4.0,
        xf[..., _FRAC_L_I],
        xf[..., _FRAC_C_I],
        xf[..., _FRAC_RE_I],
        xf[..., _FRAC_QU_I],
        xf[..., _CLOSED_ENDS_I],
        xf[..., TYPE_COLS[0]],
        xf[..., TYPE_COLS[1]],
        xf[..., TYPE_COLS[2]],
        xf[..., LOG_WIDTH].clamp(0.0, 5.0) / 3.0,
        xf[..., HAS_STROKE],
        xf[..., HAS_FILL],
        xf[..., _CLOSE_PATH_I],
        xf[..., _DASHED_I],
        l1_len_share.clamp(0.0, 1.0),
    ], dim=-1)


class Layer1AffinityNet(nn.Module):
    """Predict pairwise edge affinity ``a_ij in (0, 1)`` strictly WITHOUT reading ``h_unet`` or ``z0``.

    Eliminates ``OpenStroke49``'s circular confirmation bias (where ``edge_gate(h_i, h_j)`` severed 81.7%
    of true same-``layer_1`` duct-to-duct edges whenever U-Net missed a straight wall). Computes a 32D
    morphology + visual-style embedding ``morph`` strictly from:
      - 22D dihedral-invariant raw geometry + live visual style features
      - ``path_enc_out.detach()`` (pure curve/turning path descriptor)
      - ``topo_feat`` (18D CAD graph topology descriptor)
    and scores every undirected graph edge symmetrically from ``[u_i + u_j, |u_i - u_j|, u_i * u_j,
    geo6, geo_ext6, geo_l1, kind_emb]``.
    """

    def __init__(
        self,
        morph_dim: int = 32,
        path_dim: int = 64,
        topo_dim: int = 18,
        n_kinds: int = 8,
        geo6_dim: int = 6,
        geo_ext_dim: int = 6,
        geo_l1_dim: int = 10,
    ):
        super().__init__()
        self.morph_dim = int(morph_dim)
        self.path_dim = int(path_dim)
        self.topo_dim = int(topo_dim)
        self.geo6_dim = int(geo6_dim)
        self.geo_ext_dim = int(geo_ext_dim)
        self.geo_l1_dim = int(geo_l1_dim)

        in_node = 22 + self.path_dim + self.topo_dim
        self.node_enc = nn.Sequential(
            nn.LayerNorm(in_node),
            nn.Linear(in_node, morph_dim),
            nn.GELU(),
            nn.Linear(morph_dim, morph_dim),
        )
        self.kind_emb = nn.Embedding(n_kinds, 8)
        in_edge = 3 * morph_dim + self.geo6_dim + self.geo_ext_dim + self.geo_l1_dim + 8
        self.aff_mlp = nn.Sequential(
            nn.LayerNorm(in_edge),
            nn.Linear(in_edge, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.apply(_init_weights)

    def forward(
        self,
        b: dict,
        links,
        l1_len_share: torch.Tensor,
        geo6: torch.Tensor | None,
        geo_ext: torch.Tensor | None,
        geo_l1: torch.Tensor | None,
        *,
        path_out: torch.Tensor | None = None,
        topo_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(morph (BN, 32), aff_logit (E,) float32, a_ij (E,) float32)``."""
        B, N = b["mask0"].shape
        BN = B * N
        dev = b["x"].device
        w_dtype = self.node_enc[0].weight.dtype

        parts = [_dihedral_morph_features(b["x"], l1_len_share).reshape(BN, 22)]
        if self.path_dim > 0:
            if path_out is not None:
                parts.append(path_out.detach().float().reshape(BN, self.path_dim))
            else:
                parts.append(torch.zeros((BN, self.path_dim), device=dev, dtype=torch.float32))
        if self.topo_dim > 0:
            if topo_feat is not None:
                parts.append(topo_feat.detach().float().reshape(BN, self.topo_dim))
            else:
                parts.append(torch.zeros((BN, self.topo_dim), device=dev, dtype=torch.float32))

        node_in = torch.cat(parts, dim=-1).to(w_dtype)
        mask_f = (b["mask0"].reshape(BN, 1) > 0).to(w_dtype)
        morph = self.node_enc(node_in) * mask_f  # (BN, morph_dim)

        if links is None or len(links[0]) == 0:
            empty = torch.zeros(0, device=dev, dtype=torch.float32)
            return morph, empty, empty

        i0, j0, k0 = links
        E = len(i0)
        kc = k0.clamp(0, self.kind_emb.num_embeddings - 1)
        g6 = geo6.to(w_dtype) if geo6 is not None else morph.new_zeros((E, self.geo6_dim))
        ge = geo_ext.to(w_dtype) if geo_ext is not None else morph.new_zeros((E, self.geo_ext_dim))
        gl = geo_l1.to(w_dtype) if geo_l1 is not None else morph.new_zeros((E, self.geo_l1_dim))
        ke = self.kind_emb(kc).to(w_dtype)

        cpu_chunk = (not torch.is_grad_enabled()) and (dev.type == "cpu") and (E > 32768)
        if cpu_chunk:
            aff_logit = torch.empty(E, device=dev, dtype=torch.float32)
            for s0 in range(0, E, 32768):
                s1 = min(s0 + 32768, E)
                ia, ja = i0[s0:s1], j0[s0:s1]
                mi, mj = morph[ia], morph[ja]
                ein = torch.cat([mi + mj, (mi - mj).abs(), mi * mj, g6[s0:s1], ge[s0:s1], gl[s0:s1], ke[s0:s1]], dim=-1)
                aff_logit[s0:s1] = self.aff_mlp(ein).squeeze(-1).float()
        else:
            def score(morph, ke):
                mi, mj = morph.index_select(0, i0), morph.index_select(0, j0)
                ein = torch.cat([mi + mj, (mi - mj).abs(), mi * mj, g6, ge, gl, ke], dim=-1)
                return norm_first(self.aff_mlp, ein).squeeze(-1).float()

            aff_logit = light_recompute(self, score, morph, ke)

        a_ij = torch.sigmoid(aff_logit)
        return morph, aff_logit, a_ij


def l1_affinity_loss(
    last_l1_affinity: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    b: dict,
    z0: torch.Tensor | None = None,
    bg_hard_thr: float = 0.5,
) -> torch.Tensor:
    """Automatic foreground-boundary affinity loss with 2x focus on same-``layer_1`` edges (0 extra labels!).

    Evaluated on all valid graph edges touching at least one foreground stroke (``y_i > 0 | y_j > 0``):
      - ``target = 1.0`` when both strokes are foreground (e.g. straight duct wall <-> elbow/divider)
      - ``target = 0.0`` when one stroke is foreground and the other is background (e.g. monochrome wall contact)
    Balances positive and negative weighted boundary mass 50/50 without any GPU->CPU synchronization.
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
        # OpenStroke54-Poly (F291) / OpenStroke58-Line (F305): background-background links where the stage-1 foreground
        # score of either end is already high get target 0 (works for both binary (B,N) and multi-class (B,N,C)!),
        # so belief does not spread along background dim chains, table frames, parking stripes, or grille slats.
        z0f = z0.detach().float()
        b0 = (torch.logsumexp(z0f[..., 1:], dim=-1) - z0f[..., 0]) if z0f.ndim == 3 else z0f
        hi = torch.sigmoid(b0).reshape(B * N) >= bg_hard_thr
        active = active | (m[i0] & m[j0] & ~yi & ~yj & (hi[i0] | hi[j0]))
    gl = aff_logit[active].float()
    tgt = (yi[active] & yj[active]).float()
    w_e = torch.where(same_l1[active], torch.full_like(tgt, 2.0), torch.ones_like(tgt))
    per = F.binary_cross_entropy_with_logits(gl, tgt, reduction="none") * w_e
    w_pos = (w_e * tgt).sum()
    w_neg = (w_e * (1.0 - tgt)).sum()
    has_pos = w_pos > 0.5
    has_neg = w_neg > 0.5
    both = has_pos & has_neg
    loss_both = 0.5 * (per * tgt).sum() / w_pos.clamp(min=1.0) + 0.5 * (per * (1.0 - tgt)).sum() / w_neg.clamp(min=1.0)
    loss_one = per.sum() / (w_pos + w_neg).clamp(min=1.0)
    return aff_logit.sum() * 0.0 + torch.where(both, loss_both, torch.where(has_pos | has_neg, loss_one, per.sum() * 0.0))


# ---------------------------------------------------------------------------
# 6. Layer1BeliefRefiner: K-Step Iterative Denoising Scalar Belief Propagation
# ---------------------------------------------------------------------------


class Layer1BeliefRefiner(nn.Module):
    """K-step CRF / Correct-and-Smooth iterative scalar belief refiner over visual ``layer_1`` & true endpoints.

    Cures warm-start exposure bias via training-only structured **Stochastic Belief Masking**
    (``belief_mask_p = 0.50``), while maintaining exact Step-0 eval parity (zero-init ``step_out``
    and ``belief_to_h``). Operates on 1D scalar beliefs (< 1 ms/batch on GPU, 0 CPU<->GPU syncs) using:
      1. Same-``layer_1`` 2-End Belief (6D: symmetric mean/max/min across End-0 and End-1)
      2. Cross-``layer_1`` EP Belief (2D)
      3. Interior T-junction Belief (2D)
      4. Unbiased Geometric Same-``layer_1`` EP-CC Leave-One-Out Belief (3D via Shiloach-Vishkin CC)
      5. Whole-Window Visual ``layer_1`` Cohort Leave-One-Out Belief (3D) + impurity/dominance context (12D)
    """

    def __init__(
        self,
        dim: int,
        morph_dim: int = 32,
        steps: int = 6,
        sv_iters: int = 16,
        belief_mask_p: float = 0.50,
    ):
        super().__init__()
        self.dim = int(dim)
        self.morph_dim = int(morph_dim)
        self.steps = int(steps)
        self.sv_iters = int(sv_iters)
        self.belief_mask_p = float(belief_mask_p)

        self.morph_ctx = nn.Linear(morph_dim, 8)
        # Per-step input: [b_cl(1), b_in_cl(1), p_t(1), same_2end(6), cross_ep(2), tee(2), cc_loo(3), l1_loo(3), node_ctx(12)] = 31D
        self.step_mlp = nn.Sequential(
            nn.LayerNorm(31),
            nn.Linear(31, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.step_out = nn.Linear(64, 2)  # (delta_raw, gate_raw) — zero-init -> exact Step-0 parity!
        self.belief_to_h = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, dim),
        )
        self.apply(_init_weights)
        _zero_linear(self.step_out)
        _zero_linear(self.belief_to_h[-1])

    @torch.no_grad()
    def _apply_belief_masking(
        self,
        b0: torch.Tensor,
        b: dict,
        sid: torch.Tensor,
        S: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Training-only structured denoising masking on ``b0`` (never mutates ``last_stage1_logit``)."""
        B, N = b0.shape
        dev = b0.device
        mask = b["mask0"] > 0
        y = b["label"] > 0

        # 1. Monochrome layer_1 cohort collapse on 20% of windows -> prevents monochrome Val13/VNG-2 over-reliance
        sid_eff = sid
        S_eff = S
        if S > 1:
            mono = torch.rand(B, device=dev) < 0.20
            sid_eff = torch.where(mono[:, None], torch.zeros_like(sid), sid)

        if self.belief_mask_p <= 0.0:
            return b0, sid_eff, S_eff

        trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]  # (B, 1)
        is_straight = (b["x"][..., _FRAC_C_I].float() < 0.05)

        # 2. Structured positive drops (simulates U-Net missing straight duct walls / whole Duct instances)
        pos_m = y & mask & trig
        u_tok = torch.rand((B, N), device=dev)
        # Preferentially drop straight walls (0.45) over curved elbows (0.20) to mimic real OOD wall drops
        p_wall = torch.where(is_straight, torch.full_like(u_tok, 0.45), torch.full_like(u_tok, 0.20))
        drop_wall = pos_m & (u_tok < p_wall)

        if "oinst" in b and b["oinst"] is not None:
            mode_inst = (torch.rand(B, device=dev) < 0.50)[:, None]  # 50% wall-drop, 50% whole-instance drop
            oinst = b["oinst"].to(torch.int64)
            rmult = (torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1)
            radd = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
            h_inst = ((oinst.clamp(min=0) * rmult + radd) & 1023).float() / 1024.0
            drop_inst = pos_m & (oinst >= 0) & (h_inst < 0.30)
            drop_pos = torch.where(mode_inst, drop_inst, drop_wall)
        else:
            drop_pos = drop_wall

        fake_neg = -4.5 + 4.0 * torch.rand((B, N), device=dev, dtype=torch.float32)  # Uniform(-4.5, -0.5)

        # 3. Hard-negative FP spikes (3% bg, 5% closed small boxes/louvers) -> teaches FP suppression!
        is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
        neg_m = (~y) & mask & trig
        p_fp = torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.025))
        spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)
        fake_pos = 0.5 + 3.0 * torch.rand((B, N), device=dev, dtype=torch.float32)  # Uniform(+0.5, +3.5)

        b_in = torch.where(drop_pos, fake_neg, torch.where(spike_neg, fake_pos, b0))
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
        B, N = b["mask0"].shape
        BN = B * N
        dev = z0.device
        if BN == 0 or self.steps <= 0:
            return z0, z0.new_zeros((B, N, self.dim))

        # Extract scalar foreground belief b0 (B, N) float32 for both binary & multi-class heads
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

        # Whole-window visual layer_1 cohort metadata (Leave-One-Out denominator + dominance/impurity cues)
        l1_key = (sid_eff + torch.arange(B, device=dev, dtype=torch.long)[:, None] * S_eff).reshape(BN)
        l1_len_tot = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, L_u)
        l1_cnt_tot = torch.zeros(B * S_eff, device=dev, dtype=torch.float32).index_add_(0, l1_key, mf)
        win_len = (b["length"].float().clamp(min=1e-3) * mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-3)
        win_cnt = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        l1_page_len_share = (l1_len_tot[l1_key].reshape(B, N) / win_len).clamp(0.0, 1.0).reshape(BN)
        l1_cnt_share = (l1_cnt_tot[l1_key].reshape(B, N) / win_cnt).clamp(0.0, 1.0).reshape(BN)
        l1_other_len = (l1_len_tot[l1_key] - L_u).clamp(min=0.0)
        l1_has_other = (l1_other_len > 1e-3).float()

        # Unbiased geometric same-layer_1 EP connected components (built strictly from morphology a_ij!)
        has_edges = links is not None and len(links[0]) > 0 and ep_meta is not None
        if has_edges:
            i0, j0, _ = links
            same_l1 = ep_meta["same_l1"]
            is_ep = ep_meta["is_ep_touch"]
            # OpenStroke51 channels unless OpenStroke52 passes its own (F284); the EP-CC keeps the same-layer_1 rule in both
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

            # Pre-index compact edge subsets for the 3 scalar belief channels (avoids full-E scatter every step!)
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
                se_dst = se_src = se_wt = None
                den_2e = None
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

        # 12D static node morphology + impurity context
        m_ctx = self.morph_ctx(morph.to(self.morph_ctx.weight.dtype)).float()  # (BN, 8)
        node_ctx = torch.cat([
            m_ctx,
            l1_page_len_share[:, None],
            l1_cnt_share[:, None],
            (torch.log1p(cc_cnt_tot[cc_root]) / 5.0)[:, None],
            (torch.log1p(deg_node) / 3.0)[:, None],
        ], dim=-1)  # (BN, 12)

        w_step_dtype = self.step_mlp[0].weight.dtype
        b_t = b_in
        zeros_bn = torch.zeros(BN, device=dev, dtype=torch.float32)

        for _ in range(self.steps):
            p_t = torch.sigmoid(b_t) * mf
            hi_t = torch.sigmoid((b_t - 1.5) * 2.0) * mf
            b_cl = b_t.clamp(-8.0, 8.0) * 0.25

            # (1) Same-layer_1 2-End Belief (6D, strictly reversal-invariant)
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

            # (2) Cross-layer_1 EP Belief (2D)
            if ce_i is not None:
                num_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_ce.index_add_(0, ce_i, ce_w * p_t[ce_j])
                num_ce.index_add_(0, ce_j, ce_w * p_t[ce_i])
                p_cross = torch.where(den_ce > 1e-6, num_ce / den_ce.clamp(min=1e-6), zeros_bn)
            else:
                p_cross = zeros_bn

            # (3) Interior T-junction Belief (2D)
            if te_i is not None:
                num_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_te.index_add_(0, te_i, te_w * p_t[te_j])
                num_te.index_add_(0, te_j, te_w * p_t[te_i])
                p_tee = torch.where(den_te > 1e-6, num_te / den_te.clamp(min=1e-6), zeros_bn)
            else:
                p_tee = zeros_bn

            # (4) Unbiased Geometric Same-layer_1 EP-CC LOO Belief (3D)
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

            # (5) Whole-Window Visual layer_1 Cohort LOO Belief (3D)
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

            dg = self.step_out(self.step_mlp(step_in.to(w_step_dtype))).float()
            delta = 2.0 * torch.tanh(dg[:, 0] * 0.5) * torch.sigmoid(dg[:, 1])
            b_t = b_t + delta * mf

        # Zero-init belief-to-feature feedback for edge_mlp & group_head (exact Step-0 parity!)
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
# 7. Full OpenStroke51 Backbone
# ---------------------------------------------------------------------------


class OpenStroke51(OpenStroke48):
    """OpenStroke51: Layer-1 Visual Affinity + Exact True-Endpoint Two-End GAT + Iterative Belief Refiner.

    Inherits directly from ``OpenStroke48`` (``E155`` clean trunk — deliberately excluding v49's
    ``cc_v49`` / ``style_v49`` / ``poly_tee_v49`` / ``img_hi_v49`` / ``page_gate``). Guarantees
    exact Step-0 warm-start equivalence (``atol <= 1e-5``) from ``OpenStroke48`` (``E155``) checkpoints
    and clean warm-start compatibility from ``OpenStroke41..49``.
    """

    def __init__(
        self,
        n_features: int,
        *args,
        exact_ep_v51: bool = True,
        l1_ep_gat: bool = True,
        l1_belief_v51: bool = True,
        style_drop_p: float = 0.25,
        belief_mask_p: float = 0.50,
        belief_steps: int = 6,
        **kwargs,
    ):
        super().__init__(n_features, *args, style_drop_p=style_drop_p, **kwargs)
        self.exact_ep_v51 = bool(exact_ep_v51)
        self.l1_ep_gat = bool(l1_ep_gat)
        self.l1_belief_v51 = bool(l1_belief_v51)
        self.belief_mask_p = float(belief_mask_p)
        self.belief_steps = int(belief_steps)

        d0 = int(self.config["dims"][0])
        n_edge_kinds = 16 if bool(self.config.get("facing_edges", False)) else 8
        n_edge_geo = 6 if bool(self.config.get("edge_style", False)) else 4
        gat_heads = max(min(4, d0 // 4), 1) if d0 < 16 else 4

        # 1. Upgrade ImageBranchV48 -> ImageBranchV51 (exact weight copy + zero-init proj_true_ep_*)
        if self.exact_ep_v51 and self.img is not None and bool(self.config.get("img_fpn", False)):
            old_img = self.img
            self.img = ImageBranchV51(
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
                exact_ep_v51=True,
            )
            self.img.load_state_dict(old_img.state_dict(), strict=False)

        # 2. Upgrade GraphAttentionV48 -> GraphAttentionV51 (exact weight copy + zero-init geo_l1_b/v)
        if self.exact_ep_v51 and len(self.gat) > 0:
            new_gat = nn.ModuleList()
            for old_ga in self.gat:
                ga51 = GraphAttentionV51(
                    d0,
                    heads=gat_heads,
                    n_kinds=n_edge_kinds,
                    geo_dim=n_edge_geo,
                    edge_geo_v2=self.edge_geo_v2,
                    edge_evol=self.edge_evol,
                    edge_dim=self.edge_dim,
                    geo_l1_dim=10,
                )
                ga51.load_state_dict(old_ga.state_dict(), strict=False)
                new_gat.append(ga51)
            self.gat = new_gat

        # 3. Dedicated Two-End Same-Layer-1 Endpoint Aggregation Block (zero-init)
        self.l1_ep_blk = Layer1EndpointBlock(d0, ep_dim=32, geo_l1_dim=10) if self.l1_ep_gat else None

        # 4. Unbiased Morphology + Visual-Style Affinity Net + Iterative Denoising Belief Refiner (zero-init)
        if self.l1_belief_v51:
            path_dim = d0 if self.path_enc is not None else 0
            topo_dim = int(self.topo_mlp[0].in_features) if self.topo_mlp is not None else 0
            self.l1_aff = Layer1AffinityNet(
                morph_dim=32,
                path_dim=path_dim,
                topo_dim=topo_dim,
                n_kinds=n_edge_kinds,
                geo6_dim=n_edge_geo,
                geo_ext_dim=6 if self.edge_geo_v2 else 0,
                geo_l1_dim=10,
            )
            self.belief_refiner = Layer1BeliefRefiner(
                dim=d0,
                morph_dim=32,
                steps=self.belief_steps,
                sv_iters=16,
                belief_mask_p=self.belief_mask_p,
            )
        else:
            self.l1_aff = None
            self.belief_refiner = None

        self.last_stage1_logit: torch.Tensor | None = None
        self.last_l1_affinity: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        self.config.update(
            arch="openstroke51-poly",
            exact_ep_v51=self.exact_ep_v51,
            l1_ep_gat=self.l1_ep_gat,
            l1_belief_v51=self.l1_belief_v51,
            style_drop_p=float(style_drop_p),
            belief_mask_p=self.belief_mask_p,
            belief_steps=self.belief_steps,
        )

    def _rescue_inputs(self, b: dict, links, link_geo, link_ext, geo_l1, ep_meta):
        """(links, geo6, geo_ext, geo_l1, ep_meta) of the rescue blocks: the shared graph's (OpenStroke51 / 52)."""
        return links, link_geo, link_ext, geo_l1, ep_meta

    def _after_trunk(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        """Hook between the U-Net decoder and the graph blocks (OpenStroke55 adds drawing-order context here)."""
        return h

    def _junction_geometry(self, b: dict, links):
        """Link geometry + endpoint metadata of the batch's links (OpenStroke52 adds its end-contact channels, F284)."""
        return directed_junction_geometry_v51(b, links[0], links[1], links[2], b["x"], style=self.edge_style)

    def forward(self, b: dict) -> torch.Tensor:
        self._shift = int(torch.randint(0, 4, (1,))) if self.training and self.shuffle_orders else 0
        x = ((b["x"] - self.feat_mean) / self.feat_std).clamp(-10, 10) * self.feat_keep
        h = self.embed(x, b["pts"])
        path_out = None
        if self.path_enc is not None:
            path_out = self.path_enc(b["pts"], b["mask0"])
            h = h + path_out.to(h.dtype)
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
        ck_max = grad_ckpt_max_on(self)
        if self.img is not None:
            h = h + maybe_checkpoint(ck_max, self.img, b).to(h.dtype)
        t_feat = None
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
                h = maybe_checkpoint(
                    ck_max, blk, h, pos, mask, perm,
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
                h = maybe_checkpoint(
                    ck_max, blk, h, pos, mask, perm,
                    grp if l == 0 else None, g if l == 0 else None, n_grp if l == 0 else None,
                    all_valid=av, id_perm=(l == 0 and k == 0), patch_info=sdpa_splits.get((l, k)),
                )
                bi += 1

        h = self._after_trunk(h, b)   # OpenStroke55 (F293): drawing-order context on the level-0 tokens; identity before v55

        for rb in self.rel:
            if "edges" in b:
                h = rb(h, b, b["x"])

        need_links = (
            len(self.gat) > 0
            or self.edge_mlp is not None
            or self.continuation is not None
            or self.comp_ctx is not None
            or self.topo_diff is not None
            or self.l1_ep_blk is not None
            or self.l1_aff is not None
        )
        links = flat_links(b) if need_links else None
        link_geo = link_ext = link_dir = geo_l1 = ep_meta = e_state = None
        ck = grad_ckpt_on(self)
        if links is not None:
            if self.exact_ep_v51 or self.l1_ep_blk is not None or self.l1_aff is not None:
                link_geo, link_ext, link_dir, geo_l1, ep_meta = self._junction_geometry(b, links)
                if not self.edge_geo_v2:
                    link_ext = link_dir = None
            elif self.edge_geo_v2:
                link_geo, link_ext, link_dir = directed_junction_geometry(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            else:
                link_geo = edge_geometry(b, links[0], links[1], b["x"], style=self.edge_style)
            if self.edge_init is not None:
                geo_sym = torch.cat([link_geo, link_ext], dim=-1) if link_ext is not None else link_geo
                e_state = self.edge_init(links[2], geo_sym)
        # rescue blocks (endpoint block, affinity, belief refiner): the same links unless OpenStroke53 widens them (F289)
        r_links, r_geo, r_ext, r_geo_l1, r_meta = self._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)

        i_both = kind0_c = None
        if links is not None and len(links[0]) > 0 and len(self.gat) > 0:
            i_both = torch.cat([links[0], links[1]])
            kind0_c = links[2].clamp(0, self.gat[0].kind_b.num_embeddings - 1)

        mid = len(self.gat) // 2
        ck_gat = grad_ckpt_gat_on(self)
        for idx_g, ga in enumerate(self.gat):
            if isinstance(ga, GraphAttentionV51):
                h, e_state = maybe_checkpoint(
                    ck_gat, ga, h, b, b["x"], links,
                    geo=link_geo, geo_ext=link_ext, geo_dir=link_dir, geo_l1=geo_l1,
                    e_state=e_state, i_both=i_both, kind0_c=kind0_c,
                )
            else:
                h, e_state = maybe_checkpoint(
                    ck_gat, ga, h, b, b["x"], links,
                    geo=link_geo, geo_ext=link_ext, geo_dir=link_dir,
                    e_state=e_state, i_both=i_both, kind0_c=kind0_c,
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

        if self.topo_diff is not None:
            h = maybe_checkpoint(ck, self.topo_diff, h, b, links, geo6=link_geo, geo_dir=link_dir, e_state=e_state)

        # Dedicated Two-End Same-Layer-1 Endpoint Aggregation (zero-init -> exact Step-0 parity)
        if self.l1_ep_blk is not None:
            h = maybe_checkpoint(ck, self.l1_ep_blk, h, b, r_links, r_geo_l1, r_meta)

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

        # Stage-1 local logit (anchored cleanly in Trainer by 0.35 * main_loss(z0))
        z0 = self.head(h)[..., 0] if self.stroke_classes == 1 else self.head(h)
        self.last_stage1_logit = z0
        self.last_l1_affinity = None

        # Stage-2 Unbiased Layer-1 Affinity + Iterative Denoising Belief Refiner
        aff_logit = None
        if self.l1_aff is not None and self.belief_refiner is not None:
            B_cur, N_cur = b["mask0"].shape
            sid, S = live_visual_style_ids(b["x"], b["length"], b["mask0"], max_styles=128)
            with torch.no_grad():
                m_f = (b["mask0"] > 0).float()
                L_f = b["length"].float().clamp(min=1e-3) * m_f
                l1_k = (sid + torch.arange(B_cur, device=h.device, dtype=torch.long)[:, None] * S).reshape(-1)
                l1_ltot = torch.zeros(B_cur * S, device=h.device, dtype=torch.float32).index_add_(0, l1_k, L_f.reshape(-1))
                w_ltot = L_f.sum(dim=1, keepdim=True).clamp(min=1e-3)
                l1_share = (l1_ltot[l1_k].reshape(B_cur, N_cur) / w_ltot).clamp(0.0, 1.0)
            morph, aff_logit, a_ij = maybe_checkpoint(
                ck, self.l1_aff, b, r_links, l1_share, r_geo, r_ext, r_geo_l1,
                path_out=path_out, topo_feat=t_feat,
            )
            if r_links is not None and len(r_links[0]) > 0 and r_meta is not None:
                self.last_l1_affinity = (aff_logit, r_links[0], r_links[1], r_meta["same_l1"], r_meta["is_ep_touch"])
            logit, h_delta = maybe_checkpoint(
                ck, self.belief_refiner, z0, b, r_links, a_ij, r_meta, morph, sid, S, stroke_classes=self.stroke_classes
            )
            h = h + h_delta.to(h.dtype) * b["mask0"][..., None].to(h.dtype)
        else:
            logit = z0

        # Object heads AFTER belief refinement (still bit-identical to E155 at Step 0 since h_delta == 0!)
        self.last_edge = None
        if self.edge_mlp is not None and links is not None:
            self.last_edge = (
                self.edge_mlp(h, b, b["x"], links, geo=link_geo, geo_ext=link_ext, e_state=e_state),
                links[0],
                links[1],
            )
        self.last_h = h if self.group_head is not None else None
        if self.continuation is not None:
            logit = self.continuation(h, logit, links, link_geo)
        self.last_piece = self.piece(h, logit, b) if self.piece is not None and "pc_tok" in b else None
        self._v62_ctx = {"links": links, "e_state": e_state, "r_ext": r_ext, "r_geo_l1": r_geo_l1, "aff_logit": aff_logit}
        try:
            logit = self._after_belief(h, logit, b, r_links, r_meta)
        finally:
            self._v62_ctx = None
        return logit

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        """Hook for post-refiner object-centric stages (OpenStroke61+); identity by default."""
        return logit
