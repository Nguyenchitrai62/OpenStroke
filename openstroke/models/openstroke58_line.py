"""OpenStroke58-Line: Task-Specialized 1D Pipe/Wire Network Architecture (FIRE / PLUMBING / RC / ELC) with
Dual-Channel Foreground-Protected Belief Refinement & Hierarchical Recall-Floor Loss (F305 / H194).

Research card: ``docs/OPENSTROKE58_LINE.md`` (hypothesis ``H194``, finding ``F305``).

YOLO-style task-variant family sharing one unified 17.5M CAD backbone:
  - ``openstroke58-poly`` (alias ``openstroke-poly``, legacy ``openstroke58``): 2D polygon / block objects
    (HVAC ducts, fittings, grilles, ELC/ELV cable trays).
  - ``openstroke58-line`` (alias ``openstroke-line``): 1D pipe & wire networks (starting with 3-class FIRE
    ``other / main / branch``, directly supporting binary or K-class PLUMBING, RC, and ELC/ELV wires).

Root-cause diagnosis of E162 (``OpenStroke49`` on ``fire_3cls_v5``, Val13 raw ``pipe F2=0.957``, ``main F2=0.882``,
``branch F2=0.927``, post-processed ``Line F2=0.9514``, ``worst page=0.8286``):

  1. **85%+ of ALL Val13 FN (`9,539 pt`) are same-style dashed/connected pipes missed by stage-1 alone**:
     - ``99.6%`` of FN is ``model_miss`` (not post-processing). The top miss page (``53%`` of Val FN) consists of
       249 dashed branch segments (median gap ``3.36 pt``, q90 ``6.84 pt``) that share 100% identical visual style
       with picked TP pipes, drowned to ``p ~ 0.011`` because 74% of that pen on the sheet is non-fire background.
     - Remaining top FN pages are 77–100% within ``15 pt`` of TP with 100% identical visual style, stuck at
       ``p = 0.015–0.057``. ``OpenStroke49`` lacked ``Layer1EndpointBlock``, ``Layer1AffinityNet``, and
       ``Layer1BeliefRefiner`` to rescue connected same-style dashes/runs.
  2. **64% of ALL Val13 FP (`5,639 / 8,800 pt`) are repeated CAD dimension chains & table/frame lines**:
     - Drawn in the exact same ``(width, black)`` pen as pipes (0–2.7% touching GT). ``OpenStroke49`` lacked
       ``CongruentTemplateContext``, live ``tpl_belief_v58`` LOO template suppression inside the refiner,
       multi-class ``aff_bg_pairs`` background-link supervision, and synthetic ``neg_dims`` training negatives.
  3. **Hard Worst-Case Recall Guarantee + 62.3% Same-Style Main/Branch Ambiguity**:
     - On ``76 / 122`` (``62.3%``) of FIRE pages, ``main`` and ``branch`` share the EXACT SAME visual style
       (width + color), and E162 suffers ``10,066 pt`` raw class confusion with a ``10x`` bias toward ``branch``
       (``9,105 pt`` main->branch vs ``917 pt`` branch->main).
     - Meanwhile, ``Layer1BeliefRefinerV58`` only refines a scalar ``fg`` delta (leaving ``z_main - z_branch``
       100% frozen), and flat 3-class CE couples ``main/branch`` uncertainty into ``other``.

Four targeted, zero-data-rebuild upgrades preserving **100% of E162's 762 weights & exact Step-0 parity (< 1e-5)**:

  1. **Unified v49 + v58 1D Trunk (`OpenStroke58Line`)**:
     - Keeps E162's ``StyleGlobalV49`` (2-prototype impurity gate + 6D whole-page context + ``PageGate``),
       ``LearnedComponentBridgeV49`` (FAGCN edge-gated CC + ``fg_boundary_loss``), ``directed_junction_geometry_v49``
       (exact 16-pt polyline T-junction geometry), and ``cad_hi`` stride-2 stem verbatim, PLUS adds zero-init
       ``proj_hi_tep`` (stride-2 at exact recovered true endpoints), ``CongruentTemplateContext``,
       ``GraphAttentionV51``, ``Layer1EndpointBlock``, ``Layer1AffinityNet`` (with fixed multi-class ``aff_bg_pairs``),
       and ``directed_junction_geometry_v58_line`` (style-separated ``chan_a`` / ``chan_b`` including ``kind & 2``
       collinear dash-gap links up to 24 pt and closed-ribbon half-perimeter contacts).
  2. **Dual-Channel Foreground-Protected Belief Refiner (`LineBeliefRefinerV58`, +~3.6K new params, zero-init)**:
     - **Channel 1 (`b_pipe`, 6 steps)**: Any-pipe foreground log-odds with balanced 50/50 window gradient
       (``bal_grad_v58``), wide ``fake_neg ~ Uniform(-7.5, -0.5)``, 1D connected-run & random-dash masking, and
       live Congruent Template LOO Belief (``tpl_step``).
     - **Channel 2 (`u_role`, 6 steps, shared across foreground classes `1..C-1`)**: Conditional role log-probs
       propagated strictly through ``a_ij * p_pipe_j``-weighted 2-End same-style, cross-style contact, T-junction,
       EP-CC LOO, and style-cohort LOO channels, trained with 35% stochastic role-flip corruption on ``trig`` windows.
     - **Exact Foreground-Invariant Reconstruction**:
       ``z_bg = z0[..., :1]``, ``z_fg = z_bg + b_final[..., None] + (u_t - logsumexp(u_t))``.
       Guarantees BOTH ``z_final == z0`` (< 1e-6) at Step 0 AND ``P(pipe) = 1 - softmax(z_final)[..., 0] == sigmoid(b_final)``
       IDENTICALLY regardless of any ``main`` vs ``branch`` ambiguity (worst-case safety guarantee!).
  3. **Hierarchical Recall-Floor Loss (`hierarchical_line_loss`)**:
     - Decouples ``0.65 * L_pipe`` (any-pipe binary BCE with recall-biased ``pos_weight >= 3.5`` + soft-length
       binary Lovasz + top-32 negative-window FP suppression) from ``0.35 * L_role`` (masked conditional CE +
       conditional Lovasz strictly on ``y > 0`` with balanced foreground class weights). Because ``L_role`` is
       shift-invariant in ``z_fg``, its gradient w.r.t. ``z_pipe`` is identically zero — sub-class confusion can
       NEVER drag down any-pipe recall!
  4. **1D Data Augmentations (`neg_dims=0.35` + pipe background-style collision)**:
     - Synthetic same-pipe-style CAD dimension chains (with extension bars & 45-deg ticks) and repeated parallel
       table/frame grids (``inject_neg_dims_and_frames``) + increased background-style collision in ``restyle_robust``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import FILL, HAS_FILL, HAS_STROKE, LEVEL_CELLS, LOG_WIDTH, STROKE
from .image_branch import _proj_map, _sample_ep, _sample_mean, render, render_multi
from .openstroke2 import (
    _lovasz_grad,
    compute_graph_topo,
    edge_geometry,
    flat_links,
    gather_tokens,
    link_context,
    lovasz_sigmoid_batch,
    precompute_sdpa_splits,
    topo_mode_of,
)
from .openstroke48 import (
    _init_weights,
    _zero_linear,
    directed_junction_geometry,
    live_visual_style_ids,
)
from .openstroke49 import (
    LearnedComponentBridgeV49,
    StyleGlobalV49,
    directed_junction_geometry_v49,
)
from .openstroke51 import (
    _CLOSED_ENDS_I,
    _FRAC_C_I,
    GraphAttentionV51,
    exact_endpoints_from_pts,
    grad_ckpt_gat_on,
    grad_ckpt_on,
    maybe_checkpoint,
    shiloach_vishkin_cc,
)
from .openstroke57 import (
    ImageBranchV57,
    live_congruent_template_ids,
)
from .openstroke58 import (
    OPENSTROKE58_ARCH,
    OS58_NEW_PARAM_PREFIXES,
    OS58_OPTIONAL_PREFIXES,
    Layer1BeliefRefinerV58,
    OpenStroke58,
    directed_junction_geometry_v58,
)

#: Architecture switches defining OpenStroke58-Line in ``openstroke.models.ARCHS``.
OPENSTROKE58_LINE_ARCH = {
    **OPENSTROKE58_ARCH,
    "obj_complete": False,
    "poly_tee_v49": True,
    "img_hi_v49": True,
    "style_v49": True,
    "cc_v49": True,
    "page_gate": True,
    "style_drop_p": 0.45,
    "line_refiner_v58": True,
    "hier_line_loss": True,
}

#: Optional state-dict prefixes for seamless warm-start from v48/v49/v54/v57/v58 via ``load_weights(..., new_heads=True)``.
OS58_LINE_OPTIONAL_PREFIXES = (
    *OS58_OPTIONAL_PREFIXES,
    "img.proj_hi_tep.",
    "belief_refiner.role_step.",
    "belief_refiner.role_out.",
)

#: Newly initialized parameter prefixes that receive ``lr_scale = 2.0`` in ``trainer.param_groups``.
OS58_LINE_NEW_PARAM_PREFIXES = (
    *OS58_NEW_PARAM_PREFIXES,
    "img.proj_hi_tep.",
    "belief_refiner.role_step.",
    "belief_refiner.role_out.",
)


# ---------------------------------------------------------------------------
# 1. ImageBranchV58Line: Exact E162 (v49) Stride-2 Parity + Exact True-Endpoint /2 Residual
# ---------------------------------------------------------------------------


class ImageBranchV58Line(ImageBranchV57):
    """Subclass of ``ImageBranchV57`` guaranteeing bit-exact Step-0 parity with ``ImageBranchV49`` (E162)
    while also fusing stride-2 high-res CAD features at exact recovered true endpoints (``proj_hi_tep``, zero-init).

    Preserves 100% of ``ImageBranchV49`` & ``ImageBranchV57`` parameter names verbatim:
      - ``proj_hi_ep`` evaluates on ``g_ep = grid[:, :, (0, -1)]`` when ``hi_ep_from_grid=True`` (EXACT E162 match!),
      - ``proj_hi_tep`` (zero-init, +4.2K params) evaluates on ``g_tep`` (exact recovered true endpoints on ``/2``),
      - ``proj_true_ep_out`` (zero-init) evaluates on ``g_tep`` on ``/4`` FPN.
    All three endpoint readouts use ``[0.5*(f0+f1), |f0-f1|]`` -> strictly path-reversal & dihedral invariant.
    """

    def __init__(
        self,
        dim: int,
        *args,
        img_hi_v57: bool = True,
        hi_dim: int = 32,
        hi_ep_from_grid: bool = True,
        **kwargs,
    ):
        super().__init__(dim, *args, img_hi_v57=img_hi_v57, hi_dim=hi_dim, **kwargs)
        self.hi_ep_from_grid = bool(hi_ep_from_grid)
        if self.img_hi_v57 and self.hi_ep_from_grid:
            self.proj_hi_tep = nn.Linear(2 * hi_dim, dim)
            _zero_linear(self.proj_hi_tep)
        else:
            self.proj_hi_tep = None

    def forward(self, b: dict) -> torch.Tensor:
        if not (self.img_hi_v57 and self.hi_ep_from_grid):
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
        g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2) if (grid.shape[2] >= 2 and n_tok > 0) else None
        if self.ep_img and g_ep is not None:
            ep_map = _proj_map(p, self.proj_ep_map.weight).float()
            f0, f1_ep = _sample_ep(ep_map, g_ep)
            ep_feat = torch.cat([0.5 * (f0 + f1_ep), (f0 - f1_ep).abs()], dim=-1)
            out = out + self.proj_ep_out(ep_feat.to(self.proj_ep_out.weight.dtype)).to(out.dtype)

        g_tep = None
        if grid.shape[2] >= 2 and n_tok > 0:
            ep0_t, ep1_t = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
            abs_ep = torch.stack([ep0_t, ep1_t], dim=2)
            g_tep = (abs_ep * (scale / (S / 2))[:, None, None, None]).clamp(-1, 1)
            if self.exact_ep_v51 and self.proj_true_ep_map is not None:
                tep_map = _proj_map(p, self.proj_true_ep_map.weight).float()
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
            hi_in = hi_in.to(getattr(self.cad_hi, "_orig_mod", self.cad_hi)[0].weight.dtype)
            if use_cl:
                hi_in = hi_in.contiguous(memory_format=torch.channels_last)
            hi_map = self.cad_hi(hi_in).float()
            if getattr(self, "keep_hi_map", False):
                self.last_hi_info = (hi_map.detach().to(torch.float16), scale, S)
            hi_mean = _sample_mean(hi_map, grid)
            out = out + self.proj_hi_out(hi_mean.to(self.proj_hi_out.weight.dtype)).to(out.dtype)
            if g_ep is not None:
                hf0, hf1 = _sample_ep(hi_map, g_ep)
                hi_ep_feat = torch.cat([0.5 * (hf0 + hf1), (hf0 - hf1).abs()], dim=-1)
                out = out + self.proj_hi_ep(hi_ep_feat.to(self.proj_hi_ep.weight.dtype)).to(out.dtype)
            if self.proj_hi_tep is not None and g_tep is not None:
                htf0, htf1 = _sample_ep(hi_map, g_tep)
                hi_tep_feat = torch.cat([0.5 * (htf0 + htf1), (htf0 - htf1).abs()], dim=-1)
                out = out + self.proj_hi_tep(hi_tep_feat.to(self.proj_hi_tep.weight.dtype)).to(out.dtype)

        if self.stroke_context is not None:
            out = out + self.stroke_context(p, b["xy0"], b["pts"], mask, scale, S).to(out.dtype)
        self.last_aux = None
        if need_aux and lab_map is not None:
            k = S // p.shape[-1]
            self.last_aux = (self.aux_head(p), F.max_pool2d(lab_map, k), F.max_pool2d((ink > 0).float(), k))
        return out * mask[..., None]


# ---------------------------------------------------------------------------
# 2. 1D Pipe Junction Geometry: Exact v49 16-pt Polyline T-Junction + v58 Style-Separated Channels
# ---------------------------------------------------------------------------


@torch.no_grad()
def directed_junction_geometry_v58_line(
    b: dict,
    i: torch.Tensor,
    j: torch.Tensor,
    kind: torch.Tensor,
    x_raw: torch.Tensor,
    *,
    style: bool = True,
    poly_tee_v49: bool = True,
):
    """Exact 16-pt polyline T-junction geometry (``v49``) + style-separated 1D rescue channels (``v58``).

    - Uses ``directed_junction_geometry_v49`` for ``(geo6, geo_ext6, geo_dir4)`` when ``poly_tee_v49=True``:
      0.0 pt exact interior T-junction distance along long corridor mains AND exact Step-0 parity with E162!
    - Preserves ``v58``'s ``geo_l1`` and style-separated ``chan_a`` (same-style open ends, collinear dash gaps
      ``kind & 2`` up to 24 pt, and closed-ribbon boundary contacts) vs ``chan_b`` (cross-style contacts) vs
      ``chan_t`` (interior crossings / non-end tees).
    Strictly 8-fold dihedral- and path-reversal-invariant, zero PDF OCG layer usage.
    """
    geo6, geo_ext6, geo_dir4, geo_l1, ep_meta = directed_junction_geometry_v58(b, i, j, kind, x_raw, style=style)
    if poly_tee_v49 and i.numel() > 0:
        geo6, geo_ext6, geo_dir4 = directed_junction_geometry_v49(b, i, j, x_raw, style=style)
    return geo6, geo_ext6, geo_dir4, geo_l1, ep_meta


# ---------------------------------------------------------------------------
# 3. Dual-Channel Foreground-Protected Belief Refiner (LineBeliefRefinerV58)
# ---------------------------------------------------------------------------


class LineBeliefRefinerV58(Layer1BeliefRefinerV58):
    """Dual-Channel Foreground-Protected K-Step Belief Refiner for 1D Pipe/Wire Networks (F305 / H194).

    Extends ``Layer1BeliefRefinerV58`` while preserving 100% of its parameter names verbatim and adding only
    a compact class-shared conditional role refiner (``role_step`` + zero-init ``role_out``, ~3.55K params):

      - **Channel 1 (Any-Pipe Foreground Belief `b_pipe`, 6 steps)**: exact ``Layer1BeliefRefinerV58``
        (balanced 50/50 trunk/refiner window gradient, wide ``fake_neg in [-7.5, -0.5]``, 1D connected-run &
        random-dash masking, template-aware hard-negative FP spikes, and live ``tpl_step`` LOO template guard).
      - **Channel 2 (Conditional Sub-Class Role Belief `u_role`, 6 steps, when `stroke_classes > 1`)**:
        propagates conditional foreground class probabilities ``q_t = softmax(u_t)`` strictly weighted by
        ``a_ij * p_pipe_j`` (so background strokes NEVER pollute ``main`` vs ``branch`` voting!) across:
        2-End same-style (``mean/max/min``), cross-style contact, interior T-junction, same-style EP-CC LOO,
        and whole-window visual style-cohort LOO + ``node_ctx``, trained with 35% stochastic role-flip corruption.
      - **Hard Worst-Case Foreground Recall Guarantee**:
        Reconstructs final logits as ``z_bg = z0[..., :1]``,
        ``z_fg = z_bg + b_final[..., None] + (u_t - logsumexp(u_t, dim=-1, keepdim=True))``.
        Proof: ``logsumexp(z_fg) - z_bg == b_final`` IDENTICALLY -> ``P(pipe) = 1 - softmax(z_final)[..., 0]
        == sigmoid(b_final)`` is 100% mathematically invariant to ANY ``main`` vs ``branch`` uncertainty,
        and at Step 0 (zero-init deltas) ``z_final == z0`` to ``< 1e-6``!
    """

    role_flip_p = 0.35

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
        enable_role_refiner: bool = True,
    ):
        super().__init__(
            dim=dim,
            morph_dim=morph_dim,
            steps=steps,
            sv_iters=sv_iters,
            belief_mask_p=belief_mask_p,
            bal_grad_v58=bal_grad_v58,
            tpl_belief_v58=tpl_belief_v58,
            tpl_drop_p=tpl_drop_p,
        )
        self.enable_role_refiner = bool(enable_role_refiner)
        if self.enable_role_refiner:
            # Per-fg-class input: [u_cl, u_in_cl, q_c, q_se_mean, q_se_max, q_se_min, q_cross, q_tee, q_cc_loo, q_l1_loo, node_ctx(12)] = 22D
            self.role_step = nn.Sequential(
                nn.LayerNorm(22),
                nn.Linear(22, 48),
                nn.GELU(),
                nn.Linear(48, 48),
                nn.GELU(),
            )
            self.role_out = nn.Linear(48, 2)  # (delta_raw, gate_raw) — zero-init -> exact Step-0 parity!
            self.role_step.apply(_init_weights)
            _zero_linear(self.role_out)
        else:
            self.role_step = None
            self.role_out = None

    def _apply_line_belief_masking(
        self,
        b0: torch.Tensor,
        u0: torch.Tensor | None,
        b: dict,
        sid: torch.Tensor,
        S: int,
        cc_root: torch.Tensor,
        t_cnt_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        """Balanced 50/50 window-level trunk gradient + 1D dash/run foreground masking + stochastic role corruption."""
        B, N = b0.shape
        BN = B * N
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
                return b0, u0, sid_eff, S_eff

            trig = (torch.rand(B, device=dev) < self.belief_mask_p)[:, None]  # (B, 1)
            pos_m = y & mask & trig
            u_tok = torch.rand((B, N), device=dev)

            # 2. Structured 1D pipe foreground drops inside trig windows:
            #    - Mode A (50%): random individual dash/segment drop (p=0.45) -> rescues dashed runs (lan_jrp_0913)
            #    - Mode B (50%): connected sub-chain / style-spatial run drop (~35-40%) -> rescues multi-hop runs (lan_fp_0875)
            is_straight = b["x"][..., _FRAC_C_I].float() < 0.05
            p_seg = torch.where(is_straight, torch.full_like(u_tok, 0.45), torch.full_like(u_tok, 0.25))
            drop_seg = pos_m & (u_tok < p_seg)

            has_oinst = "oinst" in b and b["oinst"] is not None
            if has_oinst:
                mode_grp = (torch.rand(B, device=dev) < 0.50)[:, None]
                oinst = b["oinst"].to(torch.int64)
                rmult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
                radd = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
                h_inst = ((oinst.clamp(min=0) * rmult + radd) & 1023).float() / 1024.0
                drop_grp = pos_m & (oinst >= 0) & (h_inst < 0.30)
                drop_pos = torch.where(mode_grp, drop_grp, drop_seg)
            else:
                # 1D line mode: hash connected components / coarse spatial tiles (40 pt) to drop contiguous pipe runs!
                mode_run = (torch.rand(B, device=dev) < 0.50)[:, None]
                rmult = torch.randint(1, 100003, (B, 1), device=dev, dtype=torch.int64) * 2 + 1
                radd = torch.randint(0, 1024, (B, 1), device=dev, dtype=torch.int64)
                # Coarse 64pt spatial tile hash mixed with EP-CC root so parts of long connected pipe networks drop while peers stay alive
                qxy = torch.floor(b["xy0"].float() / 64.0).to(torch.int64)
                tile_k = (qxy[..., 0] * 73856093) ^ (qxy[..., 1] * 19349663) ^ (cc_root.reshape(B, N) * 83492791)
                h_run = (((tile_k & 0x7FFFFFFF) * rmult + radd) & 1023).float() / 1024.0
                drop_run = pos_m & (h_run < 0.38)
                drop_pos = torch.where(mode_run, drop_run, drop_seg)

            # Wide-range fake_neg Uniform(-7.5, -0.5) covers real missed dashed pipes (p ~ 0.01 -> logit ~ -4.5..-6.5)
            fake_neg = (-7.5 + 7.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            # 3. Hard-negative FP spikes Uniform(+0.5, +5.5) (higher rate 8% on repeated CAD template negatives like dim/table lines!)
            is_rep = (t_cnt_k.reshape(B, N) >= 3.5)
            is_closed = b["x"][..., _CLOSED_ENDS_I].float() > 0.5
            neg_m = (~y) & mask & trig
            p_fp = torch.where(is_rep, torch.full_like(u_tok, 0.08), torch.where(is_closed, torch.full_like(u_tok, 0.05), torch.full_like(u_tok, 0.03)))
            spike_neg = neg_m & (torch.rand((B, N), device=dev) < p_fp)
            fake_pos = (0.5 + 5.0 * torch.rand((B, N), device=dev, dtype=torch.float32)).to(b0.dtype)

            b_corrupted = torch.where(drop_pos, fake_neg, torch.where(spike_neg, fake_pos, b0.detach()))

            # 4. Stochastic conditional role corruption on trig windows (35% of positive pipes get flipped/noisy role logits!)
            if u0 is not None:
                K_fg = u0.shape[-1]
                flip_role = pos_m & (torch.rand((B, N), device=dev) < self.role_flip_p)
                # Half flipped (-u0), half random uniform [-3.0, +3.0] -> forces multi-hop hydraulic topology inference!
                use_inv = (torch.rand((B, N, 1), device=dev) < 0.5)
                u_rand = (-3.0 + 6.0 * torch.rand((B, N, K_fg), device=dev, dtype=torch.float32))
                u_fake = torch.where(use_inv, -u0.detach(), u_rand)
                u_fake = u_fake - torch.logsumexp(u_fake, dim=-1, keepdim=True)
                u_corrupted = torch.where(flip_role[..., None], u_fake, u0.detach())
            else:
                u_corrupted = None

        # Balanced window-level routing OUTSIDE torch.no_grad():
        #   - ~trig (50%): 100% pos + 100% neg differentiable straight into trunk (b0, u0)!
        #   -  trig (50%): strictly detached denoising for the refiner!
        b_in = torch.where(trig, b_corrupted, b0)
        u_in = torch.where(trig[..., None], u_corrupted, u0) if (u0 is not None and u_corrupted is not None) else u0
        return b_in, u_in, sid_eff, S_eff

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
        """Returns ``(z_final (same shape as z0), h_delta (B, N, dim))`` with exact foreground invariance."""
        B, N = b["mask0"].shape
        BN = B * N
        dev = z0.device
        if BN == 0 or self.steps <= 0:
            return z0, z0.new_zeros((B, N, self.dim))

        is_mc = stroke_classes > 1 and z0.ndim == 3 and z0.shape[-1] > 1
        if is_mc:
            z0f = z0.float()
            lse_fg = torch.logsumexp(z0f[..., 1:], dim=-1)  # (B, N)
            b0 = lse_fg - z0f[..., 0]                        # (B, N): exact any-pipe log-odds
            u0 = z0f[..., 1:] - lse_fg[..., None]            # (B, N, K_fg): exact conditional log-probs
            K_fg = u0.shape[-1]
        else:
            z0f = z0.float()
            b0 = z0f
            u0 = None
            K_fg = 0

        mask = b["mask0"] > 0
        mask_f = mask.reshape(BN)
        mf = mask_f.float()
        L_u = b["length"].reshape(BN).float().clamp(min=1e-3) * mf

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

        if self.training and "label" in b:
            b_in_2d, u_in_3d, sid_eff, S_eff = self._apply_line_belief_masking(b0, u0, b, sid, S, cc_root, t_cnt_k)
        else:
            b_in_2d, u_in_3d, sid_eff, S_eff = b0, u0, sid, S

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

        do_role = bool(is_mc and K_fg >= 2 and self.role_step is not None and self.role_out is not None)
        if do_role:
            u_in = u_in_3d.reshape(BN, K_fg)
            u_in_cl = u_in.clamp(-8.0, 8.0) * 0.25
            u_t = u_in
            w_role_dtype = self.role_step[0].weight.dtype
            zeros_role = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
            node_ctx_role = node_ctx[:, None, :].expand(BN, K_fg, node_ctx.shape[-1])
        else:
            u_in = u_in_cl = u_t = None

        for _ in range(self.steps):
            # --- Channel 1: Any-Pipe Foreground Belief b_t ---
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
                wp = None
                num_2e = None
                se_mean = se_max = se_min = se_mxw = zeros_bn

            if ce_i is not None:
                w_ce_ji = ce_w * p_t[ce_j]
                w_ce_ij = ce_w * p_t[ce_i]
                num_ce = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_ce.index_add_(0, ce_i, w_ce_ji)
                num_ce.index_add_(0, ce_j, w_ce_ij)
                p_cross = torch.where(den_ce > 1e-6, num_ce / den_ce.clamp(min=1e-6), zeros_bn)
            else:
                w_ce_ji = w_ce_ij = num_ce = None
                p_cross = zeros_bn

            if te_i is not None:
                w_te_ji = te_w * p_t[te_j]
                w_te_ij = te_w * p_t[te_i]
                num_te = torch.zeros(BN, device=dev, dtype=torch.float32)
                num_te.index_add_(0, te_i, w_te_ji)
                num_te.index_add_(0, te_j, w_te_ij)
                p_tee = torch.where(den_te > 1e-6, num_te / den_te.clamp(min=1e-6), zeros_bn)
            else:
                w_te_ji = w_te_ij = num_te = None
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

            h_step = self.step_mlp(step_in.to(w_step_dtype))
            if self.tpl_step is not None:
                h_step = h_step + self.tpl_step(tpl_3d.to(w_step_dtype))
            dg = self.step_out(h_step).float()
            delta = 2.0 * torch.tanh(dg[:, 0] * 0.5) * torch.sigmoid(dg[:, 1])
            b_t = b_t + delta * mf

            # --- Channel 2: Conditional Sub-Class Role Belief u_t (strictly p_t-weighted -> bg never pollutes!) ---
            if do_role:
                q_t = torch.softmax(u_t, dim=-1) * mf[:, None]  # (BN, K_fg)
                u_cl = u_t.clamp(-8.0, 8.0) * 0.25

                if se_dst is not None and se_dst.numel() > 0:
                    # num_2e = sum(se_wt * p_t[se_src]) -> exact denominator of predicted-pipe neighbor mass!
                    q_num_2e = torch.zeros((2 * BN, K_fg), device=dev, dtype=torch.float32).index_add_(
                        0, se_dst, wp[:, None] * q_t[se_src]
                    )
                    q_2e = torch.where(
                        num_2e[:, None] > 1e-6,
                        q_num_2e / num_2e.clamp(min=1e-6)[:, None],
                        torch.zeros_like(q_num_2e),
                    )
                    q_e0, q_e1 = q_2e[0::2], q_2e[1::2]
                    q_se_mean = 0.5 * (q_e0 + q_e1)
                    q_se_max = torch.maximum(q_e0, q_e1)
                    q_se_min = torch.minimum(q_e0, q_e1)
                else:
                    q_se_mean = q_se_max = q_se_min = zeros_role

                if ce_i is not None:
                    q_num_ce = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
                    q_num_ce.index_add_(0, ce_i, w_ce_ji[:, None] * q_t[ce_j])
                    q_num_ce.index_add_(0, ce_j, w_ce_ij[:, None] * q_t[ce_i])
                    q_cross = torch.where(num_ce[:, None] > 1e-6, q_num_ce / num_ce.clamp(min=1e-6)[:, None], zeros_role)
                else:
                    q_cross = zeros_role

                if te_i is not None:
                    q_num_te = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32)
                    q_num_te.index_add_(0, te_i, w_te_ji[:, None] * q_t[te_j])
                    q_num_te.index_add_(0, te_j, w_te_ij[:, None] * q_t[te_i])
                    q_tee = torch.where(num_te[:, None] > 1e-6, q_num_te / num_te.clamp(min=1e-6)[:, None], zeros_role)
                else:
                    q_tee = zeros_role

                # Same-style EP-CC LOO role mean (weighted by L_u * p_t -> ONLY predicted pipes vote!)
                lp_q = lp_u[:, None] * q_t  # (BN, K_fg)
                cc_q = torch.zeros((BN, K_fg), device=dev, dtype=torch.float32).index_add_(0, cc_root, lp_q)
                cc_other_p = (cc_pos[cc_root] - lp_u).clamp(min=0.0)
                q_cc_loo = torch.where(
                    cc_other_p[:, None] > 1e-3,
                    (cc_q[cc_root] - lp_q).clamp(min=0.0) / cc_other_p.clamp(min=1e-3)[:, None],
                    zeros_role,
                )

                # Same visual style cohort LOO role mean (instant consensus when main/branch differ in pen!)
                l1_q = torch.zeros((B * S_eff, K_fg), device=dev, dtype=torch.float32).index_add_(0, l1_key, lp_q)
                l1_other_p = (l1_pos[l1_key] - lp_u).clamp(min=0.0)
                q_l1_loo = torch.where(
                    l1_other_p[:, None] > 1e-3,
                    (l1_q[l1_key] - lp_q).clamp(min=0.0) / l1_other_p.clamp(min=1e-3)[:, None],
                    zeros_role,
                )

                role_in = torch.cat([
                    torch.stack([
                        u_cl, u_in_cl, q_t,
                        q_se_mean, q_se_max, q_se_min,
                        q_cross, q_tee, q_cc_loo, q_l1_loo,
                    ], dim=-1),
                    node_ctx_role,
                ], dim=-1)  # (BN, K_fg, 22)

                hr = self.role_step(role_in.to(w_role_dtype))
                rg = self.role_out(hr).float()  # (BN, K_fg, 2)
                r_delta = 2.0 * torch.tanh(rg[..., 0] * 0.5) * torch.sigmoid(rg[..., 1])
                u_t = u_t + r_delta * mf[:, None]
                u_t = u_t - torch.logsumexp(u_t, dim=-1, keepdim=True)

        p_in = torch.sigmoid(b_in)
        p_fin = torch.sigmoid(b_t)
        fb_in = torch.stack([
            b_t.clamp(-8.0, 8.0) * 0.25,
            (b_t - b_in).clamp(-8.0, 8.0) * 0.25,
            p_fin,
            p_fin - p_in,
        ], dim=-1).to(self.belief_to_h[0].weight.dtype)
        h_delta = (self.belief_to_h(fb_in).reshape(B, N, self.dim)) * mask[..., None].to(self.belief_to_h[-1].weight.dtype)

        if is_mc:
            # EXACT FOREGROUND-INVARIANT RECONSTRUCTION:
            #   logsumexp(z_fg, dim=-1) - z_bg == b_final IDENTICALLY -> P(pipe) == sigmoid(b_final) always!
            #   And at Step 0 (b_t == b0, u_t == u0): z_fg == z0[..., 1:] bit-exact (< 1e-6)!
            b_fin = b_t.reshape(B, N)
            if do_role and u_t is not None:
                u_logp = (u_t - torch.logsumexp(u_t, dim=-1, keepdim=True)).reshape(B, N, K_fg)
            else:
                u_logp = u0
            z_bg = z0f[..., :1]
            z_fg = z_bg + b_fin[..., None] + u_logp
            z_final = torch.where(mask[..., None], torch.cat([z_bg, z_fg], dim=-1), z0f).to(z0.dtype)
        else:
            z_final = b_t.reshape(B, N).to(z0.dtype)
        return z_final, h_delta


# ---------------------------------------------------------------------------
# 4. Hierarchical Recall-Floor Loss (Decoupled Any-Pipe Floor + Conditional Sub-Class)
# ---------------------------------------------------------------------------


def hierarchical_line_loss(
    logits: torch.Tensor,
    b: dict,
    pos_weight: float = 2.0,
    alpha: float = 0.5,
    lovasz: float = 1.0,
    poly: float = 0.0,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.008,
    *,
    pipe_weight: float = 0.65,
    role_weight: float = 0.35,
):
    """Decoupled recall-floor loss for 1D pipe/wire networks (F305 / H194).

    For multi-class logits ``(B, N, C)`` (e.g. FIRE ``0=other, 1=main, 2=branch``):
      - **Axis 1 (`L_pipe`, weight 0.65 — Priority #1 Any-Pipe Recall Floor)**:
        Operates directly on exact any-pipe log-odds ``z_pipe = logsumexp(z[..., 1:]) - z[..., 0]`` vs ``y > 0``,
        using recall-biased ``pipe_pw = max(pos_weight * 1.75, 3.5)`` length-weighted BCE (mild ``ls=0.008``) +
        soft-length-weighted binary Lovasz ``(L+1)^(0.5*alpha)`` with top-32 negative-window FP suppression.
      - **Axis 2 (`L_role`, weight 0.35 — Priority #2 Conditional Main/Branch strictly on `y > 0`)**:
        Operates ONLY on ``z_fg = z[..., 1:]`` over true pipes (``y > 0``) with balanced foreground class weights
        (fixing E162's 10x ``main -> branch`` bias) + conditional per-window Lovasz-Softmax.
        Because ``L_role`` depends only on ``softmax(z_fg)``, ``sum_c d(L_role)/d(z_fg_c) == 0`` identically:
        sub-class confusion can NEVER push a true pipe's foreground score ``z_pipe`` downward!

    For binary logits ``(B, N)`` (PLUMBING / RC / ELC): uses recall-biased binary length-weighted BCE +
    soft-length-weighted binary Lovasz with negative-window FP suppression.
    """
    mask = b["mask0"] > 0
    if "lw" in b:
        mask = mask & (b["lw"] > 0)
    L = b["length"].float().clamp(min=0.0)
    lw_tok = b["lw"].float().clamp(min=0.0) if "lw" in b else None
    eps_pipe = float(label_smoothing if label_smoothing is not None else 0.008)

    is_mc = logits.ndim == 3 and logits.shape[-1] > 1
    if is_mc:
        zf = logits.float()
        C = zf.shape[-1]
        y_cls = b["label"].long().clamp(0, C - 1)
        y_pipe = (y_cls > 0).float()
        z_pipe = torch.logsumexp(zf[..., 1:], dim=-1) - zf[..., 0]
        pipe_pw = max(float(pos_weight) * 1.75, 3.5)
    else:
        z_pipe = logits.float()
        y_pipe = (b["label"] > 0).float()
        pipe_pw = max(float(pos_weight) * 1.5, 3.0)

    # --- Axis 1: Any-Pipe Foreground Recall-Floor BCE + Soft-Length Lovasz ---
    w_p = ((L + 1.0) ** float(alpha)) * mask.float() * torch.where(y_pipe > 0.5, pipe_pw, 1.0)
    if lw_tok is not None:
        w_p = w_p * lw_tok
    y_bce = y_pipe * (1.0 - 2.0 * eps_pipe) + eps_pipe if eps_pipe > 0.0 else y_pipe
    per_p = F.binary_cross_entropy_with_logits(z_pipe, y_bce, reduction="none")
    if poly > 0:
        pt = torch.where(y_pipe > 0.5, torch.sigmoid(z_pipe), 1.0 - torch.sigmoid(z_pipe))
        per_p = per_p + float(poly) * (1.0 - pt)
    bce_pipe = (per_p * w_p).sum() / w_p.sum().clamp(min=1e-6)

    if lovasz > 0:
        w_lv = (L + 1.0) ** (0.5 * float(alpha))
        if lw_tok is not None:
            w_lv = w_lv * lw_tok
        lv_pipe = lovasz_sigmoid_batch(z_pipe, y_pipe, mask, weights=w_lv)
    else:
        lv_pipe = z_pipe.sum() * 0.0

    if not is_mc:
        parts = {"bce": bce_pipe}
        total = bce_pipe
        if lovasz > 0:
            parts["lovasz"] = lv_pipe
            total = total + float(lovasz) * lv_pipe
        return total, parts

    # --- Axis 2: Conditional Sub-Class Role CE + Lovasz strictly on y > 0 (zero gradient wrt z_pipe!) ---
    K_fg = zf.shape[-1] - 1
    fg_m = mask & (y_cls > 0)
    if class_weights is not None and len(class_weights) == zf.shape[-1]:
        rw = class_weights[1:].to(device=zf.device, dtype=torch.float32).clamp(min=0.25)
        rw = rw / rw.mean().clamp(min=1e-6)
    else:
        rw = zf.new_ones(K_fg, dtype=torch.float32)
        if K_fg == 2:
            # Mildly favor rarer main over 2x-longer branch when explicit weights are not passed
            rw[0], rw[1] = 1.25, 0.85

    if bool(fg_m.any()):
        z_fg = zf[..., 1:]
        y_role = (y_cls - 1).clamp(min=0, max=K_fg - 1)
        w_r = ((L + 1.0) ** float(alpha)) * fg_m.float() * rw[y_role]
        if lw_tok is not None:
            w_r = w_r * lw_tok
        per_r = F.cross_entropy(
            z_fg.reshape(-1, K_fg), y_role.reshape(-1), reduction="none", label_smoothing=0.02
        ).reshape_as(y_role)
        ce_role = (per_r * w_r).sum() / w_r.sum().clamp(min=1e-6)

        if lovasz > 0:
            q_fg = torch.softmax(z_fg, dim=-1)
            r_lvs = []
            for bi in range(zf.shape[0]):
                mi = fg_m[bi]
                if not bool(mi.any()):
                    continue
                qi = q_fg[bi][mi]
                yi = y_role[bi][mi]
                c_lvs = []
                for c_idx in range(K_fg):
                    fg_c = (yi == c_idx).float()
                    if fg_c.sum() == 0:
                        continue
                    err_c = (fg_c - qi[:, c_idx]).abs()
                    es, ord_c = torch.sort(err_c, descending=True)
                    c_lvs.append(torch.dot(es, _lovasz_grad(fg_c[ord_c])))
                if c_lvs:
                    r_lvs.append(torch.stack(c_lvs).mean())
            lv_role = torch.stack(r_lvs).mean() if r_lvs else zf.sum() * 0.0
        else:
            lv_role = zf.sum() * 0.0
    else:
        ce_role = zf.sum() * 0.0
        lv_role = zf.sum() * 0.0

    pw_f, rw_f = float(pipe_weight), float(role_weight)
    bce_comb = pw_f * bce_pipe + rw_f * ce_role
    parts = {"bce": bce_comb, "pipe": bce_pipe, "role": ce_role}
    total = bce_comb
    if lovasz > 0:
        lv_comb = pw_f * lv_pipe + rw_f * lv_role
        parts["lovasz"] = lv_comb
        total = total + float(lovasz) * lv_comb
    return total, parts


# ---------------------------------------------------------------------------
# 5. Full OpenStroke58Line Model
# ---------------------------------------------------------------------------


class OpenStroke58Line(OpenStroke58):
    """Task-specialized 1D pipe/wire variant unifying E162 (``OpenStroke49``) + ``OpenStroke58`` + ``LineBeliefRefinerV58``.

    Warm-starts 100% of E162's 762 weights with **exact Step-0 parity (`max|diff| < 1e-5`)** while adding:
      - ``ImageBranchV58Line`` (exact E162 ``cad_hi`` + zero-init ``proj_hi_tep`` at exact recovered endpoints),
      - ``StyleGlobalV49`` (2-proto impurity-gated style pooling + 6D ``page_ctx`` + ``PageGate``),
      - ``LearnedComponentBridgeV49`` (FAGCN edge-gated CC + ``fg_boundary_loss``),
      - ``CongruentTemplateContext`` + ``GraphAttentionV51`` + ``Layer1EndpointBlock`` + ``Layer1AffinityNet``,
      - ``LineBeliefRefinerV58`` (dual-channel foreground-protected ``b_pipe`` + conditional ``u_role``).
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
        line_refiner_v58: bool = True,
        hier_line_loss: bool = True,
        style_drop_p: float = 0.45,
        **kwargs,
    ):
        # Default 1D line variant does not use 2D polygon object-completeness unless explicitly enabled
        kwargs.setdefault("obj_complete", False)
        super().__init__(n_features, *args, style_drop_p=style_drop_p, **kwargs)
        self.poly_tee_v49 = bool(poly_tee_v49 and self.edge_geo_v2)
        self.img_hi_v49 = bool(img_hi_v49)
        self.style_v49 = bool(style_v49 and self.style_global)
        self.cc_v49 = bool(cc_v49 and self.topo_diffuse)
        self.page_gate = bool(page_gate and self.style_v49)
        self.line_refiner_v58 = bool(line_refiner_v58)
        self.hier_line_loss = bool(hier_line_loss)

        d0 = int(self.config["dims"][0])
        gat_heads = max(min(4, d0 // 4), 1) if d0 < 16 else 4

        # 1. Upgrade ImageBranchV57 -> ImageBranchV58Line (exact E162 cad_hi parity + zero-init proj_hi_tep)
        if self.img_hi_v49 and self.img is not None and bool(self.config.get("img_fpn", False)):
            old_img = self.img
            self.img = ImageBranchV58Line(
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
                hi_ep_from_grid=True,
            )
            self.img.load_state_dict(old_img.state_dict(), strict=False)

        # 2. Restore E162's StyleGlobalV49 (2-proto impurity gate + 6D page_ctx + PageGate)
        if self.style_v49:
            self.style_ctx = StyleGlobalV49(
                d0,
                heads=gat_heads,
                n_virtual=4,
                max_styles=128,
                style_drop_p=float(style_drop_p),
                page_gate=self.page_gate,
            )

        # 3. Restore E162's LearnedComponentBridgeV49 (FAGCN edge-gated CC + fg_boundary_loss)
        if self.cc_v49:
            self.comp_ctx = LearnedComponentBridgeV49(d0, edge_dim=self.edge_dim)

        # 4. Upgrade Layer1BeliefRefinerV58 -> LineBeliefRefinerV58 (dual-channel foreground-protected refiner)
        if self.line_refiner_v58 and self.belief_refiner is not None:
            old_ref = self.belief_refiner
            new_ref = LineBeliefRefinerV58(
                dim=old_ref.dim,
                morph_dim=old_ref.morph_dim,
                steps=old_ref.steps,
                sv_iters=old_ref.sv_iters,
                belief_mask_p=old_ref.belief_mask_p,
                bal_grad_v58=self.bal_grad_v58,
                tpl_belief_v58=self.tpl_belief_v58,
                tpl_drop_p=self.tpl_drop_p,
                enable_role_refiner=(self.stroke_classes > 1),
            )
            new_ref.load_state_dict(old_ref.state_dict(), strict=False)
            self.belief_refiner = new_ref

        self.last_page_logit: torch.Tensor | None = None
        self.last_edge_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        self.config.update(
            arch="openstroke58-line",
            poly_tee_v49=self.poly_tee_v49,
            img_hi_v49=self.img_hi_v49,
            style_v49=self.style_v49,
            cc_v49=self.cc_v49,
            page_gate=self.page_gate,
            line_refiner_v58=self.line_refiner_v58,
            hier_line_loss=self.hier_line_loss,
            style_drop_p=float(style_drop_p),
        )

    def _junction_geometry(self, b: dict, links):
        return directed_junction_geometry_v58_line(
            b, links[0], links[1], links[2], b["x"], style=self.edge_style, poly_tee_v49=self.poly_tee_v49
        )

    def _rescue_inputs(self, b: dict, links, link_geo, link_ext, geo_l1, ep_meta):
        if not self.contact_links:
            return links, link_geo, link_ext, geo_l1, ep_meta
        full = flat_links(b, full=True)
        if full is None:
            return links, link_geo, link_ext, geo_l1, ep_meta
        g6, ext, _, gl1, meta = directed_junction_geometry_v58_line(
            b, full[0], full[1], full[2], b["x"], style=self.edge_style, poly_tee_v49=self.poly_tee_v49
        )
        if not self.edge_geo_v2:
            ext = None
        return full, g6, ext, gl1, meta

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
        if self.img is not None:
            h = h + self.img(b).to(h.dtype)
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

        # Congruent CAD Template Cohort Context (zero-init -> exact Step-0 parity!)
        h = self._after_trunk(h, b)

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
            elif self.poly_tee_v49:
                link_geo, link_ext, link_dir = directed_junction_geometry_v49(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            elif self.edge_geo_v2:
                link_geo, link_ext, link_dir = directed_junction_geometry(
                    b, links[0], links[1], b["x"], style=self.edge_style
                )
            else:
                link_geo = edge_geometry(b, links[0], links[1], b["x"], style=self.edge_style)
            if self.edge_init is not None:
                geo_sym = torch.cat([link_geo, link_ext], dim=-1) if link_ext is not None else link_geo
                e_state = self.edge_init(links[2], geo_sym)
        r_links, r_geo, r_ext, r_geo_l1, r_meta = self._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)

        self.last_page_logit = None
        self.last_edge_gate = None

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
            h = maybe_checkpoint(ck, self.topo_diff, h, b, links, geo6=link_geo, geo_dir=link_dir, e_state=e_state)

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

        z0 = self.head(h)[..., 0] if self.stroke_classes == 1 else self.head(h)
        self.last_stage1_logit = z0
        self.last_l1_affinity = None

        aff_logit = None
        sid_cached = None
        if self.l1_aff is not None and self.belief_refiner is not None:
            B_cur, N_cur = b["mask0"].shape
            sid, S = live_visual_style_ids(b["x"], b["length"], b["mask0"], max_styles=128)
            sid_cached = sid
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
        self._v62_ctx = {"links": links, "e_state": e_state, "r_ext": r_ext, "r_geo_l1": r_geo_l1, "aff_logit": aff_logit, "sid": sid_cached}
        try:
            logit = self._after_belief(h, logit, b, r_links, r_meta)
        finally:
            self._v62_ctx = None
        return logit

    def _after_belief(self, h: torch.Tensor, logit: torch.Tensor, b: dict, r_links, r_meta) -> torch.Tensor:
        """Hook for post-refiner object-centric stages (OpenStroke61+); identity by default."""
        return logit
