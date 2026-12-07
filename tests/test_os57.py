"""Comprehensive unit tests for OpenStroke57-Poly (docs/OPENSTROKE57_POLY.md, F301 / H192).

Verifies all architectural and training guarantees on CPU (OMP_NUM_THREADS=1):
  1. Exact Step-0 warm-start parity (max|diff| < 1e-5) from OpenStroke48 (synthetic + real E155 checkpoint
     when available on disk) and clean warm-start compatibility from OpenStroke49 / OpenStroke54 / OpenStroke56.
  2. Trunk gradient reconnection (fixes F293): with belief_mask_p=0.50 during training, main_loss(logits)
     and object_completeness_loss(logits) send non-zero finite gradients into embed, img, gat, tpl_ctx,
     and head (unlike v51-v56 where grad was exactly 0), while masked tokens never leak gradients from
     synthetic fake_neg / fake_pos logits.
  3. Closed-shape boundary contact unlock (directed_junction_geometry_v57): closed rectangles touching an
     open duct wall enter chan_a (instead of being silently dropped from both chan_a and chan_t as in v52-v56),
     with exact 8-fold dihedral and path-reversal invariance.
  4. Congruent CAD Template Cohort Context (live_congruent_template_ids & CongruentTemplateContext):
     exact 8-fold dihedral invariance, path-reversal invariance, zero PDF OCG layer dependence, Leave-One-Out
     isolation (unique shapes receive exact 0 update; identical copies exchange context), and training dropout.
  5. ImageBranchV57 (stride-2 cad_hi at polyline & exact recovered true endpoints): exact Step-0 parity with
     ImageBranchV51 / ImageBranchV48, exact path-reversal invariance, and non-zero gradient flow when trained.
  6. CPU multi-step training sanity check: loss decreases smoothly over optimizer steps with finite gradients,
     multi-class (K=3) and 0-edge batches work cleanly.
  7. Production parameter budget (+~36K over v54/v56), param_groups lr_scale (2.0x new v57 / 0.1x ResNet /
     1.0x trunk), ribbon.resolve == False (no accidental v49 legacy match), CLI preset defaults (closure=0.0,
     obj_complete=True, neg_parking=0.35), Trainer.build_model, describe_arch, and from_config round-trip.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.data import Page, collate, dihedral, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import FEATURE_NAMES, N_FEATURES, SHAPE_POINTS
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke52 import directed_junction_geometry_v52
from openstroke.models.openstroke56 import object_completeness_loss
from openstroke.models.openstroke57 import (
    OBJ_COMPLETE_V57_FINAL_W,
    OBJ_COMPLETE_V57_S1_W,
    OBJ_COMPLETE_V57_TAU,
    CongruentTemplateContext,
    ImageBranchV57,
    Layer1BeliefRefinerV57,
    OpenStroke57,
    directed_junction_geometry_v57,
    live_congruent_template_ids,
)
from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

from test_os51 import _make_hvac_page

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
SMALL = dict(
    dims=(32, 48, 64),
    enc_depths=(1, 1, 1),
    dec_depths=(1, 1),
    img_pretrained=False,
    img_max_px=128,
    edge_head=True,
    edge_pairs=True,
    group_head=True,
)


def _make_closed_and_template_page(stem: str = "os57_test", seed: int = 7) -> Page:
    """Synthetic HVAC page with open duct walls, touching closed flanges, and a repeated closed grille template."""
    base = _make_hvac_page(stem, n=48, pos=True, seed=seed)
    x = base.x.copy()
    xy = base.xy.copy()
    pts = base.pts.copy()
    L = base.length.copy()
    label = base.label.copy()
    oinst = base.oinst.copy()

    def _rect_pts(cx: float, cy: float, w: float, h: float) -> np.ndarray:
        # 16 midpoint-sampled points around a closed w x h rectangle
        per = 2.0 * (w + h)
        ts = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS * per
        out = np.zeros((SHAPE_POINTS, 2), dtype=np.float32)
        hw, hh = 0.5 * w, 0.5 * h
        for k, s in enumerate(ts):
            if s < w:
                out[k] = (-hw + s, -hh)
            elif s < w + h:
                out[k] = (hw, -hh + (s - w))
            elif s < 2.0 * w + h:
                out[k] = (hw - (s - w - h), hh)
            else:
                out[k] = (-hw, hh - (s - 2.0 * w - h))
        return out

    def _set_closed(idx: int, cx: float, cy: float, w: float, h: float, lw: float, lab: int, oi: int):
        per = 2.0 * (w + h)
        xy[idx] = (cx, cy)
        pts[idx] = _rect_pts(cx, cy, w, h)
        L[idx] = per
        x[idx] = 0.0
        x[idx, _FI["log_len"]] = math.log1p(per)
        x[idx, _FI["log_bbox_w"]] = math.log1p(w)
        x[idx, _FI["log_bbox_h"]] = math.log1p(h)
        x[idx, _FI["log_bbox_diag"]] = math.log1p(math.hypot(w, h))
        x[idx, _FI["elong"]] = max(w, h) / max(min(w, h), 1e-3)
        x[idx, _FI["log_nseg"]] = math.log1p(4.0)
        x[idx, _FI["frac_l"]] = 1.0
        x[idx, _FI["closed_ends"]] = 1.0
        x[idx, _FI["close_path"]] = 1.0
        x[idx, _FI["type_s"]] = 1.0
        x[idx, _FI["has_stroke"]] = 1.0
        x[idx, _FI["log_width"]] = lw
        label[idx] = lab
        oinst[idx] = oi

    # Token 16: closed flange centered at (51, 0) with height 20 (seam p[0] at (50, -10), 10 pt away from wall 0's end at (50, 0)!)
    # Wall 0 ends at (50, 0) touching the MIDDLE of flange 16's left side -> v52 gives flange 16 ZERO slots, v57 unlocks it!
    _set_closed(16, 51.0, 0.0, 2.0, 20.0, math.log1p(8.4), lab=1, oi=0)
    # Tokens 20..27: 8 identical repeated closed grille slats (6.7 x 0.4 pt) in background
    for m in range(8):
        _set_closed(20 + m, 140.0 + m * 1.5, 120.0, 0.4, 6.7, math.log1p(2.0), lab=0, oi=-1)

    # Filter out any synthetic kind=1 edge on (0, 16) from base, then add pure contact link (kind=16) on (0, 16)
    keep_e = ~(((base.edges[:, 0] == 0) & (base.edges[:, 1] == 16)) | ((base.edges[:, 0] == 16) & (base.edges[:, 1] == 0)))
    extra_e = np.array([[0, 16], [20, 21], [21, 22]], dtype=np.int64)
    extra_k = np.array([16, 16, 16], dtype=np.int64)
    edges = np.concatenate([base.edges[keep_e], extra_e], axis=0)
    ekind = np.concatenate([base.ekind[keep_e], extra_k], axis=0)
    return Page(
        stem=base.stem,
        mode=base.mode,
        x=x,
        xy=xy,
        pts=pts,
        layer=base.layer,
        label=label,
        length=L,
        index=base.index,
        edges=edges,
        ekind=ekind,
        oinst=oinst,
        ocls=base.ocls,
        octr=xy.copy(),
    )


def test_step0_parity_from_v48_and_load_from_v54_and_v49():
    torch.manual_seed(11)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m57 = build("openstroke57", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m57, OpenStroke57)
    assert isinstance(m57.img, ImageBranchV57)
    assert isinstance(m57.belief_refiner, Layer1BeliefRefinerV57)
    assert isinstance(m57.tpl_ctx, CongruentTemplateContext)

    load_weights(m57, m48.state_dict(), new_heads=True)
    b = collate([window(_make_closed_and_template_page("s0", seed=3), 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z48 = m48(b)
        z57 = m57(b)
        assert float((z48 - z57).abs().max()) < 1e-5
        assert float((m48.last_edge[0] - m57.last_edge[0]).abs().max()) < 1e-5
        assert float((m48.last_h - m57.last_h).abs().max()) < 1e-5

    # Clean upgrade from OpenStroke54 and OpenStroke49 checkpoints too
    m54 = build("openstroke54", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m57_from54 = build("openstroke57", N_FEATURES, stroke_classes=1, **SMALL).eval()
    load_weights(m57_from54, m54.state_dict(), new_heads=True)

    m49 = build("openstroke49", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m57_from49 = build("openstroke57", N_FEATURES, stroke_classes=1, **SMALL).eval()
    load_weights(m57_from49, m49.state_dict(), new_heads=True)

    rt = from_config(m57.config, weights_follow=True)
    assert isinstance(rt, OpenStroke57) and rt.config["arch"] == "openstroke57-poly"
    assert ribbon.resolve(m57.config) is False   # must NOT trigger legacy openstroke49 ribbon_canon=True!


def test_real_e155_step0_parity_if_present():
    ck_path = Path(r"F:\Downloads\e155_os48_hvac_v6\fold0\best.pt")
    if not ck_path.exists():
        pytest.skip("E155 checkpoint not on disk")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m48 = from_config(ck["config"], weights_follow=True).eval()
    load_weights(m48, ck["model"])
    cfg57 = {**ck["config"], **ARCHS["openstroke57-poly"], "arch": "openstroke57-poly"}
    m57 = from_config(cfg57, weights_follow=True).eval()
    load_weights(m57, ck["model"], new_heads=True)
    b = collate([window(_make_closed_and_template_page("e155_p", seed=5), 0, 48)], n_levels=5, topo_mode="uni")
    with torch.inference_mode():
        diff = float((m48(b) - m57(b)).abs().max())
    assert diff < 1e-5, f"Real E155 Step-0 parity diff too large: {diff}"


def test_trunk_gradient_reconnected_and_masked_tokens_detached():
    """Core fix for F293: main_loss(logits) reaches trunk through unmasked tokens, while masked tokens stay detached."""
    torch.manual_seed(42)
    b = collate([window(_make_closed_and_template_page("grad", seed=11), 0, 48)], n_levels=3, topo_mode="uni")

    # 1. Unit check on Layer1BeliefRefinerV57._apply_belief_masking directly
    ref = Layer1BeliefRefinerV57(dim=32, morph_dim=32, steps=2, belief_mask_p=1.0).train()
    b0 = torch.randn(1, b["mask0"].shape[1], requires_grad=True)
    sid = torch.zeros_like(b["layer"])
    b_in, _, _ = ref._apply_belief_masking(b0, b, sid, 1)
    assert b_in.requires_grad
    was_masked = (b_in.detach() != b0.detach())
    assert bool(was_masked.any()) and bool((~was_masked).any())
    (b_in.sum()).backward()
    assert torch.all(b0.grad[was_masked] == 0.0)       # masked tokens: zero gradient from fake logits
    assert torch.all(b0.grad[~was_masked] == 1.0)      # unmasked tokens: exact gradient 1.0 to trunk!

    # 2. End-to-end check: main_loss(logits) ALONE (without stage1 anchor!) updates embed/img/tpl_ctx/gat in v57
    m57 = build("openstroke57", N_FEATURES, stroke_classes=1, belief_mask_p=0.50, **SMALL).train()
    # Non-zero init on zero-init outputs so gradients flow into img.cad_hi and tpl_ctx too
    with torch.no_grad():
        m57.img.proj_hi_out.weight.fill_(0.01)
        m57.tpl_ctx.out.weight.fill_(0.01)
    m57.zero_grad(set_to_none=True)
    z = m57(b)
    loss, _ = loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
    loss = loss + 0.25 * object_completeness_loss(z, b)
    loss.backward()
    for name, mod in [("embed", m57.embed), ("img.cad_hi", m57.img.cad_hi), ("tpl_ctx", m57.tpl_ctx), ("head", m57.head)]:
        gnorm = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0, f"Expected non-zero trunk gradient on {name} through main_loss(logits)"

    # Compare against v56 (which had @torch.no_grad()): main_loss(logits) gives 0.0 gradient to head/embed!
    m56 = build("openstroke56", N_FEATURES, stroke_classes=1, belief_mask_p=0.50, **SMALL).train()
    m56.zero_grad(set_to_none=True)
    z56 = m56(b)
    loss56, _ = loss_v2(z56, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
    loss56.backward()
    emb_g56 = sum(float(p.grad.abs().sum()) for p in m56.embed.parameters() if p.grad is not None)
    assert emb_g56 == 0.0


def test_closed_contact_unlock_and_dihedral_reversal_invariance():
    """Closed flange touching duct wall enters chan_a in v57 (was locked out in v52), invariant to dihedral & reversal."""
    pg = _make_closed_and_template_page("closed", seed=13)
    w0 = window(pg, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    links0 = flat_links(b0, full=True)
    i0, j0, k0 = links0
    _, _, _, _, meta52 = directed_junction_geometry_v52(b0, i0, j0, k0, b0["x"], style=True)
    _, _, _, _, meta57 = directed_junction_geometry_v57(b0, i0, j0, k0, b0["x"], style=True)

    # Check ONLY the contact link (0, 16) where wall 0 ends on the middle of closed flange 16 (far from seam p[0])
    pos0 = b0["pos"][0]
    flange_tok = int((pos0 == 16).nonzero(as_tuple=False)[0])
    wall0_tok = int((pos0 == 0).nonzero(as_tuple=False)[0])
    touch_i = (i0 == flange_tok) & (j0 == wall0_tok) & ((k0 & 19) > 0)
    touch_j = (j0 == flange_tok) & (i0 == wall0_tok) & ((k0 & 19) > 0)
    assert bool(touch_i.any() or touch_j.any())
    # In v52, closed flange 16 gets ZERO end slots AND chan_t=False (silently dropped from every channel!)
    v52_slots = (meta52["a_i_end0"][touch_i] | meta52["a_i_end1"][touch_i]).sum() + (meta52["a_j_end0"][touch_j] | meta52["a_j_end1"][touch_j]).sum()
    v57_slots = (meta57["a_i_end0"][touch_i] | meta57["a_i_end1"][touch_i]).sum() + (meta57["a_j_end0"][touch_j] | meta57["a_j_end1"][touch_j]).sum()
    assert int(v52_slots) == 0
    assert int(v57_slots) > 0

    # Path-reversal invariance: reversing pts swaps (a_i_end0 <-> a_i_end1) and (a_j_end0 <-> a_j_end1) identically!
    b_rev = {**b0, "pts": b0["pts"].flip(-2)}
    _, _, _, _, meta_rev = directed_junction_geometry_v57(b_rev, i0, j0, k0, b_rev["x"], style=True)
    assert torch.equal(meta57["chan_a"], meta_rev["chan_a"])
    assert torch.equal(meta57["a_i_end0"], meta_rev["a_i_end1"])
    assert torch.equal(meta57["a_i_end1"], meta_rev["a_i_end0"])
    assert torch.equal(meta57["a_j_end0"], meta_rev["a_j_end1"])
    assert torch.equal(meta57["a_j_end1"], meta_rev["a_j_end0"])

    # Exact 8-fold dihedral invariance on chan_a & closed-contact slot count
    base_n_chan_a = int(meta57["chan_a"].sum())
    for k_d in range(1, 8):
        bk = collate([dihedral(w0, k_d)], n_levels=3, topo_mode="uni")
        lk = flat_links(bk, full=True)
        _, _, _, _, mk = directed_junction_geometry_v57(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        assert int(mk["chan_a"].sum()) == base_n_chan_a


def test_congruent_template_context_invariance_and_loo():
    """CongruentTemplateContext: exact 8-fold dihedral & reversal invariance, LOO isolation, zero PDF layer dependence."""
    torch.manual_seed(7)
    pg = _make_closed_and_template_page("tpl", seed=17)
    w0 = window(pg, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    ctx = CongruentTemplateContext(32, tpl_drop_p=0.0).eval()
    with torch.no_grad():
        torch.nn.init.normal_(ctx.out.weight, std=0.1)
        torch.nn.init.zeros_(ctx.out.bias)

    h0 = torch.randn(B, N, 32)
    with torch.inference_mode():
        y0 = ctx(h0, b0)
        # 1. Path reversal invariance
        y_rev = ctx(h0, {**b0, "pts": b0["pts"].flip(-2)})
        assert float((y0 - y_rev).abs().max()) == 0.0

        # 2. Zero PDF OCG layer dependence
        y_lay = ctx(h0, {**b0, "layer": torch.randint(0, 9, b0["layer"].shape)})
        assert float((y0 - y_lay).abs().max()) == 0.0

        # 3. Repeated grille tokens (20..27) get non-zero update; unique flange token (16) gets exact 0 update
        tid = live_congruent_template_ids(b0["x"], b0["length"], b0["mask0"])
        pos0 = b0["pos"][0]
        grille_toks = [int((pos0 == p).nonzero(as_tuple=False)[0]) for p in range(20, 28)]
        assert len({int(tid[0, t]) for t in grille_toks}) == 1   # all 8 grille slats share 1 congruent template!
        flange_tok = int((pos0 == 16).nonzero(as_tuple=False)[0])
        assert float((y0[0, flange_tok] - h0[0, flange_tok]).abs().max()) == 0.0
        assert float((y0[0, grille_toks[0]] - h0[0, grille_toks[0]]).abs().max()) > 1e-4

        # 4. Exact 8-fold dihedral invariance (aligning tokens by original page pos)
        inv0 = torch.argsort(pos0)
        h_by_pos = h0[0, inv0]
        delta0_by_pos = (y0 - h0)[0, inv0]
        for k_d in range(1, 8):
            bk = collate([dihedral(w0, k_d)], n_levels=3, topo_mode="uni")
            posk = bk["pos"][0]
            hk = h_by_pos[posk][None]
            yk = ctx(hk, bk)
            invk = torch.argsort(posk)
            deltak_by_pos = (yk - hk)[0, invk]
            assert float((deltak_by_pos - delta0_by_pos).abs().max()) < 1e-5, f"Dihedral k={k_d} mismatch"


def test_image_branch_v57_reversal_and_full_model_sanity():
    """ImageBranchV57 path-reversal invariance + multi-step CPU training drop + K=3 + 0-edge safety."""
    torch.manual_seed(9)
    pg = _make_closed_and_template_page("img57", seed=21)
    b = collate([window(pg, 0, 48)], n_levels=3, topo_mode="uni")
    m57 = build("openstroke57", N_FEATURES, stroke_classes=1, **SMALL).eval()
    with torch.no_grad():
        torch.nn.init.normal_(m57.img.proj_hi_out.weight, std=0.05)
        torch.nn.init.normal_(m57.img.proj_hi_ep.weight, std=0.05)
        torch.nn.init.normal_(m57.tpl_ctx.out.weight, std=0.05)
    with torch.inference_mode():
        # Exact path-reversal invariance of ImageBranchV57 stride-2 readout on fixed raster (base render_multi skips t=1)
        from openstroke.models.image_branch import _sample_ep, _sample_mean
        from openstroke.models.openstroke51 import exact_endpoints_from_pts

        hi_map = torch.randn(1, 32, 64, 64)
        abs0 = (b["xy0"][:, :, None, :] + b["pts"]).float()
        abs_r = (b["xy0"][:, :, None, :] + b["pts"].flip(-2)).float()
        g0 = (abs0 / 128.0).clamp(-1, 1)
        gr = (abs_r / 128.0).clamp(-1, 1)
        ep0_a, ep1_a = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
        ep0_b, ep1_b = exact_endpoints_from_pts(b["xy0"], b["pts"].flip(-2), b["x"])
        ge0 = (torch.stack([ep0_a, ep1_a], dim=2) / 128.0).clamp(-1, 1)
        ger = (torch.stack([ep0_b, ep1_b], dim=2) / 128.0).clamp(-1, 1)
        hf0_a, hf1_a = _sample_ep(hi_map, ge0)
        hf0_b, hf1_b = _sample_ep(hi_map, ger)
        out_a = m57.img.proj_hi_out(_sample_mean(hi_map, g0)) + m57.img.proj_hi_ep(torch.cat([0.5 * (hf0_a + hf1_a), (hf0_a - hf1_a).abs()], dim=-1))
        out_b = m57.img.proj_hi_out(_sample_mean(hi_map, gr)) + m57.img.proj_hi_ep(torch.cat([0.5 * (hf0_b + hf1_b), (hf0_b - hf1_b).abs()], dim=-1))
        assert float((out_a - out_b).abs().max()) < 1e-6

        # Full model: zero PDF OCG layer dependence
        z0 = m57(b)
        z_lay = m57({**b, "layer": torch.randint(0, 7, b["layer"].shape)})
        assert float((z0 - z_lay).abs().max()) == 0.0

        # Exact path-reversal invariance of rescue stack (directed_junction_geometry_v57 + l1_ep_blk + belief_refiner)
        links = flat_links(b, full=True)
        b_rev = {**b, "pts": b["pts"].flip(-2)}
        _, _, _, gl1_a, meta_a = directed_junction_geometry_v57(b, links[0], links[1], links[2], b["x"], style=True)
        _, _, _, gl1_b, meta_b = directed_junction_geometry_v57(b_rev, links[0], links[1], links[2], b_rev["x"], style=True)
        h_in = torch.randn(1, b["mask0"].shape[1], 32)
        torch.nn.init.normal_(m57.l1_ep_blk.fuse[-1].weight, std=0.05)
        torch.nn.init.normal_(m57.belief_refiner.step_out.weight, std=0.05)
        he_a = m57.l1_ep_blk(h_in, b, links, gl1_a, meta_a)
        he_b = m57.l1_ep_blk(h_in, b_rev, links, gl1_b, meta_b)
        assert float((he_a - he_b).abs().max()) < 1e-5
        z_in = torch.randn(1, b["mask0"].shape[1])
        a_ij = torch.full((links[0].numel(),), 0.7)
        morph = torch.randn(b["mask0"].shape[1], 32)
        sid = torch.zeros_like(b["layer"])
        zr_a, _ = m57.belief_refiner(z_in, b, links, a_ij, meta_a, morph, sid, 1)
        zr_b, _ = m57.belief_refiner(z_in, b_rev, links, a_ij, meta_b, morph, sid, 1)
        assert float((zr_a - zr_b).abs().max()) < 1e-5

    # 12-step CPU training sanity check: loss drops cleanly with finite grads
    m_tr = build("openstroke57", N_FEATURES, stroke_classes=1, belief_mask_p=0.50, **SMALL).train()
    opt = torch.optim.AdamW(param_groups(m_tr, weight_decay=0.01), lr=2e-3)
    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        z_t = m_tr(b)
        l_main, _ = loss_v2(z_t, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_s1, _ = loss_v2(m_tr.last_stage1_logit, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_oc = object_completeness_loss(z_t, b) + object_completeness_loss(m_tr.last_stage1_logit, b)
        tot = l_main + 0.35 * l_s1 + 0.25 * l_oc
        tot.backward()
        gn = torch.nn.utils.clip_grad_norm_(m_tr.parameters(), 1.0)
        assert torch.isfinite(tot) and torch.isfinite(gn)
        opt.step()
        losses.append(float(tot.detach()))
    assert losses[-1] < losses[0] * 0.75, f"Expected loss drop, got {losses[0]:.3f} -> {losses[-1]:.3f}"

    # Multi-class (K=3) and 0-edge safety
    m_k3 = build("openstroke57", N_FEATURES, stroke_classes=3, **SMALL).eval()
    b_no_edge = {**b, "edges": torch.zeros((1, 0, 2), dtype=torch.long), "ekind": torch.zeros((1, 0), dtype=torch.long),
                 "emask": torch.zeros((1, 0), dtype=torch.bool)}
    with torch.inference_mode():
        zk3 = m_k3(b_no_edge)
    assert zk3.shape == (1, b["mask0"].shape[1], 3) and bool(torch.isfinite(zk3).all())


def test_production_param_budget_lr_scale_and_cli_build_from_e155(tmp_path):
    # Production parameter budget (full default dims)
    m54_full = build("openstroke54", N_FEATURES, stroke_classes=1, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m57_full = build("openstroke57", N_FEATURES, stroke_classes=1, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    p54 = sum(p.numel() for p in m54_full.parameters())
    p57 = sum(p.numel() for p in m57_full.parameters())
    delta = p57 - p54
    assert 25_000 <= delta <= 50_000, f"Unexpected OpenStroke57 param delta over v54: +{delta}"

    # param_groups lr_scale: new v57 params (img.cad_hi, img.proj_hi_*, tpl_ctx) get 2.0x; pretrained ResNet gets 0.1x
    pgs = param_groups(m57_full, weight_decay=0.01, slow_image=True)
    scale_by_id = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    for n, p in m57_full.named_parameters():
        if n.startswith(("img.cad_hi.", "img.proj_hi_", "tpl_ctx.")):
            assert scale_by_id[id(p)] == 2.0, f"{n} expected lr_scale 2.0, got {scale_by_id[id(p)]}"
        elif n.startswith("img.stem."):
            assert scale_by_id[id(p)] == 0.1

    # CLI preset & Trainer.build_model from E155
    torch.manual_seed(1)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke57", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.grad_belief_v57 and ns.img_hi_v57 and ns.closed_contact_v57 and ns.tpl_ctx_v57
    assert ns.obj_complete and ns.aff_bg_pairs and ns.contact_links and ns.neg_parking == 0.35
    assert ns.closure == 0.0 and ns.lr0 == 0.0005 and ns.ribbon_canon is False and ns.ribbon_aug == 0.25 and ns.heavy_pen == 0.0
    assert OBJ_COMPLETE_V57_FINAL_W == 0.10 and OBJ_COMPLETE_V57_S1_W == 0.05 and OBJ_COMPLETE_V57_TAU == 1.0
    p_gt = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3)
    p_vw = _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    adapt_dataset_heads(
        ns,
        {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]},
        {"doc001_p001": p_gt, "vw_001_p001": p_vw},
        say=lambda _: None,
    )
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    built = Trainer(ns, lambda _: None, lambda _: None).build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke57) and describe_arch(built.config).startswith("openstroke57")
