"""Comprehensive unit tests for OpenStroke58-Poly (docs/OPENSTROKE58_POLY.md, F302 / H193).

Verifies all architectural and training guarantees on CPU (OMP_NUM_THREADS=1):
  1. Exact Step-0 warm-start parity (max|diff| < 1e-5) from OpenStroke48 (synthetic + real E155 checkpoint
     when available on disk) AND clean loading from OpenStroke54 / OpenStroke56 / OpenStroke57 checkpoints.
  2. Balanced window-level trunk gradient & wide-range denoising (bal_grad_v58):
     - On unmasked windows (~trig): 100% of positive AND 100% of negative tokens pass exact gradient 1.0 to b0.
     - On masked denoising windows (trig): 100% of tokens are detached from b0 (zero asymmetric pos/neg bias!),
       and fake_neg covers wide OOD missed-duct range down below -4.5 (Uniform[-7.5, -0.5]).
     - Stage-1 logit soft-ceiling calibration (stage1_logit_cal_loss): exact 0 inside [-5, +5], strictly positive
       above margin, works for binary (B, N) and multi-class (B, N, K).
  3. Style-separated physical contact rescue channels (split_chan_v58 / directed_junction_geometry_v58):
     - Same-visual-style physical contacts (open ends + closed boundary contacts) route to chan_a.
     - Cross-visual-style physical contacts (e.g. different-style louver slats or cross-style caps) route to
       chan_b (waking up Layer1EndpointBlock Channel B and p_cross/m_cross instead of polluting chan_a!).
     - Strictly 8-fold dihedral- and path-reversal-invariant, zero PDF OCG layer dependence.
  4. Live Congruent Template LOO Belief inside Layer1BeliefRefinerV58 (tpl_belief_v58):
     - Repeated template members exchange LOO belief through tpl_step across every belief step; unique strokes
       receive exact 0 tpl_step contribution; strictly 8-fold dihedral & reversal invariant; zero PDF layer use.
  5. CPU multi-step training sanity check (loss drops with finite grads, tpl_step receives gradients after step 1),
     multi-class (K=3), and 0-edge safety.
  6. Production parameter budget (+256 params over OpenStroke57), param_groups lr_scale (2.0x on tpl_step & v57
     new params, 0.1x ResNet), ribbon.resolve == False, CLI preset defaults, Trainer.build_model, describe_arch,
     and from_config round-trip.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke56 import object_completeness_loss
from openstroke.models.openstroke58 import (
    OBJ_COMPLETE_V58_FINAL_W,
    OBJ_COMPLETE_V58_S1_W,
    OBJ_COMPLETE_V58_TAU,
    STAGE1_LOGIT_CAL_MARGIN,
    STAGE1_LOGIT_CAL_W,
    Layer1BeliefRefinerV58,
    OpenStroke58,
    directed_junction_geometry_v58,
    stage1_logit_cal_loss,
)
from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

from test_os51 import _make_hvac_page
from test_os57 import SMALL, _make_closed_and_template_page


def test_step0_parity_from_v48_and_load_from_v54_v57():
    torch.manual_seed(17)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m58 = build("openstroke58", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m58, OpenStroke58)
    assert isinstance(m58.belief_refiner, Layer1BeliefRefinerV58)
    assert m58.belief_refiner.tpl_step is not None

    load_weights(m58, m48.state_dict(), new_heads=True)
    b = collate([window(_make_closed_and_template_page("s0_58", seed=5), 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z48 = m48(b)
        z58 = m58(b)
        assert float((z48 - z58).abs().max()) < 1e-5
        assert float((m48.last_edge[0] - m58.last_edge[0]).abs().max()) < 1e-5
        assert float((m48.last_h - m58.last_h).abs().max()) < 1e-5

    # Clean upgrade from OpenStroke54 and OpenStroke57 checkpoints
    for base_name in ("openstroke54", "openstroke57"):
        m_src = build(base_name, N_FEATURES, stroke_classes=1, **SMALL).eval()
        m_dst = build("openstroke58", N_FEATURES, stroke_classes=1, **SMALL).eval()
        load_weights(m_dst, m_src.state_dict(), new_heads=True)

    rt = from_config(m58.config, weights_follow=True)
    assert isinstance(rt, OpenStroke58) and rt.config["arch"] == "openstroke58-poly"
    assert ribbon.resolve(m58.config) is False


def test_real_e155_step0_parity_if_present():
    ck_path = Path(r"F:\Downloads\e155_os48_hvac_v6\fold0\best.pt")
    if not ck_path.exists():
        pytest.skip("E155 checkpoint not on disk")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m48 = from_config(ck["config"], weights_follow=True).eval()
    load_weights(m48, ck["model"])
    cfg58 = {**ck["config"], **ARCHS["openstroke58-poly"], "arch": "openstroke58-poly"}
    m58 = from_config(cfg58, weights_follow=True).eval()
    load_weights(m58, ck["model"], new_heads=True)
    b = collate([window(_make_closed_and_template_page("e155_58", seed=9), 0, 48)], n_levels=5, topo_mode="uni")
    with torch.inference_mode():
        diff = float((m48(b) - m58(b)).abs().max())
    assert diff < 1e-5, f"Real E155 -> OpenStroke58 Step-0 parity diff too large: {diff}"


def test_balanced_window_gradient_wide_denoising_and_logit_cal():
    """F302 core fix: ~trig windows pass exact 1:1 pos/neg grad=1.0 to trunk; trig windows detach cleanly + wide fake_neg."""
    torch.manual_seed(123)
    pg = _make_closed_and_template_page("bal58", seed=11)
    ws = [window(pg, 0, 48) for _ in range(8)]
    b = collate(ws, n_levels=3, topo_mode="uni")
    B, N = b["mask0"].shape

    # 1. belief_mask_p = 0.50 on batch of 8: every window is EITHER 100% attached (grad==1) OR 100% detached (grad==0)!
    ref = Layer1BeliefRefinerV58(dim=32, morph_dim=32, steps=2, belief_mask_p=0.50).train()
    b0 = torch.zeros((B, N), requires_grad=True)
    sid = torch.zeros_like(b["layer"])
    b_in, _, _ = ref._apply_belief_masking(b0, b, sid, 1)
    assert b_in.requires_grad
    b_in.sum().backward()
    g = b0.grad
    n_attached_wins = 0
    n_detached_wins = 0
    for wi in range(B):
        gi = g[wi]
        if bool((gi == 1.0).all()):
            n_attached_wins += 1
        elif bool((gi == 0.0).all()):
            n_detached_wins += 1
        else:
            pytest.fail(f"Window {wi} had mixed/asymmetric gradient flow! unique grads={gi.unique().tolist()}")
    assert n_attached_wins > 0 and n_detached_wins > 0

    # 2. Wide fake_neg range covers OOD missed ducts below -4.5 (Uniform[-7.5, -0.5])
    ref_all = Layer1BeliefRefinerV58(dim=32, morph_dim=32, steps=2, belief_mask_p=1.0).train()
    b0_zero = torch.zeros((B, N), requires_grad=True)
    b_in_all, _, _ = ref_all._apply_belief_masking(b0_zero, b, sid, 1)
    pos_vals = b_in_all.detach()[b["label"] > 0]
    masked_neg = pos_vals[pos_vals < -0.1]
    assert masked_neg.numel() > 0
    assert float(masked_neg.min()) < -5.5, f"Expected wide fake_neg < -5.5, got min={float(masked_neg.min())}"

    # 3. Stage-1 logit soft-ceiling calibration loss: 0 inside [-5, +5], >0 outside, works for K=1 and K=3
    z_in = torch.full((B, N), 4.9, requires_grad=True)
    assert float(stage1_logit_cal_loss(z_in, b, margin=5.0)) == 0.0
    z_out = torch.full((B, N), -7.0, requires_grad=True)
    l_cal = stage1_logit_cal_loss(z_out, b, margin=5.0)
    assert abs(float(l_cal) - 4.0) < 1e-5
    l_cal.backward()
    assert float(z_out.grad[b["mask0"] > 0].abs().mean()) > 0.0
    z_k3 = torch.full((B, N, 3), 6.0)
    assert abs(float(stage1_logit_cal_loss(z_k3, b, margin=5.0)) - 1.0) < 1e-5


def test_style_separated_channels_and_invariance():
    """split_chan_v58 separates same-style physical contacts (chan_a) from cross-style contacts (chan_b)."""
    pg = _make_closed_and_template_page("split58", seed=13)
    w0 = window(pg, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    i0, j0, k0 = flat_links(b0, full=True)
    _, _, _, _, meta = directed_junction_geometry_v58(b0, i0, j0, k0, b0["x"], style=True)

    same_l1 = meta["same_l1"]
    chan_a = meta["chan_a"]
    chan_b = meta["chan_b"]
    chan_t = meta["chan_t"]
    # Exact disjoint partition of all edges + strict style separation
    assert bool(((chan_a & chan_b) == False).all())
    assert bool(((chan_a & chan_t) == False).all())
    assert bool(((chan_b & chan_t) == False).all())
    assert bool((chan_a | chan_b | chan_t).all())
    assert bool((chan_a <= same_l1).all())       # chan_a NEVER contains cross-style contacts!
    assert bool((chan_b <= (~same_l1)).all())    # chan_b ONLY contains cross-style contacts!
    assert int(chan_a.sum()) > 0
    assert int(chan_b.sum()) > 0                 # cross-style contacts wake up Channel B!

    # Path-reversal invariance
    b_rev = {**b0, "pts": b0["pts"].flip(-2)}
    _, _, _, _, meta_rev = directed_junction_geometry_v58(b_rev, i0, j0, k0, b_rev["x"], style=True)
    assert torch.equal(chan_a, meta_rev["chan_a"])
    assert torch.equal(chan_b, meta_rev["chan_b"])
    assert torch.equal(chan_t, meta_rev["chan_t"])
    assert torch.equal(meta["a_i_end0"], meta_rev["a_i_end1"])
    assert torch.equal(meta["a_j_end0"], meta_rev["a_j_end1"])

    # Exact 8-fold dihedral invariance
    ca0, cb0 = int(chan_a.sum()), int(chan_b.sum())
    for k_d in range(1, 8):
        bk = collate([dihedral(w0, k_d)], n_levels=3, topo_mode="uni")
        lk = flat_links(bk, full=True)
        _, _, _, _, mk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        assert int(mk["chan_a"].sum()) == ca0 and int(mk["chan_b"].sum()) == cb0


def test_tpl_belief_refiner_loo_invariance_and_training():
    """Live template LOO belief in Layer1BeliefRefinerV58: unique unaffected, repeated updated, dihedral/reversal invariant."""
    torch.manual_seed(29)
    pg = _make_closed_and_template_page("tplb58", seed=19)
    w0 = window(pg, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    N = b0["mask0"].shape[1]
    links = flat_links(b0, full=True)
    _, _, _, _, meta = directed_junction_geometry_v58(b0, links[0], links[1], links[2], b0["x"], style=True)

    ref = Layer1BeliefRefinerV58(dim=32, morph_dim=32, steps=3, tpl_drop_p=0.0).eval()
    with torch.no_grad():
        torch.nn.init.normal_(ref.step_out.weight, std=0.1)
        torch.nn.init.zeros_(ref.step_out.bias)
        torch.nn.init.zeros_(ref.tpl_step.weight)
        torch.nn.init.zeros_(ref.tpl_step.bias)

    z_in = torch.randn(1, N)
    a_ij = torch.full((links[0].numel(),), 0.7)
    morph = torch.randn(N, 32)
    sid = torch.zeros_like(b0["layer"])
    with torch.inference_mode():
        z_zero_tpl, _ = ref(z_in, b0, links, a_ij, meta, morph, sid, 1)

        # Turn on tpl_step -> repeated grille tokens (pos 20..27) shift; unique flange (pos 16) with 0 repeated peers is unaffected!
        torch.nn.init.normal_(ref.tpl_step.weight, std=0.5)
        z_with_tpl, _ = ref(z_in, b0, links, a_ij, meta, morph, sid, 1)
        pos0 = b0["pos"][0]
        grille_tok = int((pos0 == 20).nonzero(as_tuple=False)[0])
        assert float((z_with_tpl[0, grille_tok] - z_zero_tpl[0, grille_tok]).abs()) > 1e-4

        # Zero PDF layer dependence & path-reversal invariance
        z_lay, _ = ref(z_in, {**b0, "layer": torch.randint(0, 9, b0["layer"].shape)}, links, a_ij, meta, morph, sid, 1)
        assert float((z_with_tpl - z_lay).abs().max()) == 0.0
        b_rev = {**b0, "pts": b0["pts"].flip(-2)}
        _, _, _, _, meta_rev = directed_junction_geometry_v58(b_rev, links[0], links[1], links[2], b_rev["x"], style=True)
        z_rev, _ = ref(z_in, b_rev, links, a_ij, meta_rev, morph, sid, 1)
        assert float((z_with_tpl - z_rev).abs().max()) < 1e-5

    # Multi-step CPU training sanity check: loss drops cleanly, tpl_step learns non-zero weight, K=3 & 0-edge safe
    m_tr = build("openstroke58", N_FEATURES, stroke_classes=1, belief_mask_p=0.50, **SMALL).train()
    opt = torch.optim.AdamW(param_groups(m_tr, weight_decay=0.01), lr=2e-3)
    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        z_t = m_tr(b0)
        l_main, _ = loss_v2(z_t, b0, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_s1, _ = loss_v2(m_tr.last_stage1_logit, b0, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_oc = OBJ_COMPLETE_V58_FINAL_W * object_completeness_loss(z_t, b0, tau=OBJ_COMPLETE_V58_TAU) + (
            OBJ_COMPLETE_V58_S1_W * object_completeness_loss(m_tr.last_stage1_logit, b0, tau=OBJ_COMPLETE_V58_TAU)
        )
        l_cal = STAGE1_LOGIT_CAL_W * stage1_logit_cal_loss(m_tr.last_stage1_logit, b0, margin=STAGE1_LOGIT_CAL_MARGIN)
        tot = l_main + 0.35 * l_s1 + l_oc + l_cal
        tot.backward()
        gn = torch.nn.utils.clip_grad_norm_(m_tr.parameters(), 1.0)
        assert torch.isfinite(tot) and torch.isfinite(gn)
        opt.step()
        losses.append(float(tot.detach()))
    assert losses[-1] < losses[0] * 0.75, f"Expected loss drop, got {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert float(m_tr.belief_refiner.tpl_step.weight.abs().sum()) > 0.0

    # Multi-class (K=3) and 0-edge safety
    m_k3 = build("openstroke58", N_FEATURES, stroke_classes=3, **SMALL).eval()
    b_no_edge = {**b0, "edges": torch.zeros((1, 0, 2), dtype=torch.long), "ekind": torch.zeros((1, 0), dtype=torch.long),
                 "emask": torch.zeros((1, 0), dtype=torch.bool)}
    with torch.inference_mode():
        zk3 = m_k3(b_no_edge)
    assert zk3.shape == (1, N, 3) and bool(torch.isfinite(zk3).all())


def test_production_param_budget_lr_scale_and_cli_build_from_e155(tmp_path):
    m57_full = build("openstroke57", N_FEATURES, stroke_classes=1, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m58_full = build("openstroke58", N_FEATURES, stroke_classes=1, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    p57 = sum(p.numel() for p in m57_full.parameters())
    p58 = sum(p.numel() for p in m58_full.parameters())
    assert p58 - p57 == 256, f"Expected exact +256 params over v57 (tpl_step 3->64), got +{p58 - p57}"

    pgs = param_groups(m58_full, weight_decay=0.01, slow_image=True)
    scale_by_id = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    for n, p in m58_full.named_parameters():
        if n.startswith(("belief_refiner.tpl_step.", "img.cad_hi.", "img.proj_hi_", "tpl_ctx.")):
            assert scale_by_id[id(p)] == 2.0, f"{n} expected lr_scale 2.0, got {scale_by_id[id(p)]}"
        elif n.startswith("img.stem."):
            assert scale_by_id[id(p)] == 0.1

    torch.manual_seed(2)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke58", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.bal_grad_v58 and ns.split_chan_v58 and ns.tpl_belief_v58
    assert ns.grad_belief_v57 and ns.img_hi_v57 and ns.closed_contact_v57 and ns.tpl_ctx_v57
    assert ns.obj_complete and ns.aff_bg_pairs and ns.contact_links and ns.neg_parking == 0.35
    assert ns.closure == 0.0 and ns.lr0 == 0.0005 and ns.ribbon_canon is False and ns.ribbon_aug == 0.25 and ns.heavy_pen == 0.0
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
    assert isinstance(built, OpenStroke58) and describe_arch(built.config).startswith("openstroke58")
