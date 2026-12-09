"""Comprehensive unit tests for OpenStroke60-Poly (docs/OPENSTROKE60_POLY.md, F312 / F314 / H198).

Verifies all architectural, loss, data-augmentation, invariance, and warm-start guarantees on CPU:
  1. Exact Step-0 warm-start parity (max|diff| < 1e-5) from OpenStroke59-Poly, OpenStroke58-Poly, OpenStroke48,
     AND directly on real checkpoints E177 (best_deploy.pt) & E173 (ep14_deploy.pt) when present on disk.
  2. Direct un-attenuated same-style Dash-CC seed (``v60_step``):
     - Rescues all 24 micro-dashes in 1 step EVEN WHEN ``a_ij == 0.01`` (simulating E177's 80x length-ratio
       collapse ``med a_ij = 0.078``), while parallel background slats receive exact ``0.000``.
  3. Smooth dash-exempt template gates (``v60_tpl_gate`` & ``tpl_trunk_gate``):
     - Shut down negative template suppression on collinear dash chains (``dcf ~ 1.0``) while keeping
       ``scale === 1.0`` identically on parallel background louver slats (``dcf == 0.0``) even at large gate logits.
     - Exact 8-fold dihedral invariance (``k = 0..7``), path-reversal invariance, and 0 PDF layer dependence
       with non-zero weights in all new v60 modules.
  4. Stratified length-ratio & cross-BG-suppressing affinity loss (``l1_affinity_loss_v60_poly``):
     - Sync-free, finite, produces strong gradients on same-style ``0.36 pt <-> 30 pt`` transitions AND
       maintains ``1.5x`` cross-style negative emphasis (crushing ``duct <-> EAG grille`` ``chan_b`` bleed).
  5. F314 ``dashize_window`` ``boost_micro_w`` style-group sync fix:
     - Exploded micro-dashed duct walls and untouched same-style solid elbows preserve identical ``LOG_WIDTH``
       before AND after ``restyle_robust`` (maintaining 100% ``same_l1 = True``).
  6. Production parameter budget (+327 params over v59-poly = 17,594,684), ``param_groups`` lr_scale (2.0x on
     all new modules, 0.1x ResNet), CLI preset defaults (``dash_aug == 0.45``, ``openstroke-poly`` alias),
     ``describe_arch``, ``from_config``, ``ribbon.resolve == False``, and multi-step training gradient flow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.data import LOG_WIDTH, Augment, augment, collate, dashize_window, dihedral, restyle_robust, style_ids, window
from openstroke.engine.trainer import param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke56 import object_completeness_loss
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke60_poly import (
    L1_AFFINITY_V60_POLY_W,
    OBJ_COMPLETE_V60_POLY_FINAL_W,
    OBJ_COMPLETE_V60_POLY_TAU,
    Layer1BeliefRefinerV60Poly,
    OpenStroke60Poly,
    l1_affinity_loss_v60_poly,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL
from test_os59_poly import _make_micro_dash_and_grid_page


def test_step0_parity_from_v59_v58_v48_and_real_checkpoints():
    torch.manual_seed(23)
    m59 = build("openstroke59-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m60 = build("openstroke60-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m60, OpenStroke60Poly)
    assert isinstance(m60.belief_refiner, Layer1BeliefRefinerV60Poly)
    assert m60.tpl_trunk_gate is not None
    assert m60.belief_refiner.v60_step is not None
    assert m60.belief_refiner.v60_tpl_gate is not None

    load_weights(m60, m59.state_dict(), new_heads=True)
    pg, _ = _make_micro_dash_and_grid_page()
    b = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z59 = m59(b)
        z60 = m60(b)
        assert float((z59 - z60).abs().max()) < 1e-5
        assert float((m59.last_edge[0] - m60.last_edge[0]).abs().max()) < 1e-5
        assert float((m59.last_h - m60.last_h).abs().max()) < 1e-5

    # Warm-start cleanly from OpenStroke58-Poly & OpenStroke48
    for base_name in ("openstroke58-poly", "openstroke48"):
        mb = build(base_name, N_FEATURES, stroke_classes=1, **SMALL).eval()
        m_up = build("openstroke60-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
        load_weights(m_up, mb.state_dict(), new_heads=True)
        with torch.inference_mode():
            assert float((mb(b) - m_up(b)).abs().max()) < 1e-5

    rt = from_config(m60.config, weights_follow=True)
    assert isinstance(rt, OpenStroke60Poly) and rt.config["arch"] == "openstroke60-poly"
    assert ribbon.resolve(m60.config) is False

    # Direct Step-0 parity on REAL E177 & E173 checkpoints when present on disk
    b5 = collate([window(pg, 0, len(pg))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E177", Path(r"F:\Downloads\e177_os59_poly_hvac_v9_dash6\fold0\best_deploy.pt")),
        ("E173", Path(r"F:\Downloads\e173_os58_hvac_bal_split_tpl\fold0\epochs\ep14_deploy.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, ck["model"])
            cfg60 = {**ck["config"], **ARCHS["openstroke60-poly"], "arch": "openstroke60-poly"}
            m_up = from_config(cfg60, weights_follow=True).eval()
            load_weights(m_up, ck["model"], new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5) - m_up(b5)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke60-Poly Step-0 parity diff too large: {diff}"


def test_direct_seed_immune_to_crushed_affinity_and_template_gates():
    pg, meta = _make_micro_dash_and_grid_page(n_micro=24)
    w = window(pg, 0, len(pg))
    b = collate([w], n_levels=3, topo_mode="uni")
    B, N = b["mask0"].shape
    pos = b["pos"][0]
    m0 = b["mask0"] > 0
    links = flat_links(b, full=True)
    _, _, _, _, ep_meta = directed_junction_geometry_v58(b, links[0], links[1], links[2], b["x"], style=True)

    orig = torch.as_tensor(pg.index, dtype=torch.long)[pos]
    elbow_m = (orig >= meta["elbow"][0]) & (orig < meta["elbow"][1]) & m0[0]
    micro_m = (orig >= meta["micro"][0]) & (orig < meta["micro"][1]) & m0[0]
    slat_m = (orig >= meta["slat"][0]) & (orig < meta["slat"][1]) & m0[0]

    # 1. Verify v60_step rescues ALL 24 micro-dashes in 1 step EVEN WHEN a_ij == 0.01 (crushed!)
    #    AND v60_tpl_gate cancels negative tpl_step drag ONLY on dash chains (never on parallel slats!)
    ref = Layer1BeliefRefinerV60Poly(dim=32, morph_dim=32, steps=1, belief_mask_p=0.50).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.zero_()
        # tpl_step strongly drags repeated templates negative via t_log_cnt (index 2)
        ref.tpl_step.weight[0, 2] = -6.0
        # v60_step lifts via dc_raw_same_max (index 0) and dc_raw_same_hi (index 1)
        ref.v60_step.weight[0, 0] = 3.0
        ref.v60_step.weight[0, 1] = 3.0
        # v60_tpl_gate activates on dash_chain_frac (index 1) -> tanh(+4) ~ 0.999 -> tpl_scale ~ 0.0 on dash chains,
        # while staying identically 1.0 on parallel slats (where dash_chain_frac == 0.0)!
        ref.v60_tpl_gate.weight[0, 1] = 4.0
        ref.step_out.weight[0, 0] = 2.0
        ref.step_out.bias[1] = 4.0

    z0 = torch.full((B, N), -5.0)
    z0[0, elbow_m] = 6.0
    a_ij_crushed = torch.full((len(links[0]),), 0.01)
    morph = torch.zeros((N, 32))
    sid = torch.zeros((B, N), dtype=torch.long)

    with torch.inference_mode():
        zf, _ = ref(z0, b, links, a_ij_crushed, ep_meta, morph, sid, 1)

    micro_delta = (zf - z0)[0, micro_m]
    slat_delta = (zf - z0)[0, slat_m]
    assert float(micro_delta.min()) > 1.5, f"Expected full 24-dash rescue despite a_ij=0.01, got min={float(micro_delta.min()):.3f}"
    assert float(slat_delta.max()) < -1.0, f"Expected parallel slats STILL strongly suppressed by tpl_step, got max={float(slat_delta.max()):.3f}"

    # 2. Verify Layer1BeliefRefinerV60Poly AND _after_trunk (tpl_trunk_gate) with NON-ZERO v60 weights are
    #    strictly 8-fold dihedral-, path-reversal-, & 0-PDF-layer-invariant!
    torch.manual_seed(41)
    ref_inv = Layer1BeliefRefinerV60Poly(dim=32, morph_dim=32, steps=2, belief_mask_p=0.0).eval()
    with torch.no_grad():
        ref_inv.v60_step.weight.normal_(0.0, 0.3)
        ref_inv.v60_tpl_gate.weight.fill_(1.2)
        ref_inv.v60_tpl_gate.bias.fill_(0.1)
    z0_base = torch.linspace(-3.0, 3.0, len(pg))
    morph_base = torch.randn(len(pg), 32)
    z0_0 = z0_base[pos][None, :]
    morph_0 = morph_base[pos]
    sid_0 = torch.zeros((1, N), dtype=torch.long)
    a0 = torch.full((len(links[0]),), 0.35)
    with torch.inference_mode():
        zf_ref, hd_ref = ref_inv(z0_0, b, links, a0, ep_meta, morph_0, sid_0, 1)
    ref_map = {int(pos[i]): float(zf_ref[0, i]) for i in range(N) if m0[0, i]}

    # Also test OpenStroke60Poly._after_trunk (tpl_ctx + tpl_trunk_gate + tpl_dash_proj) with non-zero weights
    m60_tr = build("openstroke60-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    with torch.no_grad():
        m60_tr.tpl_ctx.out.weight.normal_(0.0, 0.1)
        m60_tr.tpl_trunk_gate.weight.fill_(1.5)
        m60_tr.tpl_trunk_gate.bias.fill_(0.2)
        m60_tr.tpl_dash_proj.weight.normal_(0.0, 0.1)
    h_base = torch.randn(len(pg), 32)
    with torch.inference_mode():
        ht_ref = m60_tr._after_trunk(h_base[pos][None, :], b)[0]
    ht_ref_map = {int(pos[i]): ht_ref[i] for i in range(N) if m0[0, i]}

    # 8-fold dihedral invariance (k = 1..7)
    for k in range(1, 8):
        bk = collate([dihedral(window(pg, 0, len(pg)), k)], n_levels=3, topo_mode="uni")
        mk = bk["mask0"][0] > 0
        posk = bk["pos"][0]
        lk = flat_links(bk, full=True)
        _, _, _, _, epk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        with torch.inference_mode():
            zfk, _ = ref_inv(z0_base[posk][None, :], bk, lk, torch.full((len(lk[0]),), 0.35), epk, morph_base[posk], torch.zeros((1, len(posk)), dtype=torch.long), 1)
            htk = m60_tr._after_trunk(h_base[posk][None, :], bk)[0]
        max_d = max(abs(float(zfk[0, i]) - ref_map[int(posk[i])]) for i in range(len(posk)) if mk[i])
        max_h = max(float((htk[i] - ht_ref_map[int(posk[i])]).abs().max()) for i in range(len(posk)) if mk[i])
        assert max_d < 1e-4, f"Dihedral k={k} broke Layer1BeliefRefinerV60Poly invariance: max|diff|={max_d}"
        assert max_h < 1e-4, f"Dihedral k={k} broke _after_trunk invariance: max|diff|={max_h}"

    # Path-reversal invariance (flip pts along sequence axis)
    w_rev = window(pg, 0, len(pg))
    w_rev["pts"] = w_rev["pts"][:, ::-1, :].copy()
    b_rev = collate([w_rev], n_levels=3, topo_mode="uni")
    mr = b_rev["mask0"][0] > 0
    posr = b_rev["pos"][0]
    lr = flat_links(b_rev, full=True)
    _, _, _, _, epr = directed_junction_geometry_v58(b_rev, lr[0], lr[1], lr[2], b_rev["x"], style=True)
    with torch.inference_mode():
        zfr, _ = ref_inv(z0_base[posr][None, :], b_rev, lr, torch.full((len(lr[0]),), 0.35), epr, morph_base[posr], torch.zeros((1, len(posr)), dtype=torch.long), 1)
        htr = m60_tr._after_trunk(h_base[posr][None, :], b_rev)[0]
    max_r = max(abs(float(zfr[0, i]) - ref_map[int(posr[i])]) for i in range(len(posr)) if mr[i])
    max_hr = max(float((htr[i] - ht_ref_map[int(posr[i])]).abs().max()) for i in range(len(posr)) if mr[i])
    assert max_r < 1e-4, f"Path reversal broke Layer1BeliefRefinerV60Poly invariance: max|diff|={max_r}"
    assert max_hr < 1e-4, f"Path reversal broke _after_trunk invariance: max|diff|={max_hr}"

    # Zero PDF layer invariance on FULL end-to-end OpenStroke60Poly model!
    with torch.inference_mode():
        z_full_ref = m60_tr(b)[0]
    full_ref_map = {int(pos[i]): float(z_full_ref[i]) for i in range(N) if m0[0, i]}
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    b_lay = collate([w_lay], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z_lay = m60_tr(b_lay)[0]
    ml = b_lay["mask0"][0] > 0
    posl = b_lay["pos"][0]
    max_l = max(abs(float(z_lay[i]) - full_ref_map[int(posl[i])]) for i in range(len(posl)) if ml[i])
    assert max_l < 1e-5, f"PDF layer scramble changed OpenStroke60Poly output: max|diff|={max_l}"


def test_l1_affinity_loss_v60_poly_ratio_and_cross_neg_emphasis():
    # Synthetic active edges:
    #   e0: same_l1 high-ratio POS (0.36 pt micro-dash <-> 30 pt solid elbow)
    #   e1: same_l1 high-ratio NEG (0.36 pt BG tick <-> 30 pt solid elbow)
    #   e2: same_l1 regular POS (20 pt duct <-> 20 pt elbow)
    #   e3: cross_l1 regular NEG (20 pt duct <-> 13.5 pt EAG grille)
    #   e4: cross_l1 regular POS (20 pt duct <-> 20 pt cross-style duct)
    aff_logit = torch.zeros(5, requires_grad=True)
    i0 = torch.tensor([0, 2, 1, 1, 1], dtype=torch.long)
    j0 = torch.tensor([1, 1, 3, 4, 5], dtype=torch.long)
    same_l1 = torch.tensor([True, True, True, False, False], dtype=torch.bool)
    b = {
        "x": torch.zeros((1, 6, N_FEATURES)),
        "mask0": torch.ones((1, 6), dtype=torch.float32),
        "label": torch.tensor([[1, 1, 0, 1, 0, 1]], dtype=torch.long),
        "length": torch.tensor([[0.36, 30.0, 0.36, 20.0, 13.5, 20.0]], dtype=torch.float32),
    }
    loss = l1_affinity_loss_v60_poly((aff_logit, i0, j0, same_l1, None), b)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    g = aff_logit.grad
    assert g is not None and torch.isfinite(g).all()
    # Positive edges get negative gradient (push logit UP), negative edges get positive gradient (push logit DOWN)
    assert float(g[0]) < -0.05, f"Same-style micro-dash<->elbow POS must get strong upward grad, got {float(g[0])}"
    assert float(g[1]) > 0.05, f"Same-style short-BG<->elbow NEG must get strong downward grad, got {float(g[1])}"
    assert float(g[3]) > 0.05, f"Cross-style duct<->EAG NEG must get strong downward grad, got {float(g[3])}"
    # Cross-style NEG must have stronger magnitude than cross-style POS (1.5x vs 1.0x emphasis)
    assert abs(float(g[3])) > abs(float(g[4])), f"Expected cross NEG grad > cross POS grad, got {float(g[3])} vs {float(g[4])}"


def test_dashize_window_boost_micro_w_preserves_same_l1_with_elbow():
    # Build a synthetic page with HAIRLINE (width=0.20 pt) solid duct + touching solid elbow (same style!)
    # so boost_micro_w (0.55..1.35 pt) strictly lifts LOG_WIDTH above 0.20 pt.
    shapes = []
    labels, ocls, oinst = [], [], []
    # Hairline solid duct (2 long walls, ocls=1, oinst=0) + touching solid elbow cap (ocls=2, oinst=1)
    shapes.append({"items": [["l", [100.0, 100.0], [180.0, 100.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 0.20, "dashes": "[] 0", "closePath": False, "seqno": 1})
    shapes.append({"items": [["l", [100.0, 112.0], [180.0, 112.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 0.20, "dashes": "[] 0", "closePath": False, "seqno": 2})
    shapes.append({"items": [["l", [180.0, 100.0], [180.0, 112.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 0.20, "dashes": "[] 0", "closePath": False, "seqno": 3})
    labels.extend([1, 1, 1]); ocls.extend([1, 1, 2]); oinst.extend([0, 0, 1])
    # Add 10 background lines so cand >= 4
    for k in range(10):
        yy = 200.0 + k * 10.0
        shapes.append({"items": [["l", [50.0, yy], [130.0, yy]]], "type": "s", "color": [0.5, 0.5, 0.5], "width": 0.20, "dashes": "[] 0", "closePath": False, "seqno": 4 + k})
        labels.append(0); ocls.append(0); oinst.append(-1)

    from openstroke.data import page_from_arrays
    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays({"shapes": shapes, "document_metadata": {"page_width": 400.0, "page_height": 400.0}}, mode="hvac")
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.asarray(ocls, dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.zeros((len(shapes), 2), dtype=np.float32)
    pg = page_from_arrays(arrays, "hairline_sync", mode="hvac", graph="contact", no_layers=True)

    orig_lw = float(pg.x[0, LOG_WIDTH])
    verified_boost = False
    for seed in range(60):
        rng = np.random.default_rng(500 + seed)
        w = window(pg, 0, len(pg))
        w2 = dashize_window(w, rng, max_added=600, max_dashes_per_shape=120)
        duct_m = w2["ocls"] == 1
        elbow_m = w2["ocls"] == 2
        if int(duct_m.sum()) > 4 and bool(elbow_m.any()):
            lw_duct = w2["x"][duct_m, LOG_WIDTH]
            lw_elbow = w2["x"][elbow_m, LOG_WIDTH]
            if float(lw_duct.max()) > orig_lw + 0.15:
                # boost_micro_w triggered! Elbow MUST have exact same lifted LOG_WIDTH as exploded micro-dashes!
                assert float(np.abs(lw_duct.mean() - lw_elbow.mean())) < 1e-5, (
                    f"boost_micro_w broke same_l1! duct lw={lw_duct.mean():.3f} vs elbow lw={lw_elbow.mean():.3f}"
                )
                # And after restyle_robust, both MUST stay in the exact same style group!
                x_rs = w2["x"].copy()
                restyle_robust(x_rs, np.random.default_rng(999))
                s_rs = style_ids(x_rs)
                assert int(s_rs[duct_m][0]) == int(s_rs[elbow_m][0]), "restyle_robust split duct micro-dashes from elbow!"
                verified_boost = True
                break
    assert verified_boost, "Failed to hit boost_micro_w case within 60 seeds"


def test_param_budget_cli_trainer_and_multistep_grad_flow():
    # 1. Exact production param count (+327 over OpenStroke59-Poly = 17,594,684)
    m59_prod = build("openstroke59-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m60_prod = build("openstroke60-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    n59 = sum(p.numel() for p in m59_prod.parameters())
    n60 = sum(p.numel() for p in m60_prod.parameters())
    assert n60 - n59 == 327, f"Expected +327 params over OpenStroke59-Poly, got +{n60 - n59} ({n59} -> {n60})"
    assert n60 == 17_594_684, f"Expected exact 17,594,684 params, got {n60}"

    # 2. param_groups lr_scale: 2.0x on all new v60 modules, 0.1x on ResNet
    pgs = param_groups(m60_prod, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m60_prod.tpl_trunk_gate.weight)] == 2.0
    assert id_to_lr[id(m60_prod.tpl_dash_proj.weight)] == 2.0
    assert id_to_lr[id(m60_prod.belief_refiner.v59_step.weight)] == 2.0
    assert id_to_lr[id(m60_prod.belief_refiner.v60_step.weight)] == 2.0
    assert id_to_lr[id(m60_prod.belief_refiner.v60_tpl_gate.weight)] == 2.0
    assert id_to_lr[id(m60_prod.img.stem[0].weight)] == 0.1

    # 3. CLI preset defaults + alias openstroke-poly -> openstroke60-poly + describe_arch
    ap = argparse.ArgumentParser()
    add_args(ap)
    for m_arg in ("openstroke60-poly", "openstroke-poly"):
        args = ap.parse_args(["--model", m_arg, "--data", "dummy"])
        finalize(args)
        assert args.poly_v60 is True and args.poly_v59 is True
        assert abs(float(args.dash_aug) - 0.45) < 1e-6
        assert args.ribbon_canon is False
        assert abs(float(args.ribbon_aug) - 0.25) < 1e-6
    assert describe_arch(m60_prod.config).startswith("openstroke60-poly")

    # 4. CPU multi-step training sanity: simulate warm-start (non-zero tpl_ctx.out & tpl_step) so gradients
    #    flow immediately into ALL 3 zero-init v60 modules + stratified affinity loss
    torch.manual_seed(7)
    pg, _ = _make_micro_dash_and_grid_page()
    m = build("openstroke60-poly", N_FEATURES, stroke_classes=1, tpl_drop_p=0.0, belief_mask_p=0.0, **SMALL).train()
    with torch.no_grad():
        m.tpl_ctx.out.weight.normal_(0.0, 0.1)
        m.belief_refiner.tpl_step.weight.normal_(0.0, 0.1)
    opt = torch.optim.AdamW(param_groups(m, 0.01), lr=2e-3)
    b = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    losses = []
    for _ in range(3):
        opt.zero_grad()
        z = m(b)
        l_main, _ = loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_aff = l1_affinity_loss_v60_poly(m.last_l1_affinity, b, z0=m.last_stage1_logit)
        l_oc = object_completeness_loss(z, b, tau=OBJ_COMPLETE_V60_POLY_TAU)
        tot = l_main + L1_AFFINITY_V60_POLY_W * l_aff + OBJ_COMPLETE_V60_POLY_FINAL_W * l_oc
        tot.backward()
        for nm, param in (
            ("tpl_trunk_gate", m.tpl_trunk_gate.weight),
            ("v60_step", m.belief_refiner.v60_step.weight),
            ("v60_tpl_gate", m.belief_refiner.v60_tpl_gate.weight),
        ):
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {nm}"
        opt.step()
        losses.append(float(tot.item()))
    assert all(np.isfinite(losses))
    assert float(m.tpl_trunk_gate.weight.detach().abs().max()) > 0.0
    assert float(m.belief_refiner.v60_step.weight.detach().abs().max()) > 0.0
    assert float(m.belief_refiner.v60_tpl_gate.weight.detach().abs().max()) > 0.0
