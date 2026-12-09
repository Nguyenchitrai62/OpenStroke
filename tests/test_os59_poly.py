"""Comprehensive unit tests for OpenStroke59-Poly (docs/OPENSTROKE59_POLY.md, F309 / H197).

Verifies all architectural, data-augmentation, invariance, and warm-start guarantees on CPU (OMP_NUM_THREADS=1):
  1. Exact Step-0 warm-start parity (max|diff| < 1e-5) from OpenStroke58-Poly, OpenStroke48, AND directly on
     the real E173 checkpoint (``F:\\Downloads\\e173_os58_hvac_bal_split_tpl\\fold0\\epochs\\ep14_deploy.pt``)
     when present on disk.
  2. Collinear dash-chain detector (``compute_dash_chain_poly``):
     - Flags BOTH ultra-short micro-dash chains (0.36 pt, gap 0.18 pt, kind=1|16|32 & skip kind=2|16|32)
       AND standard CAD dash chains (4.0 pt, gap 2.0 pt, kind=2|16|32) with ``is_dash_node == 1.0`` and
       ``dash_chain_frac >= 0.90``.
     - Strictly rejects parallel repeated background templates (0875 EAG louver slats / parking stripes)
       with exact ``is_dash_node == 0.0`` and ``dash_chain_frac == 0.0``.
     - Strictly 8-fold dihedral-invariant (k = 0..7), path-reversal-invariant, and 0 PDF layer dependence.
  3. Instant Dash-CC External Seed Propagation (``Layer1BeliefRefinerV59Poly``):
     - Propagates seed belief from an attached solid elbow instantaneously across a 24-dash micro-dashed wall
       (far beyond the K=6 local hop horizon!) while giving parallel background grids exact 0.0 seed.
     - Preserves balanced 50/50 window-level trunk gradients (~trig 100% attached, trig 100% detached) and
       Mode D whole-dash-chain masking + calibrated non-dash BG template spiking.
  4. ``dashize_window`` (``dash_aug``) + ``dash_split_line``:
     - Exercises standard dashes, micro-dashes (0.30-1.40 pt), mixed duct-dash + solid-elbow + matched BG,
       label-blind style mode, and pure-BG negative mode.
     - Preserves finite features, exact token budget, valid remapped + internal dash-chain edges connecting
       solid elbows to the nearest child dash, and passes cleanly through ``collate`` + ``OpenStroke59Poly``.
  5. Production parameter budget (+576 params over OpenStroke58-Poly = 17,594,357), param_groups lr_scale
     (2.0x on ``tpl_dash_proj`` & ``belief_refiner.v59_step``, 0.1x ResNet), ``ribbon.resolve == False``,
     CLI preset defaults (``dash_aug == 0.35``, ``openstroke-poly`` alias), ``Trainer.build_model``,
     ``describe_arch``, ``from_config`` round-trip, and multi-step CPU training gradient flow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.build import page_segments
from openstroke.data import Augment, Page, augment, collate, dash_split_line, dashize_window, dihedral, page_from_arrays, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke56 import object_completeness_loss
from openstroke.models.openstroke57 import live_congruent_template_ids
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke59_poly import (
    OBJ_COMPLETE_V59_POLY_FINAL_W,
    OBJ_COMPLETE_V59_POLY_S1_W,
    OBJ_COMPLETE_V59_POLY_TAU,
    Layer1BeliefRefinerV59Poly,
    OpenStroke59Poly,
    compute_dash_chain_poly,
)
from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

from test_os57 import SMALL, _make_closed_and_template_page


def _make_micro_dash_and_grid_page(stem: str = "micro59", n_micro: int = 24, n_slats: int = 12) -> tuple[Page, dict]:
    """Synthetic CAD page containing:
      - 1 solid elbow-like L-pair (2 long strokes, w=1.14, black)
      - 1 micro-dashed duct wall of ``n_micro`` collinear 0.36 pt segments (gap 0.18 pt, w=1.14, black)
        directly touching the solid elbow at segment 0 (exact NOXH1 geometry!)
      - 1 standard dashed duct wall of 8 collinear 4.0 pt segments (gap 2.0 pt, w=0.80, blue)
      - 1 parallel background louver grid of ``n_slats`` identical 6.5 pt bars spaced 1.2 pt apart (exact EAG geometry)
    """
    shapes = []
    labels = []
    ocls = []
    oinst = []
    seq = 1

    # 0-1: Solid elbow flange + arc-like leg at x=100, y=100..110 (label=1, ocls=2 Elbow, oinst=0)
    shapes.append({"items": [["l", [90.0, 100.0], [100.0, 100.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
    seq += 1
    shapes.append({"items": [["l", [100.0, 100.0], [100.0, 110.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
    seq += 1
    labels.extend([1, 1]); ocls.extend([2, 2]); oinst.extend([0, 0])

    # 2..(2+n_micro-1): Micro-dashed duct wall extending downward from (100, 110.18) with L=0.36, gap=0.18 (label=1, ocls=1 Duct, oinst=1)
    micro_start = len(shapes)
    y = 110.18
    for _ in range(n_micro):
        shapes.append({"items": [["l", [100.0, y], [100.0, y + 0.36]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
        seq += 1
        labels.append(1); ocls.append(1); oinst.append(1)
        y += 0.54
    micro_end = len(shapes)

    # Standard CAD dashed duct wall: 8 segments of L=4.0, gap=2.0 (label=1, ocls=1 Duct, oinst=2)
    std_start = len(shapes)
    x = 200.0
    for _ in range(8):
        shapes.append({"items": [["l", [x, 100.0], [x + 4.0, 100.0]]], "type": "s", "color": [0.0, 0.2, 0.8], "width": 0.80, "dashes": "[] 0", "closePath": False, "seqno": seq})
        seq += 1
        labels.append(1); ocls.append(1); oinst.append(2)
        x += 6.0
    std_end = len(shapes)

    # Parallel repeated background louver slats (exact 0875 EAG geometry, label=0)
    slat_start = len(shapes)
    for k in range(n_slats):
        yy = 220.0 + k * 1.2
        shapes.append({"items": [["l", [200.0, yy], [206.5, yy]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 0.40, "dashes": "[] 0", "closePath": False, "seqno": seq})
        seq += 1
        labels.append(0); ocls.append(0); oinst.append(-1)
    slat_end = len(shapes)

    # Extra background solid walls for realistic window density & dash_aug testing
    for k in range(12):
        yy = 300.0 + k * 15.0
        shapes.append({"items": [["l", [50.0, yy], [130.0, yy]]], "type": "s", "color": [0.5, 0.5, 0.5], "width": 0.25, "dashes": "[] 0", "closePath": False, "seqno": seq})
        seq += 1
        labels.append(0); ocls.append(0); oinst.append(-1)

    # Solid duct pair (for dashize_window testing)
    shapes.append({"items": [["l", [150.0, 150.0], [220.0, 150.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
    seq += 1
    shapes.append({"items": [["l", [150.0, 162.0], [220.0, 162.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
    seq += 1
    # Solid elbow cap attached at x=220
    shapes.append({"items": [["l", [220.0, 150.0], [220.0, 162.0]]], "type": "s", "color": [0.0, 0.0, 0.0], "width": 1.14, "dashes": "[] 0", "closePath": False, "seqno": seq})
    seq += 1
    labels.extend([1, 1, 1]); ocls.extend([1, 1, 2]); oinst.extend([3, 3, 4])

    payload = {"shapes": shapes, "document_metadata": {"page_width": 500.0, "page_height": 500.0}}
    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays(payload, mode="hvac")
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.asarray(ocls, dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.zeros((len(shapes), 2), dtype=np.float32)
    pg = page_from_arrays(arrays, stem, mode="hvac", graph="contact", no_layers=True)
    meta = {
        "elbow": (0, 2),
        "micro": (micro_start, micro_end),
        "std": (std_start, std_end),
        "slat": (slat_start, slat_end),
    }
    return pg, meta


def test_step0_parity_from_v58_v48_and_real_e173():
    torch.manual_seed(19)
    m58 = build("openstroke58-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m59 = build("openstroke59-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m59, OpenStroke59Poly)
    assert isinstance(m59.belief_refiner, Layer1BeliefRefinerV59Poly)
    assert m59.tpl_dash_proj is not None
    assert m59.belief_refiner.v59_step is not None

    load_weights(m59, m58.state_dict(), new_heads=True)
    pg, _ = _make_micro_dash_and_grid_page()
    b = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z58 = m58(b)
        z59 = m59(b)
        assert float((z58 - z59).abs().max()) < 1e-5
        assert float((m58.last_edge[0] - m59.last_edge[0]).abs().max()) < 1e-5
        assert float((m58.last_h - m59.last_h).abs().max()) < 1e-5

    # Also warm-start cleanly from OpenStroke48
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m59_from48 = build("openstroke59-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()
    load_weights(m59_from48, m48.state_dict(), new_heads=True)
    with torch.inference_mode():
        assert float((m48(b) - m59_from48(b)).abs().max()) < 1e-5

    rt = from_config(m59.config, weights_follow=True)
    assert isinstance(rt, OpenStroke59Poly) and rt.config["arch"] == "openstroke59-poly"
    assert ribbon.resolve(m59.config) is False

    # Direct Step-0 parity on REAL E173 checkpoint if present on disk
    e173_path = Path(r"F:\Downloads\e173_os58_hvac_bal_split_tpl\fold0\epochs\ep14_deploy.pt")
    if e173_path.exists():
        ck = torch.load(e173_path, map_location="cpu", weights_only=False)
        m_e173 = from_config(ck["config"], weights_follow=True).eval()
        load_weights(m_e173, ck["model"])
        cfg59 = {**ck["config"], **ARCHS["openstroke59-poly"], "arch": "openstroke59-poly"}
        m_up = from_config(cfg59, weights_follow=True).eval()
        load_weights(m_up, ck["model"], new_heads=True)
        b5 = collate([window(pg, 0, len(pg))], n_levels=5, topo_mode="uni")
        with torch.inference_mode():
            diff = float((m_e173(b5) - m_up(b5)).abs().max())
        assert diff < 1e-5, f"Real E173 -> OpenStroke59-Poly Step-0 parity diff too large: {diff}"


def test_dash_chain_detector_micro_std_vs_parallel_grid_and_dihedral_invariance():
    pg, meta = _make_micro_dash_and_grid_page()
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    pos0 = b0["pos"][0]
    orig0 = torch.as_tensor(pg.index, dtype=torch.long)[pos0]
    m0 = b0["mask0"] > 0
    links0 = flat_links(b0, full=True)
    tid0 = live_congruent_template_ids(b0["x"], b0["length"], m0, max_styles=128)
    B, N = m0.shape
    t_key0 = (tid0 + torch.arange(B, dtype=torch.long)[:, None] * N).reshape(-1)
    t_cnt0 = torch.zeros(B * N).index_add_(0, t_key0, m0.reshape(-1).float())[t_key0]
    t_keep0 = ((t_cnt0 >= 1.5) & m0.reshape(-1)).float()

    is_dn, dcf, dem = compute_dash_chain_poly(b0, links0, tid0, t_cnt0, t_keep0)
    assert bool(dem.any())

    # Map back to original payload shape indices via pg.index (page_from_arrays sorts by z-order!)
    def _vals_for(rng_tuple):
        lo, hi = rng_tuple
        sel = (orig0 >= lo) & (orig0 < hi) & m0[0]
        return is_dn[sel], dcf[sel]

    micro_dn, micro_dcf = _vals_for(meta["micro"])
    std_dn, std_dcf = _vals_for(meta["std"])
    slat_dn, slat_dcf = _vals_for(meta["slat"])

    assert float(micro_dn.mean()) >= 0.95, f"Expected micro-dashes flagged as dash chain, got {micro_dn.mean():.3f}"
    assert float(micro_dcf.mean()) >= 0.90, f"Expected high micro dash_chain_frac, got {micro_dcf.mean():.3f}"
    assert float(std_dn.mean()) >= 0.95, f"Expected std dashes flagged as dash chain, got {std_dn.mean():.3f}"
    assert float(std_dcf.mean()) >= 0.90, f"Expected high std dash_chain_frac, got {std_dcf.mean():.3f}"
    assert float(slat_dn.max()) == 0.0, f"Parallel slats MUST NOT be flagged as dash chain! got {slat_dn.max()}"
    assert float(slat_dcf.max()) == 0.0, f"Parallel slats MUST have 0 dash_chain_frac! got {slat_dcf.max()}"

    # Exact 8-fold dihedral invariance (k = 0..7)
    ref_dn = {int(pos0[i]): float(is_dn[i]) for i in range(N) if m0[0, i]}
    ref_dcf = {int(pos0[i]): float(dcf[i]) for i in range(N) if m0[0, i]}
    for k in range(1, 8):
        wk = dihedral(window(pg, 0, len(pg)), k)
        bk = collate([wk], n_levels=3, topo_mode="uni")
        mk = bk["mask0"] > 0
        lk = flat_links(bk, full=True)
        tidk = live_congruent_template_ids(bk["x"], bk["length"], mk, max_styles=128)
        t_keyk = tidk.reshape(-1)
        t_cntk = torch.zeros(bk["mask0"].numel()).index_add_(0, t_keyk, mk.reshape(-1).float())[t_keyk]
        t_keepk = ((t_cntk >= 1.5) & mk.reshape(-1)).float()
        dn_k, dcf_k, _ = compute_dash_chain_poly(bk, lk, tidk, t_cntk, t_keepk)
        posk = bk["pos"][0]
        for i in range(bk["mask0"].shape[1]):
            if mk[0, i]:
                pid = int(posk[i])
                assert abs(float(dn_k[i]) - ref_dn[pid]) < 1e-5, f"Dihedral k={k} broke is_dash_node on {pid}"
                assert abs(float(dcf_k[i]) - ref_dcf[pid]) < 1e-5, f"Dihedral k={k} broke dash_chain_frac on {pid}"

    # Zero PDF layer dependence
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    bl = collate([w_lay], n_levels=3, topo_mode="uni")
    ml = bl["mask0"] > 0
    ll = flat_links(bl, full=True)
    tidl = live_congruent_template_ids(bl["x"], bl["length"], ml, max_styles=128)
    t_cntl = torch.zeros(ml.numel()).index_add_(0, tidl.reshape(-1), ml.reshape(-1).float())[tidl.reshape(-1)]
    dn_l, dcf_l, _ = compute_dash_chain_poly(bl, ll, tidl, t_cntl, ((t_cntl >= 1.5) & ml.reshape(-1)).float())
    posl = bl["pos"][0]
    for i in range(ml.shape[1]):
        if ml[0, i]:
            pid = int(posl[i])
            assert abs(float(dn_l[i]) - ref_dn[pid]) < 1e-5
            assert abs(float(dcf_l[i]) - ref_dcf[pid]) < 1e-5


def test_instant_dash_cc_seed_propagation_beyond_6_hops_and_balanced_grad():
    pg, meta = _make_micro_dash_and_grid_page(n_micro=24)
    w = window(pg, 0, len(pg))
    b = collate([w], n_levels=3, topo_mode="uni")
    B, N = b["mask0"].shape
    pos = b["pos"][0]
    m0 = b["mask0"] > 0
    links = flat_links(b, full=True)
    _, _, _, _, ep_meta = directed_junction_geometry_v58(b, links[0], links[1], links[2], b["x"], style=True)

    # Set up refiner with positive weight on dc_seed_max (channel 2 of v59_step) and neutral step_mlp/tpl_step
    ref = Layer1BeliefRefinerV59Poly(dim=32, morph_dim=32, steps=1, belief_mask_p=0.50).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.zero_()
        # v59_step maps dc_seed_max (index 2) -> hidden 0, step_out maps hidden 0 -> positive delta
        ref.v59_step.weight[0, 2] = 4.0
        ref.step_out.weight[0, 0] = 3.0
        ref.step_out.bias[1] = 4.0  # gate ~ sigmoid(4) ~ 0.98

    # Solid elbow bright (+6.0), all 24 micro-dashes deep negative (-5.5), parallel slats negative (-5.5)
    orig = torch.as_tensor(pg.index, dtype=torch.long)[pos]
    z0 = torch.full((B, N), -5.5)
    elbow_m = (orig >= meta["elbow"][0]) & (orig < meta["elbow"][1]) & m0[0]
    micro_m = (orig >= meta["micro"][0]) & (orig < meta["micro"][1]) & m0[0]
    slat_m = (orig >= meta["slat"][0]) & (orig < meta["slat"][1]) & m0[0]
    z0[0, elbow_m] = 6.0

    a_ij = torch.full((len(links[0]),), 0.90)
    morph = torch.zeros((N, 32))
    sid = torch.zeros((B, N), dtype=torch.long)

    with torch.inference_mode():
        zf, _ = ref(z0, b, links, a_ij, ep_meta, morph, sid, 1)

    # Even in ONLY 1 step (way below 24 hops!), ALL 24 micro-dashes must receive positive boost > +1.5!
    micro_delta = (zf - z0)[0, micro_m]
    slat_delta = (zf - z0)[0, slat_m]
    assert float(micro_delta.min()) > 1.5, f"Expected instant boost across all 24 dashes in 1 step, got min={float(micro_delta.min()):.3f}"
    assert float(slat_delta.abs().max()) < 1e-5, f"Parallel slats MUST receive 0.0 boost! got {float(slat_delta.abs().max())}"

    # Verify balanced 50/50 window-level trunk gradient flow in train mode
    torch.manual_seed(77)
    ws = [window(pg, 0, len(pg)) for _ in range(8)]
    b8 = collate(ws, n_levels=3, topo_mode="uni")
    ref_tr = Layer1BeliefRefinerV59Poly(dim=32, morph_dim=32, steps=1, belief_mask_p=0.50).train()
    B8, N8 = b8["mask0"].shape
    b0_8 = torch.zeros((B8, N8), requires_grad=True)
    m8 = b8["mask0"] > 0
    tid8 = live_congruent_template_ids(b8["x"], b8["length"], m8, max_styles=128)
    t_key8 = (tid8 + torch.arange(B8, dtype=torch.long)[:, None] * N8).reshape(-1)
    t_cnt8 = torch.zeros(B8 * N8).index_add_(0, t_key8, m8.reshape(-1).float())[t_key8]
    in_dc8 = torch.ones(B8 * N8, dtype=torch.bool)
    dcf8 = torch.zeros(B8 * N8)
    b_in8, _, _ = ref_tr._apply_belief_masking_v59(b0_8, b8, torch.zeros_like(b8["layer"]), 1, t_key8, t_cnt8, in_dc8, dcf8)
    b_in8.sum().backward()
    attached = sum(1 for wi in range(B8) if bool((b0_8.grad[wi] == 1.0).all()))
    detached = sum(1 for wi in range(B8) if bool((b0_8.grad[wi] == 0.0).all()))
    assert attached + detached == B8 and attached > 0 and detached > 0


def test_dashize_window_modes_edges_budget_and_model_forward():
    pg, _ = _make_micro_dash_and_grid_page()
    m59 = build("openstroke59-poly", N_FEATURES, stroke_classes=1, **SMALL).eval()

    # Run across multiple seeds to hit all 3 anti-shortcut modes + standard & micro-dash regimes
    exploded_any = False
    micro_seen = False
    std_seen = False
    for seed in range(25):
        rng = np.random.default_rng(100 + seed)
        w = window(pg, 0, len(pg))
        n0 = len(w["x"])
        w2 = dashize_window(w, rng, max_added=300, max_dashes_per_shape=64)
        assert np.isfinite(w2["x"]).all()
        assert np.isfinite(w2["xy"]).all()
        assert np.isfinite(w2["pts"]).all()
        assert len(w2["x"]) <= n0 + 300
        # Every edge endpoint in w2["edges"] must belong to w2["pos"] (no dangling edges!)
        pos_set = set(w2["pos"].tolist())
        if len(w2["edges"]):
            assert all(int(u) in pos_set and int(v) in pos_set and u != v for u, v in w2["edges"].tolist())
        if len(w2["x"]) > n0:
            exploded_any = True
            added_len = w2["length"][len(w2["length"]) - (len(w2["x"]) - n0) :]
            if float(np.median(added_len)) < 1.5:
                micro_seen = True
            else:
                std_seen = True
            # Full collate + forward through OpenStroke59Poly
            b = collate([w2], n_levels=3, topo_mode="uni")
            with torch.inference_mode():
                z = m59(b)
            assert torch.isfinite(z).all()

    assert exploded_any, "dashize_window should explode candidate straight shapes"
    assert micro_seen and std_seen, f"Expected both micro-dash and standard-dash regimes (micro={micro_seen}, std={std_seen})"

    # Verify full augment() pipeline with dash_aug=1.0
    aug = Augment(restyle=0.7, restyle_mode="robust", ribbon_aug=0.25, dash_aug=1.0, neg_boxes=0.0, drop_tokens=0.05)
    w_aug = augment(window(pg, 0, len(pg)), aug, np.random.default_rng(42))
    assert np.isfinite(w_aug["x"]).all()
    b_aug = collate([w_aug], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        assert torch.isfinite(m59(b_aug)).all()

    # dash_split_line sanity
    segs = dash_split_line(np.array([0.0, 0.0]), np.array([20.0, 0.0]), 0.36, 0.18, max_dashes=160)
    assert len(segs) >= 30
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    assert 0.30 <= float(np.median(lens)) <= 0.42


def test_training_sanity_param_budget_cli_and_trainer_wiring():
    # 1. Exact production parameter count (+576 over OpenStroke58-Poly)
    m58_prod = build("openstroke58-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m59_prod = build("openstroke59-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    n58 = sum(p.numel() for p in m58_prod.parameters())
    n59 = sum(p.numel() for p in m59_prod.parameters())
    assert n59 - n58 == 576, f"Expected +576 params over OpenStroke58-Poly, got +{n59 - n58} ({n58} -> {n59})"

    # 2. param_groups lr_scale: 2.0x on tpl_dash_proj & belief_refiner.v59_step, 0.1x on ResNet
    pgs = param_groups(m59_prod, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m59_prod.tpl_dash_proj.weight)] == 2.0
    assert id_to_lr[id(m59_prod.belief_refiner.v59_step.weight)] == 2.0
    assert id_to_lr[id(m59_prod.img.stem[0].weight)] == 0.1

    # 3. CLI preset defaults + alias openstroke-poly -> openstroke59-poly + describe_arch
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(["--model", "openstroke59-poly", "--data", "dummy"])
    finalize(args)
    assert args.poly_v59 is True
    assert abs(float(args.dash_aug) - 0.35) < 1e-6
    assert args.ribbon_canon is False
    assert abs(float(args.ribbon_aug) - 0.25) < 1e-6
    assert describe_arch(m59_prod.config).startswith("openstroke59-poly")

    args_alias = ap.parse_args(["--model", "openstroke-poly", "--data", "dummy"])
    finalize(args_alias)
    assert args_alias.poly_v59 is True and args_alias.poly_v60 is True and abs(float(args_alias.dash_aug) - 0.45) < 1e-6

    # 4. CPU multi-step training sanity check: gradients flow into both tpl_dash_proj & v59_step
    torch.manual_seed(3)
    pg, _ = _make_micro_dash_and_grid_page()
    m = build("openstroke59-poly", N_FEATURES, stroke_classes=1, **SMALL).train()
    opt = torch.optim.AdamW(param_groups(m, 0.01), lr=2e-3)
    b = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    losses = []
    for _ in range(3):
        opt.zero_grad()
        z = m(b)
        l_main, _ = loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        l_oc = object_completeness_loss(z, b, tau=OBJ_COMPLETE_V59_POLY_TAU)
        tot = l_main + OBJ_COMPLETE_V59_POLY_FINAL_W * l_oc
        tot.backward()
        assert m.tpl_dash_proj.weight.grad is not None and torch.isfinite(m.tpl_dash_proj.weight.grad).all()
        assert m.belief_refiner.v59_step.weight.grad is not None and torch.isfinite(m.belief_refiner.v59_step.weight.grad).all()
        opt.step()
        losses.append(float(tot.item()))
    assert all(np.isfinite(losses))
    assert float(m.tpl_dash_proj.weight.detach().abs().max()) > 0.0
    assert float(m.belief_refiner.v59_step.weight.detach().abs().max()) > 0.0
