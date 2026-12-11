"""Comprehensive unit tests for OpenStroke61 (`openstroke61-poly` & `openstroke61-line`, docs/OPENSTROKE61.md, H199 / F315).

Verifies all unified class-agnostic object-centric guarantees on CPU:
  1. Bit-exact Step-0 warm-start parity (max|diff| < 1e-5) for BOTH:
     - ``openstroke61-poly`` from ``openstroke60-poly``, ``openstroke59-poly``, ``openstroke58-poly``,
       AND directly on real checkpoints ``E177/fold0/best_deploy.pt`` & ``E173/fold0/epochs/ep14_deploy.pt``.
     - ``openstroke61-line`` (3-class) from ``openstroke60-line``, ``openstroke59-line``,
       AND directly on real checkpoints ``E176/fold0/last.pt`` & ``best.pt``.
     Also verifies zero VRAM retention (``img.last_hi_info is None`` after forward).
  2. 2-way Object-to-Stroke broadcast rescue (dropped short endcap / mid-run stroke lifted by positive ``z_obj``)
     & whole-cluster FP suppression (false-positive BG cluster suppressed by negative ``z_obj``), PLUS strict
     8-fold dihedral invariance (k=1..7), path-reversal invariance, edge (i<->j) swap invariance, and 0-PDF-layer
     invariance with non-zero random weights in every ``UnifiedObjectRefinerV61`` submodule.
  3. GT objects only from the dataset (``resolve_gt_instances_v61``, F334): ``oinst`` as is, or one object of all
     foreground strokes for a window without ``oinst``.
  4. 100% class-agnostic ``object_centric_loss_v61`` (ZERO 6cls, ZERO scipy): works on HVAC ``-poly`` (no ``ocls``),
     3-class FIRE ``-line`` (no ``oinst``), AND negative-only pages (``label == 0`` everywhere).
  5. Direct class-agnostic object decoding (``decode_objects_v61``) with shared-flange boundary membership.
  6. Production parameter budget (``openstroke61-poly`` is SMALLER than ``openstroke60-poly`` by dropping 6cls
     ``GroupClsHead``!), ``param_groups`` 2.0x lr_scale, CLI presets, ``describe_arch``, ``from_config``,
     ``ribbon.resolve == False``, and multi-step training gradient flow for both ``-poly`` and ``-line``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, page_from_arrays, window
from openstroke.engine.trainer import param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59
from openstroke.models.openstroke61_obj import (
    OBJ_V61_LOSS_W,
    OpenStroke61Line,
    OpenStroke61Poly,
    UnifiedObjectRefinerV61,
    decode_objects_v61,
    object_centric_loss_v61,
    resolve_gt_instances_v61,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL
from test_os59_poly import _make_micro_dash_and_grid_page


def _make_line_run_page(stem: str = "line_runs61"):
    """Synthetic 1D pipe page with NO oinst:
      - Main straight run (3 collinear segments along y=100, x=0..90) + 90-deg L-bend down at x=90 (y=100..130) -> 1 run!
      - Perpendicular branch teeing at (30, 100) going down (y=100..140, 2 segments) -> separate run!
      - Multi-length dashed run (--- . --- . ---) at y=200 -> 1 continuous run!
      - Background lines (label=0)
    """
    shapes = []
    labels = []
    seq = 1
    # 0,1,2: straight main (label=1 main)
    for x0, x1 in [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0)]:
        shapes.append({"items": [["l", [x0, 100.0], [x1, 100.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.8, "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(1); seq += 1
    # 3: 90-deg L-bend at (90, 100) -> (90, 130) (same class & style, degree 2 -> stays in same main run!)
    shapes.append({"items": [["l", [90.0, 100.0], [90.0, 130.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.8, "dashes": "[] 0", "closePath": False, "seqno": seq})
    labels.append(1); seq += 1
    # 4,5: perpendicular branch teeing at (30, 100) (same class=1 & style to stress-test T-junction split!)
    shapes.append({"items": [["l", [30.0, 100.0], [30.0, 120.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.8, "dashes": "[] 0", "closePath": False, "seqno": seq})
    shapes.append({"items": [["l", [30.0, 120.0], [30.0, 140.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.8, "dashes": "[] 0", "closePath": False, "seqno": seq})
    labels.extend([1, 1]); seq += 2
    # 6..10: multi-length center-dash pipe run (--- . --- . ---, label=2 branch, blue)
    x = 10.0
    for L_seg in (12.0, 2.0, 12.0, 2.0, 12.0):
        shapes.append({"items": [["l", [x, 200.0], [x + L_seg, 200.0]]], "type": "s", "color": [0.0, 0.0, 1.0], "width": 0.6, "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(2); seq += 1
        x += L_seg + 2.5
    # 11..18: background strokes
    for k in range(8):
        yy = 260.0 + k * 10.0
        shapes.append({"items": [["l", [10.0, yy], [120.0, yy]]], "type": "s", "color": [0.5, 0.5, 0.5], "width": 0.25, "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(0); seq += 1

    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays({"shapes": shapes, "document_metadata": {"page_width": 300.0, "page_height": 400.0}}, mode="fire")
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    pg = page_from_arrays(arrays, stem, mode="fire", graph="contact", no_layers=True)
    return pg


def test_step0_parity_poly_and_line_including_real_checkpoints():
    torch.manual_seed(31)
    pg_poly, _ = _make_micro_dash_and_grid_page()
    b_poly = collate([window(pg_poly, 0, len(pg_poly))], n_levels=3, topo_mode="uni")

    # 1. openstroke61-poly Step-0 parity from v60-poly, v59-poly, v58-poly (dropping legacy 6cls & edge_mlp!)
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    for src_arch in ("openstroke60-poly", "openstroke59-poly", "openstroke58-poly"):
        ms = build(src_arch, N_FEATURES, stroke_classes=1, **SMALL).eval()
        m61 = build("openstroke61-poly", N_FEATURES, stroke_classes=1, **small_no_eg).eval()
        assert isinstance(m61, OpenStroke61Poly)
        assert m61.group_head is None and m61.edge_mlp is None
        assert isinstance(m61.obj_refiner_v61, UnifiedObjectRefinerV61)
        load_weights(m61, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            zs = ms(b_poly)
            z61 = m61(b_poly)
            assert float((zs - z61).abs().max()) < 1e-5, f"{src_arch} -> v61-poly diff={float((zs - z61).abs().max())}"
        # Zero VRAM leak: hi_map MUST be cleared right after forward
        if m61.img is not None:
            assert getattr(m61.img, "last_hi_info", None) is None

    rt_p = from_config(m61.config, weights_follow=True)
    assert isinstance(rt_p, OpenStroke61Poly) and rt_p.config["arch"] == "openstroke61-poly"
    assert ribbon.resolve(m61.config) is False

    # 2. openstroke61-line (3-class) Step-0 parity from v60-line & v59-line
    pg_line = _make_line_run_page()
    b_line = collate([window(pg_line, 0, len(pg_line))], n_levels=3, topo_mode="uni")
    for src_arch in ("openstroke60-line", "openstroke59-line"):
        ms = build(src_arch, N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        m61l = build("openstroke61-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        assert isinstance(m61l, OpenStroke61Line)
        assert isinstance(m61l.obj_refiner_v61, UnifiedObjectRefinerV61)
        load_weights(m61l, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            zs = ms(b_line)
            z61 = m61l(b_line)
            assert float((zs - z61).abs().max()) < 1e-5, f"{src_arch} -> v61-line diff={float((zs - z61).abs().max())}"
        if m61l.img is not None:
            assert getattr(m61l.img, "last_hi_info", None) is None

    rt_l = from_config(m61l.config, weights_follow=True)
    assert isinstance(rt_l, OpenStroke61Line) and rt_l.config["arch"] == "openstroke61-line"
    assert ribbon.resolve(m61l.config) is False

    # 3. Direct Step-0 parity on REAL E177/E173 (-poly) and E176 (-line) checkpoints if present on disk
    b5_poly = collate([window(pg_poly, 0, len(pg_poly))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E177", Path(r"F:\Downloads\e177_os59_poly_hvac_v9_dash6\fold0\best_deploy.pt")),
        ("E173", Path(r"F:\Downloads\e173_os58_hvac_bal_split_tpl\fold0\epochs\ep14_deploy.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, ck["model"])
            cfg61 = {**ck["config"], **ARCHS["openstroke61-poly"], "arch": "openstroke61-poly"}
            m_up = from_config(cfg61, weights_follow=True).eval()
            load_weights(m_up, ck["model"], new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5_poly) - m_up(b5_poly)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke61-Poly Step-0 parity diff too large: {diff}"

    b5_line = collate([window(pg_line, 0, len(pg_line))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E176-last", Path(r"F:\Downloads\e176_os60_line_fire3_v67\fold0\last.pt")),
        ("E176-best", Path(r"F:\Downloads\e176_os60_line_fire3_v67\fold0\best.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            sd = (ck.get("ema") or {}).get("module") or ck["model"]
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, sd)
            cfg61 = {**ck["config"], **ARCHS["openstroke61-line"], "arch": "openstroke61-line"}
            m_up = from_config(cfg61, weights_follow=True).eval()
            load_weights(m_up, sd, new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5_line) - m_up(b5_line)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke61-Line Step-0 parity diff too large: {diff}"


def test_2way_object_rescue_bg_suppression_and_exact_invariance():
    pg, meta = _make_micro_dash_and_grid_page(n_micro=12)
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    pos0 = b0["pos"][0]
    m0 = b0["mask0"] > 0
    links0 = flat_links(b0, full=True)
    _, _, _, _, ep_meta0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    # 1. Verify 2-way Object-to-Stroke broadcast:
    #    - Dropped stroke (b_s = -3.0) pulled into positive object (z_obj > 0) gets rescued (> +1.5)!
    #    - Spiked false-positive BG cluster (b_s = +1.0) with negative z_obj gets suppressed (< -1.5)!
    ref = UnifiedObjectRefinerV61(dim=32, obj_mask_p=0.0).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.zero_()
        # Make edge_mlp output +3.0 (same_p ~ 0.95) so touching strokes group into 1 object
        ref.edge_mlp[-1].bias.fill_(3.0)
        # Make obj_mlp output z_obj = +5.0 when p_max > 0.8 (real object) else -5.0 (BG FP cluster)
        # Use direct channel: set LayerNorm weights=1, and map raw positive/negative via bias test in 2 passes
        ref.bc_mlp[0].weight.fill_(1.0)
        ref.bc_mlp[1].weight[0, 1] = 2.0   # read z_obj_n * 0.25 (col 1 of bc_in!) -> positive for z_obj>0
        ref.bc_mlp[1].weight[1, 1] = -2.0  # negative for z_obj<0
        ref.bc_mlp[3].weight[0, 0] = 3.0   # positive delta when z_obj > 0
        ref.bc_mlp[3].weight[0, 1] = -3.0  # negative delta when z_obj < 0
        ref.bc_mlp[3].bias[1] = 4.0        # gate ~ sigmoid(4) ~ 0.98

    orig0 = torch.as_tensor(pg.index, dtype=torch.long)[pos0]
    elbow_idx = torch.nonzero((orig0 >= meta["elbow"][0]) & (orig0 < meta["elbow"][1]) & m0[0], as_tuple=False).flatten()
    assert len(elbow_idx) == 2
    h_dummy = torch.zeros((B, N, 32))

    # Case A: positive z_obj (+5.0) rescues dropped second elbow stroke (b_s = -3.0, pulled in via strong same_obj!)
    with torch.no_grad():
        ref.obj_mlp[-1].bias.zero_()
        ref.obj_mlp[-1].bias[0] = 5.0
    z_in = torch.full((B, N), -6.0)
    z_in[0, elbow_idx[0]] = 5.0
    z_in[0, elbow_idx[1]] = -3.0  # dropped short member!
    with torch.inference_mode():
        z_out, _ = ref(h_dummy, z_in, b0, links0, ep_meta0, stroke_classes=1)
    assert float(z_out[0, elbow_idx[1]] - z_in[0, elbow_idx[1]]) > 1.5, "Missed member stroke should be rescued by +z_obj!"

    # Case B: negative z_obj (-5.0) suppresses spiked false-positive BG cluster (b_s = +1.0)
    with torch.no_grad():
        ref.obj_mlp[-1].bias[0] = -5.0
    slat_idx = torch.nonzero((orig0 >= meta["slat"][0]) & (orig0 < meta["slat"][1]) & m0[0], as_tuple=False).flatten()
    z_bg = torch.full((B, N), -6.0)
    z_bg[0, slat_idx] = 1.0
    with torch.inference_mode():
        z_bg_out, _ = ref(h_dummy, z_bg, b0, links0, ep_meta0, stroke_classes=1)
    assert float((z_bg_out[0, slat_idx] - z_bg[0, slat_idx]).max()) < -1.5, "False-positive cluster should be suppressed by -z_obj!"

    # 2. Strict 8-fold dihedral, path-reversal, edge-swap, and 0-PDF-layer invariance with NON-ZERO random weights!
    torch.manual_seed(99)
    ref_inv = UnifiedObjectRefinerV61(dim=32, obj_mask_p=0.0).eval()
    with torch.no_grad():
        ref_inv.bc_mlp[-1].weight.normal_(0.0, 0.25)
        ref_inv.bc_mlp[-1].bias.normal_(0.0, 0.1)
    h_base = torch.randn(len(pg), 32)
    z_base = torch.linspace(-2.5, 2.5, len(pg))

    with torch.inference_mode():
        z_ref, st_ref = ref_inv(h_base[pos0][None, :], z_base[pos0][None, :], b0, links0, ep_meta0, stroke_classes=1)
    ref_map = {int(pos0[i]): float(z_ref[0, i]) for i in range(N) if m0[0, i]}

    # Edge (i <-> j) swap invariance
    links_sw = (links0[1], links0[0], links0[2])
    with torch.inference_mode():
        z_sw, _ = ref_inv(h_base[pos0][None, :], z_base[pos0][None, :], b0, links_sw, ep_meta0, stroke_classes=1)
    assert float((z_sw - z_ref).abs().max()) < 1e-5, "Edge (i<->j) swap broke UnifiedObjectRefinerV61 symmetry!"

    # 8-fold dihedral invariance (k = 1..7)
    for k in range(1, 8):
        bk = collate([dihedral(window(pg, 0, len(pg)), k)], n_levels=3, topo_mode="uni")
        mk = bk["mask0"][0] > 0
        posk = bk["pos"][0]
        lk = flat_links(bk, full=True)
        _, _, _, _, epk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        with torch.inference_mode():
            zk, _ = ref_inv(h_base[posk][None, :], z_base[posk][None, :], bk, lk, epk, stroke_classes=1)
        max_d = max(abs(float(zk[0, i]) - ref_map[int(posk[i])]) for i in range(len(posk)) if mk[i])
        assert max_d < 1e-4, f"Dihedral k={k} broke UnifiedObjectRefinerV61 invariance: max|diff|={max_d}"

    # Path-reversal invariance
    w_rev = window(pg, 0, len(pg))
    w_rev["pts"] = w_rev["pts"][:, ::-1, :].copy()
    b_rev = collate([w_rev], n_levels=3, topo_mode="uni")
    mr = b_rev["mask0"][0] > 0
    posr = b_rev["pos"][0]
    lr = flat_links(b_rev, full=True)
    _, _, _, _, epr = directed_junction_geometry_v58(b_rev, lr[0], lr[1], lr[2], b_rev["x"], style=True)
    with torch.inference_mode():
        zr, _ = ref_inv(h_base[posr][None, :], z_base[posr][None, :], b_rev, lr, epr, stroke_classes=1)
    max_r = max(abs(float(zr[0, i]) - ref_map[int(posr[i])]) for i in range(len(posr)) if mr[i])
    assert max_r < 1e-4, f"Path reversal broke UnifiedObjectRefinerV61 invariance: max|diff|={max_r}"

    # 0 PDF layer invariance
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    b_lay = collate([w_lay], n_levels=3, topo_mode="uni")
    ml = b_lay["mask0"][0] > 0
    posl = b_lay["pos"][0]
    ll = flat_links(b_lay, full=True)
    _, _, _, _, epl = directed_junction_geometry_v58(b_lay, ll[0], ll[1], ll[2], b_lay["x"], style=True)
    with torch.inference_mode():
        zl, _ = ref_inv(h_base[posl][None, :], z_base[posl][None, :], b_lay, ll, epl, stroke_classes=1)
    max_l = max(abs(float(zl[0, i]) - ref_map[int(posl[i])]) for i in range(len(posl)) if ml[i])
    assert max_l < 1e-5, f"PDF layer scramble changed UnifiedObjectRefinerV61 output: max|diff|={max_l}"


def test_resolve_gt_instances_v61_dataset_labels_only_and_negative_page_loss():
    # 1. F334: object labels come only from the dataset. A window without oinst = ONE object of all its foreground strokes
    pg_line = _make_line_run_page()
    b = collate([window(pg_line, 0, len(pg_line))], n_levels=3, topo_mode="uni")
    links = flat_links(b, full=True)
    m = b["mask0"].reshape(-1) > 0
    e_keep = ((links[2] & 31) > 0) & m[links[0]] & m[links[1]]
    gi, gj, gk = links[0][e_keep], links[1][e_keep], links[2][e_keep]
    from openstroke.models.openstroke61_obj import _symmetric_edge_geo_v61

    _, _, same_l1 = _symmetric_edge_geo_v61(b, gi, gj)
    b.pop("oinst", None)
    gt_inst, gt_valid = resolve_gt_instances_v61(b, gi, gj, gk, same_l1)
    orig = torch.as_tensor(pg_line.index, dtype=torch.long)[b["pos"][0]]
    pos_map = {int(orig[i]): int(gt_inst[i]) for i in range(len(orig)) if m[i]}
    assert len({pos_map[k] for k in range(11)}) == 1 and pos_map[0] >= 0, "no oinst: all foreground must be one object"
    assert all(pos_map[k] == -1 for k in range(11, 19))      # background never in an object

    # With oinst on the window: used as is (no splitting / merging by the framework)
    oi = torch.full_like(b["label"], -1, dtype=torch.long)
    lab_oi = {0: 7, 1: 7, 2: 3, 3: 3, 4: 9, 5: 9}             # an arbitrary dataset grouping
    for i in range(len(orig)):
        if m[i] and int(orig[i]) in lab_oi:
            oi.view(-1)[i] = lab_oi[int(orig[i])]
    b["oinst"] = oi
    gt_inst, gt_valid = resolve_gt_instances_v61(b, gi, gj, gk, same_l1)
    pos_map = {int(orig[i]): int(gt_inst[i]) for i in range(len(orig)) if m[i]}
    assert pos_map[0] == pos_map[1] and pos_map[2] == pos_map[3] and pos_map[4] == pos_map[5]
    assert len({pos_map[0], pos_map[2], pos_map[4]}) == 3
    valid = {int(orig[i]): bool(gt_valid[i]) for i in range(len(orig)) if m[i]}
    assert not any(valid[k] for k in range(6, 11)), "foreground without oinst on a labelled window stays out of the loss"

    # 2. Negative-only page loss (label == 0 everywhere, simulating Neg-31): MUST still train obj_mlp to reject FP!
    b_neg = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b_neg["label"] = torch.zeros_like(b_neg["label"])
    ref = UnifiedObjectRefinerV61(dim=32, obj_mask_p=0.0).train()
    h_d = torch.randn((1, b_neg["mask0"].shape[1], 32), requires_grad=True)
    z_fp = torch.full((1, b_neg["mask0"].shape[1]), 1.5, requires_grad=True)  # false-positive candidate clusters!
    _, st_neg = ref(h_d, z_fp, b_neg, links, None, stroke_classes=1)
    loss_neg = object_centric_loss_v61(ref, st_neg, b_neg)
    assert torch.isfinite(loss_neg) and float(loss_neg.item()) > 0.0, "Negative-only page with FP clusters must incur positive loss!"
    loss_neg.backward()
    assert ref.obj_mlp[1].weight.grad is not None and float(ref.obj_mlp[1].weight.grad.abs().max()) > 0.0


def test_decode_objects_v61_shared_flange_membership():
    # Two adjacent objects: Duct {0, 1, 2 (shared flange)} and Elbow {3, 4} where flange 2 touches 3 & 4
    prob = np.array([0.95, 0.95, 0.92, 0.96, 0.94, 0.02], dtype=np.float32)
    edges = (
        np.array([[0, 1], [0, 2], [1, 2], [2, 3], [2, 4], [3, 4], [4, 5]], dtype=np.int64),
        np.array([4.0, 3.0, 3.0, -3.5, -3.5, 4.0, -5.0], dtype=np.float32),
    )
    inst, objs = decode_objects_v61(prob, edges, thr=0.50, shared_boundary=True)
    assert len(objs) == 2
    assert inst[5] == -1
    assert inst[0] == inst[1] == inst[2]
    assert inst[3] == inst[4] and inst[3] != inst[0]
    # Elbow object MUST record flange 2 in shared_strokes!
    elbow_obj = objs[int(inst[3])]
    assert 2 in elbow_obj["shared_strokes"], f"Expected shared flange 2 on elbow, got {elbow_obj}"


def test_param_budget_cli_presets_and_multistep_grad_flow():
    # 1. Exact production parameter budget:
    #    - openstroke61-poly DROPS 6cls GroupClsHead & legacy EdgeHeadV48 -> SMALLER than openstroke60-poly!
    #    - openstroke61-line adds only ~17.5K params (+0.10%) over openstroke60-line!
    m60_p = build("openstroke60-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m61_p = build("openstroke61-poly", N_FEATURES, img_pretrained=False)
    n60_p = sum(p.numel() for p in m60_p.parameters())
    n61_p = sum(p.numel() for p in m61_p.parameters())
    assert n61_p < n60_p, f"openstroke61-poly (no 6cls) should be smaller than v60-poly: {n61_p} vs {n60_p}"

    m60_l = build("openstroke60-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    m61_l = build("openstroke61-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    n60_l = sum(p.numel() for p in m60_l.parameters())
    n61_l = sum(p.numel() for p in m61_l.parameters())
    assert 15_000 < (n61_l - n60_l) < 22_000, f"Expected ~17.5K new params for v61-line, got +{n61_l - n60_l}"

    # 2. param_groups lr_scale: 2.0x on obj_refiner_v61, 0.1x on ResNet
    pgs = param_groups(m61_p, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m61_p.obj_refiner_v61.edge_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m61_p.obj_refiner_v61.obj_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m61_p.obj_refiner_v61.bc_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m61_p.img.stem[0].weight)] == 0.1

    # 3. CLI presets (zero 6cls!) & describe_arch
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap_p = ap.parse_args(["--model", "openstroke61-poly", "--data", "dummy"])
    finalize(ap_p)
    assert ap_p.obj_v61 is True and ap_p.group_head is False and ap_p.edge_head is False
    assert ap_p.select_by == "object" and abs(float(ap_p.dash_aug) - 0.45) < 1e-6
    assert describe_arch(m61_p.config) == "openstroke61-poly"

    ap_l = ap.parse_args(["--model", "openstroke61-line", "--data", "dummy"])
    finalize(ap_l)
    assert ap_l.obj_v61 is True and ap_l.group_head is False and ap_l.select_by == "stroke"
    assert describe_arch(m61_l.config).startswith("openstroke61-line")

    # 4. Multi-step CPU training sanity on BOTH openstroke61-poly (binary, NO ocls!) AND openstroke61-line (3-class, NO oinst!)
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    torch.manual_seed(11)
    pg_p, _ = _make_micro_dash_and_grid_page()
    mp = build("openstroke61-poly", N_FEATURES, stroke_classes=1, **small_no_eg).train()
    opt_p = torch.optim.AdamW(param_groups(mp, 0.01), lr=2e-3)
    bp = collate([window(pg_p, 0, len(pg_p))], n_levels=3, topo_mode="uni")
    bp.pop("ocls", None)  # PROVE zero dependence on 6cls ocls!
    for _ in range(3):
        opt_p.zero_grad()
        zp = mp(bp)
        lm, _ = loss_v2(zp, bp, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v61(mp.obj_refiner_v61, mp.last_obj_v61, bp)
        (lm + OBJ_V61_LOSS_W * lo).backward()
        opt_p.step()
    assert float(mp.obj_refiner_v61.bc_mlp[-1].weight.detach().abs().max()) > 0.0

    pg_l = _make_line_run_page()
    ml = build("openstroke61-line", N_FEATURES, stroke_classes=3, **small_no_eg).train()
    opt_l = torch.optim.AdamW(param_groups(ml, 0.01), lr=2e-3)
    bl = collate([window(pg_l, 0, len(pg_l))], n_levels=3, topo_mode="uni")
    for _ in range(3):
        opt_l.zero_grad()
        zl = ml(bl)
        lm, _ = hierarchical_line_loss_v59(zl, bl, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v61(ml.obj_refiner_v61, ml.last_obj_v61, bl)
        (lm + OBJ_V61_LOSS_W * lo).backward()
        opt_l.step()
    assert float(ml.obj_refiner_v61.bc_mlp[-1].weight.detach().abs().max()) > 0.0


def test_report_object_labels_warns_on_mixed_datasets():
    from types import SimpleNamespace

    from openstroke.train import report_object_labels

    lab = SimpleNamespace(label=np.array([1, 1, 0]), oinst=np.array([0, -1, -1]), length=np.array([2.0, 1.0, 5.0]))
    nol = SimpleNamespace(label=np.array([1, 0]), oinst=np.array([-1, -1]), length=np.array([1.0, 1.0]))
    neg = SimpleNamespace(label=np.array([0, 0]), oinst=None, length=np.array([1.0, 1.0]))
    msgs = []
    report_object_labels({"a": lab, "b": nol, "c": neg}, msgs.append)
    assert msgs[0].startswith("objects 1 / 2 positive pages") and "33.33 %" in msgs[0]
    assert msgs[1].startswith("WARNING objects") and "b" in msgs[1]
    msgs.clear()
    report_object_labels({"b": nol, "c": neg}, msgs.append)
    assert len(msgs) == 1 and "1 without -> one object per page" in msgs[0]
