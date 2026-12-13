"""Comprehensive CPU unit tests for OpenStroke63 (`openstroke63-line` & `openstroke63-poly`, docs/OPENSTROKE63.md, H201 / F336).

Verifies every architectural guarantee on CPU:
  1. Bit-exact Step-0 warm-start parity (`max|diff| < 1e-5`) for BOTH `openstroke63-line` (3-class) and
     `openstroke63-poly` (binary) from `v60`/`v59` (and real checkpoints on disk if present), plus clean warm-start
     loading from `v61` / `v62` checkpoints and zero VRAM retention (`img.last_hi_info is None`).
  2. Anti-drowning high-degree hub protection (`LineBeliefRefinerV63.v63_step`) + Stage-1-anchored `in_cand` entry
     (`p_s1 >= 0.50` rescues a Stage-2-drowned `b_s = -3.76` pipe like `doc000162`!) + `bc_s1_proj` & `±6.0` broadcast.
  3. Zero-init Object-Level Class Consensus (`obj_cls_head` + `bc_cls_mlp`): snaps confused `branch`-leaning strokes
     inside a `main` object back to `main`, with **exact foreground invariance** (`P(pipe)` identical to `< 1e-5`!).
  4. Window-local GPU same-pen collinear long-dash bridge (`gpu_same_style_dash_links`, `<= 42 pt`): bridges `35 pt /
     32 pt` dashed mains missing from `g5` (`GAP_LONG = 24 pt`), PLUS strict 8-fold dihedral invariance (`k = 1..7`),
     path-reversal invariance, edge-swap invariance, and 0-PDF-layer invariance with non-zero random weights in every
     `UnifiedObjectRefinerV63` submodule.
  5. `object_centric_loss_v63` purity guard (100% dataset `oinst` via `resolve_gt_instances_v61`), negative-only FP
     rejection loss, exact parameter budget, `param_groups` `2.0x` `lr_scale`, CLI presets, `describe_arch`, and
     multi-step CPU training gradient flow for both `-line` and `-poly`.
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
from openstroke.models.openstroke48 import live_visual_style_ids
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59
from openstroke.models.openstroke63_obj import (
    OBJ_V63_LOSS_W,
    LineBeliefRefinerV63,
    OpenStroke63Line,
    OpenStroke63Poly,
    UnifiedObjectRefinerV63,
    gpu_same_style_dash_links,
    object_centric_loss_v63,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL
from test_os59_poly import _make_micro_dash_and_grid_page
from test_os61_obj import _make_line_run_page


def _make_long_dash_fire_page(stem: str = "fire_v63_longdash"):
    """Synthetic 3-class FIRE page with class-pure `oinst`:
      - Object 0 (`main`, cls=1, red 2.4 pt): 4 collinear long dashes of 35 pt separated by 32 pt gaps (> GAP_LONG=24!)
      - Object 1 (`branch`, cls=2, blue 0.8 pt): 3 connected solid branch strokes teeing off dash 1
      - Background (`other`, cls=0, grey 0.25 pt): 10 architecture lines
    """
    shapes, labels, oinst = [], [], []
    seq = 1
    # 0..3: 35 pt dashes with 32 pt gaps (NOT linked by g5 GAP_LONG=24 pt, MUST be linked by gpu_same_style_dash_links!)
    for k in range(4):
        x = 20.0 + k * 67.0
        shapes.append({
            "items": [["l", [x, 100.0], [x + 35.0, 100.0]]],
            "type": "s", "color": [1.0, 0.0, 0.0], "width": 2.4, "dashes": "[] 0", "closePath": False, "seqno": seq,
        })
        labels.append(1); oinst.append(0); seq += 1
    # 4..6: connected branch network (cls=2, oinst=1)
    for seg in (([100.0, 100.0], [100.0, 140.0]), ([100.0, 140.0], [140.0, 140.0]), ([100.0, 140.0], [100.0, 180.0])):
        shapes.append({
            "items": [["l", seg[0], seg[1]]],
            "type": "s", "color": [0.0, 0.0, 1.0], "width": 0.8, "dashes": "[] 0", "closePath": False, "seqno": seq,
        })
        labels.append(2); oinst.append(1); seq += 1
    # 7..16: background lines
    for k in range(10):
        yy = 220.0 + k * 12.0
        shapes.append({
            "items": [["l", [10.0, yy], [260.0, yy]]],
            "type": "s", "color": [0.5, 0.5, 0.5], "width": 0.25, "dashes": "[] 0", "closePath": False, "seqno": seq,
        })
        labels.append(0); oinst.append(-1); seq += 1

    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays({"shapes": shapes, "document_metadata": {"page_width": 320.0, "page_height": 380.0}}, mode="fire")
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.zeros(len(labels), dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.full((len(labels), 2), np.nan, dtype=np.float32)
    return page_from_arrays(arrays, stem, mode="fire", graph="contact", no_layers=True)


def test_step0_parity_v63_line_and_poly_including_real_checkpoints():
    torch.manual_seed(63)
    pg_poly, _ = _make_micro_dash_and_grid_page()
    b_poly = collate([window(pg_poly, 0, len(pg_poly))], n_levels=3, topo_mode="uni")
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}

    # 1. openstroke63-poly Step-0 parity from v60-poly and v59-poly
    for src_arch in ("openstroke60-poly", "openstroke59-poly"):
        ms = build(src_arch, N_FEATURES, stroke_classes=1, **SMALL).eval()
        m63p = build("openstroke63-poly", N_FEATURES, stroke_classes=1, **small_no_eg).eval()
        assert isinstance(m63p, OpenStroke63Poly) and isinstance(m63p.obj_refiner_v63, UnifiedObjectRefinerV63)
        assert m63p.obj_refiner_v63.obj_cls_head is None and m63p.obj_refiner_v63.bc_cls_mlp is None
        assert m63p.obj_refiner_v63.dash_bridge is False and m63p.obj_refiner_v63.max_pull_cc == 2048
        load_weights(m63p, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            diff = float((ms(b_poly) - m63p(b_poly)).abs().max())
        assert diff < 1e-5, f"{src_arch} -> v63-poly Step-0 parity diff={diff}"
        if m63p.img is not None:
            assert getattr(m63p.img, "last_hi_info", None) is None

    rt_p = from_config(m63p.config, weights_follow=True)
    assert isinstance(rt_p, OpenStroke63Poly) and rt_p.config["arch"] == "openstroke63-poly"
    assert ribbon.resolve(m63p.config) is False

    # 2. openstroke63-line (3-class) Step-0 parity from v60-line and v59-line + clean warm-start from v61/v62-line
    pg_line = _make_long_dash_fire_page()
    b_line = collate([window(pg_line, 0, len(pg_line))], n_levels=3, topo_mode="uni")
    for src_arch in ("openstroke60-line", "openstroke59-line"):
        ms = build(src_arch, N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        m63l = build("openstroke63-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        assert isinstance(m63l, OpenStroke63Line)
        assert isinstance(m63l.belief_refiner, LineBeliefRefinerV63)
        assert isinstance(m63l.obj_refiner_v63, UnifiedObjectRefinerV63)
        assert m63l.obj_refiner_v63.dash_bridge is True
        assert m63l.obj_refiner_v63.obj_cls_head is not None and m63l.obj_refiner_v63.bc_cls_mlp is not None
        load_weights(m63l, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            diff = float((ms(b_line) - m63l(b_line)).abs().max())
        assert diff < 1e-5, f"{src_arch} -> v63-line Step-0 parity diff={diff}"
        if m63l.img is not None:
            assert getattr(m63l.img, "last_hi_info", None) is None

    # Clean warm-start from v61-line and v62-line (drops stale obj_refiner_v61/v62, keeps full 17.58M trunk)
    for src_arch in ("openstroke61-line", "openstroke62-line"):
        ms = build(src_arch, N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        m63l = build("openstroke63-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        load_weights(m63l, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            z = m63l(b_line)
        assert torch.isfinite(z).all() and z.shape == (1, b_line["mask0"].shape[1], 3)

    rt_l = from_config(m63l.config, weights_follow=True)
    assert isinstance(rt_l, OpenStroke63Line) and rt_l.config["arch"] == "openstroke63-line"

    # 3. Direct Step-0 parity on REAL checkpoints if present on disk
    b5_line = collate([window(pg_line, 0, len(pg_line))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E176-best", Path(r"F:\Downloads\e176_os60_line_fire3_v67\fold0\best.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            sd = (ck.get("ema") or {}).get("module") or ck["model"]
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, sd)
            cfg63 = {**ck["config"], **ARCHS["openstroke63-line"], "arch": "openstroke63-line"}
            m_up = from_config(cfg63, weights_follow=True).eval()
            load_weights(m_up, sd, new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5_line) - m_up(b5_line)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke63-Line Step-0 parity diff={diff}"


def test_v63_stage1_anchored_in_cand_and_object_class_consensus_fg_invariance():
    pg = _make_long_dash_fire_page()
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    pos0 = b0["pos"][0]
    m0 = b0["mask0"] > 0
    orig0 = torch.as_tensor(pg.index, dtype=torch.long)[pos0]
    links0 = flat_links(b0, full=True)
    _, _, _, _, ep_meta0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    main_idx = torch.nonzero((orig0 < 4) & m0[0], as_tuple=False).flatten()
    assert len(main_idx) == 4

    # 1. Stage-1-anchored in_cand entry + GPU 32-pt long-dash bridge + Stage-2 drowning rescue (doc000162 mechanism!)
    ref = UnifiedObjectRefinerV63(dim=32, obj_mask_p=0.0, stroke_classes=3, dash_bridge=True).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.zero_()
        ref.edge_mlp[-1].bias.fill_(4.0)      # link bridged 32pt dashes into 1 object
        ref.obj_mlp[-1].bias[0] = 5.0         # strong positive objectness
        ref.bc_mlp[0].weight.fill_(1.0)
        ref.bc_mlp[1].weight[0, 1] = 2.0      # read z_obj > 0
        ref.bc_s1_proj.weight[0, 0] = 2.0     # read b_s1 > 0
        ref.bc_mlp[3].weight[0, 0] = 4.0
        ref.bc_mlp[3].bias[1] = 4.0           # gate ~ 0.98

    # Construct Stage-2 drowned main dash 0 (b_s = -3.76 < in_cand 0.08!) with strong Stage-1 (b_s1 = +5.24!)
    z_s2 = torch.full((B, N, 3), -4.0)
    z_s2[..., 0] = 2.0  # background by default
    z_s1 = z_s2.clone()
    for i in main_idx:
        z_s2[0, i] = torch.tensor([-2.0, 2.5, -1.5])
        z_s1[0, i] = torch.tensor([-2.0, 3.24, -1.5])
    # Drown dash 0 in Stage-2 to b_s = -3.76 (p_s = 0.023 < 0.08!), while Stage-1 stays b_s1 = +5.24!
    z_s2[0, main_idx[0]] = torch.tensor([1.76, -2.0, -5.0])
    h_dummy = torch.zeros((B, N, 32))
    with torch.inference_mode():
        z_out, st = ref(h_dummy, z_s2, b0, links0, ep_meta0, stroke_classes=3, z_stage1=z_s1)
    assert st["n_bridged"] >= 3, f"Expected >= 3 GPU-bridged 32pt dash links, got {st['n_bridged']}"
    assert bool(st["in_cand"][main_idx[0]]), "Stage-1 confident stroke drowned by Stage-2 MUST stay inside in_cand!"
    b_in_0 = float(torch.logsumexp(z_s2[0, main_idx[0], 1:], dim=-1) - z_s2[0, main_idx[0], 0])
    b_out_0 = float(torch.logsumexp(z_out[0, main_idx[0], 1:], dim=-1) - z_out[0, main_idx[0], 0])
    assert b_out_0 - b_in_0 > 3.5, f"Expected Stage-3 rescue > +3.5 logits, got {b_out_0 - b_in_0:.2f}"

    # 2. Object-Level Class Consensus + EXACT Foreground Invariance (delta_cls NEVER changes P(pipe)!)
    torch.manual_seed(630)
    ref_cls = UnifiedObjectRefinerV63(dim=32, obj_mask_p=0.0, stroke_classes=3, dash_bridge=True).eval()
    with torch.no_grad():
        # Freeze bc_mlp[-1] at 0 (delta_obj == 0) while giving bc_cls_mlp[-1] strong non-zero weights!
        ref_cls.bc_mlp[-1].weight.zero_()
        ref_cls.bc_mlp[-1].bias.zero_()
        ref_cls.bc_cls_mlp[-1].weight.normal_(0.0, 0.8)
        ref_cls.bc_cls_mlp[-1].bias.normal_(0.0, 0.3)
    h_r = torch.randn((B, N, 32))
    with torch.inference_mode():
        z_cls_out, _ = ref_cls(h_r, z_s2, b0, links0, ep_meta0, stroke_classes=3, z_stage1=z_s1)
    b_before = torch.logsumexp(z_s2[..., 1:], dim=-1) - z_s2[..., 0]
    b_after = torch.logsumexp(z_cls_out[..., 1:], dim=-1) - z_cls_out[..., 0]
    assert float((b_after - b_before).abs().max()) < 1e-5, "delta_cls must be 100% orthogonal to P(pipe)!"
    role_diff = ((z_cls_out[..., 1] - z_cls_out[..., 2]) - (z_s2[..., 1] - z_s2[..., 2])).abs()[m0]
    assert float(role_diff.max()) > 0.05, "Expected non-trivial object-level class consensus shift!"


def test_v63_gpu_dash_bridge_and_exact_invariance():
    pg = _make_long_dash_fire_page()
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    pos0 = b0["pos"][0]
    m0 = b0["mask0"] > 0
    links0 = flat_links(b0, full=True)
    _, _, _, _, ep_meta0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    # Verify GPU dash bridge links all 4 main 32pt-gap dashes (and ZERO cross-style links)
    sid0, _ = live_visual_style_ids(b0["x"], b0["length"], b0["mask0"], max_styles=128)
    ba, bb = gpu_same_style_dash_links(b0, sid0, max_gap=42.0)
    oi0 = b0["oinst"].reshape(-1)
    assert int(((oi0[ba] == 0) & (oi0[bb] == 0)).sum()) == 3
    assert int(((oi0[ba] >= 0) & (oi0[bb] >= 0) & (oi0[ba] != oi0[bb])).sum()) == 0

    # Strict 8-fold dihedral, path-reversal, edge-swap, and 0-PDF-layer invariance with NON-ZERO weights in EVERY submodule!
    torch.manual_seed(77)
    ref_inv = UnifiedObjectRefinerV63(dim=32, obj_mask_p=0.0, stroke_classes=3, dash_bridge=True).eval()
    with torch.no_grad():
        ref_inv.bc_mlp[-1].weight.normal_(0.0, 0.25)
        ref_inv.bc_mlp[-1].bias.normal_(0.0, 0.1)
        ref_inv.bc_s1_proj.weight.normal_(0.0, 0.25)
        ref_inv.bc_cls_mlp[-1].weight.normal_(0.0, 0.25)
        ref_inv.bc_cls_mlp[-1].bias.normal_(0.0, 0.1)
    h_base = torch.randn(len(pg), 32)
    z_base = torch.randn(len(pg), 3)
    zs1_base = torch.randn(len(pg), 3)

    with torch.inference_mode():
        z_ref, _ = ref_inv(
            h_base[pos0][None, :], z_base[pos0][None, :], b0, links0, ep_meta0,
            stroke_classes=3, z_stage1=zs1_base[pos0][None, :],
        )
    ref_map = {int(pos0[i]): z_ref[0, i].clone() for i in range(N) if m0[0, i]}

    # Edge (i <-> j) swap invariance
    links_sw = (links0[1], links0[0], links0[2])
    with torch.inference_mode():
        z_sw, _ = ref_inv(
            h_base[pos0][None, :], z_base[pos0][None, :], b0, links_sw, ep_meta0,
            stroke_classes=3, z_stage1=zs1_base[pos0][None, :],
        )
    assert float((z_sw - z_ref).abs().max()) < 1e-4, "Edge swap broke UnifiedObjectRefinerV63 symmetry!"

    # 8-fold dihedral invariance (k = 1..7)
    for k in range(1, 8):
        bk = collate([dihedral(window(pg, 0, len(pg)), k)], n_levels=3, topo_mode="uni")
        mk = bk["mask0"][0] > 0
        posk = bk["pos"][0]
        lk = flat_links(bk, full=True)
        _, _, _, _, epk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        with torch.inference_mode():
            zk, _ = ref_inv(
                h_base[posk][None, :], z_base[posk][None, :], bk, lk, epk,
                stroke_classes=3, z_stage1=zs1_base[posk][None, :],
            )
        max_d = max(float((zk[0, i] - ref_map[int(posk[i])]).abs().max()) for i in range(len(posk)) if mk[i])
        assert max_d < 1e-4, f"Dihedral k={k} broke UnifiedObjectRefinerV63 invariance: max|diff|={max_d}"

    # Path-reversal invariance
    w_rev = window(pg, 0, len(pg))
    w_rev["pts"] = w_rev["pts"][:, ::-1, :].copy()
    b_rev = collate([w_rev], n_levels=3, topo_mode="uni")
    mr = b_rev["mask0"][0] > 0
    posr = b_rev["pos"][0]
    lr = flat_links(b_rev, full=True)
    _, _, _, _, epr = directed_junction_geometry_v58(b_rev, lr[0], lr[1], lr[2], b_rev["x"], style=True)
    with torch.inference_mode():
        zr, _ = ref_inv(
            h_base[posr][None, :], z_base[posr][None, :], b_rev, lr, epr,
            stroke_classes=3, z_stage1=zs1_base[posr][None, :],
        )
    max_r = max(float((zr[0, i] - ref_map[int(posr[i])]).abs().max()) for i in range(len(posr)) if mr[i])
    assert max_r < 1e-4, f"Path reversal broke UnifiedObjectRefinerV63 invariance: max|diff|={max_r}"

    # 0-PDF-layer invariance
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    b_lay = collate([w_lay], n_levels=3, topo_mode="uni")
    ml = b_lay["mask0"][0] > 0
    posl = b_lay["pos"][0]
    ll = flat_links(b_lay, full=True)
    _, _, _, _, epl = directed_junction_geometry_v58(b_lay, ll[0], ll[1], ll[2], b_lay["x"], style=True)
    with torch.inference_mode():
        zl, _ = ref_inv(
            h_base[posl][None, :], z_base[posl][None, :], b_lay, ll, epl,
            stroke_classes=3, z_stage1=zs1_base[posl][None, :],
        )
    max_l = max(float((zl[0, i] - ref_map[int(posl[i])]).abs().max()) for i in range(len(posl)) if ml[i])
    assert max_l < 1e-5, f"PDF layer scramble changed UnifiedObjectRefinerV63 output: max|diff|={max_l}"


def test_v63_budget_cli_loss_purity_and_multistep_training():
    # 1. Exact parameter budget
    m60_p = build("openstroke60-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m63_p = build("openstroke63-poly", N_FEATURES, img_pretrained=False)
    assert sum(p.numel() for p in m63_p.parameters()) < sum(p.numel() for p in m60_p.parameters())

    m62_l = build("openstroke62-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    m63_l = build("openstroke63-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    delta_l = sum(p.numel() for p in m63_l.parameters()) - sum(p.numel() for p in m62_l.parameters())
    assert 6_500 < delta_l < 8_000, f"Expected ~7.16K new params over v62-line, got +{delta_l}"

    # 2. param_groups lr_scale = 2.0 on v63 modules, 0.1 on ResNet
    pgs = param_groups(m63_l, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m63_l.belief_refiner.v63_step.weight)] == 2.0
    assert id_to_lr[id(m63_l.obj_refiner_v63.bc_s1_proj.weight)] == 2.0
    assert id_to_lr[id(m63_l.obj_refiner_v63.obj_cls_head[1].weight)] == 2.0
    assert id_to_lr[id(m63_l.obj_refiner_v63.bc_cls_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m63_l.img.stem[0].weight)] == 0.1

    # 3. CLI presets & describe_arch
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap_l = ap.parse_args(["--model", "openstroke63-line", "--data", "dummy"])
    finalize(ap_l)
    assert ap_l.obj_v63 is True and ap_l.obj_v62 is False and ap_l.obj_v61 is False and ap_l.group_head is False
    assert describe_arch(m63_l.config).startswith("openstroke63-line")

    ap_p = ap.parse_args(["--model", "openstroke63-poly", "--data", "dummy"])
    finalize(ap_p)
    assert ap_p.obj_v63 is True and ap_p.select_by == "object" and abs(float(ap_p.dash_aug) - 0.45) < 1e-6
    assert describe_arch(m63_p.config) == "openstroke63-poly"

    # 4. Multi-step CPU training + grad flow on:
    #    (a) 3-class openstroke63-line WITH class-pure oinst (fire_3cls_v8 style)
    #    (b) 3-class openstroke63-line WITHOUT oinst (legacy fallback purity guard -> finite, no NaN!)
    #    (c) Negative-only page (label == 0 everywhere -> FP rejection gradient!)
    #    (d) Binary openstroke63-poly (no ocls!)
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    torch.manual_seed(631)
    pg_l = _make_long_dash_fire_page()
    ml = build("openstroke63-line", N_FEATURES, stroke_classes=3, **small_no_eg).train()
    ml.obj_refiner_v63.obj_mask_p = 1.0  # force denoising + role-flip every step in unit test
    opt_l = torch.optim.AdamW(param_groups(ml, 0.01), lr=2e-3)
    bl = collate([window(pg_l, 0, len(pg_l))], n_levels=3, topo_mode="uni")
    for _ in range(3):
        opt_l.zero_grad()
        zl = ml(bl)
        lm, _ = hierarchical_line_loss_v59(zl, bl, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v63(ml.obj_refiner_v63, ml.last_obj_v63, bl)
        assert torch.isfinite(lm) and torch.isfinite(lo)
        (lm + OBJ_V63_LOSS_W * lo).backward()
        opt_l.step()
    assert float(ml.belief_refiner.v63_step.weight.detach().abs().max()) > 0.0
    assert float(ml.obj_refiner_v63.bc_s1_proj.weight.detach().abs().max()) > 0.0
    assert float(ml.obj_refiner_v63.bc_cls_mlp[-1].weight.detach().abs().max()) > 0.0

    # Legacy no-oinst 3-class batch (mixed fallback object -> purity guard keeps loss finite!)
    pg_nol = _make_line_run_page()
    b_nol = collate([window(pg_nol, 0, len(pg_nol))], n_levels=3, topo_mode="uni")
    b_nol.pop("oinst", None)
    opt_l.zero_grad()
    zl_nol = ml(b_nol)
    lo_nol = object_centric_loss_v63(ml.obj_refiner_v63, ml.last_obj_v63, b_nol)
    assert torch.isfinite(lo_nol)
    lo_nol.backward()

    # Negative-only page (label == 0 everywhere -> positive FP rejection loss!)
    b_neg = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bl.items()}
    b_neg["label"] = torch.zeros_like(b_neg["label"])
    b_neg["oinst"] = torch.full_like(b_neg["oinst"], -1)
    ref_neg = UnifiedObjectRefinerV63(dim=32, obj_mask_p=0.0, stroke_classes=3).train()
    h_d = torch.randn((1, b_neg["mask0"].shape[1], 32), requires_grad=True)
    z_fp = torch.zeros((1, b_neg["mask0"].shape[1], 3), requires_grad=True)
    z_fp_in = z_fp + torch.tensor([-1.0, 1.5, 0.5])  # false-positive candidate cluster!
    _, st_neg = ref_neg(h_d, z_fp_in, b_neg, flat_links(b_neg, full=True), None, stroke_classes=3, z_stage1=z_fp_in)
    loss_neg = object_centric_loss_v63(ref_neg, st_neg, b_neg)
    assert torch.isfinite(loss_neg) and float(loss_neg.item()) > 0.0
    loss_neg.backward()
    assert ref_neg.obj_mlp[1].weight.grad is not None and float(ref_neg.obj_mlp[1].weight.grad.abs().max()) > 0.0

    # Binary openstroke63-poly (no ocls!)
    pg_p, _ = _make_micro_dash_and_grid_page()
    mp = build("openstroke63-poly", N_FEATURES, stroke_classes=1, **small_no_eg).train()
    mp.obj_refiner_v63.obj_mask_p = 1.0
    opt_p = torch.optim.AdamW(param_groups(mp, 0.01), lr=2e-3)
    bp = collate([window(pg_p, 0, len(pg_p))], n_levels=3, topo_mode="uni")
    bp.pop("ocls", None)
    for _ in range(3):
        opt_p.zero_grad()
        zp = mp(bp)
        lm, _ = loss_v2(zp, bp, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v63(mp.obj_refiner_v63, mp.last_obj_v63, bp)
        assert torch.isfinite(lm) and torch.isfinite(lo)
        (lm + OBJ_V63_LOSS_W * lo).backward()
        opt_p.step()
    assert float(mp.obj_refiner_v63.bc_s1_proj.weight.detach().abs().max()) > 0.0


def test_v63_validation_collects_same_object_links():
    """E182 crash (2026-12-13): validation only gathered `same_obj` links for v61/v62, so the per-page link list of a
    v63 model stayed empty and the epoch object score indexed into it (IndexError). The links must come back per page."""
    from openstroke.engine.trainer import predict_page

    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    torch.manual_seed(632)
    pg = _make_long_dash_fire_page()
    m = build("openstroke63-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
    edges: list = []
    predict_page(m, pg, len(pg), torch.device("cpu"), 1, 1, None, edge_out=edges)
    assert len(edges) == 1
    pairs, logits = edges[0]
    assert len(pairs) > 0 and len(pairs) == len(logits)
