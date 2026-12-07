"""Unit tests for F273:
  1. Universal compound-path canonicalizer (``openstroke.geometry.canonicalize_shapes``) + end-to-end
     ``payload_arrays`` / ``OpenStroke`` / decoupled ``postprocess_hvac`` & ``postprocess_lines`` alignment.
  2. HVAC monochrome / equal-width style-OOD augmentation (``openstroke.data.restyle_robust``).
  3. Postproc anti-overfit guards in ``openstroke.hvac_faces`` (``mitered_ev`` swallows_ext, ``cid_cr``,
     ``cid_ev``, and huge high-conf ``iso_duct_short`` trunk preservation).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")


def _line(x0: float, y0: float, x1: float, y1: float) -> list:
    return ["l", [float(x0), float(y0)], [float(x1), float(y1)]]


def _shape(items: list, *, typ: str = "s", color=(0.0, 0.0, 0.0), width: float = 0.60, close: bool = False) -> dict:
    return {
        "items": items,
        "type": typ,
        "color": list(color),
        "width": float(width),
        "closePath": bool(close),
        "layer": "0",
        "rect": [0.0, 0.0, 100.0, 100.0],
    }


def test_canonicalize_shapes_splits_monochrome_collar_and_disconnected_paths_idempotently():
    from openstroke.geometry import canonicalize_shapes, page_segments

    # 1) Monochrome AutoCAD merged Chân rẽ vuông tròn: 4-item closed trapezoid + 2-item inner V-crease
    collar_merged = _shape(
        [
            _line(0, 0, 10, 0),
            _line(10, 0, 8, 6),
            _line(8, 6, 2, 6),
            _line(2, 6, 0, 0),      # closes loop at (0, 0)
            _line(0, 0, 5, 3),      # inner V-crease leg 1 (starts at loop close!)
            _line(5, 3, 10, 0),     # inner V-crease leg 2
        ],
        close=True,
    )
    # 2) Disconnected stroked lines merged into one compound shape
    disconn = _shape([_line(20, 0, 30, 0), _line(50, 0, 60, 0)])
    # 3) Intact closed 4-item rectangle (no trailing items) -> MUST stay 1 untouched shape
    intact_rect = _shape(
        [_line(0, 20, 10, 20), _line(10, 20, 10, 30), _line(10, 30, 0, 30), _line(0, 30, 0, 20)],
        close=True,
    )
    # 4) Filled compound path ('fs' / 'f') -> MUST NEVER be split (preserves fill / even-odd holes)
    filled_compound = _shape(
        [
            _line(0, 40, 10, 40), _line(10, 40, 10, 50), _line(10, 50, 0, 50), _line(0, 50, 0, 40),
            _line(2, 42, 8, 42), _line(8, 42, 8, 48), _line(8, 48, 2, 48), _line(2, 48, 2, 42),
        ],
        typ="fs",
        close=True,
    )
    # 5) Multi-rect stroked shape (two atomic 're' items) -> splits into 2 closed rects
    two_rects = _shape([["re", [70, 0, 80, 10]], ["re", [90, 0, 100, 10]]])
    # 6) Single-item shape -> untouched reference
    single = _shape([_line(0, 60, 40, 60)])

    raw_shapes = [collar_merged, disconn, intact_rect, filled_compound, two_rects, single]
    canon, parents = canonicalize_shapes(raw_shapes, return_parents=True)

    # Expected: 2 (collar) + 2 (disconn) + 1 (intact) + 1 (filled) + 2 (two_rects) + 1 (single) = 9
    assert len(canon) == 9
    assert parents.tolist() == [0, 0, 1, 1, 2, 3, 4, 4, 5]
    # Collar split cleanly into closed 4-item trapezoid + open 2-item V-crease, stale rect removed
    assert len(canon[0]["items"]) == 4 and canon[0]["closePath"] is True and "rect" not in canon[0]
    assert len(canon[1]["items"]) == 2 and canon[1]["closePath"] is False and "rect" not in canon[1]
    # Untouched shapes remain exact same object references (zero copy overhead)
    assert canon[4] is intact_rect
    assert canon[5] is filled_compound
    assert canon[8] is single

    # Strict geometric invariance: exact segment count and total ink length preserved
    s_raw = page_segments(raw_shapes)
    s_can = page_segments(canon)
    assert len(s_can.seg) == len(s_raw.seg)
    assert np.allclose(s_can.length.sum(), s_raw.length.sum(), atol=1e-9)

    # Strict idempotence: second pass splits 0 shapes and returns identical references
    canon2, parents2 = canonicalize_shapes(canon, return_parents=True)
    assert len(canon2) == len(canon)
    assert parents2.tolist() == list(range(len(canon)))
    assert all(a is b for a, b in zip(canon2, canon))

    # Critical AutoCAD invariant: when PDF shape had closePath=False (4-line collar + 2-line V-crease),
    # split sub-paths MUST keep closePath=False (never fabricate closePath=True into symbol subspace!).
    autocad_collar = _shape(collar_merged["items"], close=False)
    ac_canon = canonicalize_shapes([autocad_collar])
    assert len(ac_canon) == 2
    assert ac_canon[0]["closePath"] is False and ac_canon[1]["closePath"] is False


def test_payload_arrays_and_decoupled_postprocess_compound_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    from openstroke import OpenStroke
    from openstroke.features import FEATURE_NAMES, N_FEATURES
    from openstroke.infer import payload_arrays
    from openstroke.line_decoder import postprocess_lines
    from openstroke.models import build

    # Build payload containing 1 merged 6-item collar + 10 single lines
    shapes = [
        _shape([
            _line(10, 10, 20, 10), _line(20, 10, 18, 16), _line(18, 16, 12, 16), _line(12, 16, 10, 10),
            _line(10, 10, 15, 13), _line(15, 13, 20, 10),
        ], close=True)
    ] + [_shape([_line(30 + 5 * k, 10, 30 + 5 * k, 40)]) for k in range(10)]
    pay = {"shapes": shapes, "document_metadata": {"page_width": 200.0, "page_height": 200.0}}

    arr_c, info_c = payload_arrays(pay, canonicalize=True)
    arr_r, info_r = payload_arrays(pay, canonicalize=False)
    assert info_c["shapes"] == 12 and info_c["raw_shapes"] == 11 and info_c["canonicalized"] is True
    assert info_c["parent_index"].tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert info_r["shapes"] == 11 and info_r["canonicalized"] is False

    # Tiny model roundtrip: Service A (canonicalize=True default) -> compact JSON -> Service B postprocess_lines
    m = build("openstroke45", N_FEATURES, dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32, img_pretrained=False).eval()
    ck_path = tmp_path / "tiny.pt"
    torch.save({
        "model": m.state_dict(), "config": dict(m.config),
        "args": {"window": 256}, "feature_names": list(FEATURE_NAMES), "threshold": 0.5,
    }, ck_path)

    model = OpenStroke(ck_path, device="cpu", threads=1)
    r_can = model.predict(pay)[0]
    r_raw = model.predict(pay, canonicalize=False)[0]
    assert len(r_can.prob) == 12
    assert len(r_raw.prob) == 11

    # Decoupled postprocess_lines handles BOTH canonicalized and non-canonicalized responses seamlessly!
    lp_can = postprocess_lines(pay, r_can.to_json(compact=True, min_prob=0.0), thr=0.0, mode="fire")
    lp_raw = postprocess_lines(pay, r_raw.to_json(compact=True, min_prob=0.0), thr=0.0, mode="fire")
    assert "lines" in lp_can and "lines" in lp_raw


def test_restyle_robust_hvac_monochrome_equal_width_preserves_order():
    from openstroke.data import HAS_STROKE, LOG_WIDTH, STROKE, TYPE_COLS, restyle_robust
    from openstroke.features import N_FEATURES

    # Thick ducts (0.60pt, red) + thin background walls (0.18pt, black, majority)
    base = np.zeros((160, N_FEATURES), dtype=np.float32)
    base[:, HAS_STROKE] = 1.0
    base[:, TYPE_COLS[0]] = 1.0
    base[:40, LOG_WIDTH] = np.log1p(6.0)
    base[:40, STROKE] = [0.9, 0.1, 0.1]
    base[40:, LOG_WIDTH] = np.log1p(1.8)
    base[40:, STROKE] = [0.0, 0.0, 0.0]

    n_mono_flat = 0
    n_dom_merge = 0
    n_order_strict = 0
    for sd in range(120):
        x = base.copy()
        restyle_robust(x, np.random.default_rng(sd))
        assert np.isfinite(x).all()
        # HVAC mode must NEVER emit type_fs wide-polyline ribbons
        assert float(x[:, TYPE_COLS[2]].sum()) == 0.0
        wd = x[:40, LOG_WIDTH]
        wb = x[40:, LOG_WIDTH]
        # Monotonicity: whenever both non-zero, thick ducts must NEVER fall strictly below thin background!
        if (wd > 0).all() and (wb > 0).all():
            assert float(wd.mean()) >= float(wb.mean()) - 1e-5
        is_flat = bool(np.allclose(x[:, LOG_WIDTH], x[0, LOG_WIDTH], atol=1e-4))
        is_black = bool(np.allclose(x[:, STROKE], 0.0, atol=1e-5))
        if is_flat and is_black:
            n_mono_flat += 1
        elif is_flat and not is_black:
            n_dom_merge += 1
        elif (wd > wb[0] + 1e-4).all() and (wb > 0).all():
            n_order_strict += 1

    assert n_order_strict >= 55, f"Expected >=55/120 strict order-preserving HVAC trials, got {n_order_strict}"
    assert n_mono_flat >= 6, f"Expected >=6/120 joint monochrome+equal-width HVAC trials, got {n_mono_flat}"
    assert (n_mono_flat + n_dom_merge) >= 12, f"Expected >=12/120 equal-width/merged trials, got {n_mono_flat + n_dom_merge}"


def test_hvac_postproc_anti_overfit_guards_cid_cr_cid_ev_and_iso_duct():
    """Verify F273 anti-overfit guards protect crisp coaxial/trunk Ducts from cid_cr/cid_ev & huge trunk iso drops."""
    from openstroke.geometry import page_segments
    import openstroke.hvac_faces as hf

    # 3 coaxial touching crisp straight Ducts: left [0,20]x[0,10], mid [20,40]x[0,10], right [40,60]x[0,10]
    def _rect_lines(x0, y0, x1, y1):
        return [
            _shape([_line(x0, y0, x1, y0)]),
            _shape([_line(x1, y0, x1, y1)]),
            _shape([_line(x1, y1, x0, y1)]),
            _shape([_line(x0, y1, x0, y0)]),
        ]

    # Plus 1 huge isolated trunk duct [100,140]x[0,22.5] (area=900, asp=1.78, score=0.99)
    shapes = (
        _rect_lines(0, 0, 20, 10)
        + _rect_lines(20, 0, 40, 10)
        + _rect_lines(40, 0, 60, 10)
        + _rect_lines(100, 0, 140, 22.5)
    )
    segs = page_segments(shapes)
    n = len(shapes)
    prob = np.ones(n, dtype=np.float64)
    curved = np.zeros(n, dtype=bool)
    L = segs.shape_length().astype(np.float64)

    class _StubClf:
        classes_ = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        n_features_in_ = len(hf.FEATURES)

        def predict_proba(self, X):
            p = np.zeros((len(X), 8), dtype=np.float64)
            # Predict Duct (class 1) with score 0.92 on every face
            p[:, 1] = 0.92
            p[:, 0] = 0.08
            return p

    # Hostile GroupClsHead trying to force mid coaxial duct (shapes 4..7) to Chân rẽ (cls 6)
    # and right duct (shapes 8..11) to Elbow vuông (cls 3)
    ginst = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64)
    gcids = np.array([0, 1, 2, 3], dtype=np.int64)
    gcprobs = np.zeros((4, 8), dtype=np.float64)
    gcprobs[0, 1] = 0.95
    gcprobs[1, 6] = 0.95   # hostile Chân rẽ on coaxial middle duct!
    gcprobs[2, 3] = 0.95   # hostile Elbow vuông on elongated (asp=2.0 > 1.55) duct!
    gcprobs[3, 1] = 0.95
    gobj = {"instance_id": ginst, "cluster_ids": gcids, "cluster_probs": gcprobs}

    objs, _, _ = hf.faces_first_hybrid(
        segs, prob, curved, L, _StubClf(), hf.CLASSES, gobj, thr=0.50, drop_isolated_fittings=True
    )
    names = [o["shape_name"] for o in objs]
    # All 4 ducts must survive as Duct (middle protected from cid_cr, right protected from cid_ev,
    # huge 900 pt^2 asp=1.78 isolated trunk protected from iso_duct_short)!
    assert len(objs) == 4, f"Expected 4 Ducts, got {len(objs)}: {[(o['shape_name'], o['refined']) for o in objs]}"
    assert all(nm == "Duct" for nm in names), f"Unexpected override: {[(o['shape_name'], o['refined']) for o in objs]}"


def test_openstroke49_hvac_region_warmstart_and_losses():
    """Verify OpenStroke49 warm-starts cleanly from an OpenStroke48 HVAC (edge_head + group_head) checkpoint
    and produces finite stroke + edge + fg_boundary + page_gate losses with gradients."""
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    from openstroke.data import HAS_STROKE, LOG_WIDTH, STROKE, TYPE_COLS
    from openstroke.features import N_FEATURES
    from openstroke.models import build, load_weights
    from openstroke.models.openstroke49 import fg_boundary_loss, page_gate_loss

    torch.manual_seed(0)
    common = dict(
        dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32,
        img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True,
    )
    m48 = build("openstroke48", N_FEATURES, **common)
    m49 = build("openstroke49", N_FEATURES, **common)
    load_weights(m49, m48.state_dict(), new_heads=True)
    assert m49.edge_mlp is not None and m49.group_head is not None and m49.page_gate is True

    # Build minimal valid 2-level batch dict (B=2, N=32, 8 edges)
    B, N, P = 2, 32, 16
    x = torch.zeros(B, N, N_FEATURES)
    x[..., HAS_STROKE] = 1.0
    x[..., TYPE_COLS[0]] = 1.0
    x[..., LOG_WIDTH] = 1.5
    x[..., STROKE] = 0.2
    xy0 = torch.rand(B, N, 2) * 100.0
    pts = torch.linspace(0.0, 10.0, P).view(1, 1, P, 1).expand(B, N, P, 2).clone()
    pts[..., 1] = 0.0
    mask0 = torch.ones(B, N, dtype=torch.bool)
    perm0 = torch.arange(N).view(1, 1, N).expand(B, 4, N).clone()
    xy1 = xy0[:, :8]
    mask1 = torch.ones(B, 8, dtype=torch.bool)
    perm1 = torch.arange(8).view(1, 1, 8).expand(B, 4, 8).clone()
    parent1 = (torch.arange(N) % 8).view(1, N).expand(B, N).clone()
    le = torch.stack([torch.arange(0, 16, 2), torch.arange(1, 17, 2)], dim=-1).view(1, 8, 2).expand(B, 8, 2).clone()
    lem = torch.ones(B, 8, dtype=torch.bool)
    lek = torch.ones(B, 8, dtype=torch.long)
    lab = torch.zeros(B, N, dtype=torch.long)
    lab[0, :10] = 1   # page 0 positive floor plan; page 1 negative page
    b = {
        "x": x, "xy0": xy0, "pts": pts, "mask0": mask0, "perm0": perm0,
        "xy1": xy1, "mask1": mask1, "perm1": perm1, "parent1": parent1,
        "layer": torch.zeros(B, N, dtype=torch.long),
        "length": torch.full((B, N), 10.0),
        "label": lab,
        "edges": le, "emask": lem, "ekind": lek,
        "page_ctx": torch.zeros(B, 6),
    }

    m49.train()
    logit = m49(b)
    assert logit.shape == (B, N) and torch.isfinite(logit).all()
    assert m49.last_edge is not None and m49.last_h is not None
    assert m49.last_page_logit is not None and m49.last_edge_gate is not None
    loss = (
        torch.nn.functional.binary_cross_entropy_with_logits(logit, lab.float())
        + 0.15 * fg_boundary_loss(m49.last_edge_gate, b)
        + 0.15 * page_gate_loss(m49.last_page_logit, b)
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert m49.comp_ctx.edge_gate[1].weight.grad is not None and torch.isfinite(m49.comp_ctx.edge_gate[1].weight.grad).all()
    assert m49.style_ctx.page_head[0].weight.grad is not None and torch.isfinite(m49.style_ctx.page_head[0].weight.grad).all()

