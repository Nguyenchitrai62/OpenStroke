"""Unit tests for F270 universal triangulated thin-ribbon canonicalization (openstroke/ribbon.py)
and per-cohort / plan_regions Val diagnostic reporting (openstroke/engine/trainer.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from openstroke.data import Page, page_from_arrays, page_from_npz
from openstroke.engine.trainer import _plan_region_masks, _print_report_cohorts
from openstroke.graph import GRAPH_VERSION, shape_graph
from openstroke.ribbon import canonicalize_triangulated_ribbons


def _make_triangulated_quad(p0: tuple[float, float], p1: tuple[float, float], width: float) -> np.ndarray:
    """Build exact 6-segment AutoCAD triangle-pair ribbon for polyline segment p0 -> p1 of thickness width."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    L = float(np.hypot(d[0], d[1]))
    nx, ny = -d[1] / L * (0.5 * width), d[0] / L * (0.5 * width)
    a0 = a + np.array([nx, ny])
    a1 = a - np.array([nx, ny])
    b0 = b + np.array([nx, ny])
    b1 = b - np.array([nx, ny])
    return np.array(
        [
            # Triangle 1: a0 -> a1 (short w) -> b1 (long) -> a0 (diag)
            [a0[0], a0[1], a1[0], a1[1]],
            [a1[0], a1[1], b1[0], b1[1]],
            [b1[0], b1[1], a0[0], a0[1]],
            # Triangle 2: a1 -> b1 (long) -> b0 (short w) -> a1 (diag)
            [a1[0], a1[1], b1[0], b1[1]],
            [b1[0], b1[1], b0[0], b0[1]],
            [b0[0], b0[1], a1[0], a1[1]],
        ],
        dtype=np.float32,
    )


def _synthetic_page_arrays() -> dict[str, np.ndarray]:
    # Shape 0: AutoCAD triangulated 2-segment thin ribbon pipe (12 segs, width=0.90pt, tc=2)
    q1 = _make_triangulated_quad((10.0, 20.0), (110.0, 20.0), 0.90)
    q2 = _make_triangulated_quad((110.0, 20.0), (110.0, 90.0), 0.90)
    s0 = np.vstack([q1, q2])

    # Shape 1: Triangulated thin ribbon with 1 degenerate 2-segment endcap (11 segs, width=0.40pt, tc=2)
    q3 = _make_triangulated_quad((200.0, 20.0), (280.0, 20.0), 0.40)
    q4_full = _make_triangulated_quad((280.0, 20.0), (284.0, 24.0), 0.40)
    # Drop the 5th segment (short endcap of tri 2) and collapse tri 2 into 2-seg back-and-forth
    tri2_deg = np.array([[280.0, 19.8, 284.0, 23.8], [284.0, 23.8, 280.0, 19.8]], dtype=np.float32)
    s1 = np.vstack([q3, q4_full[:3], tri2_deg])

    # Shape 2: Normal stroked branch connecting cleanly to shape 0's centerline end (110, 90) -> (150, 90)
    s2 = np.array([[110.0, 90.0, 150.0, 90.0]], dtype=np.float32)

    # Shape 3: Wide 2D filled HVAC duct / wall rectangle (width=18pt > 2.5pt, tc=2) -> MUST NOT canonicalize!
    s3 = _make_triangulated_quad((10.0, 150.0), (110.0, 150.0), 18.0)

    # Shape 4: Tiny filled riser dot (diag=2.5pt < 6pt, tc=2) -> MUST NOT canonicalize!
    s4 = _make_triangulated_quad((50.0, 50.0), (52.0, 50.0), 0.8)

    shapes = [s0, s1, s2, s3, s4]
    off = np.zeros(len(shapes) + 1, dtype=np.int64)
    for i, s in enumerate(shapes):
        off[i + 1] = off[i] + len(s)
    segs = np.vstack(shapes)
    lens = np.array(
        [float(np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]).sum()) for s in shapes],
        dtype=np.float32,
    )
    bboxes = np.array(
        [[s[:, [0, 2]].min(), s[:, [1, 3]].min(), s[:, [0, 2]].max(), s[:, [1, 3]].max()] for s in shapes],
        dtype=np.float32,
    )
    n = len(shapes)
    return {
        "meta": np.array(json.dumps({"stem": "synth", "mode": "plumbing", "page_width": 400.0, "page_height": 300.0})),
        "segments": segs,
        "shape_offsets": off,
        "length": lens,
        "bbox": bboxes,
        "label": np.array([1, 1, 1, 0, 0], dtype=np.uint8),
        "type_code": np.array([2, 2, 0, 2, 2], dtype=np.uint8),
        "width": np.array([0.0, 0.0, 0.72, 0.0, 0.0], dtype=np.float32),
        "stroke_rgb": np.array([[0, 0, 0], [np.nan, np.nan, np.nan], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        "fill_rgb": np.array([[0, 0, 0], [0.1, 0.2, 0.3], [np.nan, np.nan, np.nan], [0, 0, 0], [0, 0, 0]], dtype=np.float32),
        "stroke_opacity": np.ones(n, dtype=np.float32),
        "fill_opacity": np.ones(n, dtype=np.float32),
        "close_path": np.zeros(n, dtype=np.uint8),
        "even_odd": np.zeros(n, dtype=np.uint8),
        "dashed": np.zeros(n, dtype=np.uint8),
        "seqno": np.arange(n, dtype=np.int32),
        "op_counts": np.array([[len(s), 0, 0, 0] for s in shapes], dtype=np.int32),
        "layer_id": np.zeros(n, dtype=np.int32),
        "layer_names": np.array(["0"]),
    }


def test_ribbon_canonicalizer_geometry_idempotence_and_parity(tmp_path: Path):
    assert GRAPH_VERSION == "g5"
    raw = _synthetic_page_arrays()
    canon, nconv = canonicalize_triangulated_ribbons(raw)

    # Shapes 0 and 1 converted; shape 2 already tc=0; shape 3 (18pt 2D duct) & shape 4 (2.5pt dot) untouched!
    assert nconv == 2
    assert canon["type_code"].tolist() == [0, 0, 0, 2, 2]
    assert abs(float(canon["width"][0]) - 0.90) < 0.05
    assert abs(float(canon["width"][1]) - 0.40) < 0.05
    # Fill RGB promoted to stroke_rgb when stroke_rgb was NaN on shape 1
    assert np.allclose(canon["stroke_rgb"][1], [0.1, 0.2, 0.3], atol=1e-5)
    assert np.isnan(canon["fill_rgb"][0, 0]) and np.isnan(canon["fill_rgb"][1, 0])
    # Centerline length of shape 0 is ~170pt (100 + 70), NOT ~680pt!
    assert 168.0 <= float(canon["length"][0]) <= 172.0
    # Idempotence: second pass converts 0 shapes with zero copy
    canon2, nconv2 = canonicalize_triangulated_ribbons(canon)
    assert nconv2 == 0 and canon2 is canon

    # Graph connects canonicalized centerline end (110, 90) of shape 0 cleanly to branch shape 2!
    edges, _ = shape_graph(raw)
    assert any(tuple(r) == (0, 2) for r in edges.tolist())

    # Exact parity between page_from_npz and page_from_arrays + original Page.length preservation!
    npz_path = tmp_path / "synth.npz"
    np.savez_compressed(npz_path, **raw)
    p_npz = page_from_npz(npz_path, "synth", "plumbing", graph=True, no_layers=True, pieces=False)
    p_arr = page_from_arrays(raw, "synth", "plumbing", graph=True, no_layers=True, pieces=False)
    assert np.array_equal(p_npz.index, p_arr.index)
    assert np.allclose(p_npz.x, p_arr.x, atol=1e-6)
    assert np.allclose(p_npz.pts, p_arr.pts, atol=1e-6)
    assert np.array_equal(p_npz.edges, p_arr.edges)
    assert np.array_equal(p_npz.ekind, p_arr.ekind)
    # Original raw length preserved in Page.length (no metric denominator drift!)
    assert np.allclose(p_npz.length, raw["length"][p_npz.index])

    # Zero 180-degree hairpins on canonicalized shape 0!
    pos0 = int(np.flatnonzero(p_npz.index == 0)[0])
    pts0 = p_npz.pts[pos0].astype(np.float64)
    d = np.diff(pts0, axis=0)
    u = d / np.maximum(np.hypot(d[:, 0], d[:, 1])[:, None], 1e-6)
    cos_t = (u[:-1] * u[1:]).sum(axis=1)
    assert int((cos_t < -0.5).sum()) == 0


def test_report_cohorts_and_plan_regions(tmp_path: Path):
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    # Page 1: sqlite_gt with plan_region [0,0,100,100]; 1 true inside PR + 1 false positive outside PR
    (gt_dir / "sql_p1.json").write_text(
        json.dumps({"plan_regions": [[[0, 0], [100, 0], [100, 100], [0, 100]]]}),
        encoding="utf-8",
    )
    x_dummy = np.zeros((2, 47), dtype=np.float32)
    pts_dummy = np.zeros((2, 16, 2), dtype=np.float16)
    p_sql = Page(
        "sql_p1", "plumbing", x_dummy,
        np.array([[50.0, 50.0], [200.0, 200.0]], dtype=np.float32),
        pts_dummy, np.zeros(2, np.int64), np.array([1, 0], np.uint8),
        np.array([100.0, 200.0], np.float32), np.arange(2, dtype=np.int64), None,
    )
    p_neg = Page(
        "neg_p1", "plumbing", x_dummy,
        np.array([[50.0, 50.0], [60.0, 60.0]], dtype=np.float32),
        pts_dummy, np.zeros(2, np.int64), np.array([0, 0], np.uint8),
        np.array([80.0, 40.0], np.float32), np.arange(2, dtype=np.int64), None,
    )
    masks = _plan_region_masks([p_sql, p_neg], tmp_path)
    assert "sql_p1" in masks and masks["sql_p1"].tolist() == [True, False]
    assert "neg_p1" not in masks

    # Scores predict both tokens of p_sql high (FP outside PR = 200pt!) and 1 token of p_neg high (80pt FP)
    vscores = [np.array([0.9, 0.9], dtype=np.float32), np.array([0.8, 0.1], dtype=np.float32)]
    proto = {"report_cohorts": {"val_sql": ["sql_p1"], "val_neg_sch": ["neg_p1"]}}
    rec: dict = {}
    _print_report_cohorts([p_sql, p_neg], vscores, 0.5, proto, masks, rec)
    # Full-page val_sql has TP=100, FP=200 -> P=1/3, R=1.0, F2=5*(1/3)/(4/3+1)=5/7=0.7143
    assert abs(rec["F2:val_sql"] - 0.7143) < 1e-3
    # Inside plan_regions val_sql_pr has TP=100, FP=0 -> F2=1.0000!
    assert abs(rec["F2:val_sql_pr"] - 1.0) < 1e-4
    # Negative page reports exact FP length (80pt)
    assert abs(rec["FP:val_neg_sch"] - 80.0) < 1e-3
    # Overall all_pr combines sql inside PR (TP=100, FP=0) + neg (FP=80) -> P=100/180, R=1.0, F2=5*(5/9)/(20/9+1)=25/29=0.8621
    assert abs(rec["F2:all_pr"] - (25.0 / 29.0)) < 1e-3
