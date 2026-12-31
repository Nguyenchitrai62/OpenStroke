"""Unit tests for auto-scale tiled inference (openstroke.tiling)."""
from __future__ import annotations

import numpy as np
import pytest

from openstroke.tiling import (
    auto_scale_enabled,
    measure_scale_trigger,
    merge_tiled_objects,
    plan_tiles,
    probe_scale_trigger,
    scale_tile_arrays,
)


def _rect_obj(x0: float, y0: float, x1: float, y1: float, *, name: str = "Duct", score: float = 0.9, p_cls: float = 0.95, strokes=None):
    return {
        "shape_name": name,
        "vertices": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "score": score,
        "p_cls": p_cls,
        "strokes": list(strokes or [0]),
    }


def _dummy_arrays(rects: list[tuple[float, float, float, float]]) -> dict[str, np.ndarray]:
    segs = []
    offs = [0]
    lens = []
    for x0, y0, x1, y1 in rects:
        segs.append([x0, y0, x1, y0])
        segs.append([x1, y0, x1, y1])
        offs.append(offs[-1] + 2)
        lens.append((x1 - x0) + (y1 - y0))
    n = len(rects)
    return {
        "segments": np.asarray(segs, dtype=np.float32),
        "shape_offsets": np.asarray(offs, dtype=np.int64),
        "length": np.asarray(lens, dtype=np.float32),
        "width": np.full(n, 0.72, dtype=np.float32),
        "stroke_rgb": np.zeros((n, 3), dtype=np.float32),
    }


def test_trigger_skips_normal_scale_sheets() -> None:
    objs = [_rect_obj(i * 30.0, 100.0, i * 30.0 + 20.0, 108.0) for i in range(40)]
    should_run, med_w, scale = measure_scale_trigger(objs, n_shapes=80_000, n_proposals=500)
    assert not should_run
    assert med_w == pytest.approx(8.0, abs=0.05)
    assert scale == 1.0


def test_trigger_skips_moderately_small_non_dense_sheet() -> None:
    # Matches Val page vw_62b1ac808de5_p0003 (med_w=2.83pt, 191k background shapes, only ~250 HVAC proposals)
    objs = [_rect_obj(i * 10.0, 100.0, i * 10.0 + 8.0, 102.83) for i in range(50)]
    should_run, med_w, scale = measure_scale_trigger(objs, n_shapes=191_000, n_proposals=300)
    assert not should_run
    assert med_w == pytest.approx(2.83, abs=0.05)
    assert scale == 1.0


def test_trigger_fires_on_1_to_1000_sheet() -> None:
    objs = [_rect_obj(i * 5.0, 700.0, i * 5.0 + 4.0, 701.9) for i in range(60)]
    should_run, med_w, scale = measure_scale_trigger(objs, n_shapes=220_000, n_proposals=4000)
    assert should_run
    assert med_w == pytest.approx(1.9, abs=0.05)
    assert 2.5 <= scale <= 3.3


def test_trigger_respects_min_objects() -> None:
    objs = [_rect_obj(0.0, 0.0, 4.0, 1.2) for _ in range(5)]
    should_run, _, _ = measure_scale_trigger(objs, n_shapes=200_000, n_proposals=3000)
    assert not should_run


def test_plan_tiles_horizontal_strip_avoids_vertical_split() -> None:
    # Mimics doc 330 active area: 1800 x 460 pt strip inside 2384 x 1684 page
    rects = [(160.0 + i * 18.0, 620.0 + (i % 10) * 40.0, 172.0 + i * 18.0, 624.0 + (i % 10) * 40.0) for i in range(100)]
    arrays = _dummy_arrays(rects)
    prob = np.full(len(rects), 0.8, dtype=np.float32)
    objs = [_rect_obj(*r) for r in rects[:30]]
    tiles = plan_tiles(arrays, prob, objs, scale=4.4, med_w=1.9, max_tile_px=2048.0)
    assert len(tiles) >= 4
    # Single row along Y because 460*4.4 <= 2048*1.12
    assert {t["iy"] for t in tiles} == {0}
    # Every tile has non-empty shapes and proper inner_edges flags
    assert tiles[0]["inner_edges"] == (False, False, True, False)
    assert tiles[-1]["inner_edges"] == (True, False, False, False)


def test_scale_tile_arrays_preserves_line_width_and_scales_geometry() -> None:
    arrays = _dummy_arrays([(100.0, 200.0, 110.0, 202.0), (120.0, 210.0, 130.0, 212.0)])
    sub = scale_tile_arrays(arrays, np.array([0, 1], dtype=np.int64), (100.0, 200.0), scale=4.0)
    assert np.allclose(sub["segments"][0], [0.0, 0.0, 40.0, 0.0])
    assert np.allclose(sub["length"][0], arrays["length"][0] * 4.0)
    # Pen line width stays unchanged
    assert np.allclose(sub["width"], arrays["width"])


def test_merge_tiled_objects_prefers_intact_over_seam_cut_and_remaps_strokes() -> None:
    tile_a = {
        "box": (0.0, 0.0, 100.0, 100.0),
        "inner_edges": (False, False, True, False),
        "shape_idx": np.array([10, 11, 12], dtype=np.int64),
    }
    tile_b = {
        "box": (60.0, 0.0, 160.0, 100.0),
        "inner_edges": (True, False, False, False),
        "shape_idx": np.array([11, 12, 13], dtype=np.int64),
    }
    scale = 4.0
    # Tile A cuts the duct at x=100 (local x=320..400 -> page x=80..100, touches right inner seam!)
    cut_a = _rect_obj(80.0 * scale, 20.0 * scale, 100.0 * scale, 25.0 * scale, score=0.95, strokes=[0, 1])
    # Tile B has the full intact duct (page x=80..120 -> local x=20..60 * scale, interior!)
    full_b = _rect_obj(20.0 * scale, 20.0 * scale, 60.0 * scale, 25.0 * scale, score=0.90, strokes=[1, 2])

    merged = merge_tiled_objects([([cut_a], tile_a, scale), ([full_b], tile_b, scale)])
    assert len(merged) == 1
    xs = [p[0] for p in merged[0]["vertices"]]
    assert min(xs) == pytest.approx(80.0)
    assert max(xs) == pytest.approx(120.0)
    # Stroke indices remapped via tile_b["shape_idx"]
    assert merged[0]["strokes"] == [12, 13]


def test_auto_scale_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENSTROKE_AUTO_SCALE", "0")
    assert not auto_scale_enabled()
    assert auto_scale_enabled(True)
    monkeypatch.setenv("OPENSTROKE_AUTO_SCALE", "1")
    assert auto_scale_enabled()


def _closed_box_arrays(boxes: list[tuple[float, float, float, float]]) -> dict[str, np.ndarray]:
    """Build E0 arrays where every (x0, y0, x1, y1) box is 4 distinct stroke segments (closed face)."""
    segs = []
    offs = [0]
    lens = []
    for x0, y0, x1, y1 in boxes:
        for sx0, sy0, sx1, sy1 in (
            (x0, y0, x1, y0),
            (x1, y0, x1, y1),
            (x1, y1, x0, y1),
            (x0, y1, x0, y0),
        ):
            segs.append([sx0, sy0, sx1, sy1])
            offs.append(offs[-1] + 1)
            lens.append(float(np.hypot(sx1 - sx0, sy1 - sy0)))
    n = len(lens)
    return {
        "segments": np.asarray(segs, dtype=np.float32),
        "shape_offsets": np.asarray(offs, dtype=np.int64),
        "length": np.asarray(lens, dtype=np.float32),
        "width": np.full(n, 0.5, dtype=np.float32),
        "stroke_rgb": np.zeros((n, 3), dtype=np.float32),
        "op_counts": np.zeros((n, 4), dtype=np.int32),
    }


def test_probe_ignores_thin_insulation_slivers_on_normal_sheet() -> None:
    # 12 normal ducts (12 x 40 pt) accompanied by 48 thin flange/insulation slivers (0.8 x 12 pt)
    # Raw median width would be 0.8 pt, but area-weighted median width is 12 pt -> must NOT trigger.
    boxes = []
    for i in range(12):
        x0 = 100.0 + (i % 4) * 55.0
        y0 = 100.0 + (i // 4) * 45.0
        boxes.append((x0, y0, x0 + 40.0, y0 + 12.0))
        for k in range(4):
            boxes.append((x0 + k * 2.0, y0 + 14.0, x0 + k * 2.0 + 0.8, y0 + 26.0))
    arrays = _closed_box_arrays(boxes)
    prob = np.full(len(arrays["length"]), 0.9, dtype=np.float32)
    should_run, aw_med, scale, _ = probe_scale_trigger(arrays, prob)
    assert not should_run
    assert aw_med == pytest.approx(12.0, abs=0.5)
    assert scale == 1.0


def test_probe_triggers_on_1_to_1000_small_scale_ducts() -> None:
    # 30 tiny 1:1000 ducts (2.1 x 18.0 pt) separated cleanly inside one 360x360 patch -> aw_med=2.1 < 2.5 -> must trigger.
    boxes = [
        (200.0 + (i % 6) * 40.0, 200.0 + (i // 6) * 30.0, 200.0 + (i % 6) * 40.0 + 18.0, 200.0 + (i // 6) * 30.0 + 2.1)
        for i in range(30)
    ]
    arrays = _closed_box_arrays(boxes)
    prob = np.full(len(arrays["length"]), 0.9, dtype=np.float32)
    should_run, aw_med, scale, _ = probe_scale_trigger(arrays, prob)
    assert should_run
    assert aw_med == pytest.approx(2.1, abs=0.25)
    assert 2.5 <= scale <= 3.3


def test_side_worker_pool_runs_parallel_and_preserves_order() -> None:
    from openstroke.engine.side_worker import SideWorkerPool

    pool = SideWorkerPool(max_workers=2)
    try:
        items = [(([i, i + 1],), {}) for i in range(4)]
        out = pool.map_jobs("builtins:sum", items, fallback=sum)
        assert out == [1, 3, 5, 7]
    finally:
        pool.close()
