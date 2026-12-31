"""Auto-scale tiled inference for ultra-dense / small-scale CAD sheets (e.g. 1:500–1:1000).

Normal CAD drawings (1:50–1:250) have median duct widths around 5–15 pt and run
unchanged through the standard single-pass pipeline with zero overhead.

Extreme overview sheets (e.g. a 24-zone basement key plan crammed onto one A0
sheet at ~1:1000) have ducts only 0.9–2.5 pt wide. At that scale:
  1. ImageBranch renders at 1 px/pt, leaving ducts sub-pixel at stride-2/4.
  2. Fixed-pt geometric tolerances in face proposal (GAP=0.6, SNAP=1.0,
     MIN_AREA=1.0, SLIVER_W=2.0) merge opposite walls and drop small fittings.
  3. Dense multi-zone pages exceed a single 65,536-token window and thousands
     of candidate faces.

When Pass 1 detects an ultra-small-scale sheet (median object short side below
threshold), this module scales coordinates into the model's trained ~1:150
operating range, splits the active drawing region into overlapping tiles that
each fit inside one window and full CNN resolution, runs the exact same model
on each tile, maps predictions back to original page coordinates and canonical
stroke indices, and deduplicates overlap seams cleanly.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import log
from .geometry import slice_e0_arrays

AUTO_SCALE_ENV = "OPENSTROKE_AUTO_SCALE"

#: Target median duct width (pt) after scaling (sweet spot of 1:100–1:200 training sheets).
TARGET_DUCT_W = 8.5
MIN_SCALE = 2.5
MAX_SCALE = 5.0

#: Trigger thresholds on Pass-1 predicted objects.
SMALL_SCALE_MED_W = 2.5          # always trigger below 2.5 pt (~1:600+)
DENSE_SMALL_SCALE_MED_W = 3.5    # trigger below 3.5 pt when sheet also has dense HVAC candidates
DENSE_MIN_PROPOSALS = 1500
MIN_TRIGGER_OBJECTS = 15

#: Tile geometry & deduplication defaults.
MAX_TILE_SHAPES = 55_000
SEAM_MARGIN_PT = 3.0
DEDUP_IOU_THR = 0.45
DEDUP_IOMIN_THR = 0.72


def auto_scale_enabled(flag: bool | None = None) -> bool:
    """Whether auto-scale tiled inference is active (default True; disable via OPENSTROKE_AUTO_SCALE=0)."""
    if flag is not None:
        return bool(flag)
    raw = str(os.environ.get(AUTO_SCALE_ENV, "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _mrr_short_sides(objects: list[dict[str, Any]]) -> np.ndarray:
    """Minor-axis width (pt) of each object's minimum rotated rectangle."""
    widths: list[float] = []
    for o in objects:
        v = o.get("vertices")
        if not v or len(v) < 3:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            continue
        pg = Polygon(arr)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda g: g.area)
        if pg.geom_type != "Polygon" or pg.area <= 1e-6:
            continue
        mrr = pg.minimum_rotated_rectangle
        if mrr.geom_type != "Polygon":
            continue
        c = np.asarray(mrr.exterior.coords, dtype=np.float64)[:-1]
        if len(c) != 4:
            continue
        e0 = float(np.hypot(c[1, 0] - c[0, 0], c[1, 1] - c[0, 1]))
        e1 = float(np.hypot(c[2, 0] - c[1, 0], c[2, 1] - c[1, 1]))
        w = min(e0, e1)
        if w > 0:
            widths.append(w)
    return np.asarray(widths, dtype=np.float64)


def measure_scale_trigger(
    objects: list[dict[str, Any]],
    n_shapes: int,
    n_proposals: int,
) -> tuple[bool, float, float]:
    """Decide whether a page needs auto-scale tiled inference -> ``(should_run, med_w, scale)``."""
    ws = _mrr_short_sides(objects)
    if len(ws) < MIN_TRIGGER_OBJECTS:
        return False, 0.0, 1.0
    med_w = float(np.median(ws))
    should_run = (
        med_w < SMALL_SCALE_MED_W
        or (med_w < DENSE_SMALL_SCALE_MED_W and n_proposals >= DENSE_MIN_PROPOSALS)
    )
    if not should_run:
        return False, med_w, 1.0
    scale = float(np.clip(TARGET_DUCT_W / max(med_w, 0.5), MIN_SCALE, MAX_SCALE))
    return True, med_w, scale


def _shape_bboxes(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-shape bounding boxes ``(x0, y0, x1, y1, has_geom)`` from E0 ``arrays``."""
    off = np.asarray(arrays["shape_offsets"], dtype=np.int64)
    n = len(off) - 1
    x0 = np.full(n, np.inf, dtype=np.float64)
    y0 = np.full(n, np.inf, dtype=np.float64)
    x1 = np.full(n, -np.inf, dtype=np.float64)
    y1 = np.full(n, -np.inf, dtype=np.float64)
    if n == 0:
        return x0, y0, x1, y1, np.zeros(0, dtype=bool)
    nseg = np.diff(off)
    has = nseg > 0
    if not has.any():
        return x0, y0, x1, y1, has
    seg = np.asarray(arrays["segments"], dtype=np.float64)
    sx0 = np.minimum(seg[:, 0], seg[:, 2])
    sy0 = np.minimum(seg[:, 1], seg[:, 3])
    sx1 = np.maximum(seg[:, 0], seg[:, 2])
    sy1 = np.maximum(seg[:, 1], seg[:, 3])
    valid_ids = np.flatnonzero(has)
    starts = off[valid_ids]
    x0[valid_ids] = np.minimum.reduceat(sx0, starts)
    y0[valid_ids] = np.minimum.reduceat(sy0, starts)
    x1[valid_ids] = np.maximum.reduceat(sx1, starts)
    y1[valid_ids] = np.maximum.reduceat(sy1, starts)
    return x0, y0, x1, y1, has


def _active_bbox(
    sx0: np.ndarray,
    sy0: np.ndarray,
    sx1: np.ndarray,
    sy1: np.ndarray,
    has: np.ndarray,
    prob: np.ndarray,
    objects: list[dict[str, Any]],
    med_w: float,
) -> tuple[float, float, float, float]:
    """Tight bounding box around Pass-1 foreground (objects + p >= 0.15 shapes), padded for context."""
    xs: list[float] = []
    ys: list[float] = []
    for o in objects:
        v = o.get("vertices")
        if v:
            arr = np.asarray(v, dtype=np.float64)
            xs.extend([float(arr[:, 0].min()), float(arr[:, 0].max())])
            ys.extend([float(arr[:, 1].min()), float(arr[:, 1].max())])
    fg = has & (np.asarray(prob, dtype=np.float64) >= 0.15)
    if fg.any():
        xs.extend([float(sx0[fg].min()), float(sx1[fg].max())])
        ys.extend([float(sy0[fg].min()), float(sy1[fg].max())])
    if not xs:
        xs = [float(sx0[has].min()), float(sx1[has].max())]
        ys = [float(sy0[has].min()), float(sy1[has].max())]
    pad = max(35.0, 18.0 * med_w)
    gx0, gy0 = float(sx0[has].min()), float(sy0[has].min())
    gx1, gy1 = float(sx1[has].max()), float(sy1[has].max())
    return (
        max(gx0, min(xs) - pad),
        max(gy0, min(ys) - pad),
        min(gx1, max(xs) + pad),
        min(gy1, max(ys) + pad),
    )


def _axis_intervals(lo: float, hi: float, n: int, overlap: float) -> list[tuple[float, float, float, float]]:
    """Split ``[lo, hi]`` into ``n`` equal-sized overlapping intervals -> ``[(t0, t1, core0, core1), ...]``."""
    span = max(hi - lo, 1e-3)
    if n <= 1:
        return [(lo, hi, lo, hi)]
    eff_ov = min(overlap, 0.45 * span / max(n - 1, 1))
    tile_w = (span + (n - 1) * eff_ov) / n
    step = tile_w - eff_ov
    out: list[tuple[float, float, float, float]] = []
    for i in range(n):
        t0 = lo + i * step
        t1 = hi if i == n - 1 else min(hi, t0 + tile_w)
        c0 = lo if i == 0 else lo + i * step + 0.5 * eff_ov
        c1 = hi if i == n - 1 else lo + (i + 1) * step + 0.5 * eff_ov
        out.append((t0, t1, c0, c1))
    return out


def plan_tiles(
    arrays: dict[str, np.ndarray],
    prob: np.ndarray,
    objects: list[dict[str, Any]],
    scale: float,
    med_w: float,
    *,
    max_tile_px: float = 2048.0,
    max_tile_shapes: int = MAX_TILE_SHAPES,
) -> list[dict[str, Any]]:
    """Build an aspect-aware overlapping tile grid covering the active drawing area."""
    sx0, sy0, sx1, sy1, has = _shape_bboxes(arrays)
    if not has.any():
        return []
    ax0, ay0, ax1, ay1 = _active_bbox(sx0, sy0, sx1, sy1, has, prob, objects, med_w)
    aw, ah = max(ax1 - ax0, 1.0), max(ay1 - ay0, 1.0)

    overlap = float(np.clip(max(90.0, 45.0 * med_w), 70.0, 150.0))
    soft_span = (max_tile_px * 1.12) / scale
    target_span = (max_tile_px * 0.95) / scale

    def _n_tiles(span: float) -> int:
        if span <= soft_span:
            return 1
        step = max(target_span - overlap, 80.0)
        return max(2, int(math.ceil((span - overlap) / step)))

    nx, ny = _n_tiles(aw), _n_tiles(ah)

    def _build(nx_c: int, ny_c: int) -> list[dict[str, Any]]:
        xs_int = _axis_intervals(ax0, ax1, nx_c, overlap)
        ys_int = _axis_intervals(ay0, ay1, ny_c, overlap)
        tiles: list[dict[str, Any]] = []
        for iy, (ty0, ty1, cy0, cy1) in enumerate(ys_int):
            for ix, (tx0, tx1, cx0, cx1) in enumerate(xs_int):
                in_tile = has & (sx1 >= tx0) & (sx0 <= tx1) & (sy1 >= ty0) & (sy0 <= ty1)
                idx = np.flatnonzero(in_tile)
                if len(idx) == 0:
                    continue
                tiles.append({
                    "ix": ix,
                    "iy": iy,
                    "box": (tx0, ty0, tx1, ty1),
                    "core": (cx0, cy0, cx1, cy1),
                    "inner_edges": (ix > 0, iy > 0, ix < nx_c - 1, iy < ny_c - 1),
                    "shape_idx": idx,
                })
        return tiles

    tiles = _build(nx, ny)
    # Subdivide further if any tile exceeds the single-window token budget
    for _ in range(4):
        if not tiles or max(len(t["shape_idx"]) for t in tiles) <= max_tile_shapes:
            break
        if aw / nx >= ah / ny:
            nx += 1
        else:
            ny += 1
        tiles = _build(nx, ny)

    return tiles


def scale_tile_arrays(
    arrays: dict[str, np.ndarray],
    shape_idx: np.ndarray,
    origin_xy: tuple[float, float],
    scale: float,
) -> dict[str, np.ndarray]:
    """Slice ``arrays`` to ``shape_idx``, shift by ``-origin_xy``, and scale coordinates by ``scale``."""
    sub = slice_e0_arrays(arrays, shape_idx)
    out = dict(sub)
    seg = np.asarray(sub["segments"], dtype=np.float32).copy()
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    if len(seg):
        seg[:, 0] = (seg[:, 0] - ox) * scale
        seg[:, 2] = (seg[:, 2] - ox) * scale
        seg[:, 1] = (seg[:, 1] - oy) * scale
        seg[:, 3] = (seg[:, 3] - oy) * scale
    out["segments"] = seg
    if "length" in sub:
        out["length"] = (np.asarray(sub["length"], dtype=np.float32) * float(scale)).astype(np.float32)
    return out


def _remap_tile_object(
    obj: dict[str, Any],
    origin_xy: tuple[float, float],
    scale: float,
    shape_idx: np.ndarray,
) -> dict[str, Any]:
    """Transform a tile-local object back into full-page coordinates and full-page shape indices."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    inv_s = 1.0 / float(scale)
    out = dict(obj)
    verts = obj.get("vertices") or []
    out["vertices"] = [
        [round(float(p[0]) * inv_s + ox, 2), round(float(p[1]) * inv_s + oy, 2)]
        for p in verts
    ]
    n_local = len(shape_idx)
    for sk in ("strokes", "shared_strokes", "borrowed_strokes", "rescued_strokes"):
        vals = obj.get(sk)
        if vals:
            out[sk] = [int(shape_idx[int(s)]) for s in vals if 0 <= int(s) < n_local]
    return out


def _touches_inner_seam(
    bounds: tuple[float, float, float, float],
    tile_box: tuple[float, float, float, float],
    inner_edges: tuple[bool, bool, bool, bool],
    margin: float,
) -> bool:
    bx0, by0, bx1, by1 = bounds
    tx0, ty0, tx1, ty1 = tile_box
    l_in, t_in, r_in, b_in = inner_edges
    if l_in and bx0 <= tx0 + margin:
        return True
    if r_in and bx1 >= tx1 - margin:
        return True
    if t_in and by0 <= ty0 + margin:
        return True
    if b_in and by1 >= ty1 - margin:
        return True
    return False


def merge_tiled_objects(
    tile_outputs: list[tuple[list[dict[str, Any]], dict[str, Any], float]],
    *,
    seam_margin: float = SEAM_MARGIN_PT,
    iou_thr: float = DEDUP_IOU_THR,
    iomin_thr: float = DEDUP_IOMIN_THR,
) -> list[dict[str, Any]]:
    """Merge objects across overlapping tiles, preferring intact interior objects over seam fragments."""
    records: list[tuple[int, bool, float, float, Polygon, dict[str, Any]]] = []
    for tile_id, (objs, tile, scale) in enumerate(tile_outputs):
        tx0, ty0, tx1, ty1 = tile["box"]
        inner_edges = tile["inner_edges"]
        shape_idx = tile["shape_idx"]
        for raw_o in objs:
            mapped = _remap_tile_object(raw_o, (tx0, ty0), scale, shape_idx)
            verts = mapped.get("vertices") or []
            if len(verts) < 3:
                continue
            pg = Polygon(verts)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.geom_type == "MultiPolygon":
                pg = max(pg.geoms, key=lambda g: g.area)
            if pg.geom_type != "Polygon" or pg.area <= 1e-4:
                continue
            seam = _touches_inner_seam(pg.bounds, (tx0, ty0, tx1, ty1), inner_edges, seam_margin)
            score = float(mapped.get("score") or 0.0)
            p_cls = float(mapped.get("p_cls") or 0.5)
            conf = score * max(p_cls, 0.35)
            records.append((tile_id, seam, conf, float(pg.area), pg, mapped))

    if not records:
        return []

    # Non-seam objects first; then higher confidence; then larger area (complete duct beats partial cut).
    order = sorted(
        range(len(records)),
        key=lambda k: (not records[k][1], records[k][2], records[k][3]),
        reverse=True,
    )

    kept_polys: list[Polygon] = []
    kept_tiles: list[int] = []
    kept_areas: list[float] = []
    kept_objs: list[dict[str, Any]] = []
    tree = None

    for idx in order:
        tid, seam, _conf, area, pg, obj = records[idx]
        suppressed = False
        if kept_polys:
            if tree is None:
                tree = shapely.STRtree(kept_polys)
            for ki in tree.query(pg, predicate="intersects"):
                j = int(ki)
                # Never suppress objects that coexisted inside the same tile (preserves intentional crossing/nested ducts).
                if kept_tiles[j] == tid:
                    continue
                inter = float(pg.intersection(kept_polys[j]).area)
                if inter <= 1e-6:
                    continue
                union = area + kept_areas[j] - inter
                iou = inter / max(union, 1e-9)
                iomin = inter / max(min(area, kept_areas[j]), 1e-9)
                if iou >= iou_thr or (iomin >= iomin_thr and (seam or area <= kept_areas[j] * 1.15)):
                    suppressed = True
                    break
        if not suppressed:
            kept_polys.append(pg)
            kept_tiles.append(tid)
            kept_areas.append(area)
            kept_objs.append(obj)
            # Rebuild STRtree periodically to keep lookups O(log N)
            if len(kept_polys) <= 64 or len(kept_polys) % 64 == 0:
                tree = None

    return kept_objs


def run_tiled_poly_v69(
    predictor: Any,
    arrays_in: dict[str, np.ndarray],
    pass1_prob: np.ndarray,
    pass1_v68_res: dict[str, Any],
    *,
    eff_mode: str,
    graph: bool | str,
    eff_batch: int,
    eff_tta: int,
    prop_thr: float | None,
    dedup_keep: np.ndarray | None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]] | None:
    """Run auto-scale tiled inference for an ultra-small-scale page.

    Returns ``(merged_prob, merged_objects, meta)`` or ``None`` if the page does not trigger.
    """
    import torch

    from .data import page_from_arrays
    from .engine.trainer import poly_page_inputs, predict_page, run_poly_inputs
    from .relabel import page_segments_of
    from .ribbon import enabled as _ribbon_enabled

    pass1_objs = pass1_v68_res.get("objects") or []
    n_props = len(pass1_v68_res.get("polys") or [])
    n_eff = len(pass1_prob)
    should_run, med_w, scale = measure_scale_trigger(pass1_objs, n_eff, n_props)
    if not should_run:
        return None

    img_max_px = float(predictor.config.get("img_max_px") or 2048)
    tiles = plan_tiles(
        arrays_in,
        pass1_prob,
        pass1_objs,
        scale,
        med_w,
        max_tile_px=img_max_px,
    )
    if not tiles:
        return None

    log.info(
        f"auto-scale tiled inference: med_duct_w={med_w:.2f}pt -> scale={scale:.2f}x, "
        f"{len(tiles)} tile(s) (pass1={len(pass1_objs)} objects)"
    )

    sx0, sy0, sx1, sy1, _ = _shape_bboxes(arrays_in)
    scx = 0.5 * (sx0 + sx1)
    scy = 0.5 * (sy0 + sy1)

    merged_prob = np.asarray(pass1_prob, dtype=np.float32).copy()
    core_prob = np.full(n_eff, -1.0, dtype=np.float32)
    tile_outputs: list[tuple[list[dict[str, Any]], dict[str, Any], float]] = []

    has_cls = (
        getattr(predictor.model, "obj_mlp", None) is not None
        or (
            getattr(predictor.model, "obj_refiner_v67", None) is not None
            and int(getattr(predictor.model, "obj_classes", 0)) >= 2
        )
    )
    has_edge = any(
        getattr(predictor.model, attr, None) is not None
        for attr in (
            "edge_mlp",
            "obj_refiner_v61",
            "obj_refiner_v62",
            "obj_refiner_v63",
            "obj_refiner_v64",
            "obj_refiner_v65",
            "obj_refiner_v66",
            "obj_refiner_v67",
        )
    )

    for tile in tiles:
        shape_idx = tile["shape_idx"]
        tx0, ty0, _, _ = tile["box"]
        cx0, cy0, cx1, cy1 = tile["core"]
        sub_arrays = scale_tile_arrays(arrays_in, shape_idx, (tx0, ty0), scale)
        n_sub = len(shape_idx)

        with _ribbon_enabled(bool(getattr(predictor, "ribbon_canon", True))):
            sub_page = page_from_arrays(
                sub_arrays,
                "tile",
                mode=eff_mode,
                graph=graph,
                no_layers=bool(predictor.config.get("no_layers")),
            )
        if not len(sub_page):
            continue

        outs: dict[str, Any] = {}

        def _run_tile(batch_size: int):
            outs.update(
                pc=[] if has_cls else None,
                e=[] if has_edge else None,
                h=[],
            )
            return predict_page(
                predictor.model,
                sub_page,
                predictor.window,
                predictor.device,
                batch=batch_size,
                tta=eff_tta,
                amp_dtype=predictor.amp_dtype,
                obj_out=outs["pc"],
                edge_out=outs["e"],
                h_out=outs["h"],
            )

        p_tile_valid = predictor._run_guarded(_run_tile, eff_batch)
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)

        p_sub = np.zeros(n_sub, dtype=np.float32)
        p_sub[sub_page.index] = p_tile_valid

        segs_sub = page_segments_of(sub_arrays)
        cur_sub = (
            (sub_arrays["op_counts"][:, 1] > 0)
            if "op_counts" in sub_arrays
            else np.zeros(n_sub, dtype=bool)
        )
        t_inputs = poly_page_inputs(
            predictor.model,
            sub_page,
            p_sub[sub_page.index],
            outs["pc"][0] if outs["pc"] else None,
            outs["h"][0] if outs["h"] else None,
            outs["e"][0] if outs["e"] else None,
            predictor.device,
            segs=segs_sub,
            curved=cur_sub,
            n_shapes=n_sub,
            attrs=sub_arrays,
        )
        t_res = run_poly_inputs(predictor.model, t_inputs, prop_thr=prop_thr)
        tile_outputs.append((t_res.get("objects") or [], tile, scale))

        # Assign stroke probability from the tile whose interior core owns the shape
        in_core = (
            (scx[shape_idx] >= cx0)
            & (scx[shape_idx] <= cx1)
            & (scy[shape_idx] >= cy0)
            & (scy[shape_idx] <= cy1)
        )
        if in_core.any():
            core_ids = shape_idx[in_core]
            core_prob[core_ids] = np.maximum(core_prob[core_ids], p_sub[in_core])
        merged_prob[shape_idx] = np.maximum(merged_prob[shape_idx], p_sub)

    has_core = core_prob >= 0.0
    merged_prob[has_core] = core_prob[has_core]

    merged_objs = merge_tiled_objects(tile_outputs)

    # Map deduplicated stroke indices back to full canonical indices (matching build_objects)
    if dedup_keep is not None:
        dk = dedup_keep
        for o in merged_objs:
            for sk in ("strokes", "shared_strokes", "borrowed_strokes", "rescued_strokes"):
                if o.get(sk):
                    o[sk] = [int(dk[s]) for s in o[sk] if 0 <= int(s) < len(dk)]

    meta = {
        "med_duct_w": round(med_w, 3),
        "scale": round(scale, 3),
        "tiles": len(tiles),
        "pass1_objects": len(pass1_objs),
        "tiled_objects": len(merged_objs),
    }
    return merged_prob, merged_objs, meta
