"""Universal Shared-Boundary Closed-Polygon B-Rep Proposer, Multimodal Feature Builder & Decoder
for OpenStroke68-Poly (F365 / H206).

Pure geometry (NumPy / SciPy / Shapely, torch-free, 0 HGB classifiers, 0 hardcoded discipline classes):

  1. ``propose_closed_polygons`` builds closed 2D CAD polygons from foreground strokes & model same-object
     links:
       - Branch A (Shared-Boundary Non-Planar Cycles): ``hvac_faces.priority_candidates`` +
         ``_split_tangent_seams`` + miter diagonal merge + thin end-flange bridge. Every shared flange
         stroke automatically closes BOTH adjacent objects, continuous outer walls split cleanly at
         exact T-junctions, and 3D crossing ducts stay intact without shattering.
       - Branch B (Un-Flanged Open-End & Facing-Corridor Closure): ``propose_open_end_candidates`` +
         uncovered foreground cluster closure via ``hvac_e2e_poly.build_object_polygon`` so un-flanged
         US Revit ducts & concentric curved elbows enter the exact same unified neural polygon head.
  2. ``build_poly_brep_graph`` extracts strictly ``D_4``-invariant 28D polygon geometry, oriented
     ``5x5`` MRR RoI coordinates (for differentiable GPU pooling from ``hi_map /2`` & ``fpn /4``),
     multi-membership sparse boundary & interior stroke incidence (a shared flange stroke connects
     to BOTH adjacent polygons), polygon adjacency graph ``E_adj`` (12D), and canonical polygon
     overlap graph ``E_ov`` (8D symmetric + 6D antisymmetric = 14D).
  3. ``decode_v68_objects`` converts the neural ``PolyBRepHeadV68`` outputs ``(cls_probs, iou_pred,
     ov_probs)`` directly into clean, closed, overlap-resolved multi-class 2D objects (``0`` HGB),
     plus optional lightweight pure-geometry suffixes (``vuông tròn``, ``Elbow 45/90``, ``Miệng gió``).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon

from . import hvac_faces as hf
from .geometry import PageSegments
from .hvac_e2e_poly import _estimate_elbow_angle_deg, _verts2, build_object_polygon
from .hvac_micro import (
    _apply_f261_bridges,
    _grid_filter_segs_idx,
    _internal_crease_v_vs_x,
    bridge_thin_end_flanges,
    merge_diagonal_miter_candidates,
    propose_open_end_candidates,
)

POLY_GEO_DIM = 28
POLY_ADJ_DIM = 12
POLY_OV_SYM_DIM = 8
POLY_OV_ANTI_DIM = 6
POLY_OV_DIM = POLY_OV_SYM_DIM + POLY_OV_ANTI_DIM   # 14
POLY_ROI_N = 25                                     # 5x5 oriented MRR grid


# ---------------------------------------------------------------------------
# 1. Dynamic GT Closed-Polygon Loader (0 hardcoded classes)
# ---------------------------------------------------------------------------


def map_gt_poly_name(raw_name: str, obj_class_names: list[str] | tuple[str, ...]) -> tuple[int, bool]:
    """Dynamically map a GT object ``shape_name`` to ``(class_id in 1..K-1, is_any_reducer)``.

    Uses ``obj_class_names`` from ``manifest.json`` (``0 = other``):
      1. Exact case-insensitive match.
      2. Longest word-boundary base-name prefix match (e.g. ``Elbow 90 -> Elbow``,
         ``Concentric Reducer vuông tròn -> Concentric Reducer``, ``Chân rẽ vuông tròn -> Chân rẽ``).
      3. Bare ``Reducer vuông tròn`` disambiguates to Concentric/Eccentric Reducer when present in
         ``obj_class_names`` and flags ``is_any_reducer=True`` for fair evaluation parity.
    """
    s = str(raw_name or "").strip()
    if not s or not obj_class_names or len(obj_class_names) < 2:
        return 0, False
    sl = s.lower()
    low_map: dict[str, int] = {}
    for i, n in enumerate(obj_class_names):
        if i > 0:
            nl = str(n).strip().lower()
            low_map[nl] = i
            if sl == nl:
                return i, False

    best_i, best_len = 0, 0
    for nl, i in low_map.items():
        if sl.startswith(nl) and (len(sl) == len(nl) or sl[len(nl)] in (" ", "-", "_", "/")):
            if len(nl) > best_len:
                best_i, best_len = i, len(nl)
    if best_i > 0:
        return best_i, False

    if "reducer" in sl and "concentric reducer" in low_map:
        if "eccentric" in sl and "eccentric reducer" in low_map:
            return low_map["eccentric reducer"], False
        return low_map["concentric reducer"], True
    return 0, False


def load_gt_polygons(
    gt_path: str | Path,
    obj_class_names: list[str] | tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Load verified closed GT polygons from ``gt/<stem>.json`` into compact CSR arrays."""
    p = Path(gt_path)
    if not p.is_file():
        return {
            "gt_poly_xy": np.zeros((0, 2), dtype=np.float32),
            "gt_poly_off": np.zeros(1, dtype=np.int32),
            "gt_poly_cls": np.zeros(0, dtype=np.int16),
            "gt_poly_any_red": np.zeros(0, dtype=np.uint8),
        }
    raw = json.loads(p.read_text(encoding="utf-8"))
    xy_list: list[np.ndarray] = []
    offs = [0]
    cls_list: list[int] = []
    any_list: list[int] = []
    for o in raw:
        c, is_any = map_gt_poly_name(o.get("shape_name") or "", obj_class_names)
        if c <= 0:
            continue
        v = o.get("vertices") or []
        if len(v) < 3:
            continue
        arr = np.asarray(v, dtype=np.float32).reshape(-1, 2)
        if len(arr) >= 3 and np.isfinite(arr).all():
            xy_list.append(arr)
            offs.append(offs[-1] + len(arr))
            cls_list.append(int(c))
            any_list.append(1 if is_any else 0)
    return {
        "gt_poly_xy": np.concatenate(xy_list, axis=0) if xy_list else np.zeros((0, 2), dtype=np.float32),
        "gt_poly_off": np.asarray(offs, dtype=np.int32),
        "gt_poly_cls": np.asarray(cls_list, dtype=np.int16),
        "gt_poly_any_red": np.asarray(any_list, dtype=np.uint8),
    }


def csr_to_polygons(gt_poly_xy: np.ndarray, gt_poly_off: np.ndarray) -> list[Polygon | None]:
    """Convert CSR ``(gt_poly_xy, gt_poly_off)`` back to clean valid Shapely ``Polygon`` objects."""
    xy = np.asarray(gt_poly_xy, dtype=np.float64)
    off = np.asarray(gt_poly_off, dtype=np.int64)
    out: list[Polygon | None] = []
    for i in range(max(0, len(off) - 1)):
        a, b = int(off[i]), int(off[i + 1])
        if b - a < 3:
            out.append(None)
            continue
        pg = Polygon(xy[a:b])
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda q: q.area)
        out.append(pg if (pg.geom_type == "Polygon" and pg.area > 1e-4) else None)
    return out


# ---------------------------------------------------------------------------
# 2. Universal Shared-Boundary + Un-Flanged Closed-Polygon Proposer
# ---------------------------------------------------------------------------


def _subset_page_segments(segs: PageSegments, keep_shapes: np.ndarray) -> tuple[PageSegments, np.ndarray]:
    """Fast CSR slice of ``PageSegments`` to ``keep_shapes`` (sorted unique int64 indices).

    Returns ``(sub_segs, sub_to_orig)`` where ``sub_segs`` is 10x smaller for ``priority_candidates``.
    """
    keep_shapes = np.asarray(keep_shapes, dtype=np.int64)
    n_k = len(keep_shapes)
    if n_k == 0:
        return PageSegments(np.zeros((0, 4), np.float64), np.zeros(0, np.int64), np.zeros(1, np.int64)), keep_shapes
    off = segs.shape_offsets
    nseg = off[keep_shapes + 1] - off[keep_shapes]
    sub_off = np.empty(n_k + 1, dtype=np.int64)
    sub_off[0] = 0
    np.cumsum(nseg, out=sub_off[1:])
    tot = int(sub_off[-1])
    if tot == 0:
        return PageSegments(np.zeros((0, 4), np.float64), np.zeros(0, np.int64), sub_off), keep_shapes
    starts = off[keep_shapes]
    seg_idx = np.repeat(starts - sub_off[:-1], nseg) + np.arange(tot, dtype=np.int64)
    sub_seg = segs.seg[seg_idx]
    sub_own = np.repeat(np.arange(n_k, dtype=np.int64), nseg)
    return PageSegments(sub_seg, sub_own, sub_off), keep_shapes


def _dedup_polygons(
    polys: list[Polygon],
    is_open: list[bool],
    iou_thr: float = 0.90,
    min_area: float = 1.5,
) -> tuple[list[Polygon], np.ndarray]:
    """Deduplicate near-identical polygons (keeping planar closed faces before open-corridor fallbacks)."""
    if len(polys) <= 1:
        return list(polys), np.asarray(is_open, dtype=bool)
    kept_p: list[Polygon] = []
    kept_o: list[bool] = []
    kept_a: list[float] = []
    tr = None
    for p, op in zip(polys, is_open):
        if p is None or p.is_empty:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda q: q.area)
        if p.geom_type != "Polygon" or p.area < min_area:
            continue
        pa = float(p.area)
        dup = False
        if kept_p:
            if tr is None:
                tr = shapely.STRtree(kept_p)
            for idx in tr.query(p, predicate="intersects"):
                j = int(idx)
                ia = float(p.intersection(kept_p[j]).area)
                u = ia / max(pa + kept_a[j] - ia, 1e-9)
                if u >= iou_thr:
                    dup = True
                    break
        if not dup:
            kept_p.append(p)
            kept_o.append(bool(op))
            kept_a.append(pa)
            tr = None if (len(kept_p) <= 64 or len(kept_p) % 32 == 0) else tr
    return kept_p, np.asarray(kept_o, dtype=bool)


def propose_closed_polygons(
    segs: PageSegments,
    prob: np.ndarray,
    curved: np.ndarray | None = None,
    *,
    thr: float = 0.25,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    edges_are_probs: bool = False,
    length: np.ndarray | None = None,
    allow_open_corridors: bool = True,
    use_f261: bool = True,
    max_polys: int = 640,
    timing_out: list[dict[str, Any]] | None = None,
) -> tuple[list[Polygon], np.ndarray]:
    """Propose closed 2D CAD polygons (shared-flange planar cycles + un-flanged open corridors).

    Pure geometry (0 HGB, 0 class names). Every shared flange stroke automatically closes BOTH
    adjacent polygons, continuous outer walls node cleanly at T-junctions, 3D X-crossings stay
    intact, and un-flanged 2-wall Revit ducts/elbows close via open-end & facing-link corridors.
    """
    t0 = time.perf_counter()
    p_arr = np.asarray(prob, dtype=np.float64)
    n = len(p_arr)
    if n == 0 or not (p_arr >= float(thr)).any():
        return [], np.zeros(0, dtype=bool)
    cur = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(n, dtype=bool)
    L = np.asarray(length, dtype=np.float64) if length is not None else segs.shape_length().astype(np.float64)

    if use_f261:
        picked = _apply_f261_bridges(segs, p_arr, L, float(thr))
    else:
        picked = p_arr >= float(thr)

    pk_idx = np.flatnonzero(picked)
    if len(pk_idx) == 0:
        return [], np.zeros(0, dtype=bool)

    # Slice PageSegments to active strokes for fast cycle extraction (100% identical geometry!)
    sub_segs, _ = _subset_page_segments(segs, pk_idx)
    sub_pk = np.ones(len(pk_idx), dtype=bool)
    sub_cur = cur[pk_idx]

    faces, src, inner, _ = hf.priority_candidates(sub_segs, sub_pk, curved=sub_cur, return_t1_parents=True)
    faces, src, inner = hf._split_tangent_seams(faces, src, inner, sub_segs, sub_pk, sub_cur)
    if len(faces) >= 2:
        faces, _ = merge_diagonal_miter_candidates(faces)
        faces, _ = bridge_thin_end_flanges(faces, sub_segs, sub_pk, return_ext_seam=False)

    polys: list[Polygon] = [f for f in faces if f is not None and f.is_valid and f.area >= 1.5]
    is_open: list[bool] = [False] * len(polys)

    if timing_out is not None:
        timing_out.append({
            "stage": "Dựng vòng kín chia sẻ bích (B-Rep cycles)",
            "kind": "logic",
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"{len(polys)} mặt kín",
        })

    if allow_open_corridors:
        t1 = time.perf_counter()
        n_open_add = 0
        # 1. Pure-geometry open-end candidates on strokes not yet closed by a planar face
        try:
            p90s = 15.0
            if polys:
                mrr_ex = hf._bulk_ring_coords(shapely.minimum_rotated_rectangle(np.asarray(polys, dtype=object)))
                ss_list = [
                    min(float(np.hypot(*(rr[1] - rr[0]))), float(np.hypot(*(rr[2] - rr[1]))))
                    for rr in mrr_ex
                    if len(rr) >= 4
                ]
                if ss_list:
                    p90s = float(np.percentile(ss_list, 90))
            m6_res = propose_open_end_candidates(sub_segs, sub_pk, sub_cur, polys, page_p90_short=p90s)
            m6_polys = m6_res[0] if isinstance(m6_res, tuple) else m6_res
            for item in m6_polys:
                if isinstance(item, dict):
                    p_m = item.get("poly")
                elif isinstance(item, tuple):
                    p_m = item[0]
                else:
                    p_m = item
                if isinstance(p_m, Polygon) and p_m.is_valid and p_m.area >= 1.5:
                    polys.append(p_m)
                    is_open.append(True)
                    n_open_add += 1
        except Exception:
            pass

        # 2. Un-flanged facing-link corridors (US Revit 2-wall ducts & concentric elbows from g67 links)
        if edges is not None and len(edges[0]):
            from .stroke_groups import stroke_instances

            ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
            ez = np.asarray(edges[1], dtype=np.float64)
            if edges_are_probs:
                pc = np.clip(ez, 1e-6, 1.0 - 1e-6)
                ez = np.log(pc / (1.0 - pc))
            raw_inst = stroke_instances(p_arr, max(float(thr), 0.30), ep, ez)
            vc = raw_inst >= 0
            if vc.any():
                # Build quick boundary buffer index of existing planar faces to skip already-closed clusters
                base_bufs = [p.exterior.buffer(1.6, quad_segs=2) for p, op in zip(polys, is_open) if not op] if polys else []
                ftr = shapely.STRtree(base_bufs) if base_bufs else None
                for cid in np.unique(raw_inst[vc]).tolist():
                    ms = np.flatnonzero(raw_inst == cid)
                    chunks = [
                        segs.seg[segs.shape_offsets[s]:segs.shape_offsets[s + 1]]
                        for s in ms
                        if segs.shape_offsets[s + 1] > segs.shape_offsets[s]
                    ]
                    if not chunks:
                        continue
                    c_segs = np.concatenate(chunks, axis=0).reshape(-1, 2, 2)
                    if len(c_segs) < 2:
                        continue
                    if ftr is not None:
                        ml = MultiLineString([(r[0], r[1]) for r in c_segs])
                        ml_len = max(float(ml.length), 1e-6)
                        covered = False
                        for fi in ftr.query(ml, predicate="intersects"):
                            if float(ml.intersection(base_bufs[int(fi)]).length) / ml_len >= 0.72:
                                covered = True
                                break
                        if covered:
                            continue
                    p_o = build_object_polygon(c_segs, is_curved=bool(cur[ms].any()), snap_tol=1.0, min_area=2.0)
                    if p_o is not None and p_o.is_valid and p_o.area >= 2.0:
                        polys.append(p_o)
                        is_open.append(True)
                        n_open_add += 1

        if timing_out is not None and n_open_add > 0:
            timing_out.append({
                "stage": "Khép ống hở / không mặt bích (Open-Corridor)",
                "kind": "logic",
                "ms": round((time.perf_counter() - t1) * 1000.0, 2),
                "detail": f"+{n_open_add} ứng viên",
            })

    polys, is_open_arr = _dedup_polygons(polys, is_open, iou_thr=0.90)

    # Cap pathological dense-grid sheets deterministically (keep planar faces + moderate areas first)
    if max_polys > 0 and len(polys) > max_polys:
        areas = np.array([float(p.area) for p in polys], dtype=np.float64)
        # Prefer planar faces over open fallbacks, and larger non-room polygons (median-centered)
        med_a = float(np.median(areas))
        rank = (~is_open_arr).astype(np.float64) * 10.0 - np.abs(np.log((areas + 1.0) / (med_a + 1.0)))
        keep = np.argsort(-rank)[:max_polys]
        keep.sort()
        polys = [polys[i] for i in keep.tolist()]
        is_open_arr = is_open_arr[keep]

    return polys, is_open_arr


# ---------------------------------------------------------------------------
# 3. D4-Invariant B-Rep Polygon Graph & Multimodal Incidence Builder
# ---------------------------------------------------------------------------


def _mrr_frame(poly: Polygon) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return ``(long_side, short_side, u_axis (2,), center (2,))`` of ``poly.minimum_rotated_rectangle``."""
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        x0, y0, x1, y1 = poly.bounds
        w, h = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=np.float64)
        return (w, h, np.array([1.0, 0.0]), c) if w >= h else (h, w, np.array([0.0, 1.0]), c)
    mc = np.asarray(mrr.exterior.coords, dtype=np.float64)[:-1]
    if len(mc) != 4:
        x0, y0, x1, y1 = poly.bounds
        w, h = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=np.float64)
        return (w, h, np.array([1.0, 0.0]), c) if w >= h else (h, w, np.array([0.0, 1.0]), c)
    e0 = mc[1] - mc[0]
    e1 = mc[2] - mc[1]
    l0 = float(np.hypot(e0[0], e0[1]))
    l1 = float(np.hypot(e1[0], e1[1]))
    c = mc.mean(axis=0)
    if l0 >= l1:
        u = e0 / max(l0, 1e-9)
        return max(l0, 1e-4), max(l1, 1e-4), u, c
    u = e1 / max(l1, 1e-9)
    return max(l1, 1e-4), max(l0, 1e-4), u, c


def _taper_and_symmetry(simp_v: np.ndarray) -> tuple[float, float, float]:
    """Compute ``(taper_ratio, par_gap_deg, taper_asymmetry)`` — all strictly ``D_4`` invariant.

    ``taper_asymmetry`` separates Concentric Reducers (0.0 = aligned midpoints) from Eccentric
    Reducers (~0.35-0.60 = shifted parallel base midpoints along base direction).
    """
    if len(simp_v) != 4:
        return 1.0, 90.0, 0.0
    ev = np.roll(simp_v, -1, axis=0) - simp_v
    el = np.hypot(ev[:, 0], ev[:, 1])
    if (el < 1e-6).any():
        return 1.0, 90.0, 0.0
    angs = np.degrees(np.arctan2(ev[:, 1], ev[:, 0])) % 180.0
    g02 = min(abs(angs[0] - angs[2]), 180.0 - abs(angs[0] - angs[2]))
    g13 = min(abs(angs[1] - angs[3]), 180.0 - abs(angs[1] - angs[3]))
    if g02 <= g13:
        i_a, i_b, gap = 0, 2, g02
    else:
        i_a, i_b, gap = 1, 3, g13
    la, lb = float(el[i_a]), float(el[i_b])
    taper = min(la, lb) / max(la, lb, 1e-6)
    # Signed lateral shift of base midpoints projected onto the parallel base unit vector -> abs() is D4 invariant!
    ma = 0.5 * (simp_v[i_a] + simp_v[(i_a + 1) % 4])
    mb = 0.5 * (simp_v[i_b] + simp_v[(i_b + 1) % 4])
    ba = ev[i_a] / max(la, 1e-9)
    lat_shift = abs(float((mb - ma) @ ba))
    asym = min(1.5, lat_shift / max(max(la, lb), 1e-6))
    return float(taper), float(gap), float(asym)


def _corner_morphology(poly: Polygon, short_side: float) -> tuple[int, int, int, float, np.ndarray]:
    """Compute ``(n_corners, n_right_corners, n_concave_corners, bevel45_frac, simp_v)`` — strictly D4 invariant."""
    simp = shapely.simplify(poly, max(0.35, 0.04 * short_side), preserve_topology=True)
    if simp.geom_type == "MultiPolygon":
        simp = max(simp.geoms, key=lambda q: q.area)
    if simp.geom_type != "Polygon":
        return 4, 0, 0, 0.0, np.zeros((0, 2), dtype=np.float64)
    # Orient CCW so cross-product sign detects reflex (concave) corners identically under reflections & rotations!
    ring = shapely.geometry.polygon.orient(simp, sign=1.0).exterior
    coords = np.asarray(ring.coords, dtype=np.float64)[:-1]
    k = len(coords)
    if k < 3:
        return k, 0, 0, 0.0, coords
    e_prev = coords - np.roll(coords, 1, axis=0)
    e_next = np.roll(coords, -1, axis=0) - coords
    lp = np.hypot(e_prev[:, 0], e_prev[:, 1])
    ln = np.hypot(e_next[:, 0], e_next[:, 1])
    ok = (lp > 1e-6) & (ln > 1e-6)
    if not ok.any():
        return k, 0, 0, 0.0, coords
    ep = e_prev[ok] / lp[ok, None]
    en = e_next[ok] / ln[ok, None]
    dots = np.clip(np.sum(ep * en, axis=1), -1.0, 1.0)
    cross = ep[:, 0] * en[:, 1] - ep[:, 1] * en[:, 0]
    abs_dot = np.abs(dots)
    n_right = int(np.sum(abs_dot <= 0.18))
    # Reflex / concave interior corner (> 192 deg -> cross < -0.20 on CCW ring)
    n_conc = int(np.sum(cross < -0.20))
    # 45-degree bevel turn (|cos| in [0.57, 0.82] ~ 35..55 deg turn)
    n_bev = int(np.sum((abs_dot >= 0.57) & (abs_dot <= 0.82)))
    return k, n_right, n_conc, float(n_bev) / max(len(dots), 1), coords


_ROI_GRID_5 = np.linspace(-1.10, 1.10, 5, dtype=np.float64)
_ROI_UV = np.stack(np.meshgrid(_ROI_GRID_5, _ROI_GRID_5, indexing="ij"), axis=-1).reshape(POLY_ROI_N, 2)  # (25, 2)


def build_poly_brep_graph(
    polys: list[Polygon],
    is_open: np.ndarray,
    segs: PageSegments,
    curved: np.ndarray | None,
    *,
    center_xy: tuple[float, float] | np.ndarray | None = None,
    n_shapes: int | None = None,
    max_bdry_per_poly: int = 48,
    max_int_per_poly: int = 32,
) -> dict[str, np.ndarray]:
    """Extract strictly ``D_4``-invariant geometric features, oriented 5x5 MRR RoI coords,
    multi-membership boundary/interior stroke incidence, adjacency graph ``E_adj``, and
    overlap graph ``E_ov`` for closed candidate polygons ``polys``.

    ``center_xy`` subtracts the window center ``(cx, cy)`` so ``poly_roi_xy`` lies in the EXACT
    centered metric coordinate frame of ``b["xy0"]`` / ``ImageBranchV66`` (0.0 px drift under
    ``F.grid_sample``). When ``center_xy is None``, ``poly_roi_xy`` stays in raw PDF world coords.
    """
    M = len(polys)
    if M == 0:
        return {
            "poly_geo": np.zeros((0, POLY_GEO_DIM), dtype=np.float32),
            "poly_roi_xy": np.zeros((0, POLY_ROI_N, 2), dtype=np.float32),
            "poly_center": np.zeros((0, 2), dtype=np.float32),
            "bdry_p": np.zeros(0, dtype=np.int64),
            "bdry_s": np.zeros(0, dtype=np.int64),
            "bdry_w": np.zeros(0, dtype=np.float32),
            "int_p": np.zeros(0, dtype=np.int64),
            "int_s": np.zeros(0, dtype=np.int64),
            "int_w": np.zeros(0, dtype=np.float32),
            "adj_ij": np.zeros((0, 2), dtype=np.int64),
            "adj_feat": np.zeros((0, POLY_ADJ_DIM), dtype=np.float32),
            "ov_ij": np.zeros((0, 2), dtype=np.int64),
            "ov_feat": np.zeros((0, POLY_OV_DIM), dtype=np.float32),
        }

    is_open_b = np.asarray(is_open, dtype=bool)
    n_sh = int(n_shapes) if n_shapes is not None else max(int(len(segs.shape_offsets) - 1), 0)
    cur = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(n_sh, dtype=bool)

    poly_arr = np.asarray(polys, dtype=object)
    areas = shapely.area(poly_arr).astype(np.float64)
    perims = np.maximum(shapely.length(shapely.get_exterior_ring(poly_arr)).astype(np.float64), 1e-6)
    hulls_a = np.maximum(shapely.area(shapely.convex_hull(poly_arr)).astype(np.float64), 1e-9)

    long_s = np.empty(M, dtype=np.float64)
    short_s = np.empty(M, dtype=np.float64)
    axes = np.empty((M, 2), dtype=np.float64)
    centers = np.empty((M, 2), dtype=np.float64)
    rf_arr = np.empty(M, dtype=np.float64)
    hf_arr = np.minimum(1.0, areas / hulls_a)
    crn_arr = np.empty(M, dtype=np.float64)
    rcrn_arr = np.empty(M, dtype=np.float64)
    conc_arr = np.empty(M, dtype=np.float64)
    bev_arr = np.empty(M, dtype=np.float64)
    tap_arr = np.empty(M, dtype=np.float64)
    pgap_arr = np.empty(M, dtype=np.float64)
    tasym_arr = np.empty(M, dtype=np.float64)
    roi_xy = np.empty((M, POLY_ROI_N, 2), dtype=np.float32)

    cx0 = float(center_xy[0]) if center_xy is not None else 0.0
    cy0 = float(center_xy[1]) if center_xy is not None else 0.0

    for i, p in enumerate(polys):
        ls, ss, u, c = _mrr_frame(p)
        long_s[i] = ls
        short_s[i] = ss
        axes[i] = u
        centers[i] = c
        rf_arr[i] = min(1.0, areas[i] / max(ls * ss, 1e-9))
        crn, rcrn, conc, bev, simp_v = _corner_morphology(p, ss)
        crn_arr[i] = crn
        rcrn_arr[i] = rcrn
        conc_arr[i] = conc
        bev_arr[i] = bev
        t_r, p_g, t_a = _taper_and_symmetry(simp_v)
        tap_arr[i] = t_r
        pgap_arr[i] = p_g
        tasym_arr[i] = t_a

        v = np.array([-u[1], u[0]], dtype=np.float64)
        pts_w = c[None, :] + (_ROI_UV[:, 0:1] * (0.5 * ls)) * u[None, :] + (_ROI_UV[:, 1:2] * (0.5 * ss)) * v[None, :]
        roi_xy[i, :, 0] = (pts_w[:, 0] - cx0).astype(np.float32)
        roi_xy[i, :, 1] = (pts_w[:, 1] - cy0).astype(np.float32)

    # --- Sparse Multi-Membership Boundary & Interior Stroke Incidence ---
    bdry_p_list: list[int] = []
    bdry_s_list: list[int] = []
    bdry_w_list: list[float] = []
    int_p_list: list[int] = []
    int_s_list: list[int] = []
    int_w_list: list[float] = []

    bdry_all_cov = np.zeros(M, dtype=np.float64)
    arc_share = np.zeros(M, dtype=np.float64)
    int_all_ink = np.zeros(M, dtype=np.float64)
    int_cur_ratio = np.zeros(M, dtype=np.float64)
    n_bdry_sh = np.zeros(M, dtype=np.float64)
    n_int_sh = np.zeros(M, dtype=np.float64)
    free_touch = np.zeros(M, dtype=np.float64)

    # V-fan & X-diagonal internal crease descriptors (pure geometry, D4 invariant!)
    v_fan, x_diag = _internal_crease_v_vs_x(polys, segs)

    if len(segs.seg):
        # Fast grid spatial pre-filter: only keep segments touching any candidate polygon's 2.5 pt bbox cell
        fb = shapely.bounds(poly_arr)
        s_all = segs.seg
        own_all = segs.owner
        near_idx = _grid_filter_segs_idx(s_all, fb, pad=2.5, include_spanning=True)
        if len(near_idx):
            s_sub = s_all[near_idx]
            o_sub = own_all[near_idx]
            sl_sub = np.hypot(s_sub[:, 2] - s_sub[:, 0], s_sub[:, 3] - s_sub[:, 1])
            ok_len = sl_sub > 1e-4
            s_sub = s_sub[ok_len]
            o_sub = o_sub[ok_len]
            sl_sub = sl_sub[ok_len]
            if len(s_sub):
                s_lines = shapely.linestrings(s_sub.reshape(-1, 2, 2))
                s_tree = shapely.STRtree(s_lines)

                ext_rings = shapely.get_exterior_ring(poly_arr)
                ext_bufs = shapely.buffer(ext_rings, 1.8, quad_segs=2)
                inners = shapely.buffer(poly_arr, -0.45, quad_segs=2)

                # Vectorized STRtree batch query for boundary buffers
                q_p, q_s = s_tree.query(ext_bufs, predicate="intersects")
                if len(q_p):
                    order_b = np.argsort(q_p, kind="mergesort")
                    q_p, q_s = q_p[order_b], q_s[order_b]
                    up_b, sp_b = np.unique(q_p, return_index=True)
                    ep_b = np.r_[sp_b[1:], len(q_p)]
                    for pi, a, b in zip(up_b.tolist(), sp_b.tolist(), ep_b.tolist()):
                        cand_s = q_s[a:b]
                        eb = ext_bufs[pi]
                        inter_l = shapely.length(shapely.intersection(s_lines[cand_s], eb))
                        # Stroke lies along boundary if >= 25% of segment or >= 1.0 pt overlaps the 1.8 pt ring buffer
                        hit_m = (inter_l >= 0.25 * sl_sub[cand_s]) | (inter_l >= 1.0)
                        if not hit_m.any():
                            continue
                        hit_s = cand_s[hit_m]
                        hit_l = inter_l[hit_m]
                        # Aggregate length per owning shape (multi-membership: shared flange hits BOTH polygons!)
                        sh_ids = o_sub[hit_s]
                        u_sh, inv_sh = np.unique(sh_ids, return_inverse=True)
                        w_sh = np.bincount(inv_sh, weights=hit_l, minlength=len(u_sh))
                        # Keep top max_bdry_per_poly shapes by boundary overlap length
                        if len(u_sh) > max_bdry_per_poly:
                            top = np.argsort(-w_sh)[:max_bdry_per_poly]
                            u_sh, w_sh = u_sh[top], w_sh[top]
                        tot_cov = float(w_sh.sum())
                        bdry_all_cov[pi] = min(1.5, tot_cov / perims[pi])
                        n_bdry_sh[pi] = float(len(u_sh))
                        if len(cur) and len(u_sh):
                            valid_c = u_sh < len(cur)
                            arc_share[pi] = float(w_sh[valid_c][cur[u_sh[valid_c]]].sum()) / max(tot_cov, 1e-6)
                        wn = w_sh / max(tot_cov, 1e-9)
                        for sid, wv in zip(u_sh.tolist(), wn.tolist()):
                            bdry_p_list.append(pi)
                            bdry_s_list.append(int(sid))
                            bdry_w_list.append(float(wv))

                # Vectorized STRtree batch query for strictly interior strokes
                valid_in = ~shapely.is_empty(inners)
                if valid_in.any():
                    v_pi = np.flatnonzero(valid_in)
                    qi_loc, qi_s = s_tree.query(inners[v_pi], predicate="intersects")
                    if len(qi_loc):
                        qi_p = v_pi[qi_loc]
                        order_i = np.argsort(qi_p, kind="mergesort")
                        qi_p, qi_s = qi_p[order_i], qi_s[order_i]
                        up_i, sp_i = np.unique(qi_p, return_index=True)
                        ep_i = np.r_[sp_i[1:], len(qi_p)]
                        for pi, a, b in zip(up_i.tolist(), sp_i.tolist(), ep_i.tolist()):
                            cand_s = qi_s[a:b]
                            inn = inners[pi]
                            inter_l = shapely.length(shapely.intersection(s_lines[cand_s], inn))
                            hit_m = inter_l >= 0.35
                            if not hit_m.any():
                                continue
                            hit_s = cand_s[hit_m]
                            hit_l = inter_l[hit_m]
                            sh_ids = o_sub[hit_s]
                            u_sh, inv_sh = np.unique(sh_ids, return_inverse=True)
                            w_sh = np.bincount(inv_sh, weights=hit_l, minlength=len(u_sh))
                            tot_in = float(w_sh.sum())
                            int_all_ink[pi] = tot_in / perims[pi]
                            n_int_sh[pi] = float(len(u_sh))
                            if len(cur) and len(u_sh):
                                valid_c = u_sh < len(cur)
                                int_cur_ratio[pi] = float(w_sh[valid_c][cur[u_sh[valid_c]]].sum()) / max(tot_in, 1e-6)
                            if len(u_sh) > max_int_per_poly:
                                top = np.argsort(-w_sh)[:max_int_per_poly]
                                u_sh, w_sh = u_sh[top], w_sh[top]
                            wn = w_sh / max(float(w_sh.sum()), 1e-9)
                            for sid, wv in zip(u_sh.tolist(), wn.tolist()):
                                int_p_list.append(pi)
                                int_s_list.append(int(sid))
                                int_w_list.append(float(wv))

    # --- Polygon Adjacency Graph (E_adj, directed both ways) & Overlap Graph (E_ov, canonical a < b) ---
    adj_ij_list: list[tuple[int, int]] = []
    adj_f_list: list[list[float]] = []
    ov_ij_list: list[tuple[int, int]] = []
    ov_f_list: list[list[float]] = []

    if M >= 2:
        p_tree = shapely.STRtree(poly_arr)
        p_bufs = shapely.buffer(poly_arr, 0.85, quad_segs=2)
        ext_rings = shapely.get_exterior_ring(poly_arr)
        ext_ebufs = shapely.buffer(ext_rings, 0.85, quad_segs=2)
        pa_q, pb_q = p_tree.query(p_bufs, predicate="intersects")
        # Keep strictly undirected pairs a < b
        pair_m = pa_q < pb_q
        pa_u, pb_u = pa_q[pair_m], pb_q[pair_m]
        deg_touch = np.zeros(M, dtype=np.float64)
        for a, b in zip(pa_u.tolist(), pb_u.tolist()):
            ia = float(polys[a].intersection(polys[b]).area)
            ioa_a = ia / max(areas[a], 1e-9)
            ioa_b = ia / max(areas[b], 1e-9)
            max_ioa = max(ioa_a, ioa_b)
            sh_l = float(ext_rings[a].intersection(ext_ebufs[b]).length)
            ax_cos = abs(float(axes[a] @ axes[b]))

            if max_ioa >= 0.15:
                iou = ia / max(areas[a] + areas[b] - ia, 1e-9)
                ar_min = min(areas[a], areas[b]) / max(areas[a], areas[b], 1e-9)
                ss_min = min(short_s[a], short_s[b]) / max(short_s[a], short_s[b], 1e-9)
                sh_frac = sh_l / max(min(perims[a], perims[b]), 1e-6)
                is_cross = 1.0 if (ax_cos <= 0.35 and min(ioa_a, ioa_b) >= 0.08 and sh_frac < 0.25) else 0.0
                # 8 symmetric features (invariant to a <-> b)
                f_sym = [
                    iou,
                    min(ioa_a, ioa_b),
                    max_ioa,
                    ar_min,
                    ax_cos,
                    ss_min,
                    min(1.5, sh_frac),
                    is_cross,
                ]
                # 6 strictly antisymmetric features (flipping a <-> b negates every element!)
                f_anti = [
                    ioa_a - ioa_b,
                    float(np.clip(math.log((areas[a] + 1.0) / (areas[b] + 1.0)), -4.0, 4.0)) / 4.0,
                    float(rf_arr[a] - rf_arr[b]),
                    float(hf_arr[a] - hf_arr[b]),
                    float(bdry_all_cov[a] - bdry_all_cov[b]),
                    float(int(is_open_b[a]) - int(is_open_b[b])),
                ]
                ov_ij_list.append((a, b))
                ov_f_list.append(f_sym + f_anti)
            elif sh_l >= 0.75:
                deg_touch[a] += 1.0
                deg_touch[b] += 1.0
                for u_i, v_i in ((a, b), (b, a)):
                    sh_fu = min(1.5, sh_l / perims[u_i])
                    sh_fv = min(1.5, sh_l / perims[v_i])
                    ss_rat = float(np.clip(math.log((short_s[v_i] + 1.0) / (short_s[u_i] + 1.0)), -3.0, 3.0)) / 3.0
                    ls_rat = float(np.clip(math.log((long_s[v_i] + 1.0) / (long_s[u_i] + 1.0)), -3.0, 3.0)) / 3.0
                    ar_rat = float(np.clip(math.log((areas[v_i] + 1.0) / (areas[u_i] + 1.0)), -4.0, 4.0)) / 4.0
                    sh_ss_u = min(2.0, sh_l / max(short_s[u_i], 1e-4))
                    sh_ss_v = min(2.0, sh_l / max(short_s[v_i], 1e-4))
                    end_wm = min(sh_l, short_s[u_i]) / max(sh_l, short_s[u_i], 1e-6)
                    # End-to-end collinear continuation vs sidewall takeoff
                    is_end = 1.0 if (0.65 <= sh_ss_u <= 1.35 and 0.65 <= sh_ss_v <= 1.35) else 0.0
                    is_side = 1.0 if (sh_l < 0.75 * long_s[v_i] and short_s[u_i] < 0.70 * long_s[v_i] and areas[v_i] > 1.8 * areas[u_i]) else 0.0
                    adj_ij_list.append((u_i, v_i))
                    adj_f_list.append([
                        math.log1p(sh_l) / 4.0,
                        sh_fu,
                        sh_fv,
                        ax_cos,
                        ss_rat,
                        ls_rat,
                        ar_rat,
                        sh_ss_u,
                        sh_ss_v,
                        end_wm,
                        is_end,
                        is_side,
                    ])
        free_touch = np.minimum(1.0, deg_touch / 4.0)

    # --- Assemble 28D strictly D4-invariant polygon geometric feature matrix ---
    med_ss = float(np.median(short_s)) if M else 1.0
    med_ar = float(np.median(areas)) if M else 1.0
    ss_rank = (np.argsort(np.argsort(short_s)).astype(np.float64) + 0.5) / max(M, 1)

    geo = np.zeros((M, POLY_GEO_DIM), dtype=np.float32)
    geo[:, 0] = np.log1p(areas) / 10.0
    geo[:, 1] = np.log1p(perims) / 6.0
    geo[:, 2] = np.log1p(short_s) / 5.0
    geo[:, 3] = np.log1p(long_s) / 6.0
    geo[:, 4] = np.log1p(long_s / np.maximum(short_s, 1e-4)) / 4.0
    geo[:, 5] = rf_arr
    geo[:, 6] = hf_arr
    geo[:, 7] = np.clip(4.0 * math.pi * areas / np.maximum(perims * perims, 1e-6), 0.0, 1.0)
    geo[:, 8] = np.minimum(crn_arr, 16.0) / 16.0
    geo[:, 9] = np.minimum(rcrn_arr, 8.0) / 8.0
    geo[:, 10] = tap_arr
    geo[:, 11] = np.clip(pgap_arr / 90.0, 0.0, 1.0)
    geo[:, 12] = arc_share
    geo[:, 13] = is_open_b.astype(np.float32)
    geo[:, 14] = np.clip(np.log((short_s + 1.0) / (med_ss + 1.0)), -3.0, 3.0) / 3.0
    geo[:, 15] = np.clip(np.log((areas + 1.0) / (med_ar + 1.0)), -4.0, 4.0) / 4.0
    geo[:, 16] = ss_rank
    geo[:, 17] = math.log1p(M) / 7.0
    geo[:, 18] = bdry_all_cov
    geo[:, 19] = np.log1p(int_all_ink) / 3.0
    geo[:, 20] = int_cur_ratio
    geo[:, 21] = v_fan
    geo[:, 22] = x_diag
    geo[:, 23] = np.log1p(n_bdry_sh) / 4.0
    geo[:, 24] = np.log1p(n_int_sh) / 4.0
    geo[:, 25] = tasym_arr
    geo[:, 26] = np.minimum(conc_arr, 8.0) / 8.0
    geo[:, 27] = bev_arr
    # Note: keep free_touch baked into adj graph degree natively (also finite-safe clip)
    geo = np.nan_to_num(geo, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "poly_geo": geo,
        "poly_roi_xy": roi_xy,
        "poly_center": (centers - np.array([[cx0, cy0]], dtype=np.float64)).astype(np.float32),
        "bdry_p": np.asarray(bdry_p_list, dtype=np.int64),
        "bdry_s": np.asarray(bdry_s_list, dtype=np.int64),
        "bdry_w": np.asarray(bdry_w_list, dtype=np.float32),
        "int_p": np.asarray(int_p_list, dtype=np.int64),
        "int_s": np.asarray(int_s_list, dtype=np.int64),
        "int_w": np.asarray(int_w_list, dtype=np.float32),
        "adj_ij": np.asarray(adj_ij_list, dtype=np.int64).reshape(-1, 2),
        "adj_feat": np.asarray(adj_f_list, dtype=np.float32).reshape(-1, POLY_ADJ_DIM),
        "ov_ij": np.asarray(ov_ij_list, dtype=np.int64).reshape(-1, 2),
        "ov_feat": np.asarray(ov_f_list, dtype=np.float32).reshape(-1, POLY_OV_DIM),
    }


# ---------------------------------------------------------------------------
# 4. Exact Polygon-Level Ground-Truth Target Assignment (for Training)
# ---------------------------------------------------------------------------


def match_proposals_to_gt(
    polys: list[Polygon],
    gt_polys: list[Polygon | None],
    gt_cls: np.ndarray,
    ov_ij: np.ndarray,
    *,
    pos_iou: float = 0.55,
    neg_iou: float = 0.30,
) -> dict[str, np.ndarray]:
    """Compute exact supervision targets ``(y_cls, y_iou, y_ov, y_gt_id)`` for ``PolyBRepHeadV68``.

    - ``y_cls[m]``: ``1..K-1`` if ``best_iou >= pos_iou``, ``0 (other)`` if ``best_iou < neg_iou``,
      ``-1 (ignore)`` in the ambiguous band ``[neg_iou, pos_iou)``.
    - ``y_iou[m]``: continuous best IoU in ``[0, 1]`` against any GT polygon.
    - ``y_ov[e]`` on ``(a, b)``:
        * ``0 (KEEP_BOTH)`` if ``a`` and ``b`` match TWO DIFFERENT GT polygons (3D crossings!),
        * ``1 (A_WINS)`` if ``y_iou[a] >= 0.50`` and ``y_iou[a] > y_iou[b] + 0.05``,
        * ``2 (B_WINS)`` if ``y_iou[b] >= 0.50`` and ``y_iou[b] > y_iou[a] + 0.05``,
        * ``-1 (ignore)`` otherwise.
    """
    M = len(polys)
    y_cls = np.zeros(M, dtype=np.int64)
    y_iou = np.zeros(M, dtype=np.float32)
    y_gt_id = np.full(M, -1, dtype=np.int64)

    valid_g = [(i, g, int(gt_cls[i])) for i, g in enumerate(gt_polys) if g is not None and int(gt_cls[i]) > 0]
    if M > 0 and valid_g:
        g_polys = [x[1] for x in valid_g]
        g_ids = [x[0] for x in valid_g]
        g_c = [x[2] for x in valid_g]
        g_areas = np.array([float(g.area) for g in g_polys], dtype=np.float64)
        tr = shapely.STRtree(g_polys)
        for m, pm in enumerate(polys):
            pa = float(pm.area)
            best_u = 0.0
            best_gi = -1
            best_gc = 0
            for loc in tr.query(pm, predicate="intersects"):
                li = int(loc)
                ia = float(pm.intersection(g_polys[li]).area)
                u = ia / max(pa + g_areas[li] - ia, 1e-9)
                if u > best_u:
                    best_u = u
                    best_gi = g_ids[li]
                    best_gc = g_c[li]
            y_iou[m] = float(best_u)
            if best_u >= pos_iou:
                y_cls[m] = best_gc
                y_gt_id[m] = best_gi
            elif best_u >= neg_iou:
                y_cls[m] = -1   # ignore ambiguous half-faces in CE, still supervised by y_iou!
                if best_u >= 0.50:
                    y_gt_id[m] = best_gi
            else:
                y_cls[m] = 0

    E = len(ov_ij)
    y_ov = np.full(E, -1, dtype=np.int64)
    for e in range(E):
        a, b = int(ov_ij[e, 0]), int(ov_ij[e, 1])
        ia, ib = float(y_iou[a]), float(y_iou[b])
        ga, gb = int(y_gt_id[a]), int(y_gt_id[b])
        if ga >= 0 and gb >= 0 and ga != gb and ia >= 0.50 and ib >= 0.50:
            y_ov[e] = 0   # KEEP_BOTH: genuine 3D crossing or distinct touching objects
        elif ia >= 0.50 and ia > ib + 0.05:
            y_ov[e] = 1   # A_WINS
        elif ib >= 0.50 and ib > ia + 0.05:
            y_ov[e] = 2   # B_WINS

    return {"y_cls": y_cls, "y_iou": y_iou, "y_ov": y_ov, "y_gt_id": y_gt_id}


def build_page_poly68_cache(
    segs: PageSegments,
    label: np.ndarray,
    curved: np.ndarray,
    gt_poly_xy: np.ndarray,
    gt_poly_off: np.ndarray,
    gt_poly_cls: np.ndarray,
    *,
    width: float,
    height: float,
    seed: int = 0,
    max_polys: int = 768,
) -> dict[str, np.ndarray]:
    """Pre-build page-level closed B-Rep proposals & exact GT targets ONCE per page (cached in ``*.poly68.npz``).

    Includes BOTH:
      1. Closed planar cycles + open-end candidates from page FG strokes (captures all real closed
         ducts/elbows/tees/reducers/chân rẽ + real split/nested/crossing pairs + real corridor/room
         false loops enclosed by ducts), AND
      2. Hard-negative real architectural polygons from 3 deterministic BG pockets on the same page
         (doors, stairs, architectural rooms, diffuser grilles, parking bays -> ``y_cls = 0``), AND
      3. Any missed GT closed polygons (tagged ``is_open = True``) whose boundary strokes exist on the
         page so Stage 2 also learns un-flanged / partial-stroke closed corridors cleanly.

    Stores ``poly_roi_world`` in raw PDF coordinates so training-time affine augmentations
    (``flip / rot90 / rot_free / scale / spatial_zoom / page_mix``) remap in < 0.5 ms per window!
    """
    n_sh = len(label)
    y_fg = np.asarray(label, dtype=bool)
    cur = np.asarray(curved, dtype=bool)
    L = segs.shape_length().astype(np.float64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    # 1. Main FG closed-polygon proposals
    fg_polys, fg_open = propose_closed_polygons(
        segs, y_fg.astype(np.float64), cur,
        thr=0.50, edges=None, length=L, allow_open_corridors=True, use_f261=False, max_polys=max_polys,
    )
    polys: list[Polygon] = list(fg_polys)
    is_open: list[bool] = list(fg_open.tolist())

    # 2. Hard-negative real architectural BG proposals (capped cleanly so cache build stays < 0.8s/page)
    bg_idx = np.flatnonzero(~y_fg)
    if len(bg_idx) >= 16 and len(polys) < max_polys:
        off = segs.shape_offsets
        nseg = off[bg_idx + 1] - off[bg_idx]
        bg_ok = bg_idx[(nseg >= 1) & (nseg <= 16) & (L[bg_idx] >= 2.0) & (L[bg_idx] <= 400.0)]
        if len(bg_ok) >= 16:
            bm = 0.5 * (segs.seg[off[bg_ok], :2] + segs.seg[off[bg_ok], 2:])
            bg_sel_list: list[np.ndarray] = []
            # 2a. Nearby BG strokes adjacent to random FG objects (catches grilles, boxes, rooms near ducts)
            fg_idx = np.flatnonzero(y_fg)
            if len(fg_idx):
                fg_ok = fg_idx[(off[fg_idx + 1] - off[fg_idx]) > 0]
                if len(fg_ok):
                    seeds = fg_ok[rng.choice(len(fg_ok), size=min(8, len(fg_ok)), replace=False)]
                    sm = 0.5 * (segs.seg[off[seeds], :2] + segs.seg[off[seeds], 2:])
                    d2 = ((bm[:, None, :] - sm[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
                    near = bg_ok[d2 <= 18.0 * 18.0]
                    if len(near) > 220:
                        near = near[rng.choice(len(near), size=220, replace=False)]
                    if len(near):
                        bg_sel_list.append(near)
            # 2b. 2 spatial pockets of pure architectural BG (doors, rooms, stairs, grids)
            for _ in range(2):
                anc = bm[int(rng.integers(0, len(bm)))]
                d2a = ((bm - anc[None, :]) ** 2).sum(axis=-1)
                pkt = bg_ok[d2a <= 55.0 * 55.0]
                if len(pkt) > 180:
                    pkt = pkt[rng.choice(len(pkt), size=180, replace=False)]
                if len(pkt):
                    bg_sel_list.append(pkt)
            if bg_sel_list:
                bg_sel = np.unique(np.concatenate(bg_sel_list))
                bg_act = np.zeros(n_sh, dtype=np.float64)
                bg_act[bg_sel] = 1.0
                bg_polys, _ = propose_closed_polygons(
                    segs, bg_act, cur,
                    thr=0.50, edges=None, length=L, allow_open_corridors=False, use_f261=False,
                    max_polys=min(160, max(32, max_polys - len(polys))),
                )
                for bp in bg_polys:
                    polys.append(bp)
                    is_open.append(False)

    # 3. Include any GT closed polygon missed by planar faces (e.g. open-ended / un-flanged ducts)
    gt_polys = csr_to_polygons(gt_poly_xy, gt_poly_off)
    gt_cls_arr = np.asarray(gt_poly_cls, dtype=np.int64)
    if gt_polys:
        ptr = shapely.STRtree(polys) if polys else None
        for g, c in zip(gt_polys, gt_cls_arr.tolist()):
            if g is None or c <= 0:
                continue
            hit = False
            if ptr is not None:
                ga = float(g.area)
                for loc in ptr.query(g, predicate="intersects"):
                    f = polys[int(loc)]
                    ia = float(g.intersection(f).area)
                    if ia / max(ga + float(f.area) - ia, 1e-9) >= 0.65:
                        hit = True
                        break
            if not hit:
                polys.append(g)
                is_open.append(True)

    polys, is_open_arr = _dedup_polygons(polys, is_open, iou_thr=0.90)
    if max_polys > 0 and len(polys) > max_polys:
        # Prioritize keeping GT-matching polygons + balanced hard negatives
        tgts_pre = match_proposals_to_gt(polys, gt_polys, gt_cls_arr, np.zeros((0, 2), np.int64))
        pos_i = np.flatnonzero(tgts_pre["y_cls"] > 0)
        oth_i = np.flatnonzero(tgts_pre["y_cls"] <= 0)
        if len(pos_i) >= max_polys:
            keep = pos_i[:max_polys]
        else:
            rem = max_polys - len(pos_i)
            oth_pick = oth_i[rng.choice(len(oth_i), size=min(rem, len(oth_i)), replace=False)] if len(oth_i) > rem else oth_i
            keep = np.sort(np.concatenate([pos_i, oth_pick]))
        polys = [polys[i] for i in keep.tolist()]
        is_open_arr = is_open_arr[keep]

    # Build graph in RAW PDF world coords (center_xy=None -> poly_roi_xy stays in exact raw PDF pts!)
    graph = build_poly_brep_graph(
        polys, is_open_arr, segs, cur,
        center_xy=None, n_shapes=n_sh,
    )
    tgts = match_proposals_to_gt(polys, gt_polys, gt_cls_arr, graph["ov_ij"])
    return {
        "poly_geo": graph["poly_geo"],
        "poly_roi_world": graph["poly_roi_xy"],
        "poly_center_world": graph["poly_center"],
        "bdry_p": graph["bdry_p"].astype(np.int32),
        "bdry_s": graph["bdry_s"].astype(np.int32),
        "bdry_w": graph["bdry_w"],
        "int_p": graph["int_p"].astype(np.int32),
        "int_s": graph["int_s"].astype(np.int32),
        "int_w": graph["int_w"],
        "adj_ij": graph["adj_ij"].astype(np.int32),
        "adj_feat": graph["adj_feat"],
        "ov_ij": graph["ov_ij"].astype(np.int32),
        "ov_feat": graph["ov_feat"],
        "y_cls": tgts["y_cls"].astype(np.int16),
        "y_iou": tgts["y_iou"],
        "y_ov": tgts["y_ov"].astype(np.int8),
        "page_wh": np.array([float(width), float(height)], dtype=np.float32),
    }


def load_or_build_poly68_cache(
    npz_path: str | Path,
    gt_path: str | Path | None,
    cache_dir: str | Path | None,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    max_polys: int = 768,
) -> dict[str, np.ndarray] | None:
    """Atomic disk-cached wrapper around ``build_page_poly68_cache`` (``<stem>.poly68.npz``).

    Writes via unique temp file + ``os.replace`` so parallel workers or interrupted runs never leave
    corrupt partial files; automatically rebuilds if an existing cache file is truncated/corrupt.
    """
    import os
    import zlib
    import zipfile
    from .relabel import page_segments_of

    if gt_path is None or not Path(gt_path).is_file():
        return None
    p_npz = Path(npz_path)
    stem = p_npz.stem
    c_file = (Path(cache_dir) / f"{stem}.poly68.npz") if cache_dir else None
    if c_file is not None and c_file.is_file():
        try:
            with np.load(c_file, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except (EOFError, OSError, ValueError, zipfile.BadZipFile, zlib.error):
            try:
                c_file.unlink()
            except OSError:
                pass

    with np.load(p_npz, allow_pickle=True) as z:
        segs = page_segments_of(z)
        label = z["label"].astype(bool)
        curved = z["op_counts"][:, 1] > 0 if "op_counts" in z.files else np.zeros(len(label), dtype=bool)
        if "meta" in z.files:
            try:
                m = json.loads(str(z["meta"].item()))
                w, h = float(m.get("width", 1000.0)), float(m.get("height", 1000.0))
            except Exception:
                w = float(segs.seg[:, [0, 2]].max()) if len(segs.seg) else 1000.0
                h = float(segs.seg[:, [1, 3]].max()) if len(segs.seg) else 1000.0
        else:
            w = float(segs.seg[:, [0, 2]].max()) if len(segs.seg) else 1000.0
            h = float(segs.seg[:, [1, 3]].max()) if len(segs.seg) else 1000.0

    gt = load_gt_polygons(gt_path, obj_class_names)
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(stem)) & 0x7FFFFFFF
    out = build_page_poly68_cache(
        segs, label, curved, gt["gt_poly_xy"], gt["gt_poly_off"], gt["gt_poly_cls"],
        width=w, height=h, seed=seed, max_polys=max_polys,
    )
    if c_file is not None:
        c_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = c_file.with_name(f"{c_file.stem}.tmp.{os.getpid()}.npz")
        try:
            np.savez_compressed(tmp, **out)
            os.replace(tmp, c_file)
        except OSError:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return out


def extract_window_poly68(
    poly_cache: dict[str, np.ndarray] | None,
    orig_shape_idx: np.ndarray,
    *,
    win_n: int,
    norm_fn,
    scale_factor: float = 1.0,
    extra_neg_boxes: list[tuple[np.ndarray, np.ndarray]] | None = None,
    max_polys: int = 512,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Slice & affine-transform cached page polygons into a 65k training window in < 0.5 ms!

    Parameters
    ----------
    poly_cache : dict from ``build_page_poly68_cache`` (in original page shape indexing)
    orig_shape_idx : (win_n,) int64 mapping window token ``t`` -> original page shape index (``< 0`` for synthetic)
    norm_fn : callable mapping ``(K, 2)`` world coords -> ``(K, 2)`` normalized ``[0, 1]`` window raster coords
              (applies the exact same crop, flip, rot90, rot_free, scale as the window's image branch!)
    scale_factor : linear scale multiplier applied during augmentation (adjusts log_area/perim/short/long)
    extra_neg_boxes : optional list of ``(corners_4x2_norm, win_stroke_indices)`` for injected ``neg_boxes`` /
                      ``neg_parking`` rectangles so Stage 2 directly learns to reject them as ``other``!
    """
    empty = {
        "poly_geo": np.zeros((0, POLY_GEO_DIM), dtype=np.float32),
        "poly_roi_xy": np.zeros((0, POLY_ROI_N, 2), dtype=np.float32),
        "bdry_p": np.zeros(0, dtype=np.int64),
        "bdry_s": np.zeros(0, dtype=np.int64),
        "bdry_w": np.zeros(0, dtype=np.float32),
        "int_p": np.zeros(0, dtype=np.int64),
        "int_s": np.zeros(0, dtype=np.int64),
        "int_w": np.zeros(0, dtype=np.float32),
        "adj_ij": np.zeros((0, 2), dtype=np.int64),
        "adj_feat": np.zeros((0, POLY_ADJ_DIM), dtype=np.float32),
        "ov_ij": np.zeros((0, 2), dtype=np.int64),
        "ov_feat": np.zeros((0, POLY_OV_DIM), dtype=np.float32),
        "y_cls": np.zeros(0, dtype=np.int64),
        "y_iou": np.zeros(0, dtype=np.float32),
        "y_ov": np.zeros(0, dtype=np.int64),
    }
    if poly_cache is None or len(poly_cache.get("poly_geo", ())) == 0:
        return empty

    M_all = len(poly_cache["poly_geo"])
    # Transform polygon centers into window [0, 1] space and keep polygons inside the window
    c_norm = norm_fn(poly_cache["poly_center_world"].astype(np.float64))
    in_win = (c_norm[:, 0] >= -0.02) & (c_norm[:, 0] <= 1.02) & (c_norm[:, 1] >= -0.02) & (c_norm[:, 1] <= 1.02)

    # Map original page shape indices -> window token indices (0..win_n-1)
    orig_arr = np.asarray(orig_shape_idx, dtype=np.int64)
    valid_o = orig_arr >= 0
    if not valid_o.any() or not in_win.any():
        return empty
    max_orig = int(orig_arr[valid_o].max()) + 1
    orig_to_win = np.full(max_orig, -1, dtype=np.int64)
    orig_to_win[orig_arr[valid_o]] = np.flatnonzero(valid_o)

    # Keep polygons that lie inside window AND retain >= 50% boundary weight inside the window
    bp0 = poly_cache["bdry_p"].astype(np.int64)
    bs0 = poly_cache["bdry_s"].astype(np.int64)
    bw0 = poly_cache["bdry_w"].astype(np.float32)
    bs_ok = (bs0 >= 0) & (bs0 < max_orig)
    bs_w = np.full(len(bs0), -1, dtype=np.int64)
    bs_w[bs_ok] = orig_to_win[bs0[bs_ok]]
    e_ok = (bs_w >= 0) & in_win[bp0]
    w_cov = np.bincount(bp0[e_ok], weights=bw0[e_ok], minlength=M_all) if e_ok.any() else np.zeros(M_all)
    keep_mask = in_win & (w_cov >= 0.45)
    keep_p = np.flatnonzero(keep_mask)
    if len(keep_p) == 0:
        return empty

    if max_polys > 0 and len(keep_p) > max_polys:
        yc_k = poly_cache["y_cls"][keep_p]
        pos_loc = np.flatnonzero(yc_k > 0)
        neg_loc = np.flatnonzero(yc_k <= 0)
        # Keep balanced pos (<= 68%) + ov partners + hard negatives so Stage 2 always trains on both classes & overlaps
        pos_cap = max(1, int(round(0.68 * max_polys)))
        if len(pos_loc) > pos_cap:
            pos_sel = rng.choice(pos_loc, size=pos_cap, replace=False) if rng is not None else pos_loc[:pos_cap]
        else:
            pos_sel = pos_loc
        rem = max_polys - len(pos_sel)
        if len(neg_loc) > rem and rem > 0:
            # Prioritize negatives that overlap a selected positive polygon (hardest overlap NMS negatives!)
            sel_orig = set(keep_p[pos_sel].tolist())
            ov0 = poly_cache.get("ov_ij")
            ov_part = set()
            if ov0 is not None and len(ov0):
                for a_i, b_i in ov0.tolist():
                    if a_i in sel_orig:
                        ov_part.add(b_i)
                    if b_i in sel_orig:
                        ov_part.add(a_i)
            hard_neg = np.array([i for i in neg_loc.tolist() if int(keep_p[i]) in ov_part], dtype=np.int64)
            soft_neg = np.array([i for i in neg_loc.tolist() if int(keep_p[i]) not in ov_part], dtype=np.int64)
            if len(hard_neg) >= rem:
                neg_sel = hard_neg[:rem]
            else:
                r2 = rem - len(hard_neg)
                sp = rng.choice(soft_neg, size=min(r2, len(soft_neg)), replace=False) if (rng is not None and len(soft_neg) > r2) else soft_neg[:r2]
                neg_sel = np.concatenate([hard_neg, sp])
        else:
            neg_sel = neg_loc[:rem] if rem > 0 else np.zeros(0, dtype=np.int64)
        sel_loc = np.sort(np.concatenate([pos_sel, neg_sel]))
        keep_p = keep_p[sel_loc]

    M = len(keep_p)
    old_to_new = np.full(M_all, -1, dtype=np.int64)
    old_to_new[keep_p] = np.arange(M, dtype=np.int64)

    geo = poly_cache["poly_geo"][keep_p].astype(np.float32).copy()
    # Adjust the 4 absolute log-scale columns smoothly if scale augmentation changed linear size
    sf = max(float(scale_factor), 1e-3)
    if abs(sf - 1.0) > 1e-4:
        lsf = math.log(sf)
        geo[:, 0] = np.maximum(0.0, geo[:, 0] + (2.0 * lsf) / 10.0)
        geo[:, 1] = np.maximum(0.0, geo[:, 1] + lsf / 6.0)
        geo[:, 2] = np.maximum(0.0, geo[:, 2] + lsf / 5.0)
        geo[:, 3] = np.maximum(0.0, geo[:, 3] + lsf / 6.0)
    geo[:, 17] = math.log1p(M) / 7.0

    # Transform 5x5 RoI coords using the exact window normalization (flip/rot90/rot_free/scale/crop)
    roi_w = poly_cache["poly_roi_world"][keep_p].reshape(-1, 2).astype(np.float64)
    roi_xy = np.clip(norm_fn(roi_w), 0.0, 1.0).reshape(M, POLY_ROI_N, 2).astype(np.float32)

    # Remap boundary & interior incidence edges (with optional stochastic 10% boundary drop during train)
    bp_new = old_to_new[bp0]
    bm = (bp_new >= 0) & (bs_w >= 0)
    bp_out = bp_new[bm]
    bs_out = bs_w[bm]
    bw_out = bw0[bm].copy()
    if len(bp_out):
        wsum = np.maximum(np.bincount(bp_out, weights=bw_out, minlength=M), 1e-6)
        bw_out = (bw_out / wsum[bp_out]).astype(np.float32)

    ip0 = poly_cache["int_p"].astype(np.int64)
    is0 = poly_cache["int_s"].astype(np.int64)
    iw0 = poly_cache["int_w"].astype(np.float32)
    is_ok = (is0 >= 0) & (is0 < max_orig)
    is_w = np.full(len(is0), -1, dtype=np.int64)
    is_w[is_ok] = orig_to_win[is0[is_ok]]
    ip_new = old_to_new[ip0]
    im = (ip_new >= 0) & (is_w >= 0)
    ip_out = ip_new[im]
    is_out = is_w[im]
    iw_out = iw0[im].copy()
    if len(ip_out):
        wsum_i = np.maximum(np.bincount(ip_out, weights=iw_out, minlength=M), 1e-6)
        iw_out = (iw_out / wsum_i[ip_out]).astype(np.float32)

    # Remap adjacency & overlap edges strictly inside keep_p
    a0 = poly_cache["adj_ij"].astype(np.int64)
    if len(a0):
        an = old_to_new[a0]
        am = (an[:, 0] >= 0) & (an[:, 1] >= 0)
        adj_ij = an[am]
        adj_feat = poly_cache["adj_feat"][am].astype(np.float32)
    else:
        adj_ij = np.zeros((0, 2), dtype=np.int64)
        adj_feat = np.zeros((0, POLY_ADJ_DIM), dtype=np.float32)

    o0 = poly_cache["ov_ij"].astype(np.int64)
    if len(o0):
        on = old_to_new[o0]
        om = (on[:, 0] >= 0) & (on[:, 1] >= 0)
        ov_ij = on[om]
        ov_feat = poly_cache["ov_feat"][om].astype(np.float32)
        y_ov = poly_cache["y_ov"][om].astype(np.int64)
    else:
        ov_ij = np.zeros((0, 2), dtype=np.int64)
        ov_feat = np.zeros((0, POLY_OV_DIM), dtype=np.float32)
        y_ov = np.zeros(0, dtype=np.int64)

    y_cls = poly_cache["y_cls"][keep_p].astype(np.int64)
    y_iou = poly_cache["y_iou"][keep_p].astype(np.float32)

    return {
        "poly_geo": geo,
        "poly_roi_xy": roi_xy,
        "bdry_p": bp_out,
        "bdry_s": bs_out,
        "bdry_w": bw_out,
        "int_p": ip_out,
        "int_s": is_out,
        "int_w": iw_out,
        "adj_ij": adj_ij,
        "adj_feat": adj_feat,
        "ov_ij": ov_ij,
        "ov_feat": ov_feat,
        "y_cls": y_cls,
        "y_iou": y_iou,
        "y_ov": y_ov,
    }


def build_training_window_poly_data(
    segs_xy: np.ndarray,
    segs_own: np.ndarray,
    n_win: int,
    label_win: np.ndarray,
    curved_win: np.ndarray,
    gt_poly_xy: np.ndarray,
    gt_poly_off: np.ndarray,
    gt_poly_cls: np.ndarray,
    *,
    x0: float,
    y0: float,
    span_x: float,
    span_y: float,
    rng: np.random.Generator,
    max_polys: int = 384,
) -> dict[str, np.ndarray]:
    """Build closed-polygon proposals + exact GT targets for ONE augmented 65k training window (in CPU worker).

    Simulates realistic Stage-1 outputs during training by combining:
      - 85-100% of window FG strokes (random short-stroke dropout mimics Stage-1 FN gaps),
      - Hard-negative real BG strokes near FG (doors, grilles, boxes, rooms, injected neg_boxes/neg_parking),
      - Exact un-flanged GT polygons when augmentation removed transverse flanges.
    """
    if n_win == 0 or len(segs_xy) == 0:
        empty = build_poly_brep_graph([], np.zeros(0, bool), PageSegments(np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(1, np.int64)), None)
        empty.update(y_cls=np.zeros(0, np.int64), y_iou=np.zeros(0, np.float32), y_ov=np.zeros(0, np.int64))
        return empty

    # Build PageSegments for the window
    order = np.argsort(segs_own, kind="mergesort")
    s_ord = np.asarray(segs_xy[order], dtype=np.float64)
    o_ord = np.asarray(segs_own[order], dtype=np.int64)
    cnt = np.bincount(o_ord, minlength=n_win)
    off = np.empty(n_win + 1, dtype=np.int64)
    off[0] = 0
    np.cumsum(cnt, out=off[1:])
    w_segs = PageSegments(s_ord, o_ord, off)
    L = w_segs.shape_length().astype(np.float64)

    y_fg = np.asarray(label_win, dtype=bool)
    fg_idx = np.flatnonzero(y_fg)
    bg_idx = np.flatnonzero(~y_fg)

    # Active mask for proposing: noisy FG + hard-negative nearby/clustered BG
    active = np.zeros(n_win, dtype=np.float64)
    if len(fg_idx):
        drop_p = float(rng.uniform(0.0, 0.12)) if rng.random() < 0.65 else 0.0
        keep_fg = fg_idx[rng.random(len(fg_idx)) >= drop_p] if drop_p > 0 else fg_idx
        active[keep_fg] = 1.0

    # Add realistic hard-negative BG strokes (nearby architectural structures + random BG clusters)
    if len(bg_idx):
        # Compute midpoints per BG shape (first segment)
        has_s = cnt[bg_idx] > 0
        bg_ok = bg_idx[has_s]
        if len(bg_ok):
            bm = 0.5 * (s_ord[off[bg_ok], :2] + s_ord[off[bg_ok], 2:])
            chosen_bg: list[np.ndarray] = []
            # 1. BG strokes within 18 pt of a few random FG seeds (catches grilles, boxes, rooms touching ducts!)
            if len(fg_idx):
                fg_ok = fg_idx[cnt[fg_idx] > 0]
                if len(fg_ok):
                    seeds = fg_ok[rng.choice(len(fg_ok), size=min(12, len(fg_ok)), replace=False)]
                    sm = 0.5 * (s_ord[off[seeds], :2] + s_ord[off[seeds], 2:])
                    d2 = ((bm[:, None, :] - sm[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
                    near_bg = bg_ok[d2 <= 22.0 * 22.0]
                    if len(near_bg) > 450:
                        near_bg = near_bg[rng.choice(len(near_bg), size=450, replace=False)]
                    if len(near_bg):
                        chosen_bg.append(near_bg)
            # 2. 1-2 random spatial pockets of pure BG (architectural rooms, doors, parking stalls, stairs)
            for _ in range(2):
                anchor = bm[int(rng.integers(0, len(bm)))]
                d2a = ((bm - anchor[None, :]) ** 2).sum(axis=-1)
                rad = float(rng.uniform(35.0, 90.0))
                pkt = bg_ok[d2a <= rad * rad]
                if len(pkt) > 250:
                    pkt = pkt[rng.choice(len(pkt), size=250, replace=False)]
                if len(pkt):
                    chosen_bg.append(pkt)
            if chosen_bg:
                bg_sel = np.unique(np.concatenate(chosen_bg))
                active[bg_sel] = 1.0

    polys, is_open = propose_closed_polygons(
        w_segs,
        active,
        curved_win,
        thr=0.50,
        edges=None,
        length=L,
        allow_open_corridors=True,
        use_f261=False,
        max_polys=max_polys,
    )

    # Filter GT polygons whose centroid lies inside the window bounds [x0, x0+span_x] x [y0, y0+span_y]
    gt_polys_all = csr_to_polygons(gt_poly_xy, gt_poly_off)
    gt_polys: list[Polygon | None] = []
    gt_c_win: list[int] = []
    wx1, wy1 = x0 + span_x, y0 + span_y
    for g, c in zip(gt_polys_all, np.asarray(gt_poly_cls, dtype=np.int64).tolist()):
        if g is None or c <= 0:
            continue
        cx, cy = float(g.centroid.x), float(g.centroid.y)
        if x0 - 5.0 <= cx <= wx1 + 5.0 and y0 - 5.0 <= cy <= wy1 + 5.0:
            gt_polys.append(g)
            gt_c_win.append(c)
    gt_cls_arr = np.asarray(gt_c_win, dtype=np.int64)

    # Also ensure un-flanged / slightly missed GT polygons occasionally appear as open-corridor positive samples
    # (jittered slightly 0-1 pt so Stage 2 learns open-corridor classification cleanly without exact-GT cheating)
    if gt_polys and len(polys) < max_polys and rng.random() < 0.35:
        ptr = shapely.STRtree(polys) if polys else None
        extra_p: list[Polygon] = []
        for g in gt_polys:
            if len(polys) + len(extra_p) >= max_polys:
                break
            hit = False
            if ptr is not None:
                ga = float(g.area)
                for loc in ptr.query(g, predicate="intersects"):
                    f = polys[int(loc)]
                    ia = float(g.intersection(f).area)
                    if ia / max(ga + float(f.area) - ia, 1e-9) >= 0.60:
                        hit = True
                        break
            if not hit and rng.random() < 0.25:
                # Only include if >= 40% of its boundary is actually present in window strokes
                ext = g.exterior
                b_hit = w_segs.seg[y_fg[w_segs.owner]]
                if len(b_hit):
                    g_buf = ext.buffer(2.0, quad_segs=2)
                    b0, b1, b2, b3 = g_buf.bounds
                    m_b = (np.maximum(b_hit[:, 0], b_hit[:, 2]) >= b0) & (np.minimum(b_hit[:, 0], b_hit[:, 2]) <= b2) & (np.maximum(b_hit[:, 1], b_hit[:, 3]) >= b1) & (np.minimum(b_hit[:, 1], b_hit[:, 3]) <= b3)
                    if m_b.any():
                        bl = shapely.linestrings(b_hit[m_b].reshape(-1, 2, 2))
                        cov = float(shapely.length(shapely.intersection(bl, g_buf)).sum()) / max(float(ext.length), 1e-6)
                        if cov >= 0.40:
                            extra_p.append(g)
        if extra_p:
            polys = list(polys) + extra_p
            is_open = np.concatenate([is_open, np.ones(len(extra_p), dtype=bool)])

    graph = build_poly_brep_graph(
        polys, is_open, w_segs, curved_win,
        center_xy=(x0 + 0.5 * span_x, y0 + 0.5 * span_y), n_shapes=n_win,
    )
    tgts = match_proposals_to_gt(polys, gt_polys, gt_cls_arr, graph["ov_ij"])
    graph["y_cls"] = tgts["y_cls"]
    graph["y_iou"] = tgts["y_iou"]
    graph["y_ov"] = tgts["y_ov"]
    return graph


# ---------------------------------------------------------------------------
# 5. Deterministic Neural Object Decoder + Optional Lightweight Suffixes
# ---------------------------------------------------------------------------


def decode_v68_objects(
    polys: list[Polygon],
    cls_probs: np.ndarray,
    iou_pred: np.ndarray,
    ov_ij: np.ndarray,
    ov_probs: np.ndarray,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    bdry_p: np.ndarray | None = None,
    bdry_s: np.ndarray | None = None,
    bdry_w: np.ndarray | None = None,
    prob: np.ndarray | None = None,
    bdry_prob_thr: float = 0.25,
    fg_thr: float = 0.45,
    keep_both_thr: float = 0.45,
    iou_min: float = 0.30,
    is_open: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Decode ``PolyBRepHeadV68`` neural outputs directly into closed, overlap-resolved CAD objects.

    Zero HGB classifiers, zero hardcoded class names. Preserves shared boundary strokes on BOTH
    adjacent objects (``strokes`` + ``shared_strokes``).
    """
    M = len(polys)
    if M == 0 or cls_probs is None or len(cls_probs) == 0:
        return []
    cp = np.asarray(cls_probs, dtype=np.float64)
    ip = np.asarray(iou_pred, dtype=np.float64).reshape(-1)
    K = int(cp.shape[1])
    names = [str(x) for x in obj_class_names] if (obj_class_names and len(obj_class_names) >= K) else (["other"] + [f"obj_{k}" for k in range(1, K)])

    p_other = np.clip(cp[:, 0], 0.0, 1.0)
    p_fg = 1.0 - p_other
    fg_sub = cp[:, 1:]
    fg_ord = np.argsort(-fg_sub, axis=1)
    best_cls = 1 + fg_ord[:, 0]
    best_p = fg_sub[np.arange(M), fg_ord[:, 0]]
    top2_cls = (1 + fg_ord[:, 1]) if fg_sub.shape[1] >= 2 else np.zeros(M, dtype=np.int64)
    top2_p = fg_sub[np.arange(M), fg_ord[:, 1]] if fg_sub.shape[1] >= 2 else np.zeros(M, dtype=np.float64)

    alive = (p_fg >= float(fg_thr)) & (ip >= float(iou_min))
    rank = p_fg * (0.40 + 0.60 * np.clip(ip, 0.0, 1.0))

    # Resolve overlapping pairs via learned antisymmetric Overlap Head (KEEP_BOTH vs A_WINS vs B_WINS)
    if ov_ij is not None and len(ov_ij) and ov_probs is not None and len(ov_probs) == len(ov_ij):
        ov_p = np.asarray(ov_probs, dtype=np.float64)
        # Process pairs in descending order of max(rank[a], rank[b]) so confident objects resolve first
        pair_rank = np.maximum(rank[ov_ij[:, 0]], rank[ov_ij[:, 1]])
        for e in np.argsort(-pair_rank).tolist():
            a, b = int(ov_ij[e, 0]), int(ov_ij[e, 1])
            if not (alive[a] and alive[b]):
                continue
            p_kb, p_a, p_b = float(ov_p[e, 0]), float(ov_p[e, 1]), float(ov_p[e, 2])
            if p_kb >= float(keep_both_thr) and p_kb >= max(p_a, p_b) * 0.85:
                continue  # Genuine 3D crossing: KEEP_BOTH!
            if abs(p_a - p_b) >= 0.05:
                loser = b if p_a > p_b else a
            else:
                loser = b if rank[a] >= rank[b] else a
            alive[loser] = False

    kept_idx = np.flatnonzero(alive)
    if not len(kept_idx):
        return []

    # Map surviving polygons -> their foreground boundary strokes & identify shared strokes (belonging to >= 2 surviving objects!)
    poly_strokes: dict[int, list[int]] = {}
    stroke_obj_cnt: dict[int, int] = {}
    if bdry_p is not None and bdry_s is not None and len(bdry_p):
        kept_set = set(kept_idx.tolist())
        p_ref = np.asarray(prob, dtype=np.float32) if prob is not None else None
        bw_arr = np.asarray(bdry_w, dtype=np.float32) if (bdry_w is not None and len(bdry_w) == len(bdry_p)) else None
        bp_l = np.asarray(bdry_p, np.int64).tolist()
        bs_l = np.asarray(bdry_s, np.int64).tolist()
        for idx_e, (pm, si) in enumerate(zip(bp_l, bs_l)):
            if pm not in kept_set:
                continue
            if p_ref is not None and (si < 0 or si >= len(p_ref) or float(p_ref[si]) < float(bdry_prob_thr)):
                continue
            if bw_arr is not None and float(bw_arr[idx_e]) < 0.03:
                continue
            poly_strokes.setdefault(pm, []).append(si)
            stroke_obj_cnt[si] = stroke_obj_cnt.get(si, 0) + 1

    # Order output deterministically by descending rank score
    kept_idx = kept_idx[np.argsort(-rank[kept_idx])]
    out: list[dict[str, Any]] = []
    for m in kept_idx.tolist():
        ck = int(best_cls[m])
        st_list = poly_strokes.get(m, [])
        sh_list = [s for s in st_list if stroke_obj_cnt.get(s, 0) >= 2]
        t2c = int(top2_cls[m])
        out.append({
            "shape_name": names[ck],
            "class_id": ck,
            "vertices": _verts2(polys[m]),
            "score": round(float(p_fg[m]), 4),
            "p_cls": round(float(best_p[m]), 4),
            "p_other": round(float(p_other[m]), 4),
            "iou": round(float(ip[m]), 4),
            "top2_name": names[t2c] if t2c > 0 else "",
            "top2_p": round(float(top2_p[m]), 4),
            "is_open": bool(is_open[m]) if (is_open is not None and m < len(is_open)) else False,
            "strokes": st_list,
            "shared_strokes": sh_list,
            "source": "openstroke68_poly",
        })
    return out


def apply_hvac_suffixes_v68(
    objs: list[dict[str, Any]],
    segs: PageSegments,
    curved: np.ndarray | None = None,
    *,
    attrs: dict | None = None,
    size_labels=(),
    include_mieng_gio: bool = True,
    elbow_angles: bool = False,
    timing_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Ultra-lightweight optional pure-geometry HVAC suffix & grille stage on top of ``decode_v68_objects``.

    Zero HGB classifiers. Only adds ``vuông tròn`` (exact V-triangle + curved-end rule), optional
    ``Elbow 45/90`` angle suffix, and sidewall/inner ``Miệng gió`` detection.
    """
    if not objs:
        return []
    from .hvac_micro import _apply_exact_v_triangle_rule, _apply_sidewall_mieng_gio

    out = [dict(o) for o in objs]
    obj_polys: list[Polygon] = []
    for o in out:
        v = o.get("vertices") or []
        pg = Polygon(np.asarray(v, float)).buffer(0) if len(v) >= 3 else Polygon()
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda q: q.area)
        obj_polys.append(pg)

    cur_arr = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(len(segs.shape_offsets) - 1, dtype=bool)

    t0 = time.perf_counter()
    n_vt = _apply_exact_v_triangle_rule(out, segs, pre_polys=obj_polys)
    hf._tag_square_to_round(out, segs, cur_arr, pre_polys=obj_polys)
    if elbow_angles:
        for o, pg in zip(out, obj_polys):
            if o.get("shape_name") in ("Elbow", "Elbow vuông") and not pg.is_empty:
                ang = _estimate_elbow_angle_deg(pg)
                if ang is not None:
                    o["shape_name"] = f"{o['shape_name']} {ang}"
    if timing_out is not None:
        timing_out.append({
            "stage": "Hậu tố hình học (V-tri + Vuông-tròn)",
            "kind": "logic",
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"{n_vt} V-tri",
        })

    if include_mieng_gio:
        t1 = time.perf_counter()
        out, obj_polys, sw_mg = _apply_sidewall_mieng_gio(
            out, obj_polys, [], np.zeros((0, 0), np.float32), np.zeros(0, bool), include_mieng_gio=True,
        )
        dampers = hf.detect_inner_mieng_gio(out, segs, attrs=attrs, size_labels=size_labels, pre_polys=obj_polys)
        n_mg = sum(1 for o in out if o.get("shape_name") == "Miệng gió")
        if dampers:
            n_mg += len(dampers)
            out.extend(dampers)
        if sw_mg:
            n_mg += len(sw_mg)
            out.extend(sw_mg)
        if timing_out is not None:
            timing_out.append({
                "stage": "Phát hiện Miệng gió (hình học)",
                "kind": "logic",
                "ms": round((time.perf_counter() - t1) * 1000.0, 2),
                "detail": f"{n_mg} MG",
            })
    return out


# ---------------------------------------------------------------------------
# 6. Exact Closed-Polygon Evaluator (POLY50 & POLY75, Dynamic K Classes)
# ---------------------------------------------------------------------------


def eval_poly_v68_counts(
    pred_objs: list[dict[str, Any]],
    gt_polys: list[Polygon | None],
    gt_cls: np.ndarray,
    gt_any_red: np.ndarray | None,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    by_class: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-to-1 greedy polygon evaluation returning ``(counts_50, counts_75, counts_nocls50)``.

    Each count vector is ``[tp, n_pred, n_gt]`` float64. Works dynamically for ANY ``obj_class_names``.
    """
    names = [str(x) for x in obj_class_names]
    low = {n.lower(): i for i, n in enumerate(names)}
    red_pair = {low.get("concentric reducer", -1), low.get("eccentric reducer", -1)} - {-1}

    pp, pc = [], []
    for o in pred_objs:
        v = o.get("vertices") or []
        if len(v) < 3:
            continue
        ck = int(o.get("class_id") or 0)
        if ck <= 0:
            ck, _ = map_gt_poly_name(o.get("shape_name") or "", names)
        if ck <= 0 or ck >= len(names):
            continue
        pg = Polygon(np.asarray(v, float)).buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda q: q.area)
        if pg.geom_type == "Polygon" and pg.area > 0:
            pp.append(pg)
            pc.append(ck)

    gp, gc, ga = [], [], []
    any_arr = np.asarray(gt_any_red, dtype=bool) if gt_any_red is not None else np.zeros(len(gt_polys), dtype=bool)
    for i, g in enumerate(gt_polys):
        c = int(gt_cls[i]) if i < len(gt_cls) else 0
        if g is None or c <= 0 or c >= len(names):
            continue
        gp.append(g)
        gc.append(c)
        ga.append(bool(any_arr[i]) if i < len(any_arr) else False)

    def _match(iou_thr: float, check_cls: bool):
        tp = 0
        tp_cls: dict[int, int] = {}
        if pp and gp:
            tr = shapely.STRtree(gp)
            pairs = []
            for pi, p1 in enumerate(pp):
                for gi in tr.query(p1, predicate="intersects"):
                    gi = int(gi)
                    if check_cls and pc[pi] != gc[gi] and not (ga[gi] and pc[pi] in red_pair):
                        continue
                    ia = float(p1.intersection(gp[gi]).area)
                    u = ia / max(float(p1.area) + float(gp[gi].area) - ia, 1e-9)
                    if u >= iou_thr:
                        pairs.append((u, pi, gi))
            pairs.sort(reverse=True)
            up, ug = set(), set()
            for _, pi, gi in pairs:
                if pi in up or gi in ug:
                    continue
                up.add(pi)
                ug.add(gi)
                tp += 1
                if check_cls:
                    c_g = gc[gi]
                    tp_cls[c_g] = tp_cls.get(c_g, 0) + 1
        return np.array([tp, len(pp), len(gp)], dtype=np.float64), tp_cls

    c50, tp_cls50 = _match(0.50, True)
    c75, _ = _match(0.75, True)
    cnc, _ = _match(0.50, False)

    if by_class is not None:
        for k in range(1, len(names)):
            cn = names[k]
            pr_k = sum(1 for c in pc if c == k)
            gt_k = sum(1 for c in gc if c == k)
            tp_k = tp_cls50.get(k, 0)
            by_class[cn] = by_class.get(cn, np.zeros(3, dtype=np.float64)) + np.array([tp_k, pr_k, gt_k], dtype=np.float64)

    return c50, c75, cnc


__all__ = [
    "POLY_GEO_DIM",
    "POLY_ADJ_DIM",
    "POLY_OV_SYM_DIM",
    "POLY_OV_ANTI_DIM",
    "POLY_OV_DIM",
    "POLY_ROI_N",
    "map_gt_poly_name",
    "load_gt_polygons",
    "csr_to_polygons",
    "propose_closed_polygons",
    "build_poly_brep_graph",
    "match_proposals_to_gt",
    "build_page_poly68_cache",
    "load_or_build_poly68_cache",
    "extract_window_poly68",
    "build_training_window_poly_data",
    "decode_v68_objects",
    "apply_hvac_suffixes_v68",
    "eval_poly_v68_counts",
]
