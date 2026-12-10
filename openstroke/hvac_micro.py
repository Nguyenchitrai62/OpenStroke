"""Torch-free CPU Micro-Model HVAC Post-Processing Pipeline (v3.1).

Replaces ~1,100 lines of brittle hand-crafted post-processing heuristics with compact,
calibrated CPU micro-models trained strictly on Train-188 (zero Val-13 leakage):

Engines:
  - ``micro_2m`` / ``micro_v3`` (Recommended — Micro-Suite v3.1 Champion):
      ``F261`` dangling-degree-1 hysteresis bridge promotion (LIVE only)
      -> Deterministic CAD candidates (``priority_candidates`` + ``_split_tangent_seams``)
      -> ``M3_v3.1`` (3-HGB 63f with live-matched ``SCALE_REL_6`` + clean v10 V-triangle labels; 0/13 OOD collapse)
      -> ``M4`` (2-HGB 34f Overlap Resolver / NMS: KEEP_BOTH 3D crossings vs suppress duplicates)
      -> ``M6_OpenRescuer`` (2-HGB 26f Open-End Duct & Reducer Rescuer on still-uncovered raw strokes ONLY)
      -> ``M5_v3.1`` (Late-Stage 32f Post-NMS Object-Graph + V-fan/X-riser Class Refiner, alpha=0.25)
      -> Exact corner-to-apex V-triangle Square-to-Round rule + inner Miệng gió

  - ``micro_4m`` (Full 4-micro-model pipeline — zero hand-coded gap/merge/NMS rules):
      ``M1`` (22f Gap & Dash Linker) -> Thin planar CAD cycles -> ``M2`` (28f Pairwise Face Merger)
      -> ``M3a`` (63f Classifier) -> ``M4`` (Overlap Resolver / NMS) -> Thin display tagging

Every call optionally populates ``timing_out`` with per-stage dicts
``{"stage": str, "kind": "model" | "logic", "ms": float, "detail": str}``
so console logs and the viewer display exact CPU model vs CAD geometry logic timings.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

from . import hvac_faces as hf
from .hvac_cycles import elementary_chains, extract_t1_and_t2_cycles
from .objects import assign_objects

CLASSES = hf.CLASSES
M1_MAX_DIST = 12.5
SNAP = hf.SNAP

M1_FEATURES = (
    "dist", "log_dist", "perp_u", "perp_v", "max_perp",
    "cos_ub", "cos_vb", "cos_uv", "angle_turn_deg", "arc_sym_deg",
    "is_curved_u", "is_curved_v", "smooth_u", "smooth_v",
    "log_clen_u", "log_clen_v", "min_clen", "len_ratio",
    "same_dir_cap", "cross_hits", "gap_to_min_clen", "ortho_touch_any",
)

M2_FEATURES = (
    "log_a1", "log_a2", "area_ratio", "log_au",
    "shared_len", "shared_frac_1", "shared_frac_2",
    "rf1", "rf2", "rfu", "rf_gain",
    "hf1", "hf2", "hfu", "hf_gain",
    "crn1", "crn2", "crnu",
    "rcrn1", "rcrn2", "rcrnu",
    "asp1", "asp2", "aspu",
    "ss_ratio", "axis_cos",
    "sh_is_short_a", "sh_is_short_b",
)

M4_FEATURES = (
    "ioa_a", "ioa_b", "iou", "log_area_a", "log_area_b", "area_ratio",
    "cls_a", "cls_b", "same_cls", "prob_a", "prob_b", "prob_diff",
    "axis_cos", "ss_ratio", "rf_a", "rf_b", "hf_a", "hf_b",
    "crn_a", "crn_b", "is_nested", "both_duct", "both_elbow", "shared_bdry_frac",
)

M4_V2_FEATURES = (
    "ioa_a", "ioa_b", "iou", "log_area_a", "log_area_b", "area_ratio", "area_diff_log",
    "cls_a", "cls_b", "same_cls",
    "pfg_a", "pfg_b", "pfg_diff",
    "top1_a", "top1_b", "margin_a", "margin_b",
    "axis_cos", "ss_ratio", "asp_a", "asp_b",
    "rf_a", "rf_b", "hf_a", "hf_b",
    "crn_a", "crn_b", "rcrn_a", "rcrn_b",
    "is_nested", "is_crossing_ortho", "both_duct", "both_elbow", "shared_bdry_frac",
)

M5_FEATURES = (
    "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p_fg", "margin", "entropy",
    "log_area", "log_short", "log_long", "aspect", "rect_fill", "hull_fill",
    "corners", "right_corners", "arc_share", "all_ink_in_ratio", "has_v_crease",
    "cc_size", "cc_max_aspect", "n_touch_fg", "n_end_caps_matched", "end_width_ratio", "sidewall_wider_parallel",
)

M5_V3_FEATURES = (
    "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p_fg", "margin", "entropy",
    "log_area", "log_short", "log_long", "aspect", "rect_fill", "hull_fill",
    "corners", "right_corners", "arc_share", "all_ink_in_ratio", "has_v_crease",
    "free_end_unpicked_log", "unpicked_ink_in_ratio",
    "cc_size", "cc_max_aspect", "n_touch_fg", "n_end_caps_matched", "end_width_ratio", "sidewall_wider_parallel",
    "v_fan_ratio", "x_diag_ratio",
)

M6_OPEN_FEATURES = (
    "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p_fg", "margin",
    "log_area", "log_short", "log_long", "aspect", "rect_fill", "hull_fill",
    "corners", "all_ink_in_ratio", "picked_ink_in_ratio",
    "mouth_to_p90", "u_dot_v", "unp_cov", "virt_frac", "pk_bdry_frac", "n_touch_acc", "touch_wm",
)

_COL63 = {n: i for i, n in enumerate(hf.FEATURES_63)}
_M5_GEOM_IDX = [
    _COL63["log_area"], _COL63["log_short"], _COL63["log_long"], _COL63["aspect"],
    _COL63["rect_fill"], _COL63["hull_fill"], _COL63["corners"], _COL63["right_corners"],
    _COL63["arc_share"], _COL63["all_ink_in_ratio"], _COL63["has_v_crease"],
]
_M5_V3_GEOM_IDX = _M5_GEOM_IDX + [_COL63["free_end_unpicked_log"], _COL63["unpicked_ink_in_ratio"]]
_M6_GEOM_IDX = [
    _COL63["log_area"], _COL63["log_short"], _COL63["log_long"], _COL63["aspect"],
    _COL63["rect_fill"], _COL63["hull_fill"], _COL63["corners"],
    _COL63["all_ink_in_ratio"], _COL63["picked_ink_in_ratio"],
]


def load_micro_suite(path: str | Path) -> dict[str, Any]:
    """Load the unified CPU micro-model suite bundle (``hvac_micro_suite.joblib``) once."""
    import joblib

    p = Path(path)
    suite = joblib.load(p)
    if not isinstance(suite, dict) or ("m3_pc_v3" not in suite and "m3_pc_v2" not in suite and "m3a_pass1" not in suite):
        raise ValueError(f"{p}: invalid micro-model suite bundle")
    suite = dict(suite)
    suite["_path"] = str(p)
    suite["_size_mb"] = round(p.stat().st_size / (1024 * 1024), 2)
    return suite


# ---------------------------------------------------------------------------
# Thin CAD geometry helpers
# ---------------------------------------------------------------------------
def _poly_stats(poly: Polygon) -> tuple[float, float, float, float, float, float, int, int, np.ndarray]:
    a = max(float(poly.area), 1e-9)
    per = max(float(poly.exterior.length), 1e-9)
    mrr = poly.minimum_rotated_rectangle
    ma = max(float(mrr.area), 1e-9)
    rf = min(1.0, a / ma)
    ha = max(float(poly.convex_hull.area), 1e-9)
    hf_val = min(1.0, a / ha)
    ls, ss, ax = hf._mrr_axes(poly)
    simp = shapely.simplify(poly, max(0.35, 0.04 * ss))
    if simp.geom_type == "MultiPolygon":
        simp = max(simp.geoms, key=lambda q: q.area)
    coords = np.asarray(simp.exterior.coords, dtype=np.float64)[:-1] if simp.geom_type == "Polygon" else np.zeros((0, 2))
    crn = len(coords)
    rcrn = 0
    if crn >= 3:
        e1 = np.roll(coords, -1, axis=0) - coords
        e0 = coords - np.roll(coords, 1, axis=0)
        l1 = np.hypot(e1[:, 0], e1[:, 1])
        l0 = np.hypot(e0[:, 0], e0[:, 1])
        ok = (l1 > 1e-6) & (l0 > 1e-6)
        if ok.any():
            cos_a = np.abs(np.sum(e0[ok] * e1[ok], axis=1) / (l0[ok] * l1[ok]))
            rcrn = int(np.sum(cos_a <= 0.18))
    return a, per, rf, hf_val, float(ss), float(ls), crn, rcrn, np.asarray(ax, dtype=np.float64)


def _safe_poly(g) -> Polygon | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = g.buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    if g.geom_type == "Polygon" and float(g.area) >= 0.5:
        return g
    return None


# ---------------------------------------------------------------------------
# M1: Gap & Dash Linker
# ---------------------------------------------------------------------------
def _extract_open_endpoints(segs, picked: np.ndarray, curved: np.ndarray):
    m = picked[segs.owner]
    if not m.any():
        return None
    own = segs.owner[m]
    sseg = segs.seg[m]
    raw_chains = hf._chains(sseg, own)
    brk = np.r_[True, (own[1:] != own[:-1]) | (np.abs(sseg[1:, :2] - sseg[:-1, 2:]).max(1) > 1e-6)]
    c_flag = curved[own[np.flatnonzero(brk)]] if curved is not None else np.zeros(len(raw_chains), dtype=bool)
    chains, curved_chain = hf._merged_chains(raw_chains, c_flag)
    if not len(chains):
        return None
    clens = shapely.length(chains)

    pts, dirs, owner_c, clen_ep, ep_curv, ep_smooth = [], [], [], [], [], []
    for i in np.flatnonzero(clens >= hf.END_MIN):
        xy = np.asarray(chains[i].coords, dtype=np.float64)
        if len(xy) < 2:
            continue
        is_c = bool(curved_chain[i])
        for at_start in (True, False):
            a = xy[0] if at_start else xy[-1]
            u = hf._end_dir(xy, at_start, min_chord=1.0)
            if u is not None:
                sm = is_c or (len(xy) >= 4 and hf._is_smooth_curve_end(xy, at_start))
                pts.append(a)
                dirs.append(u)
                owner_c.append(int(i))
                clen_ep.append(float(clens[i]))
                ep_curv.append(is_c)
                ep_smooth.append(bool(sm))
    if len(pts) < 2:
        return None

    pts_arr = np.asarray(pts, dtype=np.float64)
    dirs_arr = np.asarray(dirs, dtype=np.float64)
    owner_arr = np.asarray(owner_c, dtype=np.int64)
    clen_arr = np.asarray(clen_ep, dtype=np.float64)
    curv_arr = np.asarray(ep_curv, dtype=bool)
    smooth_arr = np.asarray(ep_smooth, dtype=bool)

    ctree = shapely.STRtree(chains)
    ep_geoms = shapely.points(pts_arr)
    closed = np.zeros(len(pts_arr), dtype=bool)
    for k in range(len(pts_arr)):
        c_own = int(owner_arr[k])
        for ci in ctree.query(ep_geoms[k], predicate="dwithin", distance=1.0):
            if int(ci) != c_own:
                closed[k] = True
                break
    open_idx = np.flatnonzero(~closed)
    if len(open_idx) < 2:
        return None
    return {
        "chains": chains,
        "ctree": ctree,
        "pts": pts_arr[open_idx],
        "dirs": dirs_arr[open_idx],
        "owner_c": owner_arr[open_idx],
        "clen": clen_arr[open_idx],
        "curv": curv_arr[open_idx],
        "smooth": smooth_arr[open_idx],
    }


def propose_gap_links(segs, picked: np.ndarray, curved: np.ndarray, max_dist: float = M1_MAX_DIST):
    ep = _extract_open_endpoints(segs, picked, curved)
    if ep is None:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0, len(M1_FEATURES)), dtype=np.float32)

    pts, dirs, owner_c, clen = ep["pts"], ep["dirs"], ep["owner_c"], ep["clen"]
    curv, smooth, ctree = ep["curv"], ep["smooth"], ep["ctree"]

    kdt = cKDTree(pts)
    cand_pairs = kdt.query_pairs(r=max_dist, output_type="ndarray")
    if not len(cand_pairs):
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0, len(M1_FEATURES)), dtype=np.float32)

    pairs_xy, rows = [], []
    for i, j in cand_pairs:
        i, j = int(i), int(j)
        if owner_c[i] == owner_c[j]:
            continue
        p0, p1 = pts[i], pts[j]
        dv = p1 - p0
        d = float(np.hypot(dv[0], dv[1]))
        if d < 0.35 or d > max_dist:
            continue
        b = dv / d
        u, v = dirs[i], dirs[j]
        cos_ub = float(u @ b)
        cos_vb = float(v @ (-b))
        cos_uv = float(u @ v)
        if cos_ub < -0.15 and cos_vb < -0.15:
            continue

        perp_u = abs(float(dv[0] * (-u[1]) + dv[1] * u[0]))
        perp_v = abs(float((-dv[0]) * (-v[1]) + (-dv[1]) * v[0]))
        max_perp = max(perp_u, perp_v)
        turn_deg = math.degrees(math.acos(max(-1.0, min(1.0, -cos_uv))))
        ang_ub = math.degrees(math.acos(max(-1.0, min(1.0, cos_ub))))
        ang_vb = math.degrees(math.acos(max(-1.0, min(1.0, cos_vb))))
        arc_sym = abs(ang_ub - ang_vb)
        same_dir_cap = float((abs(cos_uv) >= 0.85) and (abs(cos_ub) <= 0.35) and (abs(cos_vb) <= 0.35))

        line_g = LineString([p0, p1])
        hits = ctree.query(line_g, predicate="intersects")
        cross_hits = sum(1 for h in hits if int(h) not in (int(owner_c[i]), int(owner_c[j])))
        cmin = min(float(clen[i]), float(clen[j]))
        cmax = max(float(clen[i]), float(clen[j]))
        ortho_touch = float(abs(cos_uv) <= 0.25 and max(cos_ub, cos_vb) >= 0.65)

        pairs_xy.append([p0[0], p0[1], p1[0], p1[1]])
        rows.append([
            d, math.log1p(d), perp_u, perp_v, max_perp,
            cos_ub, cos_vb, cos_uv, turn_deg, arc_sym,
            float(curv[i]), float(curv[j]), float(smooth[i]), float(smooth[j]),
            math.log1p(float(clen[i])), math.log1p(float(clen[j])), cmin, cmin / max(cmax, 1e-6),
            same_dir_cap, float(min(cross_hits, 8)), d / max(cmin, 1.0), ortho_touch,
        ])

    if not rows:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0, len(M1_FEATURES)), dtype=np.float32)
    return np.asarray(pairs_xy, dtype=np.float64), np.asarray(rows, dtype=np.float32)


def select_m1_bridges(pairs_xy: np.ndarray, probs: np.ndarray, thr: float = 0.45) -> list[LineString]:
    if not len(pairs_xy):
        return []
    keep = np.flatnonzero(probs >= thr)
    if not len(keep):
        return []
    order = keep[np.argsort(-probs[keep])]
    deg: dict[tuple[int, int], int] = {}
    bridges: list[LineString] = []
    for k in order.tolist():
        ax, ay, bx, by = float(pairs_xy[k, 0]), float(pairs_xy[k, 1]), float(pairs_xy[k, 2]), float(pairs_xy[k, 3])
        ka = (int(round(ax / 0.8)), int(round(ay / 0.8)))
        kb = (int(round(bx / 0.8)), int(round(by / 0.8)))
        if deg.get(ka, 0) >= 1 or deg.get(kb, 0) >= 1:
            continue
        deg[ka] = deg.get(ka, 0) + 1
        deg[kb] = deg.get(kb, 0) + 1
        bridges.append(LineString([(ax, ay), (bx, by)]))
    return bridges


def build_atomic_faces(segs, picked: np.ndarray, curved: np.ndarray, bridges: list[LineString]) -> list[Polygon]:
    """Pure CAD endpoint-topology face extraction (ZERO merge_slivers / symbol_triangles heuristics)."""
    m = picked[segs.owner]
    if not m.any():
        return []
    own = segs.owner[m]
    sseg = segs.seg[m]

    chains = elementary_chains(sseg, own, curved_shape=curved)
    for b in bridges:
        bxy = np.asarray(b.coords, dtype=np.float64)
        chains.append((bxy, -1, False))

    raw_faces: list[Polygon] = []
    for item in hf.item_faces(segs, picked):
        f = item[0] if isinstance(item, tuple) else item
        p = _safe_poly(f)
        if p is not None and 2.0 <= p.area <= 250000.0:
            raw_faces.append(p)

    t1_faces, t2_faces = extract_t1_and_t2_cycles(
        chains, ep_snap=0.25, free_snap=SNAP, min_area=hf.MIN_AREA, max_halfedge_steps=512
    )
    for f in t2_faces + t1_faces:
        p = _safe_poly(f)
        if p is not None and 2.0 <= p.area <= 250000.0:
            raw_faces.append(p)
    if not raw_faces:
        return []

    raw_faces.sort(key=lambda q: q.area)
    kept: list[Polygon] = []
    areas: list[float] = []
    for f in raw_faces:
        fa = float(f.area)
        dup = False
        for k in range(len(kept) - 1, -1, -1):
            if areas[k] < 0.85 * fa:
                break
            kb, fb = kept[k].bounds, f.bounds
            if kb[2] < fb[0] or kb[0] > fb[2] or kb[3] < fb[1] or kb[1] > fb[3]:
                continue
            ia = float(f.intersection(kept[k]).area)
            if ia / max(fa + areas[k] - ia, 1e-9) >= 0.90:
                dup = True
                break
        if not dup:
            kept.append(f)
            areas.append(fa)
    return kept


# ---------------------------------------------------------------------------
# M2: Fast Pairwise Face Merger
# ---------------------------------------------------------------------------
def propose_merge_pairs(faces: list[Polygon], max_area_u: float = 25000.0):
    n = len(faces)
    if n < 2:
        return [], np.zeros((0, len(M2_FEATURES)), dtype=np.float32)

    stats = [_poly_stats(f) for f in faces]
    arr = np.asarray(faces, dtype=object)
    tree = shapely.STRtree(arr)
    ai, bi = tree.query(arr, predicate="dwithin", distance=0.45)
    mk = ai < bi
    ai, bi = ai[mk], bi[mk]
    if not len(ai):
        return [], np.zeros((0, len(M2_FEATURES)), dtype=np.float32)

    ext_lines = [f.exterior for f in faces]
    ext_bufs = [e.buffer(0.25, quad_segs=2) for e in ext_lines]

    pairs: list[tuple[int, int, Polygon]] = []
    rows: list[list[float]] = []
    for i, j in zip(ai.tolist(), bi.tolist()):
        a1, per1, rf1, hf1, ss1, ls1, crn1, rcrn1, ax1 = stats[i]
        a2, per2, rf2, hf2, ss2, ls2, crn2, rcrn2, ax2 = stats[j]
        if a1 + a2 > max_area_u:
            continue
        sh = float(ext_bufs[i].intersection(ext_lines[j]).length)
        if sh < 0.40:
            continue
        fa, fb = faces[i], faces[j]
        inter_a = float(fa.intersection(fb).area)
        if inter_a > 0.20 * min(a1, a2):
            continue
        u_raw = shapely.union(fa, fb)
        if u_raw.geom_type != "Polygon":
            u_raw = shapely.union_all([fa.buffer(0.08, join_style="mitre"), fb.buffer(0.08, join_style="mitre")]).buffer(-0.08, join_style="mitre")
        u = _safe_poly(u_raw)
        if u is None:
            continue
        au, _, rfu, hfu, ssu, lsu, crnu, rcrnu, _ = _poly_stats(u)
        if au < 0.90 * (a1 + a2 - inter_a):
            continue
        if a1 < a2:
            i, j = j, i
            a1, per1, rf1, hf1, ss1, ls1, crn1, rcrn1, ax1, a2, per2, rf2, hf2, ss2, ls2, crn2, rcrn2, ax2 = (
                a2, per2, rf2, hf2, ss2, ls2, crn2, rcrn2, ax2, a1, per1, rf1, hf1, ss1, ls1, crn1, rcrn1, ax1
            )
        ax_cos = abs(float(ax1 @ ax2))
        sh_short_a = float(abs(sh - ss1) <= 0.30 * max(ss1, 1.0))
        sh_short_b = float(abs(sh - ss2) <= 0.30 * max(ss2, 1.0))
        rows.append([
            math.log1p(a1), math.log1p(a2), a2 / max(a1, 1e-6), math.log1p(au),
            sh, sh / max(per1, 1e-6), sh / max(per2, 1e-6),
            rf1, rf2, rfu, rfu - max(rf1, rf2),
            hf1, hf2, hfu, hfu - max(hf1, hf2),
            float(crn1), float(crn2), float(crnu),
            float(rcrn1), float(rcrn2), float(rcrnu),
            ls1 / max(ss1, 1e-6), ls2 / max(ss2, 1e-6), lsu / max(ssu, 1e-6),
            min(ss1, ss2) / max(ss1, ss2, 1e-6), ax_cos,
            sh_short_a, sh_short_b,
        ])
        pairs.append((i, j, u))

    if not rows:
        return [], np.zeros((0, len(M2_FEATURES)), dtype=np.float32)
    return pairs, np.asarray(rows, dtype=np.float32)


def merge_diagonal_miter_candidates(faces: list[Polygon]) -> tuple[list[Polygon], int]:
    """Stage 1.5 Candidate Hygiene & Diagonal-Miter Merger (pure geometry, zero class hardcoding).

    1. Deduplicates near-identical duplicate polygons (``IoU >= 0.92``) so duplicate faces never
       mutually saturate ``shared_frac = 1.50`` in Stage 3 ``face_features``.
    2. When CAD draws a 45-deg diagonal turning-vane spine across a mitered square elbow, Stage 1
       ``priority_candidates`` can either split the square into two symmetric non-rectangular halves
       (right trapezoids / triangles, ``rf < 0.78``, optionally flanking one thin diagonal strip
       ``area <= 25, asp >= 2.2``) OR emit BOTH the intact enclosing square AND its two nested
       diagonal halves. In the second case, leaving the nested halves in ``faces`` poisons the intact
       square's ``shared_frac -> 1.50`` so ``M3`` drops it.
       - If no intact enclosing polygon exists: replaces ``(a, b[, strip])`` with its crisp union ``u``.
       - If an intact enclosing polygon ``hj`` already exists (``IoU >= 0.88``): drops the redundant
         nested halves ``(a, b[, strip])``, and if ``u`` preserves a genuine 5..6-corner inner throat
         notch that a 4-corner ``hj`` swallowed (``area(u) < 0.985 * area(hj)``), replaces ``hj``
         with ``u`` so the true L-notched outline reaches ``M3``/``M5``.
    """
    n_f = len(faces)
    if n_f < 2:
        return faces, 0

    # Step 1: Exact duplicate polygon deduplication (IoU >= 0.92), keeping cleaner ring
    arr0 = np.asarray(faces, dtype=object)
    a0 = shapely.area(arr0)
    tr0 = shapely.STRtree(arr0)
    ai0, bi0 = tr0.query(arr0, predicate="intersects")
    mk0 = ai0 < bi0
    dup_drop: set[int] = set()
    for i0, j0 in zip(ai0[mk0].tolist(), bi0[mk0].tolist()):
        if i0 in dup_drop or j0 in dup_drop:
            continue
        ai_v, aj_v = float(a0[i0]), float(a0[j0])
        if not (0.85 * ai_v <= aj_v <= 1.18 * ai_v):
            continue
        ia0 = float(faces[i0].intersection(faces[j0]).area)
        if ia0 / max(ai_v + aj_v - ia0, 1e-9) >= 0.92:
            ci0 = len(faces[i0].exterior.coords)
            cj0 = len(faces[j0].exterior.coords)
            dup_drop.add(i0 if cj0 < ci0 else j0)
    if dup_drop:
        faces = [f for idx0, f in enumerate(faces) if idx0 not in dup_drop]
    n_dup = len(dup_drop)

    n_f = len(faces)
    if n_f < 2:
        return faces, n_dup

    f_arr = np.asarray(faces, dtype=object)
    f_areas = shapely.area(f_arr)
    el_cand = np.flatnonzero((f_areas >= 25.0) & (f_areas <= 3500.0))
    if len(el_cand) < 2:
        return faces, n_dup

    el_arr = f_arr[el_cand]
    el_mrr_a = shapely.area(shapely.minimum_rotated_rectangle(el_arr))
    rf_ok = (f_areas[el_cand] / np.maximum(el_mrr_a, 1e-9)) < 0.78
    if int(rf_ok.sum()) < 2:
        return faces, n_dup
    el_cand = el_cand[rf_ok]

    el_arr = f_arr[el_cand]
    el_hull_a = shapely.area(shapely.convex_hull(el_arr))
    hf_ok = (f_areas[el_cand] / np.maximum(el_hull_a, 1e-9)) >= 0.92
    if int(hf_ok.sum()) < 2:
        return faces, n_dup
    el_cand = el_cand[hf_ok]

    el_simps = hf._bulk_ring_coords(shapely.simplify(f_arr[el_cand], 0.5))
    keep_el: list[int] = []
    for fi, v in zip(el_cand.tolist(), el_simps):
        nc = len(v)
        if not (3 <= nc <= 6):
            continue
        if nc == 4 and hf._taper(v)[2] >= 4:
            continue
        keep_el.append(fi)
    if len(keep_el) < 2:
        return faces, n_dup

    el_idx = np.asarray(keep_el, dtype=np.int64)
    el_sub_arr = f_arr[el_idx]
    el_tree = shapely.STRtree(el_sub_arr)

    # 1) Direct adjacent pairs among non-rectangular half candidates
    ai, bi = el_tree.query(el_sub_arr, predicate="dwithin", distance=0.50)
    mk = ai < bi
    pair_strip: dict[tuple[int, int], int] = {}
    for p_a, p_b in zip(ai[mk].tolist(), bi[mk].tolist()):
        fa_i, fb_i = int(el_idx[p_a]), int(el_idx[p_b])
        pair_strip[(min(fa_i, fb_i), max(fa_i, fb_i))] = -1

    # 2) Optional thin diagonal turning-vane strips bridging >= 2 half candidates (spatial filter FIRST!)
    vane_cand = np.flatnonzero((f_areas >= 1.0) & (f_areas <= 25.0))
    if len(vane_cand):
        vi_q, ei_q = el_tree.query(f_arr[vane_cand], predicate="dwithin", distance=0.60)
        if len(vi_q):
            vane_adj: dict[int, list[int]] = {}
            for vl, el_l in zip(vi_q.tolist(), ei_q.tolist()):
                vane_adj.setdefault(int(vane_cand[vl]), []).append(int(el_idx[el_l]))
            cand_strips = [s_i for s_i, hs in vane_adj.items() if len(set(hs)) >= 2]
            if cand_strips:
                cs_arr = f_arr[np.asarray(cand_strips, dtype=np.int64)]
                cs_mrrs = shapely.minimum_rotated_rectangle(cs_arr)
                cs_simps = hf._bulk_ring_coords(shapely.simplify(cs_arr, 0.5))
                for s_i, vm, sv in zip(cand_strips, cs_mrrs, cs_simps):
                    if len(sv) not in (3, 4):
                        continue
                    ls_s, ss_s, _ = hf._mrr_axes_from_rect(vm)
                    if ls_s / max(ss_s, 1e-6) < 2.2:
                        continue
                    hs_s = sorted(set(vane_adj[s_i]))
                    for ka in range(len(hs_s)):
                        for kb in range(ka + 1, len(hs_s)):
                            key_ab = (hs_s[ka], hs_s[kb])
                            if key_ab not in pair_strip or float(faces[hs_s[ka]].distance(faces[hs_s[kb]])) > 0.20:
                                pair_strip[key_ab] = s_i

    if not pair_strip:
        return faces, n_dup

    full_tree = None
    cands: list[tuple[float, int, int, int, Polygon, int, bool]] = []
    for (a_i, b_i), s_i in pair_strip.items():
        aa, ab = float(f_areas[a_i]), float(f_areas[b_i])
        ra = aa / max(ab, 1e-9)
        if not (0.72 <= ra <= 1.38):
            continue
        fa, fb = faces[a_i], faces[b_i]
        if float(fa.intersection(fb).area) >= 0.15 * min(aa, ab):
            continue
        min_per = min(float(fa.length), float(fb.length))
        if s_i < 0:
            seam_geom = fa.boundary.intersection(fb.buffer(0.45, quad_segs=2))
            if float(seam_geom.length) < 0.22 * min_per:
                continue
            seam_dir = hf._shared_dir(seam_geom)
            parts_u = [fa, fb]
        else:
            sb = faces[s_i].buffer(0.45, quad_segs=2)
            sg_a = fa.boundary.intersection(sb)
            sa = float(sg_a.length)
            sb_l = float(fb.boundary.intersection(sb).length)
            if min(sa, sb_l) < 0.20 * min_per:
                continue
            seam_dir = hf._shared_dir(sg_a)
            parts_u = [fa, faces[s_i], fb]
        if seam_dir is None:
            continue
        u = _safe_poly(
            shapely.union_all([p.buffer(0.15, join_style="mitre") for p in parts_u]).buffer(-0.15, join_style="mitre")
        )
        if u is None:
            continue
        ua = float(u.area)
        if not (55.0 <= ua <= 7000.0):
            continue
        crn_u = hf._corners(u)
        if crn_u not in (4, 5, 6):
            continue
        mrr_u = u.minimum_rotated_rectangle
        rfill = ua / max(float(mrr_u.area), 1e-9)
        ls_u, ss_u, ax_u = hf._mrr_axes_from_rect(mrr_u)
        if rfill < 0.88 or (ls_u / max(ss_u, 1e-9)) > 1.25:
            continue
        # Require genuine ~45-deg diagonal seam (25..65 deg to union MRR axes; excludes 0/90-deg flange seams)
        d_diag = abs(float(seam_dir @ ax_u))
        if not (0.42 <= d_diag <= 0.91):
            continue
        if full_tree is None:
            full_tree = shapely.STRtree(f_arr)
        dup_hj = -1
        for hj in full_tree.query(u, predicate="intersects"):
            hj = int(hj)
            if hj in (a_i, b_i, s_i):
                continue
            ha = float(f_areas[hj])
            if 0.80 * ua <= ha <= 1.25 * ua:
                ia = float(u.intersection(faces[hj]).area)
                if ia / max(ua + ha - ia, 1e-9) >= 0.88:
                    dup_hj = hj
                    break
        replace_hj = False
        if dup_hj >= 0:
            # Prefer u over hj ONLY when u preserves a genuine 5..6-corner inner throat notch
            # that a 4-corner outer square hj swallowed (area(u) < 0.985 * area(hj)).
            if crn_u in (5, 6) and hf._corners(faces[dup_hj]) == 4 and ua < 0.985 * float(f_areas[dup_hj]):
                replace_hj = True
        cands.append((rfill, a_i, b_i, s_i, u, dup_hj, replace_hj))

    if not cands:
        return faces, n_dup

    used: set[int] = set()
    new_u: list[Polygon] = []
    n_act = 0
    for _, a_i, b_i, s_i, u, dup_hj, replace_hj in sorted(cands, key=lambda t: -t[0]):
        if a_i in used or b_i in used or (s_i >= 0 and s_i in used):
            continue
        if dup_hj >= 0 and dup_hj in used:
            continue
        used.add(a_i)
        used.add(b_i)
        if s_i >= 0:
            used.add(s_i)
        if dup_hj < 0:
            new_u.append(u)
            n_act += 1
        elif replace_hj:
            used.add(dup_hj)
            new_u.append(u)
            n_act += 1
        else:
            # Keep existing intact hj, drop redundant nested halves (a_i, b_i[, s_i])!
            n_act += 1

    if not used:
        return faces, n_dup
    return [f for i, f in enumerate(faces) if i not in used] + new_u, n_act + n_dup


def bridge_thin_end_flanges(
    faces: list[Polygon],
    segs,
    picked: np.ndarray,
    *,
    max_gap: float = 2.2,
    return_ext_seam: bool = False,
) -> tuple[list[Polygon], int] | tuple[list[Polygon], int, dict[int, float]]:
    """Stage 1.5b: Extend crisp 4-corner rectangular Duct candidates across a thin full-width
    damper/flange gap (``0.20 <= gap <= min(max_gap, 0.30 * w)``) to meet a facing fitting
    (e.g. ``Chân rẽ vuông tròn`` / ``Reducer`` / ``Duct``) flush, when picked side-wall strokes
    already span both sides of the gap.

    Also absorbs tiny intermediate damper slivers lying >= 85% inside the extended rectangle,
    eliminating disconnected branch ducts and restoring flush duct-to-fitting topology.
    """
    n = len(faces)
    if n < 2 or segs is None or not len(segs.seg):
        return (faces, 0, {}) if return_ext_seam else (faces, 0)
    m_pk = picked[segs.owner]
    if not m_pk.any():
        return (faces, 0, {}) if return_ext_seam else (faces, 0)

    arr = np.asarray(faces, dtype=object)
    areas = shapely.area(arr)
    hulls = shapely.area(shapely.convex_hull(arr))
    mrrs = shapely.minimum_rotated_rectangle(arr)
    mrr_areas = shapely.area(mrrs)
    mrr_verts = hf._bulk_ring_coords(mrrs)
    short_s = np.zeros(n, dtype=np.float64)
    for idx_m, rr in enumerate(mrr_verts):
        if len(rr) >= 4:
            l0 = float(np.hypot(rr[1, 0] - rr[0, 0], rr[1, 1] - rr[0, 1]))
            l1 = float(np.hypot(rr[2, 0] - rr[1, 0], rr[2, 1] - rr[1, 1]))
            short_s[idx_m] = min(l0, l1)
    simps = shapely.simplify(arr, 0.35, preserve_topology=True)
    sverts = hf._bulk_ring_coords(simps)

    # Candidate crisp 4-corner rectangles
    rect_idx = [
        i for i in range(n)
        if len(sverts[i]) == 4
        and areas[i] >= 15.0
        and areas[i] / max(hulls[i], 1e-9) >= 0.98
        and areas[i] / max(mrr_areas[i], 1e-9) >= 0.96
    ]
    if not rect_idx:
        return (faces, 0, {}) if return_ext_seam else (faces, 0)

    ftree = shapely.STRtree(arr)
    pk_seg = segs.seg[m_pk]
    fb_r = shapely.bounds(arr[rect_idx])
    sub_pk = _grid_filter_segs(pk_seg, fb_r, pad=max_gap + 1.5)
    if not len(sub_pk):
        return (faces, 0, {}) if return_ext_seam else (faces, 0)
    pk_lines = shapely.linestrings(sub_pk.reshape(-1, 2, 2))
    pk_tree = shapely.STRtree(pk_lines)

    out = list(faces)
    drop_sliv: set[int] = set()
    ext_seam_orig: dict[int, float] = {}
    n_ext = 0

    for i in rect_idx:
        if i in drop_sliv:
            continue
        p = out[i]
        v = np.asarray(sverts[i], dtype=np.float64)
        ev = np.roll(v, -1, axis=0) - v
        el = np.hypot(ev[:, 0], ev[:, 1])
        if el.min() < 2.0 or el.max() > 250.0:
            continue
        # Test each of the 4 edges as a potential end face (short or near-square edge <= 40 pt)
        cent = np.mean(v, axis=0)
        new_v = v.copy()
        extended_any = False
        ext_strips: list[Polygon] = []
        for ek in range(4):
            w = float(el[ek])
            if w < 2.0 or w > 40.0:
                continue
            a = v[ek]
            b = v[(ek + 1) % 4]
            eu = (b - a) / max(w, 1e-9)
            # Outward unit normal pointing away from rectangle interior
            nrm = np.array([-eu[1], eu[0]], dtype=np.float64)
            mid = 0.5 * (a + b)
            if float(np.dot(mid - cent, nrm)) < 0.0:
                nrm = -nrm
            lim = min(max_gap, 0.30 * w)
            if lim < 0.25:
                continue
            # Build search strip in front of edge ek out to lim + 0.5 pt
            probe = Polygon([a, b, b + nrm * (lim + 0.5), a + nrm * (lim + 0.5)])
            if not probe.is_valid or probe.area <= 0.0:
                continue
            # Check if edge ek ALREADY touches a real >= 5 pt² face flush (gap < 0.20)
            edge_line = LineString([a, b])
            ebuf = edge_line.buffer(0.25, quad_segs=2)
            hits = [int(h) for h in ftree.query(probe, predicate="intersects") if int(h) != i and int(h) not in drop_sliv]
            if not hits:
                continue
            already_flush = False
            for j in hits:
                if float(areas[j]) < 5.0 or float(short_s[j]) <= 1.45:
                    continue
                if float(p.intersection(arr[j]).area) >= 0.15 * min(float(areas[i]), float(areas[j])):
                    continue
                if float(arr[j].exterior.intersection(ebuf).length) >= 0.50 * w:
                    already_flush = True
                    break
            if already_flush:
                continue

            # Find closest non-overlapping fitting facing edge ek across 0.20 <= gap <= lim
            best_gap = lim + 1.0
            for j in hits:
                if float(areas[j]) < 5.0 or float(short_s[j]) <= 1.45:
                    continue
                if len(sverts[j]) < 4:
                    continue
                fj = arr[j]
                if float(p.intersection(fj).area) >= 0.10 * min(float(areas[i]), float(areas[j])):
                    continue
                vj = sverts[j]
                nj = len(vj)
                for ej in range(nj):
                    ja = vj[ej]
                    jb = vj[(ej + 1) % nj]
                    jev = jb - ja
                    jl = float(np.hypot(jev[0], jev[1]))
                    if jl < 0.70 * w:
                        continue
                    ju = jev / max(jl, 1e-9)
                    if abs(float(np.dot(ju, eu))) < 0.96:
                        continue
                    # Signed perpendicular distance along nrm from edge ek
                    da = float(np.dot(ja - a, nrm))
                    db = float(np.dot(jb - a, nrm))
                    if abs(da - db) > 0.25:
                        continue
                    gap_d = 0.5 * (da + db)
                    if not (0.20 <= gap_d <= lim):
                        continue
                    # Lateral overlap along eu
                    ta = float(np.dot(ja - a, eu))
                    tb = float(np.dot(jb - a, eu))
                    ov = min(w, max(ta, tb)) - max(0.0, min(ta, tb))
                    if ov < 0.75 * w:
                        continue
                    if gap_d < best_gap:
                        best_gap = gap_d

            if best_gap > lim:
                continue

            # Verify picked strokes actually span BOTH side extensions across best_gap!
            s_left = LineString([a, a + nrm * best_gap])
            s_right = LineString([b, b + nrm * best_gap])
            cov_ok = True
            for side_l in (s_left, s_right):
                sb = side_l.buffer(0.45, quad_segs=2)
                sh_h = pk_tree.query(sb, predicate="intersects")
                if not len(sh_h):
                    cov_ok = False
                    break
                clen = sum(float(pk_lines[int(k_l)].intersection(sb).length) for k_l in sh_h)
                if clen < 0.65 * best_gap:
                    cov_ok = False
                    break
            if not cov_ok:
                continue

            # Extend edge ek cleanly along nrm by best_gap
            new_v[ek] = new_v[ek] + nrm * best_gap
            new_v[(ek + 1) % 4] = new_v[(ek + 1) % 4] + nrm * best_gap
            ext_strips.append(Polygon([a, b, b + nrm * best_gap, a + nrm * best_gap]))
            extended_any = True

        if extended_any:
            cand_p = _safe_poly(Polygon(new_v))
            if cand_p is not None and cand_p.area > float(areas[i]):
                out[i] = cand_p
                n_ext += 1
                # Record total length of bridged collar seam strokes (width + gap-side ticks)
                ext_seam_orig[i] = float(sum(float(stp.exterior.length) * 0.75 for stp in ext_strips))
                # Drop tiny intermediate slivers sitting >= 85% inside the extended duct
                for stp in ext_strips:
                    stp_a = max(float(stp.area), 1e-6)
                    for j in ftree.query(stp, predicate="intersects"):
                        j = int(j)
                        if j == i or j in drop_sliv:
                            continue
                        if float(areas[j]) <= 1.35 * stp_a or float(short_s[j]) <= 1.45:
                            if float(arr[j].intersection(cand_p).area) >= 0.85 * float(areas[j]):
                                drop_sliv.add(j)

    if not n_ext:
        return (faces, 0, {}) if return_ext_seam else (faces, 0)
    if drop_sliv:
        new_out = []
        ext_seam_new: dict[int, float] = {}
        for idx_o, f in enumerate(out):
            if idx_o in drop_sliv:
                continue
            if idx_o in ext_seam_orig:
                ext_seam_new[len(new_out)] = ext_seam_orig[idx_o]
            new_out.append(f)
        out = new_out
        ext_seam_orig = ext_seam_new
    return (out, n_ext, ext_seam_orig) if return_ext_seam else (out, n_ext)


def _rescue_connected_m3_drops(
    faces: list[Polygon],
    X63: np.ndarray,
    P: np.ndarray,
    keep_mask: np.ndarray,
    best_fg_cls: np.ndarray,
    segs,
    curved: np.ndarray | None,
    classes: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Stage 3.5: High-precision Connected-Graph Second-Pass Rescue for clean, closed CAD faces
    dropped by M3 that are flush-connected to surviving foreground HVAC objects:
      - R1: Wide/short flush trapezoid Reducers (e.g. AHU/silencer transitions)
      - R2: Flush end-to-end vertical riser X-boxes (Ducts; explicitly rejects X+circle side plenums)
      - R3: Small-scale connected fittings (0.7..5.5 pt² on small-scale drawings; rejects isolated/blips)
      - R4a: Flush 45 deg beveled right-trapezoid Chân rẽ on wider Duct side wall
      - R4b: Inline 4-corner segments bridged flush between two surviving FG objects
      - R5: Perpendicular different-elevation crossing Duct over a surviving Duct
    Returns ``(new_keep_mask, new_cls, new_p_fg, counts_by_rule)``."""
    p_fg = (1.0 - P[:, 0]).copy()
    new_keep = keep_mask.copy()
    new_cls = best_fg_cls.copy()
    counts = {"R1_red": 0, "R2_xbox": 0, "R3_small": 0, "R4a_cr": 0, "R4b_inline": 0, "R5_cross": 0}

    fg_idx = np.flatnonzero(keep_mask & (p_fg >= 0.48))
    drop_idx = np.flatnonzero(~keep_mask)
    if not len(fg_idx) or not len(drop_idx):
        return new_keep, new_cls, p_fg, counts

    i_area = _COL63["log_area"]
    i_long = _COL63["log_long"]
    i_short = _COL63["log_short"]
    i_asp = _COL63["aspect"]
    i_rf = _COL63["rect_fill"]
    i_hf = _COL63["hull_fill"]
    i_crn = _COL63["corners"]
    i_arc = _COL63["arc_share"]
    i_ink = _COL63["log_ink_inside"]
    i_sr = _COL63["side_ratio"]
    i_rt = _COL63["right_corners"]
    i_pg = _COL63["par_gap_deg"]
    i_scov = _COL63["stroke_cov_frac"]

    cls_to_id = {c: idx for idx, c in enumerate(classes)}
    id_duct = cls_to_id.get("Duct", 1)
    id_elb = cls_to_id.get("Elbow", 2)
    id_ev = cls_to_id.get("Elbow vuông", 3)
    id_cr_red = cls_to_id.get("Concentric Reducer", 4)
    id_ec_red = cls_to_id.get("Eccentric Reducer", 5)
    id_chanre = cls_to_id.get("Chân rẽ", 6)

    all_arr = np.asarray(faces, dtype=object)
    all_areas = np.expm1(np.clip(X63[:, i_area].astype(np.float64), 0.0, 20.0))
    all_long = np.expm1(np.clip(X63[:, i_long].astype(np.float64), 0.0, 12.0))
    all_short = np.expm1(np.clip(X63[:, i_short].astype(np.float64), 0.0, 12.0))
    all_per = shapely.length(shapely.get_exterior_ring(all_arr))

    fg_arr = all_arr[fg_idx]
    fg_tree = shapely.STRtree(fg_arr)
    fg_ebufs = shapely.buffer(shapely.get_exterior_ring(fg_arr), 0.75, quad_segs=2)
    fg_ss = all_short[fg_idx]
    fg_ls = all_long[fg_idx]
    fg_a = all_areas[fg_idx]
    fg_c = best_fg_cls[fg_idx]
    fg_p = p_fg[fg_idx]
    med_fg_short = float(np.median(fg_ss)) if len(fg_ss) else 10.0

    # Pre-filter dropped candidates that have clean outlines & plausible geometry
    cand_drop = []
    for idx_d in drop_idx.tolist():
        if float(X63[idx_d, i_scov]) < 0.90 or float(X63[idx_d, i_hf]) < 0.92:
            continue
        if float(all_areas[idx_d]) < 0.70 or float(all_areas[idx_d]) > 4000.0:
            continue
        cand_drop.append(idx_d)
    if not cand_drop:
        return new_keep, new_cls, p_fg, counts

    # Compute X-diagonal & V-fan scores ONLY for rectangular candidates with internal ink or moderate size
    xbox_cands = [
        idx_d for idx_d in cand_drop
        if int(round(float(X63[idx_d, i_crn]))) == 4
        and float(X63[idx_d, i_rf]) >= 0.94
        and float(X63[idx_d, i_hf]) >= 0.97
        and 8.0 <= float(all_areas[idx_d]) <= 2500.0
        and 1.0 <= float(X63[idx_d, i_asp]) <= 3.5
    ]
    x_diag_map: dict[int, float] = {}
    has_inner_curve: set[int] = set()
    if xbox_cands and segs is not None and len(segs.seg):
        xb_polys = [faces[idx_d] for idx_d in xbox_cands]
        _, xd_vals = _internal_crease_v_vs_x(xb_polys, segs)
        for idx_d, xdv in zip(xbox_cands, xd_vals.tolist()):
            x_diag_map[idx_d] = float(xdv)
        # Check curved strokes strictly inside X-box candidates (rejects X+circle diffuser plenum boxes!)
        if curved is not None and len(curved) and curved.any():
            c_m = curved[segs.owner]
            if c_m.any():
                xb_pos = [idx_d for idx_d in xbox_cands if x_diag_map.get(idx_d, 0.0) >= 0.50]
                if xb_pos:
                    xb_arr = np.asarray([faces[idx_d] for idx_d in xb_pos], dtype=object)
                    fb_xb = shapely.bounds(xb_arr)
                    sub_c = _grid_filter_segs(segs.seg[c_m], fb_xb, pad=1.0)
                    if len(sub_c):
                        c_lines = shapely.linestrings(sub_c.reshape(-1, 2, 2))
                        c_tree = shapely.STRtree(c_lines)
                        inners_xb = shapely.buffer(xb_arr, -0.4, quad_segs=2)
                        qi, _ = c_tree.query(inners_xb, predicate="intersects")
                        for loc_k in np.unique(qi).tolist():
                            has_inner_curve.add(xb_pos[int(loc_k)])

    # Helper to compute MRR axis lazily for FG faces involved
    fg_ax_cache: dict[int, np.ndarray] = {}

    def _fg_ax(k_fg: int) -> np.ndarray:
        ax = fg_ax_cache.get(k_fg)
        if ax is None:
            _, _, ax = hf._mrr_axes(fg_arr[k_fg])
            fg_ax_cache[k_fg] = ax
        return ax

    rescued_polys: list[Polygon] = []

    for idx_d in cand_drop:
        f = faces[idx_d]
        fa = float(all_areas[idx_d])
        fl = float(all_long[idx_d])
        fs = float(all_short[idx_d])
        fper = max(float(all_per[idx_d]), 1e-9)
        asp = float(X63[idx_d, i_asp])
        rf = float(X63[idx_d, i_rf])
        hf_v = float(X63[idx_d, i_hf])
        crn = int(round(float(X63[idx_d, i_crn])))
        arc = float(X63[idx_d, i_arc])
        ink = float(X63[idx_d, i_ink])
        sr = float(X63[idx_d, i_sr])
        rt = int(round(float(X63[idx_d, i_rt])))
        pg = float(X63[idx_d, i_pg])
        scov = float(X63[idx_d, i_scov])
        pf_i = float(p_fg[idx_d])
        mc_i = int(best_fg_cls[idx_d])

        hits_fg = fg_tree.query(f.buffer(0.8, quad_segs=2), predicate="intersects")
        if not len(hits_fg):
            continue

        # Classify touching vs overlapping surviving FG faces
        ext_nbs: list[tuple[int, float, int, float, float, float]] = []  # (k_fg, sh_len, cls, fg_ss, fg_ls, fg_a)
        ov_nbs: list[tuple[int, float, float, float]] = []                # (k_fg, ioa_i, ioa_j, sh_wall)
        max_ioa = 0.0
        f_ext = f.exterior
        for h in hits_fg.tolist():
            h = int(h)
            ia = float(f.intersection(fg_arr[h]).area)
            ioa_i = ia / max(fa, 1e-9)
            ioa_j = ia / max(float(fg_a[h]), 1e-9)
            ioa_m = max(ioa_i, ioa_j)
            if ioa_m > max_ioa:
                max_ioa = ioa_m
            sh_l = float(f_ext.intersection(fg_ebufs[h]).length)
            if ioa_m >= 0.10:
                ov_nbs.append((h, ioa_i, ioa_j, sh_l / fper))
            elif sh_l >= 0.75:
                ext_nbs.append((h, sh_l, int(fg_c[h]), float(fg_ss[h]), float(fg_ls[h]), float(fg_a[h])))

        # Avoid rescuing two overlapping dropped candidates on top of each other
        if rescued_polys and any(f.intersection(rp).area >= 0.25 * min(fa, float(rp.area)) for rp in rescued_polys):
            continue

        picked_cls = -1
        picked_rule = ""
        picked_sc = max(pf_i, 0.52)

        # --- R5: Perpendicular multi-elevation crossing Duct over a surviving high-conf Duct ---
        if (
            max_ioa >= 0.10
            and crn == 4
            and rf >= 0.97
            and hf_v >= 0.99
            and fa >= 40.0
            and 1.4 <= asp <= 12.0
            and scov >= 0.95
            and not ext_nbs
        ):
            _, _, ax_i = hf._mrr_axes(f)
            cross_ok = False
            for h, ioa_i, ioa_j, sh_w in ov_nbs:
                if int(fg_c[h]) == id_duct and float(fg_p[h]) >= 0.75 and ioa_i >= 0.10 and ioa_j >= 0.10 and sh_w < 0.15:
                    ax_h = _fg_ax(h)
                    if abs(float(ax_i @ ax_h)) <= 0.35:
                        cross_ok = True
                        break
            if cross_ok:
                # Confirm it's not dense architectural hatching: require either clean interior or X-riser
                xd_c = x_diag_map.get(idx_d, 0.0)
                if ink <= 0.8 or xd_c >= 0.50 or (ink <= 4.2 and fa >= 100.0):
                    picked_cls = id_duct
                    picked_rule = "R5_cross"
                    picked_sc = max(pf_i, 0.62)

        if picked_cls < 0 and max_ioa < 0.10 and ext_nbs:
            # --- R4a: Flush 45 deg beveled right-trapezoid Chân rẽ on wider Duct side wall ---
            # Checked BEFORE R1_red so a beveled lateral takeoff is always Chân rẽ, never Eccentric Reducer!
            if (
                crn == 4
                and 0.62 <= rf <= 0.91
                and hf_v >= 0.98
                and sr <= 0.90
                and scov >= 0.95
                and ink <= 0.50
                and pf_i >= 0.18
            ):
                _, _, ax_cr = hf._mrr_axes(f)
                for h, sh_l, hcls, hss, hls, ha in ext_nbs:
                    if hcls == id_duct and ha >= 2.5 * fa and sh_l >= 0.35 * fper and sh_l <= 1.05 * hls + 2.0:
                        if abs(float(ax_cr @ _fg_ax(h))) >= 0.85 and fs < 0.55 * hss:
                            picked_cls = id_chanre
                            picked_rule = "R4a_cr"
                            picked_sc = max(pf_i, 0.62)
                            break

            # --- R1: Wide/short flush trapezoid Reducer (e.g. AHU / silencer transition) ---
            if (
                picked_cls < 0
                and crn == 4
                and fa >= 15.0
                and hf_v >= 0.97
                and 0.70 <= rf <= 0.94
                and pg <= 6.0
                and 0.45 <= sr <= 0.92
                and scov >= 0.95
                and ink <= 0.60
                and pf_i >= 0.04
                and (mc_i in (id_cr_red, id_ec_red) or float(P[idx_d, id_cr_red] + P[idx_d, id_ec_red]) >= 0.03)
            ):
                # Must flush-touch a surviving Duct / Elbow / Elbow vuông along a matching-width parallel base
                simp_v = np.asarray(shapely.simplify(f, 0.35, preserve_topology=True).exterior.coords)[:-1]
                if len(simp_v) == 4:
                    ev = np.roll(simp_v, -1, axis=0) - simp_v
                    el = np.hypot(ev[:, 0], ev[:, 1])
                    angs = np.degrees(np.arctan2(ev[:, 1], ev[:, 0])) % 180.0
                    g02 = min(abs(angs[0] - angs[2]), 180.0 - abs(angs[0] - angs[2]))
                    g13 = min(abs(angs[1] - angs[3]), 180.0 - abs(angs[1] - angs[3]))
                    base_edges = (0, 2) if g02 <= g13 else (1, 3)
                    red_hit = False
                    for ek in base_edges:
                        bl = float(el[ek])
                        if bl < 3.0:
                            continue
                        eline = LineString([simp_v[ek], simp_v[(ek + 1) % 4]])
                        for h, _, hcls, hss, hls, _ in ext_nbs:
                            if hcls not in (id_duct, id_elb, id_ev):
                                continue
                            sh_e = float(eline.intersection(fg_ebufs[h]).length)
                            if sh_e >= 0.72 * bl and (0.72 * hss <= bl <= 1.28 * hss or (hcls in (id_elb, id_ev) and 0.65 * hss <= bl <= 1.35 * hls)):
                                red_hit = True
                                break
                        if red_hit:
                            break
                    if red_hit:
                        rk = hf.reducer_kind(f)
                        picked_cls = cls_to_id.get(rk, id_cr_red)
                        picked_rule = "R1_red"
                        picked_sc = max(pf_i, 0.68)

            # --- R2: Flush end-to-end vertical riser X-box -> Duct (rejects X+circle side plenums!) ---
            if (
                picked_cls < 0
                and idx_d in x_diag_map
                and x_diag_map[idx_d] >= 0.50
                and idx_d not in has_inner_curve
                and scov >= 0.95
            ):
                simp_v = np.asarray(shapely.simplify(f, 0.35, preserve_topology=True).exterior.coords)[:-1]
                if len(simp_v) == 4:
                    ev = np.roll(simp_v, -1, axis=0) - simp_v
                    el = np.hypot(ev[:, 0], ev[:, 1])
                    end_ok = False
                    for ek in range(4):
                        bl = float(el[ek])
                        if bl < 2.5:
                            continue
                        eline = LineString([simp_v[ek], simp_v[(ek + 1) % 4]])
                        eu = ev[ek] / max(bl, 1e-9)
                        for h, _, hcls, hss, hls, _ in ext_nbs:
                            if hcls not in (id_duct, id_elb, id_ev, id_chanre):
                                continue
                            sh_e = float(eline.intersection(fg_ebufs[h]).length)
                            if sh_e < 0.72 * bl:
                                continue
                            # Reject side-wall attachment along the LONG wall of a much longer Duct (plenum box!)
                            if hcls == id_duct and hls >= 1.55 * hss:
                                hax = _fg_ax(h)
                                if abs(float(eu @ hax)) >= 0.85 and bl < 0.72 * hls:
                                    continue
                            # Must match end width of Duct/Elbow/EV/Chân rẽ!
                            if hcls == id_chanre or (0.68 * hss <= bl <= 1.38 * hss) or (hcls in (id_elb, id_ev) and 0.65 * hss <= bl <= 1.35 * hls):
                                end_ok = True
                                break
                        if end_ok:
                            break
                    if end_ok:
                        picked_cls = id_duct
                        picked_rule = "R2_xbox"
                        picked_sc = max(pf_i, 0.64)

            # --- R4b: Inline 4-corner crisp segment bridged END-TO-END between 2 surviving FG objects ---
            # Rejects empty air gaps between two parallel side-by-side ducts by requiring coaxial end-width
            # matching (NOT side-wall partial contact along the long wall of a much longer Duct!).
            if (
                picked_cls < 0
                and crn == 4
                and rf >= 0.96
                and hf_v >= 0.99
                and scov >= 0.95
                and pf_i >= 0.22
                and len(ext_nbs) >= 2
            ):
                simp_v = np.asarray(shapely.simplify(f, 0.35, preserve_topology=True).exterior.coords)[:-1]
                if len(simp_v) == 4:
                    ev = np.roll(simp_v, -1, axis=0) - simp_v
                    el = np.hypot(ev[:, 0], ev[:, 1])
                    for ea, eb in ((0, 2), (1, 3)):
                        la, lb = float(el[ea]), float(el[eb])
                        if min(la, lb) < 1.5:
                            continue
                        la_line = LineString([simp_v[ea], simp_v[(ea + 1) % 4]])
                        lb_line = LineString([simp_v[eb], simp_v[(eb + 1) % 4]])
                        ua = ev[ea] / max(la, 1e-9)
                        ub = ev[eb] / max(lb, 1e-9)

                        def _end_matched(eline_q, l_q, u_q):
                            res = set()
                            for h, _, hcls, hss, hls, _ in ext_nbs:
                                if float(eline_q.intersection(fg_ebufs[h]).length) < 0.75 * l_q:
                                    continue
                                # Reject side-wall gap along long wall of a parallel duct!
                                if hcls == id_duct and hls >= 1.50 * hss:
                                    hax = _fg_ax(h)
                                    if abs(float(u_q @ hax)) >= 0.85 and l_q < 0.75 * hls:
                                        continue
                                if (0.65 * hss <= l_q <= 1.38 * hss) or (hcls in (id_cr_red, id_ec_red, id_elb, id_ev) and 0.65 * hss <= l_q <= 1.38 * hls):
                                    res.add(h)
                            return res

                        ha_set = _end_matched(la_line, la, ua)
                        hb_set = _end_matched(lb_line, lb, ub)
                        if ha_set and hb_set and any(ha0 != hb0 for ha0 in ha_set for hb0 in hb_set):
                            picked_cls = id_duct
                            picked_rule = "R4b_inline"
                            picked_sc = max(pf_i, 0.65)
                            break

            # --- R3: Small-scale connected HVAC fitting (0.7..5.5 pt² on small-scale drawings) ---
            if (
                picked_cls < 0
                and 0.70 <= fa <= 5.5
                and scov >= 0.92
                and hf_v >= 0.95
                and asp <= 5.5
                and rf >= 0.48
                and fs >= 0.75
                and fs >= 0.18 * med_fg_short
                and pf_i >= 0.01
            ):
                best_nb = max(ext_nbs, key=lambda t: t[1])
                sh_top = best_nb[1]
                if sh_top >= 0.18 * fper:
                    is_quad_fit = (crn == 4 and pg <= 8.0 and rf >= 0.55)
                    is_curv_elb = (arc >= 0.25 and fa >= 1.35 and rf >= 0.65)
                    # Tiny 4.6 pt² square-to-round Reducers whose narrow <0.5pt end simplifies to 3 corners
                    is_tri_red = (crn == 3 and mc_i == id_cr_red and pf_i >= 0.25 and scov >= 0.95 and hf_v >= 0.98)
                    if is_quad_fit or is_curv_elb or is_tri_red:
                        h_top, _, hcls_top, hss_top, hls_top, ha_top = best_nb
                        is_side_on_duct = False
                        if hcls_top == id_duct and ha_top >= 3.0 * fa and sh_top <= 0.72 * hls_top:
                            _, _, ax_s3 = hf._mrr_axes(f)
                            if abs(float(ax_s3 @ _fg_ax(h_top))) >= 0.85 and fs < 0.70 * hss_top:
                                is_side_on_duct = True
                        if is_tri_red:
                            picked_cls = id_cr_red
                        elif is_curv_elb and not is_quad_fit:
                            picked_cls = id_elb
                        elif is_side_on_duct and (sr <= 0.88 or rf <= 0.91):
                            picked_cls = id_chanre
                        elif 0.45 <= sr <= 0.88 and rf <= 0.94:
                            picked_cls = cls_to_id.get(hf.reducer_kind(f), id_cr_red)
                        else:
                            picked_cls = mc_i
                        picked_rule = "R3_small"
                        picked_sc = max(pf_i, 0.58)

        if picked_cls >= 1:
            new_keep[idx_d] = True
            new_cls[idx_d] = picked_cls
            p_fg[idx_d] = picked_sc
            # Align P[idx_d] with the geometrically verified rescued class so M5 blends consistently
            P[idx_d, 0] = np.float32(1.0 - picked_sc)
            P[idx_d, 1:] *= np.float32(0.15)
            P[idx_d, picked_cls] = np.float32(max(float(P[idx_d, picked_cls]), picked_sc * 0.85))
            counts[picked_rule] += 1
            rescued_polys.append(f)

    return new_keep, new_cls, p_fg, counts


# ---------------------------------------------------------------------------
# M4: Overlap Resolver / NMS (v1 24f & v2 34f)
# ---------------------------------------------------------------------------
def propose_overlap_pairs_v1(faces: list[Polygon], cls_ids: np.ndarray, probs: np.ndarray, min_ioa: float = 0.20):
    n = len(faces)
    if n < 2:
        return [], np.zeros((0, len(M4_FEATURES)), dtype=np.float32)
    stats = [_poly_stats(f) for f in faces]
    arr = np.asarray(faces, dtype=object)
    tree = shapely.STRtree(arr)
    ai, bi = tree.query(arr, predicate="intersects")
    mk = ai < bi
    ai, bi = ai[mk], bi[mk]
    if not len(ai):
        return [], np.zeros((0, len(M4_FEATURES)), dtype=np.float32)

    pairs, rows = [], []
    for i, j in zip(ai.tolist(), bi.tolist()):
        fa, fb = faces[i], faces[j]
        ia = float(fa.intersection(fb).area)
        if ia <= 1e-6:
            continue
        a1, a2 = stats[i][0], stats[j][0]
        if ia / max(min(a1, a2), 1e-9) < min_ioa:
            continue
        if (probs[j], a2) > (probs[i], a1):
            i, j = j, i
            fa, fb = fb, fa
        a1, per1, rf1, hf1, ss1, _, crn1, _, ax1 = stats[i]
        a2, per2, rf2, hf2, ss2, _, crn2, _, ax2 = stats[j]
        ioa_a, ioa_b = ia / max(a1, 1e-9), ia / max(a2, 1e-9)
        iou = ia / max(a1 + a2 - ia, 1e-9)
        ax_cos = abs(float(ax1 @ ax2))
        sh_b = float(fa.exterior.buffer(0.4, quad_segs=2).intersection(fb.exterior).length) / max(min(per1, per2), 1e-9)
        ca, cb = int(cls_ids[i]), int(cls_ids[j])
        rows.append([
            ioa_a, ioa_b, iou, math.log1p(a1), math.log1p(a2), min(a1, a2) / max(a1, a2, 1e-9),
            float(ca), float(cb), float(ca == cb), float(probs[i]), float(probs[j]), float(probs[i] - probs[j]),
            ax_cos, min(ss1, ss2) / max(ss1, ss2, 1e-9), rf1, rf2, hf1, hf2,
            float(crn1), float(crn2), float(max(ioa_a, ioa_b) >= 0.80),
            float(ca == 1 and cb == 1), float(ca in (2, 3) and cb in (2, 3)), min(sh_b, 1.0),
        ])
        pairs.append((i, j))
    if not rows:
        return [], np.zeros((0, len(M4_FEATURES)), dtype=np.float32)
    return pairs, np.asarray(rows, dtype=np.float32)


def propose_overlap_pairs_v2(faces: list[Polygon], P: np.ndarray, cls_ids: np.ndarray, p_fg: np.ndarray, min_ioa: float = 0.20):
    n = len(faces)
    if n < 2:
        return [], np.zeros((0, len(M4_V2_FEATURES)), dtype=np.float32)
    stats = [_poly_stats(f) for f in faces]
    arr = np.asarray(faces, dtype=object)
    tree = shapely.STRtree(arr)
    ai, bi = tree.query(arr, predicate="intersects")
    mk = ai < bi
    ai, bi = ai[mk], bi[mk]
    if not len(ai):
        return [], np.zeros((0, len(M4_V2_FEATURES)), dtype=np.float32)

    part = np.sort(P, axis=1)
    top1 = part[:, -1]
    margin = part[:, -1] - part[:, -2]

    pairs, rows = [], []
    for i, j in zip(ai.tolist(), bi.tolist()):
        fa, fb = faces[i], faces[j]
        ia = float(fa.intersection(fb).area)
        if ia <= 1e-6:
            continue
        a1, a2 = stats[i][0], stats[j][0]
        if ia / max(min(a1, a2), 1e-9) < min_ioa:
            continue
        if (float(p_fg[j]), a2) > (float(p_fg[i]), a1):
            i, j = j, i
            fa, fb = fb, fa
        a1, per1, rf1, hf1, ss1, ls1, crn1, rcrn1, ax1 = stats[i]
        a2, per2, rf2, hf2, ss2, ls2, crn2, rcrn2, ax2 = stats[j]
        ioa_a, ioa_b = ia / max(a1, 1e-9), ia / max(a2, 1e-9)
        iou = ia / max(a1 + a2 - ia, 1e-9)
        ax_cos = abs(float(ax1 @ ax2))
        sh_b = float(fa.exterior.buffer(0.4, quad_segs=2).intersection(fb.exterior).length) / max(min(per1, per2), 1e-9)
        ca, cb = int(cls_ids[i]), int(cls_ids[j])
        is_cross = float((ax_cos <= 0.28) and (ioa_a <= 0.65) and (ioa_b <= 0.65))
        rows.append([
            ioa_a, ioa_b, iou, math.log1p(a1), math.log1p(a2),
            min(a1, a2) / max(a1, a2, 1e-9), math.log1p(a1) - math.log1p(a2),
            float(ca), float(cb), float(ca == cb),
            float(p_fg[i]), float(p_fg[j]), float(p_fg[i] - p_fg[j]),
            float(top1[i]), float(top1[j]), float(margin[i]), float(margin[j]),
            ax_cos, min(ss1, ss2) / max(ss1, ss2, 1e-9),
            ls1 / max(ss1, 1e-6), ls2 / max(ss2, 1e-6),
            rf1, rf2, hf1, hf2,
            float(crn1), float(crn2), float(rcrn1), float(rcrn2),
            float(max(ioa_a, ioa_b) >= 0.80), is_cross,
            float(ca == 1 and cb == 1), float(ca in (2, 3) and cb in (2, 3)), min(sh_b, 1.0),
        ])
        pairs.append((i, j))
    if not rows:
        return [], np.zeros((0, len(M4_V2_FEATURES)), dtype=np.float32)
    return pairs, np.asarray(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# M5: Late-Stage Post-NMS Object-Graph Features (28f)
# ---------------------------------------------------------------------------
def compute_m5_features(faces: list[Polygon], X63: np.ndarray, P: np.ndarray) -> np.ndarray:
    n = len(faces)
    out = np.zeros((n, len(M5_FEATURES)), dtype=np.float32)
    if n == 0:
        return out
    out[:, 0:8] = P
    out[:, 8] = 1.0 - P[:, 0]
    part = np.sort(P, axis=1)
    out[:, 9] = part[:, -1] - part[:, -2]
    p_clip = np.clip(P, 1e-6, 1.0)
    out[:, 10] = -np.sum(p_clip * np.log(p_clip), axis=1)
    out[:, 11:22] = X63[:, _M5_GEOM_IDX]

    if n == 1:
        out[0, 22] = 1.0
        out[0, 23] = float(X63[0, _COL63["aspect"]])
        return out

    stats = [_poly_stats(f) for f in faces]
    ss_arr = np.array([s[4] for s in stats], dtype=np.float64)
    ls_arr = np.array([s[5] for s in stats], dtype=np.float64)
    ax_arr = np.stack([s[8] for s in stats], axis=0)
    cents = np.array([[f.centroid.x, f.centroid.y] for f in faces], dtype=np.float64)
    asp_arr = ls_arr / np.maximum(ss_arr, 1e-6)

    arr = np.asarray(faces, dtype=object)
    tree = shapely.STRtree(arr)
    ai, bi = tree.query(arr, predicate="dwithin", distance=1.8)
    mk = ai < bi
    ai, bi = ai[mk], bi[mk]

    adj: list[list[int]] = [[] for _ in range(n)]
    end_widths: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    sidewall_wider = np.zeros(n, dtype=np.float32)
    cls_arg = np.argmax(P[:, 1:], axis=1) + 1

    for i, j in zip(ai.tolist(), bi.tolist()):
        adj[i].append(j)
        adj[j].append(i)
        ax_cos = abs(float(ax_arr[i] @ ax_arr[j]))
        sh = float(faces[i].exterior.buffer(0.6, quad_segs=2).intersection(faces[j].exterior).length)
        for u, v in ((i, j), (j, i)):
            dv = cents[v] - cents[u]
            proj_ax = float(dv @ ax_arr[u])
            proj_perp = abs(float(dv[0] * (-ax_arr[u, 1]) + dv[1] * ax_arr[u, 0]))
            is_end = (abs(proj_ax) >= 0.38 * ls_arr[u] - 1.2) and (proj_perp <= 0.70 * max(ss_arr[u], ss_arr[v]) + 1.5)
            if (not is_end) and (ls_arr[u] <= 2.2 * ss_arr[u]) and (sh >= 0.65 * min(ls_arr[u], ss_arr[v])):
                is_end = True
            if is_end:
                end_widths[u].append((1 if proj_ax >= 0 else -1, float(ss_arr[v])))
            elif ax_cos >= 0.90 and ss_arr[v] >= 1.5 * ss_arr[u] and sh >= 0.55 * ls_arr[u] and cls_arg[v] == 1:
                sidewall_wider[u] = 1.0

    comp = np.full(n, -1, dtype=np.int32)
    cid = 0
    for i in range(n):
        if comp[i] >= 0:
            continue
        q, members = [i], []
        comp[i] = cid
        while q:
            u = q.pop()
            members.append(u)
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = cid
                    q.append(v)
        c_sz = float(min(len(members), 30))
        c_asp = float(max(asp_arr[m] for m in members))
        for m in members:
            out[m, 22] = c_sz
            out[m, 23] = c_asp
        cid += 1

    for i in range(n):
        out[i, 24] = float(min(len(adj[i]), 8))
        sides = {s for s, _ in end_widths[i]}
        out[i, 25] = float(len(sides))
        if len(sides) >= 2:
            w_pos = max(w for s, w in end_widths[i] if s > 0)
            w_neg = max(w for s, w in end_widths[i] if s < 0)
            out[i, 26] = max(w_pos, w_neg) / max(min(w_pos, w_neg), 1e-6)
        elif end_widths[i]:
            out[i, 26] = 1.0
        out[i, 27] = float(sidewall_wider[i] if len(adj[i]) <= 1 else 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# v3.1 Helpers: F261 Bridge, M6 Open-End Rescuer, Vectorized V-Fan/X-Riser & Exact V-Triangle Rule
# ---------------------------------------------------------------------------
def _apply_f261_bridges(segs, prob: np.ndarray, length: np.ndarray | None, thr: float) -> np.ndarray:
    """Dangling-degree-1 hysteresis bridge promotion (LIVE only; 0 effect on binary Oracle)."""
    picked = prob >= thr
    if length is None or not picked.any():
        return picked
    cand_bridge = np.flatnonzero((prob >= 0.35) & (~picked) & (length >= 0.5) & (length <= 25.0))
    if not len(cand_bridge):
        return picked
    pk_seg = segs.seg[picked[segs.owner]]
    if not len(pk_seg):
        return picked
    ep_pts = np.vstack([pk_seg[:, :2], pk_seg[:, 2:]])
    tr_ep = cKDTree(ep_pts)
    ep_deg = np.array([len(q) for q in tr_ep.query_ball_point(ep_pts, r=0.6)], dtype=np.int32)
    dang_pts = ep_pts[ep_deg == 1]
    if len(dang_pts) < 2:
        return picked
    tr_dg = cKDTree(dang_pts)
    off_b = segs.shape_offsets
    picked = picked.copy()
    for s_b in cand_bridge.tolist():
        a_b, e_b = int(off_b[s_b]), int(off_b[s_b + 1])
        if a_b >= e_b:
            continue
        p0_b = segs.seg[a_b, :2]
        p1_b = segs.seg[e_b - 1, 2:]
        if float(np.hypot(p1_b[0] - p0_b[0], p1_b[1] - p0_b[1])) < 0.5:
            continue
        d0, i0 = tr_dg.query(p0_b, distance_upper_bound=1.2)
        if not np.isfinite(d0):
            continue
        d1, i1 = tr_dg.query(p1_b, distance_upper_bound=1.2)
        if np.isfinite(d1) and i0 != i1 and float(np.hypot(*(dang_pts[i1] - dang_pts[i0]))) >= 0.5:
            picked[s_b] = True
    return picked


def _grid_filter_segs_idx(s: np.ndarray, fb: np.ndarray, pad: float = 1.5, *, include_spanning: bool = False) -> np.ndarray:
    """Fast vectorized occupancy-grid filter returning matching segment indices for compact polygon bboxes."""
    if not len(s) or not len(fb):
        return np.zeros(0, dtype=np.int64)
    gx0, gy0 = float(fb[:, 0].min()) - max(2.0, pad), float(fb[:, 1].min()) - max(2.0, pad)
    gx1, gy1 = float(fb[:, 2].max()) + max(2.0, pad), float(fb[:, 3].max()) + max(2.0, pad)
    sx0 = np.minimum(s[:, 0], s[:, 2])
    sx1 = np.maximum(s[:, 0], s[:, 2])
    sy0 = np.minimum(s[:, 1], s[:, 3])
    sy1 = np.maximum(s[:, 1], s[:, 3])
    vis = (sx1 >= gx0) & (sx0 <= gx1) & (sy1 >= gy0) & (sy0 <= gy1)
    if not vis.any():
        return np.zeros(0, dtype=np.int64)
    cell = 8.0
    nx = min(max(int((gx1 - gx0) / cell) + 2, 1), 2048)
    ny = min(max(int((gy1 - gy0) / cell) + 2, 1), 2048)
    inv_x = nx / max(gx1 - gx0, 1.0)
    inv_y = ny / max(gy1 - gy0, 1.0)
    occ = np.zeros((ny, nx), dtype=bool)
    fx0c = np.clip(((fb[:, 0] - pad - gx0) * inv_x).astype(np.int64), 0, nx - 1)
    fx1c = np.clip(((fb[:, 2] + pad - gx0) * inv_x).astype(np.int64), 0, nx - 1)
    fy0c = np.clip(((fb[:, 1] - pad - gy0) * inv_y).astype(np.int64), 0, ny - 1)
    fy1c = np.clip(((fb[:, 3] + pad - gy0) * inv_y).astype(np.int64), 0, ny - 1)
    for k_f in range(len(fb)):
        occ[fy0c[k_f]:fy1c[k_f] + 1, fx0c[k_f]:fx1c[k_f] + 1] = True
    cand_s = np.flatnonzero(vis)
    cxa = np.clip(((sx0[cand_s] - gx0) * inv_x).astype(np.int64), 0, nx - 1)
    cxb = np.clip(((sx1[cand_s] - gx0) * inv_x).astype(np.int64), 0, nx - 1)
    cya = np.clip(((sy0[cand_s] - gy0) * inv_y).astype(np.int64), 0, ny - 1)
    cyb = np.clip(((sy1[cand_s] - gy0) * inv_y).astype(np.int64), 0, ny - 1)
    hit_s = occ[cya, cxa] | occ[cyb, cxb] | occ[cya, cxb] | occ[cyb, cxa]
    if include_spanning:
        hit_s = hit_s | ((cxb - cxa) > 1) | ((cyb - cya) > 1)
    return cand_s[hit_s]


def _grid_filter_segs(s: np.ndarray, fb: np.ndarray, pad: float = 1.5) -> np.ndarray:
    """Fast vectorized occupancy-grid filter restricting page segments to compact polygon bboxes."""
    idx = _grid_filter_segs_idx(s, fb, pad=pad, include_spanning=False)
    return s[idx] if len(idx) else np.zeros((0, 4), dtype=s.dtype)


def _build_shared_seg_cache(segs, curved: np.ndarray | None, fb: np.ndarray, pad: float = 2.0) -> dict[str, Any]:
    """Build ONE occupancy-grid filtered segment index shared by M5 V/X crease, V-triangle rule, and S2R tagging."""
    if segs is None or not len(segs.seg) or not len(fb):
        empty_s = np.zeros((0, 4), dtype=np.float64)
        empty_l = np.zeros(0, dtype=np.float64)
        empty_c = np.zeros(0, dtype=bool)
        empty_g = np.empty(0, dtype=object)
        return {"seg": empty_s, "lens": empty_l, "curved": empty_c, "lines": empty_g, "tree": shapely.STRtree(empty_g)}
    sub_idx = _grid_filter_segs_idx(segs.seg, fb, pad=pad, include_spanning=True)
    if not len(sub_idx):
        empty_s = np.zeros((0, 4), dtype=segs.seg.dtype)
        empty_l = np.zeros(0, dtype=np.float64)
        empty_c = np.zeros(0, dtype=bool)
        empty_g = np.empty(0, dtype=object)
        return {"seg": empty_s, "lens": empty_l, "curved": empty_c, "lines": empty_g, "tree": shapely.STRtree(empty_g)}
    sub_seg = segs.seg[sub_idx]
    sub_lens = np.hypot(sub_seg[:, 2] - sub_seg[:, 0], sub_seg[:, 3] - sub_seg[:, 1])
    sub_cur = np.asarray(curved, dtype=bool)[segs.owner[sub_idx]] if curved is not None else np.zeros(len(sub_idx), dtype=bool)
    sub_lines = shapely.linestrings(sub_seg.reshape(-1, 2, 2))
    ltree = shapely.STRtree(sub_lines)
    return {"seg": sub_seg, "lens": sub_lens, "curved": sub_cur, "lines": sub_lines, "tree": ltree}


def _internal_crease_v_vs_x(
    faces: list[Polygon],
    segs,
    *,
    seg_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (v_fan_ratio, x_diag_ratio) separating V/W square-to-round creases from X-cross vertical risers."""
    n = len(faces)
    v_fan = np.zeros(n, dtype=np.float32)
    x_diag = np.zeros(n, dtype=np.float32)
    if not n or segs is None or not len(segs.seg):
        return v_fan, x_diag
    f_arr = np.asarray(faces, dtype=object)
    areas = shapely.area(f_arr)
    a_ok = np.flatnonzero((areas >= 4.0) & (areas <= 4000.0))
    if not len(a_ok):
        return v_fan, x_diag
    mrrs = shapely.minimum_rotated_rectangle(f_arr[a_ok])
    mrr_areas = shapely.area(mrrs)
    rf_ok = (areas[a_ok] / np.maximum(mrr_areas, 1e-9)) >= 0.85
    if not rf_ok.any():
        return v_fan, x_diag
    c_idx = a_ok[rf_ok]
    c_mrr_verts = hf._bulk_ring_coords(mrrs[rf_ok])
    cands = [(fi, faces[fi], coords) for fi, coords in zip(c_idx.tolist(), c_mrr_verts) if len(coords) == 4]
    if not cands:
        return v_fan, x_diag
    c_polys = np.asarray([c[1] for c in cands], dtype=object)

    if seg_cache is not None and "tree" in seg_cache:
        sub = seg_cache["seg"]
        slens = seg_cache["lens"]
        ltree = seg_cache["tree"]
        if not len(sub):
            return v_fan, x_diag
        need_len_check = True
    else:
        fb = shapely.bounds(c_polys)
        sub = _grid_filter_segs(segs.seg, fb, pad=1.5)
        if not len(sub):
            return v_fan, x_diag
        slens = np.hypot(sub[:, 2] - sub[:, 0], sub[:, 3] - sub[:, 1])
        ok_sl = slens >= 0.8
        if not ok_sl.any():
            return v_fan, x_diag
        sub = sub[ok_sl]
        slens = slens[ok_sl]
        ltree = shapely.STRtree(shapely.linestrings(sub.reshape(-1, 2, 2)))
        need_len_check = False

    inners = shapely.buffer(c_polys, -0.4, quad_segs=4)
    non_emp = ~shapely.is_empty(inners)
    if not non_emp.any():
        return v_fan, x_diag
    ne_idx = np.flatnonzero(non_emp)
    ci_q, hi_q = ltree.query(inners[ne_idx], predicate="intersects")
    if not len(ci_q):
        return v_fan, x_diag
    if need_len_check:
        ok_h = slens[hi_q] >= 0.8
        if not ok_h.any():
            return v_fan, x_diag
        ci_q, hi_q = ci_q[ok_h], hi_q[ok_h]

    ord_q = np.argsort(ci_q, kind="quicksort")
    ci_s, hi_s = ci_q[ord_q], hi_q[ord_q]
    chg = np.flatnonzero(ci_s[1:] != ci_s[:-1]) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(ci_s)]

    for a_g, b_g in zip(starts.tolist(), ends.tolist()):
        c_loc = int(ne_idx[int(ci_s[a_g])])
        fi, f, coords = cands[c_loc]
        hs = hi_s[a_g:b_g]
        mids = 0.5 * (coords + np.roll(coords, -1, axis=0))
        d02 = float(np.hypot(*(coords[2] - coords[0])))
        d13 = float(np.hypot(*(coords[3] - coords[1])))
        tol = max(1.2, 0.14 * min(d02, d13))
        p0 = sub[hs, :2]
        p1 = sub[hs, 2:]
        dc0 = np.hypot(coords[None, :, 0] - p0[:, 0:1], coords[None, :, 1] - p0[:, 1:2])
        dc1 = np.hypot(coords[None, :, 0] - p1[:, 0:1], coords[None, :, 1] - p1[:, 1:2])
        c0 = np.argmin(dc0, axis=1)
        c1 = np.argmin(dc1, axis=1)
        rows = np.arange(len(hs))
        d0_min = dc0[rows, c0]
        d1_min = dc1[rows, c1]
        is_x_cand = (d0_min <= tol) & (d1_min <= tol) & (np.abs(c0 - c1) == 2)
        need_v = (~is_x_cand) & ((d0_min <= tol) | (d1_min <= tol))
        is_v_cand = np.zeros(len(hs), dtype=bool)
        if need_v.any():
            nv_idx = np.flatnonzero(need_v)
            dm0 = np.hypot(mids[None, :, 0] - p0[nv_idx, 0:1], mids[None, :, 1] - p0[nv_idx, 1:2]).min(axis=1)
            dm1 = np.hypot(mids[None, :, 0] - p1[nv_idx, 0:1], mids[None, :, 1] - p1[nv_idx, 1:2]).min(axis=1)
            is_v_cand[nv_idx] = ((d0_min[nv_idx] <= tol) & (dm1 <= tol * 1.4)) | ((d1_min[nv_idx] <= tol) & (dm0 <= tol * 1.4))
        elig = is_x_cand | is_v_cand
        if not elig.any():
            continue
        el_idx = np.flatnonzero(elig)
        mid_pts = shapely.points(0.5 * (p0[el_idx] + p1[el_idx]))
        dists = shapely.distance(f.exterior, mid_pts)
        ok_d = dists >= 0.6
        if ok_d.any():
            ok_idx = el_idx[ok_d]
            x_diag[fi] = min(float(int(is_x_cand[ok_idx].sum())) / 2.0, 1.5)
            v_fan[fi] = min(float(int(is_v_cand[ok_idx].sum())) / 2.0, 1.5)
    return v_fan, x_diag


def compute_m5_v3_features(
    faces: list[Polygon],
    X63: np.ndarray,
    P: np.ndarray,
    segs=None,
    *,
    seg_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute 32f post-NMS object-graph + V-fan/X-riser features on surviving objects."""
    n = len(faces)
    out = np.zeros((n, len(M5_V3_FEATURES)), dtype=np.float32)
    if n == 0:
        return out
    out[:, 0:8] = P
    out[:, 8] = 1.0 - P[:, 0]
    part = np.sort(P, axis=1)
    out[:, 9] = part[:, -1] - part[:, -2]
    p_clip = np.clip(P, 1e-6, 1.0)
    out[:, 10] = -np.sum(p_clip * np.log(p_clip), axis=1)
    out[:, 11:24] = X63[:, _M5_V3_GEOM_IDX]
    vf, xd = _internal_crease_v_vs_x(faces, segs, seg_cache=seg_cache)
    out[:, 30] = vf
    out[:, 31] = xd
    if n == 1:
        out[0, 24] = 1.0
        out[0, 25] = float(X63[0, _COL63["aspect"]])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    arr = np.asarray(faces, dtype=object)
    areas = shapely.area(arr)
    mrrs = shapely.minimum_rotated_rectangle(arr)
    mrr_verts = hf._bulk_ring_coords(mrrs)
    ls_arr = np.zeros(n, dtype=np.float64)
    ss_arr = np.zeros(n, dtype=np.float64)
    ax_arr = np.zeros((n, 2), dtype=np.float64)
    ax_arr[:, 0] = 1.0
    for i_m, rr in enumerate(mrr_verts):
        if len(rr) >= 4:
            v0 = rr[1] - rr[0]
            v1 = rr[2] - rr[1]
            l0 = float(np.hypot(v0[0], v0[1]))
            l1 = float(np.hypot(v1[0], v1[1]))
            if l0 >= l1:
                ls_arr[i_m], ss_arr[i_m] = l0, l1
                ax_arr[i_m] = v0 / max(l0, 1e-9)
            else:
                ls_arr[i_m], ss_arr[i_m] = l1, l0
                ax_arr[i_m] = v1 / max(l1, 1e-9)
    cents = shapely.get_coordinates(shapely.centroid(arr))
    asp_arr = ls_arr / np.maximum(ss_arr, 1e-6)

    tree = shapely.STRtree(arr)
    bufs = shapely.buffer(arr, 1.2, quad_segs=2)
    qi, qj = tree.query(bufs, predicate="intersects")
    mk = qi < qj
    qi, qj = qi[mk], qj[mk]

    adj: list[set[int]] = [set() for _ in range(n)]
    end_widths: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    sidewall_wider = np.zeros(n, dtype=np.float32)
    cls_arg = np.argmax(P[:, 1:], axis=1) + 1

    if len(qi):
        ia_v = hf._fast_inter_area(arr, arr, areas, areas, qi, qj)
        non_ov = (ia_v / np.maximum(np.minimum(areas[qi], areas[qj]), 1e-9)) < 0.25
        if non_ov.any():
            qi_k, qj_k = qi[non_ov], qj[non_ov]
            ext_rings = shapely.get_exterior_ring(arr)
            ext_bufs = shapely.buffer(ext_rings, 0.9, quad_segs=2)
            sh_v = shapely.length(shapely.intersection(ext_bufs[qi_k], ext_rings[qj_k]))
            ok_sh = sh_v >= 1.2
            for u, v, sh in zip(qi_k[ok_sh].tolist(), qj_k[ok_sh].tolist(), sh_v[ok_sh].tolist()):
                adj[u].add(v)
                adj[v].add(u)
                ax_cos = abs(float(ax_arr[u] @ ax_arr[v]))
                dv = cents[v] - cents[u]
                dn = float(np.hypot(dv[0], dv[1]))
                if dn > 1e-6:
                    du = dv / dn
                    if abs(float(du @ ax_arr[u])) >= 0.45 and sh >= 0.45 * min(ss_arr[u], ss_arr[v]):
                        end_widths[u].append((1 if float(du @ ax_arr[u]) >= 0 else -1, float(ss_arr[v])))
                    elif ax_cos >= 0.90 and ss_arr[v] >= 1.5 * ss_arr[u] and sh >= 0.55 * ls_arr[u] and cls_arg[v] == 1:
                        sidewall_wider[u] = 1.0
                    du_rev = -du
                    if abs(float(du_rev @ ax_arr[v])) >= 0.45 and sh >= 0.45 * min(ss_arr[u], ss_arr[v]):
                        end_widths[v].append((1 if float(du_rev @ ax_arr[v]) >= 0 else -1, float(ss_arr[u])))
                    elif ax_cos >= 0.90 and ss_arr[u] >= 1.5 * ss_arr[v] and sh >= 0.55 * ls_arr[v] and cls_arg[u] == 1:
                        sidewall_wider[v] = 1.0

    comp = np.full(n, -1, dtype=np.int32)
    cid = 0
    for i in range(n):
        if comp[i] >= 0:
            continue
        q, members = [i], []
        comp[i] = cid
        while q:
            u = q.pop()
            members.append(u)
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = cid
                    q.append(v)
        c_sz = float(min(len(members), 30))
        c_asp = float(max(asp_arr[m] for m in members))
        for m in members:
            out[m, 24] = c_sz
            out[m, 25] = c_asp
        cid += 1

    for i in range(n):
        out[i, 26] = float(min(len(adj[i]), 8))
        sides = {s for s, _ in end_widths[i]}
        out[i, 27] = float(len(sides))
        if len(sides) >= 2:
            w_pos = max(w for s, w in end_widths[i] if s > 0)
            w_neg = max(w for s, w in end_widths[i] if s < 0)
            out[i, 28] = max(w_pos, w_neg) / max(min(w_pos, w_neg), 1e-6)
        elif end_widths[i]:
            out[i, 28] = 1.0
        out[i, 29] = float(sidewall_wider[i] if len(adj[i]) <= 1 else 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def propose_open_end_candidates(
    segs,
    picked: np.ndarray,
    curved: np.ndarray,
    existing_polys: list[Polygon],
    page_p90_short: float = 15.0,
    *,
    acc_ss: np.ndarray | list[float] | None = None,
) -> list[dict[str, Any]]:
    """Fast local-neighborhood CAD proposer closing 3-sided open-mouth ducts & reducers on UNCOVERED picked strokes ONLY."""
    off = segs.shape_offsets
    if existing_polys:
        ex_arr = np.asarray(existing_polys, dtype=object)
        valid_m = shapely.is_valid(ex_arr) & (~shapely.is_empty(ex_arr))
        ebufs = shapely.buffer(shapely.get_exterior_ring(ex_arr[valid_m]), 1.6, quad_segs=4) if valid_m.any() else np.empty(0, dtype=object)
        et_acc = shapely.STRtree(ebufs) if len(ebufs) else None
        pt_acc = shapely.STRtree(ex_arr)
        if acc_ss is not None and len(acc_ss) == len(existing_polys):
            acc_ss_arr = np.asarray(acc_ss, dtype=np.float64)
        else:
            mrr_ex = hf._bulk_ring_coords(shapely.minimum_rotated_rectangle(ex_arr))
            acc_ss_arr = np.zeros(len(existing_polys), dtype=np.float64)
            for k_e, rr in enumerate(mrr_ex):
                if len(rr) >= 4:
                    l0 = float(np.hypot(*(rr[1] - rr[0])))
                    l1 = float(np.hypot(*(rr[2] - rr[1])))
                    acc_ss_arr[k_e] = min(l0, l1)
    else:
        et_acc = None
        pt_acc = None
        acc_ss_arr = np.zeros(0, dtype=np.float64)

    cand_sids = []
    cand_mids = []
    for si in np.flatnonzero(picked):
        a, b = int(off[si]), int(off[si + 1])
        if a >= b:
            continue
        s = segs.seg[a:b]
        lens = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
        k = int(np.argmax(lens))
        if lens[k] < 1.0:
            continue
        cand_sids.append(int(si))
        cand_mids.append((0.5 * (s[k, 0] + s[k, 2]), 0.5 * (s[k, 1] + s[k, 3])))

    if not cand_sids:
        return []
    if et_acc is None:
        uncov_sids = cand_sids
    else:
        hit_q, _ = et_acc.query(shapely.points(np.asarray(cand_mids, dtype=np.float64)), predicate="intersects")
        cov_mask = np.zeros(len(cand_sids), dtype=bool)
        if len(hit_q):
            cov_mask[hit_q] = True
        uncov_sids = [cand_sids[k] for k in np.flatnonzero(~cov_mask).tolist()]

    if not uncov_sids:
        return []

    max_mouth = float(np.clip(page_p90_short * 3.8, 18.0, 72.0))
    uncov_mask = np.zeros(len(picked), dtype=bool)
    uncov_mask[uncov_sids] = True
    u_seg = segs.seg[uncov_mask[segs.owner]]
    if not len(u_seg):
        return []
    utree = shapely.STRtree(shapely.linestrings(u_seg.reshape(-1, 2, 2)))

    pk_mask = picked[segs.owner]
    pk_seg_all = segs.seg[pk_mask]
    pk_own_all = segs.owner[pk_mask]
    pk_mid = 0.5 * (pk_seg_all[:, :2] + pk_seg_all[:, 2:])
    ukdt = cKDTree(np.vstack([u_seg[:, :2], u_seg[:, 2:]]))
    d_near, _ = ukdt.query(pk_mid, distance_upper_bound=60.0)
    loc_m = np.isfinite(d_near)
    if not loc_m.any():
        return []

    sseg = pk_seg_all[loc_m]
    own = pk_own_all[loc_m]
    raw_chains = hf._chains(sseg, own)
    brk = np.r_[True, (own[1:] != own[:-1]) | (np.abs(sseg[1:, :2] - sseg[:-1, 2:]).max(1) > 1e-6)]
    c_flag = curved[own[np.flatnonzero(brk)]]
    chains, curved_chain = hf._merged_chains(raw_chains, c_flag)
    if not len(chains):
        return []

    dash_caps = hf._caps(chains, curved_chain, already_merged=True)
    all_lines_merged = list(chains)
    if dash_caps is not None and len(dash_caps):
        lm = linemerge(unary_union(list(chains) + list(dash_caps)))
        if lm.geom_type == "LineString":
            all_lines_merged = [lm]
        elif lm.geom_type == "MultiLineString":
            all_lines_merged = list(lm.geoms)
        else:
            all_lines_merged = [g for g in getattr(lm, "geoms", []) if g.geom_type == "LineString"]

    lines_arr = np.asarray(all_lines_merged, dtype=object)
    clens = shapely.length(lines_arr)
    ge2 = np.flatnonzero(clens >= 2.0)
    if not len(ge2):
        return []
    sub_l = lines_arr[ge2]
    coords_l, idx_l = shapely.get_coordinates(sub_l, return_index=True)
    if not len(idx_l):
        return []
    chg_l = np.flatnonzero(idx_l[1:] != idx_l[:-1]) + 1
    st_l = np.r_[0, chg_l]
    en_l = np.r_[chg_l, len(idx_l)]
    npts_l = en_l - st_l
    gid_l = ge2[idx_l[st_l]]

    p0_l = coords_l[st_l]
    p1_l = coords_l[en_l - 1]
    span_l = np.hypot(p1_l[:, 0] - p0_l[:, 0], p1_l[:, 1] - p0_l[:, 1])
    ok_span = (npts_l >= 2) & (span_l >= 0.8)
    is2_l = ok_span & (npts_l == 2)
    ism_l = ok_span & (npts_l > 2)

    pts_l: list[np.ndarray] = []
    dir_l: list[np.ndarray] = []
    own_l: list[np.ndarray] = []
    end_l: list[np.ndarray] = []
    if is2_l.any():
        g2 = np.flatnonzero(is2_l)
        dv2 = p1_l[g2] - p0_l[g2]
        u2 = dv2 / span_l[g2, None]
        o2 = gid_l[g2]
        n2 = len(g2)
        pts_l.extend([p0_l[g2], p1_l[g2]])
        dir_l.extend([-u2, u2])
        own_l.extend([o2, o2])
        end_l.extend([np.zeros(n2, dtype=np.int8), np.ones(n2, dtype=np.int8)])
    m_pts, m_dir, m_own, m_end = [], [], [], []
    for gk in np.flatnonzero(ism_l).tolist():
        xy = coords_l[st_l[gk]:en_l[gk]]
        oi_g = int(gid_l[gk])
        for ek, at_start in ((0, True), (1, False)):
            a_pt = xy[0] if at_start else xy[-1]
            u = hf._end_dir(xy, at_start, min_chord=1.0)
            if u is not None:
                m_pts.append(a_pt)
                m_dir.append(u)
                m_own.append(oi_g)
                m_end.append(ek)
    if m_pts:
        pts_l.append(np.asarray(m_pts, dtype=np.float64))
        dir_l.append(np.asarray(m_dir, dtype=np.float64))
        own_l.append(np.asarray(m_own, dtype=np.int64))
        end_l.append(np.asarray(m_end, dtype=np.int8))
    if not pts_l:
        return []
    pts_arr = np.vstack(pts_l)
    if len(pts_arr) < 2:
        return []
    dirs_arr = np.vstack(dir_l)
    owner_arr = np.concatenate(own_l)
    end_arr = np.concatenate(end_l)
    ord_ep = np.lexsort((end_arr, owner_arr))
    pts_arr = pts_arr[ord_ep]
    dirs_arr = dirs_arr[ord_ep]
    owner_arr = owner_arr[ord_ep]

    ep_geoms = shapely.points(pts_arr)
    u_hit_k, _ = utree.query(ep_geoms, predicate="dwithin", distance=3.0)
    if not len(u_hit_k):
        return []
    near_u = np.unique(u_hit_k)
    ctree = shapely.STRtree(lines_arr)
    c_loc, c_idx = ctree.query(ep_geoms[near_u], predicate="dwithin", distance=1.0)
    blocked = np.zeros(len(near_u), dtype=bool)
    if len(c_loc):
        other_c = c_idx != owner_arr[near_u[c_loc]]
        if other_c.any():
            blocked[c_loc[other_c]] = True
    oidx = near_u[~blocked]
    if len(oidx) < 2:
        return []
    opts = pts_arr[oidx]
    odirs = dirs_arr[oidx]
    cpairs = cKDTree(opts).query_pairs(r=max_mouth, output_type="ndarray")
    if not len(cpairs):
        return []

    pk_lines = shapely.linestrings(sseg.reshape(-1, 2, 2))
    pk_tree = shapely.STRtree(pk_lines)

    raw_bars = []
    for i, j in cpairs:
        i, j = int(i), int(j)
        p0, p1 = opts[i], opts[j]
        dv = p1 - p0
        d = float(np.hypot(dv[0], dv[1]))
        if d < 2.2 or d > max_mouth:
            continue
        b = dv / d
        n_bar = np.array([-b[1], b[0]])
        u, v = odirs[i], odirs[j]
        if float(u @ n_bar) * float(v @ n_bar) <= 0.0:
            continue
        u_dot_v = float(u @ v)
        if u_dot_v < 0.25 or abs(float(u @ b)) > 0.65 or abs(float(v @ b)) > 0.65:
            continue
        bar_line = LineString([(p0[0], p0[1]), (p1[0], p1[1])])
        inner_bar = LineString([(p0[0] + 0.08 * dv[0], p0[1] + 0.08 * dv[1]), (p1[0] - 0.08 * dv[0], p1[1] - 0.08 * dv[1])])
        if len(pk_tree.query(inner_bar, predicate="crosses")):
            continue
        raw_bars.append((i, j, bar_line, d, u_dot_v))

    if not raw_bars:
        return []

    bar_fb = shapely.bounds(np.asarray([rb[2] for rb in raw_bars], dtype=object))
    unp_seg = segs.seg[(~picked)[segs.owner]]
    sub_unp = _grid_filter_segs(unp_seg, bar_fb, pad=1.5) if len(unp_seg) else np.zeros((0, 4), dtype=segs.seg.dtype)
    unp_lines = shapely.linestrings(sub_unp.reshape(-1, 2, 2)) if len(sub_unp) else []
    unp_tree = shapely.STRtree(unp_lines) if len(unp_lines) else None

    cap_bars = []
    for i, j, bar_line, d, u_dot_v in raw_bars:
        unp_cov = 0.0
        if unp_tree is not None:
            bb = bar_line.buffer(1.2)
            hits = unp_tree.query(bb, predicate="intersects")
            if len(hits):
                unp_cov = min(1.0, sum(float(unp_lines[int(h)].intersection(bb).length) for h in hits) / max(d, 1e-6))
        cap_bars.append((i, j, bar_line, d, u_dot_v, unp_cov))

    if not cap_bars:
        return []
    cap_bars.sort(key=lambda x: (-x[5] * 0.45 - x[4] * 0.45 + 0.008 * x[3]))
    used_ep: set[int] = set()
    chosen_caps = []
    for item in cap_bars:
        if item[0] in used_ep or item[1] in used_ep:
            continue
        used_ep.add(item[0])
        used_ep.add(item[1])
        chosen_caps.append(item)

    apk_tree = ctree
    cands, seen_polys = [], []
    for _, _, bar_line, d, u_dot_v, unp_cov in chosen_caps:
        bx0, by0, bx1, by1 = bar_line.bounds
        pad = max(d * 4.5, 50.0)
        roi_box = box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        loc_lines = [all_lines_merged[int(k)] for k in apk_tree.query(roi_box, predicate="intersects")] + [bar_line]
        for other in chosen_caps:
            if other[2] is not bar_line and other[2].intersects(roi_box):
                loc_lines.append(other[2])
        bar_buf = bar_line.buffer(0.8)
        for f in polygonize(unary_union(loc_lines)):
            if f.area < 4.0:
                continue
            sh_bar = float(f.exterior.intersection(bar_buf).length)
            if sh_bar < 0.70 * d:
                continue
            per = max(float(f.exterior.length), 1e-6)
            virt_frac = sh_bar / per
            if virt_frac > 0.45:
                continue
            if pt_acc is not None:
                fa = max(float(f.area), 1e-9)
                if any(
                    float(f.intersection(existing_polys[int(eidx)]).area)
                    / max(min(fa, float(existing_polys[int(eidx)].area)), 1e-9)
                    >= 0.30
                    for eidx in pt_acc.query(f, predicate="intersects")
                ):
                    continue
            if any(float(f.intersection(sp).area) / max(float(f.union(sp).area), 1e-9) >= 0.70 for sp in seen_polys):
                continue
            if float(f.area) / max(float(f.convex_hull.area), 1e-9) < 0.85:
                continue
            f_ebuf = f.exterior.buffer(0.9)
            pk_cov_len = sum(float(pk_lines[int(h)].intersection(f_ebuf).length) for h in pk_tree.query(f_ebuf, predicate="intersects"))
            pk_bdry_frac = min(1.0, pk_cov_len / per)
            if pk_bdry_frac < 0.32:
                continue
            n_touch = 0
            best_wm = 0.0
            my_ss = hf._mrr_axes(f)[1]
            if pt_acc is not None:
                for eidx in pt_acc.query(f.buffer(1.2), predicate="intersects"):
                    ep = existing_polys[int(eidx)]
                    if float(f.exterior.buffer(1.0).intersection(ep.exterior).length) >= 1.5:
                        n_touch += 1
                        wm = min(my_ss, float(acc_ss_arr[int(eidx)])) / max(my_ss, float(acc_ss_arr[int(eidx)]), 1e-6)
                        if wm > best_wm:
                            best_wm = wm
            seen_polys.append(f)
            cands.append({
                "poly": f,
                "mouth_to_p90": min(d / max(page_p90_short, 2.0), 6.0),
                "u_dot_v": u_dot_v,
                "unp_cov": unp_cov,
                "virt_frac": virt_frac,
                "pk_bdry_frac": pk_bdry_frac,
                "n_touch_acc": float(min(n_touch, 6)),
                "touch_wm": best_wm,
            })
    return cands


def _apply_exact_v_triangle_rule(
    objs: list[dict],
    segs,
    *,
    pre_polys: list | None = None,
    seg_cache: dict[str, Any] | None = None,
    changed_out: list[tuple[int, str, str]] | None = None,
) -> int:
    """Apply exact corner-to-apex Square-to-Round V-triangle rule (grid-accelerated; immune to X-risers & cross-hatching)."""
    if not objs or segs is None or not len(segs.seg):
        return 0
    use_pre = pre_polys is not None and len(pre_polys) == len(objs)
    polys: list[Polygon | None] = []
    elig_idx: list[int] = []
    for idx, o in enumerate(objs):
        if use_pre and pre_polys[idx] is not None and pre_polys[idx].geom_type == "Polygon" and not pre_polys[idx].is_empty:
            p = pre_polys[idx]
        else:
            v = o.get("vertices") or []
            p = _safe_poly(Polygon(v)) if len(v) >= 3 else None
        polys.append(p)
        if p is not None and o.get("shape_name") in ("Duct", "Concentric Reducer", "Chân rẽ"):
            elig_idx.append(idx)
    if not elig_idx:
        return 0

    el_arr = np.asarray([polys[i] for i in elig_idx], dtype=object)
    el_areas = shapely.area(el_arr)
    a_ok = (el_areas >= 1.0) & (el_areas <= 4000.0)
    if not a_ok.any():
        return 0
    a_loc = np.flatnonzero(a_ok)
    sub_arr = el_arr[a_loc]
    sub_areas = el_areas[a_loc]
    hull_a = shapely.area(shapely.convex_hull(sub_arr))
    hf_ok = (sub_areas / np.maximum(hull_a, 1e-9)) >= 0.92
    if not hf_ok.any():
        return 0
    h_loc = a_loc[hf_ok]
    sub_arr2 = el_arr[h_loc]
    mrr_verts = hf._bulk_ring_coords(shapely.minimum_rotated_rectangle(sub_arr2))
    cands: list[tuple[int, Polygon]] = []
    for loc_k, rr in zip(h_loc.tolist(), mrr_verts):
        if len(rr) >= 4:
            l0 = float(np.hypot(*(rr[1] - rr[0])))
            l1 = float(np.hypot(*(rr[2] - rr[1])))
            ls, ss = (l0, l1) if l0 >= l1 else (l1, l0)
            if ss >= 0.70 and (ls / max(ss, 1e-6)) <= 3.8:
                oi = elig_idx[loc_k]
                cands.append((oi, polys[oi]))
    if not cands:
        return 0

    cand_arr = np.asarray([p for _, p in cands], dtype=object)
    simps = shapely.simplify(cand_arr, 0.25, preserve_topology=True)
    sverts = hf._bulk_ring_coords(simps)
    quad_cands: list[tuple[int, Polygon, np.ndarray, list[LineString], list[float], float]] = []
    for (oi, p), coords in zip(cands, sverts):
        if len(coords) != 4:
            continue
        ev = np.roll(coords, -1, axis=0) - coords
        elens = np.hypot(ev[:, 0], ev[:, 1]).tolist()
        min_e = min(elens)
        if min_e < 0.70:
            continue
        edges = [LineString([coords[k], coords[(k + 1) % 4]]) for k in range(4)]
        quad_cands.append((oi, p, coords, edges, elens, min_e))
    if not quad_cands:
        return 0

    q_arr = np.asarray([c[1] for c in quad_cands], dtype=object)
    if seg_cache is not None and "tree" in seg_cache:
        sub = seg_cache["seg"]
        sub_lens = seg_cache["lens"]
        ltree = seg_cache["tree"]
        if not len(sub):
            return 0
    else:
        fb = shapely.bounds(q_arr)
        sub = _grid_filter_segs(segs.seg, fb, pad=1.5)
        if not len(sub):
            return 0
        sub_lens = np.hypot(sub[:, 2] - sub[:, 0], sub[:, 3] - sub[:, 1])
        ltree = shapely.STRtree(shapely.linestrings(sub.reshape(-1, 2, 2)))

    in_radii = np.array([-min(0.25, 0.14 * c[5]) for c in quad_cands], dtype=np.float64)
    inners = shapely.buffer(q_arr, in_radii, quad_segs=4)
    non_emp = ~shapely.is_empty(inners)
    if not non_emp.any():
        return 0
    ne_idx = np.flatnonzero(non_emp)
    ci_q, hi_q = ltree.query(inners[ne_idx], predicate="intersects")
    if not len(ci_q):
        return 0
    ok_sl = sub_lens[hi_q] >= 0.15
    if not ok_sl.any():
        return 0
    ci_q, hi_q = ci_q[ok_sl], hi_q[ok_sl]

    ord_q = np.argsort(ci_q, kind="quicksort")
    ci_s, hi_s = ci_q[ord_q], hi_q[ord_q]
    chg = np.flatnonzero(ci_s[1:] != ci_s[:-1]) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(ci_s)]

    ptree = None
    n_fix = 0
    for a_g, b_g in zip(starts.tolist(), ends.tolist()):
        q_loc = int(ne_idx[int(ci_s[a_g])])
        idx, p, coords, edges, elens, min_e = quad_cands[q_loc]
        hs = hi_s[a_g:b_g]
        tol = min(1.8, max(0.32, 0.22 * min_e)) if min_e < 4.0 else max(0.75, min(1.8, 0.14 * min_e))
        min_mid_d = min(0.40, max(0.10, 0.14 * min_e)) if min_e < 4.0 else max(0.40, 0.06 * min_e)
        p0_all = sub[hs, :2]
        p1_all = sub[hs, 2:]
        mids_g = shapely.points(0.5 * (p0_all + p1_all))
        mdists = shapely.distance(p.exterior, mids_g)
        ok_m = mdists >= min_mid_d
        n_in = int(ok_m.sum())
        if n_in > 12 or n_in < 2:
            continue
        km = np.flatnonzero(ok_m)
        ok_l = sub_lens[hs[km]] >= 0.45 * min_e
        if int(ok_l.sum()) < 2:
            continue
        kl = km[ok_l]
        dp0 = shapely.distance(p, shapely.points(p0_all[kl]))
        dp1 = shapely.distance(p, shapely.points(p1_all[kl]))
        ok_p = (dp0 <= tol) & (dp1 <= tol)
        if int(ok_p.sum()) < 2:
            continue
        chords = [(p0_all[k_i], p1_all[k_i]) for k_i in kl[ok_p].tolist()]
        eb_hit = -1
        for eb, eo in ((0, 2), (2, 0), (1, 3), (3, 1)):
            c_a, c_b = coords[eb], coords[(eb + 1) % 4]
            e_opp = edges[eo]
            la, lb = [], []
            for p0, p1 in chords:
                da0 = float(np.hypot(*(p0 - c_a)))
                db0 = float(np.hypot(*(p0 - c_b)))
                da1 = float(np.hypot(*(p1 - c_a)))
                db1 = float(np.hypot(*(p1 - c_b)))
                do0 = float(e_opp.distance(Point(p0[0], p0[1])))
                do1 = float(e_opp.distance(Point(p1[0], p1[1])))
                if da0 <= tol and do1 <= tol:
                    if 0.15 <= float(e_opp.project(Point(p1[0], p1[1]), normalized=True)) <= 0.85:
                        la.append(p1)
                elif da1 <= tol and do0 <= tol:
                    if 0.15 <= float(e_opp.project(Point(p0[0], p0[1]), normalized=True)) <= 0.85:
                        la.append(p0)
                if db0 <= tol and do1 <= tol:
                    if 0.15 <= float(e_opp.project(Point(p1[0], p1[1]), normalized=True)) <= 0.85:
                        lb.append(p1)
                elif db1 <= tol and do0 <= tol:
                    if 0.15 <= float(e_opp.project(Point(p0[0], p0[1]), normalized=True)) <= 0.85:
                        lb.append(p0)
            for pa in la:
                for pb in lb:
                    if float(np.hypot(*(pa - pb))) <= tol * 1.4:
                        eb_hit = eb
                        break
                if eb_hit >= 0:
                    break
            if eb_hit >= 0:
                break
        if eb_hit < 0:
            continue
        sn = objs[idx]["shape_name"]
        new_sn = None
        if sn == "Duct":
            if ptree is None:
                ptree = shapely.STRtree([q if q is not None else Polygon() for q in polys])
            e_base = edges[eb_hit]
            lb_len = elens[eb_hit]
            ev_b = coords[(eb_hit + 1) % 4] - coords[eb_hit]
            eu = ev_b / max(lb_len, 1e-9)
            ebuf = e_base.buffer(1.2)
            side_tap = False
            for oj in ptree.query(ebuf, predicate="intersects"):
                oj = int(oj)
                if oj == idx or polys[oj] is None:
                    continue
                op = polys[oj]
                if float(op.exterior.intersection(ebuf).length) >= 0.60 * lb_len:
                    ols, _, oax = hf._mrr_axes(op)
                    if ols >= 1.85 * lb_len and op.area >= 2.2 * p.area and abs(float(eu @ oax)) >= 0.85:
                        side_tap = True
                        break
            new_sn = "Chân rẽ vuông tròn" if side_tap else "Concentric Reducer vuông tròn"
            n_fix += 1
        elif sn == "Concentric Reducer":
            new_sn = "Concentric Reducer vuông tròn"
        elif sn == "Chân rẽ":
            new_sn = "Chân rẽ vuông tròn"
        if new_sn is not None and new_sn != sn:
            objs[idx]["shape_name"] = new_sn
            if changed_out is not None:
                changed_out.append((idx, sn, new_sn))
    return n_fix


def _drop_acoustic_silencers(
    objs: list[dict],
    polys: list[Polygon],
    segs,
) -> tuple[list[dict], list[Polygon], int]:
    """Drop acoustic silencer housings (compact rectangular boxes filled with >= 10 equal-length
    parallel internal baffle lines running perpendicular to a flush-connected Reducer) and any
    narrow outer baffle strips that only border a dropped silencer."""
    if not objs or segs is None or not len(segs.seg):
        return objs, polys, 0
    red_polys = [
        p for o, p in zip(objs, polys)
        if "Reducer" in str(o.get("shape_name") or "") and p is not None and p.area > 0.0
    ]
    if not red_polys:
        return objs, polys, 0

    seg_xy = np.asarray(segs.seg, dtype=np.float64)
    sx0 = np.minimum(seg_xy[:, 0], seg_xy[:, 2])
    sx1 = np.maximum(seg_xy[:, 0], seg_xy[:, 2])
    sy0 = np.minimum(seg_xy[:, 1], seg_xy[:, 3])
    sy1 = np.maximum(seg_xy[:, 1], seg_xy[:, 3])

    sil_idx: set[int] = set()
    sil_polys: list[Polygon] = []
    for i, (o, p) in enumerate(zip(objs, polys)):
        if str(o.get("shape_name") or "") != "Duct" or p is None or p.area < 80.0:
            continue
        ls, ss, ax = hf._mrr_axes(p)
        if ss < 8.0 or ls < 10.0 or ls / max(ss, 1e-6) > 2.8:
            continue
        x0, y0, x1, y1 = p.bounds
        m = (sx1 >= x0) & (sx0 <= x1) & (sy1 >= y0) & (sy0 <= y1)
        if int(m.sum()) < 10:
            continue
        sub = seg_xy[m]
        dx = sub[:, 2] - sub[:, 0]
        dy = sub[:, 3] - sub[:, 1]
        lens = np.hypot(dx, dy)
        ok_l = (lens >= 0.50 * min(ls, ss)) & (lens <= 1.08 * max(ls, ss))
        if int(ok_l.sum()) < 10:
            continue
        sub = sub[ok_l]; dx = dx[ok_l]; dy = dy[ok_l]; lens = lens[ok_l]
        out_p = p.buffer(0.8, quad_segs=2)
        in_p = p.buffer(-0.4, quad_segs=2)
        if in_p.is_empty:
            continue
        mids = 0.5 * (sub[:, :2] + sub[:, 2:])
        ok_ep = (
            shapely.contains(in_p, shapely.points(mids))
            & shapely.contains(out_p, shapely.points(sub[:, :2]))
            & shapely.contains(out_p, shapely.points(sub[:, 2:]))
        )
        if int(ok_ep.sum()) < 10:
            continue
        sub = sub[ok_ep]; dx = dx[ok_ep]; dy = dy[ok_ep]; lens = lens[ok_ep]; mids = mids[ok_ep]
        ux = dx / np.maximum(lens, 1e-9)
        uy = dy / np.maximum(lens, 1e-9)
        nrm = np.array([-ax[1], ax[0]], dtype=np.float64)
        p_ext = p.exterior
        matched = False
        for flow_u, flow_L, perp_u, perp_W in ((ax, ls, nrm, ss), (nrm, ss, ax, ls)):
            al = (np.abs(ux * flow_u[0] + uy * flow_u[1]) >= 0.985) & (lens >= 0.55 * flow_L) & (lens <= 1.05 * flow_L)
            if int(al.sum()) >= 10:
                # Real acoustic silencers have parallel longitudinal baffles in ONE direction only;
                # reject 2D checkerboard mesh grilles / FCU boxes that also contain perpendicular bars!
                cross = (np.abs(ux * perp_u[0] + uy * perp_u[1]) >= 0.985) & (lens >= 0.50 * perp_W) & (lens <= 1.05 * perp_W)
                if int(cross.sum()) >= 4:
                    continue
                al_lens = lens[al]
                if float(np.std(al_lens)) / max(float(np.mean(al_lens)), 1e-6) > 0.10:
                    continue
                proj = mids[al, 0] * perp_u[0] + mids[al, 1] * perp_u[1]
                span = float(proj.max() - proj.min())
                if span >= 0.55 * perp_W and len(np.unique(np.round(proj / max(0.04 * perp_W, 0.5)))) >= 6:
                    for rp in red_polys:
                        if not rp.intersects(out_p):
                            continue
                        ig = p_ext.intersection(rp.exterior.buffer(0.8, quad_segs=2))
                        if float(ig.length) >= 0.65 * perp_W:
                            pts = shapely.get_coordinates(ig)
                            if len(pts) >= 2:
                                sp_p = float(np.ptp(pts[:, 0] * perp_u[0] + pts[:, 1] * perp_u[1]))
                                sp_f = float(np.ptp(pts[:, 0] * flow_u[0] + pts[:, 1] * flow_u[1]))
                                if sp_p >= 0.65 * perp_W and sp_p > 2.0 * sp_f:
                                    matched = True
                                    break
            if matched:
                break
        if matched:
            sil_idx.add(i)
            sil_polys.append(p)

    if not sil_idx:
        return objs, polys, 0

    # Also drop narrow parallel baffle strips bordering a dropped silencer (e.g. outer silencer fin strips)
    sil_bufs = [sp.exterior.buffer(0.8, quad_segs=2) for sp in sil_polys]
    for i, (o, p) in enumerate(zip(objs, polys)):
        if i in sil_idx or p is None or p.area <= 0.0 or p.area > 60.0:
            continue
        ls, ss, _ = hf._mrr_axes(p)
        if ls / max(ss, 1e-6) < 4.5 or ss > 3.5:
            continue
        p_ext = p.exterior
        if any(float(p_ext.intersection(sb).length) >= 0.65 * ls for sb in sil_bufs):
            sil_idx.add(i)

    new_objs = [o for i, o in enumerate(objs) if i not in sil_idx]
    new_polys = [p for i, p in enumerate(polys) if i not in sil_idx]
    return new_objs, new_polys, len(sil_idx)


def _apply_sidewall_mieng_gio(
    objs: list[dict],
    obj_polys: list[Polygon],
    all_faces: list[Polygon],
    all_X63: np.ndarray,
    keep_mask: np.ndarray,
    *,
    include_mieng_gio: bool,
) -> tuple[list[dict], list[Polygon], list[dict]]:
    """Detect terminal rectangular sidewall grilles attached flush along the long side of a wider
    ``Duct`` (distinct from 45 deg beveled right-trapezoid ``Chân rẽ``):
      - Relabels any matching surviving ``Duct``/``Chân rẽ`` to ``Miệng gió`` (or removes it when
        ``include_mieng_gio=False``).
      - When ``include_mieng_gio=True``, also emits matching M3-dropped sidewall rectangular grilles
        as ``Miệng gió`` so grilles along a duct are detected consistently without threshold coin-flips."""
    if not objs:
        return objs, obj_polys, []

    o_arr = np.asarray(obj_polys, dtype=object)
    o_areas = shapely.area(o_arr)
    o_ebufs = shapely.buffer(shapely.get_exterior_ring(o_arr), 0.75, quad_segs=2)
    o_tree = shapely.STRtree(o_arr)
    o_mrr = [hf._mrr_axes(p) for p in obj_polys]
    o_names = [str(o.get("shape_name") or "") for o in objs]

    def _is_sidewall_rect(p: Polygon, skip_oi: int = -1) -> bool:
        pa = float(p.area)
        if not (4.0 <= pa <= 120.0):
            return False
        ls, ss, ax = hf._mrr_axes(p)
        if not (1.0 <= ss <= 8.0) or ls / max(ss, 1e-6) < 2.2:
            return False
        rf = pa / max(ls * ss, 1e-9)
        hfv = pa / max(float(p.convex_hull.area), 1e-9)
        if rf < 0.91 or hfv < 0.95:
            return False
        sv = np.asarray(shapely.simplify(p, 0.35, preserve_topology=True).exterior.coords)[:-1]
        if len(sv) != 4:
            return False
        sr, _, _ = hf._taper(sv)
        if sr < 0.88 or hf._par_gap_deg(sv) > 6.0:
            return False
        hits = [int(h) for h in o_tree.query(p.buffer(0.75, quad_segs=2), predicate="intersects") if int(h) != skip_oi]
        if not hits:
            return False
        p_ext = p.exterior
        host_sh = 0.0
        host_ducts = 0
        other_touch = 0
        for h in hits:
            if float(p.intersection(o_arr[h]).area) >= 0.15 * min(pa, float(o_areas[h])):
                if skip_oi < 0:
                    return False  # overlaps an existing FG object
                continue
            sh = float(p_ext.intersection(o_ebufs[h]).length)
            if sh < 0.75:
                continue
            hl, hs, hax = o_mrr[h]
            if (
                o_names[h] == "Duct"
                and float(o_areas[h]) >= 3.0 * pa
                and hl >= 1.6 * ls
                and abs(float(ax @ hax)) >= 0.92
                and ss < 0.55 * hs
            ):
                host_ducts += 1
                host_sh += sh
            elif abs(float(ax @ hax)) <= 0.25 and float(o_areas[h]) >= 4.0 * pa and sh <= 1.35 * ss + 3.0 and sh < 0.55 * ls:
                # Ignore an unrelated perpendicular trunk duct merely crossing past one short end
                continue
            else:
                other_touch += 1
        return host_ducts >= 1 and host_sh >= 0.72 * ls and other_touch == 0

    relabel_idx: set[int] = set()
    for oi, (o, p) in enumerate(zip(objs, obj_polys)):
        if o_names[oi] in ("Duct", "Chân rẽ") and _is_sidewall_rect(p, skip_oi=oi):
            relabel_idx.add(oi)

    extra_mg: list[dict] = []
    if relabel_idx:
        if include_mieng_gio:
            for oi in relabel_idx:
                objs[oi]["shape_name"] = "Miệng gió"
                objs[oi]["refined"] = "sidewall_mieng_gio"
        else:
            objs = [o for i, o in enumerate(objs) if i not in relabel_idx]
            obj_polys = [p for i, p in enumerate(obj_polys) if i not in relabel_idx]

    if include_mieng_gio and all_faces and len(all_X63):
        i_scov = _COL63["stroke_cov_frac"]
        drop_idx = np.flatnonzero(~keep_mask)
        added_polys: list[Polygon] = []
        for fi in drop_idx.tolist():
            if float(all_X63[fi, i_scov]) < 0.95:
                continue
            p = all_faces[fi]
            if not _is_sidewall_rect(p, skip_oi=-1):
                continue
            if added_polys and any(float(p.intersection(ap).area) >= 0.25 * min(float(p.area), float(ap.area)) for ap in added_polys):
                continue
            added_polys.append(p)
            extra_mg.append({
                "shape_name": "Miệng gió",
                "vertices": _verts2(p),
                "score": 0.90,
                "refined": "sidewall_mieng_gio",
            })

    return objs, obj_polys, extra_mg


def _verts2(poly) -> list[list[float]]:
    """Compact JSON-serializable exterior ring vertices rounded to 2 decimal places."""
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    return np.round(coords, 2).tolist()


# ---------------------------------------------------------------------------
# Unified Inference Entry Point (matches faces_first_hybrid contract + timing)
# ---------------------------------------------------------------------------
def predict_micro_hvac(
    segs,
    prob: np.ndarray,
    curved: np.ndarray,
    suite: dict[str, Any],
    *,
    engine: str = "micro_2m",
    thr: float = 0.50,
    fg_thr: float | None = None,
    m1_thr: float = 0.45,
    length: np.ndarray | None = None,
    attrs: dict | None = None,
    include_mieng_gio: bool = True,
    size_labels=(),
    timing_out: list[dict[str, Any]] | None = None,
    trace_out: dict[str, Any] | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Run CPU Micro-Model HVAC post-processing (``micro_2m`` [v3.1 champion] or ``micro_4m``).

    Returns ``(objects, cls_per_shape int8, inst_per_shape int32)`` — identical contract to ``faces_first_hybrid``.
    When ``trace_out`` dict is passed, populates compact JSON-serializable per-stage inspection snapshots
    (``m3``, ``m4``, ``m6``, ``m5``, ``counts``) with zero overhead when ``trace_out is None``.
    """
    prob = np.asarray(prob, dtype=np.float64)
    n = len(prob)
    classes = suite.get("classes") or CLASSES

    def _fill_trace(
        *,
        m3_kept: list | None = None,
        m3_drop: list | None = None,
        m3_total_drop: int = 0,
        m3_thr: float = 0.38,
        m4_kept: list | None = None,
        m4_supp: list | None = None,
        m4_kb: list | None = None,
        m4_guard: list | None = None,
        m6_res: list | None = None,
        m6_rej: list | None = None,
        m6_total_rej: int = 0,
        m5_chg: list | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        if trace_out is None:
            return
        trace_out.clear()
        trace_out.update({
            "m3": {
                "kept": m3_kept or [],
                "dropped": m3_drop or [],
                "total_dropped": int(m3_total_drop),
                "fg_thr": round(float(m3_thr), 4),
            },
            "m4": {
                "kept": m4_kept or [],
                "suppressed": m4_supp or [],
                "kept_both": m4_kb or [],
                "guarded": m4_guard or [],
            },
            "m6": {
                "rescued": m6_res or [],
                "rejected": m6_rej or [],
                "total_rejected": int(m6_total_rej),
            },
            "m5": {
                "changed": m5_chg or [],
            },
            "counts": counts or {
                "n_cand": 0, "n_miter": 0, "n_m3_kept": 0, "n_m3_drop": 0,
                "n_m4_pairs": 0, "n_m4_supp": 0, "n_m4_guard": 0, "n_m4_me_guard": 0, "n_m4_kb": 0,
                "n_m6_cand": 0, "n_m6_rescued": 0, "n_m5_changed": 0,
                "n_vt": 0, "n_s2r": 0, "n_mg": 0,
            },
        })

    if not (prob >= thr).any():
        _fill_trace(m3_thr=float(fg_thr) if fg_thr is not None else 0.38)
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)

    def _rec(stage: str, kind: str, dt_s: float, detail: str = "") -> None:
        if timing_out is not None:
            timing_out.append({"stage": stage, "kind": kind, "ms": round(dt_s * 1000.0, 2), "detail": detail})

    thrs = suite.get("thresholds") or {}
    m2_rep = float(thrs.get("m2_replace", 0.72))
    m2_keep = float(thrs.get("m2_keep_both", 0.45))
    has_v3 = "m3_pc_v3" in suite
    has_v2 = ("m3_pc_v2" in suite) and ("m4_pc_v2" in suite)
    use_v3_stack = (engine != "micro_4m") and has_v3
    use_v2_stack = (engine != "micro_4m") and (not use_v3_stack) and has_v2
    if fg_thr is None:
        eff_fg_thr = float(thrs.get("m3_fg", 0.38)) if use_v3_stack else (0.42 if use_v2_stack else 0.45)
    else:
        eff_fg_thr = float(fg_thr)

    t0 = time.perf_counter()
    if use_v3_stack:
        len_arr = np.asarray(length, dtype=np.float64) if length is not None else segs.shape_length().astype(np.float64)
        picked = _apply_f261_bridges(segs, prob, len_arr, thr)
        n_br = int(picked.sum() - (prob >= thr).sum())
        if n_br > 0:
            _rec("Nối cầu nét đứt đầu hở (F261)", "logic", time.perf_counter() - t0, f"+{n_br} nét")
    else:
        picked = prob >= thr

    # --- Stage 1: Candidate Faces ---
    n_miter = 0
    ext_flange_seams: dict[int, float] = {}
    if engine == "micro_4m":
        t0 = time.perf_counter()
        pairs_xy, Xm1 = propose_gap_links(segs, picked, curved)
        _rec("M1 tìm khe hở nét đứt (CAD)", "logic", time.perf_counter() - t0, f"{len(pairs_xy)} cặp")
        bridges: list[LineString] = []
        if len(pairs_xy):
            t0 = time.perf_counter()
            p_m1 = suite["m1_gap_linker"].predict_proba(Xm1)[:, 1]
            _rec("Model M1 · Gap & Dash Linker", "model", time.perf_counter() - t0, f"{len(pairs_xy)} cặp")
            t0 = time.perf_counter()
            bridges = select_m1_bridges(pairs_xy, p_m1, thr=m1_thr)
            _rec("M1 chọn cầu nối", "logic", time.perf_counter() - t0, f"{len(bridges)} cầu")
        t0 = time.perf_counter()
        faces = build_atomic_faces(segs, picked, curved, bridges)
        _rec("Dựng mặt phẳng CAD (atomic cycles)", "logic", time.perf_counter() - t0, f"{len(faces)} mặt")
    else:
        t0 = time.perf_counter()
        faces, src, inner, _ = hf.priority_candidates(segs, picked, curved=curved, return_t1_parents=True)
        faces, src, inner = hf._split_tangent_seams(faces, src, inner, segs, picked, curved)
        _rec("Dựng mặt phẳng CAD (priority_candidates)", "logic", time.perf_counter() - t0, f"{len(faces)} mặt")
        if len(faces) >= 2:
            t0 = time.perf_counter()
            faces, n_miter = merge_diagonal_miter_candidates(faces)
            if n_miter > 0:
                _rec("Gộp cặp mặt chéo Elbow vuông (Stage 1.5)", "logic", time.perf_counter() - t0, f"+{n_miter} mặt gộp")
            t0 = time.perf_counter()
            faces, n_flange, ext_flange_seams = bridge_thin_end_flanges(faces, segs, picked, return_ext_seam=True)
            if n_flange > 0:
                _rec("Nối khe bích mỏng Duct-phụ kiện (Stage 1.5b)", "logic", time.perf_counter() - t0, f"{n_flange} ống")

    if not faces:
        _fill_trace(m3_thr=eff_fg_thr)
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)

    # --- Optional Stage 2 (micro_4m): M2 Pairwise Face Merger ---
    if engine == "micro_4m" and len(faces) >= 2:
        m2_logic_s, m2_model_s = 0.0, 0.0
        n_pairs_tot, n_merged_tot = 0, 0
        cur, extra = list(faces), []
        for _ in range(2):
            t0 = time.perf_counter()
            pairs, Xm2 = propose_merge_pairs(cur)
            m2_logic_s += time.perf_counter() - t0
            if not len(pairs):
                break
            n_pairs_tot += len(pairs)
            t0 = time.perf_counter()
            probs_m2 = suite["m2_face_merger"].predict_proba(Xm2)[:, 1]
            m2_model_s += time.perf_counter() - t0
            t0 = time.perf_counter()
            order = np.argsort(-probs_m2)
            used, drop_set, new_m, any_rep = set(), set(), [], False
            for k in order.tolist():
                p = float(probs_m2[k])
                if p < m2_keep:
                    break
                i, j, u = pairs[k]
                if i in used or j in used:
                    continue
                if p >= m2_rep:
                    used.add(i); used.add(j); drop_set.add(i); drop_set.add(j)
                    new_m.append(u); n_merged_tot += 1; any_rep = True
                else:
                    extra.append(u)
            if not any_rep:
                m2_logic_s += time.perf_counter() - t0
                break
            cur = [f for idx, f in enumerate(cur) if idx not in drop_set] + new_m
            m2_logic_s += time.perf_counter() - t0
        faces = list(cur)
        if extra:
            t0 = time.perf_counter()
            arr = np.asarray(faces, dtype=object)
            tr = shapely.STRtree(arr)
            for u in extra:
                ua = float(u.area)
                dup = any(
                    float(u.intersection(faces[int(j)]).area)
                    / max(ua + float(faces[int(j)].area) - float(u.intersection(faces[int(j)]).area), 1e-9)
                    >= 0.88
                    for j in tr.query(u, predicate="intersects")
                )
                if not dup:
                    faces.append(u)
                    n_merged_tot += 1
            m2_logic_s += time.perf_counter() - t0
        _rec("M2 tìm cặp mặt kề & union (CAD)", "logic", m2_logic_s, f"{n_pairs_tot} cặp -> {n_merged_tot} gộp")
        _rec("Model M2 · Pairwise Face Merger", "model", m2_model_s, f"{n_pairs_tot} cặp")

    # --- Stage 3: 63f CAD features + M3 Face Classifier ---
    t0 = time.perf_counter()
    ctx_s3: dict[str, Any] = {}
    X45 = hf.face_features(faces, segs, picked, curved, _ctx=ctx_s3)
    X63 = np.nan_to_num(
        hf._add_v19_topo_12(faces, X45, segs=segs, picked=picked, _ctx=ctx_s3).astype(np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    # Subtract ONLY the bridged collar's inner end-seam stroke length from ink_inside for faces
    # extended by Stage 1.5b so M3 evaluates the extended crisp Duct without false damper-bar ink penalty.
    if ext_flange_seams:
        i_ink_s3 = _COL63["log_ink_inside"]
        i_per_s3 = _COL63["log_perimeter"]
        i_pin_s3 = _COL63["picked_ink_in_ratio"]
        i_all_s3 = _COL63["all_ink_in_ratio"]
        i_idr_s3 = _COL63["ink_density_ratio"]
        i_scv_s3 = _COL63["stroke_cov_frac"]
        for fi_e, seam_l in ext_flange_seams.items():
            if 0 <= fi_e < len(X63):
                old_ink = float(np.expm1(max(float(X63[fi_e, i_ink_s3]), 0.0)))
                new_ink = max(old_ink - seam_l, 0.0)
                rlen_e = max(float(np.expm1(max(float(X63[fi_e, i_per_s3]), 0.0))), 1.0)
                X63[fi_e, i_ink_s3] = np.float32(np.log1p(new_ink))
                X63[fi_e, i_pin_s3] = np.float32(min(new_ink / rlen_e, 3.0))
                delta_r = (old_ink - new_ink) / rlen_e
                new_all = max(float(X63[fi_e, i_all_s3]) - delta_r, 0.0)
                X63[fi_e, i_all_s3] = np.float32(new_all)
                X63[fi_e, i_idr_s3] = np.float32(min(new_all / max(float(X63[fi_e, i_scv_s3]), 0.25), 15.0))
    picked_cache = ctx_s3.get("_picked_cache")
    cand_areas_s3 = ctx_s3.get("areas")
    ctx_s3.clear()
    _rec("Trích 63 đặc trưng hình học & topo", "logic", time.perf_counter() - t0, f"{len(faces)} mặt")

    if use_v3_stack:
        t0 = time.perf_counter()
        P = suite["m3_pc_v3"].predict_proba(X63).astype(np.float32)
        _rec("Model M3 v3.1 · Phân loại 8 lớp (3-HGB 63f)", "model", time.perf_counter() - t0, f"{len(faces)} mặt")
    elif use_v2_stack:
        t0 = time.perf_counter()
        P_pc = suite["m3_pc_v2"].predict_proba(X63).astype(np.float32)
        _rec("Model M3_PC v2 · 3-HGB 8 lớp (63f)", "model", time.perf_counter() - t0, f"{len(faces)} mặt")
        if "m3a_pass1" in suite:
            t0 = time.perf_counter()
            P_atom = suite["m3a_pass1"].predict_proba(X63).astype(np.float32)
            _rec("Model M3_Atom · bổ trợ 8 lớp (63f)", "model", time.perf_counter() - t0, f"{len(faces)} mặt")
            P = 0.55 * P_pc + 0.45 * P_atom
        else:
            P = P_pc
    else:
        t0 = time.perf_counter()
        P = suite["m3a_pass1"].predict_proba(X63).astype(np.float32)
        _rec("Model M3a · Phân loại 8 lớp (63f)", "model", time.perf_counter() - t0, f"{len(faces)} mặt")

    p_fg = 1.0 - P[:, 0]
    best_fg_cls = np.argmax(P[:, 1:], axis=1) + 1
    keep_mask = p_fg >= eff_fg_thr

    # --- Stage 3.5: Connected-Graph Second-Pass Rescue for clean M3-dropped HVAC fittings ---
    t0 = time.perf_counter()
    keep_mask, best_fg_cls, p_fg, res_cnt = _rescue_connected_m3_drops(
        faces, X63, P, keep_mask, best_fg_cls, segs, curved, classes,
    )
    n_s35 = sum(res_cnt.values())
    if n_s35 > 0:
        r_desc = ", ".join(f"{k}={v}" for k, v in res_cnt.items() if v > 0)
        _rec("Cứu phụ kiện kín nối mạch (Stage 3.5)", "logic", time.perf_counter() - t0, f"+{n_s35} ({r_desc})")
    keep_idx = np.flatnonzero(keep_mask)

    tr_m3_kept: list[dict[str, Any]] = []
    tr_m3_drop: list[dict[str, Any]] = []
    n_m3_drop_tot = int(len(faces) - len(keep_idx))
    if trace_out is not None:
        all_a = cand_areas_s3 if cand_areas_s3 is not None else shapely.area(np.asarray(faces, dtype=object))
        for i in keep_idx.tolist():
            tr_m3_kept.append({
                "shape_name": str(classes[int(best_fg_cls[i])]),
                "p_fg": round(float(p_fg[i]), 4),
                "p_none": round(float(P[i, 0]), 4),
                "status": "kept",
                "area": round(float(all_a[i]), 1),
                "vertices": _verts2(faces[i]),
            })
        drop_idx = np.flatnonzero(~keep_mask)
        if len(drop_idx):
            d_ord = drop_idx[np.argsort(-p_fg[drop_idx])]
            for i in d_ord[:400].tolist():
                tr_m3_drop.append({
                    "shape_name": str(classes[int(best_fg_cls[i])]),
                    "p_fg": round(float(p_fg[i]), 4),
                    "p_none": round(float(P[i, 0]), 4),
                    "status": "dropped",
                    "area": round(float(all_a[i]), 1),
                    "vertices": _verts2(faces[i]),
                })

    n_m4_pairs = 0
    n_m4_supp = 0
    n_m4_guard = 0
    n_m4_me_guard = 0
    tr_m4_kept: list[dict[str, Any]] = []
    tr_m4_supp: list[dict[str, Any]] = []
    tr_m4_kb: list[dict[str, Any]] = []
    tr_m4_guard: list[dict[str, Any]] = []

    if len(keep_idx):
        fg_faces = [faces[int(i)] for i in keep_idx]
        fg_X63 = X63[keep_idx]
        fg_P = P[keep_idx]
        fg_cls = best_fg_cls[keep_idx]
        fg_sc = p_fg[keep_idx]

        # --- Stage 4: M4 Overlap Resolver / NMS ---
        if (use_v3_stack or use_v2_stack) and "m4_pc_v2" in suite:
            t0 = time.perf_counter()
            ov_pairs, Xm4 = propose_overlap_pairs_v2(fg_faces, fg_P, fg_cls, fg_sc)
            _rec("M4 tìm cặp chồng lấn (34f CAD)", "logic", time.perf_counter() - t0, f"{len(ov_pairs)} cặp")
            m4_clf = suite["m4_pc_v2"]
            m4_label = "Model M4 · Overlap NMS (2-HGB 34f)"
            m4_fidx = {nm: idx for idx, nm in enumerate(M4_V2_FEATURES)}
        else:
            t0 = time.perf_counter()
            ov_pairs, Xm4 = propose_overlap_pairs_v1(fg_faces, fg_cls, fg_sc)
            _rec("M4 tìm cặp chồng lấn (24f CAD)", "logic", time.perf_counter() - t0, f"{len(ov_pairs)} cặp")
            m4_clf = suite["m4_overlap_nms"]
            m4_label = "Model M4 · Overlap Resolver / NMS"
            m4_fidx = {nm: idx for idx, nm in enumerate(M4_FEATURES)}

        n_m4_pairs = len(ov_pairs)
        fg_faces_arr = np.asarray(fg_faces, dtype=object)
        fg_areas = shapely.area(fg_faces_arr)
        dropped: set[int] = set()
        guarded_set: set[int] = set()
        kb_raw: list[tuple[int, int, float, str, float, float, float]] = []

        if ov_pairs:
            t0 = time.perf_counter()
            p4 = m4_clf.predict_proba(Xm4)
            _rec(m4_label, "model", time.perf_counter() - t0, f"{len(ov_pairs)} cặp")
            t0 = time.perf_counter()
            supp_conf = np.maximum(p4[:, 1], p4[:, 2])
            order = np.argsort(-supp_conf)
            fg_tree = None
            i_ioa_a, i_ioa_b = m4_fidx["ioa_a"], m4_fidx["ioa_b"]
            i_ax, i_ssr, i_shb = m4_fidx["axis_cos"], m4_fidx["ss_ratio"], m4_fidx["shared_bdry_frac"]
            i_arc = _COL63["arc_share"]
            for k in order.tolist():
                a, b = ov_pairs[k]
                if a in dropped or b in dropped:
                    continue
                pred = int(np.argmax(p4[k]))
                win, lose, p_win = -1, -1, 0.0
                if pred == 1 and p4[k, 1] >= 0.50:
                    win, lose, p_win = a, b, float(p4[k, 1])
                elif pred == 2 and p4[k, 2] >= 0.50:
                    win, lose, p_win = b, a, float(p4[k, 2])
                if win < 0:
                    if trace_out is not None:
                        kb_raw.append((
                            a, b, float(p4[k, 0]), "m4_keep_both",
                            float(Xm4[k, i_ssr]), float(Xm4[k, i_shb]), 0.0,
                        ))
                    continue

                # General Multi-Elevation Stacked Duct / Fitting Guard:
                # On 2D HVAC plan views, two ducts or fittings at DIFFERENT elevations project on top of
                # each other with distinct duct widths (0.35 <= ss_ratio <= 0.85, excluding identical-width
                # same-duct duplicates ss_ratio > 0.85 and tiny interior sub-boxes ss_ratio < 0.35) OR as
                # a curved Elbow stacked over a straight Elbow vuông, while sharing virtually ZERO exterior
                # side walls (shared_bdry_frac <= 0.15) at comparable scale (min(ioa_a, ioa_b) >= 0.25).
                ca_p, cb_p = int(fg_cls[win]), int(fg_cls[lose])
                ss_r_p = float(Xm4[k, i_ssr])
                ax_c_p = float(Xm4[k, i_ax])
                ioa_min_p = min(float(Xm4[k, i_ioa_a]), float(Xm4[k, i_ioa_b]))
                sh_b_p = float(Xm4[k, i_shb])
                arc_w_p, arc_l_p = float(fg_X63[win, i_arc]), float(fg_X63[lose, i_arc])
                is_me_ducts = (
                    ca_p == 1 and cb_p == 1
                    and min(float(fg_sc[win]), float(fg_sc[lose])) >= 0.70
                    and ax_c_p >= 0.85
                    and 0.35 <= ss_r_p <= 0.85
                    and ioa_min_p >= 0.25
                    and sh_b_p <= 0.15
                )
                is_me_elbows = (
                    ca_p in (2, 3) and cb_p in (2, 3)
                    and max(arc_w_p, arc_l_p) >= 0.20 and min(arc_w_p, arc_l_p) <= 0.05
                    and ioa_min_p >= 0.25
                    and sh_b_p <= 0.15
                )
                # General Grazing-Overlap Crossing Guard:
                # Two distinct crossing ducts/fittings at different elevations that barely graze each other
                # (the proposed loser has < 15% of its area overlapped, winner < 65% overlapped, and <= 12%
                # shared exterior boundary) cannot be duplicate representations of the same object.
                ioa_w_p = float(Xm4[k, i_ioa_a]) if win == a else float(Xm4[k, i_ioa_b])
                ioa_l_p = float(Xm4[k, i_ioa_b]) if win == a else float(Xm4[k, i_ioa_a])
                is_grazing_cross = (
                    min(float(fg_sc[win]), float(fg_sc[lose])) >= 0.45
                    and ioa_l_p < 0.12
                    and ioa_w_p < 0.65
                    and (sh_b_p <= 0.12 or (ioa_l_p < 0.10 and ioa_w_p < 0.55))
                )
                if is_me_ducts or is_me_elbows or is_grazing_cross:
                    n_m4_me_guard += 1
                    guarded_set.add(win)
                    guarded_set.add(lose)
                    if trace_out is not None:
                        kb_raw.append((
                            win, lose, float(p4[k, 0]),
                            "crossing_grazing_guard" if is_grazing_cross and not (is_me_ducts or is_me_elbows) else "multi_elevation_guard",
                            ss_r_p, sh_b_p, p_win,
                        ))
                    continue

                reason = "m4_nms"
                cov_rem_val: float | None = None
                ia_pair = -1.0
                area_l = float(fg_areas[lose])
                area_w = float(fg_areas[win])
                # General Orphan-Parent Suppression Guard:
                # If M4 proposes dropping a larger enclosing polygon L in favor of a smaller strictly nested
                # polygon S with lower-or-equal M3 foreground confidence, check how much of L \ S is covered
                # by all other surviving FG polygons. If < 30% is covered (> 70% left blank, NOT partitioned),
                # keep L and drop S instead.
                if area_l >= 1.25 * max(area_w, 1e-9) and float(fg_sc[lose]) >= float(fg_sc[win]):
                    ia_pair = float(fg_faces[lose].intersection(fg_faces[win]).area)
                    ioa_s = ia_pair / max(area_w, 1e-9)
                    ioa_l = ia_pair / max(area_l, 1e-9)
                    if ioa_s >= 0.80 and ioa_l < 0.80:
                        rem = fg_faces[lose].difference(fg_faces[win])
                        rem_area = float(rem.area)
                        if rem_area > 1e-6:
                            if fg_tree is None:
                                fg_tree = shapely.STRtree(fg_faces_arr)
                            others = [
                                fg_faces[int(j)]
                                for j in fg_tree.query(rem, predicate="intersects")
                                if int(j) != win and int(j) != lose and int(j) not in dropped
                            ]
                            if others:
                                other_u = others[0] if len(others) == 1 else shapely.union_all(others)
                                cov_rem = float(rem.intersection(other_u).area) / rem_area
                            else:
                                cov_rem = 0.0
                            cov_rem_val = cov_rem
                            if cov_rem < 0.30:
                                win, lose = lose, win
                                reason = "orphan_parent_guard"
                                n_m4_guard += 1
                                guarded_set.add(win)
                                if trace_out is not None:
                                    tr_m4_guard.append({
                                        "shape_name": str(classes[int(fg_cls[win])]),
                                        "p_fg": round(float(fg_sc[win]), 4),
                                        "area": round(float(fg_areas[win]), 1),
                                        "suppressed_cls": str(classes[int(fg_cls[lose])]),
                                        "suppressed_p_fg": round(float(fg_sc[lose]), 4),
                                        "suppressed_area": round(float(fg_areas[lose]), 1),
                                        "p_m4_drop": round(p_win, 4),
                                        "p_keep_both": round(float(p4[k, 0]), 4),
                                        "cov_rem": round(cov_rem, 4),
                                        "ioa_child": round(ioa_s, 4),
                                        "ioa_self": round(ioa_l, 4),
                                        "reason": "orphan_parent_guard",
                                        "vertices": _verts2(fg_faces[win]),
                                    })

                dropped.add(lose)
                if trace_out is not None:
                    if ia_pair < 0.0:
                        ia_pair = float(fg_faces[lose].intersection(fg_faces[win]).area)
                    rec_s: dict[str, Any] = {
                        "shape_name": str(classes[int(fg_cls[lose])]),
                        "p_fg": round(float(fg_sc[lose]), 4),
                        "area": round(float(fg_areas[lose]), 1),
                        "winner_cls": str(classes[int(fg_cls[win])]),
                        "winner_p_fg": round(float(fg_sc[win]), 4),
                        "p_win": round(p_win, 4),
                        "p_keep_both": round(float(p4[k, 0]), 4),
                        "ioa_self": round(ia_pair / max(float(fg_areas[lose]), 1e-9), 4),
                        "ioa_other": round(ia_pair / max(float(fg_areas[win]), 1e-9), 4),
                        "reason": reason,
                        "vertices": _verts2(fg_faces[lose]),
                    }
                    if cov_rem_val is not None:
                        rec_s["cov_rem"] = round(cov_rem_val, 4)
                    tr_m4_supp.append(rec_s)

            final_keep = [i for i in range(len(fg_faces)) if i not in dropped]
            n_m4_supp = len(dropped)
            g_parts = []
            if n_m4_guard:
                g_parts.append(f"cứu {n_m4_guard} cha")
            if n_m4_me_guard:
                g_parts.append(f"giữ {n_m4_me_guard} cặp khác cao độ")
            guard_note = (", " + ", ".join(g_parts)) if g_parts else ""
            _rec("M4 lọc trùng & giữ ống giao cắt", "logic", time.perf_counter() - t0, f"giữ {len(final_keep)}/{len(fg_faces)}{guard_note}")
        else:
            final_keep = list(range(len(fg_faces)))

        if trace_out is not None:
            for i in final_keep:
                tr_m4_kept.append({
                    "shape_name": str(classes[int(fg_cls[i])]),
                    "p_fg": round(float(fg_sc[i]), 4),
                    "area": round(float(fg_areas[i]), 1),
                    "guarded": i in guarded_set,
                    "vertices": _verts2(fg_faces[i]),
                })
            for a_k, b_k, p_kb, kb_reason, ssr_v, shb_v, pdrop_v in kb_raw:
                if a_k not in dropped and b_k not in dropped:
                    ia_ab = float(fg_faces[a_k].intersection(fg_faces[b_k]).area)
                    rec_kb: dict[str, Any] = {
                        "shape_name": str(classes[int(fg_cls[a_k])]),
                        "other_cls": str(classes[int(fg_cls[b_k])]),
                        "p_fg": round(float(fg_sc[a_k]), 4),
                        "other_p_fg": round(float(fg_sc[b_k]), 4),
                        "p_keep_both": round(p_kb, 4),
                        "ioa_a": round(ia_ab / max(float(fg_areas[a_k]), 1e-9), 4),
                        "ioa_b": round(ia_ab / max(float(fg_areas[b_k]), 1e-9), 4),
                        "ss_ratio": round(ssr_v, 3),
                        "shared_bdry": round(shb_v, 3),
                        "reason": kb_reason,
                        "vertices": _verts2(fg_faces[a_k]),
                        "other_vertices": _verts2(fg_faces[b_k]),
                    }
                    if pdrop_v > 0.0:
                        rec_kb["p_m4_drop"] = round(pdrop_v, 4)
                    tr_m4_kb.append(rec_kb)

        surv_faces = [fg_faces[i] for i in final_keep]
        surv_X63 = fg_X63[final_keep]
        surv_P = fg_P[final_keep]
        surv_cls = fg_cls[final_keep].copy()
        surv_sc = fg_sc[final_keep]
        surv_ref = ["micro_v3" if use_v3_stack else ("micro_v2" if use_v2_stack else engine)] * len(surv_faces)
    else:
        surv_faces, surv_X63, surv_P, surv_cls, surv_sc, surv_ref = (
            [],
            np.zeros((0, 63), np.float32),
            np.zeros((0, 8), np.float32),
            np.zeros(0, np.int64),
            np.zeros(0, np.float32),
            [],
        )

    # --- Stage 5 (v3.1): M6 Open-End Duct & Reducer Rescuer ---
    n_m6_cand = 0
    n_m6_rescued = 0
    tr_m6_res: list[dict[str, Any]] = []
    tr_m6_rej: list[dict[str, Any]] = []
    n_m6_rej_tot = 0
    if use_v3_stack and "m6_open_v3" in suite:
        t0 = time.perf_counter()
        if len(surv_X63):
            surv_ss = np.expm1(np.clip(surv_X63[:, _COL63["log_short"]].astype(np.float64), 0.0, 12.0))
            p90s = float(np.percentile(surv_ss, 90))
        else:
            surv_ss = np.zeros(0, dtype=np.float64)
            p90s = 15.0
        ocands = propose_open_end_candidates(segs, picked, curved, surv_faces, page_p90_short=p90s, acc_ss=surv_ss)
        n_m6_cand = len(ocands)
        _rec("M6 tìm ống/côn hở miệng từ nét raw còn sót", "logic", time.perf_counter() - t0, f"{len(ocands)} ứng viên")
        if ocands:
            t0 = time.perf_counter()
            c_polys = [c["poly"] for c in ocands]
            n_base = len(surv_faces)
            all_f = surv_faces + c_polys
            ctx_m6: dict[str, Any] = {"_picked_cache": picked_cache} if picked_cache is not None else {}
            X45_o = hf.face_features(all_f, segs, picked, curved, _ctx=ctx_m6, target_start=n_base)
            base_X45 = surv_X63[:, :45].astype(np.float64) if n_base else None
            X63_o = np.nan_to_num(
                hf._add_v19_topo_12(
                    all_f, X45_o, segs=segs, picked=picked, _ctx=ctx_m6,
                    target_start=n_base, base_X45=base_X45,
                ).astype(np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            ctx_m6.clear()
            _rec("M6 trích 63 đặc trưng ứng viên hở miệng", "logic", time.perf_counter() - t0, f"{len(ocands)} ứng viên")

            t0 = time.perf_counter()
            P3_o = suite["m3_pc_v3"].predict_proba(X63_o).astype(np.float32)
            pfg3_o = 1.0 - P3_o[:, 0]
            part3_o = np.sort(P3_o, axis=1)
            meta_o = np.array(
                [[c["mouth_to_p90"], c["u_dot_v"], c["unp_cov"], c["virt_frac"], c["pk_bdry_frac"], c["n_touch_acc"], c["touch_wm"]] for c in ocands],
                dtype=np.float32,
            )
            Xm6 = np.column_stack([P3_o, pfg3_o, part3_o[:, -1] - part3_o[:, -2], X63_o[:, _M6_GEOM_IDX], meta_o]).astype(np.float32)
            m6_clf = suite["m6_open_v3"]
            pr6 = m6_clf.predict_proba(Xm6).astype(np.float32)
            P6 = np.zeros((len(ocands), len(CLASSES)), dtype=np.float32)
            for ci_loc, c_glob in enumerate(m6_clf.classes_):
                P6[:, int(c_glob)] = pr6[:, ci_loc]
            pfg6 = 1.0 - P6[:, 0]
            cls6 = np.argmax(P6[:, 1:], axis=1) + 1
            m6_thr = float(thrs.get("m6_open_fg", 0.78))
            acc_mask = pfg6 >= m6_thr
            acc_k = np.flatnonzero(acc_mask).tolist()
            n_m6_rescued = len(acc_k)
            for k in acc_k:
                surv_faces.append(c_polys[k])
                surv_X63 = np.vstack([surv_X63, X63_o[k:k + 1]]) if len(surv_X63) else X63_o[k:k + 1]
                surv_P = np.vstack([surv_P, P3_o[k:k + 1]]) if len(surv_P) else P3_o[k:k + 1]
                surv_cls = np.append(surv_cls, int(cls6[k]))
                surv_sc = np.append(surv_sc, float(pfg6[k]))
                surv_ref.append("micro_v3_m6open")
            _rec("Model M6 · Cứu ống/côn hở miệng (2-HGB 26f)", "model", time.perf_counter() - t0, f"cứu {len(acc_k)}/{len(ocands)} obj")

            if trace_out is not None:
                c_areas = shapely.area(np.asarray(c_polys, dtype=object))
                for k in acc_k:
                    tr_m6_res.append({
                        "shape_name": str(classes[int(cls6[k])]),
                        "p_fg6": round(float(pfg6[k]), 4),
                        "p_fg3": round(float(pfg3_o[k]), 4),
                        "m6_thr": round(m6_thr, 4),
                        "unp_cov": round(float(ocands[k]["unp_cov"]), 3),
                        "virt_frac": round(float(ocands[k]["virt_frac"]), 3),
                        "pk_bdry_frac": round(float(ocands[k]["pk_bdry_frac"]), 3),
                        "n_touch_acc": int(ocands[k]["n_touch_acc"]),
                        "area": round(float(c_areas[k]), 1),
                        "vertices": _verts2(c_polys[k]),
                    })
                rej_idx = np.flatnonzero(~acc_mask)
                n_m6_rej_tot = int(len(rej_idx))
                if len(rej_idx):
                    r_ord = rej_idx[np.argsort(-pfg6[rej_idx])]
                    for k in r_ord[:300].tolist():
                        tr_m6_rej.append({
                            "shape_name": str(classes[int(cls6[k])]),
                            "p_fg6": round(float(pfg6[k]), 4),
                            "p_fg3": round(float(pfg3_o[k]), 4),
                            "m6_thr": round(m6_thr, 4),
                            "unp_cov": round(float(ocands[k]["unp_cov"]), 3),
                            "virt_frac": round(float(ocands[k]["virt_frac"]), 3),
                            "pk_bdry_frac": round(float(ocands[k]["pk_bdry_frac"]), 3),
                            "n_touch_acc": int(ocands[k]["n_touch_acc"]),
                            "area": round(float(c_areas[k]), 1),
                            "vertices": _verts2(c_polys[k]),
                        })

    if not surv_faces:
        _fill_trace(
            m3_kept=tr_m3_kept, m3_drop=tr_m3_drop, m3_total_drop=n_m3_drop_tot, m3_thr=eff_fg_thr,
            m4_kept=tr_m4_kept, m4_supp=tr_m4_supp, m4_kb=tr_m4_kb, m4_guard=tr_m4_guard,
            m6_res=tr_m6_res, m6_rej=tr_m6_rej, m6_total_rej=n_m6_rej_tot,
            counts={
                "n_cand": len(faces), "n_miter": n_miter, "n_m3_kept": len(keep_idx), "n_m3_drop": n_m3_drop_tot,
                "n_m4_pairs": n_m4_pairs, "n_m4_supp": n_m4_supp, "n_m4_guard": n_m4_guard,
                "n_m4_me_guard": n_m4_me_guard, "n_m4_kb": len(tr_m4_kb),
                "n_m6_cand": n_m6_cand, "n_m6_rescued": n_m6_rescued, "n_m5_changed": 0,
                "n_vt": 0, "n_s2r": 0, "n_mg": 0,
            },
        )
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)

    # --- Stage 6: M5 Late-Stage Post-NMS Object-Graph Class Refiner ---
    pre_m5_cls = surv_cls.copy()
    v_fan_arr = np.zeros(len(surv_faces), dtype=np.float32)
    x_diag_arr = np.zeros(len(surv_faces), dtype=np.float32)
    shared_seg_cache: dict[str, Any] | None = None
    shared_cache_mask: np.ndarray | None = None
    if use_v3_stack and "m5_cls_v3" in suite:
        t0 = time.perf_counter()
        surv_arr_s6 = np.asarray(surv_faces, dtype=object)
        surv_areas_s6 = shapely.area(surv_arr_s6)
        shared_cache_mask = (
            ((surv_areas_s6 > 2.5) & (surv_areas_s6 <= 4000.0))
            | (surv_P[:, 4:7].max(axis=1) >= 0.01)
            | (surv_cls == 4) | (surv_cls == 5) | (surv_cls == 6)
        )
        if shared_cache_mask.any():
            shared_seg_cache = _build_shared_seg_cache(segs, curved, shapely.bounds(surv_arr_s6[shared_cache_mask]), pad=2.0)
        else:
            shared_seg_cache = _build_shared_seg_cache(segs, curved, np.zeros((0, 4), dtype=np.float64), pad=2.0)
        Xm5 = compute_m5_v3_features(surv_faces, surv_X63, surv_P, segs=segs, seg_cache=shared_seg_cache)
        v_fan_arr = Xm5[:, 30].copy()
        x_diag_arr = Xm5[:, 31].copy()
        _rec("M5 trích đồ thị & nếp V/X (32f)", "logic", time.perf_counter() - t0, f"{len(surv_faces)} obj")
        t0 = time.perf_counter()
        P5 = suite["m5_cls_v3"].predict_proba(Xm5).astype(np.float32)
        _rec("Model M5 v3.1 · Sửa nhãn đồ thị cuối (32f)", "model", time.perf_counter() - t0, f"{len(surv_faces)} obj")
        alpha = float(thrs.get("m5_cls_alpha", 0.25))
        P3_fg = surv_P[:, 1:8]
        P3_fg = P3_fg / np.maximum(P3_fg.sum(axis=1, keepdims=True), 1e-6)
        surv_cls = np.argmax((1.0 - alpha) * P3_fg + alpha * P5, axis=1) + 1
    elif use_v2_stack and "m5_cls" in suite:
        t0 = time.perf_counter()
        Xm5 = compute_m5_features(surv_faces, surv_X63, surv_P)
        _rec("M5 trích đồ thị hậu kỳ (28f)", "logic", time.perf_counter() - t0, f"{len(surv_faces)} obj")
        t0 = time.perf_counter()
        P5 = suite["m5_cls"].predict_proba(Xm5).astype(np.float32)
        _rec("Model M5 · Sửa nhãn đồ thị cuối (28f)", "model", time.perf_counter() - t0, f"{len(surv_faces)} obj")
        alpha = max(float(thrs.get("m5_cls_alpha", 0.35)), 0.35)
        P3_fg = surv_P[:, 1:8]
        P3_fg = P3_fg / np.maximum(P3_fg.sum(axis=1, keepdims=True), 1e-6)
        surv_cls = np.argmax((1.0 - alpha) * P3_fg + alpha * P5, axis=1) + 1

    # --- Stage 7: Finalize polygons, X-riser/silencer cleanup, exact V-triangle rule, assign strokes & Miệng gió ---
    t0 = time.perf_counter()
    # Clean crisp rectangular X-riser boxes mistakenly predicted as Reducer -> Duct (never a Reducer!)
    if use_v3_stack and len(surv_faces):
        i_rf_s7 = _COL63["rect_fill"]
        i_sr_s7 = _COL63["side_ratio"]
        i_pg_s7 = _COL63["par_gap_deg"]
        id_duct_s7 = classes.index("Duct") if "Duct" in classes else 1
        for i_s7 in range(len(surv_faces)):
            if int(surv_cls[i_s7]) in (4, 5) and float(x_diag_arr[i_s7]) >= 0.75:
                if float(surv_X63[i_s7, i_rf_s7]) >= 0.96 and float(surv_X63[i_s7, i_sr_s7]) >= 0.92 and float(surv_X63[i_s7, i_pg_s7]) <= 5.0:
                    surv_cls[i_s7] = id_duct_s7

    objs: list[dict] = []
    for f, ci, sc, rf in zip(surv_faces, surv_cls.tolist(), surv_sc.tolist(), surv_ref):
        verts = _verts2(f)
        objs.append({
            "shape_name": str(classes[int(ci)]),
            "vertices": verts,
            "score": round(float(sc), 4),
            "refined": rf,
        })

    vt_changes: list[tuple[int, str, str]] | None = [] if trace_out is not None else None
    s2r_changes: list[tuple[int, str, str]] | None = [] if trace_out is not None else None

    n_vt = (
        _apply_exact_v_triangle_rule(
            objs, segs, pre_polys=surv_faces, seg_cache=shared_seg_cache, changed_out=vt_changes,
        )
        if use_v3_stack
        else 0
    )

    # Confirm shared_seg_cache covers every S2R candidate (always true for area <= 4000; safe fallback otherwise)
    s2r_cache = shared_seg_cache
    if s2r_cache is not None and shared_cache_mask is not None:
        for oi_s, o_s in enumerate(objs):
            if o_s.get("shape_name") in ("Chân rẽ", "Concentric Reducer", "Eccentric Reducer") and not shared_cache_mask[oi_s]:
                s2r_cache = None
                break
    hf._tag_square_to_round(objs, segs, curved, pre_polys=surv_faces, seg_cache=s2r_cache, changed_out=s2r_changes)
    n_s2r = len(s2r_changes) if s2r_changes is not None else 0

    # Topology-anchored acoustic silencer + side-baffle filter (zero Val-13 GT false drops)
    objs, fin_polys, n_sil_drop = _drop_acoustic_silencers(objs, surv_faces, segs)

    # Sidewall rectangular terminal grilles -> Miệng gió (distinct from 45 deg beveled Chân rẽ)
    objs, fin_polys, sw_mg = _apply_sidewall_mieng_gio(
        objs, fin_polys, faces, X63, keep_mask, include_mieng_gio=include_mieng_gio,
    )

    cls_out, inst_out, _ = assign_objects(segs, objs, picked, by_edge=True)
    n_mg = sum(1 for o in objs if o.get("shape_name") == "Miệng gió")
    if include_mieng_gio:
        dampers = hf.detect_inner_mieng_gio(objs, segs, attrs=attrs, size_labels=size_labels, pre_polys=fin_polys)
        if dampers:
            n_mg += len(dampers)
            objs.extend(dampers)
        if sw_mg:
            n_mg += len(sw_mg)
            objs.extend(sw_mg)
    sil_txt = f", -{n_sil_drop} tiêu âm" if n_sil_drop else ""
    _rec("Luật tam giác Vuông-tròn, gán nét & Miệng gió", "logic", time.perf_counter() - t0, f"{len(objs)} obj ({n_vt} V-tri, {n_mg} MG{sil_txt})")

    if trace_out is not None:
        chg_map: dict[int, dict[str, Any]] = {}
        for i in range(len(surv_faces)):
            if int(pre_m5_cls[i]) != int(surv_cls[i]):
                b_cls = str(classes[int(pre_m5_cls[i])])
                a_cls = str(classes[int(surv_cls[i])])
                chg_map[i] = {
                    "before_cls": b_cls,
                    "after_cls": a_cls,
                    "reason": "m5_graph",
                    "v_fan": round(float(v_fan_arr[i]), 3),
                    "x_diag": round(float(x_diag_arr[i]), 3),
                    "score": round(float(surv_sc[i]), 4),
                    "area": round(float(surv_faces[i].area), 1),
                    "steps": [f"M5: {b_cls} → {a_cls}"],
                    "vertices": _verts2(surv_faces[i]),
                }
        for oi, b_cls, a_cls in (vt_changes or []):
            if oi in chg_map:
                chg_map[oi]["after_cls"] = a_cls
                chg_map[oi]["reason"] = "v_triangle"
                chg_map[oi]["steps"].append(f"V-tri: {b_cls} → {a_cls}")
            else:
                chg_map[oi] = {
                    "before_cls": b_cls,
                    "after_cls": a_cls,
                    "reason": "v_triangle",
                    "v_fan": round(float(v_fan_arr[oi]), 3),
                    "x_diag": round(float(x_diag_arr[oi]), 3),
                    "score": round(float(surv_sc[oi]), 4),
                    "area": round(float(surv_faces[oi].area), 1),
                    "steps": [f"V-tri: {b_cls} → {a_cls}"],
                    "vertices": _verts2(surv_faces[oi]),
                }
        for oi, b_cls, a_cls in (s2r_changes or []):
            if oi in chg_map:
                chg_map[oi]["after_cls"] = a_cls
                chg_map[oi]["reason"] = "square_to_round"
                chg_map[oi]["steps"].append(f"S2R: {b_cls} → {a_cls}")
            else:
                chg_map[oi] = {
                    "before_cls": b_cls,
                    "after_cls": a_cls,
                    "reason": "square_to_round",
                    "v_fan": round(float(v_fan_arr[oi]), 3),
                    "x_diag": round(float(x_diag_arr[oi]), 3),
                    "score": round(float(surv_sc[oi]), 4),
                    "area": round(float(surv_faces[oi].area), 1),
                    "steps": [f"S2R: {b_cls} → {a_cls}"],
                    "vertices": _verts2(surv_faces[oi]),
                }
        tr_m5_changed = [chg_map[k] for k in sorted(chg_map.keys())]
        _fill_trace(
            m3_kept=tr_m3_kept, m3_drop=tr_m3_drop, m3_total_drop=n_m3_drop_tot, m3_thr=eff_fg_thr,
            m4_kept=tr_m4_kept, m4_supp=tr_m4_supp, m4_kb=tr_m4_kb, m4_guard=tr_m4_guard,
            m6_res=tr_m6_res, m6_rej=tr_m6_rej, m6_total_rej=n_m6_rej_tot,
            m5_chg=tr_m5_changed,
            counts={
                "n_cand": len(faces), "n_miter": n_miter, "n_m3_kept": len(keep_idx), "n_m3_drop": n_m3_drop_tot,
                "n_m4_pairs": n_m4_pairs, "n_m4_supp": n_m4_supp, "n_m4_guard": n_m4_guard,
                "n_m4_me_guard": n_m4_me_guard, "n_m4_kb": len(tr_m4_kb),
                "n_m6_cand": n_m6_cand, "n_m6_rescued": n_m6_rescued, "n_m5_changed": len(tr_m5_changed),
                "n_vt": n_vt, "n_s2r": n_s2r, "n_mg": n_mg,
            },
        )
    return objs, cls_out.astype(np.int8), inst_out.astype(np.int32)
