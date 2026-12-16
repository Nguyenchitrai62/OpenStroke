"""Deterministic, zero-model-leakage multi-process HVAC Ground Truth Cleaner.

Cleans systematic CAD/Viewer labeling defects across the 201-page HVAC dataset
(`datasets/score_pack_v7_all` -> `datasets/score_pack_v8_clean`) using strictly
vector CAD stroke geometry + GT polygon topology (NO model predictions used),
following the authoritative HVAC class specification locked by the user on 2026-11-30:

  Pass 1 (dedup_overlap):     Deduplicate exact/near-duplicate stacked polygons (IoU >= 0.65).
  Pass 2 (drop_c1_sliver):    Delete C1 tiny 1-2 pt rectangular flange/collar slivers sitting on
                              the narrow end of a Chân rẽ without touching a Duct.
  Pass 3 (drop_nested_box):   C5(a) — Delete strictly nested interior sub-boxes (MFD/FD/VCD
                              dampers or spurious nested fittings with 0 external neighbours)
                              inside a larger Duct/fitting; keep 1 continuous Duct.
                              Preserves C2 UP/DN/[X] riser boxes (not nested inside another Duct).
  Pass 4 (merge_mitered_ev):  Merge touching 45-degree mitered triangle halves into 1 Elbow vuông.
  Pass 5 (reclassify, 2x):    Exact geometric/topological class standardization:
                                5A. Straight 4-corner Elbow -> Duct (ignores touching external arcs)
                                5B. Square 90-degree turning-vane/box Elbow -> Elbow vuông
                                5C. Genuinely curved Duct -> Elbow
                                5D. 3-way concave Elbow -> Tee
                                5E. Straight 4-corner non-VT non-side-tap Chân rẽ -> Duct
                                5F. Inline tapered Chân rẽ (wide or narrow end flush with Duct
                                    end-cap, C4 + doc 470 rule) -> Concentric / Eccentric Reducer
                                5G. Reducer fixes (rect -> Duct, side-wall tap -> Chân rẽ,
                                    Concentric <-> Eccentric, resolve bare 'Reducer vuông tròn')
  Pass 6 (tag_c3_vuong_tron): Exact C3 square-to-round suffix tagging for BOTH Chân rẽ AND
                              Concentric/Eccentric Reducer via inscribed V-triangle detection
                              (filters thin insulation hatch via boundary wall width).
  Pass 7 (recover_bridges):   Ultra-high-precision recovery of missing bridge Ducts/Elbows
                              between >= 2 existing GT ports using ONLY page CAD wall strokes
                              matching existing GT wall width/color (>=85% wall support, <8% overlap).
  Pass 8 (final_sweep):       Run Pass 5 + Pass 6 consistency check on any recovered objects.

Usage:
  py -3.12 tools/clean_hvac_gt.py --workers 12
  py -3.12 tools/clean_hvac_gt.py --workers 12 --push-aitakeoff --push-workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.objects import class_of as hvac_class_of


# ---------------------------------------------------------------------------
# Low-level geometric & CAD stroke helpers
# ---------------------------------------------------------------------------

def _clean_poly(verts: Any) -> Polygon | None:
    if not verts or len(verts) < 3:
        return None
    try:
        g = Polygon(np.asarray(verts, dtype=np.float64))
        if not g.is_valid:
            g = shapely.make_valid(g)
        if g.geom_type in ("MultiPolygon", "GeometryCollection"):
            polys = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0]
            if not polys:
                return None
            g = max(polys, key=lambda p: p.area)
        if g.geom_type != "Polygon" or g.is_empty or g.area < 0.8:
            return None
        return g
    except Exception:
        return None


def _poly_verts_list(poly: Polygon) -> list[list[float]]:
    coords = list(poly.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in coords]


def _poly_has_curve(poly: Polygon) -> bool:
    """Detect whether the polygon's OWN outline contains a genuine curved arc
    (independent of any external CAD strokes touching its outer buffer)."""
    raw = np.asarray(poly.exterior.coords, dtype=np.float64)
    if len(raw) >= 2 and np.allclose(raw[0], raw[-1]):
        raw = raw[:-1]
    n = len(raw)
    if n < 6:
        return False
    # Deduplicate near-identical consecutive vertices
    keep = [raw[0]]
    for pt in raw[1:]:
        if float(np.hypot(pt[0] - keep[-1][0], pt[1] - keep[-1][1])) > 0.15:
            keep.append(pt)
    if len(keep) >= 2 and float(np.hypot(keep[0][0] - keep[-1][0], keep[0][1] - keep[-1][1])) <= 0.15:
        keep.pop()
    pts = np.asarray(keep, dtype=np.float64)
    n = len(pts)
    if n < 6:
        return False

    # Edge vectors and signed turning angles at each vertex
    e = np.roll(pts, -1, axis=0) - pts
    elen = np.hypot(e[:, 0], e[:, 1])
    prev_e = np.roll(e, 1, axis=0)
    prev_len = np.roll(elen, 1)
    cross = prev_e[:, 0] * e[:, 1] - prev_e[:, 1] * e[:, 0]
    dot = prev_e[:, 0] * e[:, 0] + prev_e[:, 1] * e[:, 1]
    turn = np.degrees(np.arctan2(cross, dot))  # signed [-180, 180]

    # Look for >= 3 consecutive smooth arc steps (each 2.5..48 deg, same sign, total >= 22 deg)
    # on a chain of moderate/short segments
    mrr = poly.minimum_rotated_rectangle
    mc = np.asarray(mrr.exterior.coords)[:4]
    d0 = float(np.hypot(*(mc[1] - mc[0])))
    d1 = float(np.hypot(*(mc[2] - mc[1])))
    max_step = max(14.0, 0.75 * max(d0, d1))

    # Wrap around twice to catch arcs straddling index 0
    best_sum = 0.0
    run_sum = 0.0
    run_cnt = 0
    run_sign = 0
    for k in range(2 * n):
        i = k % n
        t = float(turn[i])
        at = abs(t)
        s = 1 if t > 0 else (-1 if t < 0 else 0)
        if 2.2 <= at <= 48.0 and elen[i] <= max_step and prev_len[i] <= max_step:
            if s == run_sign:
                run_sum += at
                run_cnt += 1
            else:
                run_sum = at
                run_cnt = 1
                run_sign = s
            if run_cnt >= 3 and run_sum > best_sum:
                best_sum = run_sum
        else:
            run_sum = 0.0
            run_cnt = 0
            run_sign = 0
    return best_sum >= 22.0


def _geom_info(poly: Polygon) -> dict[str, Any]:
    """Compute exact geometric descriptors of a single polygon."""
    area = float(poly.area)
    mrr = poly.minimum_rotated_rectangle
    mrr_area = max(float(mrr.area), 1e-6)
    hull_area = max(float(poly.convex_hull.area), 1e-6)
    rf = area / mrr_area
    hf = area / hull_area

    mc = np.asarray(mrr.exterior.coords, dtype=np.float64)[:4]
    d0 = float(np.hypot(*(mc[1] - mc[0])))
    d1 = float(np.hypot(*(mc[2] - mc[1])))
    ls, ss = (d0, d1) if d0 >= d1 else (d1, d0)
    asp = ls / max(ss, 1e-6)
    # Principal axis angle of MRR long side in [0, 180)
    long_vec = (mc[1] - mc[0]) if d0 >= d1 else (mc[2] - mc[1])
    axis_ang = float(np.degrees(np.arctan2(long_vec[1], long_vec[0])) % 180.0)

    tol = min(max(0.28, 0.045 * ss), 1.0)
    simp = shapely.simplify(poly, tol, preserve_topology=True)
    v = np.asarray(simp.exterior.coords, dtype=np.float64)[:-1]
    nv = len(v)

    rcrn = 0
    e = np.zeros((0, 2), dtype=np.float64)
    elen = np.zeros((0,), dtype=np.float64)
    e_ang = np.zeros((0,), dtype=np.float64)
    if nv >= 3:
        e = np.roll(v, -1, axis=0) - v
        elen = np.hypot(e[:, 0], e[:, 1])
        e_ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 180.0
        prev_e = np.roll(e, 1, axis=0)
        dot = -(prev_e[:, 0] * e[:, 0] + prev_e[:, 1] * e[:, 1])
        denom = np.maximum(np.roll(elen, 1) * elen, 1e-9)
        angs = np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0)))
        rcrn = int(np.sum(np.abs(angs - 90.0) <= 9.5))
    else:
        angs = np.zeros((0,), dtype=np.float64)

    has_curve = _poly_has_curve(poly)
    is_rect = (nv == 4 and rcrn == 4 and rf >= 0.96 and hf >= 0.985 and not has_curve)
    is_tri = (nv == 3 and hf >= 0.96 and not has_curve)

    # Trapezoid analysis when nv == 4
    is_trap = False
    wide_e = -1
    nar_e = -1
    sr = 1.0
    sk = 0.0
    trap_axis_ang = axis_ang
    reducer_kind = "Concentric Reducer"
    if nv == 4 and not has_curve and hf >= 0.96:
        par_pairs = []
        for a, b in ((0, 2), (1, 3)):
            da = abs(float(e_ang[a] - e_ang[b]))
            gap = min(da, 180.0 - da)
            if gap <= 11.0:
                par_pairs.append((gap, a, b))
        if par_pairs:
            # Prefer the pair with larger taper ratio difference if both parallel (e.g. slight skew)
            if len(par_pairs) == 2:
                r02 = min(elen[0], elen[2]) / max(elen[0], elen[2], 1e-6)
                r13 = min(elen[1], elen[3]) / max(elen[1], elen[3], 1e-6)
                a, b = (0, 2) if r02 <= r13 else (1, 3)
            else:
                _, a, b = par_pairs[0]
            wide_e, nar_e = (a, b) if elen[a] >= elen[b] else (b, a)
            sr = float(elen[nar_e] / max(elen[wide_e], 1e-6))
            # Leg angles relative to wide base
            leg_a = (wide_e + 1) % 4
            leg_b = (wide_e + 3) % 4
            # Interior angles at the two ends of wide_e: vertex (wide_e) and vertex ((wide_e + 1) % 4)
            ang_w0 = float(angs[wide_e])
            ang_w1 = float(angs[(wide_e + 1) % 4])
            sk = max(abs(ang_w0 - 90.0), abs(ang_w1 - 90.0))
            # Flow axis = perpendicular to wide base (vector from wide midpoint to narrow midpoint)
            w_mid = 0.5 * (v[wide_e] + v[(wide_e + 1) % 4])
            n_mid = 0.5 * (v[nar_e] + v[(nar_e + 1) % 4])
            flow_v = n_mid - w_mid
            trap_axis_ang = float(np.degrees(np.arctan2(flow_v[1], flow_v[0])) % 180.0)

            if sr < 0.955 and sk >= 3.5:
                is_trap = True
                # Disambiguate Concentric vs Eccentric:
                # 1. Measure lateral offset of narrow midpoint along wide base unit vector
                w_vec = v[(wide_e + 1) % 4] - v[wide_e]
                w_len = max(float(np.hypot(w_vec[0], w_vec[1])), 1e-6)
                w_unit = w_vec / w_len
                lat_off = abs(float(np.dot(n_mid - w_mid, w_unit))) / w_len
                ang_diff = abs(ang_w0 - ang_w1)
                n_right_wide = int(abs(ang_w0 - 90.0) <= 6.5) + int(abs(ang_w1 - 90.0) <= 6.5)
                if n_right_wide == 1 or (lat_off >= 0.11 and ang_diff >= 7.0) or ang_diff >= 12.0:
                    reducer_kind = "Eccentric Reducer"
                else:
                    reducer_kind = "Concentric Reducer"

    return {
        "area": area,
        "rf": rf,
        "hf": hf,
        "ls": ls,
        "ss": ss,
        "asp": asp,
        "axis_ang": axis_ang,
        "v": v,
        "nv": nv,
        "e": e,
        "elen": elen,
        "e_ang": e_ang,
        "angs": angs,
        "rcrn": rcrn,
        "has_curve": has_curve,
        "is_rect": is_rect,
        "is_tri": is_tri,
        "is_trap": is_trap,
        "wide_e": wide_e,
        "nar_e": nar_e,
        "sr": sr,
        "sk": sk,
        "trap_axis_ang": trap_axis_ang,
        "reducer_kind": reducer_kind,
    }


def _ang_diff_180(a: float, b: float) -> float:
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def _edge_line(v: np.ndarray, ei: int) -> LineString:
    return LineString([v[ei], v[(ei + 1) % len(v)]])


def _trapezoid_v_triangle(
    poly: Polygon,
    ginfo: dict[str, Any],
    seg: np.ndarray,
    seg_w: np.ndarray,
    seg_cur: np.ndarray,
    tree: STRtree,
    lines: np.ndarray,
    strict_apex: bool = False,
) -> tuple[bool, str]:
    """Exact C3 square-to-round detector: inscribed triangle sharing 1 parallel base
    of a 4-corner polygon with apex on the opposite parallel base (or >=2 interior transition arcs).
    Filters thin diagonal insulation hatch via boundary wall stroke width."""
    v = ginfo["v"]
    if len(v) != 4:
        # Try slightly looser simplify in case of a tiny collinear vertex
        v = np.asarray(shapely.simplify(poly, 0.55, preserve_topology=True).exterior.coords)[:-1]
        if len(v) != 4:
            return False, "not4"
    e = np.roll(v, -1, axis=0) - v
    elen = np.hypot(e[:, 0], e[:, 1])
    if float(elen.min()) < 1.1:
        return False, "tiny"
    e_ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 180.0
    par_pairs = []
    for a, b in ((0, 2), (1, 3)):
        gap = _ang_diff_180(float(e_ang[a]), float(e_ang[b]))
        if gap <= 12.0:
            par_pairs.append((gap, a, b))
    if not par_pairs:
        return False, "nopar"
    par_pairs.sort()

    in_buf = poly.buffer(-0.35, quad_segs=4)
    if in_buf.is_empty:
        return False, "thin"
    out_buf = poly.buffer(1.2, quad_segs=4)
    hits = tree.query(in_buf, predicate="intersects")
    if not len(hits):
        return False, "nohits"

    ext = poly.exterior
    in_segs: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    n_cur_in = 0
    for h in hits:
        h = int(h)
        p0, p1 = seg[h, :2], seg[h, 2:]
        fl = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if fl < 1.0:
            continue
        ls = lines[h]
        if float(shapely.length(shapely.intersection(ls, out_buf))) < 0.85 * fl:
            continue
        if float(shapely.length(shapely.intersection(ls, in_buf))) < 0.35 * fl:
            continue
        if seg_cur[h]:
            n_cur_in += 1
        ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0)
        d_ang = np.abs(e_ang - ang)
        if float(np.minimum(d_ang, 180.0 - d_ang).min()) < 8.0:
            continue
        if float(ext.distance(Point(p0[0], p0[1]))) > 1.6 or float(ext.distance(Point(p1[0], p1[1]))) > 1.6:
            continue
        in_segs.append((p0, p1, fl, ang, float(seg_w[h])))

    wall_w = 0.0
    if len(in_segs) > 6:
        ext_buf = ext.buffer(0.7, quad_segs=2)
        bhits = tree.query(ext_buf, predicate="intersects")
        b_widths = []
        for h in bhits[:60]:
            h = int(h)
            p0, p1 = seg[h, :2], seg[h, 2:]
            fl = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            if fl >= 1.5 and float(shapely.length(shapely.intersection(lines[h], ext_buf))) >= 0.70 * fl:
                b_widths.append(float(seg_w[h]))
        if b_widths:
            wall_w = float(np.median(b_widths))

    for _, a, b in par_pairs:
        e_wide, e_nar = (a, b) if elen[a] >= elen[b] else (b, a)
        orientations = [(e_wide, e_nar), (e_nar, e_wide)] if elen[e_nar] >= 0.85 * elen[e_wide] else [(e_wide, e_nar)]
        for wide_e, nar_e in orientations:
            w0, w1 = v[wide_e], v[(wide_e + 1) % 4]
            n0, n1 = v[nar_e], v[(nar_e + 1) % 4]
            nar_line = LineString([n0, n1])
            nar_len = float(elen[nar_e])
            wide_len = float(elen[wide_e])
            c0_list, c1_list = [], []
            for p0, p1, fl, ang, sw in in_segs:
                if len(in_segs) > 6 and wall_w > 0.15 and sw < 0.70 * wall_w:
                    continue
                for pa, pb in ((p0, p1), (p1, p0)):
                    if float(np.hypot(pa[0] - w0[0], pa[1] - w0[1])) <= 1.8 and float(nar_line.distance(Point(pb[0], pb[1]))) <= 1.8:
                        c0_list.append((pa, pb, fl, ang, sw))
                    elif float(np.hypot(pa[0] - w1[0], pa[1] - w1[1])) <= 1.8 and float(nar_line.distance(Point(pb[0], pb[1]))) <= 1.8:
                        c1_list.append((pa, pb, fl, ang, sw))
            for _, nb0, l0, ang0, _ in c0_list:
                for _, nb1, l1, ang1, _ in c1_list:
                    da = _ang_diff_180(ang0, ang1)
                    if da < 14.0:
                        continue
                    d_nar = float(np.hypot(nb0[0] - nb1[0], nb0[1] - nb1[1]))
                    lr = min(l0, l1) / max(l0, l1, 1e-6)
                    # Exact apex on opposite narrow base (user's exact C3 rule!)
                    if d_nar <= max(2.0, 0.25 * nar_len) and lr >= 0.50:
                        return True, "v_apex"
                    # Truncated V allowed for Chân rẽ only when clean (not strict_apex)
                    if not strict_apex and len(in_segs) <= 6 and d_nar <= 0.65 * wide_len and d_nar <= nar_len + 0.5:
                        if d_nar < 0.85 * wide_len and lr >= 0.65:
                            return True, "v_trunc"

    if n_cur_in >= 2 and len(in_segs) <= 5:
        return True, "curved_in"
    return False, "none"


def _has_interior_turning_vanes_or_miter(
    poly: Polygon,
    ginfo: dict[str, Any],
    seg: np.ndarray,
    seg_cur: np.ndarray,
    tree: STRtree,
    lines: np.ndarray,
) -> bool:
    """True when a square 90-degree corner box contains turning-vane arcs or a 45-degree miter diagonal."""
    in_buf = poly.buffer(-0.4, quad_segs=4)
    if in_buf.is_empty:
        return False
    out_buf = poly.buffer(0.8, quad_segs=4)
    hits = tree.query(in_buf, predicate="intersects")
    if not len(hits):
        return False
    n_cur = 0
    cur_len = 0.0
    n_diag45 = 0
    v = ginfo["v"]
    e_ang = ginfo["e_ang"]
    for h in hits:
        h = int(h)
        p0, p1 = seg[h, :2], seg[h, 2:]
        fl = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if fl < (0.20 if seg_cur[h] else 1.0):
            continue
        ls = lines[h]
        if float(shapely.length(shapely.intersection(ls, out_buf))) < 0.85 * fl:
            continue
        if float(shapely.length(shapely.intersection(ls, in_buf))) < 0.40 * fl:
            continue
        if seg_cur[h]:
            n_cur += 1
            cur_len += fl
        elif len(e_ang) >= 3 and fl >= 0.75 * ginfo["ss"]:
            ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0)
            # 45-degree diagonal relative to box walls (35..55 deg)
            min_da = float(min(_ang_diff_180(ang, float(ea)) for ea in e_ang))
            if 32.0 <= min_da <= 58.0:
                # Corner-to-corner diagonal
                d0 = float(np.hypot(v[:, 0] - p0[0], v[:, 1] - p0[1]).min())
                d1 = float(np.hypot(v[:, 0] - p1[0], v[:, 1] - p1[1]).min())
                if d0 <= 1.8 and d1 <= 1.8:
                    n_diag45 += 1
    # Note: an [X] riser box has TWO crossing 45-degree diagonals (n_diag45 >= 2), while a mitered elbow has 1!
    return (n_cur >= 4 and cur_len >= 2.5) or n_diag45 == 1


# ---------------------------------------------------------------------------
# Topology builder across all active GT polygons on a page
# ---------------------------------------------------------------------------

def _build_topology(polys: list[Polygon], names: list[str], ginfos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(polys)
    topo = [{
        "nbs": [],              # list of dicts: {j, nm, cls, contact, my_edge, my_len, nb_len, ovh, port_ang}
        "duct_nbs": [],
        "n_distinct_ports": 0,
        "perp_ports": False,
        "coax": False,
        "wide_on_duct_side": False,
        "wide_on_duct_end": False,
        "nar_on_duct_end": False,
        "any_duct_touch": False,
        "ovh_max": 0.0,
        "wide_nb_n": 0,
        "nar_nb_n": 0,
    } for _ in range(n)]
    if n == 0:
        return topo

    tree = STRtree(polys)
    bufs = [p.buffer(0.85, quad_segs=2) for p in polys]
    ext_lines = [p.exterior for p in polys]

    for i in range(n):
        pi = polys[i]
        gi = ginfos[i]
        ai = gi["area"]
        hits = tree.query(bufs[i], predicate="intersects")
        v_i = gi["v"]
        elen_i = gi["elen"]
        nvi = len(v_i)
        edge_ls_i = [_edge_line(v_i, k) for k in range(nvi)] if nvi >= 3 else []

        for j in hits:
            j = int(j)
            if j == i:
                continue
            pj = polys[j]
            gj = ginfos[j]
            # Exclude heavily overlapping objects from boundary-contact neighbours
            if pi.intersects(pj):
                ia = float(pi.intersection(pj).area)
                if ia >= 0.35 * min(ai, gj["area"]):
                    continue
            clen = float(ext_lines[i].intersection(bufs[j]).length)
            min_edge_req = max(0.8, min(1.5, 0.25 * min(gi["ss"], gj["ss"])))
            if clen < min_edge_req:
                continue

            # Determine which simplified edge of i and which simplified edge of j make contact
            my_edge = -1
            my_len = clen
            best_ol = 0.0
            for k, ls_k in enumerate(edge_ls_i):
                ol = float(ls_k.intersection(bufs[j]).length)
                if ol > best_ol:
                    best_ol = ol
                    my_edge = k
            if my_edge >= 0 and best_ol >= 0.45 * min_edge_req:
                my_len = float(elen_i[my_edge])

            v_j = gj["v"]
            elen_j = gj["elen"]
            nb_edge = -1
            nb_len = clen
            best_jol = 0.0
            if len(v_j) >= 3:
                for k in range(len(v_j)):
                    ol = float(_edge_line(v_j, k).intersection(bufs[i]).length)
                    if ol > best_jol:
                        best_jol = ol
                        nb_edge = k
                if nb_edge >= 0 and best_jol >= 0.45 * min_edge_req:
                    nb_len = float(elen_j[nb_edge])

            # Port outward normal angle (0..360) from centroid of i toward contact midpoint
            shared = ext_lines[i].intersection(bufs[j])
            if not shared.is_empty:
                cm = shared.centroid
                ci = pi.centroid
                port_ang = float(np.degrees(np.arctan2(cm.y - ci.y, cm.x - ci.x)) % 360.0)
            else:
                port_ang = 0.0

            ovh = nb_len / max(my_len, 1e-6)
            cj = hvac_class_of(names[j])
            rec = {
                "j": j,
                "nm": names[j],
                "cls": cj,
                "contact": clen,
                "my_edge": my_edge,
                "my_len": my_len,
                "nb_edge": nb_edge,
                "nb_len": nb_len,
                "ovh": ovh,
                "port_ang": port_ang,
                "nb_is_duct": (cj == 1),
                "nb_is_rect": gj["is_rect"],
                "nb_axis_ang": gj["axis_ang"],
                "nb_ss": gj["ss"],
                "nb_ls": gj["ls"],
            }
            topo[i]["nbs"].append(rec)
            if cj == 1:
                topo[i]["duct_nbs"].append(rec)
                topo[i]["any_duct_touch"] = True
            if ovh > topo[i]["ovh_max"]:
                topo[i]["ovh_max"] = ovh

        nbs = topo[i]["nbs"]
        if not nbs:
            continue

        # Cluster port directions into distinct ports (>= 35 deg separation)
        dirs = sorted(r["port_ang"] for r in nbs)
        ports = [dirs[0]]
        for a in dirs[1:]:
            if min(abs(a - ports[-1]), 360.0 - abs(a - ports[-1])) >= 35.0:
                ports.append(a)
        if len(ports) >= 2 and min(abs(ports[0] - ports[-1]), 360.0 - abs(ports[0] - ports[-1])) < 35.0:
            ports.pop()
        topo[i]["n_distinct_ports"] = len(ports)

        # Check perpendicular ports (70..110 deg) and opposite coaxial ports (155..205 deg)
        for a_i in range(len(ports)):
            for b_i in range(a_i + 1, len(ports)):
                da = abs(ports[a_i] - ports[b_i])
                da = min(da, 360.0 - da)
                if 68.0 <= da <= 112.0:
                    topo[i]["perp_ports"] = True
                if da >= 152.0:
                    topo[i]["coax"] = True

        # Trapezoid wide/narrow base contact analysis
        if gi["is_trap"]:
            we = gi["wide_e"]
            ne = gi["nar_e"]
            flow_ang = gi["trap_axis_ang"]
            for r in nbs:
                nb_asp = r["nb_ls"] / max(r["nb_ss"], 1e-6)
                if r["my_edge"] == we:
                    topo[i]["wide_nb_n"] += 1
                    if r["nb_is_duct"] or r["nb_is_rect"]:
                        axis_aligned = _ang_diff_180(flow_ang, r["nb_axis_ang"]) <= 20.0
                        axis_perp = _ang_diff_180(flow_ang, r["nb_axis_ang"]) >= 70.0
                        if r["ovh"] > 1.42 and (axis_perp or r["nb_len"] > 1.35 * r["nb_ss"]):
                            topo[i]["wide_on_duct_side"] = True
                        elif 0.68 <= r["ovh"] <= 1.40 and (axis_aligned or nb_asp < 1.38 or r["nb_len"] <= 1.28 * r["nb_ss"]):
                            topo[i]["wide_on_duct_end"] = True
                elif r["my_edge"] == ne:
                    topo[i]["nar_nb_n"] += 1
                    if r["nb_is_duct"] or r["nb_is_rect"]:
                        axis_aligned = _ang_diff_180(flow_ang, r["nb_axis_ang"]) <= 20.0
                        if 0.68 <= r["ovh"] <= 1.40 and (axis_aligned or nb_asp < 1.38 or r["nb_len"] <= 1.28 * r["nb_ss"]):
                            topo[i]["nar_on_duct_end"] = True
        elif gi["is_rect"]:
            # Rectangular side-tap check: does it touch a wider Duct's long side wall (ovh > 1.45)?
            for r in nbs:
                if r["nb_is_duct"]:
                    axis_perp = _ang_diff_180(gi["axis_ang"], r["nb_axis_ang"]) >= 70.0
                    if r["ovh"] > 1.45 and (axis_perp or r["nb_len"] > 1.35 * r["nb_ss"]):
                        topo[i]["wide_on_duct_side"] = True
                    elif 0.70 <= r["ovh"] <= 1.38 and _ang_diff_180(gi["axis_ang"], r["nb_axis_ang"]) <= 20.0:
                        topo[i]["wide_on_duct_end"] = True

    return topo


# ---------------------------------------------------------------------------
# Pass 7: Ultra-high-precision Missing Bridge Object Recovery (CAD-only!)
# ---------------------------------------------------------------------------

def _recover_missing_bridges(
    polys: list[Polygon],
    names: list[str],
    ginfos: list[dict[str, Any]],
    seg: np.ndarray,
    seg_w: np.ndarray,
    seg_rgb: np.ndarray,
    seg_cur: np.ndarray,
    tree: STRtree,
    lines: np.ndarray,
) -> list[tuple[Polygon, str]]:
    """Recover genuinely missing Duct or Elbow faces that bridge >= 2 existing GT objects
    using ONLY page CAD strokes matching existing GT wall styles (0 model predictions)."""
    if len(polys) < 2 or not len(seg):
        return []

    # 1. Learn exact CAD wall (width, rgb) signatures from existing GT Duct/Elbow boundaries
    style_counts: Counter[tuple[int, int, int, int]] = Counter()
    sample_idx = [i for i, nm in enumerate(names) if hvac_class_of(nm) in (1, 2, 3)][:120]
    for i in sample_idx:
        ebuf = polys[i].exterior.buffer(0.65, quad_segs=2)
        hits = tree.query(ebuf, predicate="intersects")
        for h in hits[:40]:
            h = int(h)
            fl = float(np.hypot(seg[h, 2] - seg[h, 0], seg[h, 3] - seg[h, 1]))
            if fl < 1.5:
                continue
            if float(shapely.length(shapely.intersection(lines[h], ebuf))) >= 0.70 * fl:
                key = (
                    int(round(float(seg_w[h]) * 20)),
                    int(round(float(seg_rgb[h, 0]) * 10)),
                    int(round(float(seg_rgb[h, 1]) * 10)),
                    int(round(float(seg_rgb[h, 2]) * 10)),
                )
                style_counts[key] += 1
    if not style_counts:
        return []

    # Keep dominant GT wall styles (top styles covering >= 8% of sampled boundary strokes, max 4)
    total_b = sum(style_counts.values())
    allowed_styles = {k for k, c in style_counts.most_common(4) if c >= max(4, int(0.08 * total_b))}
    if not allowed_styles:
        allowed_styles = {style_counts.most_common(1)[0][0]}

    # 2. Identify unmatched open port edges on existing GT objects
    topo = _build_topology(polys, names, ginfos)
    open_port_boxes = []
    gt_port_lines = []
    gt_areas = sorted(g["area"] for g in ginfos)
    max_bridge_area = max(1800.0, 1.2 * gt_areas[min(len(gt_areas) - 1, int(0.92 * len(gt_areas)))])

    for i, (p, g, t) in enumerate(zip(polys, ginfos, topo)):
        if len(g["v"]) < 3 or g["area"] < 2.0:
            continue
        touched_edges = {r["my_edge"] for r in t["nbs"] if r["my_edge"] >= 0}
        v = g["v"]
        elen = g["elen"]
        for ei in range(len(v)):
            if ei in touched_edges:
                continue
            el = float(elen[ei])
            # Only consider plausible duct-width end caps (NOT giant long side walls!)
            if g["is_rect"] and g["asp"] >= 1.5 and el > 1.25 * g["ss"]:
                continue
            if g["is_trap"] and ei not in (g["wide_e"], g["nar_e"]):
                continue
            if 1.0 <= el <= 60.0:
                ls = _edge_line(v, ei)
                gt_port_lines.append(ls)
                open_port_boxes.append(ls.buffer(32.0, quad_segs=2))

    if len(open_port_boxes) < 2:
        return []

    # Only collect GT-style segments near open ports
    roi = unary_union(open_port_boxes)
    cand_hits = tree.query(roi, predicate="intersects")
    if not len(cand_hits):
        return []

    wall_lines = []
    for h in cand_hits:
        h = int(h)
        key = (
            int(round(float(seg_w[h]) * 20)),
            int(round(float(seg_rgb[h, 0]) * 10)),
            int(round(float(seg_rgb[h, 1]) * 10)),
            int(round(float(seg_rgb[h, 2]) * 10)),
        )
        if key not in allowed_styles:
            # Allow +/- 1 width bin tolerance (0.05 pt) with exact RGB
            ok_near = any(abs(key[0] - ak[0]) <= 1 and key[1:] == ak[1:] for ak in allowed_styles)
            if not ok_near:
                continue
        fl = float(np.hypot(seg[h, 2] - seg[h, 0], seg[h, 3] - seg[h, 1]))
        if fl < 0.3:
            continue
        wall_lines.append(lines[h])

    if len(wall_lines) < 4:
        return []

    # Add existing GT exterior edges near ROI so bridge gaps close cleanly at GT port faces!
    gt_tree = STRtree(polys)
    near_gt = gt_tree.query(roi, predicate="intersects")
    closing_lines = []
    for gi_idx in near_gt:
        ext_coords = np.asarray(polys[int(gi_idx)].exterior.coords, dtype=np.float64)
        for k in range(len(ext_coords) - 1):
            closing_lines.append(LineString([ext_coords[k], ext_coords[k + 1]]))

    try:
        # Snap endpoints gently (0.15 pt grid) via shapely.set_precision for reliable CAD polygonization
        all_edges = wall_lines + closing_lines
        noded = unary_union(shapely.set_precision(np.asarray(all_edges, dtype=object), 0.15))
        faces = list(polygonize(noded))
    except Exception:
        return []

    if not faces:
        return []

    wall_tree = STRtree(wall_lines)
    recovered: list[tuple[Polygon, str]] = []
    existing_all = list(polys)

    for f in faces:
        if f.geom_type != "Polygon" or not f.is_valid:
            continue
        fa = float(f.area)
        if fa < 2.0 or fa > max_bridge_area:
            continue
        fg = _geom_info(f)
        if fg["ss"] < 1.1:
            continue
        # Must NOT overlap existing GT (>= 8% area overlap rejected)
        ov_hits = gt_tree.query(f, predicate="intersects")
        ov_area = 0.0
        for oi in ov_hits:
            ov_area += float(f.intersection(polys[int(oi)]).area)
        if ov_area >= 0.08 * fa:
            continue

        # Must bridge >= 2 DISTINCT existing GT objects along real matched-width ports
        fbuf = f.buffer(0.85, quad_segs=2)
        fext = f.exterior
        nb_hits = gt_tree.query(fbuf, predicate="intersects")
        touch_ports = []
        for oi in nb_hits:
            oi = int(oi)
            po = polys[oi]
            go = ginfos[oi]
            cl = float(fext.intersection(po.buffer(0.85, quad_segs=2)).length)
            if cl >= max(1.0, 0.55 * min(fg["ss"], go["ss"])):
                cm = fext.intersection(po.buffer(0.85, quad_segs=2)).centroid
                cf = f.centroid
                pang = float(np.degrees(np.arctan2(cm.y - cf.y, cm.x - cf.x)) % 360.0)
                touch_ports.append((oi, cl, pang, go))
        if len(touch_ports) < 2:
            continue
        # Check distinct port directions (>= 45 deg apart)
        p_dirs = sorted(tp[2] for tp in touch_ports)
        distinct = [p_dirs[0]]
        for a in p_dirs[1:]:
            if min(abs(a - distinct[-1]), 360.0 - abs(a - distinct[-1])) >= 45.0:
                distinct.append(a)
        if len(distinct) >= 2 and min(abs(distinct[0] - distinct[-1]), 360.0 - abs(distinct[0] - distinct[-1])) < 45.0:
            distinct.pop()
        if len(distinct) < 2:
            continue

        # Verify >= 82% of candidate perimeter is supported by actual GT-style CAD strokes + GT boundaries
        fperim = max(float(fext.length), 1e-6)
        ebuf = fext.buffer(0.75, quad_segs=2)
        wh = wall_tree.query(ebuf, predicate="intersects")
        sup_parts = [wall_lines[int(k)].intersection(ebuf) for k in wh]
        for oi, _, _, _ in touch_ports:
            sup_parts.append(polys[oi].exterior.intersection(ebuf))
        if not sup_parts:
            continue
        sup_len = float(unary_union(sup_parts).length)
        if sup_len < 0.82 * fperim:
            continue

        # Classify recovered bridge cleanly: ULTRA-STRICT straight Duct bridge ONLY!
        # Rejects thin wall/parallel-duct gaps (#4/#5) and background ceiling-grid void cells (#1/#2/#3/#6/#7/#8/#9).
        if not (fg["is_rect"] and fg["rf"] >= 0.96 and fg["hf"] >= 0.99 and fg["ss"] >= 2.5):
            continue

        # Must have two opposite touching END-CAP ports (~180 deg) matching width
        opp_pair = None
        for a_i in range(len(touch_ports)):
            for b_i in range(a_i + 1, len(touch_ports)):
                oi_a, w_a, ang_a, go_a = touch_ports[a_i]
                oi_b, w_b, ang_b, go_b = touch_ports[b_i]
                da = abs(ang_a - ang_b)
                da = min(da, 360.0 - da)
                if da < 158.0:
                    continue
                wr = min(w_a, w_b) / max(w_a, w_b, 1e-6)
                if wr < 0.78:
                    continue
                # Neither port may be the LONG side wall of a straight Duct (prevents air gaps between parallel ducts!)
                if go_a["is_rect"] and go_a["asp"] >= 1.45 and w_a > 1.28 * go_a["ss"]:
                    continue
                if go_b["is_rect"] and go_b["asp"] >= 1.45 and w_b > 1.28 * go_b["ss"]:
                    continue
                # Flow direction = ang_a (mod 180); port width = avg(w_a, w_b); length along flow = fa / port_w
                port_w = 0.5 * (w_a + w_b)
                flow_len = fa / max(port_w, 1e-6)
                if flow_len < 3.0 or flow_len < 0.45 * port_w:
                    continue
                # At least one touching neighbour must be a Duct/Reducer/Elbow whose flow axis aligns with this bridge!
                flow_ang = ang_a % 180.0
                aligned_ok = False
                for oi_x, go_x in ((oi_a, go_a), (oi_b, go_b)):
                    if go_x["is_rect"] and go_x["asp"] >= 1.35:
                        if _ang_diff_180(flow_ang, go_x["axis_ang"]) <= 15.0:
                            aligned_ok = True
                    elif go_x["is_trap"]:
                        if _ang_diff_180(flow_ang, go_x["trap_axis_ang"]) <= 18.0:
                            aligned_ok = True
                    elif hvac_class_of(names[oi_x]) in (2, 3):
                        aligned_ok = True
                if not aligned_ok:
                    continue
                # Port width must actually match one side of rectangle f cleanly
                if not any(0.80 <= port_w / max(s, 1e-6) <= 1.25 for s in (fg["ss"], fg["ls"])):
                    continue
                opp_pair = (a_i, b_i)
                break
            if opp_pair is not None:
                break

        if opp_pair is not None:
            if not any(f.intersects(rf_p) and f.intersection(rf_p).area >= 0.10 * min(fa, rf_p.area) for rf_p, _ in recovered):
                recovered.append((f, "Duct"))

    return recovered


# ---------------------------------------------------------------------------
# Per-page deterministic cleaner (worker function for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def clean_one_page(task: dict[str, Any]) -> dict[str, Any]:
    stem = task["stem"]
    src_gt_path = Path(task["src_gt"])
    src_npz_path = Path(task["src_npz"])
    dst_gt_path = Path(task["dst_gt"])
    is_gt_clean = not stem.startswith("vw_")

    raw_objs = json.loads(src_gt_path.read_text(encoding="utf-8"))
    z = np.load(src_npz_path, allow_pickle=False)
    seg = z["segments"].astype(np.float64)
    off = z["shape_offsets"].astype(np.int64)
    width = np.nan_to_num(z["width"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rgb = np.nan_to_num(
        z["stroke_rgb"].astype(np.float32) if "stroke_rgb" in z else np.zeros((len(width), 3), np.float32),
        nan=-1.0, posinf=-1.0, neginf=-1.0,
    )
    op_counts = z["op_counts"] if "op_counts" in z else np.zeros((len(width), 4), np.int32)

    shp_of = np.repeat(np.arange(len(width), dtype=np.int64), np.diff(off))
    seg_w = width[shp_of]
    seg_rgb = rgb[shp_of]
    seg_cur = (op_counts[shp_of, 1] > 0) if (op_counts.ndim == 2 and op_counts.shape[1] >= 2) else np.zeros(len(seg), bool)
    lines = shapely.linestrings(seg.reshape(-1, 2, 2)) if len(seg) else np.empty((0,), dtype=object)
    tree = STRtree(lines) if len(lines) else STRtree([])

    # Filter to valid HVAC polygons
    objs: list[dict[str, Any]] = []
    polys: list[Polygon] = []
    for o in raw_objs:
        nm = str(o.get("shape_name") or "").strip()
        if hvac_class_of(nm) <= 0:
            continue
        p = _clean_poly(o.get("vertices"))
        if p is None:
            continue
        obj_copy = dict(o)
        obj_copy["shape_name"] = nm
        objs.append(obj_copy)
        polys.append(p)

    n_before = len(objs)
    actions: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    ex_per_rule: Counter[str] = Counter()

    def _log(rule: str, old_nm: str, new_nm: str, poly: Polygon, extra: str = "") -> None:
        actions[rule] += 1
        if ex_per_rule[rule] < 12:
            ex_per_rule[rule] += 1
            b = [round(float(x), 1) for x in poly.bounds]
            examples.append({"rule": rule, "old": old_nm, "new": new_nm, "bounds": b, "extra": extra})

    if not objs:
        dst_gt_path.parent.mkdir(parents=True, exist_ok=True)
        dst_gt_path.write_text("[]", encoding="utf-8")
        return {"stem": stem, "n_before": 0, "n_after": 0, "actions": {}, "examples": []}

    # ------------------------------------------------------------------
    # PASS 1: Exact / Near-Duplicate Stacked Polygon Deduplication
    # ------------------------------------------------------------------
    ginfos = [_geom_info(p) for p in polys]
    ptree = STRtree(polys)
    n = len(polys)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        pi, ai = polys[i], ginfos[i]["area"]
        for j in ptree.query(pi, predicate="intersects"):
            j = int(j)
            if j <= i:
                continue
            pj, aj = polys[j], ginfos[j]["area"]
            ia = float(pi.intersection(pj).area)
            ua = ai + aj - ia
            iou = ia / max(ua, 1e-6)
            if iou >= 0.65 or (ia >= 0.82 * min(ai, aj) and max(ai, aj) / max(min(ai, aj), 1e-6) <= 1.25):
                _union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(_find(i), []).append(i)

    keep_mask = [True] * n
    for cl in clusters.values():
        if len(cl) <= 1:
            continue
        # Pick best representative in duplicate cluster
        def _rank(idx: int) -> tuple:
            nm = objs[idx]["shape_name"]
            g = ginfos[idx]
            c = hvac_class_of(nm)
            # Prefer specific/correct class: Elbow vuông on square box, Duct on rect, otherwise area & clean verts
            pref = 0
            if c == 3 and not g["has_curve"] and g["asp"] <= 1.25:
                pref = 4
            elif c == 1 and g["is_rect"]:
                pref = 3
            elif c in (4, 5, 6, 8, 9):
                pref = 2
            elif c in (2, 7):
                pref = 1
            return (pref, 1 if not g["has_curve"] else 0, g["area"], -abs(g["nv"] - 4))

        best = max(cl, key=_rank)
        for idx in cl:
            if idx != best:
                keep_mask[idx] = False
                _log("P1_dedup", objs[idx]["shape_name"], "DELETED", polys[idx], f"kept={objs[best]['shape_name']}")

    objs = [o for o, k in zip(objs, keep_mask) if k]
    polys = [p for p, k in zip(polys, keep_mask) if k]
    ginfos = [g for g, k in zip(ginfos, keep_mask) if k]

    # Compute page median duct width for scale-invariant sliver checks
    duct_ws = [g["ss"] for o, g in zip(objs, ginfos) if hvac_class_of(o["shape_name"]) == 1 and g["ss"] >= 2.0]
    med_duct_w = float(np.median(duct_ws)) if duct_ws else 8.0

    # ------------------------------------------------------------------
    # PASS 2: Delete C1 Flange/Collar Slivers & Transverse CAD Flange Bars
    # ------------------------------------------------------------------
    names = [o["shape_name"] for o in objs]
    topo = _build_topology(polys, names, ginfos)
    keep_mask = [True] * len(objs)
    max_sliver_ss = min(2.35, max(1.75, 0.30 * med_duct_w))
    for i, (o, p, g, t) in enumerate(zip(objs, polys, ginfos, topo)):
        c = hvac_class_of(o["shape_name"])
        # 2A: C1 Chân rẽ collar slivers (sitting on narrow end of a Chân rẽ trap OR rect without touching Duct, or isolated)
        if c in (7, 8):
            if g["ss"] <= max_sliver_ss and g["asp"] >= 1.50 and not t["any_duct_touch"]:
                touches_cr = any(hvac_class_of(r["nm"]) in (7, 8) for r in t["nbs"])
                if (g["is_rect"] and touches_cr) or (len(t["nbs"]) == 0 and g["area"] <= 16.0):
                    keep_mask[i] = False
                    _log("P2_drop_c1_sliver", o["shape_name"], "DELETED", p, f"ss={g['ss']:.2f}")
                    continue
        # 2B: Transverse double-line CAD flange bar mislabeled Duct (ss <= 1.35 pt along flow, touching along LONG sides!)
        elif c == 1 and not is_gt_clean and g["is_rect"] and g["ss"] <= 1.35 and g["asp"] >= 3.5:
            # Verify touching neighbours contact its LONG edges (flow thickness = ss <= 1.35 pt, NOT a narrow long pipe!)
            long_contacts = [r for r in t["nbs"] if r["my_len"] >= 0.70 * g["ls"]]
            short_contacts = [r for r in t["nbs"] if r["my_len"] <= 1.35 * g["ss"]]
            if (len(long_contacts) >= 1 and len(short_contacts) == 0) or (len(t["nbs"]) == 0 and g["area"] <= 8.0):
                keep_mask[i] = False
                _log("P2B_drop_flange_duct", o["shape_name"], "DELETED", p, f"ss={g['ss']:.2f},asp={g['asp']:.1f}")
                continue

        # 2C: Concave dart/boomerang shards (e.g. air-shaft black fill triangles like doc 632 id 26, hf<0.74 & rf<0.48; GT25=0!)
        if task.get("drop_darts", True) and not is_gt_clean and c in (1, 4, 5, 6, 7, 8) and g["hf"] < 0.74 and g["rf"] < 0.48:
            keep_mask[i] = False
            _log("P2C_drop_dart_shard", o["shape_name"], "DELETED", p, f"hf={g['hf']:.2f},rf={g['rf']:.2f}")
            continue

    objs = [o for o, k in zip(objs, keep_mask) if k]
    polys = [p for p, k in zip(polys, keep_mask) if k]
    ginfos = [g for g, k in zip(ginfos, keep_mask) if k]

    # ------------------------------------------------------------------
    # PASS 3: Delete Strictly Nested Interior Sub-Boxes (C5 = Option a)
    #         + Tiny Spurious Half-Overlapping Damper/Collar Fragments
    # ------------------------------------------------------------------
    n = len(objs)
    ptree = STRtree(polys)
    keep_mask = [True] * n
    for i in sorted(range(n), key=lambda k: ginfos[k]["area"]):
        if not keep_mask[i]:
            continue
        pi = polys[i]
        ai = ginfos[i]["area"]
        gi = ginfos[i]
        parents = []
        partial_big = []
        for j in ptree.query(pi, predicate="intersects"):
            j = int(j)
            if j == i or not keep_mask[j]:
                continue
            aj = ginfos[j]["area"]
            if aj < 1.25 * ai:
                continue
            ia = float(pi.intersection(polys[j]).area)
            if ia >= 0.78 * ai:
                parents.append((aj, j, ia))
            elif (
                not is_gt_clean
                and ia >= 0.48 * ai
                and aj >= 8.0 * ai
                and ai <= 18.0
                and gi["ss"] <= 3.0
                and not gi["is_trap"]
                and hvac_class_of(objs[i]["shape_name"]) in (1, 7, 8)
                and hvac_class_of(objs[j]["shape_name"]) == 1
            ):
                partial_big.append((aj, j, ia))

        if parents:
            parents.sort(reverse=True)
            _, pid, ia_p = parents[0]
            p_parent = polys[pid]
            parent_buf = p_parent.buffer(1.0, quad_segs=2)

            # Genuine crossing duct strictly inside p_parent MUST have external ducts exiting on BOTH opposite sides
            # (or protrude substantially outside p_parent with external route neighbours).
            ext_dirs: list[float] = []
            ibuf = pi.buffer(0.85, quad_segs=2)
            for k in ptree.query(ibuf, predicate="intersects"):
                k = int(k)
                if k in (i, pid) or not keep_mask[k]:
                    continue
                pk = polys[k]
                ak = ginfos[k]["area"]
                if p_parent.intersects(pk) and float(p_parent.intersection(pk).area) >= 0.65 * ak:
                    continue
                shared = pi.exterior.intersection(pk.buffer(0.85, quad_segs=2))
                if float(shared.length) < 1.0:
                    continue
                # If k sits cleanly outside p_parent's interior and connects perpendicularly to parent
                if (
                    hvac_class_of(objs[i]["shape_name"]) == 1
                    and _ang_diff_180(gi["axis_ang"], ginfos[pid]["axis_ang"]) >= 60.0
                    and not pk.intersects(p_parent.buffer(-0.8))
                ):
                    cm = shared.centroid
                    ci = pi.centroid
                    ext_dirs.append(float(np.degrees(np.arctan2(cm.y - ci.y, cm.x - ci.x)) % 360.0))
                elif ia_p < 0.88 * ai and not pk.intersects(p_parent.buffer(-0.8)):
                    cm = shared.centroid
                    ci = pi.centroid
                    ext_dirs.append(float(np.degrees(np.arctan2(cm.y - ci.y, cm.x - ci.x)) % 360.0))

            # Must have two opposite external route exits (>=145 deg apart) to count as a crossing route!
            has_crossing = any(
                min(abs(a - b), 360.0 - abs(a - b)) >= 145.0
                for idx_a, a in enumerate(ext_dirs)
                for b in ext_dirs[idx_a + 1 :]
            )
            if not has_crossing:
                keep_mask[i] = False
                _log(
                    "P3_drop_nested_c5",
                    objs[i]["shape_name"],
                    "DELETED",
                    pi,
                    f"inside={objs[pid]['shape_name']}(a={ginfos[pid]['area']:.0f})",
                )
        elif partial_big:
            partial_big.sort(reverse=True)
            _, pid, _ = partial_big[0]
            keep_mask[i] = False
            _log(
                "P3B_drop_partial_frag",
                objs[i]["shape_name"],
                "DELETED",
                pi,
                f"ov={objs[pid]['shape_name']}(a={ginfos[pid]['area']:.0f})",
            )

    objs = [o for o, k in zip(objs, keep_mask) if k]
    polys = [p for p, k in zip(polys, keep_mask) if k]
    ginfos = [g for g, k in zip(ginfos, keep_mask) if k]

    # ------------------------------------------------------------------
    # PASS 4: Merge 2 Mitered 45-degree Triangle Halves -> 1 Elbow vuông
    # ------------------------------------------------------------------
    names = [o["shape_name"] for o in objs]
    topo = _build_topology(polys, names, ginfos)
    n = len(objs)
    used_merge = set()
    new_objs: list[dict[str, Any]] = []
    new_polys: list[Polygon] = []
    for i in range(n):
        if i in used_merge:
            continue
        gi = ginfos[i]
        ci = hvac_class_of(objs[i]["shape_name"])
        merged = False
        if gi["is_tri"] and ci in (4, 5, 6, 7, 8, 2, 3):
            for r in topo[i]["nbs"]:
                j = r["j"]
                if j <= i or j in used_merge:
                    continue
                gj = ginfos[j]
                cj = hvac_class_of(objs[j]["shape_name"])
                if not gj["is_tri"] or cj not in (4, 5, 6, 7, 8, 2, 3):
                    continue
                if min(gi["area"], gj["area"]) / max(gi["area"], gj["area"], 1e-6) < 0.55:
                    continue
                # Must share hypotenuse (contact >= 68% of longest side of triangle)
                hyp = max(float(gi["elen"].max()), float(gj["elen"].max()))
                if r["contact"] < 0.68 * hyp:
                    continue
                u = unary_union([polys[i], polys[j]])
                if u.geom_type != "Polygon":
                    continue
                ug = _geom_info(u)
                if ug["rf"] >= 0.92 and ug["hf"] >= 0.97 and ug["asp"] <= 1.28:
                    # Must have >= 2 perpendicular neighbours around the merged square
                    comb_dirs = [nb["port_ang"] for nb in topo[i]["nbs"] if nb["j"] != j] + [
                        nb["port_ang"] for nb in topo[j]["nbs"] if nb["j"] != i
                    ]
                    has_perp = any(
                        68.0 <= min(abs(a - b), 360.0 - abs(a - b)) <= 112.0
                        for idx_a, a in enumerate(comb_dirs)
                        for b in comb_dirs[idx_a + 1 :]
                    )
                    if has_perp:
                        mo = dict(objs[i])
                        mo["shape_name"] = "Elbow vuông"
                        mo["vertices"] = _poly_verts_list(u)
                        new_objs.append(mo)
                        new_polys.append(u)
                        used_merge.add(i)
                        used_merge.add(j)
                        _log(
                            "P4_merge_mitered_ev",
                            f"{objs[i]['shape_name']}+{objs[j]['shape_name']}",
                            "Elbow vuông",
                            u,
                        )
                        merged = True
                        break
        if not merged:
            new_objs.append(objs[i])
            new_polys.append(polys[i])

    objs = new_objs
    polys = new_polys
    ginfos = [_geom_info(p) for p in polys]

    # ------------------------------------------------------------------
    # PASS 4B: Reassemble Shattered 2-3 Triangle Chân rẽ / Reducer vuông tròn
    #          (e.g. VW-Val vw_f4afa52daee9_p0004 where V-triangle split trapezoid into 3 triangles!)
    #          + Drop isolated/stray tiny triangle fragments on Viewer pages
    # ------------------------------------------------------------------
    if not is_gt_clean and objs:
        names = [o["shape_name"] for o in objs]
        topo = _build_topology(polys, names, ginfos)
        tri_ids = [
            i for i, (o, g) in enumerate(zip(objs, ginfos))
            if g["is_tri"] and hvac_class_of(o["shape_name"]) in (1, 4, 5, 6, 7, 8) and g["area"] <= 120.0
        ]
        tri_set = set(tri_ids)
        # Connected components of touching triangles
        vis_tri: set[int] = set()
        merged_tri_used: set[int] = set()
        rebuilt_objs: list[dict[str, Any]] = []
        rebuilt_polys: list[Polygon] = []

        for ti in tri_ids:
            if ti in vis_tri:
                continue
            comp = []
            q = [ti]
            vis_tri.add(ti)
            while q:
                cur = q.pop()
                comp.append(cur)
                for r in topo[cur]["nbs"]:
                    if r["j"] in tri_set and r["j"] not in vis_tri:
                        vis_tri.add(r["j"])
                        q.append(r["j"])
            if 2 <= len(comp) <= 4:
                u = unary_union([polys[k].buffer(0.12, join_style=2) for k in comp]).buffer(-0.12, join_style=2)
                if u.geom_type == "Polygon" and u.is_valid and u.area >= 3.0:
                    ug = _geom_info(u)
                    if ug["nv"] == 4 and (ug["is_trap"] or ug["is_rect"]) and ug["hf"] >= 0.96:
                        mo = dict(objs[comp[0]])
                        mo["shape_name"] = "Chân rẽ vuông tròn"
                        mo["vertices"] = _poly_verts_list(u)
                        rebuilt_objs.append(mo)
                        rebuilt_polys.append(u)
                        merged_tri_used.update(comp)
                        _log("P4B_merge_shattered_cr_vt", f"{len(comp)}xTri", "Chân rẽ vuông tròn", u)

        # Keep non-merged objects, dropping stray isolated micro-triangles (0-1 nb, area < 12)
        keep_objs2: list[dict[str, Any]] = []
        keep_polys2: list[Polygon] = []
        for i, (o, p, g, t) in enumerate(zip(objs, polys, ginfos, topo)):
            if i in merged_tri_used:
                continue
            if g["is_tri"] and hvac_class_of(o["shape_name"]) in (1, 7, 8) and g["area"] < 12.0 and len(t["nbs"]) <= 1:
                _log("P4B_drop_stray_tri", o["shape_name"], "DELETED", p, f"a={g['area']:.1f}")
                continue
            keep_objs2.append(o)
            keep_polys2.append(p)
        keep_objs2.extend(rebuilt_objs)
        keep_polys2.extend(rebuilt_polys)
        objs = keep_objs2
        polys = keep_polys2
        ginfos = [_geom_info(p) for p in polys]

    # ------------------------------------------------------------------
    # Helper for PASS 5 (Class Standardization) & PASS 6 (C3 Suffix)
    # ------------------------------------------------------------------
    def _run_reclassify_and_c3(target_indices: list[int] | None = None, rounds: int = 3) -> None:
        idx_set = set(target_indices) if target_indices is not None else None
        vt_cache: dict[int, tuple[bool, bool]] = {}

        def _get_vt(k: int) -> tuple[bool, bool]:
            if k not in vt_cache:
                if len(lines) == 0 or ginfos[k]["nv"] != 4 or ginfos[k]["has_curve"]:
                    vt_cache[k] = (False, False)
                else:
                    ok_strict, _ = _trapezoid_v_triangle(polys[k], ginfos[k], seg, seg_w, seg_cur, tree, lines, strict_apex=True)
                    ok_loose = True if ok_strict else _trapezoid_v_triangle(polys[k], ginfos[k], seg, seg_w, seg_cur, tree, lines, strict_apex=False)[0]
                    vt_cache[k] = (ok_strict, ok_loose)
            return vt_cache[k]

        def _is_true_3way_tee(g: dict[str, Any], t: dict[str, Any]) -> bool:
            if g["hf"] > 0.955 or g["is_rect"]:
                return False
            full_ports = [
                r["port_ang"] for r in t["nbs"]
                if r["contact"] >= max(1.2, 0.65 * min(g["ss"], r["nb_ss"]))
                and r["cls"] in (1, 4, 5, 6, 7, 8)
            ]
            if len(full_ports) < 3:
                return False
            fp_s = sorted(full_ports)
            fp_u = [fp_s[0]]
            for a in fp_s[1:]:
                if min(abs(a - fp_u[-1]), 360.0 - abs(a - fp_u[-1])) >= 35.0:
                    fp_u.append(a)
            if len(fp_u) >= 2 and min(abs(fp_u[0] - fp_u[-1]), 360.0 - abs(fp_u[0] - fp_u[-1])) < 35.0:
                fp_u.pop()
            if len(fp_u) < 3:
                return False
            for a_i in range(len(fp_u)):
                for b_i in range(a_i + 1, len(fp_u)):
                    dab = min(abs(fp_u[a_i] - fp_u[b_i]), 360.0 - abs(fp_u[a_i] - fp_u[b_i]))
                    if dab >= 152.0:
                        for c_i in range(len(fp_u)):
                            if c_i in (a_i, b_i):
                                continue
                            dac = min(abs(fp_u[a_i] - fp_u[c_i]), 360.0 - abs(fp_u[a_i] - fp_u[c_i]))
                            if 62.0 <= dac <= 118.0:
                                return True
            return False

        for _rd in range(rounds):
            names_now = [o["shape_name"] for o in objs]
            topo_now = _build_topology(polys, names_now, ginfos)
            changed_any = False

            for i in range(len(objs)):
                if idx_set is not None and i not in idx_set:
                    continue
                nm = objs[i]["shape_name"]
                c = hvac_class_of(nm)
                g = ginfos[i]
                t = topo_now[i]
                new_nm = nm
                rule = ""

                # 5A / 5B / 5D: Elbow fixes
                if c == 2:  # Elbow (non-vuông)
                    if _is_true_3way_tee(g, t):
                        new_nm, rule = "Tee", "P5D_elbow_to_tee"
                    elif not is_gt_clean and g["nv"] == 4 and g["is_trap"] and g["hf"] >= 0.985 and g["sr"] <= 0.88 and g["sk"] >= 8.0 and not g["has_curve"]:
                        # Crisp 4-corner straight-edged convex trapezoid mislabeled Elbow (doc 632 id 240 & 171 across VW176!)
                        if t["wide_on_duct_side"] and not t["wide_on_duct_end"]:
                            new_nm, rule = "Chân rẽ", "P5A3_elbow_trap_to_cr"
                        else:
                            new_nm, rule = g["reducer_kind"], "P5A3_elbow_trap_to_red"
                    elif not g["has_curve"] and g["rf"] >= 0.90 and g["hf"] >= 0.94 and g["asp"] <= 1.25:
                        has_tv = _has_interior_turning_vanes_or_miter(polys[i], g, seg, seg_cur, tree, lines)
                        if has_tv or (t["perp_ports"] and not t["coax"] and g["nv"] in (4, 5, 6) and g["rcrn"] >= 4):
                            new_nm, rule = "Elbow vuông", "P5B_elbow_to_ev"
                        elif g["is_rect"] and (not t["perp_ports"] or t["coax"]):
                            new_nm, rule = "Duct", "P5A_elbow_rect_to_duct"
                    elif g["is_rect"] and (g["asp"] >= 1.28 or not t["perp_ports"] or t["coax"]):
                        new_nm, rule = "Duct", "P5A_elbow_rect_to_duct"

                # 5A2: Elbow vuông fixes (long straight rect -> Duct; clearly curved -> Elbow)
                elif c == 3:
                    if not is_gt_clean and g["is_rect"] and g["asp"] >= 1.65 and not t["perp_ports"]:
                        new_nm, rule = "Duct", "P5A2_ev_rect_to_duct"
                    elif not is_gt_clean and g["has_curve"] and g["rf"] <= 0.84:
                        new_nm, rule = "Elbow", "P5A2_ev_curved_to_elbow"

                # 5C: Duct fixes (trapezoid -> Reducer/Chân rẽ, curved/5v turning -> Elbow, turning-vane box -> Elbow vuông, 3-way -> Tee)
                elif c == 1:  # Duct
                    if not is_gt_clean and g["is_trap"] and g["sr"] <= 0.88 and g["sk"] >= 7.5 and not g["has_curve"]:
                        # 658 trapezoids mislabeled Duct across VW176 (0 on GT25!)
                        if t["wide_on_duct_side"] and not t["wide_on_duct_end"]:
                            new_nm, rule = "Chân rẽ", "P5C_duct_trap_to_cr"
                        else:
                            new_nm, rule = g["reducer_kind"], "P5C_duct_trap_to_red"
                    elif _is_true_3way_tee(g, t) and g["hf"] <= 0.91:
                        new_nm, rule = "Tee", "P5C_duct_to_tee"
                    elif not g["is_rect"] and g["rf"] <= 0.88:
                        is_turning_ports = (
                            len(t["nbs"]) >= 2
                            and not t["coax"]
                            and any(
                                30.0 <= min(abs(a["port_ang"] - b["port_ang"]), 360.0 - abs(a["port_ang"] - b["port_ang"])) <= 150.0
                                for ia, a in enumerate(t["nbs"])
                                for b in t["nbs"][ia + 1 :]
                            )
                        )
                        if g["has_curve"] and g["rf"] <= 0.86:
                            new_nm, rule = "Elbow", "P5C_duct_curved_to_elbow"
                        elif g["nv"] >= 5 and g["rcrn"] <= 1 and g["asp"] <= 1.38 and t["n_distinct_ports"] <= 2 and is_turning_ports:
                            new_nm, rule = "Elbow", "P5C_duct_curved_to_elbow"
                    elif not is_gt_clean and g["is_rect"] and g["asp"] <= 1.25 and t["perp_ports"] and not t["coax"] and len(t["duct_nbs"]) == 2:
                        if _has_interior_turning_vanes_or_miter(polys[i], g, seg, seg_cur, tree, lines):
                            new_nm, rule = "Elbow vuông", "P5C_duct_tv_to_ev"

                # 5E / 5F: Chân rẽ fixes
                elif c in (7, 8):  # Chân rẽ / Chân rẽ vuông tròn
                    vt_strict, vt_loose = _get_vt(i)
                    if not is_gt_clean and g["has_curve"] and g["rf"] <= 0.88 and not g["is_trap"]:
                        # Curved 90-deg Elbow mislabeled Chân rẽ (48 across VW176, 0 on GT25!)
                        new_nm, rule = "Elbow", "P5E_cr_curved_to_elbow"
                    elif g["is_rect"] and not vt_loose:
                        # Straight 4-right-corner rectangle without V-triangle -> Duct unless true side-wall takeoff on a Duct!
                        # Enforces user rule: "chân rẽ bắt buộc phải có đáy lớn tiếp xúc duct"
                        if (
                            (not t["any_duct_touch"] and g["ss"] >= 2.2 and g["area"] >= 12.0)
                            or (not t["wide_on_duct_side"] and t["ovh_max"] <= 1.42)
                            or t["coax"]
                            or (g["area"] >= 60.0 and t["ovh_max"] <= 1.42)
                        ):
                            new_nm, rule = "Duct", "P5E_cr_rect_to_duct"
                    elif g["is_trap"]:
                        # C4 + doc 470 + vw_15d2 rule: tapered trapezoid inline with a Duct end-cap (wide OR narrow base!)
                        if (t["wide_on_duct_end"] or (t["nar_on_duct_end"] and not t["wide_on_duct_side"] and t["wide_nb_n"] == 0)) and not t["wide_on_duct_side"]:
                            new_nm = g["reducer_kind"]
                            rule = "P5F_cr_inline_to_reducer"

                # 5G: Reducer fixes
                elif c in (4, 5, 6):  # Concentric / Eccentric / bare Reducer vuông tròn
                    vt_strict, _ = _get_vt(i)
                    if not is_gt_clean and g["has_curve"] and g["rf"] <= 0.85:
                        new_nm, rule = "Elbow", "P5G_red_curved_to_elbow"
                    elif g["is_rect"] and not vt_strict and not is_gt_clean and "vuông tròn" not in nm:
                        new_nm, rule = "Duct", "P5G_red_rect_to_duct"
                    elif g["is_trap"]:
                        if t["wide_on_duct_side"] and not t["wide_on_duct_end"] and not t["coax"] and t["ovh_max"] > 1.45:
                            new_nm, rule = "Chân rẽ", "P5G_red_sidetap_to_cr"
                        else:
                            want_base = g["reducer_kind"]
                            if nm == "Reducer vuông tròn":
                                new_nm, rule = f"{want_base} vuông tròn", "P5G_resolve_bare_red_vt"
                            elif not is_gt_clean:
                                ang_w0 = float(g["angs"][g["wide_e"]])
                                ang_w1 = float(g["angs"][(g["wide_e"] + 1) % 4])
                                n_right = int(abs(ang_w0 - 90.0) <= 5.5) + int(abs(ang_w1 - 90.0) <= 5.5)
                                ang_diff = abs(ang_w0 - ang_w1)
                                cur_base = "Concentric Reducer" if nm.startswith("Concentric") else "Eccentric Reducer"
                                if cur_base == "Concentric Reducer" and (n_right == 1 or ang_diff >= 14.0):
                                    new_nm = "Eccentric Reducer" + (" vuông tròn" if "vuông tròn" in nm else "")
                                    rule = "P5G_conc_to_ecc"
                                elif cur_base == "Eccentric Reducer" and n_right == 0 and ang_diff <= 4.5:
                                    new_nm = "Concentric Reducer" + (" vuông tròn" if "vuông tròn" in nm else "")
                                    rule = "P5G_ecc_to_conc"

                # 5H: Tee fixes (straight rect -> Duct; 0-2 nb trapezoid -> Reducer/Chân rẽ)
                elif c == 9 and not is_gt_clean:
                    if g["is_rect"] and g["rf"] >= 0.96:
                        new_nm, rule = "Duct", "P5H_tee_rect_to_duct"
                    elif g["is_trap"] and len(t["nbs"]) <= 2:
                        if t["wide_on_duct_side"] and not t["wide_on_duct_end"]:
                            new_nm, rule = "Chân rẽ", "P5H_tee_trap_to_cr"
                        else:
                            new_nm, rule = g["reducer_kind"], "P5H_tee_trap_to_red"

                if new_nm != nm:
                    objs[i]["shape_name"] = new_nm
                    _log(rule, nm, new_nm, polys[i])
                    changed_any = True

            if not changed_any:
                break

        # ------------------------------------------------------------------
        # PASS 6: Exact C3 'vuông tròn' Suffix Standardization
        # ------------------------------------------------------------------
        for i in range(len(objs)):
            if idx_set is not None and i not in idx_set:
                continue
            nm = objs[i]["shape_name"]
            c = hvac_class_of(nm)
            if c not in (4, 5, 6, 7, 8):
                continue
            vt_strict, vt_loose = _get_vt(i)
            if c == 7:  # Chân rẽ (without suffix)
                if vt_loose:
                    objs[i]["shape_name"] = "Chân rẽ vuông tròn"
                    _log("P6_add_cr_vt", nm, "Chân rẽ vuông tròn", polys[i])
            elif c in (4, 5):  # Concentric / Eccentric Reducer (without suffix)
                if vt_strict:
                    new_nm = f"{nm} vuông tròn"
                    objs[i]["shape_name"] = new_nm
                    _log("P6_add_red_vt", nm, new_nm, polys[i])
            elif c == 6 and nm == "Reducer vuông tròn":
                want_base = ginfos[i]["reducer_kind"]
                new_nm = f"{want_base} vuông tròn"
                objs[i]["shape_name"] = new_nm
                _log("P6_resolve_red_vt", nm, new_nm, polys[i])

    _run_reclassify_and_c3(target_indices=None, rounds=3)

    # ------------------------------------------------------------------
    # PASS 7: High-Precision Missing Bridge Object Recovery (CAD-only)
    # ------------------------------------------------------------------
    # Run on Viewer pages (and optionally GT25 — test showed GT25 rarely misses bridges,
    # keeping same unified deterministic rule across all pages so protocol is uniform!)
    recovered = _recover_missing_bridges(polys, [o["shape_name"] for o in objs], ginfos, seg, seg_w, seg_rgb, seg_cur, tree, lines)
    if recovered:
        start_idx = len(objs)
        for fp, fnm in recovered:
            objs.append({
                "shape_name": fnm,
                "vertices": _poly_verts_list(fp),
                "kind": "line" if fnm == "Duct" else "fitting",
                "group": "primary",
                "origin": "openstroke_gt_clean_v8",
            })
            polys.append(fp)
            ginfos.append(_geom_info(fp))
            _log("P7_recover_bridge", "MISSING", fnm, fp)
        # PASS 8: Consistency sweep on newly recovered objects
        _run_reclassify_and_c3(target_indices=list(range(start_idx, len(objs))), rounds=1)

    # ------------------------------------------------------------------
    # PASS 9: Add "Miệng gió" inner rectangular air dampers / grilles
    # ------------------------------------------------------------------
    from openstroke.hvac_faces import detect_inner_mieng_gio
    from openstroke.relabel import STYLE_KEYS, page_segments_of

    # Normalize output object dicts cleanly
    cleaned: list[dict[str, Any]] = []
    for o, p in zip(objs, polys):
        nm = str(o["shape_name"]).strip()
        if nm in ("Miệng gió", "Volume Control Damper"):
            continue
        out_o: dict[str, Any] = {
            "shape_name": nm,
            "vertices": _poly_verts_list(p),
        }
        if o.get("dn"):
            out_o["dn"] = list(o["dn"])
        if o.get("group"):
            out_o["group"] = o["group"]
        cleaned.append(out_o)

    with np.load(src_npz_path, allow_pickle=True) as z9:
        segs9 = page_segments_of(z9)
        attrs9 = {k: z9[k] for k in (*STYLE_KEYS, "op_counts", "type_code", "fill_opacity", "layer_names", "layer_id") if k in z9.files}
    mg_objs = detect_inner_mieng_gio(cleaned, segs9, attrs=attrs9)
    for mo in mg_objs:
        cleaned.append({
            "shape_name": "Miệng gió",
            "vertices": mo["vertices"],
            "group": "primary",
        })
        _log("P9_add_mieng_gio", "MISSING", "Miệng gió", Polygon(mo["vertices"]))

    dst_gt_path.parent.mkdir(parents=True, exist_ok=True)
    dst_gt_path.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")

    # Compute class distribution before/after
    cls_before = Counter(str(o.get("shape_name") or "").strip() for o in raw_objs if hvac_class_of(o.get("shape_name")) > 0)
    cls_after = Counter(o["shape_name"] for o in cleaned)

    return {
        "stem": stem,
        "split": task["split"],
        "is_gt_clean": is_gt_clean,
        "n_before": n_before,
        "n_after": len(cleaned),
        "n_actions": sum(actions.values()),
        "actions": dict(actions),
        "cls_before": dict(cls_before),
        "cls_after": dict(cls_after),
        "examples": examples,
    }


# ---------------------------------------------------------------------------
# Parallel AI_Takeoff Web HTTP Push (uses official /api/ground-truths/import)
# ---------------------------------------------------------------------------

def _bbox_of(verts: list[list[float]]) -> list[float]:
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def _build_aitakeoff_objects(stem: str, raw_objs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    objs: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for o in raw_objs:
        sname = str(o.get("shape_name") or "").strip()
        if hvac_class_of(sname) <= 0:
            continue
        verts = o.get("vertices") or []
        if len(verts) < 3:
            continue
        v_clean = [[round(float(x), 2), round(float(y), 2)] for x, y in verts]
        idx = len(objs)
        item: dict[str, Any] = {
            "uid": f"p1:obj:{idx + 1}",
            "source_id": idx + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": sname,
            "kind": "symbol" if sname == "Miệng gió" else ("line" if sname == "Duct" else "fitting"),
            "draw_mode": "polygon",
            "closed": True,
            "point_geometry": False,
            "coordinate_system": "display_top_left",
            "vertices": v_clean,
            "bbox": _bbox_of(v_clean),
            "vertex_count": len(v_clean),
            "origin": "openstroke_gt_clean_v8",
            "edited": False,
            "review_id": f"{stem}:{idx}",
        }
        if o.get("dn"):
            item["dn"] = list(o["dn"])
        objs.append(item)
        counts[sname] = counts.get(sname, 0) + 1
    return objs, counts


def push_to_aitakeoff(
    dst_dir: Path,
    sync_dir: Path,
    base_url: str,
    stems_to_push: set[str],
    workers: int = 8,
) -> dict[str, Any]:
    import requests

    idx_path = sync_dir / "hvac_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))

    # Backup original index once
    bak_path = sync_dir / "hvac_index.pre_v8_backup.json"
    if not bak_path.exists():
        shutil.copy2(idx_path, bak_path)

    pages_by_stem = {str(p["stem"]): p for p in (idx_data.get("pages") or [])}
    targets = [pages_by_stem[s] for s in sorted(stems_to_push) if s in pages_by_stem]
    print(f"[push] Pushing {len(targets)} cleaned HVAC pages to {base_url} (workers={workers})...", flush=True)

    def _push_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        stem = str(row["stem"])
        doc_id = int(row["document_id"])
        gt_path = dst_dir / "gt" / f"{stem}.json"
        raw_objs = json.loads(gt_path.read_text(encoding="utf-8"))
        objs, counts = _build_aitakeoff_objects(stem, raw_objs)
        page_payload = {
            "page_number": 1,
            "page_width": float(row["page_width"]),
            "page_height": float(row["page_height"]),
            "drawing_name": f"{stem} ({row.get('orig_filename') or ''}, p.{row.get('orig_page_number') or 1})",
            "objects": objs,
        }
        gt_payload = {
            "name": "openstroke_hvac_v8_clean",
            "note": f"OpenStroke HVAC cleaned v8 | stem={stem} | split={row.get('split', 'train')}",
            "pages": [page_payload],
        }
        body = json.dumps(gt_payload, ensure_ascii=False).encode("utf-8")
        r = requests.post(
            f"{base_url.rstrip('/')}/api/ground-truths/import",
            params={"document_id": doc_id, "mode": "hvac", "replace_all_pages": "true"},
            files={"file": ("gt.json", body, "application/json")},
            timeout=180,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"import GT doc={doc_id} ({stem}): {r.status_code} {r.text[:300]}")
        res = r.json()
        # Update exported snapshot
        exp_rel = row.get("export_file") or f"exported/hvac/{stem}.json"
        exp_path = sync_dir / exp_rel
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        exp_snap = {
            "stem": stem,
            "document_id": doc_id,
            "ground_truth_id": res.get("id") or res.get("ground_truth_id") or row.get("ground_truth_id"),
            "n_objects": len(objs),
            "class_counts": counts,
            "payload": gt_payload,
        }
        exp_path.write_text(json.dumps(exp_snap, ensure_ascii=False), encoding="utf-8")
        return stem, {
            "document_id": doc_id,
            "ground_truth_id": exp_snap["ground_truth_id"],
            "updated_at": res.get("updated_at") or "",
            "n_objects": len(objs),
            "class_counts": counts,
        }

    ok = 0
    errors = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_push_one, row): row["stem"] for row in targets}
        for fut in concurrent.futures.as_completed(futs):
            stem = futs[fut]
            try:
                s, info = fut.result()
                row = pages_by_stem[s]
                row["ground_truth_id"] = info["ground_truth_id"]
                if info["updated_at"]:
                    row["exported_updated_at"] = info["updated_at"]
                row["n_objects"] = info["n_objects"]
                row["class_counts"] = info["class_counts"]
                ok += 1
                if ok % 25 == 0 or ok == len(targets):
                    print(f"  [push] {ok}/{len(targets)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
            except Exception as e:
                errors.append((stem, str(e)))
                print(f"  [push ERROR] {stem}: {e}", flush=True)

    idx_data["gt_name"] = "openstroke_hvac_v8_clean"
    idx_path.write_text(json.dumps(idx_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"pushed": ok, "errors": errors, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def _mieng_gio_worker(task: tuple[str, str, str]) -> tuple[str, int, int, bool]:
    from openstroke.hvac_faces import detect_inner_mieng_gio
    from openstroke.relabel import STYLE_KEYS, page_segments_of

    stem, gt_p_s, npz_p_s = task
    gt_p, npz_p = Path(gt_p_s), Path(npz_p_s)
    raw = json.loads(gt_p.read_text(encoding="utf-8"))
    base = [o for o in raw if str(o.get("shape_name") or "").strip() not in ("Miệng gió", "Volume Control Damper")]
    prev_mg = len(raw) - len(base)
    with np.load(npz_p, allow_pickle=True) as z:
        segs = page_segments_of(z)
        attrs = {k: z[k] for k in (*STYLE_KEYS, "op_counts", "type_code", "fill_opacity", "layer_names", "layer_id") if k in z.files}
    mg = detect_inner_mieng_gio(base, segs, attrs=attrs)
    updated = list(base) + [{"shape_name": "Miệng gió", "vertices": o["vertices"], "group": "primary"} for o in mg]
    changed = (prev_mg != len(mg)) or (len(updated) != len(raw))
    if changed:
        gt_p.write_text(json.dumps(updated, ensure_ascii=False), encoding="utf-8")
    return stem, prev_mg, len(mg), changed


def _add_mieng_gio_on_pack(dst_dir: Path, workers: int = 12, stems_filter: set[str] | None = None) -> set[str]:
    pages = json.loads((dst_dir / "pages.json").read_text(encoding="utf-8"))
    tasks = []
    for p in pages:
        st = str(p["stem"])
        if stems_filter and st not in stems_filter:
            continue
        tasks.append((st, str(dst_dir / "gt" / f"{st}.json"), str(dst_dir / "npz" / f"{st}.npz")))
    tasks.sort(key=lambda t: Path(t[2]).stat().st_size, reverse=True)
    changed_stems: set[str] = set()
    tot_prev = 0
    tot_new = 0
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for done, (st, prev_n, new_n, chg) in enumerate(ex.map(_mieng_gio_worker, tasks), 1):
            tot_prev += prev_n
            tot_new += new_n
            if chg:
                changed_stems.add(st)
            if done % 40 == 0 or done == len(tasks):
                print(f"  [pass9 Miệng gió] {done}/{len(tasks)} | total={tot_new} (prev={tot_prev}, changed_pages={len(changed_stems)}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return changed_stems


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-process deterministic HVAC GT cleaner (v7 -> v8_clean).")
    ap.add_argument("--src", default=str(ROOT / "datasets" / "score_pack_v7_all"))
    ap.add_argument("--dst", default=str(ROOT / "datasets" / "score_pack_v8_clean"))
    ap.add_argument("--workers", type=int, default=min(12, max(2, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--stems", nargs="*", help="Optional subset of stems to clean")
    ap.add_argument("--only-vw", action="store_true", help="Only modify Viewer pages (copy GT25 untouched)")
    ap.add_argument("--push-aitakeoff", action="store_true", help="Push cleaned pages to AI_Takeoff Web via HTTP API")
    ap.add_argument("--push-only", action="store_true", help="Skip cleaning; push already-generated --dst pages using clean_report.json")
    ap.add_argument("--add-mieng-gio-only", action="store_true", help="Preserve existing cleaned --dst GTs (incl. VLM/manual edits) and idempotently add/refresh Miệng gió (Pass 9).")
    ap.add_argument("--push-all", action="store_true", help="With --push-aitakeoff/--push-only, push all pages (default: only changed pages)")
    ap.add_argument("--push-workers", type=int, default=8)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"))
    args = ap.parse_args()

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)

    if args.add_mieng_gio_only:
        stems_to_run = _add_mieng_gio_on_pack(dst_dir, workers=args.workers, stems_filter=set(args.stems or []))
        print(f"[Pass 9 Miệng gió] Updated {len(stems_to_run)} pages in {dst_dir}")
        if args.push_aitakeoff and stems_to_run:
            push_res = push_to_aitakeoff(dst_dir, Path(args.sync_dir), args.url, stems_to_run, workers=args.push_workers)
            print(f"[push] Completed: {push_res['pushed']} pages pushed in {push_res['elapsed_s']}s, errors={len(push_res['errors'])}")
            for e in push_res["errors"][:10]:
                print("  ERR:", e)
        return

    if args.push_only:
        rep_path = dst_dir / "clean_report.json"
        if not rep_path.is_file():
            raise FileNotFoundError(f"Missing {rep_path}; run cleaning first.")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        stems_filter = set(args.stems or [])
        stems_to_push = {
            r["stem"]
            for r in rep.get("pages") or []
            if (args.push_all or int(r.get("n_actions") or 0) > 0)
            and (not stems_filter or r["stem"] in stems_filter)
        }
        push_res = push_to_aitakeoff(dst_dir, Path(args.sync_dir), args.url, stems_to_push, workers=args.push_workers)
        print(f"\n[push] Completed: {push_res['pushed']} pages pushed in {push_res['elapsed_s']}s, errors={len(push_res['errors'])}")
        if push_res["errors"]:
            for e in push_res["errors"][:10]:
                print("  ERR:", e)
        return

    (dst_dir / "gt").mkdir(parents=True, exist_ok=True)
    (dst_dir / "npz").mkdir(parents=True, exist_ok=True)

    pages = json.loads((src_dir / "pages.json").read_text(encoding="utf-8"))
    stems_filter = set(args.stems or [])
    if stems_filter:
        work_pages = [p for p in pages if p["stem"] in stems_filter]
    else:
        work_pages = list(pages)

    # Hardlink npz files so score_pack_v8_clean is 100% standalone at 0 extra disk cost
    for p in pages:
        stem = p["stem"]
        s_npz = src_dir / "npz" / f"{stem}.npz"
        d_npz = dst_dir / "npz" / f"{stem}.npz"
        if s_npz.is_file() and not d_npz.exists():
            try:
                os.link(s_npz, d_npz)
            except OSError:
                shutil.copy2(s_npz, d_npz)
    shutil.copy2(src_dir / "pages.json", dst_dir / "pages.json")

    tasks = []
    for p in work_pages:
        stem = p["stem"]
        if args.only_vw and not stem.startswith("vw_"):
            shutil.copy2(src_dir / "gt" / f"{stem}.json", dst_dir / "gt" / f"{stem}.json")
            continue
        tasks.append({
            "stem": stem,
            "split": str(p.get("split") or "train"),
            "src_gt": str(src_dir / "gt" / f"{stem}.json"),
            "src_npz": str(src_dir / "npz" / f"{stem}.npz"),
            "dst_gt": str(dst_dir / "gt" / f"{stem}.json"),
        })

    # Schedule largest NPZ files first so multi-process pool finishes with zero tail stragglers!
    tasks.sort(key=lambda t: Path(t["src_npz"]).stat().st_size, reverse=True)
    print(f"[clean_hvac_gt] Cleaning {len(tasks)} pages with {args.workers} worker processes (largest-first)...", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(clean_one_page, t) for t in tasks]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [clean] {done}/{len(tasks)} pages ({time.perf_counter() - t0:.1f}s)", flush=True)

    results.sort(key=lambda r: (-r["n_actions"], r["stem"]))

    # Aggregate summary by cohort (GT-Tr, GT-Val, VW-Tr, VW-Val)
    cohorts: dict[str, dict[str, Any]] = {}
    for r in results:
        tag = ("GT-" if r["is_gt_clean"] else "VW-") + ("Val" if r["split"] == "val" else "Tr")
        c = cohorts.setdefault(tag, {
            "pages": 0, "pages_changed": 0, "n_before": 0, "n_after": 0,
            "actions": Counter(), "cls_before": Counter(), "cls_after": Counter(),
        })
        c["pages"] += 1
        c["pages_changed"] += int(r["n_actions"] > 0)
        c["n_before"] += r["n_before"]
        c["n_after"] += r["n_after"]
        c["actions"].update(r["actions"])
        c["cls_before"].update(r["cls_before"])
        c["cls_after"].update(r["cls_after"])

    elapsed = time.perf_counter() - t0
    print(f"\n=== CLEAN SUMMARY ({len(results)} pages in {elapsed:.1f}s) ===", flush=True)
    for tag in ("GT-Tr", "GT-Val", "VW-Tr", "VW-Val"):
        if tag not in cohorts:
            continue
        c = cohorts[tag]
        tot_a = sum(c["actions"].values())
        print(f"\n[{tag}] pages={c['pages']} (changed={c['pages_changed']}) objs: {c['n_before']} -> {c['n_after']} | total_actions={tot_a}")
        for k, v in c["actions"].most_common():
            print(f"  {k:26s}: {v:5d}")
        print(f"  Class dist BEFORE: {dict(c['cls_before'].most_common())}")
        print(f"  Class dist AFTER : {dict(c['cls_after'].most_common())}")

    print("\n=== TOP 15 MOST-CLEANED PAGES ===")
    for r in results[:15]:
        top_a = ", ".join(f"{k}={v}" for k, v in Counter(r["actions"]).most_common(4))
        print(f"  {r['stem']:30s} [{r['split']:5s}] {r['n_before']:4d}->{r['n_after']:4d} acts={r['n_actions']:4d} ({top_a})")

    report = {
        "src": str(src_dir),
        "dst": str(dst_dir),
        "elapsed_s": round(elapsed, 2),
        "cohorts": {
            k: {
                "pages": v["pages"],
                "pages_changed": v["pages_changed"],
                "n_before": v["n_before"],
                "n_after": v["n_after"],
                "actions": dict(v["actions"]),
                "cls_before": dict(v["cls_before"]),
                "cls_after": dict(v["cls_after"]),
            }
            for k, v in cohorts.items()
        },
        "pages": results,
    }
    (dst_dir / "clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.push_aitakeoff:
        stems_to_push = {
            r["stem"] for r in results if (args.push_all or r["n_actions"] > 0)
        }
        push_res = push_to_aitakeoff(dst_dir, Path(args.sync_dir), args.url, stems_to_push, workers=args.push_workers)
        print(f"\n[push] Completed: {push_res['pushed']} pages pushed in {push_res['elapsed_s']}s, errors={len(push_res['errors'])}")
        if push_res["errors"]:
            for e in push_res["errors"][:10]:
                print("  ERR:", e)


if __name__ == "__main__":
    main()
