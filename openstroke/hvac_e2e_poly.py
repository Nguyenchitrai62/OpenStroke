"""Lightweight pure-geometry end-to-end polygon decoder for OpenStroke67-Poly (F363 / H205).

Converts direct model outputs ``(prob, edges, oprob, obj_class_names)`` straight into clean
2D CAD object polygons + semantic class names with ZERO trained post-processing classifiers
(no HGB M1-M6, no global full-page polygonization that can close architectural rooms/stairwells):

  1. Cluster foreground strokes (``prob >= thr``) via H142 signed mutex partition (or CC)
     using the model's same-object edge logits (which include both ``g5`` contact/junction links
     and ``g67`` GPU facing-parallel / concentric-arc cross-interior links).
  2. Vote each object's dynamic base class from length-weighted ``oprob`` (``0 = other`` rejected).
  3. Reconstruct ONE clean Shapely ``Polygon`` strictly per object from its own strokes:
       - Flanged / closed CAD objects: exact local snapped ``polygonize`` (sub-mm CAD fidelity).
       - Un-flanged curved ``Elbow`` arcs (US Revit / AutoCAD): algebraic circle fit + polar-angle
         stitching of outer and inner concentric arcs.
       - Un-flanged open 2-wall ``Duct`` / ``Reducer`` / ``Chân rẽ``: principal-axis wall split
         (ignoring optional interior dashed centerline) + exact 4-corner / polyline-wall stitch.
       - Multi-branch un-flanged ``Tee`` fallback: clean hull polygon.
  4. Optional lightweight pure-geometry HVAC suffixes & terminal grilles (reusing verified
     geometric logic from ``openstroke.hvac_micro`` & ``openstroke.hvac_faces``):
       - Exact corner-to-apex V-triangle & Square-to-Round (``vuông tròn``) tagging.
       - Optional geometric ``Elbow`` angle suffix (``45`` / ``90``).
       - Sidewall + inner ``Miệng gió`` / damper detection inside/flush on ``Duct`` polygons.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union


def _largest_poly(geom) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom if geom.area > 0.0 else None
    polys = [g for g in getattr(geom, "geoms", ()) if g.geom_type == "Polygon" and g.area > 0.0]
    if not polys:
        return None
    return max(polys, key=lambda g: g.area)


def _snap_local_segments(seg_xy: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """Snap nearby segment endpoints strictly within one object (union-find over endpoints <= tol)."""
    s = np.asarray(seg_xy, dtype=np.float64)
    if len(s) == 0:
        return s
    pts = s.reshape(-1, 2).copy()
    m = len(pts)
    if m <= 2 or tol <= 0.0:
        return s
    # Vectorized pairwise clustering (objects typically have 2..120 segments -> tiny O(m^2) or KDTree)
    if m <= 256:
        diff = pts[:, None, :] - pts[None, :, :]
        d2 = (diff * diff).sum(axis=-1)
        ai, bi = np.where((d2 <= tol * tol) & (np.triu(np.ones((m, m), dtype=bool), k=1)))
    else:
        from scipy.spatial import cKDTree

        pairs = np.asarray(list(cKDTree(pts).query_pairs(tol)), dtype=np.int64)
        if len(pairs):
            ai, bi = pairs[:, 0], pairs[:, 1]
        else:
            ai = bi = np.zeros(0, dtype=np.int64)
    if len(ai):
        _, comp = connected_components(
            coo_matrix((np.ones(len(ai)), (ai, bi)), shape=(m, m)), directed=False
        )
        n_c = int(comp.max()) + 1
        cnt = np.bincount(comp, minlength=n_c).astype(np.float64)
        mx = np.bincount(comp, weights=pts[:, 0], minlength=n_c) / np.maximum(cnt, 1.0)
        my = np.bincount(comp, weights=pts[:, 1], minlength=n_c) / np.maximum(cnt, 1.0)
        pts[:, 0] = mx[comp]
        pts[:, 1] = my[comp]
    return pts.reshape(-1, 2, 2)


def _try_local_polygonize(seg_xy: np.ndarray, snap_tol: float = 1.0, min_area: float = 1.5) -> Polygon | None:
    """Exact CAD polygonization strictly within one object's strokes."""
    if len(seg_xy) < 3:
        return None
    snapped = _snap_local_segments(seg_xy, tol=snap_tol)
    d = snapped[:, 1] - snapped[:, 0]
    lens = np.hypot(d[:, 0], d[:, 1])
    keep = lens > 1e-4
    if int(keep.sum()) < 3:
        return None
    lines = [LineString([snapped[i, 0], snapped[i, 1]]) for i in np.flatnonzero(keep)]
    try:
        noded = shapely.node(MultiLineString(lines))
        faces = [p for p in polygonize(noded) if p.is_valid and p.area >= min_area]
    except Exception:
        return None
    if not faces:
        return None
    merged = _largest_poly(unary_union(faces))
    if merged is None or merged.area < min_area:
        return None
    # Guard: ensure the closed face actually represents most of the object's stroke length
    # (prevents one small closed flange tick from eclipsing a long open un-flanged duct)
    tot_len = float(lens[keep].sum())
    if tot_len > 1e-6:
        try:
            cov_len = float(MultiLineString(lines).intersection(merged.buffer(max(snap_tol, 1.25))).length)
        except Exception:
            cov_len = tot_len
        if cov_len < 0.55 * tot_len:
            return None
    return merged


def _chain_segments(seg_xy: np.ndarray, tol: float = 1.5) -> list[np.ndarray]:
    """Group segments into endpoint-connected chains -> list of (K, 2) ordered or point arrays."""
    s = np.asarray(seg_xy, dtype=np.float64)
    n = len(s)
    if n == 0:
        return []
    p0, p1 = s[:, 0], s[:, 1]
    pts = np.concatenate([p0, p1], axis=0)  # (2n, 2)
    edges_i, edges_j = [], []
    if n <= 256:
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1)
        ai, bi = np.where((d2 <= tol * tol) & (np.triu(np.ones((2 * n, 2 * n), dtype=bool), k=1)))
    else:
        from scipy.spatial import cKDTree

        pairs = np.asarray(list(cKDTree(pts).query_pairs(tol)), dtype=np.int64)
        ai, bi = (pairs[:, 0], pairs[:, 1]) if len(pairs) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    for a, b in zip(ai.tolist(), bi.tolist()):
        sa, sb = a % n, b % n
        if sa != sb:
            edges_i.append(sa)
            edges_j.append(sb)
    if edges_i:
        _, comp = connected_components(
            coo_matrix((np.ones(len(edges_i)), (edges_i, edges_j)), shape=(n, n)), directed=False
        )
    else:
        comp = np.arange(n, dtype=np.int64)
    chains = []
    for cid in range(int(comp.max()) + 1):
        idx = np.flatnonzero(comp == cid)
        if len(idx):
            chains.append(s[idx])
    return chains


def _kasa_circle_fit(pts: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic Kasa circle fit -> (cx, cy, radius) or None if near-collinear."""
    if len(pts) < 3:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    mx, my = float(x.mean()), float(y.mean())
    u, v = x - mx, y - my
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    rhs = u * u + v * v
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3 or not np.isfinite(sol).all():
        return None
    uc, vc, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = uc * uc + vc * vc + c0
    if r2 <= 1e-6:
        return None
    r = math.sqrt(r2)
    span = float(math.hypot(x.max() - x.min(), y.max() - y.min()))
    if r > 20.0 * max(span, 1.0) or r < 0.5:
        return None
    return mx + uc, my + vc, r


def _unwrap_angle_order(pts: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Sort 2D points monotonically along their circular arc around (cx, cy), safe across +-pi wrap."""
    if len(pts) <= 2:
        return pts
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    # Find largest angular gap on the circle so the sweep starts cleanly after the gap
    order = np.argsort(ang)
    sa = ang[order]
    gaps = np.empty_like(sa)
    gaps[:-1] = sa[1:] - sa[:-1]
    gaps[-1] = (sa[0] + 2.0 * math.pi) - sa[-1]
    cut = int(np.argmax(gaps))
    start = (cut + 1) % len(order)
    rolled = np.roll(order, -start)
    return pts[rolled]


def _dedup_pts(pts: np.ndarray, tol: float = 0.25) -> np.ndarray:
    if len(pts) <= 1:
        return pts
    keep = [0]
    for i in range(1, len(pts)):
        if float(np.hypot(pts[i, 0] - pts[keep[-1], 0], pts[i, 1] - pts[keep[-1], 1])) > tol:
            keep.append(i)
    return pts[keep]


def _try_concentric_elbow(seg_xy: np.ndarray, min_area: float = 1.5, *, strict_walls: bool = False) -> Polygon | None:
    """Reconstruct an un-flanged curved Elbow from concentric outer + inner arc walls."""
    if len(seg_xy) < 2:
        return None
    chains = _chain_segments(seg_xy, tol=1.5)
    chain_lens = [float(np.hypot(c[:, 1, 0] - c[:, 0, 0], c[:, 1, 1] - c[:, 0, 1]).sum()) for c in chains]
    if not chains:
        return None
    best_ci = int(np.argmax(chain_lens))
    best_pts = np.unique(np.round(chains[best_ci].reshape(-1, 2), 3), axis=0)
    fit = _kasa_circle_fit(best_pts)
    if fit is None:
        return None
    cx, cy, _ = fit

    all_pts = np.unique(np.round(seg_xy.reshape(-1, 2), 3), axis=0)
    if len(all_pts) < 4:
        return None
    radii = np.hypot(all_pts[:, 0] - cx, all_pts[:, 1] - cy)
    r_min, r_max = float(radii.min()), float(radii.max())
    if (r_max - r_min) < 1.5:
        return None

    # Prefer chain-level radius split if we have >= 2 distinct chains (handles centerline cleanly!)
    if len(chains) >= 2:
        c_rad = np.array([
            float(np.hypot(c.reshape(-1, 2)[:, 0] - cx, c.reshape(-1, 2)[:, 1] - cy).mean())
            for c in chains
        ])
        r_lo_c, r_hi_c = float(c_rad.min()), float(c_rad.max())
        if (r_hi_c - r_lo_c) >= 1.5:
            # Drop any interior dashed centerline chain sitting strictly in the middle band
            band_tol = 0.28 * (r_hi_c - r_lo_c)
            outer_c = [chains[i] for i in range(len(chains)) if (r_hi_c - c_rad[i]) <= band_tol]
            inner_c = [chains[i] for i in range(len(chains)) if (c_rad[i] - r_lo_c) <= band_tol]
            if outer_c and inner_c:
                outer_pts = np.unique(np.round(np.concatenate(outer_c, axis=0).reshape(-1, 2), 3), axis=0)
                inner_pts = np.unique(np.round(np.concatenate(inner_c, axis=0).reshape(-1, 2), 3), axis=0)
                if len(outer_pts) >= 2 and len(inner_pts) >= 2:
                    o_ord = _dedup_pts(_unwrap_angle_order(outer_pts, cx, cy))
                    i_ord = _dedup_pts(_unwrap_angle_order(inner_pts, cx, cy))
                    # Align sweep direction so endpoints connect without bow-tie crossing
                    d_same = float(np.hypot(*(o_ord[-1] - i_ord[-1])) + np.hypot(*(o_ord[0] - i_ord[0])))
                    d_flip = float(np.hypot(*(o_ord[-1] - i_ord[0])) + np.hypot(*(o_ord[0] - i_ord[-1])))
                    ring = np.concatenate([o_ord, i_ord[::-1] if d_same <= d_flip else i_ord], axis=0)
                    poly = _largest_poly(Polygon(ring))
                    if poly is not None and poly.area >= min_area:
                        if strict_walls:
                            mrr_a = max(float(poly.minimum_rotated_rectangle.area), 1e-6)
                            if float(poly.area) / mrr_a < 0.42 or len(poly.exterior.coords) - 1 < 4:
                                return None
                        return poly

    r_mid = 0.5 * (r_min + r_max)
    outer_pts = all_pts[radii >= r_mid]
    inner_pts = all_pts[radii < r_mid]
    if len(outer_pts) < 2 or len(inner_pts) < 2:
        return None
    o_ord = _dedup_pts(_unwrap_angle_order(outer_pts, cx, cy))
    i_ord = _dedup_pts(_unwrap_angle_order(inner_pts, cx, cy))
    d_same = float(np.hypot(*(o_ord[-1] - i_ord[-1])) + np.hypot(*(o_ord[0] - i_ord[0])))
    d_flip = float(np.hypot(*(o_ord[-1] - i_ord[0])) + np.hypot(*(o_ord[0] - i_ord[-1])))
    ring = np.concatenate([o_ord, i_ord[::-1] if d_same <= d_flip else i_ord], axis=0)
    poly = _largest_poly(Polygon(ring))
    if poly is None or poly.area < min_area:
        return None
    if strict_walls:
        mrr_a = max(float(poly.minimum_rotated_rectangle.area), 1e-6)
        if float(poly.area) / mrr_a < 0.42 or len(poly.exterior.coords) - 1 < 4:
            return None
    return poly


def _try_open_corridor(seg_xy: np.ndarray, min_area: float = 1.5, *, strict_walls: bool = False) -> Polygon | None:
    """Reconstruct an un-flanged 2-wall Duct / Reducer / Chân rẽ by principal-axis wall stitching."""
    if len(seg_xy) < 2:
        return None
    d = seg_xy[:, 1] - seg_xy[:, 0]
    lens = np.hypot(d[:, 0], d[:, 1])
    valid = lens > 1e-4
    if int(valid.sum()) < 2:
        return None
    sv = seg_xy[valid]
    dv = d[valid] / lens[valid, None]
    lv = lens[valid]

    # Length-weighted principal orientation tensor -> exact duct longitudinal axis u
    T = np.einsum("i,ij,ik->jk", lv, dv, dv)
    eigvals, eigvecs = np.linalg.eigh(T)
    u = eigvecs[:, 1]
    v = np.array([-u[1], u[0]], dtype=np.float64)

    if strict_walls:
        # Require majority of stroke ink to align with corridor axis (rejects diagonal/perpendicular hatch clouds)
        align_frac = float(lv[np.abs(dv @ u) >= 0.70].sum()) / max(float(lv.sum()), 1e-6)
        if align_frac < 0.55:
            return None

    # Project segment midpoints onto transverse axis v
    mids = 0.5 * (sv[:, 0] + sv[:, 1])
    mv = mids @ v
    v_min, v_max = float(mv.min()), float(mv.max())
    width = v_max - v_min
    if width < 1.2:
        return None

    # Ignore optional interior centerline sitting strictly in the middle band when outer walls exist
    v_mid = 0.5 * (v_min + v_max)
    is_top = mv >= (v_mid + 0.15 * width)
    is_bot = mv <= (v_mid - 0.15 * width)
    if is_top.any() and is_bot.any():
        top_pts = sv[is_top].reshape(-1, 2)
        bot_pts = sv[is_bot].reshape(-1, 2)
    else:
        if strict_walls:
            return None
        pts = sv.reshape(-1, 2)
        pv = pts @ v
        pv_mid = 0.5 * (float(pv.min()) + float(pv.max()))
        top_pts = pts[pv >= pv_mid]
        bot_pts = pts[pv < pv_mid]

    if len(top_pts) < 2 or len(bot_pts) < 2:
        return None

    if strict_walls:
        # Both opposing walls must have real length AND genuinely face each other longitudinally (no triangles/bowties!)
        tu = top_pts @ u
        bu = bot_pts @ u
        span_t = float(tu.max() - tu.min())
        span_b = float(bu.max() - bu.min())
        min_sp, max_sp = min(span_t, span_b), max(span_t, span_b)
        if min_sp < 3.0 or min_sp < 0.35 * max_sp:
            return None
        ov_u = min(float(tu.max()), float(bu.max())) - max(float(tu.min()), float(bu.min()))
        if ov_u < 0.30 * min_sp:
            return None

    top_ord = _dedup_pts(top_pts[np.argsort(top_pts @ u)], tol=0.25)
    bot_ord = _dedup_pts(bot_pts[np.argsort(-(bot_pts @ u))], tol=0.25)
    if len(top_ord) < 2 or len(bot_ord) < 2:
        return None

    ring = np.concatenate([top_ord, bot_ord], axis=0)
    poly = _largest_poly(Polygon(ring))
    if poly is None or poly.area < min_area:
        return None
    if strict_walls:
        if len(poly.exterior.coords) - 1 < 4:
            return None
        mrr_a = max(float(poly.minimum_rotated_rectangle.area), 1e-6)
        conv_a = max(float(poly.convex_hull.area), 1e-6)
        if float(poly.area) / mrr_a < 0.58 or float(poly.area) / conv_a < 0.80:
            return None
    return poly


def build_object_polygon(
    seg_xy: np.ndarray,
    *,
    shape_name: str = "",
    is_curved: bool = False,
    snap_tol: float = 1.0,
    min_area: float = 1.5,
    allow_convex_hull: bool = True,
    strict_walls: bool = False,
) -> Polygon | None:
    """Construct one clean Shapely ``Polygon`` strictly from one object's segments ``(S, 2, 2)``."""
    s = np.asarray(seg_xy, dtype=np.float64).reshape(-1, 2, 2)
    if len(s) == 0:
        return None

    # 1. Closed / flanged CAD polygon (sub-mm exact when end flanges exist)
    poly = _try_local_polygonize(s, snap_tol=snap_tol, min_area=min_area)
    if poly is not None:
        return poly

    # 2. Un-flanged curved Elbow (concentric outer + inner arcs)
    nm = str(shape_name or "").lower()
    want_arc = (is_curved or ("elbow" in nm and "vuông" not in nm and "vuong" not in nm))
    if want_arc:
        poly = _try_concentric_elbow(s, min_area=min_area, strict_walls=strict_walls)
        if poly is not None:
            return poly

    # 3. Un-flanged open 2-wall straight / tapered corridor (Duct, Reducer, Chân rẽ)
    poly = _try_open_corridor(s, min_area=min_area, strict_walls=strict_walls)
    if poly is not None:
        return poly

    # 4. Optional fallback for legacy callers (disabled in OpenStroke69-Poly to prevent convex_hull triangles/kites!)
    if allow_convex_hull and len(s) >= 2:
        lines = [LineString([s[i, 0], s[i, 1]]) for i in range(len(s)) if np.hypot(*(s[i, 1] - s[i, 0])) > 1e-4]
        if len(lines) >= 2:
            hull = _largest_poly(MultiLineString(lines).convex_hull)
            if hull is not None and hull.area >= min_area:
                return hull
    return None


def _estimate_elbow_angle_deg(poly: Polygon) -> int | None:
    """Lightweight geometric Elbow sweep angle classifier -> 45 or 90 (or None if ambiguous)."""
    if poly is None or poly.is_empty or poly.area < 4.0:
        return None
    try:
        mrr = poly.minimum_rotated_rectangle
        mc = np.asarray(mrr.exterior.coords, dtype=np.float64)[:-1]
        if len(mc) != 4:
            return None
        e0 = float(np.hypot(*(mc[1] - mc[0])))
        e1 = float(np.hypot(*(mc[2] - mc[1])))
        ls, ss = max(e0, e1), max(min(e0, e1), 1e-6)
        aspect = ls / ss
        fill = float(poly.area) / max(ls * ss, 1e-6)
        # 90-deg elbow fits a nearly square MRR (aspect ~1.0-1.45) with curved cut-out (fill ~0.55-0.82);
        # 45-deg elbow is elongated (aspect >= 1.55) with higher fill ratio along its chord.
        if aspect >= 1.55:
            return 45
        if aspect <= 1.45 and fill <= 0.88:
            return 90
    except Exception:
        return None
    return None


def _verts2(poly: Polygon) -> list[list[float]]:
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    return np.round(coords, 2).tolist()


def decode_e2e_polygons(
    segs,
    prob: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray] | None,
    oprob: np.ndarray | None,
    obj_class_names: list[str] | tuple[str, ...] | None = None,
    curved: np.ndarray | None = None,
    *,
    thr: float = 0.50,
    other_thr: float = 0.50,
    edges_are_probs: bool = False,
    length: np.ndarray | None = None,
    attrs: dict | None = None,
    size_labels=(),
    include_mieng_gio: bool = True,
    apply_suffixes: bool = True,
    elbow_angles: bool = False,
    signed: bool = True,
    link: float = 0.50,
    snap_tol: float = 1.0,
    min_area: float = 2.0,
    timing_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """End-to-end pure-geometry polygon decoder for OpenStroke67-Poly.

    Parameters
    ----------
    segs : PageSegments | np.ndarray
        ``PageSegments`` (with ``.seg`` shape ``(M, 2, 2)`` and ``.shape`` shape ``(M,)``) OR
        an ``(N, 2, 2)`` segment array (one segment per shape).
    prob : (N,) float array
        Per-shape foreground probability.
    edges : (E, 2) int array, (E,) float array | None
        Same-object edge pairs (shape indices) and edge logits (or probabilities if ``edges_are_probs=True``).
    oprob : (N, K_obj) float array | None
        Dynamic per-shape object class probabilities (``0 = other``, ``1..K_obj-1 = dataset classes``).
    obj_class_names : list[str] | None
        Dynamic class names stored in the model checkpoint / manifest (0 hardcoded names required).
    curved : (N,) bool/float array | None
        Optional per-shape curved indicator.

    Returns
    -------
    (objs, cls_out int8, inst_out int32)
        Exact drop-in contract matching ``openstroke.hvac_micro.predict_micro_hvac``.
    """
    prob_arr = np.asarray(prob, dtype=np.float64)
    n = len(prob_arr)
    if n == 0:
        return [], np.zeros(0, dtype=np.int8), np.full(0, -1, dtype=np.int32)

    # Extract segment -> shape mapping cleanly whether passed PageSegments or raw (N, 2, 2) array
    has_page_segs = hasattr(segs, "seg") and (hasattr(segs, "owner") or hasattr(segs, "shape"))
    if has_page_segs:
        seg_arr = np.asarray(segs.seg, dtype=np.float64).reshape(-1, 2, 2)
        seg_shape = np.asarray(segs.owner if hasattr(segs, "owner") else segs.shape, dtype=np.int64)
    else:
        seg_arr = np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2)
        seg_shape = np.arange(len(seg_arr), dtype=np.int64)

    if length is None:
        if len(seg_arr):
            sl = np.hypot(seg_arr[:, 1, 0] - seg_arr[:, 0, 0], seg_arr[:, 1, 1] - seg_arr[:, 0, 1])
            ok_s = (seg_shape >= 0) & (seg_shape < n)
            L = np.bincount(seg_shape[ok_s], weights=sl[ok_s], minlength=n).astype(np.float64)
        else:
            L = np.ones(n, dtype=np.float64)
    else:
        L = np.asarray(length, dtype=np.float64)

    curved_arr = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(n, dtype=bool)

    def _rec(stage: str, dt: float, detail: str = "") -> None:
        if timing_out is not None:
            timing_out.append({"stage": stage, "kind": "logic", "ms": round(dt * 1000.0, 2), "detail": detail})

    # 1. Cluster foreground strokes via H142 signed mutex partition (or CC)
    t_cl = time.perf_counter()
    pick = prob_arr >= float(thr)
    if edges is not None and len(edges[0]):
        ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
        ez = np.asarray(edges[1], dtype=np.float64)
        if edges_are_probs:
            p_cl = np.clip(ez, 1e-6, 1.0 - 1e-6)
            ez = np.log(p_cl / (1.0 - p_cl))
        if signed:
            from .stroke_groups import stroke_instances

            raw_inst = stroke_instances(prob_arr, float(thr), ep, ez)
        else:
            keep_e = (1.0 / (1.0 + np.exp(-np.clip(ez, -20.0, 20.0))) >= float(link)) & pick[ep[:, 0]] & pick[ep[:, 1]]
            if keep_e.any():
                _, cc = connected_components(
                    coo_matrix((np.ones(int(keep_e.sum())), (ep[keep_e, 0], ep[keep_e, 1])), shape=(n, n)),
                    directed=False,
                )
            else:
                cc = np.arange(n, dtype=np.int64)
            raw_inst = np.where(pick, cc, -1)
    else:
        raw_inst = np.where(pick, np.arange(n, dtype=np.int64), -1)
    _rec("Gom cụm từ cạnh model (H142 mutex)", time.perf_counter() - t_cl, f"{int((raw_inst >= 0).sum())} nét")

    # Pre-index segments per shape for O(M) lookup
    t_poly = time.perf_counter()
    valid_seg = (seg_shape >= 0) & (seg_shape < n)
    s_order = np.argsort(seg_shape[valid_seg], kind="mergesort")
    v_idx = np.flatnonzero(valid_seg)[s_order]
    v_sh = seg_shape[v_idx]
    sh_starts = np.searchsorted(v_sh, np.arange(n), side="left")
    sh_ends = np.searchsorted(v_sh, np.arange(n), side="right")

    op = np.asarray(oprob, dtype=np.float64) if (oprob is not None and np.asarray(oprob).ndim == 2 and oprob.shape[1] >= 2) else None
    k_obj = int(op.shape[1]) if op is not None else 2
    names = (
        [str(x) for x in obj_class_names]
        if (obj_class_names and len(obj_class_names) >= k_obj)
        else (["other"] + [f"obj_{k}" for k in range(1, k_obj)])
    )

    # 2. Vote dynamic base class per cluster & build per-object polygon
    objs: list[dict[str, Any]] = []
    obj_polys: list[Polygon] = []
    cls_out = np.zeros(n, dtype=np.int8)
    inst_out = np.full(n, -1, dtype=np.int32)
    n_rej_other = 0

    valid_c = raw_inst >= 0
    if valid_c.any():
        cids = np.unique(raw_inst[valid_c])
        for cid in cids.tolist():
            members = np.flatnonzero(raw_inst == cid)
            if not len(members):
                continue
            w_m = np.maximum(L[members], 1e-6)
            w_tot = float(w_m.sum())
            if op is not None:
                vote = (op[members] * w_m[:, None]).sum(axis=0) / max(w_tot, 1e-9)
                # Hierarchical Bayes decision: reject as `other` only when p_other >= other_thr,
                # otherwise pick argmax over foreground classes 1..K-1 (prevents 7-way FG split losing to p_other=0.28!)
                if float(vote[0]) >= float(other_thr):
                    n_rej_other += 1
                    continue
                cls_id = 1 + int(np.argmax(vote[1:]))
                cls_score = float(1.0 - vote[0])
                sname = names[cls_id]
            else:
                cls_id = 1
                cls_score = float((prob_arr[members] * w_m).sum() / max(w_tot, 1e-9))
                sname = names[1] if len(names) > 1 else "Object"

            # Gather segments belonging to this cluster ONLY
            seg_chunks = [seg_arr[v_idx[sh_starts[s]:sh_ends[s]]] for s in members if sh_ends[s] > sh_starts[s]]
            if not seg_chunks:
                continue
            c_segs = np.concatenate(seg_chunks, axis=0)
            c_curved = float(w_m[curved_arr[members]].sum()) / max(w_tot, 1e-9) >= 0.30
            poly = build_object_polygon(c_segs, shape_name=sname, is_curved=c_curved, snap_tol=snap_tol, min_area=min_area)
            if poly is None or poly.area < min_area:
                continue

            if elbow_angles and sname in ("Elbow", "Elbow vuông"):
                ang = _estimate_elbow_angle_deg(poly)
                if ang is not None:
                    sname = f"{sname} {ang}"

            oid = len(objs)
            objs.append({
                "shape_name": sname,
                "vertices": _verts2(poly),
                "score": round(cls_score, 4),
                "class_id": cls_id,
                "source": "openstroke67_e2e",
            })
            obj_polys.append(poly)
            cls_out[members] = np.int8(min(cls_id, 127))
            inst_out[members] = np.int32(oid)
    _rec("Dựng đa giác từng cụm (cả ống không bích)", time.perf_counter() - t_poly, f"{len(objs)} obj (-{n_rej_other} other)")

    # 3. Lightweight pure-geometry HVAC suffixes & Miệng gió (zero neural / HGB classifiers)
    if objs and has_page_segs:
        if apply_suffixes:
            t_suf = time.perf_counter()
            from . import hvac_faces as hf
            from .hvac_micro import _apply_exact_v_triangle_rule

            n_vt = _apply_exact_v_triangle_rule(objs, segs, pre_polys=obj_polys)
            hf._tag_square_to_round(objs, segs, curved_arr, pre_polys=obj_polys)
            _rec("Hậu tố hình học (V-tri + Vuông-tròn)", time.perf_counter() - t_suf, f"{n_vt} V-tri")

        if include_mieng_gio:
            t_mg = time.perf_counter()
            from . import hvac_faces as hf
            from .hvac_micro import _apply_sidewall_mieng_gio

            objs, obj_polys, sw_mg = _apply_sidewall_mieng_gio(
                objs, obj_polys, [], np.zeros((0, 0), np.float32), np.zeros(0, bool), include_mieng_gio=True,
            )
            dampers = hf.detect_inner_mieng_gio(
                objs, segs, attrs=attrs, size_labels=size_labels, pre_polys=obj_polys,
            )
            n_mg = sum(1 for o in objs if o.get("shape_name") == "Miệng gió")
            if dampers:
                n_mg += len(dampers)
                objs.extend(dampers)
            if sw_mg:
                n_mg += len(sw_mg)
                objs.extend(sw_mg)
            _rec("Phát hiện Miệng gió (hình học)", time.perf_counter() - t_mg, f"{n_mg} MG")

    return objs, cls_out, inst_out


__all__ = [
    "build_object_polygon",
    "decode_e2e_polygons",
]
