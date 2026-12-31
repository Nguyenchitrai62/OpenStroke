"""OpenStroke69-Poly: Rich 76D Pure-CAD B-Rep Proposer, Zero-Shortcut Cache & Two-Phase Clean-Graph Decoder (H207 / F367).

Pure geometry (NumPy / SciPy / Shapely, torch-free, 0 HGB classifiers, 0 hardcoded discipline class names):

  1. ``propose_closed_polygons_v69`` upgrades ``v68``'s proposer on 3 causally proven bottlenecks:
       - Optional ``promote_dash_chains`` (Stage-1 same-object edges) + ``F261`` dangling-degree-1 bridge
         at ``POLY69_PROP_THR`` (rescues micro-dashed duct walls on ``MB_TH4`` / ``vw_f4af``).
       - Branch B (un-flanged open-end & facing-link corridors for US Revit drawings) runs STRICTLY on
         **uncovered** foreground strokes via a single vectorized STRtree mask — 50x faster on dense sheets
         and eliminates duplicate open faces on top of already-closed ducts.
       - Generous inference cap (``max_polys = 2500``) so large sheets never truncate real objects.
  2. ``build_poly_brep_graph_v69`` computes a strictly ``D_4``-invariant **76D pure-CAD B-Rep node descriptor**:
       - Full vectorized ``hf.FEATURES_63`` (63 pure-geometry morphological, interior-ink, scale-relative
         ``SCALE_REL_6``, and local CAD port/T-junction ``V19_TOPO_12`` features — the exact physical
         signals that separate empty ducts from filled architectural boxes and nested split faces), PLUS
       - 13 complementary exact descriptors (``v_fan``, ``x_diag``, vertex-count-invariant 4-side-projected
         ``taper_any`` / ``asym_any``, reflex corners, 45° bevels, open-corridor flags & coverage), PLUS
       - Upgraded **20D** overlap pair features (``12D`` symmetric + ``8D`` strictly antisymmetric, adding
         ``is_nested``, ``is_crossing_ortho``, ``rem_cov_a/b`` Orphan-Parent remainder coverage, and
         ``picked_ink_in_a - picked_ink_in_b`` internal-flange split signal).
  3. ``build_page_poly69_cache`` fixes BOTH train/inference distribution mismatches diagnosed on ``E190``:
       - Hard-negative BG pockets extract BOTH closed AND ``is_open = True`` architectural/pipe corridors
         (eliminating the ``is_open == 1 -> always duct`` shortcut that leaked 12/12 FP on ``US P14``).
       - Computes ``FEATURES_63`` with ``picked_eff = y_fg | bg_sel`` (pretending Stage 1 falsely picked
         those BG strokes!) and ``base_X45 = fg_X45`` (real page duct scale), mathematically preventing
         any ``stroke_cov_frac == 0`` shortcut during training.
  4. ``decode_v69_stage2a_keep`` & ``decode_v69_objects`` support Two-Phase Clean-Graph Neural Refinement
     (Phase 2A filter + antisymmetric ``ov_head`` NMS -> Phase 2B clean-graph ``PolyGraphLayer`` refinement
     strictly on surviving objects, generalizing ``M5`` into a 100% end-to-end neural stage with 0 HGB).
"""
from __future__ import annotations

import json
import math
import os
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import MultiLineString, Polygon

from . import hvac_faces as hf
from .engine.side_worker import SIDE
from .hvac_faces import pair_measure
from .geometry import PageSegments
from .hvac_e2e_poly import _verts2, build_object_polygon
from .hvac_micro import (
    _apply_f261_bridges,
    _grid_filter_segs_idx,
    _internal_crease_v_vs_x,
    bridge_thin_end_flanges,
    merge_diagonal_miter_candidates,
    propose_open_end_candidates,
)
from .poly_brep import (
    POLY_ADJ_DIM,
    POLY_ROI_N,
    _ROI_UV,
    _corner_morphology,
    _dedup_polygons,
    _mrr_frame,
    _subset_page_segments,
    _taper_and_symmetry,
    apply_hvac_suffixes_v68,
    csr_to_polygons,
    eval_poly_v68_counts,
    load_gt_polygons,
    map_gt_poly_name,
    match_proposals_to_gt,
)

#: strokes with this pipe probability or more draw the candidate faces. 0.20 (F382): an extra face is shown to the reviewer
#: with a low class score, a face that was never built is lost without a trace; below 0.20 walls start to pass as sure.
POLY69_PROP_THR = 0.20

# File tag of the page cache; a new tag makes a run rebuild it in parallel instead of reading an older layout
POLY69_CACHE_TAG = "poly69u"

POLY69_CAD63_DIM = len(hf.FEATURES_63)          # 63
POLY69_EXTRA_DIM = 13
POLY69_GEO_DIM = POLY69_CAD63_DIM + POLY69_EXTRA_DIM  # 76
POLY69_ADJ_DIM = POLY_ADJ_DIM                   # 12
POLY69_OV_SYM_DIM = 12
POLY69_OV_ANTI_DIM = 8
POLY69_OV_DIM = POLY69_OV_SYM_DIM + POLY69_OV_ANTI_DIM  # 20
POLY69_CLEAN_TOPO_DIM = 14

# Exact column indices inside ``poly_geo[:, :63]`` that scale with linear scale factor ``s``:
# (col_idx, exponent) where raw value is ``log1p(v)`` and transforms as ``log1p(expm1(x) * s**exp)``.
POLY69_SCALE_LOG_COLS: tuple[tuple[int, float], ...] = (
    (0, 2.0),   # log_area
    (1, 1.0),   # log_long
    (2, 1.0),   # log_short
    (8, 1.0),   # log_perimeter
    (11, 1.0),  # log_ink_inside
    (49, 1.0),  # page_log_p90 (SCALE_REL_6 col 4)
)
_COL63 = {n: i for i, n in enumerate(hf.FEATURES_63)}
_PICKED_INK_COL = _COL63["picked_ink_in_ratio"]
_RF_COL = _COL63["rect_fill"]
_HF_COL = _COL63["hull_fill"]
_ASP_COL = _COL63["aspect"]
_V_FAN_COL = POLY69_CAD63_DIM + 0
_X_DIAG_COL = POLY69_CAD63_DIM + 1
_IS_OPEN_COL = POLY69_CAD63_DIM + 6
_LOG_M_COL = POLY69_CAD63_DIM + 12

# Columns in FEATURES_63 that can grow large (> 10) and benefit from smooth signed-log compression
# (applied AFTER any scale augmentation in PolyBRepHeadV69 so stored cache columns keep exact physical units!).
_LARGE_COLS_63 = (
    _COL63["aspect"],
    _COL63["corners"],
    _COL63["n_strokes"],
    _COL63["touch_faces"],
    _COL63["skew_deg"],
    _COL63["right_corners"],
    _COL63["nb_shared_cnt"],
    _COL63["nb_collinear_cnt"],
    _COL63["nb_ortho_cnt"],
    _COL63["nb_t_side_cnt"],
    _COL63["nb_t_side_max_ratio"],
    _COL63["nb_end_match_cnt"],
    _COL63["nb_max_area_ratio"],
    _COL63["cusp_cnt"],
    _COL63["par_gap_deg"],
    _COL63["end_caps_touched"],
    _COL63["nb_max_short_ratio"],
    _COL63["ink_density_ratio"],
    _COL63["rel_short_med"],
    _COL63["rel_short_p90"],
    _COL63["rel_long_med"],
    _COL63["nb_rel_short_p90"],
    _COL63["rect_any_end_caps"],
    _COL63["concave_bays"],
    _COL63["sharp_cusps_35"],
    _COL63["geom_ports"],
)


def _taper_and_asym_any_n(poly: Polygon, simp_v: np.ndarray, u_axis: np.ndarray, center: np.ndarray) -> tuple[float, float]:
    """Strictly ``D_4``-invariant ``(taper_ratio, taper_asymmetry)`` working for ANY polygon vertex count ``>= 4``.

    Uses exact 4-edge trapezoid geometry when ``len(simp_v) == 4``, and falls back to cross-section
    width slices at ``±35%`` along the MRR major axis ``u_axis`` when a reducer has extra T-junction vertices.
    """
    if len(simp_v) == 4:
        tr, _, ta = _taper_and_symmetry(simp_v)
        return float(tr), float(ta)
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    if len(coords) < 4:
        return 1.0, 0.0
    v_axis = np.array([-u_axis[1], u_axis[0]], dtype=np.float64)
    rel = coords - center[None, :]
    pu = rel @ u_axis
    pv = rel @ v_axis
    umin, umax = float(pu.min()), float(pu.max())
    span_u = max(umax - umin, 1e-6)
    lo_m = pu <= umin + 0.28 * span_u
    hi_m = pu >= umax - 0.28 * span_u
    if not (lo_m.any() and hi_m.any()):
        return 1.0, 0.0
    w_lo = float(pv[lo_m].max() - pv[lo_m].min())
    w_hi = float(pv[hi_m].max() - pv[hi_m].min())
    m_lo = 0.5 * float(pv[lo_m].max() + pv[lo_m].min())
    m_hi = 0.5 * float(pv[hi_m].max() + pv[hi_m].min())
    w_max = max(w_lo, w_hi, 1e-6)
    taper = min(w_lo, w_hi) / w_max
    asym = min(1.5, abs(m_hi - m_lo) / w_max)
    return float(taper), float(asym)


# ---------------------------------------------------------------------------
# 1. Upgraded Closed-Polygon Proposer (promote_dash_chains + F261 + Fast Uncovered Branch B)
# ---------------------------------------------------------------------------


def _uncovered_shape_mask(segs: PageSegments, pk_idx: np.ndarray, polys: list[Polygon]) -> np.ndarray:
    """Vectorized check returning boolean mask over ``pk_idx`` that are NOT yet covered by Branch-A faces.

    Checks 3 sample points (start, mid, end) per picked shape against the FULL buffered closed polygons
    (BOTH interior AND boundary!), so interior herringbone insulation hatching, dampers (MD/VCD), and
    centerlines inside already-closed ducts NEVER leak into Branch-B open-corridor generation!
    """
    n_pk = len(pk_idx)
    if n_pk == 0 or not polys:
        return np.ones(n_pk, dtype=bool)
    off = segs.shape_offsets
    nseg = off[pk_idx + 1] - off[pk_idx]
    has = nseg > 0
    uncov = np.ones(n_pk, dtype=bool)
    if not has.any():
        return uncov
    valid_loc = np.flatnonzero(has)
    sh_ids = pk_idx[valid_loc]
    i0 = off[sh_ids]
    im = off[sh_ids] + (nseg[valid_loc] // 2)
    i1 = off[sh_ids + 1] - 1
    p_start = segs.seg[i0, :2]
    p_mid = 0.5 * (segs.seg[im, :2] + segs.seg[im, 2:])
    p_end = segs.seg[i1, 2:]

    full_bufs = shapely.buffer(np.asarray(polys, dtype=object), 2.2, quad_segs=2)
    tr = shapely.STRtree(full_bufs)
    nv = len(valid_loc)
    hit_cnt = np.zeros(nv, dtype=np.int32)
    for pts_xy in (p_start, p_mid, p_end):
        qi, _ = tr.query(shapely.points(pts_xy), predicate="intersects")
        if len(qi):
            hit_cnt[np.unique(qi)] += 1
    # Covered if >=2/3 sample points lie inside or on boundary of closed faces
    uncov[valid_loc[hit_cnt >= 2]] = False
    return uncov


MIN_FACE_AREA = 1.0   # pt^2, the face builder's own floor


def _faces_lost(before: list[Polygon], after: list[Polygon], iou: float = 0.90) -> list[Polygon]:
    """Faces of ``before`` that no face of ``after`` reproduces (IoU >= ``iou``), each once."""
    src = [f for f in before if f is not None and f.is_valid and f.area >= MIN_FACE_AREA]
    if not src:
        return []
    seen = {f.wkb for f in after if f is not None}
    src = [f for f in {f.wkb: f for f in src}.values() if f.wkb not in seen]
    ref = [f for f in after if f is not None and f.is_valid and f.area > 0]
    if not src or not ref:
        return src
    a, b = np.asarray(src, dtype=object), np.asarray(ref, dtype=object)
    i, j = shapely.STRtree(b).query(a, predicate="intersects")
    aa, ab = shapely.area(a), shapely.area(b)
    near = np.minimum(aa[i], ab[j]) >= iou * np.maximum(aa[i], ab[j])   # areas too different can never reach the IoU
    i, j = i[near], j[near]
    ia = shapely.area(shapely.intersection(a[i], b[j]))
    same = np.zeros(len(a), dtype=bool)
    same[i[ia >= iou * (aa[i] + ab[j] - ia)]] = True
    return [f for f, s in zip(src, same.tolist()) if not s]


def picked_strokes_v69(
    segs: PageSegments,
    p_arr: np.ndarray,
    L: np.ndarray,
    *,
    thr: float,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    edges_are_probs: bool = False,
    attrs: dict | None = None,
    use_promote_dash: bool = True,
    use_f261: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """``(probabilities after the dash promotion, picked mask)`` the faces of ``propose_closed_polygons_v69`` are built from."""
    # 1. Optional Stage-1 micro-dash chain promotion (F324: rescues low-prob dashed walls via same_obj links)
    p_eff = p_arr
    if use_promote_dash and edges is not None and len(edges[0]) and attrs is not None:
        try:
            from .obj_groups import promote_dash_chains

            p_up, _lifted = promote_dash_chains(
                p_arr.astype(np.float32),
                edges,
                segs,
                L,
                attrs,
                thr=float(thr),
                edge_logits=not bool(edges_are_probs),
            )
            if _lifted.any():
                p_eff = p_up.astype(np.float64)
        except Exception:
            p_eff = p_arr

    # 2. Optional F261 dangling-degree-1 bridge promotion
    if use_f261:
        picked = _apply_f261_bridges(segs, p_eff, L, float(thr))
    else:
        picked = p_eff >= float(thr)
    return p_eff, picked


def propose_closed_polygons_v69(
    segs: PageSegments,
    prob: np.ndarray,
    curved: np.ndarray | None = None,
    *,
    thr: float = POLY69_PROP_THR,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    edges_are_probs: bool = False,
    length: np.ndarray | None = None,
    attrs: dict | None = None,
    allow_open_corridors: bool = True,
    use_promote_dash: bool = True,
    use_f261: bool = True,
    max_polys: int = 12000,
    timing_out: list[dict[str, Any]] | None = None,
    keep_drawn_faces: bool = True,
    _picked: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[Polygon], np.ndarray, np.ndarray]:
    """Propose closed 2D CAD polygons for ``OpenStroke69-Poly``.

    ``keep_drawn_faces``: a clean-up step (seam split, miter merge, thin-flange bridge) may add its version of an outline but
    never remove the one drawn on the page; which of the two is the object is the model's choice, not a size threshold's.

    Returns ``(polys, is_open_bool, picked_bool)`` so ``build_poly_brep_graph_v69`` receives the EXACT
    ``picked`` mask (including promoted dashes & F261 bridges) used to construct the faces!
    """
    t0 = time.perf_counter()
    p_arr = np.asarray(prob, dtype=np.float64)
    n = len(p_arr)
    if n == 0 or not (p_arr >= float(thr)).any():
        return [], np.zeros(0, dtype=bool), np.zeros(n, dtype=bool)
    cur = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(n, dtype=bool)
    L = np.asarray(length, dtype=np.float64) if length is not None else segs.shape_length().astype(np.float64)

    p_eff, picked = picked_strokes_v69(segs, p_arr, L, thr=thr, edges=edges, edges_are_probs=edges_are_probs, attrs=attrs,
                                       use_promote_dash=use_promote_dash, use_f261=use_f261) if _picked is None else _picked

    pk_idx = np.flatnonzero(picked)
    if len(pk_idx) == 0:
        return [], np.zeros(0, dtype=bool), picked

    # 3. Branch A: Shared-flange closed planar cycles + T-junction splits + miter merge + thin end-flange bridge
    sub_segs, _ = _subset_page_segments(segs, pk_idx)
    sub_pk = np.ones(len(pk_idx), dtype=bool)
    sub_cur = cur[pk_idx]

    faces, src, inner, _ = hf.priority_candidates(sub_segs, sub_pk, curved=sub_cur, return_t1_parents=True)
    unsplit = list(faces)
    faces, src, inner = hf._split_tangent_seams(faces, src, inner, sub_segs, sub_pk, sub_cur)
    drawn = list(faces)
    if len(faces) >= 2:
        faces, _ = merge_diagonal_miter_candidates(faces)
        faces, _ = bridge_thin_end_flanges(faces, sub_segs, sub_pk, return_ext_seam=False)
    if keep_drawn_faces:
        # As drawn first (a near-identical cleaned copy is dropped by the dedup below), then the cleaned and unsplit variants
        faces = drawn + _faces_lost(faces, drawn)
        faces += _faces_lost(unsplit, faces)

    polys: list[Polygon] = [f for f in faces if f is not None and f.is_valid and f.area >= MIN_FACE_AREA]
    is_open: list[bool] = [False] * len(polys)

    if timing_out is not None:
        timing_out.append({
            "stage": "Dựng vòng kín chia sẻ bích (B-Rep v69)",
            "kind": "logic",
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"{len(polys)} mặt kín",
        })

    # 4. Branch B: Open-corridor closure STRICTLY on uncovered foreground strokes (0 convex_hull triangles/kites!)
    if allow_open_corridors:
        t1 = time.perf_counter()
        n_open_add = 0
        closed_only = [p for p, op in zip(polys, is_open) if not op]
        closed_tr = shapely.STRtree(closed_only) if closed_only else None

        def _overlaps_closed_heavily(cand: Polygon, thr_ioa: float = 0.50) -> bool:
            if closed_tr is None:
                return False
            ca = max(float(cand.area), 1e-6)
            inter_tot = 0.0
            for ci in closed_tr.query(cand, predicate="intersects"):
                inter_tot += float(cand.intersection(closed_only[int(ci)]).area)
                if inter_tot / ca >= thr_ioa:
                    return True
            return False

        try:
            p90s = 15.0
            if closed_only:
                mrr_ex = hf._bulk_ring_coords(shapely.minimum_rotated_rectangle(np.asarray(closed_only, dtype=object)))
                ss_list = [
                    min(float(np.hypot(*(rr[1] - rr[0]))), float(np.hypot(*(rr[2] - rr[1]))))
                    for rr in mrr_ex
                    if len(rr) >= 4
                ]
                if ss_list:
                    p90s = float(np.percentile(ss_list, 90))
            m6_res = propose_open_end_candidates(sub_segs, sub_pk, sub_cur, closed_only, page_p90_short=p90s)
            m6_polys = m6_res[0] if isinstance(m6_res, tuple) else m6_res
            for item in m6_polys:
                p_m = item.get("poly") if isinstance(item, dict) else (item[0] if isinstance(item, tuple) else item)
                if not (isinstance(p_m, Polygon) and p_m.is_valid and p_m.area >= 2.0):
                    continue
                if len(p_m.exterior.coords) - 1 < 4:
                    continue
                mrr_a = max(float(p_m.minimum_rotated_rectangle.area), 1e-6)
                if float(p_m.area) / mrr_a < 0.52 or _overlaps_closed_heavily(p_m, thr_ioa=0.55):
                    continue
                polys.append(p_m)
                is_open.append(True)
                n_open_add += 1
        except Exception:
            pass

        # Vectorized uncovered check (interior + boundary) for facing-link un-flanged corridors (US Revit 2-wall ducts & concentric elbows)
        if edges is not None and len(edges[0]):
            uncov_sub = _uncovered_shape_mask(segs, pk_idx, closed_only)
            uncov_idx = pk_idx[uncov_sub]
            if len(uncov_idx) >= 2:
                from .stroke_groups import stroke_instances

                ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
                ez = np.asarray(edges[1], dtype=np.float64)
                if edges_are_probs:
                    pc = np.clip(ez, 1e-6, 1.0 - 1e-6)
                    ez = np.log(pc / (1.0 - pc))
                # Restrict stroke_instances ONLY to uncovered picked shapes -> 50x faster & 0 interior hatch clusters!
                p_uncov = np.zeros(n, dtype=np.float64)
                p_uncov[uncov_idx] = p_eff[uncov_idx]
                raw_inst = stroke_instances(p_uncov, float(thr), ep, ez)
                vc = raw_inst >= 0
                if vc.any():
                    for cid in np.unique(raw_inst[vc]).tolist():
                        ms = np.flatnonzero(raw_inst == cid)
                        if len(ms) < 2:
                            continue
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
                        p_o = build_object_polygon(
                            c_segs,
                            is_curved=bool(cur[ms].any()),
                            snap_tol=1.0,
                            min_area=2.0,
                            allow_convex_hull=False,
                            strict_walls=True,
                        )
                        if p_o is not None and p_o.is_valid and p_o.area >= 2.0 and not _overlaps_closed_heavily(p_o, thr_ioa=0.50):
                            polys.append(p_o)
                            is_open.append(True)
                            n_open_add += 1

        if timing_out is not None and n_open_add > 0:
            timing_out.append({
                "stage": "Khép ống hở trên nét còn dư (Open-Corridor)",
                "kind": "logic",
                "ms": round((time.perf_counter() - t1) * 1000.0, 2),
                "detail": f"+{n_open_add} ứng viên",
            })

    polys, is_open_arr = _dedup_polygons(polys, is_open, iou_thr=0.90, min_area=MIN_FACE_AREA)

    if max_polys > 0 and len(polys) > max_polys:
        areas = np.array([float(p.area) for p in polys], dtype=np.float64)
        med_a = float(np.median(areas))
        rank = (~is_open_arr).astype(np.float64) * 10.0 - np.abs(np.log((areas + 1.0) / (med_a + 1.0)))
        keep = np.argsort(-rank)[:max_polys]
        keep.sort()
        polys = [polys[i] for i in keep.tolist()]
        is_open_arr = is_open_arr[keep]

    return polys, is_open_arr, picked


# ---------------------------------------------------------------------------
# 1b. Candidate edges (v0.69.2): close outlines whose stroke Stage 1 missed
# ---------------------------------------------------------------------------

RESCUE_GAP = 1.0            # pt: endpoint-to-endpoint distance of a candidate edge to a picked stroke
RESCUE_MIN_SEED_COV = 0.25  # a rescued face needs at least this share of its outline drawn by picked strokes


def stroke_style_ids(attrs: dict | None, n: int) -> np.ndarray | None:
    """Integer pen id (width + stroke colour) per stroke; ``None`` when the attributes are missing."""
    if attrs is None or "width" not in attrs or "stroke_rgb" not in attrs:
        return None
    w = np.nan_to_num(np.asarray(attrs["width"], dtype=np.float64).reshape(-1))
    c = np.nan_to_num(np.asarray(attrs["stroke_rgb"], dtype=np.float64))
    if len(w) != n or len(c) != n:
        return None
    key = np.round(w * 1000.0).astype(np.int64)
    for j in range(c.reshape(n, -1).shape[1]):
        key = key * 512 + np.clip(np.round(c.reshape(n, -1)[:, j] * 100.0), -1, 510).astype(np.int64) + 1
    return np.unique(key, return_inverse=True)[1].reshape(-1)


def _strokes_spanning_picked(
    segs: PageSegments, anchor: np.ndarray, pool: np.ndarray, style: np.ndarray, gap: float
) -> np.ndarray:
    """Strokes of ``pool`` whose first and last points both lie within ``gap`` of a same-pen ``anchor`` stroke's body."""
    out = np.zeros(len(anchor), dtype=bool)
    off = segs.shape_offsets
    sel = np.flatnonzero(anchor[segs.owner])
    if not len(sel):
        return out
    lo, hi = segs.seg[sel, :2].min(axis=0), segs.seg[sel, 2:].max(axis=0)
    lo, hi = np.minimum(lo, segs.seg[sel, 2:].min(axis=0)) - gap, np.maximum(hi, segs.seg[sel, :2].max(axis=0)) + gap
    ids = np.flatnonzero(pool & (off[1:] > off[:-1]) & np.isin(style, np.unique(style[anchor])))
    if not len(ids):
        return out
    a, b = segs.seg[off[ids], :2], segs.seg[off[ids + 1] - 1, 2:]
    near = ((a >= lo) & (a <= hi) & (b >= lo) & (b <= hi)).all(axis=1) & (np.hypot(*(a - b).T) >= 1.5)
    ids, a, b = ids[near], a[near], b[near]
    if not len(ids):
        return out
    tree = shapely.STRtree(shapely.linestrings(segs.seg[sel].reshape(-1, 2, 2)))
    st = style[segs.owner[sel]]
    hit = np.ones(len(ids), dtype=bool)
    for pts in (a, b):
        qi, qs = tree.query(shapely.points(pts), predicate="dwithin", distance=gap)
        m = st[qs] == style[ids[qi]]
        hit &= np.bincount(qi[m], minlength=len(ids)) > 0
    out[ids[hit]] = True
    return out


def rescue_candidate_strokes(
    segs: PageSegments,
    picked: np.ndarray,
    style: np.ndarray | None,
    *,
    prob: np.ndarray | None = None,
    gap: float = RESCUE_GAP,
    max_candidates: int | None = None,
    both_ends: bool = True,
) -> np.ndarray:
    """Unpicked strokes with an endpoint touching an endpoint of a picked stroke drawn with the same pen, plus (``both_ends``)
    same-pen strokes whose two ends both land on such strokes, mid-span included: the side of a branch on a long duct wall.

    They only *propose* outlines: they are never reported as picked, and Phase 2 still has to accept the face.
    """
    n = len(picked)
    out = np.zeros(n, dtype=bool)
    if style is None or n == 0 or not len(segs.seg):
        return out
    from scipy.spatial import cKDTree

    off = segs.shape_offsets
    e, own = segs.seg, segs.owner
    ms = picked[own]
    # Only strokes with real geometry and few segments (long polylines are symbols / text outlines, not a missing side)
    ok_shape = (off[1:] - off[:-1]) <= 16
    ok = ok_shape[own] & ~ms
    ci = np.flatnonzero(ok)
    if not ms.any() or not len(ci):
        return out
    tree = cKDTree(np.r_[e[ms, :2], e[ms, 2:]])
    st_seed = np.r_[style[own[ms]], style[own[ms]]]
    for c in (e[ci, :2], e[ci, 2:]):
        d, k = tree.query(c, k=min(4, len(st_seed)), distance_upper_bound=float(gap))
        d, k = d.reshape(len(ci), -1), k.reshape(len(ci), -1)
        hit = np.isfinite(d) & (st_seed[np.minimum(k, len(st_seed) - 1)] == style[own[ci]][:, None])
        out[own[ci][hit.any(axis=1)]] = True
    if both_ends:
        out |= _strokes_spanning_picked(segs, picked | out, ok_shape & ~picked & ~out, style, float(gap))
    cap = int(max_candidates) if max_candidates is not None else max(400, int(picked.sum()))
    idx = np.flatnonzero(out)
    if len(idx) > cap:
        rank = np.asarray(prob, dtype=np.float64)[idx] if prob is not None else -idx.astype(np.float64)
        out[:] = False
        out[idx[np.argsort(-rank, kind="stable")[:cap]]] = True
    return out


def _outline_coverage(polys: list[Polygon], segs: PageSegments, mask: np.ndarray, tol: float = 1.2) -> np.ndarray:
    """Share of each outline lying along the strokes in ``mask`` (union, so doubled strokes count once)."""
    cov = np.zeros(len(polys), dtype=np.float64)
    sel = np.flatnonzero(mask[segs.owner]) if len(segs.seg) else np.zeros(0, np.int64)
    if not len(polys) or not len(sel):
        return cov
    bufs = shapely.buffer(shapely.linestrings(segs.seg[sel].reshape(-1, 2, 2)), tol, quad_segs=2, cap_style="flat")
    tree = shapely.STRtree(bufs)
    rings = shapely.get_exterior_ring(np.asarray(polys, dtype=object))
    qi, qs = tree.query(rings, predicate="intersects")
    order = np.argsort(qi, kind="stable")
    qi, qs = qi[order], qs[order]
    ids, at = np.unique(qi, return_index=True)
    joined = np.array([shapely.union_all(g) for g in np.split(bufs[qs], at[1:])] if len(ids) else [], dtype=object)
    cov[ids] = pair_measure(shapely.length, rings[ids], joined)
    return cov / np.maximum(shapely.length(rings), 1e-6)


#: picked strokes from which the two passes of a page run side by side
SIDE_MIN_STROKES = 400


def _second_pass_prob(prob: np.ndarray, picked: np.ndarray, cand: np.ndarray, thr: float) -> np.ndarray:
    p2 = np.where(cand, np.maximum(prob, float(thr) + 1e-3), prob)
    p2[picked] = np.maximum(p2[picked], float(thr) + 1e-3)
    return p2


def propose_with_candidate_edges_v69(
    segs: PageSegments,
    prob: np.ndarray,
    curved: np.ndarray | None = None,
    *,
    thr: float = POLY69_PROP_THR,
    attrs: dict | None = None,
    style: np.ndarray | None = None,
    max_polys: int = 12000,
    timing_out: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> tuple[list[Polygon], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``propose_closed_polygons_v69`` on the picked strokes, then once more with candidate edges added.

    Returns ``(polys, is_open, picked, rescued, is_rescue)``. The base faces come first and are never replaced or
    dropped for a rescued one; ``picked`` stays the Stage-1 mask, so a rescued face shows a partly unpicked outline.
    ``rescued`` marks the candidate strokes and ``is_rescue`` the faces that exist only because of them.
    """
    p0 = np.asarray(prob, dtype=np.float64)
    ahead = side = None
    if len(p0) and int((p0 >= float(thr)).sum()) >= SIDE_MIN_STROKES:
        # the second pass needs only the picked strokes: on a large page a helper process runs it while this one does the first
        L0 = np.asarray(kw["length"], dtype=np.float64) if kw.get("length") is not None else segs.shape_length().astype(np.float64)
        ahead = picked_strokes_v69(segs, p0, L0, thr=thr, edges=kw.get("edges"), edges_are_probs=kw.get("edges_are_probs", False), attrs=attrs,
                                   use_promote_dash=kw.get("use_promote_dash", True), use_f261=kw.get("use_f261", True))
        if ahead[1].any():
            cand0 = rescue_candidate_strokes(segs, ahead[1], style if style is not None else stroke_style_ids(attrs, len(p0)), prob=prob)
            if cand0.any():
                side = SIDE.submit("openstroke.poly_brep_v69:propose_closed_polygons_v69", segs, _second_pass_prob(p0, ahead[1], cand0, thr), curved,
                                   thr=thr, attrs=attrs, max_polys=0, **{**kw, "use_promote_dash": False})
    try:
        polys, is_open, picked = propose_closed_polygons_v69(
            segs, prob, curved, thr=thr, attrs=attrs, max_polys=max_polys, timing_out=timing_out, _picked=ahead, **kw
        )
    except BaseException:
        if side is not None:
            side()
        raise
    second = None
    if side is not None:
        try:
            second = side()
        except RuntimeError:
            second = None                      # done here instead
    n = len(picked)
    none = np.zeros(n, dtype=bool)
    is_resc = np.zeros(len(polys), dtype=bool)
    if n == 0 or not picked.any() or len(polys) >= max_polys > 0:
        return polys, is_open, picked, none, is_resc
    t0 = time.perf_counter()
    sty = style if style is not None else stroke_style_ids(attrs, n)
    cand = rescue_candidate_strokes(segs, picked, sty, prob=prob)
    if not cand.any():
        return polys, is_open, picked, none, is_resc

    if second is None:
        kw2 = {**kw, "use_promote_dash": False}   # dash chains and bridges of the first pass are already in ``picked``
        second = propose_closed_polygons_v69(segs, _second_pass_prob(p0, picked, cand, thr), curved, thr=thr, attrs=attrs, max_polys=0, **kw2)
    ex, ex_open, _ = second
    # Keep only new faces: not a copy of a base face, touching a candidate edge, and mostly anchored on picked strokes
    if ex and polys:
        arr, base = np.asarray(ex, dtype=object), np.asarray(polys, dtype=object)
        qi, bi = shapely.STRtree(base).query(arr, predicate="intersects")
        ia = shapely.area(shapely.intersection(arr[qi], base[bi]))
        dup = ia / np.maximum(shapely.area(arr)[qi] + shapely.area(base)[bi] - ia, 1e-9) >= 0.90
        new = np.ones(len(ex), dtype=bool)
        new[qi[dup]] = False
    else:
        new = np.ones(len(ex), dtype=bool)
    idx = np.flatnonzero(new)
    if len(idx):
        sub = [ex[i] for i in idx.tolist()]
        seed_cov, cand_cov = _outline_coverage(sub, segs, picked), _outline_coverage(sub, segs, cand)
        idx = idx[(seed_cov >= RESCUE_MIN_SEED_COV) & (cand_cov >= 0.02)]
    if max_polys > 0 and len(polys) + len(idx) > max_polys:
        idx = idx[: max(0, max_polys - len(polys))]
    if len(idx):
        polys = polys + [ex[i] for i in idx.tolist()]
        is_open = np.concatenate([is_open, ex_open[idx]])
        is_resc = np.concatenate([is_resc, np.ones(len(idx), dtype=bool)])
    if timing_out is not None:
        timing_out.append({
            "stage": "Cạnh ứng viên (nét bị sót)",
            "kind": "logic",
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"{int(cand.sum())} nét, +{len(idx)} khối",
        })
    return polys, is_open, picked, cand, is_resc


# ---------------------------------------------------------------------------
# 2. Rich 76D Strictly D4-Invariant B-Rep Graph + 20D Antisymmetric Overlap Builder
# ---------------------------------------------------------------------------


def build_poly_brep_graph_v69(
    polys: list[Polygon],
    is_open: np.ndarray,
    segs: PageSegments,
    picked: np.ndarray,
    curved: np.ndarray | None,
    *,
    center_xy: tuple[float, float] | np.ndarray | None = None,
    n_shapes: int | None = None,
    ref_x45: np.ndarray | None = None,
    max_bdry_per_poly: int = 48,
    max_int_per_poly: int = 32,
    rescued: np.ndarray | None = None,
    is_rescue: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract strictly ``D_4``-invariant 76D pure-CAD features, oriented 5x5 MRR RoI coords,
    multi-membership boundary/interior stroke incidence, adjacency graph ``E_adj (12D)``,
    and enriched overlap graph ``E_ov (20D = 12D sym + 8D anti)``.
    """
    M = len(polys)
    if M == 0:
        return {
            "poly_geo": np.zeros((0, POLY69_GEO_DIM), dtype=np.float32),
            "poly_roi_xy": np.zeros((0, POLY_ROI_N, 2), dtype=np.float32),
            "poly_center": np.zeros((0, 2), dtype=np.float32),
            "bdry_p": np.zeros(0, dtype=np.int64),
            "bdry_s": np.zeros(0, dtype=np.int64),
            "bdry_w": np.zeros(0, dtype=np.float32),
            "bdry_m": np.zeros(0, dtype=np.uint8),
            "bdry_b": np.zeros(0, dtype=np.uint8),
            "int_p": np.zeros(0, dtype=np.int64),
            "int_s": np.zeros(0, dtype=np.int64),
            "int_w": np.zeros(0, dtype=np.float32),
            "adj_ij": np.zeros((0, 2), dtype=np.int64),
            "adj_feat": np.zeros((0, POLY69_ADJ_DIM), dtype=np.float32),
            "ov_ij": np.zeros((0, 2), dtype=np.int64),
            "ov_feat": np.zeros((0, POLY69_OV_DIM), dtype=np.float32),
        }

    is_open_b = np.asarray(is_open, dtype=bool)
    n_sh = int(n_shapes) if n_shapes is not None else max(int(len(segs.shape_offsets) - 1), 0)
    pk = np.asarray(picked, dtype=bool)
    if len(pk) < n_sh:
        pk = np.pad(pk, (0, n_sh - len(pk)))
    cur = np.asarray(curved, dtype=bool) if curved is not None else np.zeros(n_sh, dtype=bool)
    if len(cur) < n_sh:
        cur = np.pad(cur, (0, n_sh - len(cur)))

    # 1. Full vectorized 63D pure-CAD features (exact Micro-Suite M3 v3.1 physical descriptors, 0 HGB!)
    ctx_f: dict[str, Any] = {}
    X45 = hf.face_features(polys, segs, pk, cur, _ctx=ctx_f)
    X63 = np.nan_to_num(
        hf._add_v19_topo_12(polys, X45, segs=segs, picked=pk, _ctx=ctx_f).astype(np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    if ref_x45 is not None and len(ref_x45) >= 3:
        # Anchor SCALE_REL_6 strictly on real page duct scale (unpolluted by synthetic BG hard-neg pockets)
        X63[:, 45:51] = np.nan_to_num(hf._add_scale_rel_6(X45, ref_X45=ref_x45)[:, 45:51], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ctx_f.clear()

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
    conc_arr = np.empty(M, dtype=np.float64)
    bev_arr = np.empty(M, dtype=np.float64)
    tap_arr = np.empty(M, dtype=np.float64)
    asym_arr = np.empty(M, dtype=np.float64)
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
        _, _, conc, bev, simp_v = _corner_morphology(p, ss)
        conc_arr[i] = conc
        bev_arr[i] = bev
        t_r, t_a = _taper_and_asym_any_n(p, simp_v, u, c)
        tap_arr[i] = t_r
        asym_arr[i] = t_a

        v = np.array([-u[1], u[0]], dtype=np.float64)
        pts_w = c[None, :] + (_ROI_UV[:, 0:1] * (0.5 * ls)) * u[None, :] + (_ROI_UV[:, 1:2] * (0.5 * ss)) * v[None, :]
        roi_xy[i, :, 0] = (pts_w[:, 0] - cx0).astype(np.float32)
        roi_xy[i, :, 1] = (pts_w[:, 1] - cy0).astype(np.float32)

    # 2. Sparse Multi-Membership Boundary & Interior Stroke Incidence + V-fan / X-diag
    bdry_p_list: list[int] = []
    bdry_s_list: list[int] = []
    bdry_w_list: list[float] = []
    bdry_m_list: list[int] = []   # 1 = candidate edge (stroke Stage 1 missed) of a rescued face
    bdry_b_list: list[int] = []   # 1 = side borrowed from a much longer stroke (branch on a long duct wall)
    sh_len = segs.shape_length()
    int_p_list: list[int] = []
    int_s_list: list[int] = []
    int_w_list: list[float] = []

    bdry_all_cov = np.zeros(M, dtype=np.float64)
    int_cur_ratio = np.zeros(M, dtype=np.float64)
    n_bdry_sh = np.zeros(M, dtype=np.float64)
    n_int_sh = np.zeros(M, dtype=np.float64)

    v_fan, x_diag = _internal_crease_v_vs_x(polys, segs)

    if len(segs.seg):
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

                q_p, q_s = s_tree.query(ext_bufs, predicate="intersects")
                if len(q_p):
                    order_b = np.argsort(q_p, kind="mergesort")
                    q_p, q_s = q_p[order_b], q_s[order_b]
                    up_b, sp_b = np.unique(q_p, return_index=True)
                    ep_b = np.r_[sp_b[1:], len(q_p)]
                    inter_b = pair_measure(shapely.length, s_lines[q_s], ext_bufs[q_p])
                    for pi, a, b in zip(up_b.tolist(), sp_b.tolist(), ep_b.tolist()):
                        cand_s = q_s[a:b]
                        inter_l = inter_b[a:b]
                        hit_m = (inter_l >= 0.25 * sl_sub[cand_s]) | (inter_l >= 1.0)
                        if not hit_m.any():
                            continue
                        hit_s = cand_s[hit_m]
                        hit_l = inter_l[hit_m]
                        sh_ids = o_sub[hit_s]
                        u_sh, inv_sh = np.unique(sh_ids, return_inverse=True)
                        w_sh = np.bincount(inv_sh, weights=hit_l, minlength=len(u_sh))
                        if len(u_sh) > max_bdry_per_poly:
                            top = np.argsort(-w_sh)[:max_bdry_per_poly]
                            u_sh, w_sh = u_sh[top], w_sh[top]
                        tot_cov = float(w_sh.sum())
                        bdry_all_cov[pi] = min(1.5, tot_cov / perims[pi])
                        n_bdry_sh[pi] = float(len(u_sh))
                        wn = w_sh / max(tot_cov, 1e-9)
                        resc_f = rescued is not None and is_rescue is not None and bool(is_rescue[pi])
                        for sid, wv, wl in zip(u_sh.tolist(), wn.tolist(), w_sh.tolist()):
                            bdry_p_list.append(pi)
                            bdry_s_list.append(int(sid))
                            bdry_w_list.append(float(wv))
                            bdry_m_list.append(int(resc_f and bool(rescued[sid])))
                            bdry_b_list.append(int(wl >= 0.12 * perims[pi] and float(sh_len[sid]) > 2.0 * wl))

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
                        inter_i = pair_measure(shapely.length, s_lines[qi_s], inners[qi_p])
                        for pi, a, b in zip(up_i.tolist(), sp_i.tolist(), ep_i.tolist()):
                            cand_s = qi_s[a:b]
                            inter_l = inter_i[a:b]
                            hit_m = inter_l >= 0.35
                            if not hit_m.any():
                                continue
                            hit_s = cand_s[hit_m]
                            hit_l = inter_l[hit_m]
                            sh_ids = o_sub[hit_s]
                            u_sh, inv_sh = np.unique(sh_ids, return_inverse=True)
                            w_sh = np.bincount(inv_sh, weights=hit_l, minlength=len(u_sh))
                            tot_in = float(w_sh.sum())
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

    # 3. Adjacency Graph (E_adj, 12D) & Upgraded Overlap Graph (E_ov, 20D = 12D sym + 8D anti)
    adj_ij_list: list[tuple[int, int]] = []
    adj_f_list: list[list[float]] = []
    ov_ij_list: list[tuple[int, int]] = []
    ov_f_list: list[list[float]] = []

    picked_ink_in = X63[:, _PICKED_INK_COL].astype(np.float64)

    if M >= 2:
        p_tree = shapely.STRtree(poly_arr)
        p_bufs = shapely.buffer(poly_arr, 0.85, quad_segs=2)
        ext_rings = shapely.get_exterior_ring(poly_arr)
        ext_ebufs = shapely.buffer(ext_rings, 0.85, quad_segs=2)
        pa_q, pb_q = p_tree.query(p_bufs, predicate="intersects")
        pair_m = pa_q < pb_q
        pa_u, pb_u = pa_q[pair_m], pb_q[pair_m]

        # Pre-collect pairwise overlap areas to compute exact Orphan-Parent remainder coverage (`rem_cov`)!
        ov_raw: list[tuple[int, int, float, float, float, float, float]] = []
        ov_partners: dict[int, list[int]] = {}
        inter_ab = pair_measure(shapely.area, poly_arr[pa_u], poly_arr[pb_u]).tolist()
        shared_ab = pair_measure(shapely.length, ext_rings[pa_u], ext_ebufs[pb_u]).tolist()
        for a, b, ia, sh_l in zip(pa_u.tolist(), pb_u.tolist(), inter_ab, shared_ab):
            ioa_a = ia / max(areas[a], 1e-9)
            ioa_b = ia / max(areas[b], 1e-9)
            max_ioa = max(ioa_a, ioa_b)
            ax_cos = abs(float(axes[a] @ axes[b]))

            if max_ioa >= 0.15:
                ov_raw.append((a, b, ia, ioa_a, ioa_b, sh_l, ax_cos))
                ov_partners.setdefault(a, []).append(b)
                ov_partners.setdefault(b, []).append(a)
            elif sh_l >= 0.75:
                for u_i, v_i in ((a, b), (b, a)):
                    sh_fu = min(1.5, sh_l / perims[u_i])
                    sh_fv = min(1.5, sh_l / perims[v_i])
                    ss_rat = float(np.clip(math.log((short_s[v_i] + 1.0) / (short_s[u_i] + 1.0)), -3.0, 3.0)) / 3.0
                    ls_rat = float(np.clip(math.log((long_s[v_i] + 1.0) / (long_s[u_i] + 1.0)), -3.0, 3.0)) / 3.0
                    ar_rat = float(np.clip(math.log((areas[v_i] + 1.0) / (areas[u_i] + 1.0)), -4.0, 4.0)) / 4.0
                    sh_ss_u = min(2.0, sh_l / max(short_s[u_i], 1e-4))
                    sh_ss_v = min(2.0, sh_l / max(short_s[v_i], 1e-4))
                    end_wm = min(sh_l, short_s[u_i]) / max(sh_l, short_s[u_i], 1e-6)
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

        # Build 20D overlap features with exact Orphan-Parent remainder coverage (`rem_cov_a`, `rem_cov_b`)
        for a, b, ia, ioa_a, ioa_b, sh_l, ax_cos in ov_raw:
            max_ioa = max(ioa_a, ioa_b)
            min_ioa = min(ioa_a, ioa_b)
            iou = ia / max(areas[a] + areas[b] - ia, 1e-9)
            ar_min = min(areas[a], areas[b]) / max(areas[a], areas[b], 1e-9)
            ss_min = min(short_s[a], short_s[b]) / max(short_s[a], short_s[b], 1e-9)
            sh_frac = sh_l / max(min(perims[a], perims[b]), 1e-6)
            is_cross = 1.0 if (ax_cos <= 0.35 and min_ioa >= 0.08 and sh_frac < 0.25) else 0.0
            is_nested = 1.0 if (max_ioa >= 0.78 and ar_min <= 0.72) else 0.0
            both_high_rf = 1.0 if (rf_arr[a] >= 0.80 and rf_arr[b] >= 0.80) else 0.0
            min_rf = min(rf_arr[a], rf_arr[b])

            # Orphan-Parent remainder coverage: if A is suppressed in favor of B, how much of A \ B is covered by other polygons?
            def _rem_cov(parent: int, child: int, ia_pc: float) -> float:
                rem_a = areas[parent] - ia_pc
                if rem_a <= 1.0:
                    return 1.0
                others = [k for k in ov_partners.get(parent, ()) if k != child and areas[k] < 1.15 * areas[parent]]
                if not others:
                    return 0.0
                rem_geom = polys[parent].difference(polys[child])
                if rem_geom.is_empty or rem_geom.area <= 1.0:
                    return 1.0
                cov_a = 0.0
                for v in shapely.area(shapely.intersection(rem_geom, poly_arr[others[:8]])).tolist():
                    cov_a += v
                return float(min(1.0, cov_a / max(float(rem_geom.area), 1e-6)))

            rc_a = _rem_cov(a, b, ia) if (ioa_b >= 0.55 and areas[a] > 1.15 * areas[b]) else 0.0
            rc_b = _rem_cov(b, a, ia) if (ioa_a >= 0.55 and areas[b] > 1.15 * areas[a]) else 0.0

            # 12 strictly symmetric features (invariant to a <-> b)
            f_sym = [
                iou,
                min_ioa,
                max_ioa,
                ar_min,
                ax_cos,
                ss_min,
                min(1.5, sh_frac),
                is_cross,
                is_nested,
                both_high_rf,
                min_rf,
                max(rc_a, rc_b),
            ]
            # 8 strictly antisymmetric features (negate every element under a <-> b!)
            f_anti = [
                ioa_a - ioa_b,
                float(np.clip(math.log((areas[a] + 1.0) / (areas[b] + 1.0)), -4.0, 4.0)) / 4.0,
                float(rf_arr[a] - rf_arr[b]),
                float(hf_arr[a] - hf_arr[b]),
                float(bdry_all_cov[a] - bdry_all_cov[b]),
                float(int(is_open_b[a]) - int(is_open_b[b])),
                float(np.clip(picked_ink_in[a] - picked_ink_in[b], -2.0, 2.0)) / 2.0,
                float(rc_a - rc_b),
            ]
            ov_ij_list.append((a, b))
            ov_f_list.append(f_sym + f_anti)

    # 4. Assemble 76D strictly D4-invariant polygon feature matrix (63D CAD + 13D exact extras)
    extra = np.zeros((M, POLY69_EXTRA_DIM), dtype=np.float32)
    extra[:, 0] = v_fan
    extra[:, 1] = x_diag
    extra[:, 2] = tap_arr
    extra[:, 3] = asym_arr
    extra[:, 4] = np.minimum(conc_arr, 8.0) / 8.0
    extra[:, 5] = bev_arr
    extra[:, 6] = is_open_b.astype(np.float32)
    extra[:, 7] = bdry_all_cov
    extra[:, 8] = np.log1p(n_bdry_sh) / 4.0
    extra[:, 9] = np.log1p(n_int_sh) / 4.0
    extra[:, 10] = int_cur_ratio
    extra[:, 11] = np.clip(4.0 * math.pi * areas / np.maximum(perims * perims, 1e-6), 0.0, 1.0)
    extra[:, 12] = math.log1p(M) / 7.0

    geo = np.concatenate([X63, extra], axis=1).astype(np.float32)
    geo = np.nan_to_num(geo, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "poly_geo": geo,
        "poly_roi_xy": roi_xy,
        "poly_center": (centers - np.array([[cx0, cy0]], dtype=np.float64)).astype(np.float32),
        "bdry_p": np.asarray(bdry_p_list, dtype=np.int64),
        "bdry_s": np.asarray(bdry_s_list, dtype=np.int64),
        "bdry_w": np.asarray(bdry_w_list, dtype=np.float32),
        "bdry_m": np.asarray(bdry_m_list, dtype=np.uint8),
        "bdry_b": np.asarray(bdry_b_list, dtype=np.uint8),
        "int_p": np.asarray(int_p_list, dtype=np.int64),
        "int_s": np.asarray(int_s_list, dtype=np.int64),
        "int_w": np.asarray(int_w_list, dtype=np.float32),
        "adj_ij": np.asarray(adj_ij_list, dtype=np.int64).reshape(-1, 2),
        "adj_feat": np.asarray(adj_f_list, dtype=np.float32).reshape(-1, POLY69_ADJ_DIM),
        "ov_ij": np.asarray(ov_ij_list, dtype=np.int64).reshape(-1, 2),
        "ov_feat": np.asarray(ov_f_list, dtype=np.float32).reshape(-1, POLY69_OV_DIM),
    }


def compress_poly69_geo_np(geo: np.ndarray) -> np.ndarray:
    """Safe monotonic compression for unbounded FEATURES_63 columns (keeps exact D4 & scale invariance)."""
    out = np.asarray(geo, dtype=np.float32).copy()
    if out.shape[0] == 0:
        return out
    for c in _LARGE_COLS_63:
        if c < out.shape[1]:
            v = out[:, c]
            out[:, c] = np.sign(v) * np.log1p(np.abs(v))
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)


# ---------------------------------------------------------------------------
# 2b. Real annotation / equipment symbols as hard negatives (v0.69.5, F369)
# ---------------------------------------------------------------------------


def background_symbol_faces(
    segs: PageSegments,
    fg: np.ndarray,
    length: np.ndarray,
    rng: np.random.Generator,
    *,
    max_round: int = 32,
    max_other: int = 32,
    per_template: int = 4,
) -> tuple[list[Polygon], list[np.ndarray]]:
    """Closed outlines drawn entirely by background strokes: note tags (circle, hexagon, diamond), grid bubbles, section
    marks, equipment boxes. Returns the polygons and the strokes of each one.

    Every page holds hundreds of them, yet the random background pockets almost never closed one (30 of 3,442 negatives on
    18 pages were round, 2 of 82,472 labelled objects are), so E191 read hexagon note tags as elbows on an unseen sheet.
    Two drawing styles are covered: one closed stroke, and a loop of 3-12 separate lines.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    off = segs.shape_offsets
    nseg = off[1:] - off[:-1]
    polys: list[Polygon] = []
    members: list[np.ndarray] = []

    ids = np.flatnonzero(~fg & (nseg >= 3) & (nseg <= 80) & (length >= 8.0) & (length <= 400.0))
    if len(ids):
        gap = segs.seg[off[ids], :2] - segs.seg[off[ids + 1] - 1, 2:]
        ids = ids[np.hypot(gap[:, 0], gap[:, 1]) <= 0.6]
        if len(ids) > 1500:
            ids = rng.choice(ids, size=1500, replace=False)
        for i in ids.tolist():
            polys.append(Polygon(segs.seg[off[i]:off[i + 1], :2]))
            members.append(np.array([i], dtype=np.int64))

    ln = np.flatnonzero(~fg & (nseg == 1) & (length >= 1.5) & (length <= 80.0))
    if len(ln) >= 3:
        e = segs.seg[off[ln]]
        key = np.round(np.r_[e[:, :2], e[:, 2:]] / 0.4).astype(np.int64)
        _, node = np.unique(key[:, 0] * 10_000_019 + key[:, 1], return_inverse=True)
        n_node, m = int(node.max()) + 1, len(ln)
        deg = np.bincount(node, minlength=n_node)
        n_cc, cc = connected_components(coo_matrix((np.ones(m), (node[:m], node[m:])), shape=(n_node, n_node)), directed=False)
        n_edge = np.bincount(cc[node[:m]], minlength=n_cc)
        ring = (np.bincount(cc, weights=deg != 2, minlength=n_cc) == 0) & (n_edge >= 3) & (n_edge <= 12)
        ring &= n_edge == np.bincount(cc, minlength=n_cc)
        gs = np.flatnonzero(ring)
        if len(gs) > 400:
            gs = rng.choice(gs, size=400, replace=False)
        order = np.argsort(cc[node[:m]], kind="stable")
        e_cc = cc[node[:m]][order]
        for g in gs.tolist():
            loc = order[np.searchsorted(e_cc, g):np.searchsorted(e_cc, g, side="right")]
            faces = list(shapely.polygonize(shapely.linestrings(e[loc].reshape(-1, 2, 2))).geoms)
            if len(faces) == 1:
                polys.append(faces[0])
                members.append(ln[loc])
    if not polys:
        return [], []

    arr = np.asarray(polys, dtype=object)
    area = shapely.area(arr)
    circ = 4.0 * math.pi * area / np.maximum(shapely.length(arr) ** 2, 1e-9)
    ok = shapely.is_valid(arr) & (area >= 6.0) & (area <= 6000.0) & (circ >= 0.12)
    left = {True: int(max_round), False: int(max_other)}
    seen: dict[tuple[int, int], int] = {}
    out_p: list[Polygon] = []
    out_m: list[np.ndarray] = []
    for i in rng.permutation(np.flatnonzero(ok)).tolist():
        is_round = bool(circ[i] >= 0.85)
        tpl = (int(round(math.log(area[i]) * 8.0)), int(round(circ[i] * 25.0)))
        if left[is_round] <= 0 or seen.get(tpl, 0) >= per_template:
            continue
        left[is_round] -= 1
        seen[tpl] = seen.get(tpl, 0) + 1
        out_p.append(polys[i])
        out_m.append(members[i])
    return out_p, out_m


# ---------------------------------------------------------------------------
# 3. Zero-Shortcut Page Cache Builder (<stem>.poly69.npz) with Hard-Negative is_open!
# ---------------------------------------------------------------------------


Y_UNLABELLED = -2   # face target: no label here, although labelled strokes draw it or a labelled object touches it


def _unlabelled_faces(
    polys: list[Polygon], y_cls: np.ndarray, labelled: list[Polygon], segs: PageSegments, y_fg: np.ndarray
) -> np.ndarray:
    """Background faces whose label may simply be missing -> bool mask.

    A face with no label of any name on it (targets and the names a run leaves out alike), but drawn at least 80 % by labelled
    strokes, or sharing at least 15 % of its outline with a labelled object. On the 201 pages most objects E191 "invented"
    were real fittings of this kind that the annotators had labelled elsewhere and skipped here; but four out of five such
    faces are rightly empty (grille frames, gaps), so they stay background and only their loss changes: see
    ``_unlabelled_weight``.
    """
    out = np.zeros(len(polys), dtype=bool)
    cand = np.flatnonzero(y_cls == 0)
    lab = np.asarray([g for g in labelled if g is not None and not g.is_empty], dtype=object)
    if not len(cand) or not len(lab):
        return out
    f = np.asarray([polys[i] for i in cand.tolist()], dtype=object)
    tree = shapely.STRtree(lab)
    i, j = tree.query(f, predicate="dwithin", distance=1.0)
    on = np.bincount(i, weights=shapely.area(shapely.intersection(f[i], lab[j])), minlength=len(f)) / np.maximum(shapely.area(f), 1e-9)
    ring = shapely.get_exterior_ring(f)
    near = shapely.buffer(shapely.get_exterior_ring(lab), 1.0, quad_segs=2)
    side = np.bincount(i, weights=shapely.length(shapely.intersection(ring[i], near[j])), minlength=len(f)) / np.maximum(shapely.length(ring), 1e-9)
    free = on < 0.15
    drawn = np.zeros(len(f))
    if free.any():
        drawn[free] = _outline_coverage(f[free].tolist(), segs, y_fg)
    out[cand[free & ((drawn >= 0.80) | (side >= 0.15))]] = True
    return out


def build_page_poly69_cache(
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
    max_polys: int = 1800,
    style: np.ndarray | None = None,
    miss_frac: float = 0.04,
    other_labels: list[Polygon] | None = None,
) -> dict[str, np.ndarray]:
    """Pre-build page-level 76D B-Rep proposals & exact GT targets ONCE per page (cached in ``*.poly69.npz``).

    Eliminates BOTH train/infer mismatches diagnosed on ``E190``:
      1. Extracts BOTH closed AND ``is_open = True`` hard negatives from architectural / pipe BG pockets
         (cures ``12/12`` ``is_open`` FP on negative pages like ``US P14``).
      2. Computes ``FEATURES_63`` with ``picked_eff = y_fg | bg_sel`` (so BG pockets have live-like
         ``stroke_cov_frac ~ 1.3`` instead of ``0.0``, preventing any shortcut!) and ``ref_x45 = fg_X45``
         (exact page duct scale normalization).
    """
    n_sh = len(label)
    y_fg = np.asarray(label, dtype=bool)
    cur = np.asarray(curved, dtype=bool)
    L = segs.shape_length().astype(np.float64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    # 1. Main FG closed + open-corridor proposals. Some GT strokes are hidden first (input augmentation, labels are
    #    untouched), so the page contains objects with a missed side exactly as Stage 1 leaves them at inference; the
    #    candidate edges then bring back the true outline (positive) and same-pen junk outlines (hard negatives).
    y_seen = y_fg.copy()
    if style is not None and miss_frac > 0:
        n_seg = segs.shape_offsets[1:] - segs.shape_offsets[:-1]
        can = np.flatnonzero(y_fg & (n_seg >= 1) & (n_seg <= 16) & (L >= 1.5))
        if len(can) >= 8:
            y_seen[rng.choice(can, size=max(1, int(round(miss_frac * len(can)))), replace=False)] = False
    fg_polys, fg_open, _, rescued, fg_resc = propose_with_candidate_edges_v69(
        segs,
        y_seen.astype(np.float64),
        cur,
        thr=0.50,
        style=style,
        edges=None,
        length=L,
        allow_open_corridors=True,
        use_promote_dash=False,
        use_f261=False,
        max_polys=2500,
    )
    polys: list[Polygon] = list(fg_polys)
    is_open: list[bool] = list(fg_open.tolist())
    n_fg = len(polys)

    # Reference page duct scale (X45 on real FG polygons only — exact match to inference page scale!)
    base_fg = [p for p, r in zip(fg_polys, fg_resc.tolist()) if not r]
    ref_x45 = hf.face_features(base_fg, segs, y_seen, cur) if base_fg else None

    # 2. Hard-negative architectural & parallel-pipe BG proposals (BOTH closed AND is_open=True!)
    bg_sel_mask = np.zeros(n_sh, dtype=bool)
    bg_idx = np.flatnonzero(~y_fg)
    if len(bg_idx) >= 16 and len(polys) < max_polys:
        off = segs.shape_offsets
        nseg = off[bg_idx + 1] - off[bg_idx]
        bg_ok = bg_idx[(nseg >= 1) & (nseg <= 16) & (L[bg_idx] >= 2.0) & (L[bg_idx] <= 400.0)]
        if len(bg_ok) >= 16:
            bm = 0.5 * (segs.seg[off[bg_ok], :2] + segs.seg[off[bg_ok], 2:])
            bg_sel_list: list[np.ndarray] = []
            # 2a. BG strokes near random FG objects (grilles, boxes, equipment touching ducts)
            fg_idx = np.flatnonzero(y_fg)
            if len(fg_idx):
                fg_ok = fg_idx[(off[fg_idx + 1] - off[fg_idx]) > 0]
                if len(fg_ok):
                    seeds = fg_ok[rng.choice(len(fg_ok), size=min(10, len(fg_ok)), replace=False)]
                    sm = 0.5 * (segs.seg[off[seeds], :2] + segs.seg[off[seeds], 2:])
                    d2 = ((bm[:, None, :] - sm[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
                    near = bg_ok[d2 <= 20.0 * 20.0]
                    if len(near) > 260:
                        near = near[rng.choice(len(near), size=260, replace=False)]
                    if len(near):
                        bg_sel_list.append(near)
            # 2b. 3 pure architectural / non-HVAC pipe pockets (rooms, doors, stairs, chilled-water parallel lines)
            for _ in range(3):
                anc = bm[int(rng.integers(0, len(bm)))]
                d2a = ((bm - anc[None, :]) ** 2).sum(axis=-1)
                pkt = bg_ok[d2a <= 60.0 * 60.0]
                if len(pkt) > 200:
                    pkt = pkt[rng.choice(len(pkt), size=200, replace=False)]
                if len(pkt):
                    bg_sel_list.append(pkt)
            if bg_sel_list:
                bg_sel = np.unique(np.concatenate(bg_sel_list))
                bg_sel_mask[bg_sel] = True
                bg_act = np.zeros(n_sh, dtype=np.float64)
                bg_act[bg_sel] = 1.0
                # Enable allow_open_corridors=True so Stage 2 trains on REAL is_open=True hard negatives!
                bg_polys, bg_open, _ = propose_closed_polygons_v69(
                    segs,
                    bg_act,
                    cur,
                    thr=0.50,
                    edges=None,
                    length=L,
                    allow_open_corridors=True,
                    use_promote_dash=False,
                    use_f261=False,
                    max_polys=min(220, max(48, max_polys - len(polys))),
                )
                for bp, bo in zip(bg_polys, bg_open.tolist()):
                    polys.append(bp)
                    is_open.append(bool(bo))

    # 2c. Real note tags, bubbles and equipment boxes of the page (their strokes count as falsely picked, like the pockets)
    sym_polys, sym_strokes = background_symbol_faces(segs, y_fg, L, rng)
    for sp, sm in zip(sym_polys, sym_strokes):
        polys.append(sp)
        is_open.append(False)
        bg_sel_mask[sm] = True

    # 3. Include missed GT closed polygons (tagged is_open=True so un-flanged corridors still have positives)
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

    resc_ids = {id(p) for p, r in zip(polys[:n_fg], fg_resc.tolist()) if r}
    polys, is_open_arr = _dedup_polygons(polys, is_open, iou_thr=0.90, min_area=MIN_FACE_AREA)
    if max_polys > 0 and len(polys) > max_polys:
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

    # Random order: every later cap (window, page mix) keeps the first rows, which must not always be the same objects
    order = rng.permutation(len(polys))
    polys = [polys[i] for i in order.tolist()]
    is_open_arr = is_open_arr[order]

    # Build 76D graph with picked_eff = y_seen | bg_sel_mask (ZERO stroke_cov_frac == 0 shortcut!)
    picked_eff = y_seen | bg_sel_mask
    graph = build_poly_brep_graph_v69(
        polys,
        is_open_arr,
        segs,
        picked_eff,
        cur,
        center_xy=None,
        n_shapes=n_sh,
        ref_x45=ref_x45,
        rescued=rescued,
        is_rescue=np.array([id(p) in resc_ids for p in polys], dtype=bool),
    )
    tgts = match_proposals_to_gt(polys, gt_polys, gt_cls_arr, graph["ov_ij"])
    unl = _unlabelled_faces(polys, tgts["y_cls"], [g for g in gt_polys if g is not None] + list(other_labels or []), segs, y_fg)
    tgts["y_cls"][unl] = Y_UNLABELLED
    return {
        "poly_geo": graph["poly_geo"],
        "poly_roi_world": graph["poly_roi_xy"],
        "poly_center_world": graph["poly_center"],
        "bdry_p": graph["bdry_p"].astype(np.int32),
        "bdry_s": graph["bdry_s"].astype(np.int32),
        "bdry_w": graph["bdry_w"],
        "bdry_m": graph["bdry_m"],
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
        "sym_v": np.array([1], dtype=np.int8),   # annotation-symbol negatives present (v0.69.5)
        "page_wh": np.array([float(width), float(height)], dtype=np.float32),
    }


def load_or_build_poly69_cache(
    npz_path: str | Path,
    gt_path: str | Path | None,
    cache_dir: str | Path | None,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    max_polys: int = 1800,
) -> dict[str, np.ndarray] | None:
    """Atomic disk-cached wrapper around ``build_page_poly69_cache`` (``<stem>.poly69.npz``)."""
    from .relabel import page_segments_of

    if gt_path is None or not Path(gt_path).is_file():
        return None
    p_npz = Path(npz_path)
    stem = p_npz.stem
    c_file = (Path(cache_dir) / f"{stem}.{POLY69_CACHE_TAG}.npz") if cache_dir else None
    if c_file is not None and c_file.is_file():
        try:
            with np.load(c_file, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
                # Caches written before the candidate edges / annotation symbols are rebuilt
                if d.get("poly_geo") is not None and "sym_v" in d and (len(d["poly_geo"]) == 0 or d["poly_geo"].shape[1] == POLY69_GEO_DIM):
                    return d
        except (EOFError, OSError, ValueError, zipfile.BadZipFile, zlib.error):
            try:
                c_file.unlink()
            except OSError:
                pass

    with np.load(p_npz, allow_pickle=True) as z:
        segs = page_segments_of(z)
        label = z["label"].astype(bool)
        curved = z["op_counts"][:, 1] > 0 if "op_counts" in z.files else np.zeros(len(label), dtype=bool)
        style = stroke_style_ids({k: z[k] for k in ("width", "stroke_rgb") if k in z.files}, len(label))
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
    other = []   # labelled objects this run does not train on: known background, never "maybe missing"
    for o in json.loads(Path(gt_path).read_text(encoding="utf-8")):
        v = o.get("vertices") or []
        if len(v) >= 3 and map_gt_poly_name(o.get("shape_name") or "", obj_class_names)[0] <= 0:
            q = Polygon(np.asarray(v, dtype=np.float64).reshape(-1, 2)).buffer(0)
            if not q.is_empty:
                other.append(q)
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(stem)) & 0x7FFFFFFF
    out = build_page_poly69_cache(
        segs,
        label,
        curved,
        gt["gt_poly_xy"],
        gt["gt_poly_off"],
        gt["gt_poly_cls"],
        width=w,
        height=h,
        seed=seed,
        max_polys=max_polys,
        style=style,
        other_labels=other,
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


# ---------------------------------------------------------------------------
# 4. Two-Phase Neural Decoder (Phase 2A Overlap NMS -> Phase 2B Clean-Graph Refinement)
# ---------------------------------------------------------------------------


def labels_nest(label_sets: list[list[Polygon | None]], ioa: float = 0.82, share: float = 0.005) -> bool:
    """Do the labelled objects of a dataset sit inside one another often enough (``share``) to count as normal?"""
    n = nested = 0
    for gs in label_sets:
        g = np.asarray([q for q in gs if q is not None and q.area > 0], dtype=object)
        n += len(g)
        if len(g) < 2:
            continue
        i, j = shapely.STRtree(g).query(g, predicate="intersects")
        a = shapely.area(g)
        m = (i != j) & (a[i] <= a[j])
        i, j = i[m], j[m]
        inside = np.zeros(len(g), dtype=bool)
        inside[i[shapely.area(shapely.intersection(g[i], g[j])) >= ioa * a[i]]] = True
        nested += int(inside.sum())
    return n > 0 and nested >= share * n


def _should_keep_both_v69(
    p_kb: float,
    p_a: float,
    p_b: float,
    *,
    keep_both_thr: float = 0.45,
    max_ioa: float | None = None,
    open_vs_closed: bool = False,
    nest_guard: bool = True,
) -> bool:
    """Resolve whether an overlapping pair may BOTH survive (true 3D crossing) vs must pick 1 winner.

    Across all 80,764 GT objects on 201 pages, 99.95% NEVER nest with ``max_ioa >= 0.82`` inside another
    object, and an ``is_open`` fallback should never remain plastered on top of an already-closed planar face.

    That is a fact about those labels, not about drawings: ``nest_guard=False`` (set from the labels of the training pages, see
    ``labels_nest``) leaves the choice to the overlap head, for object sets where one object does sit inside another.
    """
    if max_ioa is not None and nest_guard:
        if max_ioa >= 0.82:
            return False
        if open_vs_closed and max_ioa >= 0.40:
            return False
    return p_kb >= float(keep_both_thr) and p_kb >= max(p_a, p_b)


def decode_v69_stage2a_keep(
    fg_probs_1: np.ndarray,
    iou_pred: np.ndarray,
    ov_ij: np.ndarray | None,
    ov_probs: np.ndarray | None,
    *,
    ov_feat: np.ndarray | None = None,
    is_open: np.ndarray | None = None,
    pre_fg_thr: float = 0.28,
    pre_iou_min: float = 0.25,
    keep_both_thr: float = 0.45,
    nest_guard: bool = True,
) -> np.ndarray:
    """Phase-2A survival & antisymmetric overlap NMS returning sorted surviving polygon indices for Phase 2B."""
    M = len(fg_probs_1)
    if M == 0:
        return np.zeros(0, dtype=np.int64)
    fp = np.asarray(fg_probs_1, dtype=np.float64).reshape(-1)
    ip = np.asarray(iou_pred, dtype=np.float64).reshape(-1)
    alive = (fp >= float(pre_fg_thr)) & (ip >= float(pre_iou_min))
    rank = fp * (0.40 + 0.60 * np.clip(ip, 0.0, 1.0))

    if ov_ij is not None and len(ov_ij) and ov_probs is not None and len(ov_probs) == len(ov_ij):
        ov_p = np.asarray(ov_probs, dtype=np.float64)
        ov_f = np.asarray(ov_feat, dtype=np.float64) if (ov_feat is not None and len(ov_feat) == len(ov_ij)) else None
        is_op = np.asarray(is_open, dtype=bool) if (is_open is not None and len(is_open) == M) else None
        pair_rank = np.maximum(rank[ov_ij[:, 0]], rank[ov_ij[:, 1]])
        for e in np.argsort(-pair_rank).tolist():
            a, b = int(ov_ij[e, 0]), int(ov_ij[e, 1])
            if not (alive[a] and alive[b]):
                continue
            p_kb, p_a, p_b = float(ov_p[e, 0]), float(ov_p[e, 1]), float(ov_p[e, 2])
            mioa = float(ov_f[e, 2]) if (ov_f is not None and ov_f.shape[1] > 2) else None
            ovc = bool(is_op[a] != is_op[b]) if is_op is not None else False
            if _should_keep_both_v69(p_kb, p_a, p_b, keep_both_thr=keep_both_thr, max_ioa=mioa, open_vs_closed=ovc, nest_guard=nest_guard):
                continue
            if abs(p_a - p_b) >= 0.05:
                loser = b if p_a > p_b else a
            else:
                loser = b if rank[a] >= rank[b] else a
            alive[loser] = False

    return np.flatnonzero(alive).astype(np.int64)


def _outline_near(polys: np.ndarray, lines: shapely.STRtree, tol: float) -> np.ndarray:
    """Share of each outline (sampled about every point) within ``tol`` of the geometries in ``lines``."""
    rings = shapely.get_exterior_ring(polys)
    length = shapely.length(rings)
    n = np.maximum(8, np.ceil(length)).astype(np.int64)
    who = np.repeat(np.arange(len(rings)), n)
    at = (np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[who]
    near = np.zeros(len(who))
    near[lines.query(shapely.line_interpolate_point(rings[who], at * length[who]), predicate="dwithin", distance=tol)[0]] = 1.0
    return np.bincount(who, near, minlength=len(rings)) / n


def covered_faces(
    polys: list[Polygon],
    kept: np.ndarray,
    segs: PageSegments,
    picked: np.ndarray,
    *,
    min_cover: float = 0.50,
    min_own: float = 0.50,
    min_drawn: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """``(faces, covers)``: refused faces that lie over a kept object yet are drawn by strokes no kept object uses, and the objects
    they lie over.

    Two ducts of different levels are drawn on top of each other. The labels hold almost no object inside another one (97 of
    86,472), so the network calls the smaller one background as soon as the other is there (F383).
    """
    none = np.zeros(0, dtype=np.int64)
    kept = np.asarray(kept, dtype=np.int64)
    if not len(kept):
        return none, none
    arr = np.asarray(polys, dtype=object)
    area = shapely.area(arr)
    refused = np.ones(len(arr), dtype=bool)
    refused[kept] = False
    cand = np.flatnonzero(refused & (area >= 8.0))
    if not len(cand):
        return none, none
    i, j = shapely.STRtree(arr[kept]).query(arr[cand], predicate="intersects")
    share = shapely.area(shapely.intersection(arr[cand[i]], arr[kept[j]])) / area[cand[i]]
    top = np.zeros(len(cand))
    np.maximum.at(top, i, share)
    ok = top >= float(min_cover)
    if ok.any():
        w = np.flatnonzero(ok)
        ok[w] = _outline_near(arr[cand[w]], shapely.STRtree(shapely.boundary(arr[kept])), 1.2) <= 1.0 - float(min_own)
    if ok.any():
        w = np.flatnonzero(ok)
        drawn = shapely.linestrings(segs.seg[np.asarray(picked, dtype=bool)[segs.owner]].reshape(-1, 2, 2))
        ok[w] = _outline_near(arr[cand[w]], shapely.STRtree(drawn), 0.6) >= float(min_drawn)
    if not ok.any():
        return none, none
    return cand[ok], np.unique(kept[j[ok[i] & (share >= 0.30)]])


def subset_poly_graph(graph: dict[str, np.ndarray], nodes: np.ndarray) -> dict[str, np.ndarray]:
    """The graph of ``build_poly_brep_graph_v69`` with only these faces, in this order."""
    at = np.full(len(graph["poly_geo"]), -1, dtype=np.int64)
    at[nodes] = np.arange(len(nodes))
    out = {k: graph[k][nodes] for k in ("poly_geo", "poly_roi_xy", "poly_center")}
    for key, others in (("bdry_p", ("bdry_s", "bdry_w", "bdry_m", "bdry_b")), ("int_p", ("int_s", "int_w"))):
        m = at[graph[key]] >= 0
        out[key] = at[graph[key][m]]
        out.update({k: graph[k][m] for k in others})
    for key, feat in (("adj_ij", "adj_feat"), ("ov_ij", "ov_feat")):
        m = (at[graph[key]] >= 0).all(axis=1)
        out[key] = at[graph[key][m]].reshape(-1, 2)
        out[feat] = graph[feat][m]
    return out


def decode_v69_objects(
    polys: list[Polygon],
    cls_probs: np.ndarray,
    fg_probs: np.ndarray | None,
    iou_pred: np.ndarray,
    ov_ij: np.ndarray | None,
    ov_probs: np.ndarray | None,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    ov_feat: np.ndarray | None = None,
    bdry_p: np.ndarray | None = None,
    bdry_s: np.ndarray | None = None,
    bdry_w: np.ndarray | None = None,
    prob: np.ndarray | None = None,
    bdry_prob_thr: float = 0.25,
    fg_thr: float = 0.45,
    keep_both_thr: float = 0.45,
    iou_min: float = 0.30,
    is_open: np.ndarray | None = None,
    pre_kept_idx: np.ndarray | None = None,
    bdry_m: np.ndarray | None = None,
    bdry_b: np.ndarray | None = None,
    nest_guard: bool = True,
    over_idx: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Decode ``PolyBRepHeadV69`` two-phase neural outputs directly into closed, overlap-resolved CAD objects.

    Uses the dedicated calibrated binary objectness ``fg_probs`` blended with ``1 - p_other`` (when
    available), applies overlap NMS (or respects ``pre_kept_idx`` from Phase 2A when already NMS-resolved),
    and attaches clean multi-membership foreground boundary strokes & shared-flange strokes. Each object also names
    how its sides are drawn: ``shared_strokes`` (used by several objects), ``borrowed_strokes`` (a short stretch of a
    much longer stroke) and ``rescued_strokes`` (strokes Stage 1 missed that closed the outline). ``over_idx``: faces already
    judged without the objects they lie over (``covered_faces``); an overlap with them removes nothing.
    """
    M = len(polys)
    if M == 0 or cls_probs is None or len(cls_probs) == 0:
        return []
    cp = np.asarray(cls_probs, dtype=np.float64)
    ip = np.asarray(iou_pred, dtype=np.float64).reshape(-1)
    K = int(cp.shape[1])
    names = [str(x) for x in obj_class_names] if (obj_class_names and len(obj_class_names) >= K) else (["other"] + [f"obj_{k}" for k in range(1, K)])

    p_other_cls = np.clip(cp[:, 0], 0.0, 1.0)
    if fg_probs is not None and len(fg_probs) == M:
        p_fg_bin = np.clip(np.asarray(fg_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
        # Calibrated geometric mean / blend of dedicated binary objectness + multi-class non-other prob
        p_fg = 0.60 * p_fg_bin + 0.40 * (1.0 - p_other_cls)
        p_other = 1.0 - p_fg
    else:
        p_other = p_other_cls
        p_fg = 1.0 - p_other

    fg_sub = cp[:, 1:]
    fg_ord = np.argsort(-fg_sub, axis=1)
    best_cls = 1 + fg_ord[:, 0]
    best_p = fg_sub[np.arange(M), fg_ord[:, 0]]
    top2_cls = (1 + fg_ord[:, 1]) if fg_sub.shape[1] >= 2 else np.zeros(M, dtype=np.int64)
    top2_p = fg_sub[np.arange(M), fg_ord[:, 1]] if fg_sub.shape[1] >= 2 else np.zeros(M, dtype=np.float64)

    alive = (p_fg >= float(fg_thr)) & (ip >= float(iou_min))
    if pre_kept_idx is not None:
        m_pre = np.zeros(M, dtype=bool)
        m_pre[np.asarray(pre_kept_idx, dtype=np.int64)] = True
        alive &= m_pre
    rank = p_fg * (0.40 + 0.60 * np.clip(ip, 0.0, 1.0))

    if ov_ij is not None and len(ov_ij) and ov_probs is not None and len(ov_probs) == len(ov_ij):
        ov_p = np.asarray(ov_probs, dtype=np.float64)
        ov_f = np.asarray(ov_feat, dtype=np.float64) if (ov_feat is not None and len(ov_feat) == len(ov_ij)) else None
        is_op = np.asarray(is_open, dtype=bool) if (is_open is not None and len(is_open) == M) else None
        pair_rank = np.maximum(rank[ov_ij[:, 0]], rank[ov_ij[:, 1]])
        over = np.zeros(M, dtype=bool)
        if over_idx is not None:
            over[np.asarray(over_idx, dtype=np.int64)] = True
        for e in np.argsort(-pair_rank).tolist():
            a, b = int(ov_ij[e, 0]), int(ov_ij[e, 1])
            if not (alive[a] and alive[b]) or over[a] or over[b]:
                continue
            p_kb, p_a, p_b = float(ov_p[e, 0]), float(ov_p[e, 1]), float(ov_p[e, 2])
            if ov_f is not None and ov_f.shape[1] > 2:
                mioa = float(ov_f[e, 2])
            else:
                ia_ab = float(polys[a].intersection(polys[b]).area)
                mioa = ia_ab / max(min(float(polys[a].area), float(polys[b].area)), 1e-6)
            ovc = bool(is_op[a] != is_op[b]) if is_op is not None else False
            if _should_keep_both_v69(p_kb, p_a, p_b, keep_both_thr=keep_both_thr, max_ioa=mioa, open_vs_closed=ovc, nest_guard=nest_guard):
                continue
            if abs(p_a - p_b) >= 0.05:
                loser = b if p_a > p_b else a
            else:
                loser = b if rank[a] >= rank[b] else a
            alive[loser] = False

    kept_idx = np.flatnonzero(alive)
    if not len(kept_idx):
        return []

    poly_strokes: dict[int, list[int]] = {}
    stroke_obj_cnt: dict[int, int] = {}
    resc_s: dict[int, list[int]] = {}
    borr_s: dict[int, list[int]] = {}
    if bdry_p is not None and bdry_s is not None and len(bdry_p):
        kept_set = set(kept_idx.tolist())
        p_ref = np.asarray(prob, dtype=np.float32) if prob is not None else None
        bw_arr = np.asarray(bdry_w, dtype=np.float32) if (bdry_w is not None and len(bdry_w) == len(bdry_p)) else None
        bp_l = np.asarray(bdry_p, np.int64).tolist()
        bs_l = np.asarray(bdry_s, np.int64).tolist()
        for idx_e, (pm, si) in enumerate(zip(bp_l, bs_l)):
            if pm not in kept_set:
                continue
            is_m = bdry_m is not None and bool(bdry_m[idx_e])
            if not is_m and p_ref is not None and (si < 0 or si >= len(p_ref) or float(p_ref[si]) < float(bdry_prob_thr)):
                continue
            if bw_arr is not None and float(bw_arr[idx_e]) < 0.03:
                continue
            if is_m:
                resc_s.setdefault(pm, []).append(si)
            if bdry_b is not None and bool(bdry_b[idx_e]):
                borr_s.setdefault(pm, []).append(si)
            poly_strokes.setdefault(pm, []).append(si)
            stroke_obj_cnt[si] = stroke_obj_cnt.get(si, 0) + 1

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
            "borrowed_strokes": borr_s.get(m, []),
            "rescued_strokes": resc_s.get(m, []),
            "source": "openstroke69_poly",
        })
    return out


__all__ = [
    "POLY69_PROP_THR",
    "POLY69_CACHE_TAG",
    "POLY69_CAD63_DIM",
    "POLY69_EXTRA_DIM",
    "POLY69_GEO_DIM",
    "POLY69_ADJ_DIM",
    "POLY69_OV_SYM_DIM",
    "POLY69_OV_ANTI_DIM",
    "POLY69_OV_DIM",
    "POLY69_CLEAN_TOPO_DIM",
    "POLY69_SCALE_LOG_COLS",
    "compress_poly69_geo_np",
    "propose_closed_polygons_v69",
    "propose_with_candidate_edges_v69",
    "background_symbol_faces",
    "labels_nest",
    "rescue_candidate_strokes",
    "stroke_style_ids",
    "build_poly_brep_graph_v69",
    "build_page_poly69_cache",
    "load_or_build_poly69_cache",
    "decode_v69_stage2a_keep",
    "covered_faces",
    "subset_poly_graph",
    "decode_v69_objects",
    "apply_hvac_suffixes_v68",
    "eval_poly_v68_counts",
    "load_gt_polygons",
    "map_gt_poly_name",
    "csr_to_polygons",
    "match_proposals_to_gt",
]
