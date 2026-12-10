"""Universal CAD triangulated thin-ribbon canonicalization (F270).

AutoCAD / Foxit PDF exporters frequently tessellate wide 1D polylines (``PLINE`` with Global Width
~0.15-2.5 pt, e.g. main pipes in FIRE / PLUMBING / Electrical or CAD border lines) into ``type='fs'``
(``type_code == 2``, ``width == 0.0``) pairs of overlapping narrow triangles sharing their diagonal
(6 line segments per polyline segment; occasionally 5 segments when a 0-length endcap is omitted).

Left uncanonicalized, that single PDF-exporter artifact causes four compounding defects on any CAD
discipline:
  1. Perimeter length is inflated ~4x (2 outer rails + 2 shared diagonals), distorting token features.
  2. Arc-length point sampling (``shape_points``) retraces each segment back-and-forth 4 times,
     injecting 180-degree hairpin reversals that fool ``BidirectionalPathEncoder`` (``PathConv1D``)
     into classifying straight wide polylines as zigzags/hatches.
  3. ``type_fs=1, has_fill=1, log_width=0`` moves the polyline into a disjoint feature subspace
     (+12 sigma shift) whenever Train lacks AutoCAD-triangulated projects of the same discipline.
  4. Raw triangle-loop endpoints break exact centerline endpoint matching in the link graph.

``canonicalize_triangulated_ribbons(raw)`` detects these exact triangle-pair thin ribbons
(purely from geometry — 0 discipline or layer assumptions) and replaces ONLY their model-input
representation (``segments``, ``shape_offsets``, ``type_code``, ``width``, ``stroke_rgb``,
``fill_rgb``, ``op_counts``, ``close_path``, ``length``) with the reconstructed 1D centerline
and true ribbon stroke width ``med_w``. Genuine 2D filled regions, HVAC ducts, hatches, curved
arcs, and small symbols (``diag < 6 pt`` or ``med_w > 2.5 pt``) are untouched.

Idempotent: calling it on an already-canonicalized dict converts 0 shapes in O(1) with zero copy.
"""

from __future__ import annotations

import contextlib
import os

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# F279 (2026-12-01): the canonicalizer is a per-model setting, not a global truth.
# It rewrites model input (geometry, type, width), so a model must see at inference exactly what it saw in training.
# E163 (HVAC, trained with it) turned triangulated parking-stripe ribbons into 1.08 pt closed strokes and called 78 % of
# them ducts on an unseen basement plan; with it off the same checkpoint picked 0 %. New runs default to OFF
# (lossless input; the representation invariance is taught by the ``ribbon_aug`` augmentation instead).
# ``OPENSTROKE_RIBBON_CANON`` = 1 / 0 sets the process default (child processes inherit it); ``enabled(flag)`` scopes it.
# ---------------------------------------------------------------------------------------------------------------
_ENV = "OPENSTROKE_RIBBON_CANON"


def is_enabled() -> bool:
    """Current process setting (default ON for backward compatibility of tools that never set it)."""
    return os.environ.get(_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def set_enabled(flag: bool) -> None:
    """Set the process-wide setting; inherited by worker processes started afterwards."""
    os.environ[_ENV] = "1" if flag else "0"


@contextlib.contextmanager
def enabled(flag: bool):
    """Scope the setting (e.g. one predictor among several in the same process)."""
    old = os.environ.get(_ENV)
    set_enabled(flag)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = old


def cache_tag() -> str:
    """Suffix for feature / graph cache names: pages built with the canonicalizer off never collide with canonical ones."""
    return "" if is_enabled() else "r0"


def resolve(config: dict | None) -> bool:
    """Setting a checkpoint was trained with: ``config["ribbon_canon"]`` when recorded (runs from F279 on), otherwise the
    legacy rule: OpenStroke49 checkpoints (E160 / E161 / E162 / E163) were all trained after F270 with it ON; earlier
    architectures (E155 and before) were trained without it."""
    cfg = config or {}
    if "ribbon_canon" in cfg and cfg["ribbon_canon"] is not None:
        return bool(cfg["ribbon_canon"])
    # F279: OpenStroke51-Poly+ (including OpenStroke58-Line) default to lossless input (ribbon_canon=False) + ribbon_aug.
    if any(bool(cfg.get(k)) for k in ("exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62")):
        return False
    return str(cfg.get("arch", "")) == "openstroke49" or any(
        bool(cfg.get(k)) for k in ("poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate"))

#: Maximum ribbon width (pt) to collapse back into a 1D stroked polyline.
#: Wide enough for all AutoCAD wide polylines (0.15-2.5 pt) while strictly below 2D HVAC ducts / walls.
MAX_RIBBON_WIDTH_PT = 2.5
MIN_RIBBON_WIDTH_PT = 0.02
MIN_RIBBON_DIAG_PT = 6.0
MIN_RIBBON_ASPECT = 4.0
CLOSED_LOOP_TOL_PT = 0.05


def _extract_ribbon_centerline(ss: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """If ``ss`` (M, 4) float64 is a sequence of AutoCAD triangle-pair thin ribbon quads,
    return ``(centerline_segs (Q, 4) float64, centerline_len, median_ribbon_width)``, else ``None``."""
    n = len(ss)
    if n < 5:
        return None

    # Fast path: exact multiple of 6 segments -> check closed 3-segment triangles vectorized first
    loops: list[tuple[np.ndarray, float]] | None = None
    if n % 6 == 0:
        T = n // 3
        tri = ss.reshape(T, 3, 4)
        d01 = np.hypot(tri[:, 0, 2] - tri[:, 1, 0], tri[:, 0, 3] - tri[:, 1, 1])
        d12 = np.hypot(tri[:, 1, 2] - tri[:, 2, 0], tri[:, 1, 3] - tri[:, 2, 1])
        d20 = np.hypot(tri[:, 2, 2] - tri[:, 0, 0], tri[:, 2, 3] - tri[:, 0, 1])
        if max(float(d01.max()), float(d12.max()), float(d20.max())) <= CLOSED_LOOP_TOL_PT:
            tL = np.hypot(tri[:, :, 2] - tri[:, :, 0], tri[:, :, 3] - tri[:, :, 1])
            order = np.argsort(tL, axis=1)
            s_min = tL[np.arange(T), order[:, 0]]
            med_w = float(np.median(s_min))
            if med_w <= MIN_RIBBON_WIDTH_PT or med_w > MAX_RIBBON_WIDTH_PT:
                return None
            if float(np.mean(s_min <= MAX_RIBBON_WIDTH_PT + 0.5)) < 0.85:
                return None
            pts_all = ss.reshape(-1, 2)
            diag = float(np.hypot(pts_all[:, 0].max() - pts_all[:, 0].min(), pts_all[:, 1].max() - pts_all[:, 1].min()))
            if diag < MIN_RIBBON_DIAG_PT or diag < MIN_RIBBON_ASPECT * med_w:
                return None
            short_seg = tri[np.arange(T), order[:, 0]]
            mids = 0.5 * (short_seg[:, :2] + short_seg[:, 2:4])
            c_segs = np.hstack([mids[0::2], mids[1::2]])
            c_lens = np.hypot(c_segs[:, 2] - c_segs[:, 0], c_segs[:, 3] - c_segs[:, 1])
            keep_c = c_lens > 1e-4
            if not keep_c.any():
                return None
            c_segs = c_segs[keep_c]
            c_len = float(c_lens[keep_c].sum())
            ratio = float(tL.sum()) / max(c_len, 1e-6)
            if ratio < 2.2 or ratio > 6.5:
                return None
            return c_segs, c_len, med_w

    # General path: walk closed 2- or 3-segment subpaths (handles degenerate 0-length endcaps dropped by ETL, e.g. nseg=17)
    loops = []
    i = 0
    while i < n:
        p_start = ss[i, :2]
        # Try 3-segment closed triangle first (most common)
        if i + 2 < n:
            g01 = float(np.hypot(ss[i, 2] - ss[i + 1, 0], ss[i, 3] - ss[i + 1, 1]))
            g12 = float(np.hypot(ss[i + 1, 2] - ss[i + 2, 0], ss[i + 1, 3] - ss[i + 2, 1]))
            g20 = float(np.hypot(ss[i + 2, 2] - p_start[0], ss[i + 2, 3] - p_start[1]))
            if max(g01, g12, g20) <= CLOSED_LOOP_TOL_PT:
                sub = ss[i:i + 3]
                el = np.hypot(sub[:, 2] - sub[:, 0], sub[:, 3] - sub[:, 1])
                j_min = int(np.argmin(el))
                mid = 0.5 * (sub[j_min, :2] + sub[j_min, 2:4])
                loops.append((mid, float(el[j_min])))
                i += 3
                continue
        # Try 2-segment collapsed triangle (A -> B, B -> A; dropped 0-length endcap)
        if i + 1 < n:
            g01 = float(np.hypot(ss[i, 2] - ss[i + 1, 0], ss[i, 3] - ss[i + 1, 1]))
            g10 = float(np.hypot(ss[i + 1, 2] - p_start[0], ss[i + 1, 3] - p_start[1]))
            if max(g01, g10) <= CLOSED_LOOP_TOL_PT:
                # Pick the endpoint farther from the previous loop's midpoint (or the far end of the pair)
                pa, pb = ss[i, :2], ss[i, 2:4]
                if loops:
                    prev = loops[-1][0]
                    mid = pb if np.hypot(*(pb - prev)) >= np.hypot(*(pa - prev)) else pa
                else:
                    mid = pb
                loops.append((mid, 0.0))
                i += 2
                continue
        return None

    T = len(loops)
    if T < 2 or T % 2 != 0:
        return None
    ws = np.array([w for _, w in loops], dtype=np.float64)
    pos_ws = ws[ws > 1e-4]
    if not len(pos_ws):
        return None
    med_w = float(np.median(pos_ws))
    if med_w <= MIN_RIBBON_WIDTH_PT or med_w > MAX_RIBBON_WIDTH_PT:
        return None
    if float(np.mean(ws <= MAX_RIBBON_WIDTH_PT + 0.5)) < 0.85:
        return None
    pts_all = ss.reshape(-1, 2)
    diag = float(np.hypot(pts_all[:, 0].max() - pts_all[:, 0].min(), pts_all[:, 1].max() - pts_all[:, 1].min()))
    if diag < MIN_RIBBON_DIAG_PT or diag < MIN_RIBBON_ASPECT * med_w:
        return None

    mids = np.stack([m for m, _ in loops], axis=0)
    c_segs = np.hstack([mids[0::2], mids[1::2]])
    c_lens = np.hypot(c_segs[:, 2] - c_segs[:, 0], c_segs[:, 3] - c_segs[:, 1])
    keep_c = c_lens > 1e-4
    if not keep_c.any():
        return None
    c_segs = c_segs[keep_c]
    c_len = float(c_lens[keep_c].sum())
    raw_len = float(np.hypot(ss[:, 2] - ss[:, 0], ss[:, 3] - ss[:, 1]).sum())
    ratio = raw_len / max(c_len, 1e-6)
    if ratio < 2.2 or ratio > 6.5:
        return None
    return c_segs, c_len, med_w


def canonicalize_triangulated_ribbons(raw) -> tuple[dict | object, int]:
    """Return ``(canon_raw, n_converted)`` with AutoCAD triangulated ``type_code == 2`` thin ribbons
    collapsed into clean 1D stroked polylines (``type_code = 0, width = med_w, has_fill = 0``).

    Returns ``(raw, 0)`` directly (zero copy) if no shapes qualify or required fields are absent.
    """
    if not is_enabled():
        return raw, 0
    keys = raw.files if hasattr(raw, "files") else raw
    if "type_code" not in keys or "segments" not in keys or "shape_offsets" not in keys:
        return raw, 0

    tc = np.asarray(raw["type_code"])
    off = np.asarray(raw["shape_offsets"], dtype=np.int64)
    n = len(tc)
    if n == 0 or len(off) != n + 1:
        return raw, 0
    nseg = np.diff(off)

    # Vectorized prefilter: only inspect type_code == 2, nseg >= 5, zero Bézier curves, diag >= 6pt
    cand = (tc == 2) & (nseg >= 5)
    if "op_counts" in keys:
        ops_in = np.asarray(raw["op_counts"])
        if ops_in.ndim == 2 and ops_in.shape[1] >= 2:
            cand &= ops_in[:, 1] == 0
    if "bbox" in keys:
        bb_in = np.asarray(raw["bbox"], dtype=np.float64)
        diag_in = np.hypot(bb_in[:, 2] - bb_in[:, 0], bb_in[:, 3] - bb_in[:, 1])
        cand &= np.isfinite(diag_in) & (diag_in >= MIN_RIBBON_DIAG_PT)

    cand_ids = np.flatnonzero(cand)
    if not len(cand_ids):
        return raw, 0

    seg = np.asarray(raw["segments"], dtype=np.float64)
    conversions: dict[int, tuple[np.ndarray, float, float]] = {}
    for k in cand_ids.tolist():
        res = _extract_ribbon_centerline(seg[int(off[k]):int(off[k + 1])])
        if res is not None:
            conversions[k] = res

    if not conversions:
        return raw, 0

    # Materialize a clean mutable dict copying only modified arrays (shallow copy for untouched arrays)
    out = {k: raw[k] for k in keys}
    tc_new = np.asarray(raw["type_code"]).copy()
    width_new = np.asarray(raw["width"], dtype=np.float32).copy() if "width" in keys else None
    srgb_new = np.asarray(raw["stroke_rgb"], dtype=np.float32).copy() if "stroke_rgb" in keys else None
    frgb_new = np.asarray(raw["fill_rgb"], dtype=np.float32).copy() if "fill_rgb" in keys else None
    ops_new = np.asarray(raw["op_counts"]).copy() if "op_counts" in keys else None
    cp_new = np.asarray(raw["close_path"]).copy() if "close_path" in keys else None
    len_new = np.asarray(raw["length"], dtype=np.float32).copy() if "length" in keys else None

    # Rebuild segments & shape_offsets cleanly using slice chunks (avoids per-shape Python append on 300k shapes!)
    conv_sorted = sorted(conversions.keys())
    seg32 = np.asarray(raw["segments"], dtype=np.float32)
    chunks: list[np.ndarray] = []
    new_nseg = nseg.copy()
    prev = 0
    for k in conv_sorted:
        if k > prev:
            chunks.append(seg32[int(off[prev]):int(off[k])])
        c_segs, c_len, med_w = conversions[k]
        chunks.append(c_segs.astype(np.float32, copy=False))
        new_nseg[k] = len(c_segs)
        tc_new[k] = 0
        if width_new is not None:
            width_new[k] = np.float32(med_w)
        if srgb_new is not None and frgb_new is not None:
            if np.isnan(srgb_new[k, 0]) and not np.isnan(frgb_new[k, 0]):
                srgb_new[k] = frgb_new[k]
            frgb_new[k] = np.nan
        elif frgb_new is not None:
            frgb_new[k] = np.nan
        if ops_new is not None:
            ops_new[k] = 0
            ops_new[k, 0] = len(c_segs)
        if cp_new is not None:
            cp_new[k] = 0
        if len_new is not None:
            len_new[k] = np.float32(c_len)
        prev = k + 1
    if prev < n:
        chunks.append(seg32[int(off[prev]):int(off[n])])

    new_off = np.empty(n + 1, dtype=off.dtype)
    new_off[0] = 0
    np.cumsum(new_nseg, out=new_off[1:])

    out["segments"] = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 4), dtype=np.float32)
    out["shape_offsets"] = new_off
    out["type_code"] = tc_new
    if width_new is not None:
        out["width"] = width_new
    if srgb_new is not None:
        out["stroke_rgb"] = srgb_new
    if frgb_new is not None:
        out["fill_rgb"] = frgb_new
    if ops_new is not None:
        out["op_counts"] = ops_new
    if cp_new is not None:
        out["close_path"] = cp_new
    if len_new is not None:
        out["length"] = len_new
    return out, len(conversions)
