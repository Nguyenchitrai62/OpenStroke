"""Shape geometry: payload items -> polyline segments, length-weighted sample points, and coordinate checks.

All coordinates are PDF points in the display top-left frame (the frame of both the
``split_countfire`` payload ``items`` and the AI_Takeoff ground truth).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

#: Sub-segments used to flatten one cubic bezier. Elbow arcs in these drawings are at most a quarter
#: circle, where 8 chords stay within 0.1 % of the arc length.
BEZIER_STEPS = 8

#: Spacing of length samples along a segment, and the cap per segment. Labels need a length fraction, so
#: a long straight segment does not need a point every point.
SAMPLE_STEP = 1.0
MAX_SAMPLES_PER_SEGMENT = 64

#: Endpoint continuity tolerance (pt) for splitting compound stroked PDF paths (F273).
COMPOUND_SPLIT_TOL = 0.35

#: Stipple / invisible-white compound-path split guards (F361): prevent Revit/CAD white masking grids
#: (``rgb >= 0.98``) and 0.12 pt concrete/stipple dot clouds from shattering 1 compound path into 75K+ garbage tokens
#: (P06: 217K -> 21.6K tokens; 0/9 triggered on existing OOD benchmarks, safe for >=0.36 pt CAD micro-dashes).
WHITE_COMPOUND_MIN_ITEMS = 64
WHITE_RGB_MIN = 0.98
STIPPLE_COMPOUND_MIN_ITEMS = 256
STIPPLE_P90_CHORD_MAX = 0.30


def _is_unsplittable_stipple_or_white(shape: dict, items: Sequence[Any]) -> bool:
    """Return True for massive invisible-white or sub-0.30 pt stipple-dot compound paths (lossless guard, F361)."""
    n_it = len(items)
    if n_it < WHITE_COMPOUND_MIN_ITEMS:
        return False
    col = shape.get("color")
    if col is not None and len(col) >= 3:
        try:
            if min(float(col[0]), float(col[1]), float(col[2])) >= WHITE_RGB_MIN:
                return True
        except (TypeError, ValueError):
            pass
    if n_it < STIPPLE_COMPOUND_MIN_ITEMS:
        return False
    step = max(1, n_it // 512)
    chords: list[float] = []
    for idx in range(0, n_it, step):
        it = items[idx]
        if not it:
            continue
        op = it[0]
        if op == "l":
            dx = float(it[2][0]) - float(it[1][0])
            dy = float(it[2][1]) - float(it[1][1])
            chords.append(dx * dx + dy * dy)
        elif op == "c":
            dx = float(it[4][0]) - float(it[1][0])
            dy = float(it[4][1]) - float(it[1][1])
            chords.append(dx * dx + dy * dy)
        else:
            return False
    if not chords:
        return False
    chords.sort()
    p90_sq = chords[int(0.90 * (len(chords) - 1))]
    return p90_sq < (STIPPLE_P90_CHORD_MAX * STIPPLE_P90_CHORD_MAX)


def _item_endpoints(item: Sequence[Any]) -> tuple[Sequence[float] | None, Sequence[float] | None, bool]:
    """Return ``(start_pt, end_pt, is_closed_atomic)`` for one payload drawing op."""
    if not item:
        return None, None, False
    op = item[0]
    if op == "l":
        return item[1], item[2], False
    if op == "c":
        return item[1], item[4], False
    if op in ("re", "qu"):
        return None, None, True
    return None, None, False


def canonicalize_shapes(
    shapes: Sequence[dict],
    *,
    tol: float = COMPOUND_SPLIT_TOL,
    return_parents: bool = False,
) -> list[dict] | tuple[list[dict], np.ndarray]:
    """Split multi-item compound stroked paths (``type == 's'``) into canonical geometric sub-shapes (F273).

    Monochrome CAD PDF exporters frequently merge adjacent same-style stroked paths into one compound shape
    (e.g. a 4-item closed trapezoid collar followed by its 2-item inner V-crease, or disconnected same-pen
    segments across a drawing), shifting token statistics out-of-distribution relative to color-plotted PDFs
    where those parts carry distinct colors and stay separate shapes.

    Purely geometric (0 layer/discipline assumptions), preserves total segment count and total stroke length
    exactly, never splits filled paths (``'f'`` / ``'fs'``), never shatters invisible-white masking grids or
    sub-0.30 pt stipple-dot clouds (F361), and is strictly idempotent.
    """
    out: list[dict] = []
    parents: list[int] = []
    tol2 = float(tol) * float(tol)
    hypot_sq = lambda a, b: (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])

    for orig_i, s in enumerate(shapes):
        items = s.get("items")
        if s.get("type") != "s" or not items or len(items) < 2 or _is_unsplittable_stipple_or_white(s, items):
            out.append(s)
            parents.append(orig_i)
            continue

        n_it = len(items)
        groups: list[tuple[list[Any], bool]] = []
        cur: list[Any] = []
        cur_start: Sequence[float] | None = None
        prev_end: Sequence[float] | None = None

        for idx, it in enumerate(items):
            p0, p1, is_closed_atomic = _item_endpoints(it)
            if is_closed_atomic:
                if cur:
                    is_cl = bool(
                        len(cur) >= 3 and cur_start is not None and prev_end is not None
                        and hypot_sq(prev_end, cur_start) <= tol2
                    )
                    groups.append((cur, is_cl))
                    cur, cur_start, prev_end = [], None, None
                groups.append(([it], True))
                continue

            if p0 is not None and p1 is not None:
                if cur and prev_end is not None and hypot_sq(p0, prev_end) > tol2:
                    is_cl = bool(
                        len(cur) >= 3 and cur_start is not None
                        and hypot_sq(prev_end, cur_start) <= tol2
                    )
                    groups.append((cur, is_cl))
                    cur = [it]
                    cur_start = p0
                    prev_end = p1
                else:
                    if not cur:
                        cur_start = p0
                    cur.append(it)
                    prev_end = p1
                # Flush completed closed polygon loop (>= 3 ops) when additional ops follow (e.g. collar + inner V-crease)
                if len(cur) >= 3 and cur_start is not None and idx + 1 < n_it and hypot_sq(prev_end, cur_start) <= tol2:
                    groups.append((cur, True))
                    cur, cur_start, prev_end = [], None, None
            else:
                cur.append(it)

        if cur:
            geom_cl = bool(
                len(cur) >= 3 and cur_start is not None and prev_end is not None and hypot_sq(prev_end, cur_start) <= tol2
            )
            # Only inherit original shape's closePath when the shape was NOT split into multiple sub-paths
            is_cl = bool(s.get("closePath") or geom_cl) if not groups else geom_cl
            groups.append((cur, is_cl))

        if len(groups) <= 1:
            out.append(s)
            parents.append(orig_i)
        else:
            orig_cl = bool(s.get("closePath"))
            for sub_items, is_cl in groups:
                ns = dict(s)
                ns["items"] = sub_items
                # Never fabricate PDF closePath=True on AutoCAD strokes that had closePath=False
                # (AutoCAD draws 4-line ducts/collars with closePath=False; flipping to True shifts
                # the close_path token feature into the symbol/box subspace!).
                ns["closePath"] = bool(orig_cl and is_cl)
                ns.pop("rect", None)
                out.append(ns)
                parents.append(orig_i)

    if return_parents:
        return out, np.asarray(parents, dtype=np.int64)
    return out


#: Endpoint quantization tolerance (pt) for lossless Revit 3D->2D exact-duplicate stroke collapsing (F361).
COINCIDENT_DUP_TOL = 0.05


def coincident_duplicate_map(
    arrays: dict[str, np.ndarray],
    *,
    tol: float = COINCIDENT_DUP_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify exact coincident single-segment stroked duplicates (e.g. Revit 3D->2D top+bottom duct edges, F361).

    Two shapes ``i < j`` collapse to the same representative iff BOTH are single-segment stroked lines
    (``type_code == 0``, ``nseg == 1``, ``length > 0``) with identical quantized visual pen
    ``(round(width, 2), round(stroke_rgb, 2))`` and identical unordered endpoints within ``tol`` pt.

    Returns ``(keep_idx, orig_to_compact)`` where ``keep_idx`` (M,) int64 is sorted strictly ascending and
    ``orig_to_compact`` (N,) int64 maps every original shape ``i`` to its unique representative index in ``0..M-1``.
    Zero geometry is rewritten; callers scatter model probabilities back via ``orig_to_compact`` losslessly.
    """
    off = np.asarray(arrays["shape_offsets"], dtype=np.int64)
    n = len(off) - 1
    if n <= 1:
        ar = np.arange(n, dtype=np.int64)
        return ar, ar.copy()
    nseg = np.diff(off)
    tc = np.asarray(arrays["type_code"])
    length = np.asarray(arrays["length"], dtype=np.float64)
    cand = np.flatnonzero((tc == 0) & (nseg == 1) & (length > 1e-4))
    if len(cand) <= 1:
        ar = np.arange(n, dtype=np.int64)
        return ar, ar.copy()

    seg = np.asarray(arrays["segments"], dtype=np.float64)[off[cand]]
    inv_tol = 1.0 / max(float(tol), 1e-6)
    p0 = np.rint(seg[:, :2] * inv_tol).astype(np.int64)
    p1 = np.rint(seg[:, 2:] * inv_tol).astype(np.int64)
    swap = (p0[:, 0] > p1[:, 0]) | ((p0[:, 0] == p1[:, 0]) & (p0[:, 1] > p1[:, 1]))
    a = np.where(swap[:, None], p1, p0)
    b = np.where(swap[:, None], p0, p1)
    w = np.rint(np.nan_to_num(np.asarray(arrays["width"][cand], dtype=np.float64), nan=-1.0) * 100.0).astype(np.int64)
    rgb = np.rint(np.nan_to_num(np.asarray(arrays["stroke_rgb"][cand], dtype=np.float64), nan=-1.0) * 100.0).astype(np.int64)
    # Include cand index as last key so lexsort preserves earliest shape index as representative deterministically
    order = np.lexsort((cand, b[:, 1], b[:, 0], a[:, 1], a[:, 0], rgb[:, 2], rgb[:, 1], rgb[:, 0], w))
    c_ord = cand[order]
    same = (
        (w[order[1:]] == w[order[:-1]])
        & (rgb[order[1:], 0] == rgb[order[:-1], 0])
        & (rgb[order[1:], 1] == rgb[order[:-1], 1])
        & (rgb[order[1:], 2] == rgb[order[:-1], 2])
        & (a[order[1:], 0] == a[order[:-1], 0])
        & (a[order[1:], 1] == a[order[:-1], 1])
        & (b[order[1:], 0] == b[order[:-1], 0])
        & (b[order[1:], 1] == b[order[:-1], 1])
    )
    if not same.any():
        ar = np.arange(n, dtype=np.int64)
        return ar, ar.copy()

    # Map each duplicate in a sorted run directly to the first (lowest-index) representative of that run
    is_new = np.empty(len(c_ord), dtype=bool)
    is_new[0] = True
    is_new[1:] = ~same
    run_id = np.cumsum(is_new) - 1
    rep_of_run = c_ord[is_new]
    rep_full = np.arange(n, dtype=np.int64)
    rep_full[c_ord] = rep_of_run[run_id]

    keep_mask = rep_full == np.arange(n, dtype=np.int64)
    keep_idx = np.flatnonzero(keep_mask)
    compact_of_orig = np.full(n, -1, dtype=np.int64)
    compact_of_orig[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
    orig_to_compact = compact_of_orig[rep_full]
    return keep_idx, orig_to_compact


def slice_e0_arrays(arrays: dict[str, np.ndarray], keep_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Slice an E0 arrays dict to ``keep_idx`` (sorted unique shape indices), rebuilding ``segments`` & ``shape_offsets``."""
    off = np.asarray(arrays["shape_offsets"], dtype=np.int64)
    n = len(off) - 1
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    if len(keep_idx) == n and (n == 0 or (keep_idx[0] == 0 and keep_idx[-1] == n - 1)):
        return arrays

    nseg = np.diff(off)
    k_nseg = nseg[keep_idx]
    new_off = np.empty(len(keep_idx) + 1, dtype=np.int64)
    new_off[0] = 0
    np.cumsum(k_nseg, out=new_off[1:])

    seg = np.asarray(arrays["segments"])
    seg_inside = arrays.get("seg_inside")
    tot_s = int(new_off[-1])
    if tot_s > 0:
        # Vectorized gather of segment ranges [off[i], off[i+1]) for all i in keep_idx
        starts = off[keep_idx]
        seg_idx = np.repeat(starts - new_off[:-1], k_nseg) + np.arange(tot_s, dtype=np.int64)
        new_seg = seg[seg_idx]
        new_si = seg_inside[seg_idx] if seg_inside is not None and len(seg_inside) == len(seg) else seg_inside
    else:
        new_seg = seg[:0]
        new_si = seg_inside[:0] if seg_inside is not None else None

    out: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        if k == "segments":
            out[k] = new_seg
        elif k == "shape_offsets":
            out[k] = new_off
        elif k == "seg_inside":
            out[k] = new_si
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and k not in ("layer_names", "gt_class", "gt_coverage"):
            out[k] = v[keep_idx]
        else:
            out[k] = v
    return out


_BEZIER_T = np.linspace(0.0, 1.0, BEZIER_STEPS + 1)[:, None]
_BEZIER_U = 1.0 - _BEZIER_T
_BEZIER_W = np.hstack([_BEZIER_U**3, 3.0 * _BEZIER_U**2 * _BEZIER_T, 3.0 * _BEZIER_U * _BEZIER_T**2, _BEZIER_T**3])
_ZERO_BEZIER = [0.0] * (4 * BEZIER_STEPS)


def _bezier(p0, p1, p2, p3, steps: int = BEZIER_STEPS) -> np.ndarray:
    if steps == BEZIER_STEPS:
        return _BEZIER_W @ np.asarray([p0, p1, p2, p3], dtype=np.float64)
    t = np.linspace(0.0, 1.0, steps + 1)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    u = 1.0 - t
    return u**3 * p0 + 3 * u**2 * t * p1 + 3 * u * t**2 * p2 + t**3 * p3


def _rect_corners(rect: Sequence[Any]) -> list[tuple[float, float]]:
    if len(rect) == 2:  # [[x0, y0], [x1, y1]]
        (x0, y0), (x1, y1) = rect
    else:
        x0, y0, x1, y1 = rect[:4]
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def item_polylines(item: Sequence[Any]) -> list[np.ndarray]:
    """One payload item -> list of polylines (each an (n, 2) array, n >= 2).

    Supported ops: ``l`` (line), ``c`` (cubic bezier, sampled along the arc, not the chord),
    ``re`` (rectangle, closed), ``qu`` (quad, closed). Unknown ops yield nothing.
    """

    op = item[0]
    if op == "l":
        return [np.asarray([item[1], item[2]], dtype=np.float64)]
    if op == "c":
        return [_bezier(item[1], item[2], item[3], item[4])]
    if op == "re":
        c = _rect_corners(item[1])
        return [np.asarray(c + [c[0]], dtype=np.float64)]
    if op == "qu":  # PyMuPDF quad corners are ul, ur, ll, lr: drawn ul -> ur -> lr -> ll (AI_Takeoff's viewer order 0, 1, 3, 2)
        q = [tuple(p) for p in item[1]]
        if len(q) == 4:
            q = [q[0], q[1], q[3], q[2]]
        return [np.asarray(q + [q[0]], dtype=np.float64)]
    return []


@dataclass
class PageSegments:
    """Every straight segment of a page, with its owning shape.

    ``seg`` is (m, 4) float64 ``x0, y0, x1, y1``; ``owner`` is (m,) int64 shape index;
    ``shape_offsets`` is (n_shapes + 1,) so shape ``i`` owns ``seg[shape_offsets[i]:shape_offsets[i+1]]``.
    """

    seg: np.ndarray
    owner: np.ndarray
    shape_offsets: np.ndarray

    @property
    def length(self) -> np.ndarray:
        return np.hypot(self.seg[:, 2] - self.seg[:, 0], self.seg[:, 3] - self.seg[:, 1])

    def shape_length(self) -> np.ndarray:
        n = len(self.shape_offsets) - 1
        return np.bincount(self.owner, weights=self.length, minlength=n)


def page_segments(shapes: Sequence[dict]) -> PageSegments:
    import array

    n_shapes = len(shapes)
    counts = array.array("q", [0]) * n_shapes
    flat = array.array("d")
    extend = flat.extend
    c_ctrl = array.array("d")
    c_ext = c_ctrl.extend
    c_pos = array.array("q")
    c_app = c_pos.append
    cur = 0
    zero_bez = array.array("d", _ZERO_BEZIER)
    bez_steps = BEZIER_STEPS
    for i, shape in enumerate(shapes):
        items = shape.get("items")
        if not items:
            continue
        k = 0
        for item in items:
            op = item[0]
            if op == "l":
                p0 = item[1]
                p1 = item[2]
                extend((p0[0], p0[1], p1[0], p1[1]))
                k += 1
                cur += 1
            elif op == "c":
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                c_ext((p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]))
                c_app(cur)
                extend(zero_bez)
                k += bez_steps
                cur += bez_steps
            elif op == "re":
                rect = item[1]
                if len(rect) == 2:
                    (x0, y0), (x1, y1) = rect
                else:
                    x0, y0, x1, y1 = rect[0], rect[1], rect[2], rect[3]
                extend((x0, y0, x1, y0, x1, y0, x1, y1, x1, y1, x0, y1, x0, y1, x0, y0))
                k += 4
                cur += 4
            elif op == "qu":
                q = item[1]
                if len(q) == 4:
                    p0, p1, p2, p3 = q[0], q[1], q[3], q[2]
                    extend((p0[0], p0[1], p1[0], p1[1], p1[0], p1[1], p2[0], p2[1],
                            p2[0], p2[1], p3[0], p3[1], p3[0], p3[1], p0[0], p0[1]))
                    k += 4
                    cur += 4
                else:
                    for poly in item_polylines(item):
                        s = np.concatenate([poly[:-1], poly[1:]], axis=1)
                        extend(s.ravel().tolist())
                        n_s = len(s)
                        k += n_s
                        cur += n_s
        counts[i] = k
    counts_np = np.frombuffer(counts, dtype=np.int64).copy()
    if cur:
        seg = np.frombuffer(flat, dtype=np.float64).copy().reshape(cur, 4)
        if c_pos:
            n_c = len(c_pos)
            ctrl = np.frombuffer(c_ctrl, dtype=np.float64).reshape(n_c, 4, 2)
            pts = np.einsum("ij,njk->nik", _BEZIER_W, ctrl)  # (M, bez_steps+1, 2)
            c_segs = np.empty((n_c, bez_steps, 4), dtype=np.float64)
            c_segs[:, :, :2] = pts[:, :-1, :]
            c_segs[:, :, 2:] = pts[:, 1:, :]
            pos = np.frombuffer(c_pos, dtype=np.int64)[:, None] + np.arange(bez_steps, dtype=np.int64)[None, :]
            seg[pos.ravel()] = c_segs.reshape(-1, 4)
    else:
        seg = np.zeros((0, 4), dtype=np.float64)
    owner = np.repeat(np.arange(n_shapes, dtype=np.int64), counts_np)
    offsets = np.empty(n_shapes + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts_np, out=offsets[1:])
    return PageSegments(seg=seg, owner=owner, shape_offsets=offsets)


def sample_segments(
    seg: np.ndarray, step: float = SAMPLE_STEP, cap: int = MAX_SAMPLES_PER_SEGMENT
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midpoint-rule samples along segments.

    Returns ``points`` (p, 2), ``seg_index`` (p,) and ``weight`` (p,): each sample carries an equal share of
    its segment's length, so summing weights of "inside" samples gives the inside length. Zero-length
    segments get one sample of weight 0.
    """

    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    k = np.clip(np.ceil(length / step), 1, cap).astype(np.int64)
    idx = np.repeat(np.arange(len(seg), dtype=np.int64), k)
    start = np.concatenate([[0], np.cumsum(k)[:-1]])
    j = np.arange(len(idx), dtype=np.int64) - np.repeat(start, k)
    t = (j + 0.5) / np.repeat(k, k)
    s = seg[idx]
    pts = np.stack([s[:, 0] + (s[:, 2] - s[:, 0]) * t, s[:, 1] + (s[:, 3] - s[:, 1]) * t], axis=1)
    weight = (length / k)[idx]
    return pts, idx, weight


def polyline_points(vertices: Sequence[Sequence[float]], closed: bool, step: float = SAMPLE_STEP,
                    cap: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Samples along a vertex list (closed polygons include the closing edge). Returns points and weights."""

    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    if closed and len(v) >= 3:
        v = np.concatenate([v, v[:1]], axis=0)
    if len(v) < 2:
        return np.zeros((0, 2)), np.zeros(0)
    seg = np.concatenate([v[:-1], v[1:]], axis=1)
    pts, _, w = sample_segments(seg, step=step, cap=cap)
    return pts, w


# ---------------------------------------------------------------------------
# Coordinate check (vector-ink version of AI_Takeoff ``geometry.calibrate_rotation``)
# ---------------------------------------------------------------------------

IDENTITY = "identity"
ROT90_CCW = "rot90ccw"
ROT90_CW = "rot90cw"
ROT180 = "rot180"
FLIP_Y = "flip_y"
CANDIDATES = (IDENTITY, ROT90_CCW, ROT90_CW, ROT180, FLIP_Y)

# Same decision thresholds as AI_Takeoff BE/app/geometry.py (2026-10-20). The ink tolerance is tighter
# (0.5 pt, not AI_Takeoff's 2 px at 1.5x = 1.3 pt): on dense sheets 2 pt puts 68-75 % of *random* points
# on a stroke, the lift ceiling falls to ~1.4 and true identities were rejected (doc 20, doc 22; LEDGER F2).
# GT vertices come from the vector strokes themselves, so 0.5 pt still finds 96-100 % of them.
INK_TOLERANCE = 0.5
MIN_LIFT = 1.15
MIN_ABSOLUTE_COVERAGE = 0.50
MIN_COVERAGE_RATIO = 1.50
LIFT_MARGIN = 1.25
MAX_CALIBRATION_SAMPLES = 4000
RANDOM_SAMPLES = 2000


def transform_points(name: str, pts: np.ndarray, width: float, height: float) -> np.ndarray:
    """Map ground-truth points by a candidate transform, in a page of display size ``width`` x ``height``.

    The quarter turns map a frame of the swapped size onto this one (the unrotated page of a
    ``/Rotate 90|270`` sheet), matching AI_Takeoff's ``_rotation_function``.
    """

    x, y = pts[:, 0], pts[:, 1]
    if name == IDENTITY:
        return pts.copy()
    if name == ROT90_CCW:  # unrotated width == display height
        return np.stack([y, height - x], axis=1)
    if name == ROT90_CW:  # unrotated height == display width
        return np.stack([width - y, x], axis=1)
    if name == ROT180:
        return np.stack([width - x, height - y], axis=1)
    if name == FLIP_Y:
        return np.stack([x, height - y], axis=1)
    raise ValueError(f"unknown transform {name!r}")


def interior_samples(vertex_lists: Sequence[Sequence[Sequence[float]]], closed: Sequence[bool],
                     max_samples: int = MAX_CALIBRATION_SAMPLES) -> np.ndarray:
    """Interior points of each edge (t in 0.15..0.85), as AI_Takeoff ``_sample_along`` does.

    Differs from AI_Takeoff in one place: up to 50 (not 10) points per edge, so a page with a handful of
    GT objects still reaches the 20-sample minimum instead of being rejected for lack of evidence.
    """

    per_edge = max(2, min(50, int(np.ceil(max_samples / max(len(vertex_lists), 1)))))
    t = 0.15 + 0.7 * np.arange(per_edge) / max(per_edge - 1, 1)
    out: list[np.ndarray] = []
    total = 0
    for v, c in zip(vertex_lists, closed):
        v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
        if c and len(v) >= 3:
            v = np.concatenate([v, v[:1]], axis=0)
        if len(v) < 2:
            continue
        a, b = v[:-1], v[1:]
        p = a[:, None, :] + (b - a)[:, None, :] * t[None, :, None]
        p = p.reshape(-1, 2)
        out.append(p)
        total += len(p)
        if total >= max_samples:
            break
    return np.concatenate(out, axis=0) if out else np.zeros((0, 2))


def _coverage(tree, pts: np.ndarray, width: float, height: float, tol: float,
              offpage_is_miss: bool) -> tuple[float, int]:
    import shapely

    keep = (pts[:, 0] >= 0) & (pts[:, 0] <= width) & (pts[:, 1] >= 0) & (pts[:, 1] <= height)
    total = len(pts) if offpage_is_miss else int(keep.sum())
    pts = pts[keep]
    if len(pts) == 0 or total == 0:
        return 0.0, int(len(pts))
    hits = tree.query(shapely.points(pts), predicate="dwithin", distance=tol)
    return float(len(np.unique(hits[0])) / total), int(len(pts))


def calibrate(ink_tree, gt_vertex_lists, gt_closed, width: float, height: float,
              candidates: Sequence[str] = CANDIDATES, tol: float = INK_TOLERANCE, seed: int = 12345) -> dict:
    """Pick the transform whose mapped ground truth lands best on the payload's own strokes.

    ``ink_tree`` is a shapely STRtree of the page's stroke segments (the payload, not a render, so no
    PyMuPDF). Score = coverage / random-baseline coverage in the mapped bbox ("lift"), exactly the
    AI_Takeoff rule, and the same conclusiveness test.
    """

    report: dict[str, Any] = {"method": "vector_ink_coverage", "tolerance_pt": tol, "chosen": None,
                              "conclusive": False, "reason": "", "candidates": []}
    pts = interior_samples(gt_vertex_lists, gt_closed)
    if len(pts) == 0:
        report["reason"] = "no ground-truth geometry to calibrate against"
        return report
    rng = np.random.default_rng(seed)
    scored = []
    for name in candidates:
        mapped = transform_points(name, pts, width, height)
        # GT points a transform pushes off the page count as misses. AI_Takeoff drops them instead, which
        # let a quarter turn that kept 20 % of the GT on the page win on doc 41 (LEDGER F3).
        cov, counted = _coverage(ink_tree, mapped, width, height, tol, offpage_is_miss=True)
        if counted < 20:
            scored.append((0.0, cov, 0.0, counted, name))
            continue
        # Pad the bbox by 5 % of the page: a GT made of one straight run has a zero-height bbox, where
        # random points would all fall on the run itself.
        pad = 0.05 * np.array([width, height])
        lo, hi = mapped.min(axis=0) - pad, mapped.max(axis=0) + pad
        rnd = rng.uniform(lo, hi, size=(RANDOM_SAMPLES, 2))
        base, _ = _coverage(ink_tree, rnd, width, height, tol, offpage_is_miss=False)
        lift = cov / base if base > 0 else (float("inf") if cov > 0 else 0.0)
        scored.append((lift, cov, base, counted, name))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    report["candidates"] = [{"transform": n, "lift": round(min(l, 1e6), 3), "coverage": round(c, 4),
                             "baseline": round(b, 4), "sampled": k} for l, c, b, k, n in scored]
    best_lift, best_cov, _, _, best = scored[0]
    run_lift = scored[1][0] if len(scored) > 1 else 0.0
    run_cov = scored[1][1] if len(scored) > 1 else 0.0
    decisive = best_lift >= MIN_LIFT and (
        best_lift >= run_lift * LIFT_MARGIN
        or (best_cov >= MIN_ABSOLUTE_COVERAGE and best_cov >= run_cov * MIN_COVERAGE_RATIO))
    report["chosen"] = best
    report["conclusive"] = bool(decisive)
    report["reason"] = (f"{best} put {best_cov:.1%} of GT samples within {tol:g} pt of a payload stroke, "
                        f"{best_lift:.2f}x the random baseline; runner-up lift {run_lift:.2f}")
    return report
