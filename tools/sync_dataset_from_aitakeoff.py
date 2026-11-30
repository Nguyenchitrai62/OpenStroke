"""Sync reviewed object-level Ground Truths from AI_Takeoff Web back into OpenStroke stroke training datasets.

Reads current **Bản chuẩn (Ground Truth)** pages from AI_Takeoff Web (`Dataset/HVAC`, `Dataset/FIRE`,
`Dataset/PLUMBING`) exclusively via HTTP GET (`GET /api/ground-truths/current`), compares against the exact
exported snapshots written by `tools/publish_dataset_to_aitakeoff.py`, and compiles edited objects cleanly back
into per-stroke `.npz` training targets (`label`, `ocls`, `oinst`, `octr`, `fcls`) plus synced object `gt/*.json`.

Design guarantees:
  - **Lossless on untouched objects**: any object whose `review_id` and `vertices` match the exported snapshot
    preserves its exact original audited strokes (updating `ocls` / `label` immediately if renamed!).
  - **Exact geometric compilation on edited/added objects**:
      * HVAC: uses `openstroke.relabel.object_strokes("hvac", ...)` + interior arc recovery for moved polygons.
      * FIRE (3-class `0=other, 1=main, 2=branch`): matches CAD strokes along added/edited `Main` / `Branch` /
        `Line` polylines (`perp <= 2.0 pt`, `angle <= 15 deg`, `>= 50%` length coverage) and recomputes `fcls`.
      * PLUMBING (binary `0=other, 1=pipe`): same geometric compilation including thin filled wide-line ribbons
        (`<= 4.0 pt`) plus updated `gt/<stem>.json` (`lines`, `fittings`, `plan_regions`).
  - **Clean deletions**: deleting an object in AI_Takeoff immediately flips its exclusive strokes back to `other` (0).
  - **Safe by default**: writes compiled outputs to `--out <dir>` without mutating original datasets in-place
    unless `--in-place` is explicitly requested.

Examples:
    # Dry-run diff check across all 3 systems (verifies zero unintended drift on unedited pages):
    py -3.12 tools/sync_dataset_from_aitakeoff.py --systems hvac fire plumbing --dry-run

    # Compile any user-edited pages into a fresh output directory:
    py -3.12 tools/sync_dataset_from_aitakeoff.py --systems hvac --out datasets/e13_v7_synced --only-changed
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import requests
import shapely

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.objects import assign_objects, class_of as hvac_class_of  # noqa: E402
from openstroke.relabel import STYLE_KEYS, object_strokes, page_segments_of  # noqa: E402

_LETTER_FOLD = str.maketrans({"đ": "d", "Đ": "D"})
_PIPE_FITTING_RE = re.compile(r"(^| )(elbow|tee|cross|reducer|wye|coupling|flange|chan re)( |$)")
FITTING_CLS = {"elbow": 1, "tee": 2, "cross": 3}


# ---------------------------------------------------------------------------
# Helpers: name classification & vertex equality
# ---------------------------------------------------------------------------

def _fold(text: Any) -> str:
    s = unicodedata.normalize("NFD", str(text or "").translate(_LETTER_FOLD))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).casefold().strip()


def _same_vertices(a: Any, b: Any, tol: float = 0.015) -> bool:
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) or not a:
        return False
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return aa.shape == bb.shape and bool(np.all(np.abs(aa - bb) <= tol))


def _fitting_class_of(obj: dict[str, Any]) -> int:
    name = _fold(obj.get("shape_name"))
    if name.startswith("elbow"):
        return 1
    if name == "tee":
        return 2
    if name == "cross":
        return 3
    return 0


def classify_fire_object(obj: dict[str, Any]) -> tuple[str, int | None]:
    """Return ``('line', cls_id_or_None)`` | ``('fitting', fcls_id)`` | ``('ignore', None)``."""
    vs = obj.get("vertices") or []
    fcls = _fitting_class_of(obj)
    if fcls > 0 and (len(vs) == 1 or obj.get("point_geometry") is True):
        return "fitting", fcls
    if len(vs) < 2 or obj.get("closed") is True:
        return "ignore", None
    name = _fold(obj.get("shape_name"))
    if not name or _PIPE_FITTING_RE.search(name):
        # Note: 'branch' is a valid FIRE pipe class, not a fitting!
        if name != "branch" and "nhanh" not in name and "branch" not in name:
            return "ignore", None
    if name in ("main", "ong chinh", "line main", "line - main", "pipe main", "tuyen chinh") or "main" in name or "chinh" in name:
        return "line", 1
    if name in ("branch", "ong nhanh", "line branch", "line - branch", "pipe branch", "tuyen nhanh") or "branch" in name or "nhanh" in name:
        return "line", 2
    if name in ("line", "pipe", "ong") or name.startswith("ong ") or obj.get("kind") == "line":
        return "line", None  # Ambiguous plain 'Line': resolve from touching pipe or fallback to branch (2)
    return "ignore", None


def classify_plumbing_object(obj: dict[str, Any]) -> tuple[str, int]:
    """Return ``('line', 1)`` | ``('fitting', fcls_id)`` | ``('ignore', 0)`` matching AI_Takeoff is_plumbing_pipe."""
    vs = obj.get("vertices") or []
    fcls = _fitting_class_of(obj)
    if fcls > 0 and (len(vs) == 1 or obj.get("point_geometry") is True):
        return "fitting", fcls
    if len(vs) < 2 or obj.get("closed") is True:
        return "ignore", 0
    name = _fold(obj.get("shape_name"))
    if not name or _PIPE_FITTING_RE.search(name):
        return "ignore", 0
    if (
        obj.get("kind") == "line"
        or obj.get("display_family") == "pipe"
        or name in ("line", "pipe", "ong")
        or name.startswith("ong ")
    ):
        return "line", 1
    return "ignore", 0


# ---------------------------------------------------------------------------
# Shared geometric compiler for 1D pipe networks (FIRE & PLUMBING)
# ---------------------------------------------------------------------------

def _recompute_fcls_from_fittings(
    z: Any,
    label: np.ndarray,
    fittings: list[tuple[int, float, float]],
    radius: float = 4.0,
) -> np.ndarray:
    n = len(label)
    fcls = np.zeros(n, dtype=np.int8)
    pos_ids = np.flatnonzero(label > 0)
    if not len(pos_ids) or not fittings:
        return fcls
    seg = z["segments"].astype(np.float64)
    off = z["shape_offsets"].astype(np.int64)
    # Endpoints of each positive shape
    ep_pts = []
    ep_owner = []
    for s in pos_ids.tolist():
        s0, s1 = int(off[s]), int(off[s + 1])
        if s1 <= s0:
            continue
        ep_pts.append(seg[s0, 0:2])
        ep_owner.append(s)
        ep_pts.append(seg[s1 - 1, 2:4])
        ep_owner.append(s)
    if not ep_pts:
        return fcls
    pts = np.asarray(ep_pts, dtype=np.float64)
    owners = np.asarray(ep_owner, dtype=np.int64)
    r2 = radius * radius
    # Priority: Cross (3) > Tee (2) > Elbow (1)
    for fc, fx, fy in sorted(fittings, key=lambda x: x[0]):
        d2 = (pts[:, 0] - fx) ** 2 + (pts[:, 1] - fy) ** 2
        hit = owners[d2 <= r2]
        if len(hit):
            fcls[hit] = np.maximum(fcls[hit], np.int8(fc))
    return fcls


def _compile_polylines_to_strokes(
    z: Any,
    polylines: list[tuple[int, int, list[list[float]]]],
    *,
    already_claimed: np.ndarray,
    perp_tol: float = 2.0,
    angle_deg: float = 15.0,
    min_cover_frac: float = 0.50,
    allow_thin_filled: bool = False,
) -> tuple[dict[int, tuple[int, int]], int]:
    """Match unclaimed CAD vector shapes along new/edited polylines.

    Args:
        polylines: list of ``(inst_idx, cls_id, vertices)``.
        already_claimed: bool mask of shapes already owned by unchanged exported lines.

    Returns:
        mapping ``shape_idx -> (inst_idx, cls_id)`` and count of matched shapes.
    """
    if not polylines:
        return {}, 0

    n = len(z["length"])
    seg = z["segments"].astype(np.float64)
    off = z["shape_offsets"].astype(np.int64)
    length = z["length"].astype(np.float64)
    bbox = z["bbox"].astype(np.float64)
    type_code = z["type_code"].astype(np.int8) if "type_code" in z.files else np.zeros(n, np.int8)

    # Candidate shape filter: skip already claimed, zero-length, and thick filled blobs
    cand_shape = (~already_claimed) & (length > 0.1)
    if not allow_thin_filled:
        # Exclude pure fills (type_code == 1) on FIRE
        cand_shape &= (type_code != 1)
    else:
        # On PLUMBING allow thin filled pipe ribbons (min bbox dim <= 4.5 pt), exclude wide filled regions
        bw = bbox[:, 2] - bbox[:, 0]
        bh = bbox[:, 3] - bbox[:, 1]
        thick_fill = (type_code == 1) & (np.minimum(bw, bh) > 4.5)
        cand_shape &= (~thick_fill)

    cand_ids = np.flatnonzero(cand_shape)
    if not len(cand_ids):
        return {}, 0

    # Flatten candidate segments once
    seg_chunks = [seg[off[s]:off[s + 1]] for s in cand_ids]
    own_chunks = [np.full(off[s + 1] - off[s], int(s), dtype=np.int64) for s in cand_ids]
    cseg = np.vstack(seg_chunks)
    cown = np.concatenate(own_chunks)
    dv = cseg[:, 2:4] - cseg[:, 0:2]
    sl = np.hypot(dv[:, 0], dv[:, 1])
    ok = sl > 1e-5
    cseg, cown, dv, sl = cseg[ok], cown[ok], dv[ok], sl[ok]
    if not len(cseg):
        return {}, 0

    cmid = 0.5 * (cseg[:, 0:2] + cseg[:, 2:4])
    cu = dv / sl[:, None]
    cos_min = float(np.cos(np.deg2rad(angle_deg)))
    # Total subsegment length per shape
    tot_len = np.maximum(length, 1e-6)

    # Track best coverage per shape across polylines: shape_id -> (covered_len, inst_idx, cls_id)
    best: dict[int, tuple[float, int, int]] = {}

    for inst_idx, cls_id, vs in polylines:
        if len(vs) < 2:
            continue
        cov_by_shape: dict[int, float] = {}
        for a, b in zip(vs[:-1], vs[1:]):
            ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
            dx, dy = bx - ax, by - ay
            L = float(np.hypot(dx, dy))
            if L <= 1e-5:
                continue
            ux, uy = dx / L, dy / L
            xmin, xmax = min(ax, bx) - perp_tol, max(ax, bx) + perp_tol
            ymin, ymax = min(ay, by) - perp_tol, max(ay, by) + perp_tol
            idx = np.flatnonzero(
                (cmid[:, 0] >= xmin) & (cmid[:, 0] <= xmax) & (cmid[:, 1] >= ymin) & (cmid[:, 1] <= ymax)
            )
            if not len(idx):
                continue
            rx = cmid[idx, 0] - ax
            ry = cmid[idx, 1] - ay
            t_proj = rx * ux + ry * uy
            perp = np.abs(rx * (-uy) + ry * ux)
            ang_ok = np.abs(cu[idx, 0] * ux + cu[idx, 1] * uy) >= cos_min
            # Allow short curve subsegments (<= 3pt) within tighter tolerance
            hit = (perp <= perp_tol) & (t_proj >= -perp_tol) & (t_proj <= L + perp_tol) & (
                ang_ok | ((sl[idx] <= 3.0) & (perp <= 1.5))
            )
            if not hit.any():
                continue
            h_idx = idx[hit]
            for s_id, s_l in zip(cown[h_idx].tolist(), sl[h_idx].tolist()):
                cov_by_shape[s_id] = cov_by_shape.get(s_id, 0.0) + s_l

        for s_id, cov in cov_by_shape.items():
            if cov >= min_cover_frac * float(tot_len[s_id]):
                prev_best = best.get(s_id)
                if prev_best is None or cov > prev_best[0]:
                    best[s_id] = (cov, inst_idx, cls_id)

    assigned = {s_id: (inst_idx, cls_id) for s_id, (_, inst_idx, cls_id) in best.items()}
    return assigned, len(assigned)


# ---------------------------------------------------------------------------
# System-Specific Compilers (Object GT -> Stroke Arrays)
# ---------------------------------------------------------------------------

def compile_hvac_objects_to_strokes(
    z: Any,
    exported_objs: list[dict[str, Any]],
    current_objs: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Compile reviewed HVAC polygons into ``label, ocls, oinst, octr`` + canonical GT objects."""
    n = len(z["length"])
    segs = page_segments_of(z)
    length = z["length"].astype(np.float64)
    attrs = {k: z[k] for k in (*STYLE_KEYS, "op_counts") if k in z.files}

    prev_true = z["label"] > 0
    exp = [o for o in exported_objs if hvac_class_of(str(o.get("shape_name") or "")) > 0 and len(o.get("vertices") or []) >= 3]
    by_id = {str(o["review_id"]): (i, o) for i, o in enumerate(exp) if o.get("review_id")}
    cur = [o for o in current_objs if hvac_class_of(str(o.get("shape_name") or "")) > 0 and len(o.get("vertices") or []) >= 3]

    unchanged: dict[int, int] = {}  # exported_idx -> current_idx
    renamed_count = 0
    for ci, o in enumerate(cur):
        rid = str(o.get("review_id") or "")
        hit = by_id.get(rid)
        if hit is not None:
            ei, eo = hit
            if _same_vertices(eo["vertices"], o["vertices"]):
                unchanged[ei] = ci
                if hvac_class_of(str(eo.get("shape_name") or "")) != hvac_class_of(str(o.get("shape_name") or "")):
                    renamed_count += 1

    unchanged_cur_set = set(unchanged.values())
    new_or_edited = [ci for ci in range(len(cur)) if ci not in unchanged_cur_set]

    # Exact lossless fast-path when zero objects were added, edited, deleted, or renamed
    if not new_or_edited and len(exp) == len(unchanged) and renamed_count == 0:
        gt_objs = [
            {
                "shape_name": str(o["shape_name"]).strip(),
                "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
                **({"dn": o["dn"]} if o.get("dn") else {}),
            }
            for o in cur
        ]
        info = {
            "changed": False,
            "objects_before": len(exp),
            "objects_after": len(cur),
            "objects_unchanged": len(unchanged),
            "objects_renamed": 0,
            "objects_new_or_edited": 0,
            "objects_deleted": 0,
            "true_pt_before": round(float(length[prev_true].sum()), 1),
            "true_pt_after": round(float(length[prev_true].sum()), 1),
        }
        return (
            {
                "label": z["label"].astype(np.uint8).copy(),
                "ocls": z["ocls"].astype(np.int8).copy(),
                "oinst": z["oinst"].astype(np.int32).copy(),
                "octr": z["octr"].astype(np.float32).copy(),
            },
            gt_objs,
            info,
        )

    label = np.zeros(n, dtype=np.uint8)
    oinst = np.full(n, -1, dtype=np.int32)
    ocls = np.zeros(n, dtype=np.int8)
    octr = np.zeros((n, 2), dtype=np.float32)

    geo = lambda objs: [{"shape_name": "Duct", "vertices": o["vertices"]} for o in objs]

    inst_e = np.full(n, -1, dtype=np.int32)
    if exp and prev_true.any():
        inst_e = assign_objects(segs, geo(exp), prev_true, by_edge=True)[1]
        for ei, ci in unchanged.items():
            m = prev_true & (inst_e == ei)
            if m.any():
                c_id = hvac_class_of(str(cur[ci]["shape_name"]))
                label[m] = 1
                oinst[m] = ci
                ocls[m] = c_id

    if new_or_edited:
        lab = object_strokes("hvac", geo(cur), segs, attrs, length) & (label == 0)
        if lab.any():
            _, inst_n, _ = assign_objects(segs, geo(cur), lab, by_edge=True)
            for ci in new_or_edited:
                m = lab & (inst_n == ci)
                if m.any():
                    label[m] = 1
                    oinst[m] = ci
                    ocls[m] = hvac_class_of(str(cur[ci]["shape_name"]))
        # Keep old interior arcs/strokes of moved objects that remain inside the new polygon
        if exp and prev_true.any():
            seg = segs.seg
            mid = 0.5 * (seg[:, :2] + seg[:, 2:])
            sl = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
            tot = np.bincount(segs.owner, weights=sl, minlength=n)
            for ci in new_or_edited:
                rid = str(cur[ci].get("review_id") or "")
                hit = by_id.get(rid)
                if hit is None:
                    continue
                ei, _ = hit
                poly = shapely.make_valid(shapely.Polygon(np.asarray(cur[ci]["vertices"], dtype=np.float64))).buffer(1.0)
                ins = np.bincount(segs.owner, weights=sl * shapely.contains_xy(poly, mid[:, 0], mid[:, 1]), minlength=n)
                m = prev_true & (inst_e == ei) & (label == 0) & (ins >= 0.5 * np.maximum(tot, 1e-9))
                if m.any():
                    label[m] = 1
                    oinst[m] = ci
                    ocls[m] = hvac_class_of(str(cur[ci]["shape_name"]))

    # Recompute octr from polygon centroids
    for ci, o in enumerate(cur):
        m = oinst == ci
        if not m.any():
            continue
        vs = np.asarray(o["vertices"], dtype=np.float64)
        poly = shapely.make_valid(shapely.Polygon(vs))
        c = poly.centroid if not poly.is_empty else shapely.Point(vs.mean(axis=0))
        octr[m, 0] = float(c.x)
        octr[m, 1] = float(c.y)

    gt_objs = [
        {
            "shape_name": str(o["shape_name"]).strip(),
            "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
            **({"dn": o["dn"]} if o.get("dn") else {}),
        }
        for o in cur
    ]
    changed = (
        len(new_or_edited) > 0
        or len(exp) != len(unchanged)
        or renamed_count > 0
        or bool(np.any(label != z["label"]))
        or bool(np.any(ocls != z["ocls"]))
    )
    info = {
        "changed": changed,
        "objects_before": len(exp),
        "objects_after": len(cur),
        "objects_unchanged": len(unchanged),
        "objects_renamed": renamed_count,
        "objects_new_or_edited": len(new_or_edited),
        "objects_deleted": len(exp) - len(unchanged),
        "true_pt_before": round(float(length[prev_true].sum()), 1),
        "true_pt_after": round(float(length[label > 0].sum()), 1),
    }
    return {"label": label, "ocls": ocls, "oinst": oinst, "octr": octr}, gt_objs, info


def compile_fire_objects_to_strokes(
    z: Any,
    exported_objs: list[dict[str, Any]],
    member_shapes: dict[str, list[int]],
    current_objs: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Compile reviewed FIRE Main/Branch lines + fittings into 3-class ``label, ocls, oinst, octr, fcls``."""
    n = len(z["length"])
    length = z["length"].astype(np.float64)
    prev_label = z["label"].astype(np.uint8)

    exp_lines = [o for o in exported_objs if classify_fire_object(o)[0] == "line"]
    exp_by_id = {str(o["review_id"]): o for o in exp_lines if o.get("review_id")}

    cur_lines: list[tuple[dict[str, Any], int | None]] = []
    fittings: list[tuple[int, float, float]] = []
    for o in current_objs:
        kind, cid = classify_fire_object(o)
        if kind == "line":
            cur_lines.append((o, cid))
        elif kind == "fitting" and cid is not None:
            pt = o["vertices"][0]
            fittings.append((cid, float(pt[0]), float(pt[1])))

    # Resolve any ambiguous plain 'Line' by checking touching endpoints of classified Main/Branch lines
    fallback_lines = 0
    classified_eps: list[tuple[float, float, int]] = []
    for o, cid in cur_lines:
        if cid in (1, 2):
            vs = o["vertices"]
            classified_eps.append((float(vs[0][0]), float(vs[0][1]), cid))
            classified_eps.append((float(vs[-1][0]), float(vs[-1][1]), cid))
    resolved_lines: list[tuple[dict[str, Any], int]] = []
    for o, cid in cur_lines:
        if cid in (1, 2):
            resolved_lines.append((o, cid))
            continue
        vs = o["vertices"]
        votes = {1: 0, 2: 0}
        for px, py in ((float(vs[0][0]), float(vs[0][1])), (float(vs[-1][0]), float(vs[-1][1]))):
            for ex, ey, ec in classified_eps:
                if (px - ex) ** 2 + (py - ey) ** 2 <= 16.0:
                    votes[ec] += 1
        if votes[1] > votes[2]:
            resolved_lines.append((o, 1))
        else:
            resolved_lines.append((o, 2))
            fallback_lines += 1

    label = np.zeros(n, dtype=np.uint8)
    ocls = np.zeros(n, dtype=np.int8)
    oinst = np.full(n, -1, dtype=np.int32)
    octr = np.zeros((n, 2), dtype=np.float32)

    unchanged_rids: set[str] = set()
    renamed_count = 0
    new_or_edited: list[tuple[int, int, list[list[float]]]] = []
    claimed = np.zeros(n, dtype=bool)

    for ci, (o, cid) in enumerate(resolved_lines):
        rid = str(o.get("review_id") or "")
        eo = exp_by_id.get(rid)
        if eo is not None and _same_vertices(eo["vertices"], o["vertices"]) and rid in member_shapes:
            unchanged_rids.add(rid)
            old_cid = classify_fire_object(eo)[1]
            if old_cid is not None and old_cid != cid:
                renamed_count += 1
            sids = [int(s) for s in member_shapes[rid] if 0 <= int(s) < n]
            if sids:
                arr = np.asarray(sids, dtype=np.int64)
                label[arr] = np.uint8(cid)
                ocls[arr] = np.int8(cid)
                oinst[arr] = np.int32(ci)
                claimed[arr] = True
                vs = np.asarray(o["vertices"], dtype=np.float64)
                octr[arr] = vs.mean(axis=0).astype(np.float32)
        else:
            new_or_edited.append((ci, cid, o["vertices"]))

    matched_new = 0
    if new_or_edited:
        assigned, matched_new = _compile_polylines_to_strokes(
            z, new_or_edited, already_claimed=claimed, allow_thin_filled=False
        )
        line_verts_by_ci = {ci: np.asarray(vs, dtype=np.float64).mean(axis=0).astype(np.float32) for ci, _, vs in new_or_edited}
        for s_id, (ci, cid) in assigned.items():
            label[s_id] = np.uint8(cid)
            ocls[s_id] = np.int8(cid)
            oinst[s_id] = np.int32(ci)
            octr[s_id] = line_verts_by_ci[ci]

    fcls = _recompute_fcls_from_fittings(z, label, fittings)
    # Preserve exact original arrays if page had zero edits at all
    page_edited = (
        len(new_or_edited) > 0
        or len(exp_lines) != len(unchanged_rids)
        or renamed_count > 0
    )
    if not page_edited:
        gt_out = {
            "lines": [
                {
                    "shape_name": "Main" if cid == 1 else "Branch",
                    "class_id": cid,
                    "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
                }
                for o, cid in resolved_lines
            ],
            "fittings": [
                {
                    "shape_name": {1: "Elbow", 2: "Tee", 3: "Cross"}[fc],
                    "point": [round(fx, 2), round(fy, 2)],
                }
                for fc, fx, fy in fittings
            ],
        }
        info = {
            "changed": False,
            "objects_before": len(exp_lines),
            "objects_after": len(resolved_lines),
            "objects_unchanged": len(unchanged_rids),
            "objects_renamed": 0,
            "objects_new_or_edited": 0,
            "objects_deleted": 0,
            "fallback_plain_lines": fallback_lines,
            "new_strokes_matched": 0,
            "main_pt_before": round(float(length[prev_label == 1].sum()), 1),
            "main_pt_after": round(float(length[prev_label == 1].sum()), 1),
            "branch_pt_before": round(float(length[prev_label == 2].sum()), 1),
            "branch_pt_after": round(float(length[prev_label == 2].sum()), 1),
            "true_pt_before": round(float(length[prev_label > 0].sum()), 1),
            "true_pt_after": round(float(length[prev_label > 0].sum()), 1),
        }
        return (
            {
                "label": prev_label.copy(),
                "ocls": z["ocls"].astype(np.int8).copy(),
                "oinst": z["oinst"].astype(np.int32).copy(),
                "octr": z["octr"].astype(np.float32).copy(),
                "fcls": z["fcls"].astype(np.int8).copy() if "fcls" in z.files else fcls,
            },
            gt_out,
            info,
        )

    gt_out = {
        "lines": [
            {
                "shape_name": "Main" if cid == 1 else "Branch",
                "class_id": cid,
                "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
            }
            for o, cid in resolved_lines
        ],
        "fittings": [
            {
                "shape_name": {1: "Elbow", 2: "Tee", 3: "Cross"}[fc],
                "point": [round(fx, 2), round(fy, 2)],
            }
            for fc, fx, fy in fittings
        ],
    }
    info = {
        "changed": page_edited or bool(np.any(label != prev_label)),
        "objects_before": len(exp_lines),
        "objects_after": len(resolved_lines),
        "objects_unchanged": len(unchanged_rids),
        "objects_renamed": renamed_count,
        "objects_new_or_edited": len(new_or_edited),
        "objects_deleted": len(exp_lines) - len(unchanged_rids),
        "fallback_plain_lines": fallback_lines,
        "new_strokes_matched": matched_new,
        "main_pt_before": round(float(length[prev_label == 1].sum()), 1),
        "main_pt_after": round(float(length[label == 1].sum()), 1),
        "branch_pt_before": round(float(length[prev_label == 2].sum()), 1),
        "branch_pt_after": round(float(length[label == 2].sum()), 1),
        "true_pt_before": round(float(length[prev_label > 0].sum()), 1),
        "true_pt_after": round(float(length[label > 0].sum()), 1),
    }
    return {"label": label, "ocls": ocls, "oinst": oinst, "octr": octr, "fcls": fcls}, gt_out, info


def compile_plumbing_objects_to_strokes(
    z: Any,
    exported_objs: list[dict[str, Any]],
    member_shapes: dict[str, list[int]],
    current_objs: list[dict[str, Any]],
    plan_regions: list[Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Compile reviewed PLUMBING lines + fittings into binary ``label, ocls, oinst, octr, fcls``."""
    n = len(z["length"])
    length = z["length"].astype(np.float64)
    prev_label = z["label"].astype(np.uint8)

    exp_lines = [o for o in exported_objs if classify_plumbing_object(o)[0] == "line"]
    exp_by_id = {str(o["review_id"]): o for o in exp_lines if o.get("review_id")}

    cur_lines: list[dict[str, Any]] = []
    fittings: list[tuple[int, float, float]] = []
    for o in current_objs:
        kind, cid = classify_plumbing_object(o)
        if kind == "line":
            cur_lines.append(o)
        elif kind == "fitting" and cid > 0:
            pt = o["vertices"][0]
            fittings.append((cid, float(pt[0]), float(pt[1])))

    label = np.zeros(n, dtype=np.uint8)
    ocls = np.zeros(n, dtype=np.int8)
    oinst = np.full(n, -1, dtype=np.int32)
    octr = np.zeros((n, 2), dtype=np.float32)

    unchanged_rids: set[str] = set()
    new_or_edited: list[tuple[int, int, list[list[float]]]] = []
    claimed = np.zeros(n, dtype=bool)

    for ci, o in enumerate(cur_lines):
        rid = str(o.get("review_id") or "")
        eo = exp_by_id.get(rid)
        if eo is not None and _same_vertices(eo["vertices"], o["vertices"]) and rid in member_shapes:
            unchanged_rids.add(rid)
            sids = [int(s) for s in member_shapes[rid] if 0 <= int(s) < n]
            if sids:
                arr = np.asarray(sids, dtype=np.int64)
                label[arr] = 1
                ocls[arr] = 1
                oinst[arr] = np.int32(ci)
                claimed[arr] = True
                vs = np.asarray(o["vertices"], dtype=np.float64)
                octr[arr] = vs.mean(axis=0).astype(np.float32)
        else:
            new_or_edited.append((ci, 1, o["vertices"]))

    matched_new = 0
    if new_or_edited:
        assigned, matched_new = _compile_polylines_to_strokes(
            z, new_or_edited, already_claimed=claimed, allow_thin_filled=True
        )
        line_verts_by_ci = {ci: np.asarray(vs, dtype=np.float64).mean(axis=0).astype(np.float32) for ci, _, vs in new_or_edited}
        for s_id, (ci, _) in assigned.items():
            label[s_id] = 1
            ocls[s_id] = 1
            oinst[s_id] = np.int32(ci)
            octr[s_id] = line_verts_by_ci[ci]

    fcls = _recompute_fcls_from_fittings(z, label, fittings)
    page_edited = len(new_or_edited) > 0 or len(exp_lines) != len(unchanged_rids)
    if not page_edited:
        gt_out = {
            "plan_regions": plan_regions or [],
            "lines": [
                {
                    "shape_name": str(o.get("shape_name") or "Line"),
                    "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
                    **({"dn": o["dn"]} if o.get("dn") else {}),
                }
                for o in cur_lines
            ],
            "fittings": [
                {
                    "shape_name": {1: "Elbow", 2: "Tee", 3: "Cross"}[fc],
                    "point": [round(fx, 2), round(fy, 2)],
                }
                for fc, fx, fy in fittings
            ],
        }
        info = {
            "changed": False,
            "objects_before": len(exp_lines),
            "objects_after": len(cur_lines),
            "objects_unchanged": len(unchanged_rids),
            "objects_new_or_edited": 0,
            "objects_deleted": 0,
            "new_strokes_matched": 0,
            "true_pt_before": round(float(length[prev_label > 0].sum()), 1),
            "true_pt_after": round(float(length[prev_label > 0].sum()), 1),
        }
        return (
            {
                "label": prev_label.copy(),
                "ocls": z["ocls"].astype(np.int8).copy(),
                "oinst": z["oinst"].astype(np.int32).copy(),
                "octr": z["octr"].astype(np.float32).copy(),
                "fcls": z["fcls"].astype(np.int8).copy() if "fcls" in z.files else fcls,
            },
            gt_out,
            info,
        )

    gt_out = {
        "plan_regions": plan_regions or [],
        "lines": [
            {
                "shape_name": str(o.get("shape_name") or "Line"),
                "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]],
                **({"dn": o["dn"]} if o.get("dn") else {}),
            }
            for o in cur_lines
        ],
        "fittings": [
            {
                "shape_name": {1: "Elbow", 2: "Tee", 3: "Cross"}[fc],
                "point": [round(fx, 2), round(fy, 2)],
            }
            for fc, fx, fy in fittings
        ],
    }
    info = {
        "changed": page_edited or bool(np.any(label != prev_label)),
        "objects_before": len(exp_lines),
        "objects_after": len(cur_lines),
        "objects_unchanged": len(unchanged_rids),
        "objects_new_or_edited": len(new_or_edited),
        "objects_deleted": len(exp_lines) - len(unchanged_rids),
        "new_strokes_matched": matched_new,
        "true_pt_before": round(float(length[prev_label > 0].sum()), 1),
        "true_pt_after": round(float(length[label > 0].sum()), 1),
    }
    return {"label": label, "ocls": ocls, "oinst": oinst, "octr": octr, "fcls": fcls}, gt_out, info


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------

def _write_updated_npz(src_npz: Path, dst_npz: Path, updates: dict[str, np.ndarray]) -> None:
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src_npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(updates)
    tmp = dst_npz.with_suffix(".npz.tmp")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dst_npz)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync edited object GTs from AI_Takeoff Web back to OpenStroke stroke .npz datasets.")
    ap.add_argument("--systems", nargs="+", default=["hvac", "fire", "plumbing"], choices=("hvac", "fire", "plumbing"))
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"))
    ap.add_argument("--out", help="Output directory for compiled .npz + gt/ files (required unless --dry-run or --in-place)")
    ap.add_argument("--in-place", action="store_true", help="Overwrite source dataset .npz files in-place (use with care!)")
    ap.add_argument("--only-changed", action="store_true", help="Only write pages whose AI_Takeoff GT changed since export")
    ap.add_argument("--stems", nargs="*", help="Only sync specific stems")
    ap.add_argument("--dry-run", action="store_true", help="Compute sync diffs without writing .npz / gt files")
    args = ap.parse_args()

    if not args.dry_run and not args.out and not args.in_place:
        raise SystemExit("Specify --out <dir>, --in-place, or --dry-run.")

    sync_dir = Path(args.sync_dir)
    stems_filter = set(args.stems or [])
    session = requests.Session()
    session.trust_env = False

    all_rows: list[dict[str, Any]] = []
    for sys_name in args.systems:
        idx_path = sync_dir / f"{sys_name}_index.json"
        if not idx_path.is_file():
            print(f"[SKIP] Missing index {idx_path}", flush=True)
            continue
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        mode = str(idx["mode"])
        ds_dir = Path(idx["source_dataset"])
        pages = idx.get("pages") or []
        if stems_filter:
            pages = [p for p in pages if p["stem"] in stems_filter]

        print(f"\n=== Syncing {sys_name.upper()} ({len(pages)} pages from {args.url}) ===", flush=True)
        n_changed = 0
        max_drift_pt = 0.0
        for k, row in enumerate(pages, 1):
            stem = str(row["stem"])
            doc_id = int(row["document_id"])
            exp_path = sync_dir / str(row["export_file"])
            exp = json.loads(exp_path.read_text(encoding="utf-8"))

            r = session.get(
                f"{args.url.rstrip('/')}/api/ground-truths/current",
                params={"document_id": doc_id, "mode": mode, "include_pages": "true"},
                timeout=120,
            )
            r.raise_for_status()
            gt = (r.json() or {}).get("ground_truth")
            if not gt:
                all_rows.append({"system": sys_name, "stem": stem, "document_id": doc_id, "error": "no ground_truth in AI_Takeoff"})
                continue
            gt_pages = gt.get("pages") or []
            p1 = next((p for p in gt_pages if int(p.get("page_number") or 0) == 1), gt_pages[0] if gt_pages else {})
            cur_objs = p1.get("objects") or []

            src_npz = ds_dir / str(row["npz"])
            with np.load(src_npz, allow_pickle=False) as z:
                if sys_name == "hvac":
                    updates, gt_out, info = compile_hvac_objects_to_strokes(z, exp["objects"], cur_objs)
                elif sys_name == "fire":
                    updates, gt_out, info = compile_fire_objects_to_strokes(
                        z, exp["objects"], exp.get("member_shapes") or {}, cur_objs
                    )
                elif sys_name == "plumbing":
                    regions = (p1.get("plumbing_truth") or {}).get("plan_regions") or exp.get("plan_regions") or []
                    updates, gt_out, info = compile_plumbing_objects_to_strokes(
                        z, exp["objects"], exp.get("member_shapes") or {}, cur_objs, plan_regions=regions
                    )
                else:
                    raise ValueError(sys_name)

            if info["changed"]:
                n_changed += 1
            drift = abs(float(info["true_pt_after"]) - float(info["true_pt_before"]))
            if not info["changed"]:
                max_drift_pt = max(max_drift_pt, drift)

            if not args.dry_run and (not args.only_changed or info["changed"]):
                dst_root = ds_dir if args.in_place else (Path(args.out) / sys_name)
                _write_updated_npz(src_npz, dst_root / str(row["npz"]), updates)
                gt_dir = dst_root / "gt"
                gt_dir.mkdir(parents=True, exist_ok=True)
                (gt_dir / f"{stem}.json").write_text(
                    json.dumps(gt_out, ensure_ascii=False, indent=2), encoding="utf-8"
                )

            all_rows.append({
                "system": sys_name,
                "stem": stem,
                "split": row.get("split"),
                "document_id": doc_id,
                **info,
            })
            if k % 25 == 0 or k == len(pages) or info["changed"]:
                print(
                    f"  [{sys_name.upper()}] {k}/{len(pages)} {stem}: changed={info['changed']} "
                    f"objs {info['objects_before']}->{info['objects_after']} "
                    f"true_pt {info['true_pt_before']}->{info['true_pt_after']}",
                    flush=True,
                )

        print(f"[{sys_name.upper()}] Summary: {len(pages)} checked, {n_changed} changed, max_unchanged_drift={max_drift_pt:.2f}pt", flush=True)

    rep_path = (Path(args.out) if args.out else sync_dir) / "sync_report.csv"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        keys = list(dict.fromkeys(k for r in all_rows for k in r))
        with rep_path.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nWrote sync report ({len(all_rows)} rows) -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
