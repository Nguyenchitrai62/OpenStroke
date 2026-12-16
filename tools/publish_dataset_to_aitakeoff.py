"""Publish OpenStroke's canonical object-labeled datasets (HVAC, FIRE, PLUMBING) into AI_Takeoff Web.

Creates a clean, reviewable folder tree inside AI_Takeoff's ``Dataset`` folder (default folder id 35):

    Dataset/
      HVAC/       (e13_v6 + score_pack_v7_all: 201 single-page PDFs with editable HVAC Ground Truths)
      FIRE/       (fire_3cls_v5: 153 single-page PDFs with Main/Branch lines + Elbow/Tee/Cross fittings)
      PLUMBING/   (plumbing_v3: 243 single-page PDFs with Line pipes + Elbow/Tee/Cross + plan_regions)

Key safety guarantees:
  1. Interacts with AI_Takeoff **exclusively via its HTTP API** (default http://127.0.0.1:8001). Never writes
     directly to SQLite or modifies AI_Takeoff code.
  2. Never imports PyMuPDF inside the ``openstroke`` package; delegates single-page PDF extraction to
     ``tools/_extract_single_page_pdf.py`` executed with AI_Takeoff's ``.venv`` Python.
  3. **Stage-before-delete**: extracts and verifies ALL single-page PDFs to local staging BEFORE ``--clean-old``
     deletes the legacy unreviewable docs in ``Dataset`` (35) and ``Chờ review`` (36).
  4. **Zero collision with original documents**: each extracted 1-page PDF stamps a unique PDF metadata subject
     (``openstroke_dataset:<system>:<stem>``) so its ``sha256`` never matches original docs in folders 1/2/12/19/21.
     Before uploading, every staged ``sha256`` is verified against ``GET /api/documents``.
  5. Records exact bidirectional sync metadata in ``datasets/aitakeoff_sync/<system>_index.json`` and
     ``datasets/aitakeoff_sync/exported/<system>/<stem>.json`` for ``tools/sync_dataset_from_aitakeoff.py``.

Examples:
    # Pilot 1 page per system into Dataset/{HVAC,FIRE,PLUMBING} (no deletion of old docs):
    py -3.12 tools/publish_dataset_to_aitakeoff.py --limit 1 --url http://127.0.0.1:8001

    # Full clean publish of all 3 systems (stages first, removes old 35/36 review_viewer docs, publishes all):
    py -3.12 tools/publish_dataset_to_aitakeoff.py --clean-old --url http://127.0.0.1:8001
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.line_decoder import decode_lines  # noqa: E402
from openstroke.objects import class_of as hvac_class_of  # noqa: E402
from openstroke.relabel import page_segments_of  # noqa: E402

DEFAULT_AITAKEOFF_ROOT = Path(r"F:\Source_code\AI_Takeoff")
DEFAULT_AITAKEOFF_VENV_PY = DEFAULT_AITAKEOFF_ROOT / "BE" / ".venv" / "Scripts" / "python.exe"
DEFAULT_AITAKEOFF_DB = DEFAULT_AITAKEOFF_ROOT / "BE" / "data" / "ai_takeoff.sqlite3"
DEFAULT_AITAKEOFF_UPLOADS = DEFAULT_AITAKEOFF_ROOT / "BE" / "data" / "uploads"

SYSTEM_CONFIGS: dict[str, dict[str, Any]] = {
    "hvac": {
        "folder_name": "HVAC",
        "mode": "hvac",
        "dataset_dir": ROOT / "datasets" / "e13_v10_verified",
        "score_pack_dir": ROOT / "datasets" / "score_pack_v11_verified",
        "gt_name": "openstroke_hvac_e13_v10_verified",
    },
    "fire": {
        "folder_name": "FIRE",
        "mode": "fire",
        "dataset_dir": ROOT / "datasets" / "fire_3cls_v9_manual",
        "score_pack_dir": None,
        "gt_name": "openstroke_fire_3cls_v9_manual",
    },
    "plumbing": {
        "folder_name": "PLUMBING",
        "mode": "plumbing",
        "dataset_dir": ROOT / "datasets" / "plumbing_v7",
        "score_pack_dir": None,
        "gt_name": "openstroke_plumbing_v7",
    },
}


# ---------------------------------------------------------------------------
# Helpers: geometry, filenames, PDF resolution
# ---------------------------------------------------------------------------

def _bbox_of(vertices: list[list[float]]) -> list[float]:
    xs = [float(p[0]) for p in vertices]
    ys = [float(p[1]) for p in vertices]
    return [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)]


def _sanitize_name(text: str, max_len: int = 64) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", str(text or "").strip())
    s = re.sub(r"\s+", " ", s).strip(" ._")
    if len(s) > max_len:
        s = s[:max_len].rstrip(" ._")
    return s or "page"


def make_display_filename(rec: dict[str, Any]) -> str:
    split = str(rec.get("split") or "train").lower()
    kind = str(rec.get("kind") or "pos").lower()
    is_neg = kind.startswith("neg")
    tag = ("VAL-NEG" if is_neg else "VAL") if split == "val" else ("TRN-NEG" if is_neg else "TRN")
    stem = str(rec["stem"])
    orig = Path(str(rec.get("filename") or rec.get("pdf") or stem)).stem
    orig_clean = _sanitize_name(orig, max_len=56)
    pno = int(rec.get("page_number") or rec.get("page") or 1)
    return f"[{tag}] {stem} - {orig_clean}_p{pno}.pdf"


def _polylines_from_segs(seg: np.ndarray, tol: float = 1e-2) -> list[list[list[float]]]:
    """Chain consecutive segments into open polylines (preserving curved multi-segment strokes)."""
    out: list[list[list[float]]] = []
    cur: list[list[float]] | None = None
    for x0, y0, x1, y1 in seg.astype(float):
        if abs(x1 - x0) <= 1e-5 and abs(y1 - y0) <= 1e-5:
            continue
        if cur is not None and abs(cur[-1][0] - x0) <= tol and abs(cur[-1][1] - y0) <= tol:
            cur.append([round(x1, 2), round(y1, 2)])
        else:
            if cur is not None and len(cur) >= 2:
                out.append(cur)
            cur = [[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)]]
    if cur is not None and len(cur) >= 2:
        out.append(cur)
    return out


def _npz_page_size(npz_path: Path) -> tuple[float, float] | None:
    with np.load(npz_path, allow_pickle=False) as z:
        if "meta" in z.files:
            try:
                meta = json.loads(str(z["meta"].item()))
                ps = meta.get("page_size")
                if ps and len(ps) == 2:
                    return float(ps[0]), float(ps[1])
            except Exception:
                pass
    return None


def load_dataset_records(system: str) -> list[dict[str, Any]]:
    cfg = SYSTEM_CONFIGS[system]
    ds_dir: Path = cfg["dataset_dir"]
    man = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    recs = [r for r in man["records"] if r.get("status") == "ok"]
    folds_p = ds_dir / "folds.json"
    if folds_p.exists():
        excl = set(json.loads(folds_p.read_text(encoding="utf-8")).get("exclude_stems") or [])
        recs = [r for r in recs if r["stem"] not in excl]
    # Sort: Val first (positive before negative), then Train (positive before negative), then stem
    recs.sort(key=lambda r: (
        0 if str(r.get("split") or "") == "val" else 1,
        1 if str(r.get("kind") or "pos").startswith("neg") else 0,
        str(r["stem"]),
    ))
    return recs


def build_pdf_resolver(
    db_path: Path,
    uploads_dir: Path,
    extra_indexes: list[Path],
) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """Build fast lookup maps: sha256 -> Path and lowercase filename -> [Path, ...]."""
    by_sha: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}

    if db_path.is_file():
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            for fn, sn, sha in con.execute(
                "SELECT filename, stored_name, sha256 FROM documents"
            ).fetchall():
                p = uploads_dir / sn
                if p.is_file():
                    if sha and sha not in by_sha:
                        by_sha[sha] = p
                    by_name.setdefault(str(fn).lower(), []).append(p)
        finally:
            con.close()

    def _add_path(p_str: str, sha: str = "") -> None:
        if not p_str or not p_str.lower().endswith(".pdf"):
            return
        p = Path(p_str)
        if sha and sha not in by_sha:
            by_sha[sha] = p
        by_name.setdefault(p.name.lower(), []).append(p)

    # Scan extra JSON path maps (e.g., resolved_597_pdfs.json, fire_corpus_survey.json, lan_plumbing_files.json)
    for idx_path in extra_indexes:
        if not idx_path.is_file():
            continue
        try:
            obj = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and "source_root" in obj and isinstance(obj.get("records"), list):
            root = Path(obj["source_root"])
            for r in obj["records"]:
                rel = r.get("rel_path")
                if rel:
                    _add_path(str(root / rel), str(r.get("sha256") or ""))
            continue

        def _walk(x: Any) -> None:
            if isinstance(x, dict):
                p = (
                    x.get("path")
                    or x.get("src_path")
                    or x.get("pdf_path")
                    or x.get("source_pdf")
                    or x.get("pdf_file")
                )
                sha = str(
                    x.get("sha256")
                    or x.get("document_sha256")
                    or x.get("source_pdf_sha256")
                    or ""
                )
                if isinstance(p, str):
                    _add_path(p, sha)
                for k, v in x.items():
                    if isinstance(v, str) and v.lower().endswith(".pdf") and ("\\" in v or "/" in v):
                        _add_path(v)
                    else:
                        _walk(v)
            elif isinstance(x, list):
                for v in x:
                    _walk(v)

        _walk(obj)

    # Auto-index local viewer export PDFs (e.g. datasets/viewer_plumbing38_20261215/{files_meta.json,pdfs/})
    datasets_root = ROOT / "datasets"
    if datasets_root.is_dir():
        for vdir in sorted(datasets_root.glob("viewer_*")):
            pdfs_dir = vdir / "pdfs"
            if not pdfs_dir.is_dir():
                continue
            by_file_in_dir = {p.name.lower(): p for p in pdfs_dir.glob("*.pdf")}
            for p in by_file_in_dir.values():
                _add_path(str(p))
            meta_p = vdir / "files_meta.json"
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    rows = meta if isinstance(meta, list) else (meta.get("files") or [])
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        fn = str(row.get("filename") or row.get("name") or "")
                        sha = str(row.get("sha256") or "")
                        cand = by_file_in_dir.get(fn.lower()) if fn else None
                        if cand is None and fn:
                            matches = [p for k, p in by_file_in_dir.items() if k.endswith(fn.lower())]
                            cand = matches[0] if matches else None
                        if cand is not None:
                            _add_path(str(cand), sha)
                            if fn:
                                by_name.setdefault(fn.lower(), []).append(cand)
                except Exception:
                    pass

    return by_sha, by_name


def resolve_pdf_for_record(
    system: str,
    rec: dict[str, Any],
    by_sha: dict[str, Path],
    by_name: dict[str, list[Path]],
    stem_override: dict[str, str],
    exist_cache: dict[str, bool],
) -> Path | None:
    def _exists(p: Path) -> bool:
        k = str(p)
        if k not in exist_cache:
            exist_cache[k] = p.is_file()
        return exist_cache[k]

    key = f"{system.upper()}:{rec['stem']}"
    if key in stem_override:
        p = Path(stem_override[key])
        if _exists(p):
            return p

    sp = rec.get("src_path")
    if sp:
        p = Path(sp)
        if _exists(p):
            return p

    for sha_key in ("document_sha256", "source_pdf_sha256"):
        sha = str(rec.get(sha_key) or "")
        if sha and sha in by_sha and _exists(by_sha[sha]):
            return by_sha[sha]

    fn = str(rec.get("filename") or rec.get("pdf") or "")
    for cand_name in (fn.lower(), fn.split("__")[-1].lower() if "__" in fn else ""):
        if not cand_name:
            continue
        for p in by_name.get(cand_name, []):
            if _exists(p):
                return p
    return None


# ---------------------------------------------------------------------------
# Canonical AI_Takeoff Object Builders per System
# ---------------------------------------------------------------------------

def build_hvac_objects(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = SYSTEM_CONFIGS["hvac"]
    stem = rec["stem"]
    gt_path = Path(cfg["dataset_dir"]) / "gt" / f"{stem}.json"
    if not gt_path.is_file() and cfg.get("score_pack_dir"):
        gt_path = Path(cfg["score_pack_dir"]) / "gt" / f"{stem}.json"
    raw_objs = json.loads(gt_path.read_text(encoding="utf-8"))
    objs: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}

    for o in raw_objs:
        sname = str(o.get("shape_name") or "").strip()
        if hvac_class_of(sname) <= 0:
            continue
        verts = o.get("vertices") or []
        if len(verts) < 3:
            continue
        v_clean = [[round(float(x), 2), round(float(y), 2)] for x, y in verts]
        idx = len(objs)
        kind = "line" if sname == "Duct" else "fitting"
        item: dict[str, Any] = {
            "uid": f"p1:obj:{idx + 1}",
            "source_id": idx + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": sname,
            "kind": kind,
            "closed": True,
            "point_geometry": False,
            "coordinate_system": "display_top_left",
            "vertices": v_clean,
            "bbox": _bbox_of(v_clean),
            "vertex_count": len(v_clean),
            "origin": "openstroke_dataset",
            "edited": False,
            "review_id": f"{stem}:{idx}",
        }
        if o.get("dn"):
            item["dn"] = list(o["dn"])
        objs.append(item)
        class_counts[sname] = class_counts.get(sname, 0) + 1

    meta = {
        "stem": stem,
        "system": "hvac",
        "n_objects": len(objs),
        "class_counts": class_counts,
        "member_shapes": {},
    }
    return objs, meta


def _match_strokes_to_lines(
    npz_path: Path,
    lines: list[dict[str, Any]],
    *,
    perp_tol: float = 2.5,
    angle_deg: float = 15.0,
) -> dict[str, list[int]]:
    """Map each exported line's review_id to the true stroke shape indices that support it (for lossless sync-back)."""
    if not lines:
        return {}
    with np.load(npz_path, allow_pickle=False) as z:
        label = z["label"]
        true_ids = np.flatnonzero(label > 0)
        if not len(true_ids):
            return {}
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        length = z["length"].astype(np.float64)

    # Flatten true segments: (M, 4) with owning shape id
    seg_chunks = [seg[off[s]:off[s + 1]] for s in true_ids]
    own_chunks = [np.full(off[s + 1] - off[s], int(s), dtype=np.int64) for s in true_ids]
    tseg = np.vstack(seg_chunks) if seg_chunks else np.zeros((0, 4), np.float64)
    town = np.concatenate(own_chunks) if own_chunks else np.zeros((0,), np.int64)
    if not len(tseg):
        return {}

    dv = tseg[:, 2:4] - tseg[:, 0:2]
    sl = np.hypot(dv[:, 0], dv[:, 1])
    ok = sl > 1e-5
    tseg, town, dv, sl = tseg[ok], town[ok], dv[ok], sl[ok]
    tmid = 0.5 * (tseg[:, 0:2] + tseg[:, 2:4])
    tu = dv / sl[:, None]
    cos_min = float(np.cos(np.deg2rad(angle_deg)))

    # Build line segments list
    l_pts = []
    l_rid = []
    for ln in lines:
        rid = str(ln["review_id"])
        vs = ln.get("vertices") or []
        for a, b in zip(vs[:-1], vs[1:]):
            dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
            L = float(np.hypot(dx, dy))
            if L > 1e-5:
                l_pts.append((float(a[0]), float(a[1]), float(b[0]), float(b[1]), dx / L, dy / L, L))
                l_rid.append(rid)
    if not l_pts:
        return {}

    member_map: dict[str, set[int]] = {str(ln["review_id"]): set() for ln in lines}
    # Vectorized bbox-prefiltered assignment from each line segment to supporting true strokes
    for (ax, ay, bx, by, ux, uy, L), rid in zip(l_pts, l_rid):
        xmin, xmax = min(ax, bx) - perp_tol, max(ax, bx) + perp_tol
        ymin, ymax = min(ay, by) - perp_tol, max(ay, by) + perp_tol
        cand = np.flatnonzero(
            (tmid[:, 0] >= xmin) & (tmid[:, 0] <= xmax) & (tmid[:, 1] >= ymin) & (tmid[:, 1] <= ymax)
        )
        if not len(cand):
            continue
        # Distance from segment midpoint to line (a->b)
        rx = tmid[cand, 0] - ax
        ry = tmid[cand, 1] - ay
        t_proj = rx * ux + ry * uy
        perp = np.abs(rx * (-uy) + ry * ux)
        ang_ok = np.abs(tu[cand, 0] * ux + tu[cand, 1] * uy) >= cos_min
        # Also allow very short curved subsegments (sl <= 3pt) if strictly within perp_tol of line
        hit = (perp <= perp_tol) & (t_proj >= -perp_tol) & (t_proj <= L + perp_tol) & (ang_ok | (sl[cand] <= 3.0))
        if hit.any():
            hit_shapes = town[cand[hit]]
            for s in np.unique(hit_shapes).tolist():
                member_map[rid].add(int(s))

    # Any remaining unassigned true shape goes to nearest line by midpoint distance (within 4 pt)
    assigned = set().union(*member_map.values()) if member_map else set()
    missing = [int(s) for s in true_ids.tolist() if int(s) not in assigned and length[s] > 0.1]
    if missing:
        l_arr = np.asarray([[p[0], p[1], p[2], p[3]] for p in l_pts], dtype=np.float64)
        la = l_arr[:, 0:2]
        lv = l_arr[:, 2:4] - la
        l2 = np.maximum(np.sum(lv * lv, axis=1), 1e-9)
        for s in missing:
            ss = seg[off[s]:off[s + 1]]
            if not len(ss):
                continue
            pt = 0.5 * (ss[:, 0:2] + ss[:, 2:4]).mean(axis=0)
            proj = np.clip(np.sum((pt - la) * lv, axis=1) / l2, 0.0, 1.0)
            closest = la + proj[:, None] * lv
            dists = np.hypot(pt[0] - closest[:, 0], pt[1] - closest[:, 1])
            best = int(np.argmin(dists))
            if dists[best] <= 6.0:
                member_map[l_rid[best]].add(s)

    return {rid: sorted(sids) for rid, sids in member_map.items()}


def build_fire_objects(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = SYSTEM_CONFIGS["fire"]
    stem = rec["stem"]
    npz_path = Path(cfg["dataset_dir"]) / rec["npz"]

    with np.load(npz_path, allow_pickle=False) as z:
        label = z["label"].astype(np.int8)
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        length = z["length"].astype(np.float64)
        segs = page_segments_of(z)

    if not (label > 0).any():
        return [], {
            "stem": stem,
            "system": "fire",
            "n_objects": 0,
            "class_counts": {},
            "member_shapes": {},
        }

    decoded = decode_lines(
        segs,
        (label > 0).astype(np.float64),
        thr=0.5,
        mode="fire",
        shape_cls=label,
        return_member_lengths=True,
    )

    objs: list[dict[str, Any]] = []
    member_shapes: dict[str, list[int]] = {}
    covered_shapes: set[int] = set()
    class_counts: dict[str, int] = {}

    for i, ln in enumerate(decoded.get("lines") or []):
        ml = ln.get("_member_lengths") or {}
        mids = sorted(int(k) for k in (ml.keys() if ml else (ln.get("members") or [])))
        w_main = sum(float(v) for k, v in ml.items() if int(label[int(k)]) == 1)
        w_br = sum(float(v) for k, v in ml.items() if int(label[int(k)]) == 2)
        if w_main == 0.0 and w_br == 0.0 and mids:
            w_main = float(length[[s for s in mids if label[s] == 1]].sum())
            w_br = float(length[[s for s in mids if label[s] == 2]].sum())
        sname = "Main" if w_main >= w_br else "Branch"
        verts = [[round(float(x), 2), round(float(y), 2)] for x, y in ln["vertices"]]
        rid = f"{stem}:L:{i}"
        objs.append({
            "uid": f"p1:line:{i + 1}",
            "source_id": i + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": sname,
            "kind": "line",
            "draw_mode": "polyline",
            "closed": False,
            "point_geometry": False,
            "coordinate_system": "display_top_left",
            "vertices": verts,
            "bbox": _bbox_of(verts),
            "vertex_count": len(verts),
            "origin": "openstroke_dataset",
            "edited": False,
            "review_id": rid,
        })
        member_shapes[rid] = mids
        covered_shapes.update(mids)
        class_counts[sname] = class_counts.get(sname, 0) + 1

    # Preserve any uncaptured positive shapes (e.g. curved arc pipes or micro-segments)
    line_idx = len(objs)
    for s in np.flatnonzero(label > 0).tolist():
        if s in covered_shapes or float(length[s]) < 0.25:
            continue
        s_segs = seg[off[s]:off[s + 1]]
        pls = _polylines_from_segs(s_segs)
        if not pls:
            continue
        sname = "Main" if int(label[s]) == 1 else "Branch"
        for pl in pls:
            rid = f"{stem}:L:{line_idx}"
            objs.append({
                "uid": f"p1:line:{line_idx + 1}",
                "source_id": line_idx + 1,
                "page_number": 1,
                "group": "primary",
                "shape_name": sname,
                "kind": "line",
                "draw_mode": "polyline",
                "closed": False,
                "point_geometry": False,
                "coordinate_system": "display_top_left",
                "vertices": pl,
                "bbox": _bbox_of(pl),
                "vertex_count": len(pl),
                "origin": "openstroke_dataset",
                "edited": False,
                "review_id": rid,
            })
            member_shapes[rid] = [int(s)]
            class_counts[sname] = class_counts.get(sname, 0) + 1
            line_idx += 1

    # Topology fittings (Elbow / Tee / Cross)
    for j, ft in enumerate(decoded.get("fittings") or []):
        sname = str(ft.get("shape_name") or "Elbow")
        pt = ft.get("point") or [0.0, 0.0]
        v = [[round(float(pt[0]), 2), round(float(pt[1]), 2)]]
        rid = f"{stem}:F:{j}"
        objs.append({
            "uid": f"p1:fit:{j + 1}",
            "source_id": line_idx + j + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": sname,
            "kind": "fitting",
            "closed": False,
            "point_geometry": True,
            "coordinate_system": "display_top_left",
            "vertices": v,
            "bbox": _bbox_of(v),
            "vertex_count": 1,
            "origin": "openstroke_dataset",
            "edited": False,
            "review_id": rid,
        })
        class_counts[sname] = class_counts.get(sname, 0) + 1

    meta = {
        "stem": stem,
        "system": "fire",
        "n_objects": len(objs),
        "class_counts": class_counts,
        "member_shapes": member_shapes,
    }
    return objs, meta


def build_plumbing_objects(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    cfg = SYSTEM_CONFIGS["plumbing"]
    ds_dir: Path = cfg["dataset_dir"]
    stem = rec["stem"]
    gt_path = ds_dir / str(rec.get("gt_json") or f"gt/{stem}.json")
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    objs: list[dict[str, Any]] = []
    line_objs: list[dict[str, Any]] = []
    pre_members: dict[str, list[int]] = {}
    missing_member_lines: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}

    for i, ln in enumerate(gt.get("lines") or []):
        vs = ln.get("vertices") or []
        if len(vs) < 2:
            continue
        v_clean = [[round(float(x), 2), round(float(y), 2)] for x, y in vs]
        rid = f"{stem}:L:{i}"
        item: dict[str, Any] = {
            "uid": f"p1:line:{i + 1}",
            "source_id": i + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": "Line",
            "kind": "line",
            "display_family": "pipe",
            "draw_mode": "polyline",
            "closed": False,
            "point_geometry": False,
            "coordinate_system": "display_top_left",
            "vertices": v_clean,
            "bbox": _bbox_of(v_clean),
            "vertex_count": len(v_clean),
            "origin": "openstroke_dataset",
            "edited": False,
            "review_id": rid,
        }
        if ln.get("dn"):
            item["dn"] = list(ln["dn"])
        objs.append(item)
        line_objs.append(item)
        raw_m = ln.get("members")
        if isinstance(raw_m, list) and raw_m:
            pre_members[rid] = sorted(int(m) for m in raw_m)
        else:
            missing_member_lines.append(item)
        class_counts["Line"] = class_counts.get("Line", 0) + 1

    base_id = len(objs)
    for j, ft in enumerate(gt.get("fittings") or []):
        sname = str(ft.get("shape_name") or "Elbow")
        pt = ft.get("point")
        if not pt or len(pt) < 2:
            continue
        v = [[round(float(pt[0]), 2), round(float(pt[1]), 2)]]
        rid = f"{stem}:F:{j}"
        objs.append({
            "uid": f"p1:fit:{j + 1}",
            "source_id": base_id + j + 1,
            "page_number": 1,
            "group": "primary",
            "shape_name": sname,
            "kind": "fitting",
            "display_family": "fitting",
            "closed": False,
            "point_geometry": True,
            "coordinate_system": "display_top_left",
            "vertices": v,
            "bbox": _bbox_of(v),
            "vertex_count": 1,
            "origin": "openstroke_dataset",
            "edited": False,
            "review_id": rid,
        })
        class_counts[sname] = class_counts.get(sname, 0) + 1

    npz_path = ds_dir / rec["npz"]
    member_shapes: dict[str, list[int]] = dict(pre_members)
    if missing_member_lines:
        matched = _match_strokes_to_lines(npz_path, missing_member_lines)
        member_shapes.update(matched)

    plan_regions = gt.get("plan_regions") or []
    plumbing_truth = None
    if plan_regions:
        plumbing_truth = {
            "schema": "viewer/plumbing/1",
            "coordinate_system": "display_top_left",
            "plan_regions": plan_regions,
            "fittings_complete": True,
        }

    meta = {
        "stem": stem,
        "system": "plumbing",
        "n_objects": len(objs),
        "class_counts": class_counts,
        "member_shapes": member_shapes,
        "plan_regions": plan_regions,
    }
    return objs, meta, plumbing_truth


# ---------------------------------------------------------------------------
# AI_Takeoff HTTP Client
# ---------------------------------------------------------------------------

class AITakeoffClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.s = requests.Session()
        # Bypass any system proxy for localhost
        self.s.trust_env = False

    def list_documents(self) -> list[dict[str, Any]]:
        r = self.s.get(f"{self.base_url}/api/documents", timeout=60)
        r.raise_for_status()
        return r.json()

    def list_folder(self, folder_id: int) -> dict[str, Any]:
        r = self.s.get(f"{self.base_url}/api/folders", params={"folder_id": folder_id}, timeout=60)
        r.raise_for_status()
        return r.json()

    def ensure_subfolder(self, name: str, parent_id: int) -> int:
        data = self.list_folder(parent_id)
        for f in data.get("folders") or []:
            if f["name"] == name:
                return int(f["id"])
        r = self.s.post(
            f"{self.base_url}/api/folders",
            json={"name": name, "parent_id": parent_id},
            timeout=60,
        )
        r.raise_for_status()
        return int(r.json()["id"])

    def delete_document(self, doc_id: int) -> None:
        r = self.s.delete(f"{self.base_url}/api/documents/{doc_id}", timeout=120)
        if r.status_code not in (200, 204, 404):
            r.raise_for_status()

    def delete_folder(self, folder_id: int, recursive: bool = True) -> None:
        r = self.s.delete(
            f"{self.base_url}/api/folders/{folder_id}",
            params={"recursive": "true" if recursive else "false"},
            timeout=60,
        )
        if r.status_code not in (200, 204, 404):
            r.raise_for_status()

    def upload_pdf(self, pdf_path: Path, display_name: str, folder_id: int) -> dict[str, Any]:
        with pdf_path.open("rb") as fh:
            r = self.s.post(
                f"{self.base_url}/api/documents",
                files={"file": (display_name, fh, "application/pdf")},
                data={"folder_id": str(folder_id)},
                timeout=600,
            )
        if r.status_code >= 400:
            raise RuntimeError(f"upload {display_name}: {r.status_code} {r.text[:300]}")
        return r.json()

    def import_gt(self, doc_id: int, mode: str, payload: dict[str, Any], replace: bool = True) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        r = self.s.post(
            f"{self.base_url}/api/ground-truths/import",
            params={
                "document_id": doc_id,
                "mode": mode,
                "replace_all_pages": "true" if replace else "false",
            },
            files={"file": ("gt.json", body, "application/json")},
            timeout=600,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"import GT doc={doc_id} mode={mode}: {r.status_code} {r.text[:300]}")
        return r.json()

    def get_current_gt(self, doc_id: int, mode: str, include_pages: bool = False) -> dict[str, Any]:
        r = self.s.get(
            f"{self.base_url}/api/ground-truths/current",
            params={"document_id": doc_id, "mode": mode, "include_pages": "true" if include_pages else "false"},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()

    def get_pages(self, doc_id: int) -> list[dict[str, Any]]:
        r = self.s.get(f"{self.base_url}/api/documents/{doc_id}/pages", timeout=120)
        r.raise_for_status()
        data = r.json()
        return data.get("pages", data) if isinstance(data, dict) else data


def clean_old_dataset_folder(client: AITakeoffClient, root_folder_id: int, preserve_subfolders: set[str]) -> dict[str, int]:
    """Delete legacy unreviewable docs in root_folder_id and legacy subfolders (e.g. 'Chờ review'),
    NEVER touching any document outside root_folder_id's subtree."""
    root_listing = client.list_folder(root_folder_id)
    deleted_docs = 0
    deleted_folders = 0

    # Collect legacy subfolders (anything NOT in preserve_subfolders, e.g. 'Chờ review')
    def _collect_subtree(fid: int) -> tuple[list[int], list[int]]:
        data = client.list_folder(fid)
        d_ids = [int(d["id"]) for d in (data.get("documents") or [])]
        f_ids: list[int] = []
        for sub in data.get("folders") or []:
            sfid = int(sub["id"])
            sd, sf = _collect_subtree(sfid)
            d_ids.extend(sd)
            f_ids.extend(sf)
            f_ids.append(sfid)
        return d_ids, f_ids

    # Delete direct docs in root_folder_id first
    direct_docs = [int(d["id"]) for d in (root_listing.get("documents") or [])]
    sub_docs: list[int] = []
    sub_folders_to_del: list[int] = []
    for sub in root_listing.get("folders") or []:
        sfid = int(sub["id"])
        sname = str(sub["name"])
        if sname in preserve_subfolders:
            continue
        sd, sf = _collect_subtree(sfid)
        sub_docs.extend(sd)
        sub_folders_to_del.extend(sf)
        sub_folders_to_del.append(sfid)

    all_doc_ids = list(dict.fromkeys(direct_docs + sub_docs))
    print(f"[clean-old] Deleting {len(all_doc_ids)} legacy docs and {len(sub_folders_to_del)} legacy subfolders inside folder {root_folder_id}...", flush=True)
    for i, did in enumerate(all_doc_ids, 1):
        client.delete_document(did)
        deleted_docs += 1
        if i % 20 == 0 or i == len(all_doc_ids):
            print(f"  [clean-old] deleted {i}/{len(all_doc_ids)} docs", flush=True)
    for sfid in sub_folders_to_del:
        client.delete_folder(sfid, recursive=True)
        deleted_folders += 1

    return {"deleted_docs": deleted_docs, "deleted_folders": deleted_folders}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Publish OpenStroke datasets to AI_Takeoff Web Dataset/<system>/ folders.")
    ap.add_argument("--systems", nargs="+", default=["hvac", "fire", "plumbing"], choices=("hvac", "fire", "plumbing"))
    ap.add_argument("--dataset-dir", default="", help="Override dataset_dir (only when a single --systems item is given)")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--root-folder", type=int, default=35, help="AI_Takeoff Dataset folder id (default: 35)")
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"))
    ap.add_argument("--aitakeoff-py", default=str(DEFAULT_AITAKEOFF_VENV_PY))
    ap.add_argument("--aitakeoff-db", default=str(DEFAULT_AITAKEOFF_DB))
    ap.add_argument("--aitakeoff-uploads", default=str(DEFAULT_AITAKEOFF_UPLOADS))
    ap.add_argument("--pdf-index", nargs="*", default=[], help="Extra JSON path map files for LAN PDF lookup")
    ap.add_argument("--limit", type=int, default=0, help="Limit pages per system (for pilot verification)")
    ap.add_argument("--stems", nargs="*", help="Only publish specific stems")
    ap.add_argument("--clean-old", action="store_true", help="Remove old unreviewable docs in root-folder & legacy subfolders AFTER staging")
    ap.add_argument("--sync-update", action="store_true", help="Incrementally update Dataset/<SYSTEM>: reuse kept PDFs & refresh GT, upload new stems, delete obsolete stems in that system folder")
    ap.add_argument("--resume", action="store_true", help="Skip stems already present in sync index whose AI_Takeoff doc still exists")
    ap.add_argument("--stage-only", action="store_true", help="Only stage 1-page PDFs and verify dimensions; do not upload")
    ap.add_argument("--dry-run", action="store_true", help="Resolve PDFs & count objects without modifying AI_Takeoff")
    ap.add_argument("--delay", type=float, default=0.05, help="Polite delay (seconds) between uploads")
    args = ap.parse_args()

    if args.dataset_dir:
        if len(args.systems) != 1:
            raise SystemExit("[ERROR] --dataset-dir can only be used with a single --systems value.")
        ds_override = Path(args.dataset_dir).resolve()
        SYSTEM_CONFIGS[args.systems[0]]["dataset_dir"] = ds_override
        SYSTEM_CONFIGS[args.systems[0]]["gt_name"] = f"openstroke_{args.systems[0]}_{ds_override.name}"

    sync_dir = Path(args.sync_dir)
    stage_root = sync_dir / "staged_pdfs"
    exported_root = sync_dir / "exported"
    sync_dir.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    exported_root.mkdir(parents=True, exist_ok=True)

    # Load any extra PDF index maps + auto-detect known cached maps
    extra_paths = [Path(p) for p in args.pdf_index]
    auto_exact = sync_dir / "pdf_sources_exact.json"
    if auto_exact.is_file() and auto_exact not in extra_paths:
        extra_paths.append(auto_exact)
    stem_override: dict[str, str] = {}
    for p in extra_paths:
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and all(isinstance(v, str) and ":" in k for k, v in list(d.items())[:5]):
                    stem_override.update(d)
            except Exception:
                pass

    by_sha, by_name = build_pdf_resolver(
        Path(args.aitakeoff_db),
        Path(args.aitakeoff_uploads),
        extra_paths,
    )
    exist_cache: dict[str, bool] = {}

    # Step 1: Collect records & resolve source PDFs for all requested systems
    plan_by_sys: dict[str, list[dict[str, Any]]] = {}
    extract_tasks: list[dict[str, Any]] = []
    missing_all: list[tuple[str, str, str]] = []

    stems_filter = set(args.stems or [])
    for sys_name in args.systems:
        recs = load_dataset_records(sys_name)
        if stems_filter:
            recs = [r for r in recs if r["stem"] in stems_filter]
        if args.limit > 0:
            recs = recs[: args.limit]
        plan_by_sys[sys_name] = recs
        for r in recs:
            out_pdf = stage_root / sys_name / f"{r['stem']}.pdf"
            src_pdf = resolve_pdf_for_record(sys_name, r, by_sha, by_name, stem_override, exist_cache)
            src_page = int(r.get("page_number") or r.get("page") or 1)
            if src_pdf is None and out_pdf.is_file():
                # Fallback to already-staged single-page PDF (e.g. HVAC vw_* after original cleanup)
                src_pdf = out_pdf
                src_page = 1
            if src_pdf is None:
                missing_all.append((sys_name, r["stem"], str(r.get("filename") or r.get("pdf") or "")))
                continue
            r["_src_pdf"] = str(src_pdf)
            r["_staged_pdf"] = str(out_pdf)
            extract_tasks.append({
                "stem": f"{sys_name}:{r['stem']}",
                "src": str(src_pdf),
                "page_number": src_page,
                "out": str(out_pdf),
                "subject": f"openstroke_dataset:{sys_name}:{r['stem']}",
            })

    for sys_name, recs in plan_by_sys.items():
        ok_n = sum(1 for r in recs if "_src_pdf" in r)
        print(f"[resolve] {sys_name.upper():8s}: {ok_n}/{len(recs)} source PDFs resolved", flush=True)
    if missing_all:
        print(f"[ERROR] {len(missing_all)} missing source PDFs! First 10:", flush=True)
        for m in missing_all[:10]:
            print("  MISS:", m, flush=True)
        raise SystemExit(2)

    if args.dry_run:
        print("[dry-run] Resolution succeeded 100%. Exiting before staging/upload.", flush=True)
        return

    # Step 2: STAGE ALL SINGLE-PAGE PDFs FIRST (CRITICAL BEFORE ANY --clean-old DELETION!)
    print(f"\n[stage] Extracting {len(extract_tasks)} single-page PDFs via {args.aitakeoff_py}...", flush=True)
    spec_path = sync_dir / "_extract_spec.json"
    report_path = sync_dir / "_extract_report.json"
    spec_path.write_text(json.dumps(extract_tasks, ensure_ascii=False), encoding="utf-8")
    helper = Path(__file__).resolve().parent / "_extract_single_page_pdf.py"
    t0 = time.perf_counter()
    subprocess.run([args.aitakeoff_py, str(helper), str(spec_path), str(report_path)], check=True)
    ext_report = json.loads(report_path.read_text(encoding="utf-8"))
    print(f"[stage] Finished in {time.perf_counter() - t0:.1f}s", flush=True)

    # Verify 100% staged & check page dimensions vs .npz
    stage_errors = []
    dim_mismatches = []
    for sys_name, recs in plan_by_sys.items():
        ds_dir = Path(SYSTEM_CONFIGS[sys_name]["dataset_dir"])
        for r in recs:
            key = f"{sys_name}:{r['stem']}"
            info = ext_report.get(key) or {"error": "missing from extract report"}
            if "error" in info or int(info.get("page_count") or 0) != 1:
                stage_errors.append((key, info))
                continue
            r["_pdf_info"] = info
            ps = _npz_page_size(ds_dir / r["npz"])
            if ps is not None:
                dw = abs(ps[0] - float(info["width"]))
                dh = abs(ps[1] - float(info["height"]))
                if dw > 3.0 or dh > 3.0:
                    dim_mismatches.append((key, ps, (info["width"], info["height"]), info["rotation"]))

    if stage_errors:
        print(f"[ERROR] {len(stage_errors)} staging failures! Aborting BEFORE any deletion/upload:", flush=True)
        for e in stage_errors[:10]:
            print(" ", e, flush=True)
        raise SystemExit(3)

    print(f"[stage] Verified {len(extract_tasks)}/{len(extract_tasks)} single-page PDFs (dim mismatches > 3pt: {len(dim_mismatches)})", flush=True)
    for dm in dim_mismatches[:10]:
        print("  DIM NOTE:", dm, flush=True)

    if args.stage_only:
        print("[stage-only] All single-page PDFs staged and verified. Stopping.", flush=True)
        return

    # Step 3: Connect to AI_Takeoff HTTP API & verify zero SHA256 collisions with outside documents
    client = AITakeoffClient(args.url)
    existing_docs = client.list_documents()
    # Find all folder IDs currently inside root_folder subtree
    root_tree_fids: set[int] = {args.root_folder}

    def _gather_fids(fid: int) -> None:
        d = client.list_folder(fid)
        for sf in d.get("folders") or []:
            sfid = int(sf["id"])
            root_tree_fids.add(sfid)
            _gather_fids(sfid)

    _gather_fids(args.root_folder)
    outside_sha = {
        str(d["sha256"]): (int(d["id"]), d.get("folder_id"), d.get("filename"))
        for d in existing_docs
        if d.get("folder_id") not in root_tree_fids and d.get("origin") != "remote"
    }
    collisions = []
    for sys_name, recs in plan_by_sys.items():
        for r in recs:
            sha = str(r["_pdf_info"]["sha256"])
            if sha in outside_sha:
                collisions.append((sys_name, r["stem"], outside_sha[sha]))
    if collisions:
        print(f"[ERROR] {len(collisions)} SHA256 collisions with existing documents outside Dataset folder! Aborting:", flush=True)
        for c in collisions[:10]:
            print(" ", c, flush=True)
        raise SystemExit(4)
    print(f"[safety] Zero SHA256 collisions across {len(outside_sha)} outside documents.", flush=True)

    # Step 4: Clean legacy docs in Dataset (35) & Chờ review (36) ONLY AFTER staging succeeded 100%!
    if args.clean_old:
        if args.limit > 0 or stems_filter:
            raise SystemExit("[ERROR] Refusing --clean-old with --limit or --stems (only run --clean-old on full publish!).")
        res = clean_old_dataset_folder(client, args.root_folder, preserve_subfolders={"HVAC", "FIRE", "PLUMBING"})
        print(f"[clean-old] Done: {res}", flush=True)
        # Refresh doc list
        existing_docs = client.list_documents()

    existing_doc_ids = {int(d["id"]) for d in existing_docs}

    # Step 5: Create Dataset/<SYSTEM> folders & upload + import GT per page
    if args.sync_update and (args.limit > 0 or stems_filter):
        raise SystemExit("[ERROR] Refusing --sync-update with --limit or --stems (only run --sync-update on full system sync!).")

    existing_docs_by_id = {int(d["id"]): d for d in existing_docs}
    overall_summary: dict[str, Any] = {}
    for sys_name in args.systems:
        cfg = SYSTEM_CONFIGS[sys_name]
        recs = plan_by_sys[sys_name]
        folder_id = client.ensure_subfolder(cfg["folder_name"], args.root_folder)
        has_negs = any(str(r.get("kind") or "pos").lower().startswith("neg") for r in recs)
        neg_folder_id = client.ensure_subfolder("Negative", folder_id) if has_negs else folder_id
        print(f"\n=== Publishing {sys_name.upper()} -> Dataset/{cfg['folder_name']} (folder_id={folder_id}, neg_folder_id={neg_folder_id}, {len(recs)} pages) ===", flush=True)

        idx_path = sync_dir / f"{sys_name}_index.json"
        existing_index: dict[str, dict[str, Any]] = {}
        if (args.resume or args.sync_update) and idx_path.is_file():
            old_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for row in old_idx.get("pages") or []:
                did = int(row.get("document_id") or 0)
                if did in existing_doc_ids:
                    existing_index[str(row["stem"])] = row

        # In --sync-update mode, record all docs currently inside this system's folder tree
        # so obsolete stems are cleanly removed once every new/kept page is published.
        sys_current_doc_ids: set[int] = set()
        if args.sync_update:
            for fid in dict.fromkeys([folder_id, neg_folder_id]):
                listing = client.list_folder(fid)
                for doc_entry in listing.get("documents") or []:
                    sys_current_doc_ids.add(int(doc_entry["id"]))

        sys_export_dir = exported_root / sys_name
        sys_export_dir.mkdir(parents=True, exist_ok=True)

        pages_index: list[dict[str, Any]] = []
        kept_doc_ids: set[int] = set()
        uploaded_n = 0
        reused_n = 0
        skipped_n = 0
        deleted_n = 0
        total_objs = 0
        t_sys = time.perf_counter()

        for k, r in enumerate(recs, 1):
            stem = str(r["stem"])
            if args.resume and not args.sync_update and stem in existing_index:
                pages_index.append(existing_index[stem])
                total_objs += int(existing_index[stem].get("n_objects") or 0)
                skipped_n += 1
                continue

            pdf_info = r["_pdf_info"]
            plumbing_truth = None
            if sys_name == "hvac":
                objs, meta = build_hvac_objects(r)
            elif sys_name == "fire":
                objs, meta = build_fire_objects(r)
            elif sys_name == "plumbing":
                objs, meta, plumbing_truth = build_plumbing_objects(r)
            else:
                raise ValueError(sys_name)

            disp_name = make_display_filename(r)
            staged_pdf = Path(r["_staged_pdf"])
            kind = str(r.get("kind") or "pos")
            target_fid = neg_folder_id if kind.lower().startswith("neg") else folder_id

            doc_id: int | None = None
            if args.sync_update and stem in existing_index:
                prev = existing_index[stem]
                prev_did = int(prev.get("document_id") or 0)
                prev_doc = existing_docs_by_id.get(prev_did)
                if (
                    prev_doc is not None
                    and int(prev_doc.get("folder_id") or -1) == target_fid
                    and str(prev_doc.get("filename") or "") == disp_name
                ):
                    doc_id = prev_did
                    reused_n += 1

            if doc_id is None:
                doc = client.upload_pdf(staged_pdf, disp_name, target_fid)
                doc_id = int(doc["id"])
                uploaded_n += 1

            kept_doc_ids.add(doc_id)

            split = str(r.get("split") or "train")
            note_bits = [
                f"OpenStroke {sys_name.upper()} canonical GT",
                f"stem={stem}",
                f"split={split}",
                f"source={r.get('source', 'gt')}",
            ]
            if kind.startswith("neg"):
                note_bits.append("NEGATIVE PAGE (0 target objects)")
            page_payload: dict[str, Any] = {
                "page_number": 1,
                "page_width": float(pdf_info["width"]),
                "page_height": float(pdf_info["height"]),
                "drawing_name": f"{stem} ({r.get('filename') or r.get('pdf') or ''}, p.{r.get('page_number') or r.get('page') or 1})",
                "objects": objs,
            }
            if plumbing_truth is not None:
                page_payload["plumbing_truth"] = plumbing_truth

            gt_payload = {
                "name": cfg["gt_name"],
                "note": " | ".join(note_bits),
                "pages": [page_payload],
            }
            gt_res = client.import_gt(doc_id, cfg["mode"], gt_payload, replace=True)

            # Persist exact exported snapshot for lossless sync-back
            export_snap = {
                "stem": stem,
                "system": sys_name,
                "mode": cfg["mode"],
                "split": split,
                "kind": kind,
                "source_dataset": str(cfg["dataset_dir"]),
                "npz": str(r["npz"]),
                "document_id": doc_id,
                "ground_truth_id": int(gt_res["id"]),
                "exported_updated_at": str(gt_res.get("updated_at") or ""),
                "page_width": float(pdf_info["width"]),
                "page_height": float(pdf_info["height"]),
                "objects": objs,
                "member_shapes": meta.get("member_shapes") or {},
                "plan_regions": meta.get("plan_regions") or [],
            }
            (sys_export_dir / f"{stem}.json").write_text(
                json.dumps(export_snap, ensure_ascii=False), encoding="utf-8"
            )

            pages_index.append({
                "stem": stem,
                "split": split,
                "kind": kind,
                "source": str(r.get("source") or ""),
                "orig_filename": str(r.get("filename") or r.get("pdf") or ""),
                "orig_page_number": int(r.get("page_number") or r.get("page") or 1),
                "display_filename": disp_name,
                "document_id": doc_id,
                "folder_id": target_fid,
                "ground_truth_id": int(gt_res["id"]),
                "exported_updated_at": str(gt_res.get("updated_at") or ""),
                "staged_sha256": str(pdf_info["sha256"]),
                "page_width": float(pdf_info["width"]),
                "page_height": float(pdf_info["height"]),
                "n_objects": len(objs),
                "class_counts": meta["class_counts"],
                "npz": str(r["npz"]),
                "export_file": f"exported/{sys_name}/{stem}.json",
            })
            total_objs += len(objs)

            if k % 25 == 0 or k == len(recs):
                # Incremental checkpoint save so --resume is always safe
                idx_path.write_text(
                    json.dumps(
                        {
                            "system": sys_name,
                            "mode": cfg["mode"],
                            "url": args.url,
                            "root_folder_id": args.root_folder,
                            "folder_id": folder_id,
                            "folder_name": cfg["folder_name"],
                            "source_dataset": str(cfg["dataset_dir"]),
                            "gt_name": cfg["gt_name"],
                            "n_pages": len(pages_index),
                            "pages": pages_index,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                elapsed = time.perf_counter() - t_sys
                rate = k / max(elapsed, 1e-3)
                print(
                    f"  [{sys_name.upper()}] {k}/{len(recs)} (uploaded={uploaded_n}, reused={reused_n}, skipped={skipped_n}, objs={total_objs}, {rate:.1f} p/s)",
                    flush=True,
                )

            if args.delay > 0:
                time.sleep(args.delay)

        if args.sync_update:
            obsolete_ids = sorted(sys_current_doc_ids - kept_doc_ids)
            if obsolete_ids:
                print(f"  [{sys_name.upper()}] Removing {len(obsolete_ids)} obsolete docs from Dataset/{cfg['folder_name']}...", flush=True)
                for did in obsolete_ids:
                    client.delete_document(did)
                    deleted_n += 1

        overall_summary[sys_name] = {
            "folder_id": folder_id,
            "pages": len(pages_index),
            "uploaded": uploaded_n,
            "reused": reused_n,
            "skipped": skipped_n,
            "deleted_obsolete": deleted_n,
            "total_objects": total_objs,
            "seconds": round(time.perf_counter() - t_sys, 1),
        }

    print("\n=== PUBLISH SUMMARY ===", flush=True)
    print(json.dumps(overall_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
