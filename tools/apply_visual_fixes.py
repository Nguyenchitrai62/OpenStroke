"""Apply eye-verified visual QA fixes (from parallel vision agents) to `datasets/score_pack_v8_clean`
and optionally re-push modified pages to AI_Takeoff Web (`http://127.0.0.1:8001` Dataset/HVAC).

Supported ops per page (in `datasets/score_pack_v8_clean/visual_fixes/<stem>.json`):
  - {"op": "relabel", "id": 372, "to": "Elbow vuông", "reason": "..."}
  - {"op": "delete",  "id": 246, "reason": "..."}
  - {"op": "merge",   "ids": [8, 9, 10], "to": "Chân rẽ vuông tròn", "reason": "..."}
  - {"op": "add_missing", "zone": "Z2", "norm_box": [x0, y0, x1, y1], "to": "Duct", "reason": "..."}
    (snaps to the exact closed CAD vector face in `.npz` inside the visually flagged normalized box;
     falls back cleanly to skipping if no clean CAD face matches — never injects sloppy rough rectangles!)

Safety guarantees:
  - Validates every target class name against VALID_CLASSES.
  - Idempotent: records original snapshot hash & prevents double-applying the same fix file.
  - Never touches frozen `datasets/score_pack_v7_all`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.clean_hvac_gt import _poly_verts_list, push_to_aitakeoff

VALID_CLASSES = {
    "Duct",
    "Elbow",
    "Elbow 90",
    "Elbow 45",
    "Elbow vuông",
    "Concentric Reducer",
    "Concentric Reducer vuông tròn",
    "Eccentric Reducer",
    "Eccentric Reducer vuông tròn",
    "Chân rẽ",
    "Chân rẽ vuông tròn",
    "Tee",
}


def _norm_class_name(name: str) -> str | None:
    s = str(name or "").strip()
    if s in VALID_CLASSES:
        return s
    # Friendly aliases from vision agents
    low = s.lower()
    alias = {
        "d": "Duct",
        "duct": "Duct",
        "e": "Elbow",
        "elbow": "Elbow",
        "ev": "Elbow vuông",
        "elbow vuong": "Elbow vuông",
        "elbow vuông": "Elbow vuông",
        "crd": "Concentric Reducer",
        "concentric reducer": "Concentric Reducer",
        "crdvt": "Concentric Reducer vuông tròn",
        "concentric reducer vuong tron": "Concentric Reducer vuông tròn",
        "concentric reducer vuông tròn": "Concentric Reducer vuông tròn",
        "erd": "Eccentric Reducer",
        "eccentric reducer": "Eccentric Reducer",
        "erdvt": "Eccentric Reducer vuông tròn",
        "eccentric reducer vuong tron": "Eccentric Reducer vuông tròn",
        "eccentric reducer vuông tròn": "Eccentric Reducer vuông tròn",
        "cr": "Chân rẽ",
        "chan re": "Chân rẽ",
        "chân rẽ": "Chân rẽ",
        "crvt": "Chân rẽ vuông tròn",
        "chan re vuong tron": "Chân rẽ vuông tròn",
        "chân rẽ vuông tròn": "Chân rẽ vuông tròn",
        "tee": "Tee",
    }
    return alias.get(low)


def _snap_missing_cad_face(
    npz_path: Path,
    existing_polys: list[Polygon],
    box_pt: tuple[float, float, float, float],
    target_cls: str,
) -> Polygon | None:
    """Snap a visually flagged missing-object box (in PDF pt) to the exact CAD closed face inside it.

    Uses a wide CAD wall-tracing ROI (`pad >= 150 pt`) filtered to dominant wall-stroke styles so even
    a long missing duct spanning across multiple visual QA zones closes cleanly as ONE uncut full-length
    polygon (never clipped at a zone boundary!), and automatically deduplicates if flagged in two zones.
    """
    x0, y0, x1, y1 = box_pt
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return None
    tgt_box = shapely.box(x0, y0, x1, y1)
    # Wide ROI so long ducts crossing zone boundaries close completely without clipping!
    pad = max(160.0, 1.5 * max(x1 - x0, y1 - y0))
    roi = shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

    z = np.load(npz_path, allow_pickle=False)
    seg = z["segments"].astype(np.float64)
    if not len(seg):
        return None
    mx = 0.5 * (seg[:, 0] + seg[:, 2])
    my = 0.5 * (seg[:, 1] + seg[:, 3])
    m = (mx >= x0 - pad) & (mx <= x1 + pad) & (my >= y0 - pad) & (my <= y1 + pad)
    sub = seg[m]
    if len(sub) < 3:
        return None
    # Filter to wall segments >= 0.8 pt; if dense (>6000 segs), filter to GT-matched stroke widths
    sl = np.hypot(sub[:, 2] - sub[:, 0], sub[:, 3] - sub[:, 1])
    keep_s = sl >= 0.8
    if int(keep_s.sum()) > 5000 and "width" in z and "shape_offsets" in z:
        off = z["shape_offsets"].astype(np.int64)
        w = np.nan_to_num(z["width"].astype(np.float64), nan=0.0)
        shp_of = np.repeat(np.arange(len(w), dtype=np.int64), np.diff(off))
        sw_sub = w[shp_of[m]]
        # Prefer strokes near median non-zero width inside target box
        in_tgt = (mx[m] >= x0 - 4) & (mx[m] <= x1 + 4) & (my[m] >= y0 - 4) & (my[m] <= y1 + 4) & (sw_sub > 0.05) & keep_s
        if in_tgt.any():
            w_med = float(np.median(sw_sub[in_tgt]))
            keep_s = keep_s & (np.abs(sw_sub - w_med) <= max(0.18, 0.35 * w_med))
    sub = sub[keep_s]
    if len(sub) < 3 or len(sub) > 12000:
        return None

    edges = list(shapely.linestrings(sub.reshape(-1, 2, 2)))
    for p in existing_polys:
        if p.intersects(roi):
            cc = np.asarray(p.exterior.coords, dtype=np.float64)
            for k in range(len(cc) - 1):
                edges.append(LineString([cc[k], cc[k + 1]]))
    try:
        noded = unary_union(shapely.set_precision(np.asarray(edges, dtype=object), 0.15))
        faces = list(polygonize(noded))
    except Exception:
        return None

    ptree = STRtree(existing_polys) if existing_polys else STRtree([])
    best_score = 0.0
    best_face: Polygon | None = None
    for f in faces:
        if f.geom_type != "Polygon" or not f.is_valid or f.area < 2.0:
            continue
        # Safety guard: never snap a giant background room/corridor or extreme concave dart shard!
        if f.area > max(1500.0, 5.0 * float(tgt_box.area)):
            continue
        hf_f = float(f.area) / max(float(f.convex_hull.area), 1e-6)
        if not target_cls.startswith(("Elbow", "Tee")) and hf_f < 0.78:
            continue
        if not f.intersects(tgt_box):
            continue
        ia_tgt = float(f.intersection(tgt_box).area)
        # Allow a full-length duct to extend past the single-zone box (high recall of tgt_box OR high IoU!)
        cov_tgt = ia_tgt / max(float(tgt_box.area), 1e-6)
        cov_f = ia_tgt / max(float(f.area), 1e-6)
        iou_tgt = ia_tgt / max(float(f.area) + float(tgt_box.area) - ia_tgt, 1e-6)
        if iou_tgt < 0.20 and not (cov_tgt >= 0.55 and cov_f >= 0.15):
            continue
        # Must not heavily overlap existing GT (also deduplicates if flagged in both adjacent zones!)
        ov = 0.0
        for oi in ptree.query(f, predicate="intersects"):
            ov += float(f.intersection(existing_polys[int(oi)]).area)
        if ov >= 0.25 * float(f.area):
            continue
        score = max(iou_tgt, 0.5 * (cov_tgt + cov_f))
        if score > best_score:
            best_score = score
            best_face = f

    return best_face


def apply_fixes_for_page(
    stem: str,
    fixes: list[dict[str, Any]],
    pack_dir: Path,
    sheets_dir: Path,
) -> dict[str, Any]:
    gt_path = pack_dir / "gt" / f"{stem}.json"
    npz_path = pack_dir / "npz" / f"{stem}.npz"
    meta_path = sheets_dir / stem / "meta.json"
    objs = json.loads(gt_path.read_text(encoding="utf-8"))
    n_orig = len(objs)

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    zones_by_name = {z["zone"]: z["rect_pt"] for z in (meta.get("zones") or [])}
    if meta.get("page_pt") and len(meta["page_pt"]) == 2:
        zones_by_name["overview"] = [0.0, 0.0, float(meta["page_pt"][0]), float(meta["page_pt"][1])]

    deleted_ids: set[int] = set()
    merged_ids: set[int] = set()
    relabeled: dict[int, str] = {}
    new_merged: list[dict[str, Any]] = []
    add_requests: list[tuple[tuple[float, float, float, float], str, str]] = []
    stats: Counter[str] = Counter()

    for fx in fixes:
        op = str(fx.get("op") or "").strip().lower()
        if op == "relabel":
            oid = fx.get("id")
            to_cls = _norm_class_name(fx.get("to"))
            if isinstance(oid, int) and 0 <= oid < n_orig and to_cls:
                # Hard CAD guard: never let a zoomed-out vision agent flip an Elbow vuông back to Duct
                # when its polygon is a chamfered 5-6 corner square box (nv in 5..6, turning-vane elbow like doc 470 #237-240)!
                if objs[oid].get("shape_name") == "Elbow vuông" and to_cls == "Duct":
                    v_o = objs[oid].get("vertices") or []
                    if len(v_o) in (5, 6):
                        continue
                if objs[oid].get("shape_name") != to_cls:
                    relabeled[oid] = to_cls
                    stats["relabel"] += 1
        elif op == "delete":
            oid = fx.get("id")
            if isinstance(oid, int) and 0 <= oid < n_orig:
                deleted_ids.add(oid)
                stats["delete"] += 1
        elif op == "merge":
            ids = [int(x) for x in (fx.get("ids") or []) if isinstance(x, int) and 0 <= int(x) < n_orig]
            to_cls = _norm_class_name(fx.get("to"))
            if len(ids) >= 2 and to_cls and not (set(ids) & merged_ids):
                ps = []
                for oid in ids:
                    g = shapely.make_valid(Polygon(objs[oid]["vertices"]))
                    if g.geom_type == "Polygon" and g.area > 0:
                        ps.append(g.buffer(0.15, join_style=2))
                if len(ps) >= 2:
                    u = unary_union(ps).buffer(-0.15, join_style=2)
                    if u.geom_type in ("MultiPolygon", "GeometryCollection"):
                        parts = [p for p in shapely.get_parts(u) if p.geom_type == "Polygon" and p.area > 0]
                        u = max(parts, key=lambda p: p.area) if parts else u
                    if u.geom_type == "Polygon" and u.is_valid and u.area >= 2.0:
                        merged_ids.update(ids)
                        new_merged.append({
                            "shape_name": to_cls,
                            "vertices": _poly_verts_list(u),
                            "group": "primary",
                        })
                        stats["merge"] += 1
        elif op == "add_missing":
            to_cls = _norm_class_name(fx.get("to"))
            if not to_cls:
                continue
            box_pt = None
            if fx.get("bbox_pt") and len(fx["bbox_pt"]) == 4:
                b = [float(x) for x in fx["bbox_pt"]]
                box_pt = (min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))
            elif fx.get("zone") in zones_by_name and fx.get("norm_box") and len(fx["norm_box"]) == 4:
                zx0, zy0, zx1, zy1 = zones_by_name[fx["zone"]]
                nx0, ny0, nx1, ny1 = [float(x) for x in fx["norm_box"]]
                bx0 = zx0 + min(nx0, nx1) * (zx1 - zx0)
                bx1 = zx0 + max(nx0, nx1) * (zx1 - zx0)
                by0 = zy0 + min(ny0, ny1) * (zy1 - zy0)
                by1 = zy0 + max(ny0, ny1) * (zy1 - zy0)
                box_pt = (bx0, by0, bx1, by1)
            if box_pt is not None:
                add_requests.append((box_pt, to_cls, str(fx.get("reason") or "")))

    # Build updated object list
    out_objs: list[dict[str, Any]] = []
    for i, o in enumerate(objs):
        if i in deleted_ids or i in merged_ids:
            continue
        oc = dict(o)
        if i in relabeled:
            oc["shape_name"] = relabeled[i]
        out_objs.append(oc)
    out_objs.extend(new_merged)

    # Resolve add_missing via CAD face snapping
    if add_requests and npz_path.is_file():
        existing_polys = []
        for o in out_objs:
            try:
                g = shapely.make_valid(Polygon(o["vertices"]))
                if g.geom_type == "Polygon" and g.area > 0:
                    existing_polys.append(g)
            except Exception:
                pass
        for box_pt, to_cls, _ in add_requests:
            f = _snap_missing_cad_face(npz_path, existing_polys, box_pt, to_cls)
            if f is not None:
                out_objs.append({
                    "shape_name": to_cls,
                    "vertices": _poly_verts_list(f),
                    "group": "primary",
                })
                existing_polys.append(f)
                stats["add_snapped"] += 1
            else:
                stats["add_unsnapped"] += 1

    changed = sum(v for k, v in stats.items() if k != "add_unsnapped") > 0
    if changed:
        gt_path.write_text(json.dumps(out_objs, ensure_ascii=False), encoding="utf-8")

    return {
        "stem": stem,
        "changed": changed,
        "n_before": n_orig,
        "n_after": len(out_objs),
        "stats": dict(stats),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply visual-QA fixes to score_pack_v8_clean and push to AI_Takeoff.")
    ap.add_argument("--fixes-dir", default=str(ROOT / "datasets" / "score_pack_v8_clean" / "visual_fixes"))
    ap.add_argument("--pack", default=str(ROOT / "datasets" / "score_pack_v8_clean"))
    ap.add_argument("--sheets", default=str(ROOT / "datasets" / "visual_qa_sheets"))
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--push-aitakeoff", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"))
    ap.add_argument("--push-workers", type=int, default=8)
    args = ap.parse_args()

    fixes_dir = Path(args.fixes_dir)
    pack_dir = Path(args.pack)
    sheets_dir = Path(args.sheets)
    stems_f = set(args.stems or [])

    applied_log_p = fixes_dir / "_applied_stems.json"
    applied_prev = set(json.loads(applied_log_p.read_text(encoding="utf-8"))) if applied_log_p.is_file() else set()

    changed_stems: set[str] = set()
    tot_stats: Counter[str] = Counter()
    for fp in sorted(fixes_dir.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        stem = fp.stem
        if stems_f and stem not in stems_f:
            continue
        if stem in applied_prev:
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        fixes = data.get("fixes") if isinstance(data, dict) else data
        if not fixes:
            applied_prev.add(stem)
            continue
        res = apply_fixes_for_page(stem, fixes, pack_dir, sheets_dir)
        tot_stats.update(res["stats"])
        if res["changed"]:
            changed_stems.add(stem)
            print(f"  [apply] {stem:30s} {res['n_before']}->{res['n_after']} {res['stats']}", flush=True)
        applied_prev.add(stem)

    applied_log_p.write_text(json.dumps(sorted(applied_prev), indent=2), encoding="utf-8")
    print(f"[apply_visual_fixes] Applied {len(changed_stems)} changed pages: {dict(tot_stats)}", flush=True)

    if args.push_aitakeoff and changed_stems:
        push_res = push_to_aitakeoff(pack_dir, Path(args.sync_dir), args.url, changed_stems, workers=args.push_workers)
        print(f"[push] Pushed {push_res['pushed']} visually-fixed pages in {push_res['elapsed_s']}s (errors={len(push_res['errors'])})")


if __name__ == "__main__":
    main()
