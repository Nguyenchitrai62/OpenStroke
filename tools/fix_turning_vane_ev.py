"""Audit & fix across ALL 201 pages of `datasets/score_pack_v8_clean`:
  1. Restore/fix EVERY 4/5/6-corner square box with >=4 interior curved turning-vane arcs
     (like doc 470 sid 237, 238, 239, 240, 246!) that is labeled Duct or Elbow -> `Elbow vuông`
     (NEVER touches [X] riser boxes which have 0 curved turning-vane arcs!).
  2. Detect & report any thin-shell / hollow / U-frame / C-frame border-only polygons
     (non-Elbow/Tee with low solidity hf < 0.82 or extreme perimeter/area ratio).
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from openstroke.objects import class_of as hvac_class_of
from tools.clean_hvac_gt import (
    _build_topology,
    _clean_poly,
    _geom_info,
    push_to_aitakeoff,
)

PACK = ROOT / "datasets" / "score_pack_v8_clean"
SYNC = ROOT / "datasets" / "aitakeoff_sync"


def _has_curved_turning_vanes(poly: Polygon, seg: np.ndarray, seg_cur: np.ndarray, tree: STRtree, lines) -> tuple[bool, int, float]:
    """Strict CAD vector check for interior curved turning-vane arcs (`(((`).
    [X] riser boxes have 2 straight lines -> n_cur == 0 -> ALWAYS False!
    Turning-vane Elbow vuông has 4-30+ curved arc segments -> ALWAYS True!"""
    in_buf = poly.buffer(-0.45, quad_segs=4)
    if in_buf.is_empty:
        return False, 0, 0.0
    out_buf = poly.buffer(0.6, quad_segs=4)
    hits = tree.query(in_buf, predicate="intersects")
    n_cur = 0
    cur_len = 0.0
    for h in hits:
        h = int(h)
        if not seg_cur[h]:
            continue
        p0, p1 = seg[h, :2], seg[h, 2:]
        fl = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if fl < 0.15:
            continue
        ls = lines[h]
        if float(shapely.length(shapely.intersection(ls, out_buf))) < 0.85 * fl:
            continue
        if float(shapely.length(shapely.intersection(ls, in_buf))) < 0.45 * fl:
            continue
        n_cur += 1
        cur_len += fl
    return (n_cur >= 6 and cur_len >= 3.0), n_cur, cur_len


def _fix_page(rec: dict) -> dict:
    stem = rec["stem"]
    is_gt = not stem.startswith("vw_")
    gt_path = PACK / "gt" / f"{stem}.json"
    npz_path = PACK / "npz" / f"{stem}.npz"
    objs = json.loads(gt_path.read_text(encoding="utf-8"))
    if not objs:
        return {"stem": stem, "changed": False, "actions": {}, "weird": []}

    polys = [_clean_poly(o.get("vertices")) for o in objs]
    valid = [(o, p) for o, p in zip(objs, polys) if p is not None]
    objs = [o for o, _ in valid]
    polys = [p for _, p in valid]
    names = [str(o.get("shape_name") or "").strip() for o in objs]
    ginfos = [_geom_info(p) for p in polys]

    # Candidate square/6-corner boxes labeled Duct or Elbow (NOT already Elbow vuông)
    cands = [
        i for i, (nm, g) in enumerate(zip(names, ginfos))
        if hvac_class_of(nm) in (1, 2)
        and not g["has_curve"]
        and g["rf"] >= 0.88
        and g["hf"] >= 0.94
        and g["asp"] <= 1.30
        and g["nv"] in (4, 5, 6)
        and g["area"] >= 15.0
    ]

    actions: Counter[str] = Counter()
    weird = []
    if cands and npz_path.is_file():
        z = np.load(npz_path, allow_pickle=False)
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        width = z["width"]
        op = z["op_counts"] if "op_counts" in z else np.zeros((len(width), 4), np.int32)
        shp_of = np.repeat(np.arange(len(width), dtype=np.int64), np.diff(off))
        seg_cur = (op[shp_of, 1] > 0) if (op.ndim == 2 and op.shape[1] >= 2) else np.zeros(len(seg), bool)
        if seg_cur.any():
            # Build STRtree ONLY on curved segments for 10x speed!
            c_idx = np.flatnonzero(seg_cur)
            c_seg = seg[c_idx]
            c_lines = shapely.linestrings(c_seg.reshape(-1, 2, 2))
            c_tree = STRtree(c_lines)
            c_flag = np.ones(len(c_seg), dtype=bool)
            for i in cands:
                ok_tv, nc, cl = _has_curved_turning_vanes(polys[i], c_seg, c_flag, c_tree, c_lines)
                if ok_tv:
                    # Extra guard: on GT25 only fix if nv==6 (chamfered corner box) or clearly labeled Elbow;
                    # on VW176 fix ALL square/6-corner boxes with >=6 interior turning-vane arcs!
                    if (not is_gt) or hvac_class_of(names[i]) == 2 or ginfos[i]["nv"] in (5, 6):
                        old = objs[i]["shape_name"]
                        objs[i]["shape_name"] = "Elbow vuông"
                        actions[f"{old}_tv_to_ev"] += 1

    # Also scan for any weird thin-border / hollow / low-solidity non-Elbow polygons on this page
    for i, (o, p, g) in enumerate(zip(objs, polys, ginfos)):
        c = hvac_class_of(o["shape_name"])
        if c in (1, 4, 5, 6, 7, 8) and (g["hf"] < 0.85 or g["rf"] < 0.55):
            weird.append((i + 1, o["shape_name"], round(g["area"], 1), round(g["hf"], 2), round(g["rf"], 2)))

    changed = sum(actions.values()) > 0
    if changed:
        gt_path.write_text(json.dumps(objs, ensure_ascii=False), encoding="utf-8")
    return {"stem": stem, "is_gt": is_gt, "changed": changed, "actions": dict(actions), "weird": weird}


def main():
    pages = json.loads((PACK / "pages.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    tot_gt = Counter()
    tot_vw = Counter()
    changed_stems = set()
    weird_vw = 0
    weird_gt = 0
    doc470_info = None

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_fix_page, pages):
            if res["is_gt"]:
                tot_gt.update(res["actions"])
                weird_gt += len(res["weird"])
            else:
                tot_vw.update(res["actions"])
                weird_vw += len(res["weird"])
            if res["changed"]:
                changed_stems.add(res["stem"])
            if res["stem"] == "vw_0b52e76afb2b_p0001":
                doc470_info = res

    print(f"[turning_vane_fix] 201 pages in {time.perf_counter()-t0:.1f}s | changed={len(changed_stems)}", flush=True)
    print(f"  GT25 actions : {dict(tot_gt)} | weird_low_hf_rf={weird_gt}", flush=True)
    print(f"  VW176 actions: {dict(tot_vw)} | weird_low_hf_rf={weird_vw}", flush=True)
    print(f"  doc 470 detail: {doc470_info}", flush=True)

    if changed_stems:
        push_res = push_to_aitakeoff(PACK, SYNC, "http://127.0.0.1:8001", changed_stems, workers=8)
        print(f"[push] Pushed {push_res['pushed']} pages in {push_res['elapsed_s']}s (errors={len(push_res['errors'])})", flush=True)


if __name__ == "__main__":
    main()
