"""Universal surgical sweep across all 201 pages of `datasets/score_pack_v8_clean` for two
newly confirmed systematic defect families discovered on doc 632 (id 26 & id 240):

  1. Concave dart / boomerang shards (`doc 632 id 26`, hf=0.395, rf=0.197; GT25=0):
     Any non-Elbow/non-Tee polygon with `hf < 0.74` and `rf < 0.45` (or oversized concave
     `Duct` with `hf < 0.72` and `area > 1500` from unsnapped corridor bleed) -> DELETE!
  2. Crisp 4-corner straight-edged convex trapezoid mislabeled `Elbow` (`doc 632 id 240`,
     nv=4, hf>=0.985, is_trap=True, sr<=0.88, sk>=8.0, curve=False):
     NEVER a curved Elbow -> relabel to `Chân rẽ` (if wide base touches a wider Duct side wall)
     or `Concentric / Eccentric Reducer`, then apply exact C3 `vuông tròn` V-triangle check!

Runs in parallel across 12 workers and pushes every modified page directly to AI_Takeoff Web.
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    _trapezoid_v_triangle,
    push_to_aitakeoff,
)

PACK = ROOT / "datasets" / "score_pack_v8_clean"
SYNC = ROOT / "datasets" / "aitakeoff_sync"


def _sweep_page(rec: dict) -> dict:
    stem = rec["stem"]
    is_gt = not stem.startswith("vw_")
    gt_path = PACK / "gt" / f"{stem}.json"
    npz_path = PACK / "npz" / f"{stem}.npz"
    objs = json.loads(gt_path.read_text(encoding="utf-8"))
    if not objs:
        return {"stem": stem, "changed": False, "actions": {}}

    polys = []
    valid_objs = []
    for o in objs:
        p = _clean_poly(o.get("vertices"))
        if p is not None:
            polys.append(p)
            valid_objs.append(o)

    names = [str(o.get("shape_name") or "").strip() for o in valid_objs]
    ginfos = [_geom_info(p) for p in polys]
    topo = _build_topology(polys, names, ginfos)

    # Lazy-load NPZ segments only if this page has at least one candidate trap-Elbow for C3 check
    cand_trap_elbows = [
        i for i, (nm, g) in enumerate(zip(names, ginfos))
        if hvac_class_of(nm) == 2 and not is_gt and g["nv"] == 4 and g["is_trap"] and g["hf"] >= 0.985 and g["sr"] <= 0.88 and g["sk"] >= 8.0 and not g["has_curve"]
    ]
    seg = seg_w = seg_cur = lines = tree = None
    if cand_trap_elbows and npz_path.is_file():
        z = np.load(npz_path, allow_pickle=False)
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        width = np.nan_to_num(z["width"].astype(np.float64), nan=0.0)
        op = z["op_counts"] if "op_counts" in z else np.zeros((len(width), 4), np.int32)
        shp_of = np.repeat(np.arange(len(width), dtype=np.int64), np.diff(off))
        seg_w = width[shp_of]
        seg_cur = (op[shp_of, 1] > 0) if (op.ndim == 2 and op.shape[1] >= 2) else np.zeros(len(seg), bool)
        lines = shapely.linestrings(seg.reshape(-1, 2, 2)) if len(seg) else np.empty((0,), dtype=object)
        tree = STRtree(lines) if len(lines) else STRtree([])

    actions: Counter[str] = Counter()
    out_objs = []
    trap_set = set(cand_trap_elbows)

    for i, (o, p, g, t) in enumerate(zip(valid_objs, polys, ginfos, topo)):
        nm = names[i]
        c = hvac_class_of(nm)

        # 1. Delete concave dart/boomerang shards (doc 632 id 26!) + accidental oversized concave room snaps
        if not is_gt and c in (1, 4, 5, 6, 7, 8):
            if (g["hf"] < 0.74 and g["rf"] < 0.48) or (c == 1 and g["hf"] < 0.70 and g["area"] > 1200.0):
                actions["drop_dart_or_concave"] += 1
                continue

        # 2. Fix crisp 4-corner straight convex trapezoid mislabeled Elbow (doc 632 id 240!)
        if i in trap_set:
            if t["wide_on_duct_side"] and not t["wide_on_duct_end"]:
                base_nm = "Chân rẽ"
                strict_vt = False
                act_k = "elbow_trap_to_cr"
            else:
                base_nm = g["reducer_kind"]
                strict_vt = True
                act_k = "elbow_trap_to_red"
            if tree is not None and len(lines):
                has_vt, _ = _trapezoid_v_triangle(p, g, seg, seg_w, seg_cur, tree, lines, strict_apex=strict_vt)
                if has_vt:
                    base_nm = f"{base_nm} vuông tròn"
                    act_k += "_vt"
            oc = dict(o)
            oc["shape_name"] = base_nm
            out_objs.append(oc)
            actions[act_k] += 1
            continue

        out_objs.append(o)

    changed = sum(actions.values()) > 0
    if changed:
        gt_path.write_text(json.dumps(out_objs, ensure_ascii=False), encoding="utf-8")
    return {"stem": stem, "changed": changed, "n_before": len(valid_objs), "n_after": len(out_objs), "actions": dict(actions)}


def main() -> None:
    pages = json.loads((PACK / "pages.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    tot = Counter()
    changed_stems = set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_sweep_page, pages):
            if res["changed"]:
                changed_stems.add(res["stem"])
                tot.update(res["actions"])
                if res["stem"] == "vw_fcdf240ef63c_p0004":
                    print("  [doc 632]", res, flush=True)
    print(f"[sweep] Swept 201 pages in {time.perf_counter()-t0:.1f}s -> {len(changed_stems)} changed pages: {dict(tot)}", flush=True)
    if changed_stems:
        push_res = push_to_aitakeoff(PACK, SYNC, "http://127.0.0.1:8001", changed_stems, workers=8)
        print(f"[push] Pushed {push_res['pushed']} pages in {push_res['elapsed_s']}s (errors={len(push_res['errors'])})", flush=True)


if __name__ == "__main__":
    main()
