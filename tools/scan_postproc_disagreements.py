"""Round 3: Oracle Postproc-vs-GT Disagreement Scanner across ALL 201 HVAC pages.

Runs `faces_first_hybrid` (Oracle strokes) across all 201 pages in parallel and compares its clean
CAD faces against `datasets/score_pack_v8_clean` GT to catch the final layer of hidden GT defects:
  1. `R3_MISSING_CAD_FACE` (kind="add"): clean closed CAD face touching the HVAC network with
     zero GT coverage -> catches MISSING ducts / elbows / reducers / chân rẽ / tees!
  2. `R3_CLASS_DIFF` (kind="gt"): high-IoU (>=0.72) matched GT object whose base6 class disagrees
     with the CAD face classifier (skipping objects already VLM-verified KEEP in Round 1/2).
  3. `R3_UNMATCHED_GT` (kind="gt"): GT object with no CAD face match (<0.20 IoU & <35% overlap)
     (skipping objects already VLM-verified KEEP in Round 1/2) -> catches stray equipment/dampers/voids!

Outputs `datasets/closeup_audit_r3/disagreements.json` ready for tight 560x560 close-up rendering.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.strtree import STRtree

import openstroke.hvac_faces as hf
from openstroke.objects import base6, class_of as hvac_class_of
from openstroke.relabel import page_segments_of
from tools.clean_hvac_gt import _clean_poly, _geom_info, _poly_verts_list
from tools.scan_closeup_anomalies import _load_prev_keep_keys

PACK = ROOT / "datasets" / "score_pack_v8_clean"
OUT_DIR = ROOT / "datasets" / "closeup_audit_r3"
CLF_PATH = ROOT / "models" / "hvac_faces.joblib"

_CLF = None


def _get_clf(path: str):
    global _CLF
    if _CLF is None:
        _CLF = hf.load_classifier(path)
    return _CLF


def _scan_one(args: tuple[dict[str, Any], str]) -> list[dict[str, Any]]:
    rec, clf_path = args
    stem = rec["stem"]
    split = str(rec.get("split") or "train")
    is_gt = not stem.startswith("vw_")
    gt_path = PACK / "gt" / f"{stem}.json"
    npz_path = PACK / "npz" / f"{stem}.npz"
    if not gt_path.is_file() or not npz_path.is_file():
        return []

    gt_objs = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_polys: list[Polygon] = []
    gt_names: list[str] = []
    gt_ids: list[int] = []
    for i, o in enumerate(gt_objs):
        p = _clean_poly(o.get("vertices"))
        if p is None:
            continue
        gt_polys.append(p)
        gt_names.append(str(o.get("shape_name") or "").strip())
        gt_ids.append(i)

    clf, classes = _get_clf(clf_path)
    z = np.load(npz_path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    segs = page_segments_of(d)
    y_true = d["label"].astype(bool)
    op = d.get("op_counts")
    curved = (op[:, 1] > 0) if (op is not None and op.ndim == 2 and op.shape[1] >= 2) else np.zeros(len(y_true), bool)
    length = d["length"].astype(np.float64)

    pred_objs, _, _ = hf.faces_first_hybrid(
        segs, y_true.astype(np.float32), curved, length.astype(np.float32), clf, classes, None, thr=0.5, attrs=d
    )

    pred_polys: list[Polygon] = []
    pred_names: list[str] = []
    for po in pred_objs:
        nm = str(po.get("shape_name") or "").strip()
        if hvac_class_of(nm) <= 0:
            continue
        pp = _clean_poly(po.get("vertices"))
        if pp is None:
            continue
        pred_polys.append(pp)
        pred_names.append(nm)

    gt_tree = STRtree(gt_polys) if gt_polys else None
    pr_tree = STRtree(pred_polys) if pred_polys else None

    out: list[dict[str, Any]] = []

    # 1. Missing CAD faces (proposed ADD)
    if gt_tree is not None:
        for pi, (pp, pnm) in enumerate(zip(pred_polys, pred_names)):
            pg = _geom_info(pp)
            if pg["area"] < 14.0 or pg["ss"] < 2.2:
                continue
            # Check GT overlap
            ov_area = 0.0
            max_iou = 0.0
            for gi in gt_tree.query(pp, predicate="intersects"):
                gi = int(gi)
                ia = float(pp.intersection(gt_polys[gi]).area)
                if ia <= 0.0:
                    continue
                ov_area += ia
                ua = pg["area"] + float(gt_polys[gi].area) - ia
                iou = ia / max(ua, 1e-6)
                if iou > max_iou:
                    max_iou = iou
            if max_iou >= 0.12 or (ov_area / max(pg["area"], 1e-6)) >= 0.25:
                continue
            # Must touch the real GT HVAC network (<= 2.2 pt) so we ignore floating arch/room artifacts
            nb_hits = gt_tree.query(pp.buffer(2.2, quad_segs=2), predicate="intersects")
            if len(nb_hits) == 0:
                continue
            out.append({
                "kind": "add",
                "stem": stem,
                "split": split,
                "is_gt": is_gt,
                "id": -1 - pi,
                "sid": 0,
                "cur": f"MISSING? pred={pnm}",
                "pred_class": pnm,
                "vertices": _poly_verts_list(pp),
                "prio": 1,
                "reasons": [f"R3_MISSING_CAD_FACE(pred={pnm},a={pg['area']:.0f},ss={pg['ss']:.1f})"],
                "area": round(pg["area"], 1),
                "bounds": [round(float(x), 1) for x in pp.bounds],
            })

    # 2. Class disagreements & Unmatched GT objects
    if pr_tree is not None:
        for gi, (oid, gp, gnm) in enumerate(zip(gt_ids, gt_polys, gt_names)):
            ga = float(gp.area)
            if ga < 6.0:
                continue
            best_iou = 0.0
            best_pi = -1
            cov_area = 0.0
            for pi in pr_tree.query(gp, predicate="intersects"):
                pi = int(pi)
                ia = float(gp.intersection(pred_polys[pi]).area)
                if ia <= 0.0:
                    continue
                cov_area += ia
                ua = ga + float(pred_polys[pi].area) - ia
                iou = ia / max(ua, 1e-6)
                if iou > best_iou:
                    best_iou = iou
                    best_pi = pi

            if best_iou >= 0.72 and best_pi >= 0:
                pnm = pred_names[best_pi]
                if base6(pnm) != base6(gnm):
                    out.append({
                        "kind": "gt",
                        "stem": stem,
                        "split": split,
                        "is_gt": is_gt,
                        "id": oid,
                        "sid": oid + 1,
                        "cur": gnm,
                        "pred_class": pnm,
                        "prio": 1,
                        "reasons": [f"R3_CLASS_DIFF(pred={pnm},iou={best_iou:.2f})"],
                        "area": round(ga, 1),
                        "bounds": [round(float(x), 1) for x in gp.bounds],
                    })
            elif best_iou < 0.20 and (cov_area / max(ga, 1e-6)) < 0.35:
                out.append({
                    "kind": "gt",
                    "stem": stem,
                    "split": split,
                    "is_gt": is_gt,
                    "id": oid,
                    "sid": oid + 1,
                    "cur": gnm,
                    "pred_class": "",
                    "prio": 2,
                    "reasons": [f"R3_UNMATCHED_GT(cov={cov_area/max(ga,1e-6):.2f},a={ga:.0f})"],
                    "area": round(ga, 1),
                    "bounds": [round(float(x), 1) for x in gp.bounds],
                })

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--clf", default=str(CLF_PATH))
    ap.add_argument("--skip-prev-keep", nargs="*", default=[])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_keep: set[tuple[str, float, float, str]] = set()
    for pd in (args.skip_prev_keep or []):
        prev_keep.update(_load_prev_keep_keys(Path(pd)))
    if prev_keep:
        print(f"[scan_r3] Loaded {len(prev_keep)} prior VLM-verified KEEP keys.", flush=True)

    pages = json.loads((PACK / "pages.json").read_text(encoding="utf-8"))
    pages.sort(key=lambda p: (PACK / "npz" / f"{p['stem']}.npz").stat().st_size, reverse=True)
    t0 = time.perf_counter()
    raw: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_scan_one, (p, args.clf)) for p in pages]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            raw.extend(fut.result())
            done += 1
            if done % 50 == 0 or done == len(pages):
                print(f"  [scan_r3] {done}/{len(pages)} pages ({time.perf_counter()-t0:.1f}s)", flush=True)

    items: list[dict[str, Any]] = []
    skipped = 0
    for it in raw:
        if it["kind"] == "gt":
            b = it["bounds"]
            key = (it["stem"], round(0.5 * (b[0] + b[2]), 1), round(0.5 * (b[1] + b[3]), 1), it["cur"])
            if key in prev_keep and not it["reasons"][0].startswith("R3_CLASS_DIFF"):
                skipped += 1
                continue
        items.append(it)

    by_tag = Counter(r.split("(")[0] for it in items for r in it["reasons"])
    print(f"\n[scan_r3] Done in {time.perf_counter()-t0:.1f}s | raw={len(raw)} skipped_keep={skipped} | TOTAL={len(items)}")
    for k, v in by_tag.most_common():
        print(f"  {k:26s}: {v:5d}")

    (out_dir / "anomalies.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_dir / 'anomalies.json'}")


if __name__ == "__main__":
    main()
