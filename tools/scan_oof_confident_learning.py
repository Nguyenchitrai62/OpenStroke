"""Round 3B: 5-Fold PDF-Grouped Out-Of-Fold Confident Learning Audit across ALL ~80,000 GT Objects!

Computes the full 63-feature CAD + topology representation (`hf.face_features` + `hf._add_v19_topo_12`)
PLUS exact C3 V-triangle & turning-vane interior flags directly on EVERY GT polygon across all 201 pages.
Trains a 5-fold PDF-grouped `HistGradientBoostingClassifier` over all 10 canonical HVAC classes
(including `vuông tròn` suffixes) on our cleaned `score_pack_v8_clean` labels, then flags EVERY object
where the unbiased OOF model strongly disagrees with the GT label (`p_pred >= thr` and `p_cur <= max_p_cur`)!

This inspects ALL ~80,000 GT objects statistically without V1 corruption bias or per-page overfitting,
catching subtle hidden class mistakes that never triggered deterministic geometric rules A1-A12.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import openstroke.hvac_faces as hf
from openstroke.relabel import page_segments_of
from tools.apply_visual_fixes import _norm_class_name
from tools.clean_hvac_gt import (
    _build_topology,
    _clean_poly,
    _geom_info,
    _has_interior_turning_vanes_or_miter,
    _trapezoid_v_triangle,
)
from tools.scan_closeup_anomalies import _load_prev_keep_keys

PACK = ROOT / "datasets" / "score_pack_v8_clean"
OUT_DIR = ROOT / "datasets" / "closeup_audit_r3b_oof"

CLASSES_10 = [
    "Duct",
    "Elbow",
    "Elbow vuông",
    "Concentric Reducer",
    "Concentric Reducer vuông tròn",
    "Eccentric Reducer",
    "Eccentric Reducer vuông tròn",
    "Chân rẽ",
    "Chân rẽ vuông tròn",
    "Tee",
]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES_10)}


def _pdf_group_of(stem: str) -> str:
    # Keep all pages of the same PDF in the exact same fold so zero cross-page leakage!
    if "_p" in stem:
        return stem.rsplit("_p", 1)[0]
    return stem


def _extract_page(rec: dict[str, Any]) -> dict[str, Any] | None:
    stem = rec["stem"]
    split = str(rec.get("split") or "train")
    gt_path = PACK / "gt" / f"{stem}.json"
    npz_path = PACK / "npz" / f"{stem}.npz"
    if not gt_path.is_file() or not npz_path.is_file():
        return None

    raw_objs = json.loads(gt_path.read_text(encoding="utf-8"))
    polys: list[Polygon] = []
    names: list[str] = []
    y_ids: list[int] = []
    orig_ids: list[int] = []
    for i, o in enumerate(raw_objs):
        nm = _norm_class_name(o.get("shape_name"))
        if nm not in CLS_TO_ID:
            continue
        p = _clean_poly(o.get("vertices"))
        if p is None:
            continue
        polys.append(p)
        names.append(nm)
        y_ids.append(CLS_TO_ID[nm])
        orig_ids.append(i)
    if not polys:
        return None

    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("segments", "shape_offsets", "label", "length", "op_counts", "width") if k in z.files}
    segs = page_segments_of(d)
    picked = d["label"].astype(bool)
    op = d.get("op_counts")
    curved = (op[:, 1] > 0) if (op is not None and op.ndim == 2 and op.shape[1] >= 2) else np.zeros(len(picked), bool)

    X45 = hf.face_features(polys, segs, picked, curved)
    X63 = hf._add_v19_topo_12(polys, X45, segs=segs, picked=picked)

    # Add 7 extra high-signal CAD + topology features (V-triangle, turning vanes, wide_on_duct_side, coax, etc.)
    ginfos = [_geom_info(p) for p in polys]
    topo = _build_topology(polys, names, ginfos)

    seg = d["segments"].astype(np.float64)
    off = d["shape_offsets"].astype(np.int64)
    sw_raw = np.nan_to_num(d["width"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) if "width" in d else np.zeros(len(off) - 1)
    shp_of = np.repeat(np.arange(len(off) - 1, dtype=np.int64), np.diff(off))
    seg_w = sw_raw[shp_of] if len(seg) else np.zeros(0)
    seg_cur = curved[shp_of] if len(seg) else np.zeros(0, bool)
    all_lines = shapely.linestrings(seg.reshape(-1, 2, 2)) if len(seg) else None
    all_tree = STRtree(all_lines) if all_lines is not None else None

    extra = np.zeros((len(polys), 10), dtype=np.float32)
    bounds_list = []
    for k, (p, g, t) in enumerate(zip(polys, ginfos, topo)):
        has_vt = 0.0
        has_vt_strict = 0.0
        has_vanes = 0.0
        if all_tree is not None:
            if g["nv"] <= 5 and g["area"] >= 4.0:
                ok_v, why_v = _trapezoid_v_triangle(p, g, seg, seg_w, seg_cur, all_tree, all_lines, strict_apex=False)
                has_vt = 1.0 if ok_v else 0.0
                has_vt_strict = 1.0 if (ok_v and why_v == "v_apex") else 0.0
            if g["asp"] <= 1.55 and g["area"] >= 10.0:
                has_vanes = 1.0 if _has_interior_turning_vanes_or_miter(p, g, seg, seg_cur, all_tree, all_lines) else 0.0
        extra[k] = [
            has_vt,
            has_vt_strict,
            has_vanes,
            float(t["wide_on_duct_side"]),
            float(t["wide_on_duct_end"]),
            float(t["coax"]),
            float(t["perp_ports"]),
            float(t["any_duct_touch"]),
            float(g["sr"]),
            float(g["sk"]),
        ]
        bounds_list.append([round(float(x), 1) for x in p.bounds])

    X = np.hstack([X63.astype(np.float32), extra])
    return {
        "stem": stem,
        "split": split,
        "group": _pdf_group_of(stem),
        "X": X,
        "y": np.asarray(y_ids, dtype=np.int64),
        "orig_ids": orig_ids,
        "names": names,
        "areas": [round(g["area"], 1) for g in ginfos],
        "bounds": bounds_list,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--prob-thr", type=float, default=0.80, help="Min OOF prob on alternative class to flag")
    ap.add_argument("--max-cur-prob", type=float, default=0.12, help="Max OOF prob on current GT class to flag")
    ap.add_argument("--skip-prev-keep", nargs="*", default=[])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_keep: set[tuple[str, float, float, str]] = set()
    for pd in (args.skip_prev_keep or []):
        prev_keep.update(_load_prev_keep_keys(Path(pd)))
    if prev_keep:
        print(f"[oof_cl] Loaded {len(prev_keep)} prior VLM-verified KEEP keys.", flush=True)

    pages = json.loads((PACK / "pages.json").read_text(encoding="utf-8"))
    pages.sort(key=lambda p: (PACK / "npz" / f"{p['stem']}.npz").stat().st_size, reverse=True)
    t0 = time.perf_counter()
    recs: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_extract_page, p) for p in pages]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            if r is not None:
                recs.append(r)
            done += 1
            if done % 50 == 0 or done == len(pages):
                print(f"  [extract] {done}/{len(pages)} pages ({time.perf_counter()-t0:.1f}s)", flush=True)

    recs.sort(key=lambda r: r["stem"])
    X_all = np.vstack([r["X"] for r in recs])
    y_all = np.concatenate([r["y"] for r in recs])
    groups = np.concatenate([np.full(len(r["y"]), r["group"], dtype=object) for r in recs])
    meta: list[tuple[str, str, int, str, float, list[float]]] = []
    for r in recs:
        for oid, nm, ar, bd in zip(r["orig_ids"], r["names"], r["areas"], r["bounds"]):
            meta.append((r["stem"], r["split"], oid, nm, ar, bd))

    print(f"[oof_cl] Extracted {len(y_all)} objects x {X_all.shape[1]} features across {len(recs)} pages in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 5-fold PDF-grouped Out-Of-Fold HistGradientBoostingClassifier
    t1 = time.perf_counter()
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros((len(y_all), len(CLASSES_10)), dtype=np.float32)
    for fi, (tr, va) in enumerate(gkf.split(X_all, y_all, groups)):
        clf = HistGradientBoostingClassifier(
            max_iter=350,
            max_depth=8,
            learning_rate=0.06,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=100 + fi,
        )
        clf.fit(X_all[tr], y_all[tr])
        probs = clf.predict_proba(X_all[va])
        for col_i, cls_id in enumerate(clf.classes_):
            oof_probs[va, int(cls_id)] = probs[:, col_i]
        acc = float((oof_probs[va].argmax(axis=1) == y_all[va]).mean())
        print(f"  [fold {fi+1}/5] n_val={len(va)} oof_10cls_acc={acc:.4f} ({time.perf_counter()-t1:.1f}s)", flush=True)

    overall_acc = float((oof_probs.argmax(axis=1) == y_all).mean())
    print(f"[oof_cl] Overall 5-fold PDF-grouped 10-class OOF accuracy: {overall_acc:.4f}", flush=True)

    flagged: list[dict[str, Any]] = []
    skipped_keep = 0
    conf_pairs = Counter()
    for i in range(len(y_all)):
        cur_id = int(y_all[i])
        pred_id = int(oof_probs[i].argmax())
        if pred_id == cur_id:
            continue
        p_pred = float(oof_probs[i, pred_id])
        p_cur = float(oof_probs[i, cur_id])
        if p_pred < args.prob_thr or p_cur > args.max_cur_prob:
            continue
        stem, split, oid, nm, ar, bd = meta[i]
        key = (stem, round(0.5 * (bd[0] + bd[2]), 1), round(0.5 * (bd[1] + bd[3]), 1), nm)
        if key in prev_keep and p_pred < 0.93:
            skipped_keep += 1
            continue
        pnm = CLASSES_10[pred_id]
        conf_pairs[(nm, pnm)] += 1
        flagged.append({
            "kind": "gt",
            "stem": stem,
            "split": split,
            "is_gt": not stem.startswith("vw_"),
            "id": oid,
            "sid": oid + 1,
            "cur": nm,
            "pred_class": pnm,
            "prio": 1 if p_pred >= 0.90 else 2,
            "reasons": [f"R3B_OOF_CL(oof={pnm},p={p_pred:.2f},pcur={p_cur:.2f})"],
            "area": ar,
            "bounds": bd,
        })

    print(f"\n[oof_cl] Flagged {len(flagged)} high-confidence OOF label suspects (skipped_prev_keep={skipped_keep}):")
    for (g, p), n in conf_pairs.most_common(25):
        print(f"  GT={g:32s} -> OOF={p:32s}: {n:4d}")

    (out_dir / "anomalies.json").write_text(json.dumps(flagged, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_dir / 'anomalies.json'}")


if __name__ == "__main__":
    main()
