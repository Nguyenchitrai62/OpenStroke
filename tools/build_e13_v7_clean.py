"""Build clean HVAC stroke training dataset `datasets/e13_v7_clean` (+ Colab ZIP) from live AI_Takeoff Web GT.

Compiles all 201 reviewed HVAC pages (`Dataset/HVAC` on AI_Takeoff Web, including both the 4-round
VLM-verified `F274` labels and any latest manual user edits on AI_Takeoff Web) cleanly back into
per-stroke `.npz` training targets (`label`, `ocls`, `oinst`, `octr`) starting from `datasets/e13_v6`
and `datasets/score_pack_v7_all` (the exact pre-clean polygons that generated `e13_v6` strokes):

  - Geometry-matched untouched polygons preserve 100% of their original audited strokes (updating
    `ocls` immediately if relabeled!).
  - Deleted objects (C1 slivers, C5 nested dampers, equipment boxes, duplicates) cleanly return
    their exclusive strokes to `label=0`.
  - Added / reshaped / merged / manual objects compile exact boundary + interior strokes via
    `openstroke.relabel.object_strokes("hvac", ...)` + interior arc preservation.
  - Copies `folds.json`, `manifest.csv` (recomputed stats), writes `gt/*.json`, updates
    `datasets/score_pack_v8_clean/{gt,npz}`, and creates `datasets/openstroke_hvac_v7_clean_data.zip`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import requests
import shapely

from openstroke.objects import assign_objects, class_of as hvac_class_of
from openstroke.relabel import STYLE_KEYS, object_strokes, page_segments_of


def _poly_key(verts: list[list[float]]) -> tuple[int, float, float, float, float]:
    arr = np.asarray(verts, dtype=np.float64)
    return (
        len(arr),
        round(float(arr[:, 0].min()), 1),
        round(float(arr[:, 1].min()), 1),
        round(float(arr[:, 0].max()), 1),
        round(float(arr[:, 1].max()), 1),
    )


def _same_geom(va: list[list[float]], vb: list[list[float]], tol: float = 0.05) -> bool:
    if len(va) != len(vb) or not va:
        return False
    a = np.asarray(va, dtype=np.float64)
    b = np.asarray(vb, dtype=np.float64)
    if np.all(np.abs(a - b) <= tol):
        return True
    # Check cyclic shift or reversed orientation
    pa = shapely.make_valid(shapely.Polygon(a))
    pb = shapely.make_valid(shapely.Polygon(b))
    if pa.is_empty or pb.is_empty:
        return False
    ia = float(pa.intersection(pb).area)
    ua = float(pa.area) + float(pb.area) - ia
    return ua > 0 and (ia / ua) >= 0.995


def _dedup_verts(verts: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in verts:
        x, y = round(float(pt[0]), 2), round(float(pt[1]), 2)
        if not out or abs(x - out[-1][0]) > 1e-3 or abs(y - out[-1][1]) > 1e-3:
            out.append([x, y])
    if len(out) >= 2 and abs(out[0][0] - out[-1][0]) <= 1e-3 and abs(out[0][1] - out[-1][1]) <= 1e-3:
        out.pop()
    return out


def _compile_one(job: dict[str, Any]) -> dict[str, Any]:
    stem = job["stem"]
    src_npz = Path(job["src_npz"])
    old_gt_path = Path(job["old_gt"])
    dst_npz = Path(job["dst_npz"])
    dst_gt = Path(job["dst_gt"])
    cur_raw = job["cur_objs"]

    old_raw = json.loads(old_gt_path.read_text(encoding="utf-8"))
    exp = [
        o for o in old_raw
        if hvac_class_of(str(o.get("shape_name") or "")) > 0 and len(o.get("vertices") or []) >= 3
    ]
    cur: list[dict[str, Any]] = []
    for o in cur_raw:
        if o.get("group", "primary") not in ("primary", "reference"):
            continue
        sn = str(o.get("shape_name") or "").strip()
        if hvac_class_of(sn) <= 0:
            continue
        vs = _dedup_verts(o.get("vertices") or [])
        if len(vs) < 3:
            continue
        cur.append({"shape_name": sn, "vertices": vs, **({"dn": o["dn"]} if o.get("dn") else {})})

    from openstroke.objects import MIENG_GIO_CLS

    # Wall objects (1..9) drive per-stroke training targets (label, ocls, oinst, octr).
    # Miệng gió (cls=10) stays in gt/*.json for end-to-end object scoring/UI while leaving
    # interior louver strokes out of Duct stroke targets (label=0 in .npz).
    exp_wall = [
        o for o in exp if 1 <= hvac_class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS
    ]
    cur_wall = [
        o for o in cur if 1 <= hvac_class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS
    ]
    cur_mg_cnt = sum(1 for o in cur if hvac_class_of(str(o.get("shape_name") or "")) == MIENG_GIO_CLS)

    # Geometry match exp_wall <-> cur_wall so untouched polygons keep 100% original strokes
    exp_by_key: dict[tuple, list[int]] = {}
    for ei, o in enumerate(exp_wall):
        exp_by_key.setdefault(_poly_key(o["vertices"]), []).append(ei)

    used_exp: set[int] = set()
    unchanged: dict[int, int] = {}  # ei -> ci
    renamed = 0
    for ci, o in enumerate(cur_wall):
        cand = exp_by_key.get(_poly_key(o["vertices"]), [])
        matched_ei = None
        for ei in cand:
            if ei not in used_exp and _same_geom(exp_wall[ei]["vertices"], o["vertices"]):
                matched_ei = ei
                break
        if matched_ei is not None:
            used_exp.add(matched_ei)
            unchanged[matched_ei] = ci
            if str(exp_wall[matched_ei]["shape_name"]).strip() != o["shape_name"]:
                renamed += 1

    unchanged_cur_set = set(unchanged.values())
    new_or_edited = [ci for ci in range(len(cur_wall)) if ci not in unchanged_cur_set]

    with np.load(src_npz, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
        segs = page_segments_of(z)
        attrs = {k: z[k] for k in (*STYLE_KEYS, "op_counts") if k in z.files}
        length = z["length"].astype(np.float64)
        prev_label = z["label"].astype(np.uint8)
        prev_ocls = z["ocls"].astype(np.int8) if "ocls" in z.files else np.zeros(len(length), np.int8)

    n = len(length)
    prev_true = prev_label > 0
    label = np.zeros(n, dtype=np.uint8)
    oinst = np.full(n, -1, dtype=np.int32)
    ocls = np.zeros(n, dtype=np.int8)
    octr = np.zeros((n, 2), dtype=np.float32)

    geo = lambda objs: [{"shape_name": "Duct", "vertices": o["vertices"]} for o in objs]

    if not new_or_edited and len(exp_wall) == len(unchanged) and renamed == 0:
        label = prev_label.copy()
        ocls = prev_ocls.copy()
        oinst = arrays["oinst"].astype(np.int32).copy()
        octr = arrays["octr"].astype(np.float32).copy()
    else:
        inst_e = np.full(n, -1, dtype=np.int32)
        if exp_wall and prev_true.any():
            inst_e = assign_objects(segs, geo(exp_wall), prev_true, by_edge=True)[1]
            for ei, ci in unchanged.items():
                m = prev_true & (inst_e == ei)
                if m.any():
                    label[m] = 1
                    oinst[m] = ci
                    ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])

        if new_or_edited:
            lab = object_strokes("hvac", geo(cur_wall), segs, attrs, length) & (label == 0)
            if lab.any():
                _, inst_n, _ = assign_objects(segs, geo(cur_wall), lab, by_edge=True)
                for ci in new_or_edited:
                    m = lab & (inst_n == ci)
                    if m.any():
                        label[m] = 1
                        oinst[m] = ci
                        ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])
            # Also retain prior positive strokes inside reshaped/merged polygons
            if prev_true.any():
                seg = segs.seg
                mid = 0.5 * (seg[:, :2] + seg[:, 2:])
                sl = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
                tot = np.bincount(segs.owner, weights=sl, minlength=n)
                for ci in new_or_edited:
                    poly = shapely.make_valid(shapely.Polygon(np.asarray(cur_wall[ci]["vertices"], dtype=np.float64))).buffer(1.0)
                    ins = np.bincount(segs.owner, weights=sl * shapely.contains_xy(poly, mid[:, 0], mid[:, 1]), minlength=n)
                    m = prev_true & (label == 0) & (ins >= 0.55 * np.maximum(tot, 1e-9))
                    if m.any():
                        label[m] = 1
                        oinst[m] = ci
                        ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])

        for ci, o in enumerate(cur_wall):
            m = oinst == ci
            if not m.any():
                continue
            vs = np.asarray(o["vertices"], dtype=np.float64)
            poly = shapely.make_valid(shapely.Polygon(vs))
            c = poly.centroid if not poly.is_empty else shapely.Point(vs.mean(axis=0))
            octr[m, 0] = float(c.x)
            octr[m, 1] = float(c.y)

    arrays["label"] = label
    arrays["ocls"] = ocls
    arrays["oinst"] = oinst
    arrays["octr"] = octr

    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_npz, **arrays)
    dst_gt.parent.mkdir(parents=True, exist_ok=True)
    dst_gt.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")

    return {
        "stem": stem,
        "split": task_split(job["split"]),
        "n_shapes": n,
        "n_true_before": int(prev_true.sum()),
        "n_true_after": int((label > 0).sum()),
        "true_pt_before": round(float(length[prev_true].sum()), 1),
        "true_pt_after": round(float(length[label > 0].sum()), 1),
        "total_pt": round(float(length.sum()), 1),
        "objs_before": len(exp),
        "objs_after": len(cur),
        "mieng_gio_after": cur_mg_cnt,
        "unchanged": len(unchanged),
        "renamed": renamed,
        "new_or_edited": len(new_or_edited),
        "deleted": len(exp_wall) - len(unchanged),
        "ocls_changed_shapes": int((ocls != prev_ocls).sum()),
    }


def task_split(s: Any) -> str:
    return str(s or "train")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dataset", default=str(ROOT / "datasets" / "e13_v6"))
    ap.add_argument("--old-pack", default=str(ROOT / "datasets" / "score_pack_v7_all"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "e13_v7_clean"))
    ap.add_argument("--sync-pack", default=str(ROOT / "datasets" / "score_pack_v8_clean"))
    ap.add_argument("--zip-out", default=str(ROOT / "datasets" / "openstroke_hvac_v7_clean_data.zip"))
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    src_ds = Path(args.src_dataset)
    old_pack = Path(args.old_pack)
    out_dir = Path(args.out)
    sync_pack = Path(args.sync_pack)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gt").mkdir(parents=True, exist_ok=True)

    # 1. Fetch LIVE Ground Truths from AI_Takeoff Web HTTP API (or read-only SQLite fallback if server is stopped)
    idx = json.loads((Path(args.sync_dir) / "hvac_index.json").read_text(encoding="utf-8"))
    pages_meta = idx["pages"]
    t0 = time.perf_counter()

    live_objs: dict[str, list[dict[str, Any]]] = {}
    server_up = False
    try:
        r0 = requests.get(f"{args.url.rstrip('/')}/api/health", timeout=2)
        server_up = r0.status_code < 500
    except Exception:
        server_up = False

    if server_up:
        print(f"[build_e13_v7_clean] Fetching {len(pages_meta)} live HVAC GTs from {args.url}...", flush=True)

        def _fetch(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
            r = requests.get(
                f"{args.url.rstrip('/')}/api/ground-truths/current",
                params={"document_id": int(row["document_id"]), "mode": "hvac"},
                timeout=60,
            )
            r.raise_for_status()
            gt = r.json().get("ground_truth") or {}
            pgs = gt.get("pages") or []
            return str(row["stem"]), (pgs[0].get("objects") or []) if pgs else []

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for stem, objs in ex.map(_fetch, pages_meta):
                live_objs[stem] = objs
    else:
        import sqlite3

        db_p = Path(r"F:\Source_code\AI_Takeoff\BE\data\ai_takeoff.sqlite3")
        print(f"[build_e13_v7_clean] Server offline; reading {len(pages_meta)} latest HVAC GTs from SQLite (mode=ro)...", flush=True)
        conn = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True)
        cur = conn.cursor()
        for row in pages_meta:
            cur.execute(
                "SELECT pages_json FROM ground_truths WHERE document_id=? AND mode='hvac' ORDER BY id DESC LIMIT 1",
                (int(row["document_id"]),),
            )
            r = cur.fetchone()
            pgs = json.loads(r[0]) if r and r[0] else []
            live_objs[str(row["stem"])] = (pgs[0].get("objects") or []) if pgs else []
        conn.close()
    print(f"  Loaded {len(live_objs)} latest HVAC GTs in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Build compile jobs (largest NPZ first!)
    jobs = []
    for row in pages_meta:
        stem = str(row["stem"])
        jobs.append({
            "stem": stem,
            "split": str(row.get("split") or "train"),
            "src_npz": str(src_ds / f"{stem}.npz"),
            "old_gt": str(old_pack / "gt" / f"{stem}.json"),
            "dst_npz": str(out_dir / f"{stem}.npz"),
            "dst_gt": str(out_dir / "gt" / f"{stem}.json"),
            "cur_objs": live_objs[stem],
        })
    jobs.sort(key=lambda j: Path(j["src_npz"]).stat().st_size, reverse=True)

    print(f"[build_e13_v7_clean] Compiling 201 pages with {args.workers} workers...", flush=True)
    t1 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_compile_one, j) for j in jobs]
        for done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            results.append(fut.result())
            if done % 25 == 0 or done == len(jobs):
                print(f"  [compile] {done}/{len(jobs)} ({time.perf_counter()-t1:.1f}s)", flush=True)

    results.sort(key=lambda r: r["stem"])
    by_stem = {r["stem"]: r for r in results}

    # 3. Copy folds & manifest metadata
    shutil.copy2(src_ds / "folds.json", out_dir / "folds.json")
    for extra in ("folds_gt20.json", "manifest.json", "protocol.json", "split_info.json"):
        if (src_ds / extra).is_file():
            shutil.copy2(src_ds / extra, out_dir / extra)
    if (src_ds / "manifest.csv").is_file():
        with (src_ds / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys()) if rows else []
        for row in rows:
            st = row.get("stem") or row.get("page") or ""
            r = by_stem.get(st)
            if r:
                if "n_true" in row:
                    row["n_true"] = str(r["n_true_after"])
                if "true_len" in row:
                    row["true_len"] = f"{r['true_pt_after']:.1f}"
                if "n_objects" in row:
                    row["n_objects"] = str(r["objs_after"])
        with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # 4. Sync `score_pack_v8_clean` gt + hardlink fresh compiled npz
    if sync_pack.is_dir():
        (sync_pack / "gt").mkdir(exist_ok=True)
        (sync_pack / "npz").mkdir(exist_ok=True)
        for r in results:
            st = r["stem"]
            shutil.copy2(out_dir / "gt" / f"{st}.json", sync_pack / "gt" / f"{st}.json")
            dp = sync_pack / "npz" / f"{st}.npz"
            if dp.exists():
                dp.unlink()
            try:
                os.link(out_dir / f"{st}.npz", dp)
            except OSError:
                shutil.copy2(out_dir / f"{st}.npz", dp)
        print(f"[build_e13_v7_clean] Synced {sync_pack} (gt + fresh compiled npz hardlinks).", flush=True)

    # Summary stats
    tot = Counter()
    for r in results:
        for k in ("objs_before", "objs_after", "mieng_gio_after", "unchanged", "renamed", "new_or_edited", "deleted", "ocls_changed_shapes"):
            tot[k] += r[k]
    pt_b = sum(r["true_pt_before"] for r in results)
    pt_a = sum(r["true_pt_after"] for r in results)
    report = {
        "source": str(src_ds),
        "out": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "totals": dict(tot),
        "true_pt_before": round(pt_b, 1),
        "true_pt_after": round(pt_a, 1),
        "pages": results,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n=== e13_v7_clean BUILT ({len(results)} pages) ===\n"
        f"  Objects : {tot['objs_before']} -> {tot['objs_after']} (Miệng gió={tot['mieng_gio_after']}, unchanged={tot['unchanged']}, renamed={tot['renamed']}, new/edited={tot['new_or_edited']}, deleted={tot['deleted']})\n"
        f"  True pt : {pt_b:,.1f} -> {pt_a:,.1f} ({pt_a - pt_b:+,.1f} pt)\n"
        f"  ocls changed strokes: {tot['ocls_changed_shapes']:,}",
        flush=True,
    )

    # 5. Create Colab ZIP (`e13_v7_clean/<files>`)
    if args.zip_out:
        zp = Path(args.zip_out)
        t2 = time.perf_counter()
        print(f"[zip] Packing {zp} (ZIP_STORED for fast already-compressed .npz)...", flush=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for f in sorted(out_dir.rglob("*")):
                if f.is_file():
                    arc = f"e13_v7_clean/{f.relative_to(out_dir).as_posix()}"
                    zf.write(f, arc)
        print(f"[zip] Done: {zp} ({zp.stat().st_size / 1e6:.1f} MB in {time.perf_counter()-t2:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
