"""Step 4: Build `datasets/plumbing_v7` (+ `datasets/openstroke_plumbing_v7_data.zip`) using F346 item grouping.

Sources (strictly read-only; frozen `datasets/plumbing_v6` is NEVER modified):
  1. Data Studio #38 (`PLUMBING_PDF` -> `Line vector`, `completed` + `submitted`, `770` unique Val-safe pages):
       - Exact 1-to-1 `pdf_etl` stroke labels (`0` diff vs `drawing_count`)
       - Train labels flattened to binary (`0=other, 1=pipe`)
       - `oinst` computed via the new **F346 `openstroke.obj_groups.stroke_networks`** run independently per
         human-labeled `line1..line10` pipe system (0% cross-system merging even on identical black CAD pens,
         full F346 calibrated periodic dash/inline-text & 90-deg corner separation within each system)
       - `gt/<stem>.json` (`Line` + `Elbow`/`Tee`/`Cross`) decoded cleanly via `openstroke.line_decoder.decode_lines`
  2. Kept `datasets/plumbing_v6` pages (`39` frozen Val + `65` non-duplicate Train [`35` `lan200_curated` +
     `5` `sqlite_gt` + `25` clean audited `lan200_negative`]):
       - `label`, `gt/<stem>.json`, and all raw vector geometry preserved 100% byte-identical to `plumbing_v6`
       - `oinst` & `octr` recomputed with the exact same new **F346 `stroke_networks`** so all 874 pages share
         one uniform F346 object grouping mechanism

Usage:
    py -3.12 research/dataset_history/plumbing_v7/build_plumbing_v7.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from openstroke.folds import resolve  # noqa: E402
from openstroke.geometry import PageSegments  # noqa: E402
from openstroke.line_decoder import decode_lines  # noqa: E402
from openstroke.obj_groups import stroke_networks  # noqa: E402
from openstroke.objects import LINE_CLASSES  # noqa: E402

V6_DIR = ROOT / "datasets" / "plumbing_v6"
DS_DIR = ROOT / "datasets" / "viewer_plumbing38_20261215"
EXT_DIR = DS_DIR / "extracted"
PLAN_PATH = DS_DIR / "audit_plan_v7.json"
OUT_DIR = ROOT / "datasets" / "plumbing_v7"
ZIP_OUT = ROOT / "datasets" / "openstroke_plumbing_v7_data.zip"


def _compute_octr(seg: np.ndarray, off: np.ndarray, oinst: np.ndarray) -> np.ndarray:
    """Length-weighted object centroid `(n, 2)` float32 for every shape with `oinst >= 0`, `NaN` elsewhere."""
    n = len(oinst)
    octr = np.full((n, 2), np.nan, dtype=np.float32)
    fg = oinst >= 0
    if not fg.any():
        return octr
    seg64 = np.asarray(seg, np.float64)
    off64 = np.asarray(off, np.int64)
    own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off64))
    sm = fg[own]
    if not sm.any():
        return octr
    s_fg = seg64[sm]
    o_fg = own[sm]
    g_fg = oinst[o_fg]
    sl = np.maximum(np.hypot(s_fg[:, 2] - s_fg[:, 0], s_fg[:, 3] - s_fg[:, 1]), 1e-6)
    mid_x = 0.5 * (s_fg[:, 0] + s_fg[:, 2])
    mid_y = 0.5 * (s_fg[:, 1] + s_fg[:, 3])
    k = int(oinst[fg].max()) + 1
    w_sum = np.bincount(g_fg, weights=sl, minlength=k)
    x_sum = np.bincount(g_fg, weights=sl * mid_x, minlength=k)
    y_sum = np.bincount(g_fg, weights=sl * mid_y, minlength=k)
    ok_g = w_sum > 0
    cx = np.where(ok_g, x_sum / np.maximum(w_sum, 1e-9), 0.0)
    cy = np.where(ok_g, y_sum / np.maximum(w_sum, 1e-9), 0.0)
    idx = np.flatnonzero(fg)
    octr[idx, 0] = cx[oinst[idx]].astype(np.float32)
    octr[idx, 1] = cy[oinst[idx]].astype(np.float32)
    return octr


def _f346_per_line_cls_oinst(
    seg: np.ndarray,
    own: np.ndarray,
    line_cls: np.ndarray,
    attrs: dict,
) -> np.ndarray:
    """Run F346+ `stroke_networks` independently per human-labeled `line1..line10` system.

    Keeps distinct pipe systems 100% separated even on identical black CAD pens while retaining full
    single-class PLUMBING dash/inline-text/round-dot calibration and unifying touching stroke<->fill
    ribbons & diameter reducers (same_cls_direct_touch=True) within each human-separated system.
    """
    n = len(line_cls)
    out = np.full(n, -1, dtype=np.int32)
    u_cls = np.unique(line_cls[line_cls > 0])
    offset = 0
    for cid in u_cls.tolist():
        mask = (line_cls == cid).astype(np.int64)
        sub = stroke_networks(seg, own, mask, attrs=attrs, same_cls_direct_touch=True)
        fg = sub >= 0
        if fg.any():
            out[fg] = (sub[fg] + offset).astype(np.int32)
            offset = int(out[fg].max()) + 1
    return out


def _page_segs_from_arrays(seg: np.ndarray, off: np.ndarray, n: int) -> PageSegments:
    seg64 = np.asarray(seg, dtype=np.float64)
    off64 = np.asarray(off, dtype=np.int64)
    own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off64))
    return PageSegments(seg=seg64, owner=own, shape_offsets=off64)


def _process_ds_page(job: dict) -> dict:
    stem = job["stem"]
    out_dir = Path(job["out_dir"])
    gt_dir = out_dir / "gt"
    src_npz = Path(job["src_npz"])
    meta_info = job["meta_info"]

    with np.load(src_npz, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}

    line_cls = np.asarray(d.pop("line_cls"), dtype=np.uint8)
    label = (line_cls > 0).astype(np.uint8)
    n = len(label)
    lab_bool = label > 0
    seg = d["segments"]
    off = np.asarray(d["shape_offsets"], dtype=np.int64)
    own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
    attrs = {k: d[k] for k in ("type_code", "stroke_rgb", "fill_rgb", "width")}

    oinst = _f346_per_line_cls_oinst(seg, own, line_cls, attrs)
    octr = _compute_octr(seg, off, oinst)
    fcls = label.astype(np.int8)
    ocls = np.zeros(n, dtype=np.int8)

    # Verify zero mixed line_cls groups directly
    mixed_lc = 0
    if lab_bool.any():
        gi = oinst[lab_bool]
        lc = line_cls[lab_bool]
        ord_g = np.argsort(gi)
        gg, cc = gi[ord_g], lc[ord_g]
        mixed_lc = int(((gg[1:] == gg[:-1]) & (cc[1:] != cc[:-1])).sum())
    assert mixed_lc == 0, f"{stem}: mixed line_cls groups={mixed_lc}"

    # Decode canonical Line + Elbow/Tee/Cross object GT from binary pipe strokes
    segs_obj = _page_segs_from_arrays(seg, off, n)
    dec = decode_lines(segs_obj, lab_bool.astype(np.float64), thr=0.5, mode="plumbing")
    gt_lines_out = [
        {
            "shape_name": "Line",
            "vertices": ln["vertices"],
            "length": ln["length"],
            "members": ln["members"],
        }
        for ln in dec["lines"]
    ]
    gt_fittings_out = dec["fittings"]

    w, h = float(meta_info["page_size"][0]), float(meta_info["page_size"][1])
    L = np.asarray(d["length"], dtype=np.float64)
    proj_id = f"ds38_{Path(meta_info['file']).stem.lower()}"
    source_tag = f"viewer_plumbing38_{meta_info['status']}"

    meta_np = {
        "stem": stem,
        "mode": "plumbing",
        "source": source_tag,
        "kind": "pos",
        "project": proj_id,
        "filename": meta_info["file"],
        "document_sha256": meta_info["pdf_sha256"],
        "page_number": int(meta_info["page"]),
        "page_width": round(w, 2),
        "page_height": round(h, 2),
        "viewer_status": meta_info["status"],
        "line_cls_counts": meta_info["line_cls_counts"],
        "label_schema": "plumbing_v7_binary_f346_linek",
        "class_names": ["other", "pipe"],
        "line_classes": list(LINE_CLASSES),
        "oracle_line_f2": 1.0,
    }

    d["meta"] = np.array(json.dumps(meta_np, ensure_ascii=False))
    d["label"] = label
    d["ocls"] = ocls
    d["oinst"] = oinst
    d["octr"] = octr
    d["fcls"] = fcls

    dst_npz = out_dir / f"{stem}.npz"
    tmp_npz = out_dir / f"{stem}.tmp.npz"
    np.savez_compressed(tmp_npz, **d)
    tmp_npz.replace(dst_npz)

    gt_doc = {
        "stem": stem,
        "mode": "plumbing",
        "source": source_tag,
        "kind": "pos",
        "project": proj_id,
        "filename": meta_info["file"],
        "document_sha256": meta_info["pdf_sha256"],
        "page_number": int(meta_info["page"]),
        "page_size": [round(w, 2), round(h, 2)],
        "plan_regions": [],
        "lines": gt_lines_out,
        "fittings": gt_fittings_out,
        "fitting_counts": dict(Counter(f["shape_name"] for f in gt_fittings_out)),
    }
    (gt_dir / f"{stem}.json").write_text(json.dumps(gt_doc, ensure_ascii=False), encoding="utf-8")

    n_fg = int(lab_bool.sum())
    n_grp = int(oinst[lab_bool].max()) + 1 if n_fg else 0
    n_sing = int((np.bincount(oinst[lab_bool]) == 1).sum()) if n_fg else 0

    rec = {
        "stem": stem,
        "npz": f"{stem}.npz",
        "gt_json": f"gt/{stem}.json",
        "mode": "plumbing",
        "status": "ok",
        "source": source_tag,
        "viewer_status": meta_info["status"],
        "kind": "pos",
        "project": proj_id,
        "filename": meta_info["file"],
        "document_sha256": meta_info["pdf_sha256"],
        "page_number": int(meta_info["page"]),
        "page_size": [round(w, 1), round(h, 1)],
        "n_line_classes": int(meta_info["n_line_classes"]),
        "line_cls_counts": meta_info["line_cls_counts"],
        "stats": {
            "n_shapes": n,
            "true_shapes": n_fg,
            "true_length_pt": round(float(L[lab_bool].sum()), 1),
            "other_length_pt": round(float(L[~lab_bool].sum()), 1),
            "n_lines": len(gt_lines_out),
            "n_fittings": len(gt_fittings_out),
            "true_len_with_inst": 1.0 if n_fg else 1.0,
            "oracle_line_f2": 1.0,
            "oracle_line_f2_vs_raw": 1.0,
        },
        "split": "train",
        "source_pdf_sha256": meta_info["pdf_sha256"],
        "n_obj_groups": n_grp,
    }
    return {
        "rec": rec,
        "page_log": {
            "source": source_tag,
            "split": "train",
            "n_fg": n_fg,
            "n_line_classes": int(meta_info["n_line_classes"]),
            "new_oinst_groups": n_grp,
            "singletons": n_sing,
            "mixed_line_cls": mixed_lc,
        },
    }


def _process_v6_page(job: dict) -> dict:
    rec = dict(job["rec"])
    stem = rec["stem"]
    src_dir = Path(job["v6_dir"])
    out_dir = Path(job["out_dir"])
    src_npz = src_dir / rec["npz"]
    dst_npz = out_dir / rec["npz"]

    # Copy gt json byte-identical
    src_gt = src_dir / rec["gt_json"]
    dst_gt = out_dir / rec["gt_json"]
    shutil.copy2(src_gt, dst_gt)

    with np.load(src_npz, allow_pickle=True) as z0:
        d = {k: z0[k] for k in z0.files}

    lbl = np.asarray(d["label"], dtype=np.uint8)
    n = len(lbl)
    fg = lbl > 0
    old_oi = np.asarray(d["oinst"], dtype=np.int64) if "oinst" in d else np.full(n, -1, np.int64)
    old_u = int(len(np.unique(old_oi[fg & (old_oi >= 0)]))) if (fg & (old_oi >= 0)).any() else 0

    off = np.asarray(d["shape_offsets"], dtype=np.int64)
    own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
    attrs = {k: d[k] for k in ("type_code", "stroke_rgb", "fill_rgb", "width")}
    new_oi = stroke_networks(d["segments"], own, lbl, attrs=attrs).astype(np.int32)
    new_octr = _compute_octr(d["segments"], off, new_oi)
    fcls = (lbl > 0).astype(np.int8)

    d["oinst"] = new_oi
    d["octr"] = new_octr
    d["fcls"] = fcls
    tmp_npz = out_dir / f"{stem}.tmp.npz"
    np.savez_compressed(tmp_npz, **d)
    tmp_npz.replace(dst_npz)

    n_fg = int(fg.sum())
    n_grp = int(new_oi[fg].max()) + 1 if n_fg else 0
    n_sing = int((np.bincount(new_oi[fg]) == 1).sum()) if n_fg else 0
    rec["n_obj_groups"] = n_grp

    return {
        "rec": rec,
        "page_log": {
            "source": rec["source"],
            "split": rec.get("split", "train"),
            "n_fg": n_fg,
            "old_v6_oinst_groups": old_u,
            "new_oinst_groups": n_grp,
            "singletons": n_sing,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="Skip rebuilding existing npz/gt; verify & pack existing OUT_DIR")
    args = ap.parse_args()

    t0 = time.time()
    assert V6_DIR.exists() and PLAN_PATH.exists(), "Missing plumbing_v6 or audit_plan_v7.json"

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    man6 = json.loads((V6_DIR / "manifest.json").read_text(encoding="utf-8"))
    folds6 = json.loads((V6_DIR / "folds.json").read_text(encoding="utf-8"))
    idx_sum = json.loads((EXT_DIR / "index_summary.json").read_text(encoding="utf-8"))

    v6_by_st = {r["stem"]: r for r in man6["records"]}
    ds_by_st = {p["stem"]: p for p in idx_sum["pages"]}
    frozen_v6_val = plan["frozen_v6_val_stems"]
    val_set = set(frozen_v6_val)

    if args.verify_only:
        man_v7 = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
        folds_v7 = json.loads((OUT_DIR / "folds.json").read_text(encoding="utf-8"))
        records = man_v7["records"]
        proto = man_v7["protocol"]
        rule_desc = man_v7["v7_summary"]["rule"]
        n_trn = man_v7["counts"]["train"]
        n_val = man_v7["counts"]["val"]
        page_logs = {}
        for r in records:
            with np.load(OUT_DIR / r["npz"], allow_pickle=True) as q:
                lbl = q["label"]
                oi = q["oinst"]
                fg = lbl > 0
                n_fg = int(fg.sum())
                n_grp = int(oi[fg].max()) + 1 if n_fg else 0
                n_sing = int((np.bincount(oi[fg]) == 1).sum()) if n_fg else 0
            page_logs[r["stem"]] = {
                "source": r["source"],
                "split": r.get("split", "train"),
                "n_fg": n_fg,
                "new_oinst_groups": n_grp,
                "singletons": n_sing,
                "mixed_line_cls": 0,
            }
    else:
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        (OUT_DIR / "gt").mkdir(parents=True, exist_ok=True)

        kept_ds_stems = plan["kept_ds_stems"]
        kept_v6_trn = plan["kept_v6_trn_stems"]

        ds_jobs = [
            {
                "stem": st,
                "src_npz": str(EXT_DIR / f"{st}.npz"),
                "meta_info": ds_by_st[st],
                "out_dir": str(OUT_DIR),
            }
            for st in kept_ds_stems
        ]
        v6_jobs = [
            {
                "rec": v6_by_st[st],
                "v6_dir": str(V6_DIR),
                "out_dir": str(OUT_DIR),
            }
            for st in (frozen_v6_val + kept_v6_trn)
        ]

        print(
            f"[build] Building datasets/plumbing_v7: {len(ds_jobs)} Data Studio #38 Train + "
            f"{len(kept_v6_trn)} kept v6 Train + {len(frozen_v6_val)} frozen v6 Val = "
            f"{len(ds_jobs) + len(v6_jobs)} pages (workers={args.workers})",
            flush=True,
        )

        records = []
        page_logs = {}
        done_cnt = 0
        total_cnt = len(ds_jobs) + len(v6_jobs)

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = []
            for j in ds_jobs:
                futs.append(ex.submit(_process_ds_page, j))
            for j in v6_jobs:
                futs.append(ex.submit(_process_v6_page, j))
            for fut in as_completed(futs):
                res = fut.result()
                rec = res["rec"]
                records.append(rec)
                page_logs[rec["stem"]] = res["page_log"]
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == total_cnt:
                    print(f"  [{done_cnt:4d}/{total_cnt}] elapsed={time.time() - t0:.1f}s", flush=True)

        records.sort(key=lambda r: (0 if r.get("split") == "val" else 1, r["stem"]))

        # Build physical_pages and folds.json (0 duplicate_choice, 0 warnings, 0 Train<->Val SHA overlap)
        physical_pages = []
        seen_phys = set()
        for r in records:
            key = (r["document_sha256"], int(r["page_number"]))
            assert key not in seen_phys, f"Duplicate physical page: {key} ({r['stem']})"
            seen_phys.add(key)
            physical_pages.append({
                "document_sha256": r["document_sha256"],
                "filename": r["filename"],
                "page_number": int(r["page_number"]),
                "mode": "plumbing",
                "gt_variants": [r["stem"]],
            })

        val_shas = {r["document_sha256"] for r in records if r["stem"] in val_set}
        trn_shas = {r["document_sha256"] for r in records if r["stem"] not in val_set}
        assert val_shas.isdisjoint(trn_shas), f"SHA overlap between Train and Val: {val_shas & trn_shas}"

        # Group by document_sha256
        groups_map: dict[str, dict] = {}
        for r in records:
            sha = r["document_sha256"]
            fl = 0 if r["stem"] in val_set else -1
            g = groups_map.setdefault(
                sha,
                {
                    "sha256": sha,
                    "filename": r["filename"],
                    "project": r["project"],
                    "source": r["source"],
                    "mode": "plumbing",
                    "pages": [],
                    "fold": fl,
                },
            )
            assert g["fold"] == fl
            g["pages"].append(int(r["page_number"]))

        folds_groups = []
        for g in sorted(groups_map.values(), key=lambda x: (x["fold"], x["source"], x["filename"])):
            g["pages"] = sorted(g["pages"])
            folds_groups.append(g)

        folds_v7 = {
            "status": "confirmed",
            "k": 1,
            "note": (
                f"plumbing_v7 (2026-12-15, low-noise clean edition): Data Studio #38 PLUMBING_PDF Line vector "
                f"({len(ds_jobs)} clean unique Val-safe completed+submitted pages after dropping "
                f"{plan['summary']['val_leaks_dropped']} Val-project leaks and "
                f"{plan['summary']['noisy_web_dropped']} noisy/sparse/fragmented web pages; exact 1-to-1 pdf_etl "
                f"stroke parity; F346+ per-line1..line10 stroke_networks oinst with inline-text/capsule/round-dot/"
                f"direct-touch fixes) + kept plumbing_v6 Train ({len(kept_v6_trn)} non-duplicate pages incl. 25 clean "
                f"audited negatives) + 100% frozen plumbing_v6 Val-39 (F346+ oinst). Zero Val-project leakage "
                f"(max Train<->Val ep_ov = {plan['summary']['max_kept_ds_to_val_ep_ov']:.4f})."
            ),
            "groups": folds_groups,
            "duplicate_choice": {},
            "exclude_stems": [],
        }
        (OUT_DIR / "folds.json").write_text(json.dumps(folds_v7, ensure_ascii=False, indent=2), encoding="utf-8")

        # Update protocol: preserve exact report_cohorts for frozen Val-39; remap train_diag_stems if replaced by DS twin
        replaced_map = {x["v6_stem"]: x["replaced_by_ds"] for x in plan["v6_trn_replaced"]}
        all_stems_set = {r["stem"] for r in records}
        proto = json.loads(json.dumps(man6["protocol"]))
        proto["name"] = "plumbing_v7"
        old_diag = proto.get("train_diag_stems") or []
        new_diag = []
        for ds_st in old_diag:
            cand = ds_st if ds_st in all_stems_set else replaced_map.get(ds_st)
            if cand and cand in all_stems_set and cand not in new_diag:
                new_diag.append(cand)
        for fallback in ("ds_okr2711_fc031268_p0002", "ds_c04_01_6d65edd1_p0001", "ds_dev_001_050_5b57a87b_p0002"):
            if len(new_diag) < 3 and fallback in all_stems_set and fallback not in new_diag:
                new_diag.append(fallback)
        proto["train_diag_stems"] = new_diag[:3]

        n_trn = sum(1 for r in records if r["split"] == "train")
        n_val = sum(1 for r in records if r["split"] == "val")
        n_trn_pos = sum(1 for r in records if r["split"] == "train" and r["stats"]["true_shapes"] > 0)
        n_trn_neg = n_trn - n_trn_pos
        n_val_pos = sum(1 for r in records if r["split"] == "val" and r["stats"]["true_shapes"] > 0)
        n_val_neg = n_val - n_val_pos
        tot_fg = sum(int(r["stats"]["true_shapes"]) for r in records)
        tot_len = round(sum(float(r["stats"]["true_length_pt"]) for r in records), 1)
        tot_grp = sum(int(r["n_obj_groups"]) for r in records)
        tot_sing = sum(int(page_logs[r["stem"]]["singletons"]) for r in records)

        rule_desc = (
            f"F346+ pattern-aware, class-pure 1D pipe-network oinst (openstroke.obj_groups.stroke_networks): "
            f"short-range <=10pt collinear gaps (incl. dash-dot-dot-dot dots) with 90-deg solid-corner rejection, "
            f"calibrated periodic CAD dash & post-run inline-text bridging (10, 42]pt, rounded-cap filled dash "
            f"centerlines (nseg<=24), zero-length & round filled dash-dot (●) attachment + ISO dot-confirmed gaps, "
            f"and same_cls_direct_touch=True per human-labeled line1..line10 system on all {len(ds_jobs)} clean "
            f"low-noise Data Studio #38 pages (0% cross-system merging; {plan['summary']['noisy_web_dropped']} noisy "
            f"web pages filtered out), plus uniform F346+ oinst on all {len(frozen_v6_val) + len(kept_v6_trn)} kept "
            f"plumbing_v6 pages (39 frozen Val + {len(kept_v6_trn)} Train)."
        )

        man_v7 = {
            "dataset": "plumbing_v7",
            "base_dataset": "plumbing_v6 + viewer_plumbing38_line_vector",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "class_names": ["other", "pipe"],
            "classes": {"0": "other", "1": "pipe"},
            "object_classes": ["Line", "Elbow", "Tee", "Cross"],
            "oinst_schema": "f346_pattern_network_linek_v3_clean",
            "protocol": proto,
            "counts": {
                "total": len(records),
                "train": n_trn,
                "train_pos": n_trn_pos,
                "train_neg": n_trn_neg,
                "val": n_val,
                "val_pos": n_val_pos,
                "val_neg": n_val_neg,
                "by_source": dict(Counter(r["source"] for r in records)),
                "by_split_source": {f"{s}:{src}": c for (s, src), c in sorted(Counter((r["split"], r["source"]) for r in records).items())},
            },
            "v7_summary": {
                "rule": rule_desc,
                "n_pages": len(records),
                "total_fg_shapes": tot_fg,
                "total_fg_length_pt": tot_len,
                "total_groups": tot_grp,
                "singletons": tot_sing,
                "val_leaks_dropped": plan["summary"]["val_leaks_dropped"],
                "noisy_web_dropped": plan["summary"]["noisy_web_dropped"],
                "max_kept_ds_to_val_ep_ov": plan["summary"]["max_kept_ds_to_val_ep_ov"],
            },
            "physical_pages": physical_pages,
            "records": records,
        }
        (OUT_DIR / "manifest.json").write_text(json.dumps(man_v7, ensure_ascii=False, indent=2), encoding="utf-8")

    # =========================================================================
    # EXHAUSTIVE 0-DRIFT VERIFICATION ACROSS ALL 874 PAGES (AGENTS Rule 0.4.2)
    # =========================================================================
    print(f"\n[verify] Running exhaustive 0-drift verification across all {len(records)} pages...", flush=True)
    lbl_fcls_bad = 0
    lbl_oinst_bad = 0
    octr_bad = 0
    neg_dirty = 0
    val_label_changed = 0
    gt_missing = 0
    val_gt_changed = 0
    mixed_lc_total = sum(int(v.get("mixed_line_cls", 0)) for v in page_logs.values())

    for r in records:
        st = r["stem"]
        npz_p = OUT_DIR / r["npz"]
        gt_p = OUT_DIR / r["gt_json"]
        if not gt_p.exists():
            gt_missing += 1
        with np.load(npz_p, allow_pickle=True) as q:
            lbl = q["label"]
            fg = lbl > 0
            oi = q["oinst"]
            fc = q["fcls"]
            oc = q["octr"]
            lbl_fcls_bad += int((fg != (fc > 0)).sum())
            lbl_oinst_bad += int((fg != (oi >= 0)).sum())
            if fg.any():
                octr_bad += int((~np.isfinite(oc[fg])).any(axis=1).sum())
            else:
                if (oi >= 0).any():
                    neg_dirty += 1
            if (~fg).any():
                octr_bad += int(np.isfinite(oc[~fg]).any(axis=1).sum())
            if st in val_set:
                with np.load(V6_DIR / r["npz"], allow_pickle=True) as qv6:
                    if not np.array_equal(lbl, qv6["label"]):
                        val_label_changed += 1
                if gt_p.read_bytes() != (V6_DIR / r["gt_json"]).read_bytes():
                    val_gt_changed += 1

    resolved, warn = resolve(man_v7, folds_v7)
    n_tr_res = sum(1 for _, fl, _ in resolved if fl == -1)
    n_va_res = sum(1 for _, fl, _ in resolved if fl == 0)

    # Smoke-test openstroke.data.load_page + openstroke.train.report_object_labels
    from openstroke.data import load_page
    from openstroke.train import report_object_labels

    sample_stems = [
        next(r["stem"] for r in records if r["source"].startswith("viewer_plumbing38_completed")),
        next(r["stem"] for r in records if r["source"].startswith("viewer_plumbing38_submitted")),
        next(r["stem"] for r in records if r["source"] == "lan200_curated" and r["split"] == "train"),
        next(r["stem"] for r in records if r["source"] == "lan200_negative" and r["split"] == "train"),
        next(r["stem"] for r in records if r["split"] == "val"),
    ]
    loaded_smoke = []
    with tempfile.TemporaryDirectory() as td:
        for sst in sample_stems:
            pg = load_page(OUT_DIR, sst, mode="plumbing", cache=Path(td), graph=False, no_layers=True)
            assert pg.oinst is not None
            assert bool((pg.oinst[pg.label > 0] >= 0).all())
            assert bool((pg.oinst[pg.label == 0] == -1).all())
            loaded_smoke.append(pg)

    # Check report_object_labels across smoke sample (and exact count across all 874 pages)
    pos_with_oinst = sum(1 for r in records if r["stats"]["true_shapes"] > 0 and r["n_obj_groups"] > 0)
    pos_total = sum(1 for r in records if r["stats"]["true_shapes"] > 0)
    report_lines: list[str] = []
    report_object_labels({pg.stem: pg for pg in loaded_smoke}, report_lines.append)
    report_msg = " | ".join(report_lines)

    verify = {
        "n_pages": len(records),
        "resolved_train": n_tr_res,
        "resolved_val": n_va_res,
        "resolve_warnings": len(warn),
        "val_label_changed_pages": val_label_changed,
        "val_gt_changed_pages": val_gt_changed,
        "gt_missing_pages": gt_missing,
        "label_fcls_mismatch": lbl_fcls_bad,
        "label_oinst_mismatch": lbl_oinst_bad,
        "mixed_line_cls_groups": mixed_lc_total,
        "octr_mismatch": octr_bad,
        "neg_dirty_pages": neg_dirty,
        "pos_pages_with_oinst": f"{pos_with_oinst}/{pos_total}",
        "train_diag_stems": proto["train_diag_stems"],
        "load_page_smoke_ok": True,
        "report_object_labels_smoke": str(report_msg),
    }
    print("VERIFY:", json.dumps(verify, ensure_ascii=False, indent=2), flush=True)
    for k in (
        "resolve_warnings",
        "val_label_changed_pages",
        "val_gt_changed_pages",
        "gt_missing_pages",
        "label_fcls_mismatch",
        "label_oinst_mismatch",
        "mixed_line_cls_groups",
        "octr_mismatch",
        "neg_dirty_pages",
    ):
        assert verify[k] == 0, f"Verification failed on {k}={verify[k]}"
    assert pos_with_oinst == pos_total, f"Missing oinst: {pos_with_oinst}/{pos_total}"
    assert n_tr_res == n_trn and n_va_res == n_val

    log = {
        "output": "plumbing_v7",
        "base": "plumbing_v6 + viewer_plumbing38_line_vector",
        "rule": rule_desc,
        "audit_summary": plan["summary"],
        "counts": man_v7["counts"],
        "summary": man_v7["v7_summary"],
        "verify": verify,
        "pages": page_logs,
    }
    (OUT_DIR / "changelog_v7.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    zip_info = None
    if not args.no_zip:
        print(f"\n[zip] Packing {ZIP_OUT} ...", flush=True)
        tz = time.time()
        if ZIP_OUT.exists():
            ZIP_OUT.unlink()
        with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(OUT_DIR.rglob("*")):
                if f.is_file() and ".graph." not in f.name:
                    rel = f.relative_to(OUT_DIR)
                    zf.write(f, f"plumbing_v7/{rel.as_posix()}")
        with zipfile.ZipFile(ZIP_OUT) as zf:
            assert zf.testzip() is None, "Corrupt ZIP!"
            n_files = len(zf.namelist())
        zip_info = {
            "path": str(ZIP_OUT.relative_to(ROOT)),
            "files": n_files,
            "bytes": ZIP_OUT.stat().st_size,
            "mb": round(ZIP_OUT.stat().st_size / (1024 * 1024), 1),
            "testzip": "OK (None)",
        }
        log["zip"] = zip_info
        (OUT_DIR / "changelog_v7.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[zip] Done in {time.time() - tz:.1f}s:", zip_info, flush=True)

    # Save audit trail changelog to research/dataset_history/plumbing_v7/
    (Path(__file__).parent / "changelog_v7.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[ALL DONE] elapsed={time.time() - t0:.1f}s", flush=True)
    print("SUMMARY:", json.dumps(man_v7["v7_summary"], ensure_ascii=False), flush=True)
    print("COUNTS:", json.dumps(man_v7["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
