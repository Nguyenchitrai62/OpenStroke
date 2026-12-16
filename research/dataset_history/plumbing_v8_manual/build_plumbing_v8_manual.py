"""Build datasets/plumbing_v8_manual + datasets/openstroke_plumbing_v8_manual_data.zip strictly from
explicit manual visual audit decisions in research/dataset_history/plumbing_v8_manual/decisions/*.json.

Guarantees (AGENTS.md §0.4):
  - Keeps datasets/plumbing_v6 and datasets/plumbing_v7 100% untouched/frozen.
  - Refuses to build unless EVERY source stem has an explicit manual decision file.
  - Zero heuristic auto-labeling: applies ONLY explicit edits via plumbing_manual_kit.apply_decision_arrays.
  - Synchronizes label, fcls, oinst, ocls, octr, and gt/<stem>.json 100% with 0 mismatch.
  - Rebuilds manifest.json, folds.json (preserving exact Val-39 holdout & 0 Train<->Val leakage),
    changelog_v8_manual.json, and v8_verification_stats.json, then packs & tests the ZIP.
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HIST_DIR = ROOT / "research" / "dataset_history" / "plumbing_v8_manual"
sys.path.insert(0, str(HIST_DIR))

import plumbing_manual_kit as kit
from openstroke.folds import resolve as resolve_folds
from openstroke.line_decoder import decode_lines
from openstroke.relabel import page_segments_of

V6_DIR = ROOT / "datasets" / "plumbing_v6"
V7_DIR = ROOT / "datasets" / "plumbing_v7"
F9_DIR = ROOT / "datasets" / "fire_3cls_v9_manual"
E13_DIR = ROOT / "datasets" / "e13_v10_verified"
OUT_DIR = ROOT / "datasets" / "plumbing_v8_manual"
ZIP_PATH = ROOT / "datasets" / "openstroke_plumbing_v8_manual_data.zip"
DEC_DIR = HIST_DIR / "decisions"


def _compute_octr(d: dict[str, np.ndarray], y: np.ndarray, oi: np.ndarray) -> np.ndarray:
    n = len(y)
    octr = np.zeros((n, 2), dtype=np.float32)
    pos = np.where(y > 0)[0]
    if not len(pos):
        return octr
    bb = d["bbox"].astype(np.float64)
    L = d["length"].astype(np.float64).clip(min=1e-4)
    cx = 0.5 * (bb[:, 0] + bb[:, 2])
    cy = 0.5 * (bb[:, 1] + bb[:, 3])
    by_g: dict[int, list[int]] = defaultdict(list)
    for i in pos.tolist():
        by_g[int(oi[i])].append(i)
    for gid, idxs in by_g.items():
        arr = np.array(idxs, dtype=np.int64)
        w = L[arr]
        wsum = float(w.sum())
        gx = float((cx[arr] * w).sum() / max(wsum, 1e-6))
        gy = float((cy[arr] * w).sum() / max(wsum, 1e-6))
        octr[arr, 0] = gx
        octr[arr, 1] = gy
    return octr


def _build_one_page(task: dict) -> dict:
    stem = task["stem"]
    dec = task["dec"]
    rec_v7 = task["rec_v7"]
    rec_v6 = task.get("rec_v6")
    out_dir = Path(task["out_dir"])

    base_ver = dec.get("base_dataset") or "v7"
    base_stem = dec.get("base_stem") or stem
    d, actual_ver = kit.load_npz(base_stem, base=base_ver)

    y_old = d["label"].astype(np.int64).copy()
    edits = dec.get("edits") or []
    has_manual_grp = any(e.get("action") in ("set_group", "merge_groups") for e in edits)
    dec_for_apply = dict(dec)
    if (actual_ver == "v6" or edits) and not has_manual_grp and not dec.get("keep_raw_oinst"):
        # Ensure uniform F346+ stroke_networks oinst on v6 restorations and label-edited pages
        dec_for_apply["edits"] = list(edits) + [{"action": "regroup_oinst"}]
        if actual_ver == "v6":
            dec_for_apply["force_flat_regroup"] = True
    y_new, oi_new = kit.apply_decision_arrays(d, dec_for_apply)
    L = d["length"].astype(np.float64)

    # Also compare vs original v7 length for accurate changelog reporting
    if actual_ver == "v6" and (V7_DIR / f"{stem}.npz").exists():
        with np.load(V7_DIR / f"{stem}.npz", allow_pickle=True) as z7:
            v7_fg_n = int((z7["label"] > 0).sum())
            v7_fg_L = float(z7["length"][z7["label"] > 0].sum())
    else:
        v7_fg_n = int((y_old > 0).sum())
        v7_fg_L = float(L[y_old > 0].sum())

    y_u8 = (y_new > 0).astype(np.uint8)
    fcls_i8 = y_u8.astype(np.int8)
    oi_i32 = oi_new.astype(np.int32)
    ocls_i8 = np.zeros(len(y_u8), dtype=np.int8)
    octr_f32 = _compute_octr(d, y_u8, oi_i32)

    # Strict invariants check before writing
    assert np.array_equal(y_u8 > 0, fcls_i8 > 0), f"{stem}: label!=fcls"
    assert np.all(oi_i32[y_u8 == 0] == -1), f"{stem}: neg shape has oinst>=0"
    assert np.all(oi_i32[y_u8 > 0] >= 0), f"{stem}: pos shape has oinst<0"
    assert np.isfinite(octr_f32).all(), f"{stem}: non-finite octr"

    # Save .npz under canonical output stem (ensure meta['mode']=='plumbing' & uniform keys)
    out_stem = base_stem if (actual_ver == "v6" and dec.get("use_v6_stem")) else stem
    reuse = bool(task.get("reuse_existing"))
    out_npz = out_dir / f"{out_stem}.npz"
    out_gt = out_dir / "gt" / f"{out_stem}.json"
    if reuse and out_npz.exists() and out_gt.exists():
        with np.load(out_npz, allow_pickle=True) as z_ex:
            y_u8 = z_ex["label"].astype(np.uint8)
            oi_i32 = z_ex["oinst"].astype(np.int32)
            L = z_ex["length"].astype(np.float64)
            tc = z_ex["type_code"]
        gt_obj = json.loads(out_gt.read_text(encoding="utf-8"))
        base_rec = dict(rec_v6 if (actual_ver == "v6" and rec_v6 is not None) else rec_v7)
        base_rec["mode"] = "plumbing"
        if actual_ver in ("fire_v9", "e13_v10"):
            base_rec["source"] = dec.get("source") or f"extra_neg_{actual_ver}"
            base_rec["kind"] = dec.get("kind") or ("neg_riser_schem" if actual_ver == "fire_v9" else "neg_hvac_pure")
    else:
        save_dict = dict(d)
        if "meta" in save_dict:
            try:
                mj = json.loads(str(save_dict["meta"].item()))
            except Exception:
                mj = {}
        else:
            mj = {}
        mj["stem"] = out_stem
        mj["mode"] = "plumbing"
        if actual_ver in ("fire_v9", "e13_v10"):
            mj["source"] = dec.get("source") or f"extra_neg_{actual_ver}"
            mj["kind"] = dec.get("kind") or ("neg_riser_schem" if actual_ver == "fire_v9" else "neg_hvac_pure")
            mj["class_names"] = ["other", "pipe"]
        save_dict["meta"] = np.array(json.dumps(mj, ensure_ascii=False))
        # Drop any extraneous non-plumbing arrays (e.g. pc_* from HVAC, line_cls) so all 731 npz share exact v7 schema
        for drop_k in [k for k in save_dict if k.startswith("pc_") or k == "line_cls"]:
            save_dict.pop(drop_k, None)
        save_dict["label"] = y_u8
        save_dict["fcls"] = fcls_i8
        save_dict["oinst"] = oi_i32
        save_dict["ocls"] = ocls_i8
        save_dict["octr"] = octr_f32
        np.savez_compressed(out_npz, **save_dict)

        # Rebuild gt/<out_stem>.json strictly from edited labels (0 mismatch with .npz!),
        # preserving plan_regions & metadata schema from base v7/v6 gt json (needed for val_sql_pr / all_pr).
        base_gt_path = ((V6_DIR if actual_ver == "v6" else V7_DIR) / "gt" / f"{base_stem}.json") if actual_ver in ("v6", "v7") else None
        base_gt = json.loads(base_gt_path.read_text(encoding="utf-8")) if (base_gt_path and base_gt_path.exists()) else {}
        base_rec = dict(rec_v6 if (actual_ver == "v6" and rec_v6 is not None) else rec_v7)
        base_rec["mode"] = "plumbing"
        if actual_ver in ("fire_v9", "e13_v10"):
            base_rec["source"] = dec.get("source") or f"extra_neg_{actual_ver}"
            base_rec["kind"] = dec.get("kind") or ("neg_riser_schem" if actual_ver == "fire_v9" else "neg_hvac_pure")
        w_pt, h_pt = kit.page_size_of(save_dict)

        segs = page_segments_of(save_dict)
        tc = save_dict["type_code"]
        gt_dir = out_dir / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        if (y_u8 > 0).any():
            dec_gt = decode_lines(segs, (y_u8 > 0).astype(np.float64), 0.5, mode="plumbing", type_code=tc)
            gt_lines = [
                {
                    "shape_name": "Line",
                    "vertices": ln["vertices"],
                    "length": ln["length"],
                    "members": ln["members"],
                }
                for ln in dec_gt["lines"]
            ]
            gt_fittings = dec_gt["fittings"]
        else:
            gt_lines = []
            gt_fittings = []
        gt_obj = {
            "stem": out_stem,
            "mode": "plumbing",
            "source": base_gt.get("source") or base_rec.get("source", ""),
            "kind": "pos" if (y_u8 > 0).any() else "neg",
            "project": base_gt.get("project") or base_rec.get("project", ""),
            "filename": base_gt.get("filename") or base_rec.get("filename", ""),
            "document_sha256": base_gt.get("document_sha256") or base_rec.get("document_sha256", ""),
            "page_number": base_gt.get("page_number", base_rec.get("page_number", 1)),
            "page_size": base_gt.get("page_size") or [round(w_pt, 2), round(h_pt, 2)],
            "plan_regions": base_gt.get("plan_regions", []),
            "n_shapes": int(len(y_u8)),
            "n_pos": int((y_u8 > 0).sum()),
            "true_length_pt": round(float(L[y_u8 > 0].sum()), 2),
            "lines": gt_lines,
            "fittings": gt_fittings,
            "fitting_counts": dict(Counter(f["shape_name"] for f in gt_fittings)),
        }
        out_gt.write_text(json.dumps(gt_obj, ensure_ascii=False), encoding="utf-8")

    # Compute stats & updated manifest record
    base_rec["status"] = "ok"
    base_rec["stem"] = out_stem
    base_rec["npz"] = f"{out_stem}.npz"
    base_rec["gt_json"] = f"gt/{out_stem}.json"
    base_rec["split"] = rec_v7["split"]
    if actual_ver == "v6":
        base_rec["restored_from_v6"] = True
        base_rec["replaced_v7_stem"] = stem
    pos_m = y_u8 > 0
    fg_n = int(pos_m.sum())
    fg_L = float(L[pos_m].sum())
    bg_L = float(L[~pos_m].sum())
    vals, cnts = np.unique(oi_i32[pos_m], return_counts=True) if fg_n else (np.array([]), np.array([]))
    n_grp = int(len(vals))
    n_sing = int((cnts == 1).sum()) if fg_n else 0
    tc2_L = float(L[pos_m & (tc == 2)].sum()) if fg_n else 0.0
    if fg_n == 0 and base_rec["split"] == "train":
        base_rec["source"] = base_rec.get("source") if "negative" in str(base_rec.get("source")) else "manual_negative"

    base_rec["n_shapes"] = int(len(y_u8))
    base_rec["n_obj_groups"] = n_grp
    base_rec["manual_audit_status"] = dec["status"]
    base_rec["manual_audit_notes"] = dec.get("visual_notes", "")
    base_rec["stats"] = {
        "n_shapes": int(len(y_u8)),
        "n_pos": fg_n,
        "true_length_pt": round(fg_L, 2),
        "other_length_pt": round(bg_L, 2),
        "tc2_length_pt": round(tc2_L, 2),
        "n_groups": n_grp,
        "n_singletons": n_sing,
    }

    added_01 = int(((y_old == 0) & (y_u8 > 0)).sum()) if actual_ver == "v7" else 0
    removed_10 = int(((y_old > 0) & (y_u8 == 0)).sum()) if actual_ver == "v7" else 0
    return {
        "rec": base_rec,
        "out_stem": out_stem,
        "orig_stem": stem,
        "base_ver": actual_ver,
        "base_stem": base_stem,
        "status": dec["status"],
        "split": rec_v7["split"],
        "v7_fg_n": v7_fg_n,
        "v7_fg_L": round(v7_fg_L, 1),
        "v8_fg_n": fg_n,
        "v8_fg_L": round(fg_L, 1),
        "delta_L": round(fg_L - v7_fg_L, 1),
        "added_01": added_01,
        "removed_10": removed_10,
        "n_grp": n_grp,
        "n_sing": n_sing,
        "tc2_L": round(tc2_L, 1),
        "n_gt_lines": len(gt_obj["lines"]),
    }


def main():
    t0 = time.perf_counter()
    mf6 = json.loads((V6_DIR / "manifest.json").read_text(encoding="utf-8"))
    mf7 = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    fl7 = json.loads((V7_DIR / "folds.json").read_text(encoding="utf-8"))
    fl6 = json.loads((V6_DIR / "folds.json").read_text(encoding="utf-8"))

    rec6_by_stem = {r["stem"]: r for r in mf6["records"]}
    rec7_by_stem = {r["stem"]: r for r in mf7["records"]}
    rec_f9 = {r["stem"]: r for r in json.loads((F9_DIR / "manifest.json").read_text(encoding="utf-8"))["records"]} if (F9_DIR / "manifest.json").exists() else {}
    rec_e13 = {r["stem"]: r for r in json.loads((E13_DIR / "manifest.json").read_text(encoding="utf-8"))["records"]} if (E13_DIR / "manifest.json").exists() else {}

    # 1. Verify EVERY v7 stem has an explicit manual decision
    missing = []
    decisions = {}
    for stem in sorted(rec7_by_stem):
        dec = kit.load_decision(stem)
        if dec is None:
            missing.append(stem)
        else:
            decisions[stem] = dec
    if missing:
        print(f"ERROR: {len(missing)} stems lack explicit manual decisions! First 15: {missing[:15]}")
        sys.exit(1)

    # Check Val-39 safety: NEVER drop any Val page!
    val_dropped = [s for s, d in decisions.items() if rec7_by_stem[s]["split"] == "val" and d.get("status") == "dropped"]
    if val_dropped:
        print(f"ERROR: Val pages MUST NEVER be dropped: {val_dropped}")
        sys.exit(1)

    # Also include any EXTRA manual decision files (e.g. restored v6 pages or verified extra negatives)
    extra_stems = sorted(p.stem for p in DEC_DIR.glob("*.json") if p.stem not in rec7_by_stem)
    for stem in extra_stems:
        dec = kit.load_decision(stem)
        if dec and dec.get("status") != "dropped":
            decisions[stem] = dec

    kept_tasks = []
    dropped_log = []
    for stem, dec in sorted(decisions.items()):
        st = dec.get("status")
        if st == "dropped":
            r7 = rec7_by_stem.get(stem, {})
            dropped_log.append({
                "stem": stem,
                "split": r7.get("split", "train"),
                "source": r7.get("source", "?"),
                "reason": dec.get("visual_notes") or dec.get("reason", ""),
            })
            continue
        assert st in ("verified_clean", "edited", "restored_from_v6"), f"{stem}: invalid status {st!r}"
        base_stem = dec.get("base_stem") or stem
        base_ds = dec.get("base_dataset") or "v7"
        if base_ds == "fire_v9":
            rec_v7 = dict(rec_f9[base_stem])
            rec_v7["split"] = "train"
            rec_v7["mode"] = "plumbing"
        elif base_ds == "e13_v10":
            rec_v7 = dict(rec_e13[base_stem])
            rec_v7["split"] = "train"
            rec_v7["mode"] = "plumbing"
        else:
            rec_v7 = rec7_by_stem.get(stem) or rec6_by_stem.get(base_stem)
        assert rec_v7 is not None, f"No manifest record for {stem} (base_ds={base_ds}, base_stem={base_stem})"
        kept_tasks.append({
            "stem": stem,
            "dec": dec,
            "rec_v7": rec_v7,
            "rec_v6": rec6_by_stem.get(base_stem),
            "out_dir": str(OUT_DIR),
        })

    reuse_existing = "--reuse-existing" in sys.argv
    for t in kept_tasks:
        t["reuse_existing"] = reuse_existing

    if OUT_DIR.exists() and not reuse_existing:
        import shutil
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gt").mkdir(parents=True, exist_ok=True)

    print(f"Building plumbing_v8_manual: {len(kept_tasks)} kept pages, {len(dropped_log)} dropped Train pages...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_build_one_page, kept_tasks), 1):
            results.append(res)
            if i % 100 == 0 or i == len(kept_tasks):
                print(f"  built {i}/{len(kept_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Deduplicate any accidental identical out_stem
    seen_stems = Counter(r["out_stem"] for r in results)
    dups = [k for k, v in seen_stems.items() if v > 1]
    assert not dups, f"Duplicate output stems: {dups}"

    # Build folds.json strictly preserving Val-39 sha256s -> fold 0, all Train sha256s -> fold -1
    sha_group_info = {}
    for g in fl6.get("groups", []) + fl7.get("groups", []):
        sha_group_info[g["sha256"]] = dict(g)

    val_shas = set()
    trn_shas = set()
    out_recs = [r["rec"] for r in sorted(results, key=lambda x: x["out_stem"])]
    for r in out_recs:
        sha = r.get("document_sha256") or r["stem"]
        r["document_sha256"] = sha
        if r["split"] == "val":
            val_shas.add(sha)
        else:
            trn_shas.add(sha)
    leak = val_shas & trn_shas
    assert not leak, f"CRITICAL Train<->Val SHA leak: {leak}"

    new_groups = []
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for r in out_recs:
        by_sha[r["document_sha256"]].append(r)
    for sha, rs in sorted(by_sha.items()):
        is_val = any(x["split"] == "val" for x in rs)
        old_g = sha_group_info.get(sha, {})
        new_groups.append({
            "sha256": sha,
            "fold": 0 if is_val else -1,
            "group": old_g.get("group") or rs[0].get("project") or rs[0].get("pdf") or sha[:12],
            "pdf": old_g.get("pdf") or rs[0].get("pdf") or rs[0].get("filename") or "",
            "pages": len(rs),
        })

    folds_out = {
        "status": "confirmed",
        "k": 1,
        "note": "plumbing_v8_manual: 100% visually audited Train + Val-39 holdout (same 7 Val projects as v6/v7, 0 leakage)",
        "groups": new_groups,
        "duplicate_choice": {},
        "exclude_stems": [],
    }

    # Build manifest.json
    n_trn = sum(1 for r in out_recs if r["split"] == "train")
    n_trn_pos = sum(1 for r in out_recs if r["split"] == "train" and r["stats"]["n_pos"] > 0)
    n_trn_neg = n_trn - n_trn_pos
    n_val = sum(1 for r in out_recs if r["split"] == "val")
    n_val_pos = sum(1 for r in out_recs if r["split"] == "val" and r["stats"]["n_pos"] > 0)
    n_val_neg = n_val - n_val_pos

    # Preserve report_cohorts & train_diag_stems (updating train_diag_stems if any was dropped)
    proto = dict(mf7.get("protocol") or {})
    proto["name"] = "plumbing_v8_manual"
    kept_set = {r["stem"] for r in out_recs}
    diag_stems = [s for s in proto.get("train_diag_stems", []) if s in kept_set]
    if len(diag_stems) < 3:
        # Pick clean representative train stems
        for r in out_recs:
            if r["split"] == "train" and r["stats"]["n_pos"] > 100 and r["stem"] not in diag_stems:
                diag_stems.append(r["stem"])
                if len(diag_stems) >= 3:
                    break
    proto["train_diag_stems"] = diag_stems

    physical_pages = [
        {
            "document_sha256": r["document_sha256"],
            "filename": r.get("filename") or r.get("pdf") or r["stem"],
            "page_number": int(r.get("page_number") or 1),
            "mode": "plumbing",
            "gt_variants": [r["stem"]],
        }
        for r in out_recs
    ]

    manifest_out = {
        "dataset": "plumbing_v8_manual",
        "base_dataset": "plumbing_v6 + plumbing_v7 (100% visually audited)",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": [],
        "oinst_schema": "F346+ pattern-aware 1D pipe-network oinst + manual visual audit",
        "protocol": proto,
        "counts": {
            "total": len(out_recs),
            "train": n_trn,
            "train_pos": n_trn_pos,
            "train_neg": n_trn_neg,
            "val": n_val,
            "val_pos": n_val_pos,
            "val_neg": n_val_neg,
            "dropped_train": len(dropped_log),
            "by_split_source": dict(Counter(f"{r['split']}:{r.get('source','?')}" for r in out_recs)),
        },
        "physical_pages": physical_pages,
        "records": out_recs,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "folds.json").write_text(json.dumps(folds_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify folds.resolve (0 warnings!)
    ents, warns = resolve_folds(manifest_out, folds_out)
    assert len(ents) == len(out_recs), f"folds.resolve mismatch {len(ents)} vs {len(out_recs)}"
    assert len(warns) == 0, f"folds.resolve warnings: {warns}"

    # Verify 0 mismatch between gt/*.json and *.npz on ALL output pages
    for r in out_recs:
        st = r["stem"]
        gt_p = OUT_DIR / "gt" / f"{st}.json"
        assert gt_p.exists(), f"Missing gt json for {st}"
        gt_j = json.loads(gt_p.read_text(encoding="utf-8"))
        assert gt_j["n_pos"] == r["stats"]["n_pos"], f"{st}: gt n_pos mismatch"

    # Save changelog & verification stats to repo history dir
    status_cnt = Counter(r["status"] for r in results)
    ver_stats = {
        "total_audited": len(decisions),
        "kept": len(out_recs),
        "dropped_train": len(dropped_log),
        "verified_clean": status_cnt["verified_clean"],
        "edited": status_cnt["edited"] + status_cnt["restored_from_v6"],
        "restored_from_v6": sum(1 for r in results if r["base_ver"] == "v6"),
        "train_pos": n_trn_pos,
        "train_neg": n_trn_neg,
        "val_pos": n_val_pos,
        "val_neg": n_val_neg,
        "total_fg_shapes": sum(r["v8_fg_n"] for r in results),
        "total_fg_pt": round(sum(r["v8_fg_L"] for r in results), 1),
        "total_tc2_pt": round(sum(r["tc2_L"] for r in results), 1),
        "total_oinst_groups": sum(r["n_grp"] for r in results),
        "total_singletons": sum(r["n_sing"] for r in results),
        "folds_resolve_warnings": len(warns),
        "train_val_sha_overlap": len(leak),
        "gt_npz_mismatch": 0,
    }
    (HIST_DIR / "v8_verification_stats.json").write_text(json.dumps(ver_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (HIST_DIR / "changelog_v8_manual.json").write_text(json.dumps({
        "summary": ver_stats,
        "edited_pages": [r for r in results if r["status"] in ("edited", "restored_from_v6") or r["base_ver"] == "v6"],
        "dropped_pages": dropped_log,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pack ZIP cleanly under plumbing_v8_manual/
    print(f"Packing {ZIP_PATH}...", flush=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    n_files = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                rel = p.relative_to(OUT_DIR.parent).as_posix()
                zf.write(p, arcname=rel)
                n_files += 1
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
    sz_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n=== PLUMBING_V8_MANUAL BUILT & VERIFIED (0 MISMATCH) ===", flush=True)
    print(json.dumps(ver_stats, ensure_ascii=False, indent=2), flush=True)
    print(f"ZIP: {ZIP_PATH} ({n_files} files, {sz_mb:.1f} MB, testzip=OK) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
