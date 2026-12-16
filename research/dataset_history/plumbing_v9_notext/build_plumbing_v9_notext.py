"""Build `datasets/plumbing_v9_notext` (Train/Val clean) + `datasets/plumbing_v9_test_okr_qc` (73 held-out OKR/QC test)
+ `datasets/openstroke_plumbing_v9_notext_data.zip` strictly from frozen `datasets/plumbing_v8_balanced` and
100%-visually-audited vector-text decisions (`visual_text_decisions.json`).

Guarantees (AGENTS.md §0.4):
  - Keeps datasets/plumbing_v6, v7, v8_manual, v8_balanced 100% untouched/frozen.
  - Zero blind heuristic auto-labeling: removes vector text ONLY on pages explicitly marked APPROVE or
    visually-verified CURED_PARTIAL in `visual_text_decisions.json`.
  - Removes ALL 73 OKR (18) + QC (55) test-reserved pages from Train/Val into `datasets/plumbing_v9_test_okr_qc`,
    plus drops 3 near-exact geometric twins (>=0.85 overlap) from Train to eliminate Train<->Test leakage.
  - Drops 2 mislabeled `neg_hvac` pages containing real chilled-water/condensate/refrigerant pipes, replacing them
    in Val with 2 clean standalone pure air-duct HVAC projects (`TB1.pdf`, `HVAC_MatBang__pages_001-004.pdf`).
  - Replaces `val_viewer` (previously OKR2711) with 19 clean low-overlap `viewer_plumbing38` pages
    (`CTN_DEV400_BOSUNG_051-100.pdf` 11p + `CTN_DEV400_BOSUNG_251-300.pdf` 8p).
  - Synchronizes label, fcls, oinst, ocls, octr, and gt/<stem>.json 100% with 0 mismatch before zipping.
"""
from __future__ import annotations

import json
import os
import shutil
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

from openstroke.folds import resolve as resolve_folds
from openstroke.line_decoder import decode_lines
from openstroke.obj_groups import stroke_networks
from openstroke.relabel import page_segments_of

HERE = Path(__file__).resolve().parent
SRC_DIR = ROOT / "datasets" / "plumbing_v8_balanced"
OUT_MAIN = ROOT / "datasets" / "plumbing_v9_notext"
OUT_TEST = ROOT / "datasets" / "plumbing_v9_test_okr_qc"
ZIP_MAIN = ROOT / "datasets" / "openstroke_plumbing_v9_notext_data.zip"
ZIP_TEST = ROOT / "datasets" / "openstroke_plumbing_v9_test_okr_qc_data.zip"

DECISIONS_JSON = HERE / "visual_text_decisions.json"
REMOVED_IDX_JSON = HERE / "removed_shape_indices.json"

DROPPED_MISLABELED_NEG_HVAC: frozenset[str] = frozenset({
    "neg_hvac_2025_oct_q1_f7616579_p012",  # 96% real Chilled Water / Condensate / Refrigerant 1D pipes
    "neg_hvac_2023_les_hn_f3a6e0ea_p038",  # 99% real VRV Refrigerant / AC-Drain 1D pipes
})

DROPPED_OKR_QC_TWINS: frozenset[str] = frozenset({
    "ds_dev_051_100_39da3fe6_p0005",       # 0.930 geom overlap with ds_qc_051_100_0a326ebe_p0002
    "ds_dev_051_100_39da3fe6_p0027",       # 0.929 geom overlap with ds_qc_051_100_0a326ebe_p0029
    "doc000270_p0002_gt167",               # 0.889 geom overlap with ds_qc_051_100_0a326ebe_p0004
})

VAL_PROJECTS: frozenset[str] = frozenset({
    # Positive (6 diverse projects + 2 clean low-overlap viewer PDFs = 49 pos pages)
    "whitex_factory",                   # 4 tc=2 long filled ribbons + 4 neg schematics
    "sheraton_dn",                      # 4 lan200 (incl. p111, p071) + 2 sqlite_gt
    "chicland_dn",                      # 3 lan200 (dashed multi-object benchmark)
    "parkcity_hn",                      # 8 sqlite_gt + 1 lan200
    "nobu_dn",                          # 5 sqlite_gt
    "s4_tower",                         # 3 lan200
    "ds38_ctn_dev400_bosung_051-100",   # 11 clean low-overlap viewer pages
    "ds38_ctn_dev400_bosung_251-300",   # 8 clean low-overlap viewer pages (total 19 val_viewer)
    # Pure negative (3 standalone pure air-duct HVAC projects + 1 riser schematic project -> 10 neg pages)
    "jrp_0845",                         # 2 riser schematics
    "Y1_10-20.pdf",                     # 2 pure air-duct HVAC plans
    "TB1.pdf",                          # 1 pure air-duct HVAC plan (standalone project)
    "HVAC_MatBang__pages_001-004.pdf",  # 1 pure air-duct HVAC plan (standalone project)
})

TRAIN_DIAG_STEMS: list[str] = [
    "lan_shilla_dn_9c7cc1d4_p013",      # tc=2 long filled ribbon (Train)
    "ds_bs_301_350_d0d38c54_p0001",     # viewer_plumbing38 (Train)
    "doc000261_p0003_gt157",            # sqlite_gt (Train)
]


def _is_okr_qc(r: dict) -> bool:
    s = (r.get("stem", "") + " " + r.get("filename", "") + " " + str(r.get("project", ""))).lower()
    return ("okr2711" in s) or ("_qc_" in s) or ("ctn_qc_" in s)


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
        octr[arr, 0] = float((cx[arr] * w).sum() / max(wsum, 1e-6))
        octr[arr, 1] = float((cy[arr] * w).sum() / max(wsum, 1e-6))
    return octr


def _process_one_page(task: dict) -> dict:
    stem = task["stem"]
    rec = dict(task["rec"])
    rem_idx = task["rem_idx"]  # list[int] or []
    out_dir = Path(task["out_dir"])
    src_npz = SRC_DIR / f"{stem}.npz"
    src_gt = SRC_DIR / "gt" / f"{stem}.json"
    dst_npz = out_dir / f"{stem}.npz"
    dst_gt = out_dir / "gt" / f"{stem}.json"

    if not rem_idx:
        # Unmodified page: copy exact bytes from frozen plumbing_v8_balanced
        shutil.copy2(src_npz, dst_npz)
        shutil.copy2(src_gt, dst_gt)
        with np.load(dst_npz, allow_pickle=True) as z:
            y_u8 = z["label"].astype(np.uint8)
            oi_i32 = z["oinst"].astype(np.int32)
            L = z["length"].astype(np.float64)
            tc = z["type_code"]
        pos_m = y_u8 > 0
        fg_n = int(pos_m.sum())
        fg_L = float(L[pos_m].sum())
        return {
            "rec": rec,
            "stem": stem,
            "edited": False,
            "removed_n": 0,
            "removed_L": 0.0,
            "old_n": fg_n,
            "new_n": fg_n,
            "old_L": round(fg_L, 2),
            "new_L": round(fg_L, 2),
            "old_g": int(rec.get("n_obj_groups", 0)),
            "new_g": int(rec.get("n_obj_groups", 0)),
        }

    # Modified page: drop visually-verified inline vector SHX text shapes (label 1 -> 0) and resync EVERYTHING!
    with np.load(src_npz, allow_pickle=True) as z:
        save_dict = {k: z[k] for k in z.files}
    y_old = save_dict["label"].astype(np.int64).copy()
    oi_old = save_dict["oinst"].astype(np.int64).copy()
    L = save_dict["length"].astype(np.float64)
    tc = save_dict["type_code"]

    old_n = int((y_old > 0).sum())
    old_L = float(L[y_old > 0].sum())
    old_g = int(len(np.unique(oi_old[y_old > 0]))) if old_n else 0

    rem_arr = np.asarray(rem_idx, dtype=np.int64)
    assert np.all(y_old[rem_arr] > 0), f"{stem}: rem_idx contains non-positive shape!"
    removed_L = float(L[rem_arr].sum())

    y_new = y_old.copy()
    y_new[rem_arr] = 0
    pos_m = y_new > 0

    # Rebuild oinst preserving existing per-system (line1..line10) separation via keep_cls = oi_old + 1
    if pos_m.any():
        seg = np.asarray(save_dict["segments"], dtype=np.float64)
        off = np.asarray(save_dict["shape_offsets"], dtype=np.int64)
        own = np.repeat(np.arange(len(y_new), dtype=np.int64), np.diff(off))
        attrs = {k: save_dict[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in save_dict}
        keep_cls = np.where(pos_m, oi_old + 1, 0).astype(np.int64)
        oi_raw = stroke_networks(seg, own, keep_cls, attrs=attrs, same_cls_direct_touch=True).astype(np.int64)
        oi_raw[~pos_m] = -1
        # Compact to contiguous 0..G-1
        pos_i = np.flatnonzero(pos_m)
        uniq = sorted(set(int(v) for v in oi_raw[pos_i]))
        remap = {old: new for new, old in enumerate(uniq)}
        oi_new = np.full(len(y_new), -1, dtype=np.int32)
        for i in pos_i.tolist():
            oi_new[i] = remap[int(oi_raw[i])]
    else:
        oi_new = np.full(len(y_new), -1, dtype=np.int32)

    y_u8 = (y_new > 0).astype(np.uint8)
    fcls_i8 = y_u8.astype(np.int8)
    ocls_i8 = np.zeros(len(y_u8), dtype=np.int8)
    octr_f32 = _compute_octr(save_dict, y_u8, oi_new)

    # Strict invariants before writing
    assert np.array_equal(y_u8 > 0, fcls_i8 > 0), f"{stem}: label!=fcls"
    assert np.all(oi_new[y_u8 == 0] == -1), f"{stem}: neg shape has oinst>=0"
    assert np.all(oi_new[y_u8 > 0] >= 0), f"{stem}: pos shape has oinst<0"
    assert np.isfinite(octr_f32).all(), f"{stem}: non-finite octr"

    save_dict["label"] = y_u8
    save_dict["fcls"] = fcls_i8
    save_dict["oinst"] = oi_new
    save_dict["ocls"] = ocls_i8
    save_dict["octr"] = octr_f32
    np.savez_compressed(dst_npz, **save_dict)

    # Rebuild gt/<stem>.json strictly from updated labels, preserving plan_regions & metadata
    base_gt = json.loads(src_gt.read_text(encoding="utf-8"))
    segs = page_segments_of(save_dict)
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
        gt_lines, gt_fittings = [], []

    new_n = int((y_u8 > 0).sum())
    new_L = float(L[y_u8 > 0].sum())
    bg_L = float(L[y_u8 == 0].sum())
    tc2_L = float(L[(y_u8 > 0) & (tc == 2)].sum()) if new_n else 0.0
    vals, cnts = np.unique(oi_new[y_u8 > 0], return_counts=True) if new_n else (np.array([]), np.array([]))
    new_g = int(len(vals))
    new_sing = int((cnts == 1).sum()) if new_n else 0

    gt_obj = dict(base_gt)
    gt_obj["n_shapes"] = int(len(y_u8))
    gt_obj["n_pos"] = new_n
    gt_obj["true_length_pt"] = round(new_L, 2)
    gt_obj["lines"] = gt_lines
    gt_obj["fittings"] = gt_fittings
    gt_obj["fitting_counts"] = dict(Counter(f["shape_name"] for f in gt_fittings))
    dst_gt.write_text(json.dumps(gt_obj, ensure_ascii=False), encoding="utf-8")

    # Update manifest record
    rec["n_shapes"] = int(len(y_u8))
    rec["n_obj_groups"] = new_g
    rec["v9_notext_edited"] = True
    rec["v9_notext_note"] = task["note"]
    rec["stats"] = {
        "n_shapes": int(len(y_u8)),
        "n_pos": new_n,
        "true_length_pt": round(new_L, 2),
        "other_length_pt": round(bg_L, 2),
        "tc2_length_pt": round(tc2_L, 2),
        "n_groups": new_g,
        "n_singletons": new_sing,
    }
    return {
        "rec": rec,
        "stem": stem,
        "edited": True,
        "removed_n": int(len(rem_arr)),
        "removed_L": round(removed_L, 2),
        "old_n": old_n,
        "new_n": new_n,
        "old_L": round(old_L, 2),
        "new_L": round(new_L, 2),
        "old_g": old_g,
        "new_g": new_g,
    }


def _verify_dataset(ds_dir: Path, name: str) -> dict:
    mf = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    fl = json.loads((ds_dir / "folds.json").read_text(encoding="utf-8"))
    res, warn = resolve_folds(mf, fl)
    assert warn == [], f"{name}: folds.resolve warnings: {warn}"
    assert len(res) == len(mf["records"]), f"{name}: folds count mismatch"

    mismatches = 0
    tot_pos_n = 0
    tot_pos_L = 0.0
    tot_groups = 0
    for r in mf["records"]:
        s = r["stem"]
        with np.load(ds_dir / f"{s}.npz", allow_pickle=True) as z:
            y = z["label"].astype(np.uint8)
            fc = z["fcls"]
            oi = z["oinst"]
            oc = z["ocls"]
            octr = z["octr"]
            L = z["length"].astype(np.float64)
        gt = json.loads((ds_dir / "gt" / f"{s}.json").read_text(encoding="utf-8"))
        pos_m = y > 0
        n_pos = int(pos_m.sum())
        L_pos = float(L[pos_m].sum())
        ok = (
            np.array_equal(pos_m, fc > 0)
            and bool(np.all(oi[~pos_m] == -1))
            and (not n_pos or (int(oi[pos_m].min()) == 0 and len(np.unique(oi[pos_m])) == int(oi[pos_m].max()) + 1))
            and bool(np.isfinite(octr).all())
            and gt["n_pos"] == n_pos
            and abs(float(gt["true_length_pt"]) - L_pos) <= 0.15
            and int(r["stats"]["n_pos"]) == n_pos
            and abs(float(r["stats"]["true_length_pt"]) - L_pos) <= 0.15
        )
        if not ok:
            mismatches += 1
            print(f"  [MISMATCH] {name}/{s}: npz=({n_pos},{L_pos:.2f}) gt=({gt['n_pos']},{gt['true_length_pt']})")
        tot_pos_n += n_pos
        tot_pos_L += L_pos
        if n_pos:
            tot_groups += int(len(np.unique(oi[pos_m])))
    assert mismatches == 0, f"{name}: {mismatches} mismatches!"
    return {
        "pages": len(mf["records"]),
        "mismatches": mismatches,
        "folds_warnings": len(warn),
        "tot_pos_shapes": tot_pos_n,
        "tot_pos_length_pt": round(tot_pos_L, 1),
        "tot_obj_groups": tot_groups,
    }


def _pack_zip(ds_dir: Path, zip_path: Path) -> tuple[int, float]:
    prefix = ds_dir.name
    if zip_path.exists():
        zip_path.unlink()
    files = sorted(
        [ds_dir / "manifest.json", ds_dir / "folds.json"]
        + list(ds_dir.glob("*.npz"))
        + list((ds_dir / "gt").glob("*.json"))
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(ds_dir)
            comp = zipfile.ZIP_STORED if p.suffix == ".npz" else zipfile.ZIP_DEFLATED
            zf.write(p, f"{prefix}/{rel.as_posix()}", compress_type=comp)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt ZIP entry: {bad}"
        n_files = len(zf.namelist())
    mb = zip_path.stat().st_size / (1024 * 1024)
    return n_files, round(mb, 1)


def main():
    t0 = time.perf_counter()
    mf_src = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))
    fl_src = json.loads((SRC_DIR / "folds.json").read_text(encoding="utf-8"))
    decisions = json.loads(DECISIONS_JSON.read_text(encoding="utf-8"))
    removed_map = json.loads(REMOVED_IDX_JSON.read_text(encoding="utf-8"))

    # Partition source 731 records into: MAIN (plumbing_v9_notext), TEST (73 OKR/QC), DROPPED (5)
    main_tasks, test_tasks, dropped_log = [], [], []
    for r in mf_src["records"]:
        stem = r["stem"]
        if stem in DROPPED_MISLABELED_NEG_HVAC:
            dropped_log.append({"stem": stem, "reason": "mislabeled_neg_hvac_contains_real_chilled_water_condensate_ref_pipes"})
            continue
        if stem in DROPPED_OKR_QC_TWINS:
            dropped_log.append({"stem": stem, "reason": "near_exact_geometric_twin_of_okr_qc_test_page"})
            continue
        rem = removed_map.get(stem, [])
        dec_note = decisions.get(stem, {}).get("note", "")
        if _is_okr_qc(r):
            test_tasks.append({"stem": stem, "rec": r, "rem_idx": rem, "note": dec_note, "out_dir": str(OUT_TEST)})
        else:
            main_tasks.append({"stem": stem, "rec": r, "rem_idx": rem, "note": dec_note, "out_dir": str(OUT_MAIN)})

    assert len(test_tasks) == 73, f"Expected 73 OKR+QC pages, got {len(test_tasks)}"
    assert len(dropped_log) == 5, f"Expected 5 dropped pages, got {len(dropped_log)}"
    assert len(main_tasks) == 653, f"Expected 653 main pages, got {len(main_tasks)}"

    for out_d in (OUT_MAIN, OUT_TEST):
        if out_d.exists():
            shutil.rmtree(out_d)
        (out_d / "gt").mkdir(parents=True, exist_ok=True)

    print(f"Building plumbing_v9_notext ({len(main_tasks)}p) + plumbing_v9_test_okr_qc ({len(test_tasks)}p)...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        main_res = list(ex.map(_process_one_page, main_tasks))
        test_res = list(ex.map(_process_one_page, test_tasks))
    print(f"  Processed {len(main_res)} main + {len(test_res)} test pages in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build MAIN manifest.json + folds.json with balanced zero-leak Val split
    sha_to_fold: dict[str, int] = {}
    val_lan_tc0, val_lan_tc2, val_sql, val_viewer, val_neg_sch, val_neg_hvac = [], [], [], [], [], []
    tr_shas, va_shas, tr_projs, va_projs = set(), set(), set(), set()
    main_recs = []
    for res in main_res:
        r = res["rec"]
        stem = r["stem"]
        assert "okr2711" not in stem.lower() and "_qc_" not in stem.lower(), f"OKR/QC leaked into main: {stem}"
        proj = r.get("project") or r.get("filename") or stem
        sha = r["document_sha256"]
        is_val = proj in VAL_PROJECTS
        fold = 0 if is_val else -1
        if sha in sha_to_fold and sha_to_fold[sha] != fold:
            raise RuntimeError(f"SHA {sha} split across Train and Val: {stem} ({proj})")
        sha_to_fold[sha] = fold
        r["split"] = "val" if is_val else "train"
        if is_val:
            va_shas.add(sha); va_projs.add(proj)
            is_pos = int(r["stats"]["n_pos"]) > 0
            if not is_pos:
                (val_neg_hvac if "hvac" in stem.lower() else val_neg_sch).append(stem)
            elif r.get("source") == "sqlite_gt":
                val_sql.append(stem)
            elif str(r.get("source", "")).startswith("viewer_"):
                val_viewer.append(stem)
            else:
                tc2_L = float(r["stats"]["tc2_length_pt"])
                pos_L = float(r["stats"]["true_length_pt"])
                (val_lan_tc2 if (pos_L > 0 and tc2_L / pos_L >= 0.30) else val_lan_tc0).append(stem)
        else:
            tr_shas.add(sha); tr_projs.add(proj)
        main_recs.append(r)

    assert not (tr_shas & va_shas), "Train<->Val SHA leakage!"
    assert not (tr_projs & va_projs), "Train<->Val project leakage!"
    test_shas = {res["rec"]["document_sha256"] for res in test_res}
    test_projs = {res["rec"].get("project") or res["rec"].get("filename") for res in test_res}
    assert not ((tr_shas | va_shas) & test_shas), "Main<->Test OKR/QC SHA leakage!"
    assert not ((tr_projs | va_projs) & test_projs), "Main<->Test OKR/QC project leakage!"

    # Groups for folds.json (keep only shas present in main)
    old_g_by_sha = {g["sha256"]: g for g in fl_src["groups"]}
    main_groups = []
    for sha, fold in sorted(sha_to_fold.items()):
        g2 = dict(old_g_by_sha[sha])
        g2["fold"] = fold
        main_groups.append(g2)

    main_folds = {
        "status": "confirmed",
        "k": 1,
        "note": (
            f"Clean zero-OKR/QC, zero-text, zero-mislabeled-neg_hvac balanced split for plumbing_v9_notext. "
            f"Train={sum(1 for r in main_recs if r['split']=='train')} "
            f"({sum(1 for r in main_recs if r['split']=='train' and r['stats']['n_pos']>0)} pos / "
            f"{sum(1 for r in main_recs if r['split']=='train' and r['stats']['n_pos']==0)} neg) | "
            f"Val={sum(1 for r in main_recs if r['split']=='val')} "
            f"({sum(1 for r in main_recs if r['split']=='val' and r['stats']['n_pos']>0)} pos / "
            f"{sum(1 for r in main_recs if r['split']=='val' and r['stats']['n_pos']==0)} neg). "
            f"73 OKR+QC pages isolated in datasets/plumbing_v9_test_okr_qc."
        ),
        "groups": main_groups,
        "duplicate_choice": {},
        "exclude_stems": [],
    }
    main_protocol = {
        "name": "plumbing_v9_notext",
        "sampling": None,
        "select": None,
        "report_cohorts": {
            "val_lan_tc0": sorted(val_lan_tc0),
            "val_lan_tc2": sorted(val_lan_tc2),
            "val_sql": sorted(val_sql),
            "val_viewer": sorted(val_viewer),
            "val_neg_sch": sorted(val_neg_sch),
            "val_neg_hvac": sorted(val_neg_hvac),
        },
        "train_diag_stems": list(TRAIN_DIAG_STEMS),
    }
    main_stem_set = {r["stem"] for r in main_recs}
    main_phys = []
    for pp in mf_src.get("physical_pages") or []:
        gv = [s for s in (pp.get("gt_variants") or []) if s in main_stem_set]
        if gv:
            main_phys.append({**pp, "gt_variants": gv})
    main_mf = dict(mf_src)
    main_mf["dataset"] = "plumbing_v9_notext"
    main_mf["base_dataset"] = "datasets/plumbing_v8_balanced"
    main_mf["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    main_mf["physical_pages"] = main_phys
    main_mf["records"] = main_recs
    main_mf["protocol"] = main_protocol
    main_mf["counts"] = {
        "total_pages": len(main_recs),
        "train_pages": sum(1 for r in main_recs if r["split"] == "train"),
        "val_pages": sum(1 for r in main_recs if r["split"] == "val"),
        "train_pos": sum(1 for r in main_recs if r["split"] == "train" and r["stats"]["n_pos"] > 0),
        "train_neg": sum(1 for r in main_recs if r["split"] == "train" and r["stats"]["n_pos"] == 0),
        "val_pos": sum(1 for r in main_recs if r["split"] == "val" and r["stats"]["n_pos"] > 0),
        "val_neg": sum(1 for r in main_recs if r["split"] == "val" and r["stats"]["n_pos"] == 0),
    }
    (OUT_MAIN / "manifest.json").write_text(json.dumps(main_mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_MAIN / "folds.json").write_text(json.dumps(main_folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build TEST (plumbing_v9_test_okr_qc) manifest.json + folds.json (all fold=0 for direct scoring!)
    test_recs = []
    test_shas_list = set()
    for res in test_res:
        r = res["rec"]
        r["split"] = "test"
        test_shas_list.add(r["document_sha256"])
        test_recs.append(r)
    test_groups = [dict(old_g_by_sha[sha], fold=0) for sha in sorted(test_shas_list)]
    test_folds = {
        "status": "confirmed",
        "k": 1,
        "note": "73 held-out OKR (18) + QC (55) plumbing test pages (100% excluded from plumbing_v9_notext Train/Val, visually cleaned of inline vector SHX text).",
        "groups": test_groups,
        "duplicate_choice": {},
        "exclude_stems": [],
    }
    test_stem_set = {r["stem"] for r in test_recs}
    test_phys = []
    for pp in mf_src.get("physical_pages") or []:
        gv = [s for s in (pp.get("gt_variants") or []) if s in test_stem_set]
        if gv:
            test_phys.append({**pp, "gt_variants": gv})
    test_mf = dict(mf_src)
    test_mf["dataset"] = "plumbing_v9_test_okr_qc"
    test_mf["base_dataset"] = "datasets/plumbing_v8_balanced"
    test_mf["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    test_mf["physical_pages"] = test_phys
    test_mf["records"] = test_recs
    test_mf["protocol"] = {
        "name": "plumbing_v9_test_okr_qc",
        "report_cohorts": {
            "test_okr2711": sorted(r["stem"] for r in test_recs if "okr2711" in r["stem"].lower()),
            "test_qc_001_050": sorted(r["stem"] for r in test_recs if "qc_001_050" in r["stem"].lower()),
            "test_qc_051_100": sorted(r["stem"] for r in test_recs if "qc_051_100" in r["stem"].lower()),
        },
    }
    test_mf["counts"] = {"total_pages": len(test_recs), "test_okr": 18, "test_qc": 55}
    (OUT_TEST / "manifest.json").write_text(json.dumps(test_mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_TEST / "folds.json").write_text(json.dumps(test_folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Strict 0-mismatch verification on BOTH datasets BEFORE packing ZIPs!
    print("Verifying 0 mismatch on plumbing_v9_notext and plumbing_v9_test_okr_qc...", flush=True)
    ver_main = _verify_dataset(OUT_MAIN, "plumbing_v9_notext")
    ver_test = _verify_dataset(OUT_TEST, "plumbing_v9_test_okr_qc")
    print("  VERIFIED MAIN:", ver_main)
    print("  VERIFIED TEST:", ver_test)

    # Save audit history files to research/dataset_history/plumbing_v9_notext/
    (HERE / "folds.json").write_text(json.dumps(main_folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "protocol.json").write_text(json.dumps(main_protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    changelog = {
        "base_dataset": "datasets/plumbing_v8_balanced",
        "dropped_pages": dropped_log,
        "moved_to_test_okr_qc": sorted(r["stem"] for r in test_recs),
        "edited_main": [
            {k: x[k] for k in ("stem", "removed_n", "removed_L", "old_n", "new_n", "old_L", "new_L", "old_g", "new_g")}
            for x in main_res if x["edited"]
        ],
        "edited_test": [
            {k: x[k] for k in ("stem", "removed_n", "removed_L", "old_n", "new_n", "old_L", "new_L", "old_g", "new_g")}
            for x in test_res if x["edited"]
        ],
        "counts_main": main_mf["counts"],
        "val_cohorts": {k: len(v) for k, v in main_protocol["report_cohorts"].items()},
        "verification_main": ver_main,
        "verification_test": ver_test,
    }
    (HERE / "changelog_v9_notext.json").write_text(json.dumps(changelog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Pack standalone ZIPs
    print("Packing standalone ZIPs...", flush=True)
    n_z_main, mb_main = _pack_zip(OUT_MAIN, ZIP_MAIN)
    n_z_test, mb_test = _pack_zip(OUT_TEST, ZIP_TEST)
    print(f"  ZIP MAIN: {ZIP_MAIN.name} ({n_z_main} files, {mb_main} MB, testzip=None)")
    print(f"  ZIP TEST: {ZIP_TEST.name} ({n_z_test} files, {mb_test} MB, testzip=None)")
    print(f"Done in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
