"""Build clean ``datasets/plumbing_v4`` from ``datasets/plumbing_v3`` (F270).

Eliminates ALL three data/label contradictions proven by forensic + live counterfactual audit on E157:
  1. **SQLite GT mixed-sheet contradiction (Train 67p):** On ``sqlite_gt`` sheets, ``plan_regions`` cover a
     median of only 28.9% of the sheet while ~385k pt (1.47x MORE than all positive pipes!) of identical
     2D/3D isometric plumbing riser diagrams on the EXACT SAME pipe layers sit outside ``plan_regions`` labeled
     ``y=0`` — poisoning Train gradients, ``StyleAndGlobalVirtualContext``, and ``paste``.
     -> Crops all 67 ``sqlite_gt`` Train pages cleanly to ``plan_regions`` (+24 pt architectural margin,
        retaining 100.0% of true floor-plan pipes while stripping ~385k pt of contradictory outside-PR pipes).
  2. **Conflicting 1D floor-plan negatives (Train):** Removes the 9 ``neg_elc`` (4p) + ``neg_elv`` (5p)
     single-line architectural floor plans (visually indistinguishable from monochrome plumbing floor plans
     under ``restyle_mode='line'``), keeping all 25 clean structural negatives (15 ``neg_plumb_schem``,
     5 ``neg_hvac``, 3 ``neg_plumb_legend``, 2 ``neg_plumb_detail``).
  3. **100% Frozen 39-page Val + Per-Cohort & Plan-Region Reporting:** Keeps ALL 39 Val pages byte-for-byte
     identical to ``plumbing_v2`` / ``plumbing_v3`` (zero leakage, zero Val cherry-picking) and attaches
     ``manifest["protocol"]["report_cohorts"]`` + ``train_diag_stems`` (AGENTS.md §0.12) so every epoch logs
     ``val_lan_tc0``, ``val_lan_tc2``, ``val_sql`` (full & ``_pr``), ``val_neg_sch``, ``all_pr``, and ``train3``.

Note: Universal AutoCAD triangulated ``tc=2`` wide-polyline canonicalization (``whitex_factory`` / ``shilla_dn``)
lives in ``openstroke/ribbon.py`` (applied identically to train cache & live inference across ALL CAD systems),
preserving original raw ``Page.length`` for exact apples-to-apples F2 comparison.
"""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "datasets" / "plumbing_v3"
OUT_DIR = ROOT / "datasets" / "plumbing_v4"
GT_OUT = OUT_DIR / "gt"

DROP_TRAIN_NEG_KINDS = {"neg_elc", "neg_elv"}
PLAN_MARGIN_PT = 24.0

# Frozen 6 Val pages with AutoCAD triangulated tc=2 wide-polyline pipes (>50% of page true length)
VAL_TC2_STEMS = {
    "lan_shilla_dn_9c7cc1d4_p013",
    "lan_shilla_dn_9c7cc1d4_p019",
    "lan_whitex_factory_149929c7_p002",
    "lan_whitex_factory_149929c7_p006",
    "lan_whitex_factory_149929c7_p007",
    "lan_whitex_factory_149929c7_p008",
}

TRAIN_DIAG_STEMS = [
    "lan_ct04_hy_10b861af_p003",
    "doc000261_p0003_gt157",
    "lan_hampton_ht_66d982fa_p008",
]


def _in_plan_mask(bbox: np.ndarray, plan_regions: list, margin: float = PLAN_MARGIN_PT) -> np.ndarray:
    n = len(bbox)
    if not plan_regions:
        return np.ones(n, dtype=bool)
    ok = ~np.isnan(bbox[:, 0])
    cx = np.where(ok, 0.5 * (bbox[:, 0] + bbox[:, 2]), -1e9)
    cy = np.where(ok, 0.5 * (bbox[:, 1] + bbox[:, 3]), -1e9)
    m = np.zeros(n, dtype=bool)
    for pr in plan_regions:
        arr = np.asarray(pr, dtype=np.float64)
        if arr.ndim == 1 and len(arr) == 4:
            x0, y0, x1, y1 = arr
        elif arr.ndim == 2 and len(arr) >= 2:
            x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
            x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
        else:
            continue
        m |= (cx >= x0 - margin) & (cx <= x1 + margin) & (cy >= y0 - margin) & (cy <= y1 + margin)
    return m


def _crop_npz_to_plan_regions(src_npz: Path, dst_npz: Path, plan_regions: list) -> dict:
    """Crop a ``sqlite_gt`` Train page npz to shapes inside ``plan_regions`` (+margin) or ``label > 0``."""
    with np.load(src_npz, allow_pickle=True) as z:
        raw = {k: z[k] for k in z.files}

    n = len(raw["label"])
    off = raw["shape_offsets"].astype(np.int64)
    seg = raw["segments"]
    lab = raw["label"]
    bbox = raw["bbox"].astype(np.float64)
    L = raw["length"].astype(np.float64)
    lid = raw["layer_id"]

    in_pr = _in_plan_mask(bbox, plan_regions, margin=PLAN_MARGIN_PT)
    pos_lids = set(lid[lab > 0].tolist())
    dropped_same_layer_y0 = float(L[(~in_pr) & (lab == 0) & np.isin(lid, list(pos_lids))].sum())
    keep = in_pr | (lab > 0)
    keep_idx = np.flatnonzero(keep)

    # Rebuild contiguous segments + shape_offsets for kept shapes
    nseg = np.diff(off)
    kept_nseg = nseg[keep_idx]
    new_off = np.empty(len(keep_idx) + 1, dtype=off.dtype)
    new_off[0] = 0
    np.cumsum(kept_nseg, out=new_off[1:])
    if len(keep_idx) and new_off[-1] > 0:
        seg_parts = [seg[int(off[i]):int(off[i + 1])] for i in keep_idx.tolist() if off[i + 1] > off[i]]
        new_seg = np.concatenate(seg_parts, axis=0) if seg_parts else np.zeros((0, 4), dtype=seg.dtype)
    else:
        new_seg = np.zeros((0, 4), dtype=seg.dtype)

    out_arrays = {}
    for k, v in raw.items():
        if k == "segments":
            out_arrays[k] = new_seg
        elif k == "shape_offsets":
            out_arrays[k] = new_off
        elif k == "meta":
            meta = json.loads(str(v))
            meta["label_schema"] = "plumbing_v4_pr_crop"
            meta["cropped_to_plan_regions"] = True
            meta["n_shapes_before_crop"] = int(n)
            out_arrays[k] = np.array(json.dumps(meta, ensure_ascii=False))
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n and k != "layer_names":
            out_arrays[k] = v[keep_idx]
        else:
            out_arrays[k] = v

    np.savez_compressed(dst_npz, **out_arrays)
    lab_k = out_arrays["label"]
    L_k = out_arrays["length"].astype(np.float64)
    return {
        "n_before": int(n),
        "n_after": int(len(keep_idx)),
        "true_shapes": int((lab_k > 0).sum()),
        "true_length_pt": round(float(L_k[lab_k > 0].sum()), 1),
        "other_length_pt": round(float(L_k[lab_k == 0].sum()), 1),
        "dropped_same_layer_y0_pt": round(dropped_same_layer_y0, 1),
    }


def main() -> None:
    t0 = time.time()
    assert (SRC_DIR / "manifest.json").is_file(), f"Missing {SRC_DIR / 'manifest.json'}"
    mf3 = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))
    folds3 = json.loads((SRC_DIR / "folds.json").read_text(encoding="utf-8"))

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GT_OUT.mkdir(parents=True, exist_ok=True)

    kept_records = []
    dropped_records = []
    crop_stats_tot = {"pages": 0, "n_before": 0, "n_after": 0, "dropped_same_layer_y0_pt": 0.0}

    for rec in mf3["records"]:
        stem = rec["stem"]
        split = rec["split"]
        source = rec["source"]
        kind = rec["kind"]

        # Drop conflicting 1D ELC/ELV floor-plan negatives from Train ONLY (Val stays 100% frozen!)
        if split == "train" and kind in DROP_TRAIN_NEG_KINDS:
            dropped_records.append({"stem": stem, "kind": kind, "project": rec["project"]})
            continue

        src_npz = SRC_DIR / rec["npz"]
        dst_npz = OUT_DIR / rec["npz"]
        src_gt = SRC_DIR / rec["gt_json"]
        dst_gt = OUT_DIR / rec["gt_json"]
        shutil.copy2(src_gt, dst_gt)

        new_rec = json.loads(json.dumps(rec))
        if split == "train" and source == "sqlite_gt":
            gj = json.loads(src_gt.read_text(encoding="utf-8"))
            prs = gj.get("plan_regions") or []
            if prs:
                cs = _crop_npz_to_plan_regions(src_npz, dst_npz, prs)
                crop_stats_tot["pages"] += 1
                crop_stats_tot["n_before"] += cs["n_before"]
                crop_stats_tot["n_after"] += cs["n_after"]
                crop_stats_tot["dropped_same_layer_y0_pt"] += cs["dropped_same_layer_y0_pt"]
                new_rec["stats"]["n_shapes"] = cs["n_after"]
                new_rec["stats"]["true_shapes"] = cs["true_shapes"]
                new_rec["stats"]["true_length_pt"] = cs["true_length_pt"]
                new_rec["stats"]["other_length_pt"] = cs["other_length_pt"]
                new_rec["cropped_to_plan_regions"] = True
            else:
                shutil.copy2(src_npz, dst_npz)
        else:
            # Val pages (100% frozen!) + Train LAN/Neg pages copied byte-for-byte
            shutil.copy2(src_npz, dst_npz)
        kept_records.append(new_rec)

    # Hard verification: Val stems MUST match plumbing_v3 100.0% identically!
    v3_val = {r["stem"] for r in mf3["records"] if r["split"] == "val"}
    v4_val = {r["stem"] for r in kept_records if r["split"] == "val"}
    assert v4_val == v3_val, f"VAL STEM DRIFT! diff={v4_val ^ v3_val}"
    tr_recs = [r for r in kept_records if r["split"] == "train"]
    va_recs = [r for r in kept_records if r["split"] == "val"]
    assert not ({r["project"] for r in tr_recs} & {r["project"] for r in va_recs}), "PROJECT LEAKAGE!"

    # Build explicit Val diagnostic cohorts (zero change to primary frozen 'all' metric!)
    val_lan_tc0 = sorted(r["stem"] for r in va_recs if r["source"] == "lan200_curated" and r["stem"] not in VAL_TC2_STEMS)
    val_lan_tc2 = sorted(r["stem"] for r in va_recs if r["stem"] in VAL_TC2_STEMS)
    val_sql = sorted(r["stem"] for r in va_recs if r["source"] == "sqlite_gt")
    val_neg_sch = sorted(r["stem"] for r in va_recs if r["kind"] != "pos")
    assert len(val_lan_tc0) + len(val_lan_tc2) + len(val_sql) + len(val_neg_sch) == len(va_recs)

    # Filter folds.json groups to match kept records cleanly (key is "sha256" in folds.json!)
    kept_shas = {r["document_sha256"] for r in kept_records}
    folds4 = json.loads(json.dumps(folds3))
    folds4["groups"] = [g for g in folds3["groups"] if g.get("sha256") in kept_shas]
    assert len(folds4["groups"]) > 0, "folds4['groups'] is empty!"
    folds4["note"] = (
        f"plumbing_v4 clean project-grouped split: fold 0 = frozen Val ({len(va_recs)}p, 100% identical to v2/v3), "
        f"fold -1 = Train ({len(tr_recs)}p: 67 PR-cropped sqlite_gt + 103 lan_curated + 25 clean negs; dropped 9 ELC/ELV negs)."
    )
    (OUT_DIR / "folds.json").write_text(json.dumps(folds4, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build manifest.json (compatible with openstroke.train + protocol report_cohorts & train_diag_stems)
    physical_pages = [
        {
            "document_sha256": r["document_sha256"],
            "filename": r["filename"],
            "mode": "plumbing",
            "page_number": r["page_number"],
            "gt_variants": [r["stem"]],
        }
        for r in kept_records
    ]
    tr_tot_n = sum(r["stats"]["n_shapes"] for r in tr_recs)
    tr_pos_n = sum(r["stats"]["true_shapes"] for r in tr_recs)
    tr_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in tr_recs)
    tr_pos_l = sum(r["stats"]["true_length_pt"] for r in tr_recs)
    va_tot_n = sum(r["stats"]["n_shapes"] for r in va_recs)
    va_pos_n = sum(r["stats"]["true_shapes"] for r in va_recs)
    va_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in va_recs)
    va_pos_l = sum(r["stats"]["true_length_pt"] for r in va_recs)

    manifest4 = {
        "dataset": "plumbing_v4",
        "base_dataset": "plumbing_v3",
        "created_at": "2026-11-30",
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": ["Line", "Elbow", "Tee", "Cross"],
        "protocol": {
            "name": "plumbing_v4",
            "sampling": None,
            "select": None,
            "report_cohorts": {
                "val_lan_tc0": val_lan_tc0,
                "val_lan_tc2": val_lan_tc2,
                "val_sql": val_sql,
                "val_neg_sch": val_neg_sch,
            },
            "train_diag_stems": [s for s in TRAIN_DIAG_STEMS if any(r["stem"] == s for r in tr_recs)],
        },
        "v4_upgrades": {
            "sqlite_gt_train_cropped_to_plan_regions": crop_stats_tot,
            "dropped_conflicting_train_negs": dropped_records,
            "val_frozen_identical_to_v2_v3": True,
            "universal_ribbon_canonicalizer": "openstroke/ribbon.py (DATA_VERSION=f1p16r1, GRAPH_VERSION=g5)",
        },
        "summary": {
            "total_pages": len(kept_records),
            "train_pages": len(tr_recs),
            "val_pages": len(va_recs),
            "train_by_source": dict(Counter(r["source"] for r in tr_recs)),
            "train_by_kind": dict(Counter(r["kind"] for r in tr_recs)),
            "val_by_source": dict(Counter(r["source"] for r in va_recs)),
            "val_by_kind": dict(Counter(r["kind"] for r in va_recs)),
            "train_shapes": int(tr_tot_n),
            "train_true_shapes": int(tr_pos_n),
            "train_true_len_share": round(tr_pos_l / max(tr_tot_l, 1e-9), 4),
            "val_shapes": int(va_tot_n),
            "val_true_shapes": int(va_pos_n),
            "val_true_len_share": round(va_pos_l / max(va_tot_l, 1e-9), 4),
        },
        "records": kept_records,
        "physical_pages": physical_pages,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest4, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nBuilt datasets/plumbing_v4 in {time.time() - t0:.1f}s!")
    print(f"  Train: {len(tr_recs)}p ({dict(Counter(r['kind'] for r in tr_recs))})")
    print(f"  Train shapes: {tr_tot_n:,} (true={tr_pos_n:,}, true_len_share={100*tr_pos_l/max(tr_tot_l,1):.2f}%)")
    print(f"  SQLite Train PR-crop: {crop_stats_tot['pages']}p | shapes {crop_stats_tot['n_before']:,} -> {crop_stats_tot['n_after']:,} | stripped {crop_stats_tot['dropped_same_layer_y0_pt']:,.0f}pt outside-PR pipe-layer y=0!")
    print(f"  Dropped conflicting Train negs: {len(dropped_records)} ({dict(Counter(x['kind'] for x in dropped_records))})")
    print(f"  Val (100% FROZEN): {len(va_recs)}p | val_lan_tc0={len(val_lan_tc0)}p | val_lan_tc2={len(val_lan_tc2)}p | val_sql={len(val_sql)}p | val_neg_sch={len(val_neg_sch)}p | true_L={va_pos_l:,.0f}pt")


if __name__ == "__main__":
    main()
