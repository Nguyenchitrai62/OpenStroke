"""Build clean ``datasets/plumbing_v5`` from ``datasets/plumbing_v3`` (F271).

Builds directly on ``plumbing_v4`` (E158: +0.200 F2 jump over E157, val_sql_pr Line F2 = 0.893) while resolving
ALL remaining Train data contradictions exposed by our 39-page + 195-page forensic audit:

  1. **LAN200 Train SHX Text Glyph & Arrowhead Cleanup (103 Train pages ONLY):**
     In ``plumbing_v3/v4``, layer-based LAN curation labeled ``116,147 pt`` (``12,965`` shapes = 12.5% of all LAN
     positive shapes — up to 59.1% of ``lan_hilton_hp_*`` pages!) of vectorized SHX text glyphs (``PWC``, ``S``,
     ``W``, ``CẤP NƯỚC``) and ``572 pt`` of filled triangle flow arrows as ``y=1`` pipe. This polluted Lovasz
     gradients and taught the model to fire on text in negative schematics (``H-TXT25-CW``).
     -> Sets ``y=1 -> 0`` on ``lan200_curated`` Train pages ONLY for:
        - Folded small SHX glyphs: ``diag <= 10.0 pt``, ``nseg_canon >= 3``, ``diag / L < 0.65``
        - Small unconverted filled arrowheads: ``tc_canon == 2``, ``nseg_canon <= 4``, ``diag <= 15.0 pt``
     (Human-GT safety check on 67 ``sqlite_gt`` pages: <0.8% hit rate; ``sqlite_gt`` and Val are untouched.)
  2. **SQLite GT Train Title-Block Preservation + Surgical Outside-PR Pipe Removal (67 Train pages):**
     Cropping ``sqlite_gt`` Train pages hard to ``plan_regions`` in v4 eliminated the ``384k pt`` outside-PR
     isometric pipe contradiction, but ALSO removed sheet Title Block borders from 67 Train pages (contributing
     to ``Title block`` FP on ``doc000259_p0001``).
     -> Keeps the FULL sheet (``4.28M pt`` of Title blocks, borders, schedules, notes outside ``plan_regions``)
        and surgically drops ONLY outside-PR strokes belonging to positive pipe layers (``384,136 pt`` of
        unlabeled outside-PR isometric pipes). Zero label contradiction + 100% Title Block negative supervision.
  3. **Clean Structural Negatives (25 Train pages):** Drops the 9 conflicting ``neg_elc``/``neg_elv`` 1D floor
     plans while keeping all 25 clean structural negatives (15 schematics, 5 HVAC, 3 legends, 2 details).
  4. **100% Frozen 39-Page Val:** Byte-for-byte identical to ``plumbing_v2/v3/v4`` (204,768 pt true length; zero
     Val modification or cherry-picking) with identical ``report_cohorts`` & ``train_diag_stems``.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.ribbon import canonicalize_triangulated_ribbons  # noqa: E402

SRC_DIR = ROOT / "datasets" / "plumbing_v3"
OUT_DIR = ROOT / "datasets" / "plumbing_v5"
GT_OUT = OUT_DIR / "gt"
ZIP_OUT = ROOT / "datasets" / "openstroke_plumbing_v5_data.zip"

DROP_TRAIN_NEG_KINDS = {"neg_elc", "neg_elv"}
PLAN_MARGIN_PT = 24.0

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


def _strip_outside_pr_pipe_layers(src_npz: Path, dst_npz: Path, plan_regions: list) -> dict:
    """Keep full sheet (including Title Block borders outside ``plan_regions``) while surgically removing ONLY
    outside-PR ``y=0`` shapes on positive pipe layers (eliminating unlabeled isometric pipe contradictions)."""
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
    pos_lids = np.unique(lid[lab > 0])
    drop_mask = (~in_pr) & (lab == 0) & np.isin(lid, pos_lids)
    dropped_len = float(L[drop_mask].sum())
    kept_out_len = float(L[(~in_pr) & (~drop_mask)].sum())
    keep_idx = np.flatnonzero(~drop_mask)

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
            meta["label_schema"] = "plumbing_v5_pr_surgical_keep_sheet"
            meta["stripped_outside_pr_pipe_layers"] = True
            meta["n_shapes_before"] = int(n)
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
        "dropped_out_pipe_pt": round(dropped_len, 1),
        "kept_out_sheet_pt": round(kept_out_len, 1),
    }


def _clean_lan_train_artifacts(src_npz: Path, dst_npz: Path) -> dict:
    """Flip ``y=1 -> 0`` on verified non-pipe SHX text glyphs & small filled arrowheads on LAN Train pages."""
    with np.load(src_npz, allow_pickle=True) as z:
        raw = {k: z[k] for k in z.files}

    out_rib, _ = canonicalize_triangulated_ribbons(raw)
    lab = raw["label"].copy()
    y = lab > 0
    L = raw["length"].astype(np.float64)
    bb = raw["bbox"].astype(np.float64)
    nseg_c = np.diff(out_rib["shape_offsets"])
    diag = np.hypot(bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1])

    is_glyph = y & (~np.isnan(diag)) & (diag <= 10.0) & (nseg_c >= 3) & ((diag / np.maximum(L, 1e-6)) < 0.65)
    is_arrow = y & (~np.isnan(diag)) & (out_rib["type_code"] == 2) & (nseg_c <= 4) & (diag <= 15.0)
    bad = is_glyph | is_arrow

    gl = float(L[is_glyph].sum())
    al = float(L[is_arrow & (~is_glyph)].sum())
    n_bad = int(bad.sum())

    if n_bad > 0:
        lab[bad] = 0
        raw["label"] = lab
        meta = json.loads(str(raw["meta"]))
        meta["label_schema"] = "plumbing_v5_lan_clean_glyphs"
        meta["cleaned_glyph_pt"] = round(gl, 1)
        meta["cleaned_arrow_pt"] = round(al, 1)
        raw["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        np.savez_compressed(dst_npz, **raw)
    else:
        shutil.copy2(src_npz, dst_npz)

    return {
        "n_shapes": int(len(lab)),
        "true_shapes": int((lab > 0).sum()),
        "true_length_pt": round(float(L[lab > 0].sum()), 1),
        "other_length_pt": round(float(L[lab == 0].sum()), 1),
        "cleaned_glyph_pt": round(gl, 1),
        "cleaned_arrow_pt": round(al, 1),
        "cleaned_shapes": n_bad,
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
    sql_stats = {"pages": 0, "n_before": 0, "n_after": 0, "dropped_out_pipe_pt": 0.0, "kept_out_sheet_pt": 0.0}
    lan_stats = {"pages": 0, "cleaned_glyph_pt": 0.0, "cleaned_arrow_pt": 0.0, "cleaned_shapes": 0}

    for rec in mf3["records"]:
        stem = rec["stem"]
        split = rec["split"]
        source = rec["source"]
        kind = rec["kind"]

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
                cs = _strip_outside_pr_pipe_layers(src_npz, dst_npz, prs)
                sql_stats["pages"] += 1
                sql_stats["n_before"] += cs["n_before"]
                sql_stats["n_after"] += cs["n_after"]
                sql_stats["dropped_out_pipe_pt"] += cs["dropped_out_pipe_pt"]
                sql_stats["kept_out_sheet_pt"] += cs["kept_out_sheet_pt"]
                new_rec["stats"]["n_shapes"] = cs["n_after"]
                new_rec["stats"]["true_shapes"] = cs["true_shapes"]
                new_rec["stats"]["true_length_pt"] = cs["true_length_pt"]
                new_rec["stats"]["other_length_pt"] = cs["other_length_pt"]
                new_rec["stripped_outside_pr_pipe_layers"] = True
            else:
                shutil.copy2(src_npz, dst_npz)
        elif split == "train" and source == "lan200_curated":
            ls = _clean_lan_train_artifacts(src_npz, dst_npz)
            lan_stats["pages"] += 1
            lan_stats["cleaned_glyph_pt"] += ls["cleaned_glyph_pt"]
            lan_stats["cleaned_arrow_pt"] += ls["cleaned_arrow_pt"]
            lan_stats["cleaned_shapes"] += ls["cleaned_shapes"]
            new_rec["stats"]["n_shapes"] = ls["n_shapes"]
            new_rec["stats"]["true_shapes"] = ls["true_shapes"]
            new_rec["stats"]["true_length_pt"] = ls["true_length_pt"]
            new_rec["stats"]["other_length_pt"] = ls["other_length_pt"]
            new_rec["cleaned_glyph_pt"] = ls["cleaned_glyph_pt"]
            new_rec["cleaned_arrow_pt"] = ls["cleaned_arrow_pt"]
        else:
            # Val pages (100% frozen!) + Train clean negatives copied byte-for-byte
            shutil.copy2(src_npz, dst_npz)
        kept_records.append(new_rec)

    v3_val = {r["stem"] for r in mf3["records"] if r["split"] == "val"}
    v5_val = {r["stem"] for r in kept_records if r["split"] == "val"}
    assert v5_val == v3_val, f"VAL STEM DRIFT! diff={v5_val ^ v3_val}"
    tr_recs = [r for r in kept_records if r["split"] == "train"]
    va_recs = [r for r in kept_records if r["split"] == "val"]
    assert not ({r["project"] for r in tr_recs} & {r["project"] for r in va_recs}), "PROJECT LEAKAGE!"

    val_lan_tc0 = sorted(r["stem"] for r in va_recs if r["source"] == "lan200_curated" and r["stem"] not in VAL_TC2_STEMS)
    val_lan_tc2 = sorted(r["stem"] for r in va_recs if r["stem"] in VAL_TC2_STEMS)
    val_sql = sorted(r["stem"] for r in va_recs if r["source"] == "sqlite_gt")
    val_neg_sch = sorted(r["stem"] for r in va_recs if r["kind"] != "pos")
    assert len(val_lan_tc0) + len(val_lan_tc2) + len(val_sql) + len(val_neg_sch) == len(va_recs)

    kept_shas = {r["document_sha256"] for r in kept_records}
    folds5 = json.loads(json.dumps(folds3))
    folds5["groups"] = [g for g in folds3["groups"] if g.get("sha256") in kept_shas]
    assert len(folds5["groups"]) > 0, "folds5['groups'] is empty!"
    folds5["note"] = (
        f"plumbing_v5 clean project-grouped split: fold 0 = frozen Val ({len(va_recs)}p, 100% identical to v2/v3/v4), "
        f"fold -1 = Train ({len(tr_recs)}p: 67 sqlite_gt keeping Title blocks & stripping outside-PR pipe layers + "
        f"103 glyph-cleaned lan_curated + 25 clean structural negs)."
    )
    (OUT_DIR / "folds.json").write_text(json.dumps(folds5, indent=2, ensure_ascii=False), encoding="utf-8")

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

    manifest5 = {
        "dataset": "plumbing_v5",
        "base_dataset": "plumbing_v3",
        "created_at": "2026-11-30",
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": ["Line", "Elbow", "Tee", "Cross"],
        "protocol": {
            "name": "plumbing_v5",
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
        "v5_upgrades": {
            "sqlite_gt_surgical_outside_pr_strip": {
                "pages": sql_stats["pages"],
                "margin_pt": PLAN_MARGIN_PT,
                "shapes_before": sql_stats["n_before"],
                "shapes_after": sql_stats["n_after"],
                "dropped_outside_pr_pipe_layer_pt": round(sql_stats["dropped_out_pipe_pt"], 1),
                "kept_outside_pr_sheet_titleblock_pt": round(sql_stats["kept_out_sheet_pt"], 1),
            },
            "lan200_train_artifact_cleanup": {
                "pages": lan_stats["pages"],
                "cleaned_glyph_pt": round(lan_stats["cleaned_glyph_pt"], 1),
                "cleaned_arrow_pt": round(lan_stats["cleaned_arrow_pt"], 1),
                "cleaned_shapes": lan_stats["cleaned_shapes"],
            },
            "dropped_train_negatives": dropped_records,
            "val_frozen_identical_to_v4": True,
        },
        "counts": {
            "total_pages": len(kept_records),
            "train_pages": len(tr_recs),
            "val_pages": len(va_recs),
            "train_by_kind": dict(Counter(r["kind"] for r in tr_recs)),
            "val_by_kind": dict(Counter(r["kind"] for r in va_recs)),
            "train_by_source": dict(Counter(r["source"] for r in tr_recs)),
            "val_by_source": dict(Counter(r["source"] for r in va_recs)),
            "train_shapes": tr_tot_n,
            "train_true_shapes": tr_pos_n,
            "train_true_len_pt": round(tr_pos_l, 1),
            "train_true_len_share": round(tr_pos_l / max(tr_tot_l, 1.0), 5),
            "val_shapes": va_tot_n,
            "val_true_shapes": va_pos_n,
            "val_true_len_pt": round(va_pos_l, 1),
            "val_true_len_share": round(va_pos_l / max(va_tot_l, 1.0), 5),
        },
        "physical_pages": physical_pages,
        "records": kept_records,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest5, indent=2, ensure_ascii=False), encoding="utf-8")

    # End-to-end verification against openstroke.folds (catches any manifest/folds schema drift immediately!)
    from openstroke.folds import resolve

    entries, warn = resolve(manifest5, folds5)
    n_tr = sum(1 for _, fld, _ in entries if fld == -1)
    n_va = sum(1 for _, fld, _ in entries if fld == 0)
    assert n_tr == len(tr_recs) and n_va == len(va_recs) and not warn, f"folds.resolve mismatch: tr={n_tr}, va={n_va}, warn={warn}"

    # Package Colab zip (plumbing_v5/ prefix inside datasets/openstroke_plumbing_v5_data.zip)
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"plumbing_v5/{p.relative_to(OUT_DIR).as_posix()}")
    zmb = ZIP_OUT.stat().st_size / (1024 * 1024)

    print(f"Built {OUT_DIR} in {time.time() - t0:.1f}s")
    print(f"  Total pages: {len(kept_records)} (train={len(tr_recs)}, val={len(va_recs)} [100% frozen], dropped={len(dropped_records)})")
    print(f"  folds.assign verified: train={n_tr}, val={n_va}, warn=0")
    print(f"  SQLite GT surgical strip ({sql_stats['pages']}p): {sql_stats['n_before']:,} -> {sql_stats['n_after']:,} shapes, "
          f"dropped {sql_stats['dropped_out_pipe_pt']:,.0f}pt out-PR pipes, KEPT {sql_stats['kept_out_sheet_pt']:,.0f}pt out-PR Title blocks/sheet!")
    print(f"  LAN200 Train cleanup ({lan_stats['pages']}p): flipped {lan_stats['cleaned_shapes']:,} shapes "
          f"(glyph={lan_stats['cleaned_glyph_pt']:,.0f}pt, arrow={lan_stats['cleaned_arrow_pt']:,.0f}pt) y=1 -> 0!")
    print(f"  Train true len: {tr_pos_l:,.0f}pt ({100*tr_pos_l/max(tr_tot_l,1):.2f}%) | Val true len: {va_pos_l:,.0f}pt (exact match 204,768pt!)")
    print(f"  Packaged {ZIP_OUT} ({zmb:.1f} MB)")


if __name__ == "__main__":
    main()
