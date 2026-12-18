"""Build `datasets/e13_v12_obj7_verified` from frozen `datasets/e13_v10_verified` + `datasets/score_pack_v11_verified/gt/*.json`.

Purpose (`AGENTS.md §0.4 & §0.5`, OpenStroke67-Poly):
  - Keep `datasets/e13_v10_verified` 100% frozen (read-only source).
  - Synchronize `ocls` into 7 clean canonical base classes (collapsing geometric suffixes `vuông tròn` and
    `Elbow <angle>` to their exact base class from `gt/*.json`, while keeping `Tee` as class 7 and leaving
    sidewall `Miệng gió` + geometric suffixes to lightweight geometric post-processing):
      0: other
      1: Duct
      2: Elbow
      3: Elbow vuông
      4: Concentric Reducer       (incl. Concentric Reducer vuông tròn)
      5: Eccentric Reducer        (incl. Eccentric Reducer vuông tròn)
      6: Chân rẽ                  (incl. Chân rẽ vuông tròn)
      7: Tee
  - Write dynamic `"obj_class_names"` into `manifest.json` so OpenStroke67+ reads classes 100% from the dataset.
  - Keep `label`, `oinst`, `octr`, all geometry/features, and `folds.json` bit-identical to `e13_v10_verified`.
  - Verify 0 discrepancy `gt/*.json <-> .npz` across all 201 pages, 0 warnings from `folds.resolve`, and
    pack `datasets/openstroke_hvac_v12_obj7_verified_data.zip`.
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SRC_DATA = ROOT / "datasets" / "e13_v10_verified"
SRC_PACK = ROOT / "datasets" / "score_pack_v11_verified"
DST_DATA = ROOT / "datasets" / "e13_v12_obj7_verified"
DST_ZIP = ROOT / "datasets" / "openstroke_hvac_v12_obj7_verified_data.zip"
HIST_DIR = Path(__file__).resolve().parent

OBJ7_CLASS_NAMES = [
    "other",
    "Duct",
    "Elbow",
    "Elbow vuông",
    "Concentric Reducer",
    "Eccentric Reducer",
    "Chân rẽ",
    "Tee",
]


def remap_ocls_v10_to_obj7(old_c: int, gt_name: str) -> int:
    """Exact lossless remap from `e13_v10_verified` 9-code `ocls` -> 7 canonical base classes.

    - `1..5` stay `1..5` (Duct, Elbow, Elbow vuông, Concentric Reducer, Eccentric Reducer).
    - `6` (`Reducer vuông tròn`) disambiguates to `4` (`Concentric Reducer`) or `5` (`Eccentric Reducer`)
      using the exact `gt/*.json` object name (verified 5,116/5,116 direct index matches, 0 unresolved).
    - `7` (`Chân rẽ`) & `8` (`Chân rẽ vuông tròn`) -> `6` (`Chân rẽ`).
    - `9` (`Tee`) -> `7` (`Tee`).
    """
    if 1 <= old_c <= 5:
        return old_c
    if old_c == 6:
        s = str(gt_name or "").strip()
        if "Reducer vuông tròn" not in s:
            raise RuntimeError(f"Expected Reducer vuông tròn for old_ocls=6, got {s!r}")
        return 5 if s.startswith("Eccentric") else 4
    if old_c in (7, 8):
        return 6
    if old_c == 9:
        return 7
    raise RuntimeError(f"Unexpected old_ocls={old_c} gt_name={gt_name!r}")


def main() -> int:
    verify_only = "--verify-only" in sys.argv[1:]
    assert SRC_DATA.is_dir(), f"Missing source dataset: {SRC_DATA}"
    src_gt_dir = SRC_DATA / "gt" if (SRC_DATA / "gt").is_dir() else (SRC_PACK / "gt")
    assert src_gt_dir.is_dir(), f"Missing GT dir: {src_gt_dir}"
    DST_DATA.mkdir(parents=True, exist_ok=True)
    dst_gt_dir = DST_DATA / "gt"
    dst_gt_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((SRC_DATA / "manifest.json").read_text(encoding="utf-8"))
    pages_meta = {r["stem"]: r for r in manifest["records"]}
    active_recs = [r for r in manifest["records"] if (SRC_DATA / f"{r['stem']}.npz").is_file()]
    assert len(active_recs) == 201, f"Expected 201 npz pages, got {len(active_recs)}"

    old_obj_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    new_obj_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    remap_transitions: Counter = Counter()
    changed_pages = 0
    changed_shapes = 0
    total_shapes = 0
    mismatches = 0

    for rec in active_recs:
        stem = rec["stem"]
        split = rec.get("split", "train")
        src_npz = SRC_DATA / f"{stem}.npz"
        dst_npz = DST_DATA / f"{stem}.npz"
        gt_path = src_gt_dir / f"{stem}.json"
        if not gt_path.is_file():
            gt_path = SRC_PACK / "gt" / f"{stem}.json"
        shutil.copy2(gt_path, dst_gt_dir / f"{stem}.json")
        gts = json.loads(gt_path.read_text(encoding="utf-8"))

        with np.load(src_npz, allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}

        y = arrays["label"].astype(bool)
        oi = arrays["oinst"].astype(np.int64)
        oc_old = arrays["ocls"].astype(np.int64)
        oc_new = np.zeros_like(oc_old, dtype=arrays["ocls"].dtype)
        total_shapes += len(y)

        fg_valid = y & (oi >= 0)
        for gid in np.unique(oi[fg_valid]).tolist():
            sel = fg_valid & (oi == gid)
            old_c = int(np.bincount(oc_old[sel]).argmax())
            gt_nm = str(gts[gid].get("shape_name") or "") if 0 <= gid < len(gts) else ""
            new_c = remap_ocls_v10_to_obj7(old_c, gt_nm)
            oc_new[sel] = new_c
            old_obj_counts[split][old_c] += 1
            new_obj_counts[split][new_c] += 1
            if old_c != new_c:
                remap_transitions[f"{old_c}->{new_c} ({gt_nm})"] += 1

        # Verify 0 stray foreground shapes with ocls != new_c or background with ocls != 0
        if bool((oc_new[~fg_valid] != 0).any()) or bool((oc_new[fg_valid] <= 0).any()):
            mismatches += 1
            raise RuntimeError(f"Inconsistent ocls mask on {stem}")

        diff_n = int((oc_new != oc_old).sum())
        if diff_n > 0:
            changed_pages += 1
            changed_shapes += diff_n
        arrays["ocls"] = oc_new

        # Write compressed .npz (same compression format as source)
        if not (verify_only and dst_npz.is_file()):
            np.savez_compressed(dst_npz, **arrays)

    # Update manifest with dynamic obj_class_names (preserves all records & provenance)
    manifest["schema_version"] = "openstroke.e13_v12_obj7.v1"
    manifest["parent_dataset"] = "datasets/e13_v10_verified"
    manifest["obj_class_names"] = list(OBJ7_CLASS_NAMES)
    manifest["obj_class_note"] = (
        "7 canonical base HVAC object classes (1..7, 0=other); geometric suffixes (vuông tròn, Elbow angle) "
        "and sidewall Miệng gió handled by lightweight geometric post-processing."
    )
    (DST_DATA / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    for fn in ("folds.json", "folds_gt20.json"):
        sp = SRC_DATA / fn
        if sp.is_file():
            shutil.copy2(sp, DST_DATA / fn)

    # Independent verification pass across all 201 pages: 0 drift src/gt <-> dst .npz
    verify_mismatches = 0
    verify_objs = 0
    for rec in active_recs:
        stem = rec["stem"]
        gts = json.loads((dst_gt_dir / f"{stem}.json").read_text(encoding="utf-8"))
        with np.load(SRC_DATA / f"{stem}.npz", allow_pickle=True) as zs:
            oc_src = zs["ocls"].astype(np.int64)
            y_src = zs["label"].astype(bool)
            oi_src = zs["oinst"].astype(np.int64)
        with np.load(DST_DATA / f"{stem}.npz", allow_pickle=True) as z:
            y = z["label"].astype(bool)
            oi = z["oinst"].astype(np.int64)
            oc = z["ocls"].astype(np.int64)
        if not (np.array_equal(y, y_src) and np.array_equal(oi, oi_src)):
            verify_mismatches += 1
        fg = y & (oi >= 0)
        if int(oc.max()) > 7 or int(oc.min()) < 0 or bool((oc[~fg] != 0).any()):
            verify_mismatches += 1
        for gid in np.unique(oi[fg]).tolist():
            verify_objs += 1
            sel = fg & (oi == gid)
            old_c = int(np.bincount(oc_src[sel]).argmax())
            gt_nm = str(gts[gid].get("shape_name") or "") if 0 <= gid < len(gts) else ""
            expect = remap_ocls_v10_to_obj7(old_c, gt_nm)
            if not bool((oc[sel] == expect).all()):
                verify_mismatches += 1

    # Verify folds.resolve (0 warnings) & 5 live load_page checks
    from openstroke.data import load_page
    from openstroke.folds import load as load_folds, resolve as resolve_folds

    entries, warn = resolve_folds(manifest, load_folds(DST_DATA / "folds.json"))
    assert not warn, f"folds.resolve warnings: {warn}"
    assert len(entries) == 201, f"Expected 201 resolved fold entries, got {len(entries)}"
    import tempfile
    sample_stems = [active_recs[i]["stem"] for i in (0, 3, 25, 100, 200)]
    with tempfile.TemporaryDirectory() as tmp_c:
        for st in sample_stems:
            pg = load_page(DST_DATA, st, pages_meta[st]["mode"], Path(tmp_c), graph="contact", no_layers=True)
            assert pg.ocls is not None and int(pg.ocls.max()) <= 7 and len(pg) > 0

    # Pack Colab-ready ZIP (includes gt/*.json, matching e13_v10_verified zip structure)
    if DST_ZIP.exists():
        DST_ZIP.unlink()
    zip_files = sorted(p for p in DST_DATA.iterdir() if p.is_file()) + sorted(dst_gt_dir.glob("*.json"))
    with zipfile.ZipFile(DST_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in zip_files:
            rel = p.relative_to(DST_DATA).as_posix()
            zf.write(p, arcname=f"e13_v12_obj7_verified/{rel}")
    with zipfile.ZipFile(DST_ZIP, "r") as zf:
        bad = zf.testzip()
        n_zip = len(zf.namelist())
    assert bad is None, f"ZIP CRC error on {bad}"

    changelog = {
        "version": "e13_v12_obj7_verified",
        "parent": "datasets/e13_v10_verified",
        "gt_source": "datasets/score_pack_v11_verified/gt",
        "pages_total": len(active_recs),
        "pages_changed": changed_pages,
        "shapes_total": total_shapes,
        "shapes_ocls_changed": changed_shapes,
        "objects_verified": verify_objs,
        "verify_mismatches": verify_mismatches,
        "folds_warnings": list(warn),
        "live_load_page_checked": sample_stems,
        "obj_class_names": OBJ7_CLASS_NAMES,
        "counts_after": {
            "train": {OBJ7_CLASS_NAMES[k]: int(v) for k, v in sorted(new_obj_counts["train"].items())},
            "val": {OBJ7_CLASS_NAMES[k]: int(v) for k, v in sorted(new_obj_counts["val"].items())},
        },
        "remap_transitions": dict(remap_transitions.most_common()),
        "zip_path": str(DST_ZIP.relative_to(ROOT)),
        "zip_files": n_zip,
        "zip_mb": round(DST_ZIP.stat().st_size / (1024 * 1024), 1),
    }
    (HIST_DIR / "changelog.json").write_text(json.dumps(changelog, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(changelog, indent=2, ensure_ascii=False), flush=True)
    assert verify_mismatches == 0, f"Found {verify_mismatches} mismatches!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
