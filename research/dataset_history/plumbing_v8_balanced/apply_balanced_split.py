"""Build or apply the balanced Train/Val project-level split (`plumbing_v8_balanced`) on top of
the frozen manually-verified `plumbing_v8_manual` dataset (0 label changes, 0 .npz byte changes).

Usage:
  # Local (preserves frozen `datasets/plumbing_v8_manual`, creates `datasets/plumbing_v8_balanced` via hardlinks/symlinks):
  py -3.12 research/dataset_history/plumbing_v8_balanced/apply_balanced_split.py \
      datasets/plumbing_v8_manual datasets/plumbing_v8_balanced

  # Colab (0 GB re-upload — reuses already-uploaded `openstroke_plumbing_v8_manual_data.zip` in 0.2s):
  python /content/OpenStroke/research/dataset_history/plumbing_v8_balanced/apply_balanced_split.py \
      /content/plumbing_v8/plumbing_v8_manual /content/plumbing_v8/plumbing_v8_balanced
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

VAL_PROJECTS: frozenset[str] = frozenset({
    # Positive (6 diverse projects + 1 completed viewer PDF = 48 pos pages)
    "whitex_factory",                 # 4 pos (ALL tc=2 long filled ribbons) + 4 neg (plumbing schematics)
    "sheraton_dn",                    # 4 lan200 (incl. p111 ultra-sparse, p071) + 2 sqlite_gt
    "chicland_dn",                    # 3 lan200 (dashed multi-object benchmark)
    "parkcity_hn",                    # 8 sqlite_gt (unit plan + bottom schematic) + 1 lan200
    "nobu_dn",                        # 5 sqlite_gt (multi-suite + red cross-hatch box)
    "s4_tower",                       # 3 lan200 (high-rise drainage/supply)
    "ds38_okr2711_bosung_plumbing",   # 18 viewer_plumbing38_completed (100% zoom-verified)
    # Pure negative (4 projects = 6 neg pages -> total 10 neg pages in Val)
    "jrp_0845",                       # 2 riser schematics (manual_negative)
    "neg_hvac_2025_oct_q1",           # 1 HVAC duct plan (lan200_negative)
    "neg_hvac_2023_les_hn",           # 1 HVAC duct plan (lan200_negative)
    "Y1_10-20.pdf",                   # 2 pure HVAC duct plans (manual_negative)
})

TRAIN_DIAG_STEMS: list[str] = [
    "lan_shilla_dn_9c7cc1d4_p013",      # tc=2 long filled ribbon (Train)
    "ds_bs_301_350_d0d38c54_p0001",     # viewer_plumbing38 (Train)
    "doc000261_p0003_gt157",            # sqlite_gt (Train)
]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def build_balanced_metadata(src_dir: Path) -> tuple[dict, dict, dict]:
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    old_folds = json.loads((src_dir / "folds.json").read_text(encoding="utf-8"))

    # Assign each project -> val (fold 0) or train (fold -1)
    sha_to_fold: dict[str, int] = {}
    val_lan_tc0: list[str] = []
    val_lan_tc2: list[str] = []
    val_sql: list[str] = []
    val_viewer: list[str] = []
    val_neg_sch: list[str] = []
    val_neg_hvac: list[str] = []

    tr_shas, va_shas = set(), set()
    tr_projs, va_projs = set(), set()

    for r in manifest["records"]:
        stem = r["stem"]
        proj = r.get("project") or r.get("filename") or stem
        sha = r["document_sha256"]
        is_val = proj in VAL_PROJECTS
        fold = 0 if is_val else -1
        if sha in sha_to_fold and sha_to_fold[sha] != fold:
            raise RuntimeError(f"SHA {sha} split across Train and Val (stem={stem}, proj={proj})")
        sha_to_fold[sha] = fold
        r["split"] = "val" if is_val else "train"
        if is_val:
            va_shas.add(sha)
            va_projs.add(proj)
            is_pos = r.get("kind") == "pos" or float((r.get("stats") or {}).get("true_length_pt", 0.0)) > 0.0
            if not is_pos:
                if "hvac" in stem.lower():
                    val_neg_hvac.append(stem)
                else:
                    val_neg_sch.append(stem)
            elif r.get("source") == "sqlite_gt":
                val_sql.append(stem)
            elif str(r.get("source", "")).startswith("viewer_"):
                val_viewer.append(stem)
            else:
                tc2_len = float((r.get("stats") or {}).get("tc2_length_pt", 0.0))
                pos_len = float((r.get("stats") or {}).get("true_length_pt", 0.0))
                if pos_len > 0 and tc2_len / pos_len >= 0.30:
                    val_lan_tc2.append(stem)
                else:
                    val_lan_tc0.append(stem)
        else:
            tr_shas.add(sha)
            tr_projs.add(proj)

    assert not (tr_shas & va_shas), "document_sha256 leakage detected!"
    assert not (tr_projs & va_projs), "project leakage detected!"

    val_stems = set(val_lan_tc0 + val_lan_tc2 + val_sql + val_viewer + val_neg_sch + val_neg_hvac)
    for ds in TRAIN_DIAG_STEMS:
        if ds in val_stems:
            raise RuntimeError(f"train_diag_stem {ds} landed in Val!")

    new_groups = []
    for g in old_folds["groups"]:
        g2 = dict(g)
        sha = g2["sha256"]
        if sha not in sha_to_fold:
            raise RuntimeError(f"Group sha256 {sha} missing from manifest records")
        g2["fold"] = sha_to_fold[sha]
        new_groups.append(g2)

    new_folds = {
        "status": "confirmed",
        "k": 1,
        "note": (
            "Balanced project-level Train/Val split for plumbing_v8_manual (0 label/.npz changes, 0 project/SHA leakage). "
            "Train=673 pages (619 pos incl. shilla_dn tc=2 + tay_do sqlite_gt, 54 neg incl. 21 HVAC); "
            "Val=58 pages (48 pos: 18 viewer_completed + 15 sqlite_gt + 11 lan_tc0 + 4 whitex lan_tc2; "
            "10 neg: 6 schematics + 4 HVAC duct plans)."
        ),
        "groups": new_groups,
        "duplicate_choice": old_folds.get("duplicate_choice") or {},
        "exclude_stems": old_folds.get("exclude_stems") or [],
    }

    new_protocol = {
        "name": "plumbing_v8_balanced",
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

    manifest["dataset"] = "plumbing_v8_balanced"
    manifest["base_dataset"] = "datasets/plumbing_v8_manual"
    manifest["protocol"] = new_protocol
    counts = dict(manifest.get("counts") or {})
    counts["train_pages"] = sum(1 for r in manifest["records"] if r["split"] == "train")
    counts["val_pages"] = sum(1 for r in manifest["records"] if r["split"] == "val")
    counts["train_pos"] = sum(1 for r in manifest["records"] if r["split"] == "train" and r.get("kind") == "pos")
    counts["train_neg"] = sum(1 for r in manifest["records"] if r["split"] == "train" and r.get("kind") != "pos")
    counts["val_pos"] = sum(1 for r in manifest["records"] if r["split"] == "val" and r.get("kind") == "pos")
    counts["val_neg"] = sum(1 for r in manifest["records"] if r["split"] == "val" and r.get("kind") != "pos")
    manifest["counts"] = counts

    summary = {
        "total_pages": len(manifest["records"]),
        "train_pages": counts["train_pages"],
        "val_pages": counts["val_pages"],
        "train_pos": counts["train_pos"],
        "train_neg": counts["train_neg"],
        "val_pos": counts["val_pos"],
        "val_neg": counts["val_neg"],
        "val_cohorts": {k: len(v) for k, v in new_protocol["report_cohorts"].items()},
        "val_projects": sorted(VAL_PROJECTS),
        "train_diag_stems": list(TRAIN_DIAG_STEMS),
    }
    return manifest, new_folds, summary


def apply_split(src_dir: Path, dst_dir: Path, *, export_history: bool = False) -> None:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    if src_dir == dst_dir:
        raise ValueError("Refusing to overwrite frozen source dataset in-place; pass a distinct dst_dir.")
    manifest, new_folds, summary = build_balanced_metadata(src_dir)

    dst_dir.mkdir(parents=True, exist_ok=True)
    gt_dst = dst_dir / "gt"
    gt_dst.mkdir(parents=True, exist_ok=True)

    # Link/copy all .npz and gt/*.json (zero modification to source files!)
    n_npz = 0
    for f in src_dir.glob("*.npz"):
        _link_or_copy(f, dst_dir / f.name)
        n_npz += 1
    n_gt = 0
    gt_src = src_dir / "gt"
    if gt_src.is_dir():
        for f in gt_src.glob("*.json"):
            _link_or_copy(f, gt_dst / f.name)
            n_gt += 1

    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dst_dir / "folds.json").write_text(json.dumps(new_folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if export_history:
        (HERE / "folds.json").write_text(json.dumps(new_folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (HERE / "protocol.json").write_text(json.dumps(manifest["protocol"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (HERE / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[plumbing_v8_balanced] Built {dst_dir} from {src_dir}")
    print(f"  Linked/copied: {n_npz} .npz, {n_gt} gt/*.json (source untouched)")
    print(f"  Counts: Train={summary['train_pages']} ({summary['train_pos']} pos / {summary['train_neg']} neg) | "
          f"Val={summary['val_pages']} ({summary['val_pos']} pos / {summary['val_neg']} neg)")
    print(f"  Val cohorts: {summary['val_cohorts']}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python apply_balanced_split.py <src_plumbing_v8_manual> <dst_plumbing_v8_balanced> [--export-history]")
        sys.exit(2)
    apply_split(Path(sys.argv[1]), Path(sys.argv[2]), export_history="--export-history" in sys.argv[3:])
