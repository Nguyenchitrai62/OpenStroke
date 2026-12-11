"""Build `datasets/fire_3cls_v8` (+ `datasets/openstroke_fire3_v8_data.zip`) from frozen `datasets/fire_3cls_v7` (F334).

Why (F331 / F334):
  In `fire_3cls_v7`, object instance labels (`oinst`) were inconsistent across the two sources:
    - 12 SQLite GT pages (`doc*`) carried old per-Line-segment IDs (e.g. `doc000143`: 409 strokes -> 408 objects,
      918 mid-line splits),
    - 122 audited LAN pages (`lan_*`) had `oinst = -1` everywhere.
  During `openstroke61/62-line` training, any batch mixing a `doc*` window with `lan_*` windows dropped all `lan_*`
  windows from `object_centric_loss`, while pure-`lan_*` batches fell back to splitting at every T-junction.

What changes (`fire_3cls_v7` stays untouched & frozen; 100% deterministic CAD geometry, 0 PDF layers, 0 model predictions):
  - Recomputes `oinst` (`int32`, `-1` for `label == 0`, `0..K-1` per page for `label > 0`) and `octr` (`float32 (n, 2)`,
    length-weighted centroid of each object, `NaN` for `-1`) across ALL 165 pages using
    `openstroke.obj_groups.stroke_networks(seg, owner, label, attrs=attrs)`:
      1. **Class-pure**: `main` (1) and `branch` (2) NEVER merge (class is a group-level property).
      2. **Pattern-consistent**: distinct visual pens (stroke vs fill, RGB > 0.08, distinct widths) and dense periodic
         dashed vs long unbroken solid linetypes stay separate.
      3. **Connected same-pattern network**: bridges collinear dashes up to 42 pt (incl. 32 pt dashed mains, filled
         right-triangle dashes, inline text gaps), preserves all original segment endpoint touches, and joins dashed
         T-junctions & L-bends onto reconstructed virtual dash lines — keeping non-touching X-crossings & parallel runs apart.
  - `label`, `fcls`, `ocls`, `folds.json` (152 Train / 13 Val), `folds_gt12.json`, and all raw vector geometry are
    100% unchanged from `fire_3cls_v7`.

Usage:
    py -3.12 research/dataset_history/fire_3cls_v8/build_fire3_v8.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.folds import resolve  # noqa: E402
from openstroke.obj_groups import stroke_networks  # noqa: E402


def _compute_octr(seg: np.ndarray, off: np.ndarray, length: np.ndarray, oinst: np.ndarray) -> np.ndarray:
    """Length-weighted object centroid (n, 2) float32 for every shape with ``oinst >= 0``, ``NaN`` elsewhere."""
    n = len(oinst)
    octr = np.full((n, 2), np.nan, dtype=np.float32)
    fg = oinst >= 0
    if not fg.any():
        return octr
    seg = np.asarray(seg, np.float64)
    off = np.asarray(off, np.int64)
    L = np.maximum(np.asarray(length, np.float64), 1e-4)
    # Per-shape length-weighted midpoint from segments
    own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
    sm = fg[own]
    s_fg = seg[sm]
    o_fg = own[sm]
    g_fg = oinst[o_fg]
    sl = np.maximum(np.hypot(s_fg[:, 2] - s_fg[:, 0], s_fg[:, 3] - s_fg[:, 1]), 1e-6)
    mid_x = 0.5 * (s_fg[:, 0] + s_fg[:, 2])
    mid_y = 0.5 * (s_fg[:, 1] + s_fg[:, 3])
    k = int(oinst[fg].max()) + 1
    w_sum = np.bincount(g_fg, weights=sl, minlength=k)
    x_sum = np.bincount(g_fg, weights=sl * mid_x, minlength=k)
    y_sum = np.bincount(g_fg, weights=sl * mid_y, minlength=k)
    # Fallback for any degenerate 0-segment fg group using bbox-free zero
    ok_g = w_sum > 0
    cx = np.where(ok_g, x_sum / np.maximum(w_sum, 1e-9), 0.0)
    cy = np.where(ok_g, y_sum / np.maximum(w_sum, 1e-9), 0.0)
    idx = np.flatnonzero(fg)
    octr[idx, 0] = cx[oinst[idx]].astype(np.float32)
    octr[idx, 1] = cy[oinst[idx]].astype(np.float32)
    return octr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "datasets/fire_3cls_v7")
    ap.add_argument("--dst", type=Path, default=ROOT / "datasets/fire_3cls_v8")
    ap.add_argument("--zip", type=Path, default=ROOT / "datasets/openstroke_fire3_v8_data.zip")
    args = ap.parse_args()

    t0 = time.time()
    assert args.src.exists(), f"missing source dataset: {args.src}"
    if args.dst.exists():
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True, exist_ok=True)

    man = json.loads((args.src / "manifest.json").read_text(encoding="utf-8"))
    folds = json.loads((args.src / "folds.json").read_text(encoding="utf-8"))
    if (args.src / "folds_gt12.json").exists():
        shutil.copy2(args.src / "folds_gt12.json", args.dst / "folds_gt12.json")

    rule_desc = (
        "F335 pattern-aware, class-pure 1D pipe-network oinst (openstroke.obj_groups.stroke_networks): "
        "same class (main!=branch) + same visual pen (stroke/fill, RGB<=0.08, width) + compatible line/dash pattern "
        "+ connected network (endpoint/tee touch, collinear dashes <=42pt, filled tri-dash centerlines, dashed L/T "
        "virtual-line junctions; X-crossings & parallel runs kept separate)."
    )

    page_logs = {}
    tot_fg = 0
    tot_groups = 0
    tot_main_groups = 0
    tot_branch_groups = 0
    tot_singletons = 0
    old_missing_pages = 0
    old_had_oi_pages = 0

    for rec in man["records"]:
        st = rec["stem"]
        src_npz = args.src / rec["npz"]
        dst_npz = args.dst / rec["npz"]
        with np.load(src_npz, allow_pickle=True) as z0:
            d = {k: z0[k] for k in z0.files}

        lbl = np.asarray(d["label"], dtype=np.uint8)
        n = len(lbl)
        fg = lbl > 0
        old_oi = np.asarray(d["oinst"], dtype=np.int64) if "oinst" in d else np.full(n, -1, np.int64)
        old_u = int(len(np.unique(old_oi[fg & (old_oi >= 0)]))) if (fg & (old_oi >= 0)).any() else 0
        if fg.any():
            if old_u == 0:
                old_missing_pages += 1
            else:
                old_had_oi_pages += 1

        off = np.asarray(d["shape_offsets"], dtype=np.int64)
        own = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
        attrs = {k: d[k] for k in ("type_code", "stroke_rgb", "fill_rgb", "width")}
        new_oi = stroke_networks(d["segments"], own, lbl, attrs=attrs).astype(np.int32)
        new_octr = _compute_octr(d["segments"], off, d["length"], new_oi)

        # Keep fcls strictly synced with label > 0
        fcls = (lbl > 0).astype(np.int8)
        d["oinst"] = new_oi
        d["octr"] = new_octr
        d["fcls"] = fcls
        np.savez_compressed(dst_npz, **d)

        n_fg = int(fg.sum())
        n_grp = int(new_oi[fg].max()) + 1 if n_fg else 0
        n_m_grp = int(len(np.unique(new_oi[lbl == 1]))) if (lbl == 1).any() else 0
        n_b_grp = int(len(np.unique(new_oi[lbl == 2]))) if (lbl == 2).any() else 0
        n_sing = int((np.bincount(new_oi[fg]) == 1).sum()) if n_fg else 0

        tot_fg += n_fg
        tot_groups += n_grp
        tot_main_groups += n_m_grp
        tot_branch_groups += n_b_grp
        tot_singletons += n_sing

        rec["n_obj_groups"] = n_grp
        rec["n_main_groups"] = n_m_grp
        rec["n_branch_groups"] = n_b_grp
        page_logs[st] = {
            "split": rec.get("split", "train"),
            "n_fg": n_fg,
            "old_oinst_groups": old_u,
            "new_oinst_groups": n_grp,
            "main_groups": n_m_grp,
            "branch_groups": n_b_grp,
            "singletons": n_sing,
        }

    folds["note"] = (folds.get("note") or "") + " | v8 (F334): uniform pattern-aware class-pure pipe-network oinst/octr across all 165 pages."
    (args.dst / "folds.json").write_text(json.dumps(folds, ensure_ascii=False, indent=1), encoding="utf-8")

    man.update(
        dataset=args.dst.name,
        base_dataset=args.src.name,
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        oinst_schema="pattern_network_v1",
        v8_summary={
            "rule": rule_desc,
            "n_pages": len(man["records"]),
            "total_fg_shapes": tot_fg,
            "total_groups": tot_groups,
            "main_groups": tot_main_groups,
            "branch_groups": tot_branch_groups,
            "singletons": tot_singletons,
            "old_missing_oinst_pages": old_missing_pages,
            "old_had_oinst_pages": old_had_oi_pages,
        },
    )
    (args.dst / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    # Exhaustive 0-drift verification across ALL 165 pages
    lbl_fcls_bad = 0
    lbl_oinst_bad = 0
    mixed_cls_groups = 0
    octr_bad = 0
    label_changed_pages = 0
    neg_dirty = 0

    for rec in man["records"]:
        st = rec["stem"]
        with np.load(args.src / rec["npz"], allow_pickle=True) as q0, np.load(args.dst / rec["npz"], allow_pickle=True) as q1:
            if not np.array_equal(q0["label"], q1["label"]):
                label_changed_pages += 1
            lbl = q1["label"]
            fg = lbl > 0
            oi = q1["oinst"]
            fc = q1["fcls"]
            oc = q1["octr"]
            lbl_fcls_bad += int((fg != (fc > 0)).sum())
            lbl_oinst_bad += int((fg != (oi >= 0)).sum())
            if fg.any():
                g_id = oi[fg]
                c_fg = lbl[fg]
                ord_g = np.argsort(g_id)
                gg, cc = g_id[ord_g], c_fg[ord_g]
                mixed_cls_groups += int(((gg[1:] == gg[:-1]) & (cc[1:] != cc[:-1])).sum())
                octr_bad += int((~np.isfinite(oc[fg])).any(axis=1).sum())
            else:
                if (oi >= 0).any():
                    neg_dirty += 1
            if (~fg).any():
                octr_bad += int(np.isfinite(oc[~fg]).any(axis=1).sum())

    resolved, warn = resolve(man, folds)
    n_tr_res = sum(1 for _, fl, _ in resolved if fl == -1)
    n_va_res = sum(1 for _, fl, _ in resolved if fl == 0)

    # Smoke-test openstroke.data.load_page on 1 Train + 1 Val page (no_layers=True, isolated temp cache)
    import tempfile
    from openstroke.data import load_page

    sample_tr = next(r for r in man["records"] if r["split"] == "train" and r.get("kind") == "pos")
    sample_va = next(r for r in man["records"] if r["split"] == "val")
    with tempfile.TemporaryDirectory() as td:
        for srec in (sample_tr, sample_va):
            pg = load_page(args.dst, srec["stem"], mode="fire", cache=Path(td), graph=False, no_layers=True)
            assert pg.oinst is not None and bool((pg.oinst[pg.label > 0] >= 0).all()) and bool((pg.oinst[pg.label == 0] == -1).all())

    verify = {
        "n_pages": len(man["records"]),
        "resolved_train": n_tr_res,
        "resolved_val": n_va_res,
        "resolve_warnings": len(warn),
        "label_changed_pages": label_changed_pages,
        "label_fcls_mismatch": lbl_fcls_bad,
        "label_oinst_mismatch": lbl_oinst_bad,
        "mixed_class_groups": mixed_cls_groups,
        "octr_mismatch": octr_bad,
        "neg_dirty_pages": neg_dirty,
        "load_page_smoke_ok": True,
    }
    assert all(
        verify[k] == 0
        for k in ("resolve_warnings", "label_changed_pages", "label_fcls_mismatch", "label_oinst_mismatch", "mixed_class_groups", "octr_mismatch", "neg_dirty_pages")
    ), verify

    log = {
        "base": args.src.name,
        "output": args.dst.name,
        "rule": rule_desc,
        "summary": man["v8_summary"],
        "verify": verify,
        "pages": page_logs,
    }
    (args.dst / "changelog_v8.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    zip_info = None
    if args.zip:
        if args.zip.exists():
            args.zip.unlink()
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(args.dst.iterdir()):
                if f.is_file() and ".graph." not in f.name:
                    zf.write(f, f"{args.dst.name}/{f.name}")
        with zipfile.ZipFile(args.zip) as zf:
            assert zf.testzip() is None
            n_files = len(zf.namelist())
        zip_info = {"path": str(args.zip.relative_to(ROOT)), "files": n_files, "bytes": args.zip.stat().st_size}
        log["zip"] = zip_info
        (args.dst / "changelog_v8.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    (Path(__file__).parent / "changelog_v8.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("VERIFY:", json.dumps(verify, ensure_ascii=False))
    print("SUMMARY:", json.dumps(man["v8_summary"], ensure_ascii=False))
    print("ZIP:", zip_info, f"elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
