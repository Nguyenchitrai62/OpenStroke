"""Audit any FIRE 3-class (or binary 1D line) OpenStroke dataset for label integrity, split leakage,
visual-style collision (main vs branch sharing identical pen), polygonalized cloud/circle anomalies,
and negative-page coverage.

Usage:
    py -3.12 tools/audit_fire_dataset.py datasets/fire_3cls_v5
    py -3.12 tools/audit_fire_dataset.py datasets/fire_3cls_v5 --json out/fire_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _page_style_key(raw) -> np.ndarray:
    """Quantized visual style key per shape: (stroke_rgb, fill_rgb, width, type_code)."""
    sr = np.round(np.nan_to_num(np.asarray(raw["stroke_rgb"], dtype=np.float32), nan=-1.0), 2)
    fr = np.round(np.nan_to_num(np.asarray(raw["fill_rgb"], dtype=np.float32), nan=-1.0), 2)
    w = np.round(np.nan_to_num(np.asarray(raw["width"], dtype=np.float32), nan=-1.0), 2)
    tc = np.asarray(raw["type_code"], dtype=np.int32)
    n = len(w)
    out = np.empty((n, 8), dtype=np.int32)
    out[:, 0:3] = np.rint(sr * 100).astype(np.int32)
    out[:, 3:6] = np.rint(fr * 100).astype(np.int32)
    out[:, 6] = np.rint(w * 100).astype(np.int32)
    out[:, 7] = tc
    return out


def audit_dataset(data_dir: Path) -> dict:
    from openstroke.folds import load as load_folds, resolve

    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    folds = load_folds(data_dir / "folds.json")
    entries, _ = resolve(manifest, folds)
    fold_of = {stem: int(fid) for stem, fid, _ in entries}
    recs = [r for r in manifest.get("records", []) if r.get("status", "ok") == "ok" and r["stem"] in fold_of]

    train_projs: set[str] = set()
    val_projs: set[str] = set()
    split_counts = Counter()
    cls_counts = Counter()
    cls_len = Counter()
    tc_pos = Counter()
    same_style_mb_pages = 0
    diff_style_mb_pages = 0
    poly_closed_anomalies: list[dict] = []
    missing_npz: list[str] = []
    fcls_mismatch: list[str] = []
    mixed_layers_count = 0

    for r in recs:
        stem = r["stem"]
        proj = str(r.get("project") or r.get("document_sha256") or stem)
        fid = int(fold_of.get(stem, -1))
        split = "val" if fid == 0 else "train"
        (val_projs if split == "val" else train_projs).add(proj)

        npz_path = data_dir / f"{stem}.npz"
        if not npz_path.is_file():
            missing_npz.append(stem)
            continue
        with np.load(npz_path) as raw:
            lab = np.asarray(raw["label"], dtype=np.int64)
            ln = np.asarray(raw["length"], dtype=np.float64)
            tc = np.asarray(raw["type_code"], dtype=np.int32)
            off = np.asarray(raw["shape_offsets"], dtype=np.int64)
            segs = np.asarray(raw["segments"], dtype=np.float32)
            opc = np.asarray(raw["op_counts"], dtype=np.int32)
            lid = np.asarray(raw["layer_id"], dtype=np.int64)
            if "fcls" in raw and not np.array_equal((np.asarray(raw["fcls"], dtype=np.int64) > 0), (lab > 0)):
                fcls_mismatch.append(stem)

            pos = lab > 0
            split_counts[f"{split}_{'pos' if pos.any() else 'neg'}"] += 1
            for c in (0, 1, 2):
                m = lab == c
                cls_counts[c] += int(m.sum())
                cls_len[c] += float(ln[m].sum())
            if pos.any():
                for t_v, cnt in zip(*np.unique(tc[pos], return_counts=True)):
                    tc_pos[int(t_v)] += int(cnt)

                # Check whether main & branch share exact dominant visual style on this page
                m1 = lab == 1
                m2 = lab == 2
                if m1.any() and m2.any():
                    skey = _page_style_key(raw)
                    s1 = set(map(tuple, skey[m1]))
                    s2 = set(map(tuple, skey[m2]))
                    if s1 & s2:
                        # Check dominant (length-weighted) style match
                        k_all = [tuple(x) for x in skey]
                        l1_by = Counter()
                        l2_by = Counter()
                        for idx_s in np.flatnonzero(m1):
                            l1_by[k_all[idx_s]] += float(ln[idx_s])
                        for idx_s in np.flatnonzero(m2):
                            l2_by[k_all[idx_s]] += float(ln[idx_s])
                        dom1 = l1_by.most_common(1)[0][0]
                        dom2 = l2_by.most_common(1)[0][0]
                        if dom1 == dom2:
                            same_style_mb_pages += 1
                        else:
                            diff_style_mb_pages += 1

                # Detect polygonalized closed multi-segment clouds/circles (nseg >= 12, closed ends, no Bezier ops)
                nseg = off[1:] - off[:-1]
                cand = np.flatnonzero(pos & (nseg >= 12) & (opc[:, 1] == 0))
                if len(cand):
                    a = segs[off[cand], :2]
                    b_pt = segs[off[cand + 1] - 1, 2:]
                    closed = np.hypot(a[:, 0] - b_pt[:, 0], a[:, 1] - b_pt[:, 1]) <= 1e-2
                    if closed.any():
                        bad = cand[closed]
                        poly_closed_anomalies.append({
                            "stem": stem,
                            "split": split,
                            "count": int(len(bad)),
                            "length_pt": round(float(ln[bad].sum()), 2),
                            "max_nseg": int(nseg[bad].max()),
                        })

                # Count mixed CAD layers (15-85% positive length share)
                for l_u in np.unique(lid[pos]):
                    lm = lid == l_u
                    tot_l = float(ln[lm].sum())
                    if tot_l > 1e-3:
                        sh = float(ln[lm & pos].sum()) / tot_l
                        if 0.15 <= sh <= 0.85:
                            mixed_layers_count += 1

    leaks = sorted(train_projs & val_projs)
    n_mb = same_style_mb_pages + diff_style_mb_pages
    return {
        "dataset": str(data_dir),
        "total_pages": len(recs),
        "splits": dict(split_counts),
        "train_projects": len(train_projs),
        "val_projects": len(val_projs),
        "cross_split_project_leaks": leaks,
        "missing_npz": missing_npz,
        "fcls_mismatch": fcls_mismatch,
        "class_names": manifest.get("class_names"),
        "class_stroke_counts": {str(k): int(v) for k, v in sorted(cls_counts.items())},
        "class_length_pt": {str(k): round(float(v), 1) for k, v in sorted(cls_len.items())},
        "pos_type_codes": {str(k): int(v) for k, v in sorted(tc_pos.items())},
        "main_branch_same_dominant_style_pages": same_style_mb_pages,
        "main_branch_diff_dominant_style_pages": diff_style_mb_pages,
        "main_branch_same_style_ratio": round(same_style_mb_pages / max(n_mb, 1), 4),
        "mixed_layers_15_85_pct": mixed_layers_count,
        "polygonalized_closed_anomalies": poly_closed_anomalies,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit FIRE / 1D line OpenStroke dataset integrity & style statistics.")
    ap.add_argument("data", type=Path, help="Path to dataset directory (containing manifest.json & folds.json)")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()
    rep = audit_dataset(args.data)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
