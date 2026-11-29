"""Train the 51-feature scale-invariant BIM-v6 HVAC face classifier (`models/hvac_faces.joblib`).

Uses strictly the 188 TRAIN pages (ZERO Val13 leakage):
  - `datasets/e13_v5/faces_train_e13v5_neg.npz` (45f base + clean CAD background `none` faces),
  - BIM-v6 foreground class synchronization against `datasets/score_pack_v6_all`,
  - De-pollution of internal CAD damper/slat/hatch sub-faces (`all_ink_in_ratio >= 0.25` or `area < 2.0`) that were `none` under polygon IoU in `faces_train_v8_45f.npz`,
  - Clean hollow small-scale (`med_s < 4.5 pt`, `all_ink_in_ratio < 0.15`) round-duct collars from Viewer Train,
  - Appends `_add_scale_rel_6` page-scale-relative features (51f total while preserving 45f caller API via `_ScaleRel51Clf`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import openstroke.hvac_faces as hf


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 51f BIM-v6 HVAC face classifier (strictly 188 train pages).")
    ap.add_argument("--out", default=str(ROOT / "models/hvac_faces.joblib"))
    ap.add_argument("--e13v5-neg", default=str(ROOT / "datasets/e13_v5/faces_train_e13v5_neg.npz"))
    ap.add_argument("--v6-faces", required=True, help="51f TRAIN-only faces NPZ extracted from score_pack_v6_all")
    ap.add_argument("--v8-faces", required=True, help="45f TRAIN-only faces NPZ (polygon-IoU clean internal none labels)")
    ap.add_argument("--val-pages", default=str(ROOT / "datasets/score_pack_v6_val/pages.json"))
    args = ap.parse_args()

    t0 = time.time()
    val_stems = {r["stem"] for r in json.loads(Path(args.val_pages).read_text(encoding="utf-8"))}

    z5 = np.load(args.e13v5_neg)
    z6 = np.load(args.v6_faces)
    z8 = np.load(args.v8_faces)
    X5_45 = z5["X"].astype(np.float64); y5 = z5["y"].astype(np.int64); in5 = z5["in_sh"].astype(np.float64); pg5 = z5["page"].astype(str)
    X6 = z6["X"].astype(np.float64); y6 = z6["y"].astype(np.int64); in6 = z6["in_sh"].astype(np.float64); pg6 = z6["page"].astype(str)
    X8_45 = z8["X"].astype(np.float64); y8 = z8["y"].astype(np.int64); pg8 = z8["page"].astype(str)
    classes = tuple(str(c) for c in z5["classes"])
    assert not (set(np.unique(pg5)) & val_stems) and not (set(np.unique(pg6)) & val_stems) and not (set(np.unique(pg8)) & val_stems)

    X5_51 = np.empty((len(X5_45), 51), dtype=np.float64)
    pg_med_s: dict[str, float] = {}
    for st in np.unique(pg5):
        m = pg5 == st
        X5_51[m] = hf._add_scale_rel_6(X5_45[m])
        ref = (X5_45[m, 15] >= 3) & (X5_45[m, 3] >= 1.5) & (y5[m] == 1)
        if int(ref.sum()) < 3:
            ref = y5[m] > 0
        pg_med_s[st] = float(np.median(np.expm1(X5_45[m][ref, 2]))) if ref.any() else 6.5

    # Sync FG labels of y5 against BIM-v6 z6 while preserving ALL GT Tee (y==7) rows!
    y5_bim = y5.copy()
    cols = [0, 1, 2, 3, 4, 5, 13, 14]
    scale = np.array([1.0, 1.0, 1.0, 0.2, 2.0, 2.0, 2.0, 0.05], dtype=np.float64)
    for st in np.unique(pg5):
        i5 = np.flatnonzero((pg5 == st) & (y5 > 0))
        i6 = np.flatnonzero((pg6 == st) & (y6 > 0))
        if len(i5) and len(i6):
            tr = cKDTree(X6[i6][:, cols] * scale)
            dists, nbrs = tr.query(X5_45[i5][:, cols] * scale, distance_upper_bound=0.05)
            for la, (d, lb) in enumerate(zip(dists.tolist(), nbrs.tolist())):
                if np.isfinite(d) and lb < len(i6) and y5_bim[i5[la]] != 7 and y5_bim[i5[la]] != y6[i6[lb]]:
                    y5_bim[i5[la]] = y6[i6[lb]]

    z8_match_y = np.full(len(y5), -1, dtype=np.int64)
    for st in np.unique(pg5):
        i5 = np.flatnonzero((pg5 == st) & (y5 > 0))
        i8 = np.flatnonzero(pg8 == st)
        if len(i5) and len(i8):
            tr = cKDTree(X8_45[i8][:, cols] * scale)
            dists, nbrs = tr.query(X5_45[i5][:, cols] * scale, distance_upper_bound=0.05)
            for la, (d, lb) in enumerate(zip(dists.tolist(), nbrs.tolist())):
                if np.isfinite(d) and lb < len(i8):
                    z8_match_y[i5[la]] = int(y8[i8[lb]])

    col = {nm: i for i, nm in enumerate(hf.FEATURES)}
    was_y8_zero = (z8_match_y == 0) & np.char.startswith(pg5, "vw_")
    ai5 = X5_45[:, col["all_ink_in_ratio"]]
    area5 = np.expm1(X5_45[:, 0])
    shf5 = X5_45[:, 17]
    # F261 (v16 / M13): Surgical internal-slat de-pollution ONLY (reverts ~2.2k genuine surrounded/high-ink
    # internal damper/slat boxes instead of 12.3k real hatched Viewer ducts & branches!).
    is_slat = was_y8_zero & (
        (area5 < 2.0)
        | ((area5 < 18.0) & (ai5 >= 1.20))
        | ((shf5 >= 0.90) & (area5 < 25.0) & (ai5 >= 0.45))
        | ((shf5 >= 0.95) & (ai5 >= 0.65))
    )
    y5_bim[is_slat] = 0

    sm_pgs = {st for st, ms in pg_med_s.items() if st.startswith("vw_") and ms < 4.5}
    add_sm = (
        np.isin(pg6, list(sm_pgs))
        & (y6 > 0)
        & (np.expm1(X6[:, 0]) >= 1.8)
        & (X6[:, col["all_ink_in_ratio"]] < 0.15)
        & (X6[:, col["hull_fill"]] >= 0.85)
    )

    X = np.vstack([X5_51, X6[add_sm]])
    y = np.concatenate([y5_bim, y6[add_sm]])
    in_sh = np.concatenate([in5, in6[add_sm]])
    pg = np.concatenate([pg5, pg6[add_sm]])
    sm_m = np.concatenate([np.zeros(len(y5), bool), np.ones(int(add_sm.sum()), bool)])
    is_gt = ~np.char.startswith(pg, "vw_")

    sw = np.where(is_gt, 0.36 / is_gt.sum(), 0.64 / (~is_gt).sum()) * len(y)
    # Upweight clean human-verified GT20 internal damper/slat negatives so OOD nested boxes stay clean
    sw = np.where(is_gt & (y == 0) & (in_sh >= 0.50), sw * 3.0, sw)
    sw = np.where(is_gt & (y == 0) & (in_sh < 0.50), sw * 1.25, sw)
    sw = np.where((~is_gt) & (y == 0) & (in_sh >= 0.50) & (X[:, col["all_ink_in_ratio"]] < 0.20), sw * 0.25, sw)
    sw = np.where(sm_m, sw * 0.50, sw)
    is_vw_noisy = (~is_gt) & (
        ((y == 6) & (X[:, col["coaxial_ends"]] >= 0.5))
        | ((y == 2) & (X[:, col["corners"]] == 4) & (X[:, col["arc_share"]] < 0.05))
        | ((y == 4) & (X[:, col["right_corners"]] == 4))
    )
    sw = np.where(is_vw_noisy, sw * 0.35, sw)
    sw = np.where(y == 3, sw * 2.0, sw)
    sw = np.where(y == 7, sw * 4.5, sw)

    clf = VotingClassifier(
        estimators=[
            ("hgb1", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=2.0, max_features=0.80, random_state=0)),
            ("hgb2", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=47, min_samples_leaf=20, l2_regularization=1.5, max_features=0.90, random_state=1)),
            ("hgb3", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=25, l2_regularization=3.0, max_features=0.75, random_state=2)),
        ],
        voting="soft",
        n_jobs=1,
    )
    clf.fit(X, y, sample_weight=sw)
    hf.save_classifier(args.out, clf, classes, features=hf.FEATURES_51)
    print(f"Saved 51f classifier {args.out} ({len(y):,} train rows) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
