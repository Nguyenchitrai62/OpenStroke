"""Extract 63-feature v19 face dataset (strictly Train188 from score_pack_v7_all, ZERO Val13 leakage)
and train the v19 3-HGB ensemble HVAC face classifier.

Features (`openstroke.hvac_faces.FEATURES_63`):
  - 45 base geometry + neighbourhood features (`FEATURES`)
  -  6 page-scale-relative features (`SCALE_REL_6`)
  - 12 v19 pure-CAD geometric-topology features (`V19_TOPO_12`):
       picked vs unpicked interior ink ratio, 4-right-corner dual-pair contact,
       flush end-cap vs side-wall-tap flags, neighbor edge width match,
       interior containment fraction, concave bays, sharp cusps, intrinsic flat ports.

Negative mining (strictly Train188 pages ONLY):
  - src_kind=0: Oracle GT-stroke faces (all 188 Train pages; includes real GT20 internal damper/slat y=0 faces).
  - src_kind=1: Pure unpicked CAD background boxes/grids/symbols (`gt_iou < 0.15` & `in_sh < 0.10`).
  - src_kind=2: Near-duct LIVE leakage negatives on human-verified GT20-Train pages (`y | near_unpicked`,
                keeping strictly `gt_iou < 0.15` & `in_sh < 0.15` faces touching real ducts).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import shapely
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import openstroke.hvac_faces as hf  # noqa: E402
from openstroke.relabel import page_segments_of  # noqa: E402


def _norm_gt_cls(name: str | None) -> str | None:
    if not name:
        return None
    s = str(name)
    if s in hf.CLASSES:
        return s
    if s == "Chân rẽ vuông tròn" or s.startswith("Chân rẽ"):
        return "Chân rẽ"
    if s.startswith("Duct"):
        return "Duct"
    if s.startswith("Elbow vuông"):
        return "Elbow vuông"
    if s.startswith("Elbow"):
        return "Elbow"
    if s.startswith("Concentric"):
        return "Concentric Reducer"
    if s.startswith("Eccentric"):
        return "Eccentric Reducer"
    if s.startswith("Tee"):
        return "Tee"
    return None


def _match_faces_to_gt(faces: list, gt_polys: list, gt_cls: list[str], gtree) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(faces)
    y = np.zeros(n, dtype=np.int64)
    in_sh = np.zeros(n, dtype=np.float32)
    best_ious = np.zeros(n, dtype=np.float32)
    if not n or gtree is None:
        return y, in_sh, best_ious
    for i, f in enumerate(faces):
        fa = max(float(f.area), 1e-9)
        best, bn, best_in = 0.0, "none", 0.0
        for k in gtree.query(f, predicate="intersects"):
            k = int(k)
            ia = f.intersection(gt_polys[k]).area
            iou = ia / max(fa + gt_polys[k].area - ia, 1e-9)
            sh = ia / fa
            if iou > best:
                best, bn = iou, gt_cls[k]
            if sh > best_in:
                best_in = sh
        if best >= 0.50 and bn in hf.CLASSES:
            y[i] = hf.CLASSES.index(bn)
        in_sh[i] = float(best_in)
        best_ious[i] = float(best)
    return y, in_sh, best_ious


def _extract_worker(job: tuple[str, str, str, bool, bool, bool]):
    stem, npz_path, gt_path, do_ora, do_bg_neg, do_near_neg = job
    rng = np.random.default_rng(abs(hash(stem)) % (2**32))

    raw_objs = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    gt_polys, gt_cls = [], []
    for o in raw_objs:
        nm = _norm_gt_cls(o.get("shape_name"))
        verts = o.get("vertices") or []
        if nm is None or len(verts) < 3:
            continue
        p = Polygon(np.asarray(verts, dtype=float)).buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda q: q.area)
        if p.geom_type == "Polygon" and p.area > 0.0:
            gt_polys.append(p)
            gt_cls.append(nm)
    gtree = shapely.STRtree(np.asarray(gt_polys, dtype=object)) if gt_polys else None

    with np.load(npz_path, allow_pickle=True) as z:
        d = {k: z[k] for k in ("segments", "shape_offsets", "label", "length", "op_counts") if k in z.files}
    segs = page_segments_of(d)
    picked = d["label"].astype(bool)
    curved = d["op_counts"][:, 1] > 0
    lengths = d["length"].astype(np.float64) if "length" in d else np.ones(len(picked), dtype=np.float64)

    Xs, Ys, Is, Ks = [], [], [], []

    # Pass 1: Oracle GT strokes (exact v19 candidate generator)
    if do_ora:
        faces, src, inner = hf.priority_candidates(segs, picked, curved=curved)
        faces, src, inner = hf._split_tangent_seams(faces, src, inner, segs, picked, curved)
        if faces:
            X45 = hf.face_features(faces, segs, picked, curved)
            X63 = hf._add_v19_topo_12(faces, X45, segs=segs, picked=picked)
            y, ish, _ = _match_faces_to_gt(faces, gt_polys, gt_cls, gtree)
            Xs.append(X63); Ys.append(y); Is.append(ish); Ks.append(np.zeros(len(y), dtype=np.int8))

    # Pass 2a: Dense local CAD background clusters (strictly non-GT: gt_iou < 0.15 & in_sh < 0.10).
    # Sample 3 contiguous local 160x160 pt windows so intersecting CAD walls/grids/symbols produce natural
    # stroke_cov_frac & interior-ink distributions (avoiding isolated cov==1.00 hollow-rectangle shortcuts!).
    if do_bg_neg and (~picked).any() and len(segs.seg):
        offs = d["shape_offsets"]
        unp_all = np.flatnonzero((~picked) & (lengths >= 1.5) & (lengths <= 120.0))
        patch_sh = []
        if len(unp_all) >= 30:
            u_s0 = segs.seg[offs[unp_all]]
            ux, uy = 0.5 * (u_s0[:, 0] + u_s0[:, 2]), 0.5 * (u_s0[:, 1] + u_s0[:, 3])
            for _ in range(3):
                seed_i = int(rng.integers(0, len(unp_all)))
                cx, cy = float(ux[seed_i]), float(uy[seed_i])
                in_p = unp_all[(np.abs(ux - cx) <= 80.0) & (np.abs(uy - cy) <= 80.0)]
                if len(in_p) > 450:
                    in_p = rng.choice(in_p, size=450, replace=False)
                if len(in_p) >= 15:
                    patch_sh.append(in_p)
        unp_idx = np.unique(np.concatenate(patch_sh)) if patch_sh else np.empty(0, dtype=np.int64)
        if len(unp_idx) >= 4:
            bg_mask = np.zeros(len(picked), dtype=bool)
            bg_mask[unp_idx] = True
            bf, _, _ = hf.priority_candidates(segs, bg_mask, curved=curved)
            if bf:
                if len(bf) > 600:
                    sel = rng.choice(len(bf), size=600, replace=False)
                    bf = [bf[int(k)] for k in sel]
                y_b, ish_b, iou_b = _match_faces_to_gt(bf, gt_polys, gt_cls, gtree)
                clean_b = np.flatnonzero((iou_b < 0.15) & (ish_b < 0.10))
                if len(clean_b):
                    X45_b = hf.face_features(bf, segs, bg_mask, curved)
                    X63_b = hf._add_v19_topo_12(bf, X45_b, segs=segs, picked=bg_mask)
                    keep_b = clean_b
                    if len(keep_b) > 260:
                        keep_b = rng.choice(keep_b, size=260, replace=False)
                    if len(keep_b):
                        Xs.append(X63_b[keep_b])
                        Ys.append(np.zeros(len(keep_b), dtype=np.int64))
                        Is.append(ish_b[keep_b])
                        Ks.append(np.ones(len(keep_b), dtype=np.int8))

    # Pass 2b: Near-duct + INTERNAL damper/slat/vane LIVE leakage negatives on human-verified GT20-Train pages!
    # Includes BOTH external near-duct FPs (iou<0.15, in_sh<0.15) AND internal damper/grille/turning-vane boxes
    # sitting inside real GT ducts (in_sh>=0.50, iou<0.35) — directly teaching M19 to reject OOD nested_box!
    if do_near_neg and gt_polys and (~picked).any() and len(segs.seg):
        gt_union_b = np.array([p.bounds for p in gt_polys], dtype=np.float64)
        s_own = segs.owner
        s_seg = segs.seg
        unp_seg_m = ~picked[s_own]
        if unp_seg_m.any():
            ux0 = np.minimum(s_seg[unp_seg_m, 0], s_seg[unp_seg_m, 2])
            uy0 = np.minimum(s_seg[unp_seg_m, 1], s_seg[unp_seg_m, 3])
            ux1 = np.maximum(s_seg[unp_seg_m, 0], s_seg[unp_seg_m, 2])
            uy1 = np.maximum(s_seg[unp_seg_m, 1], s_seg[unp_seg_m, 3])
            u_own = s_own[unp_seg_m]
            g_boxes = shapely.box(gt_union_b[:, 0] - 8.0, gt_union_b[:, 1] - 8.0, gt_union_b[:, 2] + 8.0, gt_union_b[:, 3] + 8.0)
            gbt = shapely.STRtree(g_boxes)
            s_boxes = shapely.box(ux0, uy0, ux1, uy1)
            si_hit, _ = gbt.query(s_boxes, predicate="intersects")
            if len(si_hit):
                near_sh = np.unique(u_own[si_hit])
                near_sh = near_sh[(lengths[near_sh] >= 1.2) & (lengths[near_sh] <= 80.0)]
                if len(near_sh) > 1000:
                    near_sh = rng.choice(near_sh, size=1000, replace=False)
                if len(near_sh) >= 4:
                    mix_mask = picked.copy()
                    mix_mask[near_sh] = True
                    mf, msrc, minn = hf.priority_candidates(segs, mix_mask, curved=curved)
                    mf, msrc, minn = hf._split_tangent_seams(mf, msrc, minn, segs, mix_mask, curved)
                    if mf:
                        y_m, ish_m, iou_m = _match_faces_to_gt(mf, gt_polys, gt_cls, gtree)
                        # Keep BOTH external near-duct FPs AND internal damper/slat sub-faces (in_sh>=0.50 & iou<0.35)!
                        neg_ext = np.flatnonzero((iou_m < 0.15) & (ish_m < 0.15))
                        neg_int = np.flatnonzero((ish_m >= 0.50) & (iou_m < 0.35))
                        if len(neg_ext) or len(neg_int):
                            X45_m = hf.face_features(mf, segs, mix_mask, curved)
                            X63_m = hf._add_v19_topo_12(mf, X45_m, segs=segs, picked=mix_mask)
                            if len(neg_ext) > 250:
                                neg_ext = rng.choice(neg_ext, size=250, replace=False)
                            if len(neg_int) > 350:
                                neg_int = rng.choice(neg_int, size=350, replace=False)
                            neg_m = np.concatenate([neg_ext, neg_int])
                            sk_m = np.concatenate([np.full(len(neg_ext), 2, dtype=np.int8), np.full(len(neg_int), 3, dtype=np.int8)])
                            Xs.append(X63_m[neg_m])
                            Ys.append(np.zeros(len(neg_m), dtype=np.int64))
                            Is.append(ish_m[neg_m])
                            Ks.append(sk_m)

    if not Xs:
        return stem, np.zeros((0, len(hf.FEATURES_63)), dtype=np.float32), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int8)
    return (
        stem,
        np.vstack(Xs).astype(np.float32),
        np.concatenate(Ys),
        np.concatenate(Is),
        np.concatenate(Ks),
    )


def extract_dataset(pack_dir: Path, val_pages_path: Path, out_npz: Path, workers: int, reuse_ora_npz: Path | None = None) -> None:
    t0 = time.time()
    rows = json.loads((pack_dir / "pages.json").read_text(encoding="utf-8"))
    val_stems = {r["stem"] for r in json.loads(val_pages_path.read_text(encoding="utf-8"))}
    train_rows = [r for r in rows if r.get("split") != "val"]
    train_stems = {r["stem"] for r in train_rows}
    assert not (train_stems & val_stems), f"LEAKAGE DETECTED: {train_stems & val_stems}"

    Xs, Ys, Is, Ks, Ps = [], [], [], [], []
    reuse_ora = reuse_ora_npz is not None and reuse_ora_npz.exists()
    if reuse_ora:
        with np.load(reuse_ora_npz, allow_pickle=True) as zr:
            m0 = zr["src_kind"] == 0
            pg0 = zr["page"][m0].astype(str)
            assert not (set(np.unique(pg0)) & val_stems), "VAL LEAKAGE IN REUSE NPZ!"
            Xs.append(zr["X"][m0].astype(np.float32))
            Ys.append(zr["y"][m0].astype(np.int64))
            Is.append(zr["in_sh"][m0].astype(np.float32))
            Ks.append(zr["src_kind"][m0].astype(np.int8))
            Ps.extend(pg0.tolist())
        print(f"Reused {int(m0.sum()):,} src_kind=0 oracle rows from {reuse_ora_npz}; extracting clean negatives only...", flush=True)

    jobs = []
    vw_idx = 0
    for r in train_rows:
        st = r["stem"]
        is_vw = st.startswith("vw_")
        do_bg = (not is_vw) or (vw_idx % 3 == 0)
        do_near = not is_vw  # human-verified complete GT20-Train pages ONLY
        if is_vw:
            vw_idx += 1
        do_ora = not reuse_ora
        if do_ora or do_bg or do_near:
            jobs.append((st, str(pack_dir / "npz" / f"{st}.npz"), str(pack_dir / "gt" / f"{st}.json"), do_ora, do_bg, do_near))

    from concurrent.futures import as_completed

    print(f"Extracting 63f v19 faces on {len(jobs)} TRAIN pages ONLY (0/{len(val_stems)} Val pages)...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_extract_worker, j) for j in jobs]
        for fut in as_completed(futs):
            st, x, y, ish, sk = fut.result()
            done += 1
            if len(y):
                Xs.append(x); Ys.append(y); Is.append(ish); Ks.append(sk)
                Ps.extend([st] * len(y))
            if done % 15 == 0 or done == len(jobs):
                print(f"  {done:3d}/{len(jobs)} pages ({time.time()-t0:.1f}s), rows={sum(len(v) for v in Ys):,}", flush=True)

    X_all = np.vstack(Xs)
    y_all = np.concatenate(Ys)
    in_all = np.concatenate(Is)
    sk_all = np.concatenate(Ks)
    p_all = np.asarray(Ps)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X=X_all,
        y=y_all,
        in_sh=in_all,
        src_kind=sk_all,
        page=p_all,
        features=np.asarray(hf.FEATURES_63),
        classes=np.asarray(hf.CLASSES),
    )
    cnts = {hf.CLASSES[i]: int(c) for i, c in enumerate(np.bincount(y_all, minlength=len(hf.CLASSES)))}
    sk_cnts = {int(k): int((sk_all == k).sum()) for k in (0, 1, 2, 3)}
    print(f"Saved {out_npz} ({X_all.shape}) in {time.time()-t0:.1f}s | classes={cnts} | src_kind={sk_cnts}", flush=True)


def recompute_scale_rel_live_matched(X: np.ndarray, pg: np.ndarray, sk: np.ndarray) -> np.ndarray:
    """Recompute SCALE_REL_6 (cols 45..50) per page on sk==0 | sk==2 so page scale stats match LIVE candidate pools."""
    X = X.copy()
    for st in np.unique(pg):
        m_all = pg == st
        m_ref = m_all & ((sk == 0) | (sk == 2))
        if not m_ref.any():
            m_ref = m_all
        Xr = X[m_ref]
        short_r = np.expm1(np.clip(Xr[:, 2], 0.0, 12.0))
        long_r = np.expm1(np.clip(Xr[:, 1], 0.0, 12.0))
        area_r = np.expm1(np.clip(Xr[:, 0], 0.0, 20.0))
        ref = (short_r >= 1.2) & (Xr[:, 15] >= 3) & (Xr[:, 3] >= 1.5)
        if int(ref.sum()) < 3:
            ref = short_r >= 1.2
        if int(ref.sum()) < 3:
            ref = np.ones(len(Xr), dtype=bool)
        med_s = max(float(np.median(short_r[ref])), 1.2)
        p90_s = max(float(np.percentile(short_r[ref], 90)), 1.8)
        med_l = max(float(np.median(long_r[ref])), 2.5)
        med_a = max(float(np.median(area_r[ref])), 3.0)

        Xa = X[m_all]
        short = np.expm1(np.clip(Xa[:, 2], 0.0, 12.0))
        long_ = np.expm1(np.clip(Xa[:, 1], 0.0, 12.0))
        area = np.expm1(np.clip(Xa[:, 0], 0.0, 20.0))
        nb_max_sr = Xa[:, 36]
        X[m_all, 45] = np.minimum(short / med_s, 15.0)
        X[m_all, 46] = np.minimum(short / p90_s, 10.0)
        X[m_all, 47] = np.minimum(long_ / med_l, 30.0)
        X[m_all, 48] = np.log1p(np.minimum(area / med_a, 500.0))
        X[m_all, 49] = np.log1p(p90_s)
        X[m_all, 50] = np.minimum((short * nb_max_sr) / p90_s, 10.0)
    return X


def fit_v19(
    npz_path: Path,
    val_pages_path: Path,
    out_joblib: Path,
    gt_share: float = 0.30,
    bg_neg_w: float = 0.80,
    near_neg_w: float = 0.90,
    int_neg_w: float = 2.5,
    vw_none_w: float = 0.25,
    max_iter: int = 550,
) -> None:
    t0 = time.time()
    val_stems = {r["stem"] for r in json.loads(val_pages_path.read_text(encoding="utf-8"))}
    with np.load(npz_path, allow_pickle=True) as z:
        X = z["X"].astype(np.float64)
        y = z["y"].astype(np.int64)
        in_sh = z["in_sh"].astype(np.float64)
        sk = z["src_kind"].astype(np.int64)
        pg = z["page"].astype(str)
        classes = tuple(str(c) for c in z["classes"])
        feats = tuple(str(f) for f in z["features"])
    assert not (set(np.unique(pg)) & val_stems), "VAL LEAKAGE IN NPZ!"
    assert list(feats) == list(hf.FEATURES_63)

    X = recompute_scale_rel_live_matched(X, pg, sk)
    col = {nm: i for i, nm in enumerate(hf.FEATURES_63)}
    is_gt = ~np.char.startswith(pg, "vw_")
    is_ora = sk == 0
    is_bg = sk == 1
    is_near = sk == 2
    is_int = sk == 3

    area = np.expm1(np.clip(X[:, 0], 0.0, 20.0))
    crn = X[:, col["corners"]]
    rcrn = X[:, col["right_corners"]]
    hf_v = X[:, col["hull_fill"]]
    rf_v = X[:, col["rect_fill"]]
    ai = X[:, col["all_ink_in_ratio"]]
    pi = X[:, col["picked_ink_in_ratio"]]
    shf = X[:, col["shared_frac"]]
    cont = X[:, col["contained_frac"]]
    nb_c = X[:, col["nb_shared_cnt"]]
    rel_a = np.expm1(np.clip(X[:, col["rel_area_med"]], 0.0, 10.0))

    # Surgical physical slats on VW -> y=0; contradictory nested VW Duct/CR (cont>=0.85) -> excluded (sw=0),
    # while preserving rare classes (Elbow vuông, Tee) and clean GT20 crossing ducts!
    vw_slat_y = (
        (~is_gt) & is_ora & (y > 0) & (
            ((area < 2.0) & (rel_a < 0.05))
            | ((cont >= 0.85) & (area < 22.0) & (shf >= 0.90) & (ai >= 0.45))
            | ((crn == 3) & (area < 12.0) & (y == 1))
        )
    )
    vw_nested_excl = (~is_gt) & is_ora & np.isin(y, [1, 6]) & (cont >= 0.85) & (~vw_slat_y)
    y_fit = y.copy()
    y_fit[vw_slat_y] = 0

    # Base mass: balance GT20-Train vs VW168-Train on clean oracle faces
    sw = np.ones(len(y_fit), dtype=np.float64)
    n_gt_ora = max(int((is_gt & is_ora).sum()), 1)
    n_vw_ora = max(int(((~is_gt) & is_ora & (~vw_nested_excl)).sum()), 1)
    n_ora = n_gt_ora + n_vw_ora
    sw = np.where(is_gt & is_ora, (gt_share / n_gt_ora) * n_ora, sw)
    sw = np.where((~is_gt) & is_ora, ((1.0 - gt_share) / n_vw_ora) * n_ora, sw)
    sw = np.where(vw_nested_excl, 0.0, sw)

    # Human-verified GT20 internal damper/slat y=0 faces: strong negative anchor (keeps OOD nested_box clean!)
    sw = np.where(is_gt & is_ora & (y_fit == 0) & (in_sh >= 0.50), sw * 3.0, sw)
    sw = np.where(is_gt & is_ora & (y_fit == 0) & (in_sh < 0.50), sw * 1.4, sw)

    # Viewer V1 oracle y=0 faces: keep genuine slats/contained boxes, softly downweight hollow unannotated collars
    vw_true_slat = (~is_gt) & is_ora & (y_fit == 0) & ((in_sh >= 0.50) | (cont >= 0.85) | (ai >= 0.45) | (crn == 3))
    vw_hollow_none = (~is_gt) & is_ora & (y_fit == 0) & (~vw_true_slat)
    sw = np.where(vw_true_slat, sw * 2.5, sw)
    sw = np.where(vw_hollow_none, sw * vw_none_w, sw)

    # Keep ALL synthetic negatives (softly reweight hollow rectangles instead of deleting — prevents LIVE phantom leak!)
    strong_syn = (crn <= 3) | (ai >= 0.45) | (pi >= 0.20) | (hf_v < 0.84) | (rf_v < 0.62) | (area < 3.0) | ((nb_c == 0) & (ai >= 0.15))
    sw = np.where(is_bg & strong_syn, bg_neg_w, sw)
    sw = np.where(is_bg & (~strong_syn), 0.25, sw)
    sw = np.where(is_near & strong_syn, near_neg_w, sw)
    sw = np.where(is_near & (~strong_syn), 0.35, sw)
    sw = np.where(is_int, int_neg_w, sw)

    # Softly downweight physically contradictory Viewer V1 foreground labels (matching M13; never crush multi-bay Elbows!)
    is_vw_noisy = (~is_gt) & is_ora & (y_fit > 0) & (
        ((y_fit == 6) & (X[:, col["coaxial_ends"]] >= 0.5))
        | ((y_fit == 2) & (crn == 4) & (X[:, col["arc_share"]] < 0.05))
        | ((y_fit == 4) & (rcrn == 4))
    )
    sw = np.where(is_vw_noisy, sw * 0.35, sw)

    # Rare-class importance weights (Elbow vuông, Eccentric Reducer, Tee)
    sw = np.where(y_fit == 3, sw * 2.2, sw)
    sw = np.where(y_fit == 5, sw * 1.3, sw)
    sw = np.where(y_fit == 7, sw * 4.5, sw)

    keep_nz = sw > 0.0
    clf = VotingClassifier(
        estimators=[
            ("hgb1", HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=3.0, max_features=0.75, random_state=0)),
            ("hgb2", HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=47, min_samples_leaf=25, l2_regularization=2.5, max_features=0.80, random_state=1)),
            ("hgb3", HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=4.0, max_features=0.70, random_state=2)),
        ],
        voting="soft",
        n_jobs=3,
    )
    print(f"Fitting 63f v19 3-HGB ensemble on {int(keep_nz.sum()):,}/{len(y_fit):,} Train188 rows (vw_slat={int(vw_slat_y.sum())}, vw_nested_excl={int(vw_nested_excl.sum())})...", flush=True)
    clf.fit(X[keep_nz], y_fit[keep_nz], sample_weight=sw[keep_nz])
    out_joblib.parent.mkdir(parents=True, exist_ok=True)
    hf.save_classifier(out_joblib, clf, classes, features=hf.FEATURES_63)
    print(f"Saved 63f classifier {out_joblib} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract & train 63f v19 HVAC face classifier (strictly Train188).")
    ap.add_argument("--pack", default=str(ROOT / "datasets/score_pack_v7_all"))
    ap.add_argument("--val-pages", default=str(ROOT / "datasets/score_pack_v7_val/pages.json"))
    ap.add_argument("--cache-npz", default=str(ROOT / "datasets/e13_v6/faces_train_v19c_63f.npz"))
    ap.add_argument("--reuse-ora-npz", default=None)
    ap.add_argument("--out", default=str(ROOT / "models/hvac_faces.joblib"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--gt-share", type=float, default=0.30)
    ap.add_argument("--bg-neg-w", type=float, default=0.80)
    ap.add_argument("--near-neg-w", type=float, default=0.90)
    ap.add_argument("--int-neg-w", type=float, default=2.5)
    ap.add_argument("--vw-none-w", type=float, default=0.25)
    ap.add_argument("--max-iter", type=int, default=550)
    args = ap.parse_args()

    cache = Path(args.cache_npz)
    if not args.skip_extract or not cache.exists():
        extract_dataset(Path(args.pack), Path(args.val_pages), cache, args.workers, Path(args.reuse_ora_npz) if args.reuse_ora_npz else None)
    if args.extract_only:
        return
    fit_v19(
        cache,
        Path(args.val_pages),
        Path(args.out),
        gt_share=args.gt_share,
        bg_neg_w=args.bg_neg_w,
        near_neg_w=args.near_neg_w,
        int_neg_w=args.int_neg_w,
        vw_none_w=args.vw_none_w,
        max_iter=args.max_iter,
    )


if __name__ == "__main__":
    main()
