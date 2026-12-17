"""Build `datasets/plumbing_v10_verified` (653p: 594 Train + 59 Val) +
`datasets/plumbing_v10_test_okr_qc` (73p: 18 OKR + 55 QC) + standalone ZIPs.

Combines TWO 100%-visually-verified upgrades on top of frozen `datasets/plumbing_v9_notext` & `plumbing_v9_test_okr_qc`:
  1. **Zero Vector Text (`y = 0` on 100% of vector text, user rule 2026-12-17):**
     - Applies Pass-2 + Pass-2b (`57` pages, `1,492` shapes, visually verified 100% across 60/60 Pass-2 + 21/21 Pass-2b sheets):
       removes pipe-touching `TR/TX/TB/TM/MG/PWG/HWS/HWR/SW/AS/CW/HW`, `HWR` diagonal `R` legs, standalone `H`,
       rotated `M`/`W` on `D60-2%-1.0M`, `PWT` + `C` on `ds_c04_08_0d068ff1_p0009`, `G`/`W` on `ds_c04_06_4c8e133a_p0034`,
       and surgical `KI` on `lan_jd_c48a75d3_p030` (zero drain fixtures / fittings / valves / pipes touched).
     - Combined with Pass 1 (`30,431` shapes / `65` pages): **`31,923` vector text shapes** cleanly set to `y = 0`.
  2. **Human-Grouped Web `Line` Object Instances (`oinst`, user rule 2026-12-17):**
     - On every `ds_*` page that carries human-drawn `Line` objects in `datasets/viewer_plumbing38_20261215/labels.json`
       (`291` Train pages + `24` Test pages = `315` pages), transfers exact human object IDs onto the clean `y = 1`
       vector strokes via arc-sampled union-of-edges geometric + angular matching (`lin_tol=1.8pt, curve_tol=2.6pt,
       rib_tol=3.2pt, da<=24 deg`). Keeps parallel corridor pipes & apartment networks separated as drawn by humans
       and unifies dashed/inline-text trees without ever importing 3D isometric diagrams!
     - Any real `y = 1` pipe strokes not covered by `Line` (and pages without `Line`) retain 100% pipe recall and
       are grouped cleanly into disjoint `oinst` IDs via F346+ `stroke_networks` using original `line1..line10`
       system IDs from `datasets/viewer_plumbing38_20261215/extracted/<stem>.npz`.
  3. **Strict Integrity Guarantees (`AGENTS.md §0.4`):**
     - Keeps `datasets/plumbing_v6`, `v7`, `v8_manual`, `v8_balanced`, `v9_notext`, `v9_test_okr_qc` 100% frozen.
     - Synchronizes `label`, `fcls`, `oinst`, `ocls`, `octr`, `gt/<stem>.json`, `manifest.json` (`records` + `physical_pages`),
       `folds.json`, and `protocol.json` with `0` mismatch across all `653 + 73 = 726` pages before zipping.

Usage:
    py -3.12 research/dataset_history/plumbing_v10_verified/build_plumbing_v10_verified.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from openstroke.folds import resolve as resolve_folds  # noqa: E402
from openstroke.line_decoder import decode_lines  # noqa: E402
from openstroke.obj_groups import stroke_networks  # noqa: E402
from openstroke.relabel import page_segments_of  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC_MAIN = ROOT / "datasets" / "plumbing_v9_notext"
SRC_TEST = ROOT / "datasets" / "plumbing_v9_test_okr_qc"
VIEWER_DIR = ROOT / "datasets" / "viewer_plumbing38_20261215"
EXT_DIR = VIEWER_DIR / "extracted"
LABELS_JSON = VIEWER_DIR / "labels.json"

OUT_MAIN = ROOT / "datasets" / "plumbing_v10_verified"
OUT_TEST = ROOT / "datasets" / "plumbing_v10_test_okr_qc"
ZIP_MAIN = ROOT / "datasets" / "openstroke_plumbing_v10_verified_data.zip"
ZIP_TEST = ROOT / "datasets" / "openstroke_plumbing_v10_test_okr_qc_data.zip"

PASS2_REMOVED_JSON = HERE / "pass2_removed_indices.json"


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


def _extract_line_segs(objs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    l_segs, l_oid = [], []
    for oi, o in enumerate(objs):
        if o.get("draw_mode") not in ("line", "segment"):
            continue
        pts = o.get("points", [])
        eds = o.get("line_edges")
        if not eds and len(pts) >= 2:
            eds = [(i, i + 1) for i in range(len(pts) - 1)]
        for a, b in (eds or []):
            if 0 <= a < len(pts) and 0 <= b < len(pts):
                ax, ay, bx, by = float(pts[a][0]), float(pts[a][1]), float(pts[b][0]), float(pts[b][1])
                if math.hypot(bx - ax, by - ay) > 1e-4:
                    l_segs.append([ax, ay, bx, by])
                    l_oid.append(oi)
    if not l_segs:
        return np.zeros((0, 4), np.float64), np.zeros(0, np.int32)
    return np.asarray(l_segs, np.float64), np.asarray(l_oid, np.int32)


def _pt_seg_dist(px: float, py: float, seg: np.ndarray) -> float:
    ax, ay, bx, by = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    u = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + u * vx), py - (ay + u * vy))


def _match_strokes_to_line_objs(
    save_dict: dict[str, np.ndarray],
    y_pos: np.ndarray,
    objs: list[dict],
    lin_tol: float = 1.8,
    rib_tol: float = 3.2,
    curve_tol: float = 2.6,
) -> tuple[np.ndarray, float, int]:
    """Arc-sampled union-of-edges geometric + angular matcher from `y=1` strokes to Web `Line` objects."""
    yi = np.flatnonzero(y_pos)
    n = len(y_pos)
    assigned = np.full(n, -1, dtype=np.int32)
    if not len(yi) or not objs:
        return assigned, 0.0, 0

    l_segs, l_oid = _extract_line_segs(objs)
    if len(l_segs) == 0:
        return assigned, 0.0, 0

    dx = l_segs[:, 2] - l_segs[:, 0]
    dy = l_segs[:, 3] - l_segs[:, 1]
    l_L = np.hypot(dx, dy)
    l_ang = np.arctan2(dy, dx) % math.pi
    n_s = np.maximum(2, np.ceil(l_L / 2.0).astype(np.int64) + 1)
    tot = int(n_s.sum())
    s_idx = np.repeat(np.arange(len(l_segs), dtype=np.int64), n_s)
    starts = np.cumsum(n_s) - n_s
    pos = np.arange(tot) - np.repeat(starts, n_s)
    t = pos / np.maximum(np.repeat(n_s - 1, n_s), 1)
    l_pts = np.stack([l_segs[s_idx, 0] + t * dx[s_idx], l_segs[s_idx, 1] + t * dy[s_idx]], axis=1)
    ltree = cKDTree(l_pts)

    segs = np.asarray(save_dict["segments"], dtype=np.float64)
    off = np.asarray(save_dict["shape_offsets"], dtype=np.int64)
    tc = save_dict["type_code"]
    L = np.asarray(save_dict["length"], dtype=np.float64)

    matched_L = 0.0
    unmatched_L = 0.0
    for i in yi.tolist():
        s0, s1 = int(off[i]), int(off[i + 1])
        ss = segs[s0:s1]
        if len(ss) == 0:
            continue
        is_rib = int(tc[i]) >= 1
        sl = np.hypot(ss[:, 2] - ss[:, 0], ss[:, 3] - ss[:, 1])
        s_ang = np.arctan2(ss[:, 3] - ss[:, 1], ss[:, 2] - ss[:, 0]) % math.pi
        tol = rib_tol if is_rib else (lin_tol if len(ss) == 1 else curve_tol)

        tot_sl = float(sl.sum())
        step = max(4.0, tot_sl / 32.0)
        q_pts, q_ang, q_w, q_chk = [], [], [], []
        for k in range(len(ss)):
            lk = float(sl[k])
            if lk < 1e-6:
                q_pts.append((float(ss[k, 0]), float(ss[k, 1])))
                q_ang.append(0.0)
                q_w.append(0.1)
                q_chk.append(False)
                continue
            m = max(1, int(math.ceil(lk / step)))
            if len(ss) == 1 and m < 3:
                m = 3
            wk = lk / m
            chk = (not is_rib) and (lk >= 2.4) and (len(ss) <= 6 or lk >= 4.0)
            ak = float(s_ang[k])
            ax, ay, bx, by = float(ss[k, 0]), float(ss[k, 1]), float(ss[k, 2]), float(ss[k, 3])
            for j in range(m):
                u = (j + 0.5) / m
                q_pts.append((ax + u * (bx - ax), ay + u * (by - ay)))
                q_ang.append(ak)
                q_w.append(wk)
                q_chk.append(chk)
        if len(q_pts) > 48:
            idx_sub = np.linspace(0, len(q_pts) - 1, 48).round().astype(np.int64)
            q_pts = [q_pts[z] for z in idx_sub]
            q_ang = [q_ang[z] for z in idx_sub]
            q_w = [q_w[z] for z in idx_sub]
            q_chk = [q_chk[z] for z in idx_sub]

        q_arr = np.asarray(q_pts, dtype=np.float64)
        kk = min(8, len(l_pts))
        dists, inds = ltree.query(q_arr, k=kk)
        if kk == 1:
            dists, inds = dists[:, None], inds[:, None]
        if float(dists[:, 0].min()) > tol + 1.8:
            unmatched_L += float(L[i])
            continue

        oid_edges: dict[int, set[int]] = defaultdict(set)
        for r_i in range(len(q_arr)):
            for c_i in range(kk):
                if dists[r_i, c_i] <= tol + 2.2:
                    e = int(s_idx[inds[r_i, c_i]])
                    oid_edges[int(l_oid[e])].add(e)
        if not oid_edges:
            unmatched_L += float(L[i])
            continue

        w_tot = sum(q_w)
        per_pt_covered = [False] * len(q_arr)
        oid_covs = {}
        for oid, es in oid_edges.items():
            es_list = list(es)
            w_ok = 0.0
            d_wsum = 0.0
            for r_i in range(len(q_arr)):
                px, py = q_pts[r_i]
                ak = q_ang[r_i]
                chk = q_chk[r_i]
                best_d = 1e9
                for e in es_list:
                    if chk:
                        da = abs(ak - float(l_ang[e]))
                        da = min(da, math.pi - da)
                        if da > math.radians(24.0):
                            continue
                    de = _pt_seg_dist(px, py, l_segs[e])
                    if de < best_d:
                        best_d = de
                if best_d <= tol:
                    w_ok += q_w[r_i]
                    d_wsum += q_w[r_i] * best_d
                    per_pt_covered[r_i] = True
            cov = w_ok / max(w_tot, 1e-6)
            if cov > 0:
                oid_covs[oid] = (cov, d_wsum / max(w_ok, 1e-6))

        union_cov = sum(q_w[r_i] for r_i, ok in enumerate(per_pt_covered) if ok) / max(w_tot, 1e-6)
        qual_oids = [(oid, cov, d_avg) for oid, (cov, d_avg) in oid_covs.items() if cov >= 0.70]
        if not qual_oids and union_cov >= 0.80:
            qual_oids = [(oid, cov, d_avg) for oid, (cov, d_avg) in oid_covs.items() if cov >= 0.30]

        if qual_oids:
            max_cov = max(x[1] for x in qual_oids)
            top = [x for x in qual_oids if x[1] >= max_cov - 0.03]
            assigned[i] = min(top, key=lambda x: x[2])[0]
            matched_L += float(L[i])
        else:
            unmatched_L += float(L[i])

    n_used = len(set(assigned[yi].tolist()) - {-1})
    return assigned, matched_L / max(matched_L + unmatched_L, 1e-6), n_used


def _compact_oinst(oi_raw: np.ndarray, pos_m: np.ndarray) -> np.ndarray:
    oi_new = np.full(len(pos_m), -1, dtype=np.int32)
    pos_i = np.flatnonzero(pos_m)
    if not len(pos_i):
        return oi_new
    uniq = sorted(set(int(v) for v in oi_raw[pos_i]))
    remap = {old: new for new, old in enumerate(uniq)}
    for i in pos_i.tolist():
        oi_new[i] = remap[int(oi_raw[i])]
    return oi_new


def _process_one_page(task: dict) -> dict:
    stem = task["stem"]
    rec = dict(task["rec"])
    src_dir = Path(task["src_dir"])
    out_dir = Path(task["out_dir"])
    rem_idx = task["rem_idx"]          # Pass-2+2b text shape indices (list[int])
    line_objs = task["line_objs"]      # Web `Line` objects (list[dict]) or None
    line_status = task["line_status"]  # str or ""

    src_npz = src_dir / f"{stem}.npz"
    src_gt = src_dir / "gt" / f"{stem}.json"
    dst_npz = out_dir / f"{stem}.npz"
    dst_gt = out_dir / "gt" / f"{stem}.json"

    has_line = bool(line_objs)
    if not rem_idx and not has_line:
        shutil.copy2(src_npz, dst_npz)
        shutil.copy2(src_gt, dst_gt)
        with np.load(dst_npz, allow_pickle=True) as z:
            y_u8 = z["label"].astype(np.uint8)
            oi_i32 = z["oinst"].astype(np.int32)
            L = z["length"].astype(np.float64)
        pos_m = y_u8 > 0
        fg_n = int(pos_m.sum())
        fg_L = float(L[pos_m].sum())
        n_g = int(len(np.unique(oi_i32[pos_m]))) if fg_n else 0
        rec["oinst_source"] = "f346_stroke_networks"
        return {
            "rec": rec, "stem": stem, "text_edited": False, "line_grouped": False,
            "removed_n": 0, "removed_L": 0.0, "line_match_frac": 0.0,
            "old_n": fg_n, "new_n": fg_n, "old_L": round(fg_L, 2), "new_L": round(fg_L, 2),
            "old_g": n_g, "new_g": n_g,
        }

    with np.load(src_npz, allow_pickle=True) as z:
        save_dict = {k: z[k] for k in z.files}

    y_old = save_dict["label"].astype(np.int64).copy()
    oi_old = save_dict["oinst"].astype(np.int64).copy()
    L = np.asarray(save_dict["length"], dtype=np.float64)
    tc = save_dict["type_code"]
    old_n = int((y_old > 0).sum())
    old_L = float(L[y_old > 0].sum())
    old_g = int(len(np.unique(oi_old[y_old > 0]))) if old_n else 0

    # 1. Remove visually-verified Pass-2+2b residual vector text shapes
    y_new = y_old.copy()
    removed_L = 0.0
    if rem_idx:
        rem_arr = np.asarray(rem_idx, dtype=np.int64)
        assert np.all(y_old[rem_arr] > 0), f"{stem}: rem_idx contains non-positive shape!"
        removed_L = float(L[rem_arr].sum())
        y_new[rem_arr] = 0
    pos_m = y_new > 0

    # 2. Load original `line_cls` (`line1..line10`) from viewer_plumbing38/extracted if available (for fallback grouping)
    ext_lc = None
    ext_npz = EXT_DIR / f"{stem}.npz"
    if stem.startswith("ds_") and ext_npz.exists():
        with np.load(ext_npz, allow_pickle=True) as ez:
            if "line_cls" in ez.files and len(ez["line_cls"]) == len(y_new):
                ext_lc = ez["line_cls"].astype(np.int64)

    # 3. Build `oinst`: Human Web `Line` grouping first, F346+ `stroke_networks` fallback on uncovered/non-Line strokes!
    line_match_frac = 0.0
    used_line = False
    if pos_m.any():
        seg = np.asarray(save_dict["segments"], dtype=np.float64)
        off = np.asarray(save_dict["shape_offsets"], dtype=np.int64)
        own = np.repeat(np.arange(len(y_new), dtype=np.int64), np.diff(off))
        attrs = {k: save_dict[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in save_dict}

        oi_comb = np.full(len(y_new), -1, dtype=np.int64)
        next_gid = 0

        if has_line:
            asgn, line_match_frac, n_used = _match_strokes_to_line_objs(save_dict, pos_m, line_objs)
            if n_used > 0:
                used_line = True
                m_mask = pos_m & (asgn >= 0)
                oi_comb[m_mask] = asgn[m_mask].astype(np.int64)
                next_gid = int(oi_comb[m_mask].max()) + 1
                unm_mask = pos_m & (asgn < 0)
            else:
                unm_mask = pos_m
        else:
            unm_mask = pos_m

        if unm_mask.any():
            # Group uncovered strokes cleanly into disjoint IDs using original line1..line10 if available
            if ext_lc is not None:
                # Guarantee every positive uncovered stroke has a positive class id (use max+1 if ext_lc==0 from manual recovery)
                fallback_cls = np.where(ext_lc > 0, ext_lc, int(ext_lc.max()) + 1)
                keep_cls = np.where(unm_mask, fallback_cls, 0).astype(np.int64)
                use_direct = True
            else:
                # Non-ds page (e.g. lan_jd_c48a75d3_p030, lan_hampton_ht_66d982fa_p007): binary stroke_networks
                # reconnects cleanly across newly removed inline KI / HWR text gaps while respecting RGB/width/style!
                keep_cls = unm_mask.astype(np.int64)
                use_direct = False
            sub_oi = stroke_networks(seg, own, keep_cls, attrs=attrs, same_cls_direct_touch=use_direct).astype(np.int64)
            sub_fg = unm_mask & (sub_oi >= 0)
            if sub_fg.any():
                oi_comb[sub_fg] = sub_oi[sub_fg] + next_gid
        oi_new = _compact_oinst(oi_comb, pos_m)
    else:
        oi_new = np.full(len(y_new), -1, dtype=np.int32)

    y_u8 = (y_new > 0).astype(np.uint8)
    fcls_i8 = y_u8.astype(np.int8)
    ocls_i8 = np.zeros(len(y_u8), dtype=np.int8)
    octr_f32 = _compute_octr(save_dict, y_u8, oi_new)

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

    # Resync gt/<stem>.json strictly (only re-decode lines if label changed, else copy & update stats!)
    new_n = int((y_u8 > 0).sum())
    new_L = float(L[y_u8 > 0].sum())
    bg_L = float(L[y_u8 == 0].sum())
    tc2_L = float(L[(y_u8 > 0) & (tc == 2)].sum()) if new_n else 0.0
    vals, cnts = np.unique(oi_new[y_u8 > 0], return_counts=True) if new_n else (np.array([]), np.array([]))
    new_g = int(len(vals))
    new_sing = int((cnts == 1).sum()) if new_n else 0

    if rem_idx:
        base_gt = json.loads(src_gt.read_text(encoding="utf-8"))
        segs = page_segments_of(save_dict)
        if new_n:
            dec_gt = decode_lines(segs, (y_u8 > 0).astype(np.float64), 0.5, mode="plumbing", type_code=tc)
            gt_lines = [
                {"shape_name": "Line", "vertices": ln["vertices"], "length": ln["length"], "members": ln["members"]}
                for ln in dec_gt["lines"]
            ]
            gt_fittings = dec_gt["fittings"]
        else:
            gt_lines, gt_fittings = [], []
        gt_obj = dict(base_gt)
        gt_obj["n_shapes"] = int(len(y_u8))
        gt_obj["n_pos"] = new_n
        gt_obj["true_length_pt"] = round(new_L, 2)
        gt_obj["lines"] = gt_lines
        gt_obj["fittings"] = gt_fittings
        gt_obj["fitting_counts"] = dict(Counter(f["shape_name"] for f in gt_fittings))
        dst_gt.write_text(json.dumps(gt_obj, ensure_ascii=False), encoding="utf-8")
    else:
        shutil.copy2(src_gt, dst_gt)

    rec["n_shapes"] = int(len(y_u8))
    rec["n_obj_groups"] = new_g
    rec["oinst_source"] = f"web_line_{line_status}_hybrid" if used_line else "f346_stroke_networks"
    if used_line:
        rec["web_line_match_frac"] = round(line_match_frac, 4)
    if rem_idx:
        rec["v10_pass2_text_removed"] = int(len(rem_idx))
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
        "rec": rec, "stem": stem, "text_edited": bool(rem_idx), "line_grouped": used_line,
        "removed_n": int(len(rem_idx)), "removed_L": round(removed_L, 2),
        "line_match_frac": round(line_match_frac, 4),
        "old_n": old_n, "new_n": new_n, "old_L": round(old_L, 2), "new_L": round(new_L, 2),
        "old_g": old_g, "new_g": new_g,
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
    tot_sing = 0
    for r in mf["records"]:
        s = r["stem"]
        with np.load(ds_dir / f"{s}.npz", allow_pickle=True) as z:
            y = z["label"].astype(np.uint8)
            fc = z["fcls"]
            oi = z["oinst"]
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
            _, cnts = np.unique(oi[pos_m], return_counts=True)
            tot_groups += len(cnts)
            tot_sing += int((cnts == 1).sum())
    assert mismatches == 0, f"{name}: {mismatches} mismatches!"
    return {
        "pages": len(mf["records"]),
        "mismatches": mismatches,
        "folds_warnings": len(warn),
        "tot_pos_n": tot_pos_n,
        "tot_pos_L": round(tot_pos_L, 1),
        "tot_groups": tot_groups,
        "tot_singletons": tot_sing,
    }


def _pack_zip(ds_dir: Path, zip_path: Path) -> tuple[int, float]:
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    n_files = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in sorted(ds_dir.rglob("*")):
            if p.is_file():
                zf.write(p, f"{ds_dir.name}/{p.relative_to(ds_dir).as_posix()}")
                n_files += 1
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
    if zip_path.exists():
        zip_path.unlink()
    tmp_zip.rename(zip_path)
    return n_files, round(zip_path.stat().st_size / (1024 * 1024), 1)


def _build_one(name: str, src_dir: Path, out_dir: Path, zip_path: Path, lb_map: dict, p2_rem: dict, workers: int, do_zip: bool):
    t0 = time.time()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "gt").mkdir(parents=True)

    src_mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    for r in src_mf["records"]:
        s = r["stem"]
        rem = p2_rem.get(s, [])
        l_objs = None
        l_st = ""
        if s.startswith("ds_"):
            pg = lb_map.get((r["filename"], int(r["page_number"])))
            if pg:
                lo = pg["labels"].get("Line", {})
                objs = lo.get("objects", [])
                if objs:
                    l_objs = objs
                    l_st = str(lo.get("status", ""))
        tasks.append({
            "stem": s, "rec": r, "src_dir": str(src_dir), "out_dir": str(out_dir),
            "rem_idx": rem, "line_objs": l_objs, "line_status": l_st,
        })

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_process_one_page, tasks, chunksize=4):
            results.append(res)

    # Preserve exact manifest structure (records + physical_pages) + folds.json + protocol.json
    new_mf = dict(src_mf)
    new_mf["name"] = out_dir.name
    new_mf["records"] = [res["rec"] for res in results]
    (out_dir / "manifest.json").write_text(json.dumps(new_mf, indent=2, ensure_ascii=False), encoding="utf-8")

    # Update protocol name if present
    for fn in ("folds.json", "protocol.json"):
        src_f = src_dir / fn
        if src_f.exists():
            txt = src_f.read_text(encoding="utf-8")
            if fn == "protocol.json":
                pr = json.loads(txt)
                pr["name"] = out_dir.name
                (out_dir / fn).write_text(json.dumps(pr, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                (out_dir / fn).write_text(txt, encoding="utf-8")

    ver = _verify_dataset(out_dir, name)
    n_txt = sum(1 for x in results if x["text_edited"])
    tot_rem_n = sum(x["removed_n"] for x in results)
    tot_rem_L = sum(x["removed_L"] for x in results)
    n_lg = sum(1 for x in results if x["line_grouped"])
    med_lm = float(np.median([x["line_match_frac"] for x in results if x["line_grouped"]])) if n_lg else 0.0

    zip_info = None
    if do_zip:
        nf, mb = _pack_zip(out_dir, zip_path)
        zip_info = {"path": str(zip_path), "n_files": nf, "size_mb": mb}

    elapsed = round(time.time() - t0, 1)
    print(f"\n=== BUILT {out_dir.name} ({elapsed}s) ===")
    print(f"  Verify: pages={ver['pages']}, mismatches={ver['mismatches']}, folds_warn={ver['folds_warnings']}")
    print(f"  Pos strokes: {ver['tot_pos_n']:,} ({ver['tot_pos_L']:,.1f}pt) | oinst groups: {ver['tot_groups']:,} (sing={ver['tot_singletons']:,})")
    print(f"  Pass-2 text cleaned: {n_txt} pages, -{tot_rem_n:,} shapes (-{tot_rem_L:,.1f}pt)")
    print(f"  Web `Line` human-grouped: {n_lg} pages (median stroke-to-Line match = {med_lm:.4f})")
    if zip_info:
        print(f"  ZIP: {zip_info['path']} ({zip_info['n_files']} files, {zip_info['size_mb']} MB, testzip=None)")
    return {"verify": ver, "text_pages": n_txt, "removed_n": tot_rem_n, "removed_L": round(tot_rem_L, 2),
            "line_grouped_pages": n_lg, "line_match_median": round(med_lm, 4), "zip": zip_info, "per_page": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    lb = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    lb_map = {(pdf["name"], int(pg["page"])): pg for pdf in lb["pdfs"] for pg in pdf["pages"]}
    p2_rem = json.loads(PASS2_REMOVED_JSON.read_text(encoding="utf-8"))

    res_main = _build_one("plumbing_v10_verified", SRC_MAIN, OUT_MAIN, ZIP_MAIN, lb_map, p2_rem, args.workers, not args.no_zip)
    res_test = _build_one("plumbing_v10_test_okr_qc", SRC_TEST, OUT_TEST, ZIP_TEST, lb_map, p2_rem, args.workers, not args.no_zip)

    # Cross-dataset zero-leakage check (Train <-> Val and Main <-> Test)
    mf_m = json.loads((OUT_MAIN / "manifest.json").read_text(encoding="utf-8"))
    mf_t = json.loads((OUT_TEST / "manifest.json").read_text(encoding="utf-8"))
    tr_sha = {r["document_sha256"] for r in mf_m["records"] if r["split"] == "train" and r.get("document_sha256")}
    va_sha = {r["document_sha256"] for r in mf_m["records"] if r["split"] == "val" and r.get("document_sha256")}
    te_sha = {r["document_sha256"] for r in mf_t["records"] if r.get("document_sha256")}
    assert len(tr_sha & va_sha) == 0, f"Train<->Val SHA leak: {tr_sha & va_sha}"
    assert len(tr_sha & te_sha) == 0, f"Train<->Test SHA leak: {tr_sha & te_sha}"
    assert len(va_sha & te_sha) == 0, f"Val<->Test SHA leak: {va_sha & te_sha}"
    assert not any("okr" in r["stem"].lower() or "_qc_" in r["stem"].lower() for r in mf_m["records"]), "OKR/QC leak in Main!"
    print("\n=== CROSS-DATASET LEAKAGE CHECK: 0 Train<->Val, 0 Train<->Test, 0 Val<->Test, 0 OKR/QC in Main ===")

    # Live openstroke.data.load_page sanity check on 6 diverse pages!
    import tempfile
    from openstroke.data import load_page
    sample_checks = [
        (OUT_MAIN, "ds_c04_01_6d65edd1_p0014"),       # Web Line grouped Train
        (OUT_MAIN, "ds_c04_05_0bf4b59f_p0005"),       # Pass-2 text cleaned + Web Line grouped Train
        (OUT_MAIN, "lan_jd_c48a75d3_p030"),           # Pass-2 surgical KI cleaned Train
        (OUT_MAIN, "ds_bs_251_300_fb353f97_p0001"),   # Pass-2 R-leg cleaned Val
        (OUT_MAIN, "neg_hvac_e13_doc000201_p0001_gt127"),  # Pure HVAC neg Val
        (OUT_TEST, "ds_okr2711_fc031268_p0005"),      # Pass-2 + Web Line grouped Test
    ]
    with tempfile.TemporaryDirectory() as td:
        for ddir, s in sample_checks:
            pg = load_page(ddir, s, "plumbing", Path(td), no_layers=True)
            assert pg is not None and len(pg.label) > 0
            pos_n = int((pg.label > 0).sum())
            grps = int(pg.oinst[pg.label > 0].max()) + 1 if (pg.oinst is not None and pos_n > 0 and (pg.oinst[pg.label > 0] >= 0).any()) else 0
            print(f"  [load_page OK] {ddir.name}/{s}: N={len(pg.label):,}, pos={pos_n:,}, grps={grps}")

    # Write changelog + copy folds.json to history dir
    shutil.copy2(OUT_MAIN / "folds.json", HERE / "folds.json")
    if (OUT_MAIN / "protocol.json").exists():
        shutil.copy2(OUT_MAIN / "protocol.json", HERE / "protocol.json")
    changelog = {
        "main": {k: v for k, v in res_main.items() if k != "per_page"},
        "test": {k: v for k, v in res_test.items() if k != "per_page"},
        "edited_pages_main": [
            {k: v for k, v in x.items() if k != "rec"}
            for x in res_main["per_page"] if x["text_edited"] or x["line_grouped"]
        ],
        "edited_pages_test": [
            {k: v for k, v in x.items() if k != "rec"}
            for x in res_test["per_page"] if x["text_edited"] or x["line_grouped"]
        ],
    }
    (HERE / "changelog_v10_verified.json").write_text(json.dumps(changelog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved changelog to {HERE / 'changelog_v10_verified.json'}")


if __name__ == "__main__":
    main()
