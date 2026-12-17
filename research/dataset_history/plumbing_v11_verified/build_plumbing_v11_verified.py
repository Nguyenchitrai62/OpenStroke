"""Build `datasets/plumbing_v11_verified` (653p: 572 Train + 81 Val) +
`datasets/plumbing_v11_test_okr_qc` (73p: 18 OKR + 55 QC) + standalone ZIPs.

Starts from frozen `datasets/plumbing_v9_notext` & `datasets/plumbing_v9_test_okr_qc` + `viewer_plumbing38_20261215`
and applies ALL verified v10+v11 upgrades to guarantee 100% Train / Val / Test consistency (F357 + F358):
  1. **Zero Vector Text (`y = 0` on 100% of vector text):**
     - Applies 100%-visually-verified Pass-2 + Pass-2b (`57` pages, `1,492` shapes; combined with Pass 1: `31,923` shapes).
  2. **Zero Invisible White Wipeout Strokes (`RGB >= 0.95`):**
     - Strips `191` invisible white strokes across `7` pages (incl. `180` on `5` `val:parkcity_hn` pages -> fixes
       `doc000261_p0001` from `81` fake white-dot objects to `3` real pipe networks!).
  3. **Clean Human Web `Line` Gate + Component-Aware Dot Absorption:**
     - Only uses Web `Line` grouping when `status in ("completed", "submitted")` AND NOT a broken 1-edge-per-segment
       page (`not (len(objs) >= 15 and frac_1edge >= 0.50)`). Rejects `in_progress` (`29p`) & `1-edge-heavy` (`22p`)
       cleanly to `f346_bridged`.
     - Disables angle check for short dots (`L <= 6.0 pt`, `dot_tol = 2.6 pt`) so `— · —` dots snap straight onto
       their parent `Line` object.
     - Groups remaining unmatched strokes with `stroke_networks` + `bridge_f346_same_color_branches` FIRST, then
       absorbs ONLY tiny unmatched components (`tot_L <= 25 pt` or `<= 2 strokes & tot_L <= 35 pt`) touching/on-line
       (`<= 2.5 pt`, or `<= 4.5 pt` for `<= 5 pt` dots) with compatible `ext_lc` & `dRGB <= 0.12` — eliminating the
       `+1,899` fake fallback dot groups without fragmenting uncovered multi-stroke pipe runs!
  4. **Unified `f346_bridged` Same-Color Direct-Touch Branch Merging:**
     - Bridges directly-touching same-color (`dRGB <= 0.08`, same `ext_lc`) branches across `type_code` (`tc=0` stub
       hitting `tc=2` black ribbon on `whitex_factory`: `50 -> 2`, `sing 45 -> 0`) and `width` (thin branch hitting
       thick main of same color) while strictly keeping parallel side-by-side pipes separate!
  5. **Balanced, Zero-Leakage Val Split (`Train 42% web_line` ≈ `Val 39% web_line`):**
     - Swaps `ds38_ctn_dev400_bosung_051-100` (`11p`, `0` web_line, `maxOv=0.741`) -> Train and moves
       `ds38_ctn_dev_201-250_layered` (`33p`: `28` clean `web_line` + `5` `f346`, `0` neg, `0` SHA overlap,
       `maxOv=0.475` vs ALL Train & Test!) -> Val alongside `ds38_ctn_dev400_bosung_251-300` (`8p` `f346`, `maxOv=0.370`).

Usage:
    py -3.12 research/dataset_history/plumbing_v11_verified/build_plumbing_v11_verified.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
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
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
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

OUT_MAIN = ROOT / "datasets" / "plumbing_v11_verified"
OUT_TEST = ROOT / "datasets" / "plumbing_v11_test_okr_qc"
ZIP_MAIN = ROOT / "datasets" / "openstroke_plumbing_v11_verified_data.zip"
ZIP_TEST = ROOT / "datasets" / "openstroke_plumbing_v11_test_okr_qc_data.zip"

PASS2_REMOVED_JSON = HERE / "pass2_removed_indices.json"

# Zero-leakage balanced Val viewer swap:
#   Move ds38_ctn_dev400_bosung_051-100 (11p, 0 web_line, maxOv=0.741) -> train
#   Move ds38_ctn_dev_201-250_layered (33p, 28 clean web_line + 5 f346, maxOv=0.475) -> val
MOVE_TO_TRAIN_PROJECTS = {"ds38_ctn_dev400_bosung_051-100"}
MOVE_TO_VAL_PROJECTS = {"ds38_ctn_dev_201-250_layered"}


def _active_rgb(d: dict[str, np.ndarray]) -> np.ndarray:
    tc = d["type_code"]
    return np.where((tc == 2)[:, None], d["fill_rgb"], d["stroke_rgb"]).astype(np.float64)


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
    for idxs in by_g.values():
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


def _line_passes_quality_gate(status: str, objs: list[dict]) -> tuple[bool, str]:
    """Accept Web `Line` ONLY when status is completed/submitted and NOT 1-edge-per-segment fragmented."""
    if status not in ("completed", "submitted"):
        return False, f"reject_status:{status or 'none'}"
    l_only = [o for o in objs if o.get("draw_mode") in ("line", "segment")]
    if not l_only:
        return False, "reject_empty"
    eds = [len(o.get("line_edges") or [(i, i + 1) for i in range(max(0, len(o.get("points", [])) - 1))]) for o in l_only]
    n1 = sum(e == 1 for e in eds)
    if len(l_only) >= 15 and (n1 / len(l_only)) >= 0.50:
        return False, f"reject_1edge:{n1}/{len(l_only)}"
    return True, f"web_line_{status}"


def _match_strokes_to_line_v11(
    d: dict[str, np.ndarray],
    y_pos: np.ndarray,
    objs: list[dict],
    lin_tol: float = 1.8,
    rib_tol: float = 3.2,
    curve_tol: float = 2.6,
    dot_tol: float = 2.6,
) -> tuple[np.ndarray, float, int]:
    """Arc-sampled union-of-edges matcher with dot-friendly tolerance (no angle gate on L <= 6 pt)."""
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

    segs = np.asarray(d["segments"], dtype=np.float64)
    off = np.asarray(d["shape_offsets"], dtype=np.int64)
    tc = d["type_code"]
    L = np.asarray(d["length"], dtype=np.float64)

    for i in yi.tolist():
        s0, s1 = int(off[i]), int(off[i + 1])
        ss = segs[s0:s1]
        if len(ss) == 0:
            continue
        is_rib = int(tc[i]) >= 1
        is_dot = float(L[i]) <= 6.0
        sl = np.hypot(ss[:, 2] - ss[:, 0], ss[:, 3] - ss[:, 1])
        s_ang = np.arctan2(ss[:, 3] - ss[:, 1], ss[:, 2] - ss[:, 0]) % math.pi
        tol = rib_tol if is_rib else (dot_tol if is_dot else (lin_tol if len(ss) == 1 else curve_tol))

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
            chk = (not is_rib) and (not is_dot) and (lk >= 4.0) and (len(ss) <= 6 or lk >= 6.0)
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
            continue

        oid_edges: dict[int, set[int]] = defaultdict(set)
        for r_i in range(len(q_arr)):
            for c_i in range(kk):
                if dists[r_i, c_i] <= tol + 2.2:
                    e = int(s_idx[inds[r_i, c_i]])
                    oid_edges[int(l_oid[e])].add(e)
        if not oid_edges:
            continue

        w_tot = sum(q_w)
        per_pt_cov = [False] * len(q_arr)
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
                    per_pt_cov[r_i] = True
            cov = w_ok / max(w_tot, 1e-6)
            if cov > 0:
                oid_covs[oid] = (cov, d_wsum / max(w_ok, 1e-6))

        union_cov = sum(q_w[r_i] for r_i, ok in enumerate(per_pt_cov) if ok) / max(w_tot, 1e-6)
        qual = [(oid, cov, d_avg) for oid, (cov, d_avg) in oid_covs.items() if cov >= 0.65]
        if not qual and union_cov >= 0.75:
            qual = [(oid, cov, d_avg) for oid, (cov, d_avg) in oid_covs.items() if cov >= 0.30]
        if qual:
            max_cov = max(x[1] for x in qual)
            top = [x for x in qual if x[1] >= max_cov - 0.03]
            assigned[i] = min(top, key=lambda x: x[2])[0]

    m_L = float(L[y_pos & (assigned >= 0)].sum())
    tot_L = float(L[y_pos].sum())
    n_used = len(set(assigned[yi].tolist()) - {-1})
    return assigned, m_L / max(tot_L, 1e-6), n_used


def _bridge_f346_same_color_branches(
    d: dict[str, np.ndarray],
    y_pos: np.ndarray,
    oi: np.ndarray,
    ext_lc: np.ndarray | None,
) -> np.ndarray:
    """Merge directly-touching same-color (dRGB<=0.08, same ext_lc) branches across `tc` or `width` (or tiny <50pt stub)
    without ever merging side-by-side parallel pipes."""
    import shapely
    from shapely import STRtree

    pi = np.flatnonzero(y_pos)
    if len(pi) < 2:
        return oi
    segs = d["segments"].astype(np.float64)
    off = d["shape_offsets"]
    tc = d["type_code"]
    w = d["width"].astype(np.float64)
    rgb = _active_rgb(d)
    L = d["length"].astype(np.float64)

    geoms = []
    ep0 = np.empty((len(pi), 2), np.float64)
    ep1 = np.empty((len(pi), 2), np.float64)
    dirs = np.empty((len(pi), 2), np.float64)
    for k, i in enumerate(pi.tolist()):
        s0, s1 = int(off[i]), int(off[i + 1])
        ss = segs[s0:s1]
        ep0[k] = ss[0, :2]
        ep1[k] = ss[-1, 2:4]
        v = ep1[k] - ep0[k]
        nv = math.hypot(v[0], v[1])
        dirs[k] = v / nv if nv > 1e-6 else (0.0, 0.0)
        pts = [tuple(ss[0, :2])] + [tuple(row[2:4]) for row in ss]
        geoms.append(shapely.LineString(pts) if len(pts) >= 2 else shapely.Point(pts[0]))

    tree = STRtree(geoms)
    u_g = np.unique(oi[pi])
    g2i = {int(g): idx for idx, g in enumerate(u_g)}
    ng = len(u_g)
    gL = np.zeros(ng, np.float64)
    for i in pi.tolist():
        gL[g2i[int(oi[i])]] += float(L[i])

    buf = [g.buffer(2.2) for g in geoms]
    ia, ib = tree.query(buf, predicate="intersects")
    merges = []
    for a, b in zip(ia.tolist(), ib.tolist()):
        if a >= b:
            continue
        sa, sb = int(pi[a]), int(pi[b])
        ga, gb = int(oi[sa]), int(oi[sb])
        if ga == gb:
            continue
        if ext_lc is not None and int(ext_lc[sa]) > 0 and int(ext_lc[sb]) > 0 and int(ext_lc[sa]) != int(ext_lc[sb]):
            continue
        if not (np.isfinite(rgb[sa]).all() and np.isfinite(rgb[sb]).all()):
            continue
        if float(np.abs(rgb[sa] - rgb[sb]).max()) > 0.08:
            continue
        diff_tc = int(tc[sa]) != int(tc[sb])
        diff_w = abs(float(w[sa]) - float(w[sb])) > 0.12
        min_gL = min(gL[g2i[ga]], gL[g2i[gb]])
        if not (diff_tc or diff_w or min_gL < 50.0):
            continue
        pa0, pa1 = shapely.Point(ep0[a]), shapely.Point(ep1[a])
        pb0, pb1 = shapely.Point(ep0[b]), shapely.Point(ep1[b])
        da = min(geoms[b].distance(pa0), geoms[b].distance(pa1))
        db = min(geoms[a].distance(pb0), geoms[a].distance(pb1))
        d_touch = min(da, db)
        tol = 2.2 if (int(tc[sa]) == 2 or int(tc[sb]) == 2) else 1.2
        if d_touch > tol:
            continue
        if not diff_tc:
            dot = abs(float(dirs[a, 0] * dirs[b, 0] + dirs[a, 1] * dirs[b, 1]))
            da_max = max(geoms[b].distance(pa0), geoms[b].distance(pa1))
            db_max = max(geoms[a].distance(pb0), geoms[a].distance(pb1))
            if dot > 0.85 and min(da_max, db_max) <= 2.5 and d_touch > 0.5:
                continue
        merges.append((g2i[ga], g2i[gb]))

    if not merges:
        return oi
    r_m = [x[0] for x in merges]
    c_m = [x[1] for x in merges]
    _, labels = connected_components(coo_matrix((np.ones(len(merges)), (r_m, c_m)), shape=(ng, ng)), directed=False)
    oi_new = oi.copy()
    for i in pi.tolist():
        oi_new[i] = int(labels[g2i[int(oi[i])]])
    return oi_new


def _absorb_tiny_unmatched_components(
    d: dict[str, np.ndarray],
    m_mask: np.ndarray,
    u_mask: np.ndarray,
    oi_comb: np.ndarray,
    sub_oi: np.ndarray,
    ext_lc: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Absorb ONLY tiny unmatched fallback components (dots/bevels tot_L<=25pt or <=2 strokes & tot_L<=35pt)
    lying right on/touching a matched Line object (<=2.5pt, or <=4.5pt for <=5pt dots) without stealing pieces
    from uncovered multi-stroke pipe runs!"""
    m_idx = np.flatnonzero(m_mask)
    u_idx = np.flatnonzero(u_mask)
    if not len(m_idx) or not len(u_idx):
        return oi_comb, 0

    segs = d["segments"].astype(np.float64)
    off = d["shape_offsets"]
    L = d["length"].astype(np.float64)
    rgb = _active_rgb(d)

    m_ep0 = segs[off[m_idx], :2]
    m_ep1 = segs[off[m_idx + 1] - 1, 2:4]
    m_mid = 0.5 * (m_ep0 + m_ep1)
    m_pts = np.vstack([m_ep0, m_ep1, m_mid])
    m_owner = np.concatenate([m_idx, m_idx, m_idx])
    mtree = cKDTree(m_pts)

    by_comp: dict[int, list[int]] = defaultdict(list)
    for i in u_idx.tolist():
        by_comp[int(sub_oi[i])].append(i)

    absorbed = 0
    for idxs in by_comp.values():
        arr = np.asarray(idxs, dtype=np.int64)
        tot_L = float(L[arr].sum())
        if not (tot_L <= 25.0 or (len(arr) <= 2 and tot_L <= 35.0)):
            continue
        rad = 4.5 if tot_L <= 5.0 else 2.5
        ep0 = segs[off[arr], :2]
        ep1 = segs[off[arr + 1] - 1, 2:4]
        mid = 0.5 * (ep0 + ep1)
        q = np.vstack([ep0, ep1, mid])
        dd, ii = mtree.query(q, k=1)
        best_pos = int(np.argmin(dd))
        if float(dd[best_pos]) > rad:
            continue
        nb = int(m_owner[ii[best_pos]])
        rep = int(arr[best_pos % len(arr)])
        if ext_lc is not None and int(ext_lc[rep]) > 0 and int(ext_lc[nb]) > 0 and int(ext_lc[rep]) != int(ext_lc[nb]):
            continue
        if np.isfinite(rgb[rep]).all() and np.isfinite(rgb[nb]).all():
            if float(np.abs(rgb[rep] - rgb[nb]).max()) > 0.12:
                continue
        oi_comb[arr] = oi_comb[nb]
        absorbed += len(arr)
    return oi_comb, absorbed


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
    rem_idx = task["rem_idx"]          # Pass-2+2b text shape indices
    line_objs = task["line_objs"]      # Raw Web `Line` objects or None
    line_status = task["line_status"]  # str or ""

    src_npz = src_dir / f"{stem}.npz"
    src_gt = src_dir / "gt" / f"{stem}.json"
    dst_npz = out_dir / f"{stem}.npz"
    dst_gt = out_dir / "gt" / f"{stem}.json"

    with np.load(src_npz, allow_pickle=True) as z:
        save_dict = {k: z[k] for k in z.files}

    y_old = save_dict["label"].astype(np.int64).copy()
    oi_old = save_dict["oinst"].astype(np.int64).copy()
    L = np.asarray(save_dict["length"], dtype=np.float64)
    tc = save_dict["type_code"]
    old_n = int((y_old > 0).sum())
    old_L = float(L[y_old > 0].sum())
    old_g = int(len(np.unique(oi_old[y_old > 0]))) if old_n else 0

    # 1. Remove Pass-2+2b vector text + invisible white wipeout strokes (RGB >= 0.95)
    y_new = y_old.copy()
    removed_text_n = 0
    removed_text_L = 0.0
    if rem_idx:
        rem_arr = np.asarray(rem_idx, dtype=np.int64)
        assert np.all(y_old[rem_arr] > 0), f"{stem}: rem_idx contains non-positive shape!"
        removed_text_n = len(rem_arr)
        removed_text_L = float(L[rem_arr].sum())
        y_new[rem_arr] = 0

    rgb = _active_rgb(save_dict)
    white_m = (y_new > 0) & np.isfinite(rgb).all(axis=1) & (rgb.min(axis=1) >= 0.95)
    removed_white_n = int(white_m.sum())
    removed_white_L = float(L[white_m].sum()) if removed_white_n else 0.0
    if removed_white_n:
        y_new[white_m] = 0

    label_changed = (removed_text_n > 0) or (removed_white_n > 0)
    pos_m = y_new > 0

    # Pure negative page fast-path
    if not pos_m.any():
        if not label_changed:
            shutil.copy2(src_npz, dst_npz)
            shutil.copy2(src_gt, dst_gt)
        else:
            save_dict["label"] = np.zeros(len(y_new), dtype=np.uint8)
            save_dict["fcls"] = np.zeros(len(y_new), dtype=np.int8)
            save_dict["oinst"] = np.full(len(y_new), -1, dtype=np.int32)
            save_dict["ocls"] = np.zeros(len(y_new), dtype=np.int8)
            save_dict["octr"] = np.zeros((len(y_new), 2), dtype=np.float32)
            np.savez_compressed(dst_npz, **save_dict)
            shutil.copy2(src_gt, dst_gt)
        rec["oinst_source"] = "negative"
        return {
            "rec": rec, "stem": stem, "label_changed": label_changed, "line_grouped": False,
            "removed_text_n": removed_text_n, "removed_text_L": round(removed_text_L, 2),
            "removed_white_n": removed_white_n, "removed_white_L": round(removed_white_L, 2),
            "line_gate": "neg", "line_match_frac": 0.0, "absorbed_dots": 0,
            "old_n": old_n, "new_n": 0, "old_L": round(old_L, 2), "new_L": 0.0,
            "old_g": old_g, "new_g": 0,
        }

    # 2. Load original line_cls (line1..line10) from viewer extracted npz if available
    ext_lc = None
    ext_npz = EXT_DIR / f"{stem}.npz"
    if stem.startswith("ds_") and ext_npz.exists():
        with np.load(ext_npz, allow_pickle=True) as ez:
            if "line_cls" in ez.files and len(ez["line_cls"]) == len(y_new):
                ext_lc = ez["line_cls"].astype(np.int64)

    # 3. Build unified `oinst`
    seg = np.asarray(save_dict["segments"], dtype=np.float64)
    off = np.asarray(save_dict["shape_offsets"], dtype=np.int64)
    own = np.repeat(np.arange(len(y_new), dtype=np.int64), np.diff(off))
    attrs = {k: save_dict[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in save_dict}

    ok_line, gate_reason = _line_passes_quality_gate(line_status, line_objs or [])
    used_line = False
    line_match_frac = 0.0
    absorbed_dots = 0

    oi_comb = np.full(len(y_new), -1, dtype=np.int64)
    if ok_line:
        asgn, line_match_frac, n_used = _match_strokes_to_line_v11(save_dict, pos_m, line_objs)
        if n_used > 0 and line_match_frac >= 0.70:
            used_line = True
            m_mask = pos_m & (asgn >= 0)
            oi_comb[m_mask] = asgn[m_mask].astype(np.int64)
            next_gid = int(oi_comb[m_mask].max()) + 1
            u_mask = pos_m & (asgn < 0)
            if u_mask.any():
                if ext_lc is not None:
                    fallback_cls = np.where(ext_lc > 0, ext_lc, int(ext_lc.max()) + 1)
                    keep_cls = np.where(u_mask, fallback_cls, 0).astype(np.int64)
                    use_direct = True
                else:
                    keep_cls = u_mask.astype(np.int64)
                    use_direct = False
                sub_oi = stroke_networks(seg, own, keep_cls, attrs=attrs, same_cls_direct_touch=use_direct).astype(np.int64)
                sub_oi = _bridge_f346_same_color_branches(save_dict, u_mask, sub_oi, ext_lc).astype(np.int64)
                # Assign disjoint fallback IDs first, then absorb ONLY tiny unmatched components (dots/bevels)!
                oi_comb[u_mask] = sub_oi[u_mask] + next_gid
                oi_comb, absorbed_dots = _absorb_tiny_unmatched_components(
                    save_dict, m_mask, u_mask, oi_comb, sub_oi, ext_lc
                )
        else:
            gate_reason = f"reject_low_match:{line_match_frac:.2f}"

    if not used_line:
        if ext_lc is not None:
            fallback_cls = np.where(ext_lc > 0, ext_lc, int(ext_lc.max()) + 1)
            keep_cls = np.where(pos_m, fallback_cls, 0).astype(np.int64)
            use_direct = True
        else:
            keep_cls = pos_m.astype(np.int64)
            use_direct = False
        sub_oi = stroke_networks(seg, own, keep_cls, attrs=attrs, same_cls_direct_touch=use_direct).astype(np.int64)
        sub_oi = _bridge_f346_same_color_branches(save_dict, pos_m, sub_oi, ext_lc).astype(np.int64)
        oi_comb[pos_m] = sub_oi[pos_m]

    oi_new = _compact_oinst(oi_comb, pos_m)
    y_u8 = pos_m.astype(np.uint8)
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

    new_n = int(pos_m.sum())
    new_L = float(L[pos_m].sum())
    bg_L = float(L[~pos_m].sum())
    tc2_L = float(L[pos_m & (tc == 2)].sum()) if new_n else 0.0
    vals, cnts = np.unique(oi_new[pos_m], return_counts=True)
    new_g = int(len(vals))
    new_sing = int((cnts == 1).sum())

    if label_changed:
        base_gt = json.loads(src_gt.read_text(encoding="utf-8"))
        segs_p = page_segments_of(save_dict)
        dec_gt = decode_lines(segs_p, pos_m.astype(np.float64), 0.5, mode="plumbing", type_code=tc)
        gt_lines = [
            {"shape_name": "Line", "vertices": ln["vertices"], "length": ln["length"], "members": ln["members"]}
            for ln in dec_gt["lines"]
        ]
        gt_fittings = dec_gt["fittings"]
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
    rec["oinst_source"] = f"web_line_{line_status}_v11" if used_line else "f346_bridged_v11"
    if used_line:
        rec["web_line_match_frac"] = round(line_match_frac, 4)
    if removed_text_n:
        rec["v11_pass2_text_removed"] = removed_text_n
    if removed_white_n:
        rec["v11_white_removed"] = removed_white_n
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
        "rec": rec, "stem": stem, "label_changed": label_changed, "line_grouped": used_line,
        "removed_text_n": removed_text_n, "removed_text_L": round(removed_text_L, 2),
        "removed_white_n": removed_white_n, "removed_white_L": round(removed_white_L, 2),
        "line_gate": gate_reason, "line_match_frac": round(line_match_frac, 4),
        "absorbed_dots": absorbed_dots,
        "old_n": old_n, "new_n": new_n, "old_L": round(old_L, 2), "new_L": round(new_L, 2),
        "old_g": old_g, "new_g": new_g,
    }


def _verify_dataset(out_dir: Path, is_main: bool) -> tuple[int, int]:
    mf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    mismatches = 0
    for r in mf["records"]:
        s = r["stem"]
        with np.load(out_dir / f"{s}.npz", allow_pickle=True) as z:
            y = z["label"] > 0
            fcls = z["fcls"] > 0
            oi = z["oinst"]
            L = z["length"].astype(np.float64)
            tc = z["type_code"]
            rgb = np.where((tc == 2)[:, None], z["fill_rgb"], z["stroke_rgb"]).astype(np.float64)
        gt = json.loads((out_dir / "gt" / f"{s}.json").read_text(encoding="utf-8"))
        n_pos = int(y.sum())
        pos_L = float(L[y].sum())
        has_white = bool(y.any() and (np.isfinite(rgb[y]).all(axis=1) & (rgb[y].min(axis=1) >= 0.95)).any())
        if (
            not np.array_equal(y, fcls)
            or n_pos != int(gt.get("n_pos", -1))
            or abs(pos_L - float(gt.get("true_length_pt", -1.0))) > 0.25
            or n_pos != int(r["stats"]["n_pos"])
            or (y.any() and not np.all(oi[y] >= 0))
            or ((~y).any() and not np.all(oi[~y] == -1))
            or has_white
        ):
            mismatches += 1
            print(f"  [MISMATCH] {s}: npz={n_pos}/{pos_L:.2f}, gt={gt.get('n_pos')}/{gt.get('true_length_pt')}, white={has_white}")
    warns = 0
    if is_main:
        folds_obj = json.loads((out_dir / "folds.json").read_text(encoding="utf-8"))
        resolved, warn_list = resolve_folds(mf, folds_obj)
        warns = len(warn_list)
        if warn_list:
            print("  [FOLDS WARN]", warn_list[:5])
        assert len(resolved) == len(mf["records"]), f"folds.resolve returned {len(resolved)} != {len(mf['records'])}"
        split_by_s = {r["stem"]: r["split"] for r in mf["records"]}
        for st, fld, _ in resolved:
            exp = "val" if fld == 0 else "train"
            assert split_by_s[st] == exp, f"Split mismatch on {st}: manifest={split_by_s[st]} vs folds={exp}"
    return mismatches, warns


def _zip_dataset(src_dir: Path, zip_path: Path) -> tuple[int, float]:
    if zip_path.exists():
        zip_path.unlink()
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in files:
            zf.write(p, arcname=f"{src_dir.name}/{p.relative_to(src_dir).as_posix()}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip member: {bad}"
        cnt = len(zf.namelist())
    return cnt, zip_path.stat().st_size / (1024 * 1024)


def _update_split_and_cohorts(mf: dict, folds_raw: dict) -> tuple[dict, dict]:
    """Apply balanced zero-leakage Val viewer swap and update folds.json + protocol.report_cohorts cleanly."""
    moved_tr, moved_va = [], []
    for r in mf["records"]:
        proj = r.get("project", "")
        if proj in MOVE_TO_TRAIN_PROJECTS and r["split"] == "val":
            r["split"] = "train"
            moved_tr.append(r["stem"])
        elif proj in MOVE_TO_VAL_PROJECTS and r["split"] == "train":
            r["split"] = "val"
            moved_va.append(r["stem"])
    print(f"  Split swap: {len(moved_tr)} pages ({sorted(MOVE_TO_TRAIN_PROJECTS)}) -> train | "
          f"{len(moved_va)} pages ({sorted(MOVE_TO_VAL_PROJECTS)}) -> val")

    val_set = {r["stem"] for r in mf["records"] if r["split"] == "val"}
    tr_n = sum(1 for r in mf["records"] if r["split"] == "train")
    tr_pos = sum(1 for r in mf["records"] if r["split"] == "train" and r["kind"] == "pos")
    tr_neg = tr_n - tr_pos
    va_n = len(val_set)
    va_pos = sum(1 for r in mf["records"] if r["split"] == "val" and r["kind"] == "pos")
    va_neg = va_n - va_pos

    # Rebuild folds.json (`groups` list where fold == -1 is train, fold == 0 is val)
    folds_new = json.loads(json.dumps(folds_raw))
    folds_new["note"] = (
        f"Clean zero-OKR/QC, zero-text, zero-white, unified Web-Line+f346 split for plumbing_v11_verified. "
        f"Train={tr_n} ({tr_pos} pos / {tr_neg} neg) | Val={va_n} ({va_pos} pos / {va_neg} neg, includes 28 clean web_line + 13 f346 val_viewer). "
        f"73 OKR+QC pages isolated in datasets/plumbing_v11_test_okr_qc."
    )
    flipped_tr = flipped_va = 0
    for g in folds_new.get("groups", []):
        grp = g.get("group", "")
        if grp in MOVE_TO_TRAIN_PROJECTS and g.get("fold") == 0:
            g["fold"] = -1
            flipped_tr += 1
        elif grp in MOVE_TO_VAL_PROJECTS and g.get("fold") == -1:
            g["fold"] = 0
            flipped_va += 1
    assert flipped_tr == len(MOVE_TO_TRAIN_PROJECTS), f"Expected {len(MOVE_TO_TRAIN_PROJECTS)} groups -> train, got {flipped_tr}"
    assert flipped_va == len(MOVE_TO_VAL_PROJECTS), f"Expected {len(MOVE_TO_VAL_PROJECTS)} groups -> val, got {flipped_va}"

    # Update protocol.report_cohorts so val_viewer reflects the new val_viewer stems cleanly!
    proto = mf.get("protocol", {})
    proto["name"] = "plumbing_v11_verified"
    rcohorts = proto.get("report_cohorts", {})
    val_viewer_stems = sorted(
        r["stem"] for r in mf["records"]
        if r["split"] == "val" and r["kind"] == "pos" and str(r.get("project", "")).startswith("ds38_")
    )
    rcohorts["val_viewer"] = val_viewer_stems
    for cname, c_stems in rcohorts.items():
        if isinstance(c_stems, list) and cname.startswith("val_"):
            bad = [s for s in c_stems if s not in val_set]
            assert not bad, f"report_cohort {cname} has non-val stems: {bad[:5]}"
    # Verify train_diag_stems are still in train!
    for tds in proto.get("train_diag_stems", []):
        assert tds not in val_set, f"train_diag_stem {tds} leaked into val!"
    proto["report_cohorts"] = rcohorts
    mf["protocol"] = proto
    return mf, folds_new


def _build_one(
    name: str,
    src_dir: Path,
    out_dir: Path,
    zip_path: Path,
    lb_map: dict,
    p2_rem: dict,
    workers: int,
    do_zip: bool,
    is_main: bool,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n=== BUILDING {name} ({src_dir.name} -> {out_dir.name}) ===")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "gt").mkdir(parents=True, exist_ok=True)

    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    folds_raw = json.loads((src_dir / "folds.json").read_text(encoding="utf-8")) if (src_dir / "folds.json").exists() else None
    if is_main and folds_raw is not None:
        mf, folds_new = _update_split_and_cohorts(mf, folds_raw)
    else:
        folds_new = folds_raw

    tasks = []
    for r in mf["records"]:
        s = r["stem"]
        rem = p2_rem.get(s, [])
        l_objs, l_st = None, ""
        if s.startswith("ds_"):
            pg = lb_map.get((r.get("filename", ""), int(r.get("page_number", -1))))
            if pg:
                lsec = pg.get("labels", {}).get("Line", {})
                l_objs = lsec.get("objects", [])
                l_st = lsec.get("status", "")
        tasks.append({
            "stem": s, "rec": r, "src_dir": str(src_dir), "out_dir": str(out_dir),
            "rem_idx": rem, "line_objs": l_objs, "line_status": l_st,
        })

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(_process_one_page, tasks, chunksize=4), 1):
            results.append(res)
            if idx % 100 == 0 or idx == len(tasks):
                print(f"  [{idx}/{len(tasks)}] elapsed {time.perf_counter() - t0:.1f}s")

    new_recs = [x["rec"] for x in results]
    mf["dataset"] = name
    mf["name"] = name
    mf["base_dataset"] = src_dir.name
    mf["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    mf["oinst_schema"] = "v11_verified: clean completed/submitted Web Line (dot-absorbed) + unified same-color bridged stroke_networks; 0 vector text; 0 white wipeouts"
    mf["records"] = new_recs
    if "physical_pages" in mf:
        rec_by_s = {r["stem"]: r for r in new_recs}
        for pp in mf["physical_pages"]:
            s = pp.get("stem")
            if s in rec_by_s:
                pp["split"] = rec_by_s[s]["split"]
                pp["n_pos"] = rec_by_s[s]["stats"]["n_pos"]
                pp["true_length_pt"] = rec_by_s[s]["stats"]["true_length_pt"]
                pp["n_obj_groups"] = rec_by_s[s]["n_obj_groups"]
    mf["counts"] = {
        "pages": len(new_recs),
        "train": sum(1 for r in new_recs if r["split"] == "train"),
        "val": sum(1 for r in new_recs if r["split"] == "val"),
        "test": sum(1 for r in new_recs if r["split"] == "test"),
        "pos_pages": sum(1 for r in new_recs if r["kind"] == "pos"),
        "neg_pages": sum(1 for r in new_recs if r["kind"] != "pos"),
        "web_line_pages": sum(1 for x in results if x["line_grouped"]),
        "pass2_text_pages": sum(1 for x in results if x["removed_text_n"] > 0),
        "white_cleaned_pages": sum(1 for x in results if x["removed_white_n"] > 0),
    }
    (out_dir / "manifest.json").write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
    if folds_new is not None:
        (out_dir / "folds.json").write_text(json.dumps(folds_new, indent=2, ensure_ascii=False), encoding="utf-8")

    mismatches, warns = _verify_dataset(out_dir, is_main=is_main)
    assert mismatches == 0, f"{name}: {mismatches} mismatches!"
    assert warns == 0, f"{name}: {warns} folds warnings!"

    zip_files, zip_mb = (0, 0.0)
    if do_zip:
        print(f"  Zipping {out_dir.name} -> {zip_path.name} ...")
        zip_files, zip_mb = _zip_dataset(out_dir, zip_path)

    gate_counts = Counter(x["line_gate"] for x in results)
    wl_fracs = [x["line_match_frac"] for x in results if x["line_grouped"]]
    summary = {
        "dataset": name,
        "pages": len(new_recs),
        "train": mf["counts"]["train"],
        "val": mf["counts"]["val"],
        "test": mf["counts"]["test"],
        "pos_sh_v9": sum(x["old_n"] for x in results),
        "pos_sh_v11": sum(x["new_n"] for x in results),
        "pos_L_v9_pt": round(sum(x["old_L"] for x in results), 1),
        "pos_L_v11_pt": round(sum(x["new_L"] for x in results), 1),
        "pass2_text_pages": sum(1 for x in results if x["removed_text_n"] > 0),
        "pass2_text_removed_sh": sum(x["removed_text_n"] for x in results),
        "pass2_text_removed_pt": round(sum(x["removed_text_L"] for x in results), 1),
        "white_cleaned_pages": sum(1 for x in results if x["removed_white_n"] > 0),
        "white_removed_sh": sum(x["removed_white_n"] for x in results),
        "white_removed_pt": round(sum(x["removed_white_L"] for x in results), 1),
        "web_line_pages": sum(1 for x in results if x["line_grouped"]),
        "web_line_train": sum(1 for x in results if x["line_grouped"] and x["rec"]["split"] == "train"),
        "web_line_val": sum(1 for x in results if x["line_grouped"] and x["rec"]["split"] == "val"),
        "web_line_test": sum(1 for x in results if x["line_grouped"] and x["rec"]["split"] == "test"),
        "web_line_median_match_frac": round(float(np.median(wl_fracs)), 4) if wl_fracs else None,
        "absorbed_dot_strokes": sum(x["absorbed_dots"] for x in results),
        "grps_v9": sum(x["old_g"] for x in results),
        "grps_v11": sum(x["new_g"] for x in results),
        "mismatches": mismatches,
        "folds_warnings": warns,
        "zip_files": zip_files,
        "zip_mb": round(zip_mb, 1),
        "line_gate_summary": dict(gate_counts.most_common(12)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  DONE {name}: {json.dumps({k: v for k, v in summary.items() if k != 'line_gate_summary'}, ensure_ascii=False)}")
    return {"summary": summary, "per_page": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    lb = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    lb_map = {(pdf["name"], int(pg["page"])): pg for pdf in lb["pdfs"] for pg in pdf["pages"]}
    p2_rem = json.loads(PASS2_REMOVED_JSON.read_text(encoding="utf-8"))

    res_main = _build_one("plumbing_v11_verified", SRC_MAIN, OUT_MAIN, ZIP_MAIN, lb_map, p2_rem, args.workers, not args.no_zip, is_main=True)
    res_test = _build_one("plumbing_v11_test_okr_qc", SRC_TEST, OUT_TEST, ZIP_TEST, lb_map, p2_rem, args.workers, not args.no_zip, is_main=False)

    # Cross-dataset zero-leakage check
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

    # Live openstroke.data.load_page + report_object_labels sanity check
    from openstroke.data import load_page
    from openstroke.train import report_object_labels
    sample_checks = [
        (OUT_MAIN, "ds_c04_03_b378e516_p0005"),       # Train clean web_line + dot absorbed
        (OUT_MAIN, "ds_dev_251_300_0f5dfe8b_p0021"),   # Train rejected in_progress -> f346_bridged
        (OUT_MAIN, "ds_dev_201_250_0725907b_p0005"),   # Val web_line (new!)
        (OUT_MAIN, "doc000261_p0001_gt157"),           # Val sqlite_gt (white stripped!)
        (OUT_MAIN, "lan_whitex_factory_149929c7_p007"),# Val lan_tc2 (f346_bridged!)
        (OUT_MAIN, "neg_hvac_e13_doc000201_p0001_gt127"), # Val pure HVAC neg
        (OUT_TEST, "ds_okr2711_fc031268_p0020"),       # Test web_line submitted
    ]
    loaded = {}
    with tempfile.TemporaryDirectory() as td:
        for ddir, s in sample_checks:
            if not (ddir / f"{s}.npz").exists():
                continue
            pg = load_page(ddir, s, "plumbing", Path(td), no_layers=True)
            assert pg is not None and len(pg.label) > 0
            pos_n = int((pg.label > 0).sum())
            grps = int(pg.oinst[pg.label > 0].max()) + 1 if (pg.oinst is not None and pos_n > 0 and (pg.oinst[pg.label > 0] >= 0).any()) else 0
            print(f"  [load_page OK] {ddir.name}/{s}: N={len(pg.label):,}, pos={pos_n:,}, grps={grps}")
            loaded[s] = pg
    report_object_labels(loaded, print)

    # Save history artifacts
    shutil.copy2(OUT_MAIN / "folds.json", HERE / "folds.json")
    (HERE / "protocol.json").write_text(json.dumps(mf_m.get("protocol", {}), indent=2, ensure_ascii=False), encoding="utf-8")
    changelog = {
        "main": res_main["summary"],
        "test": res_test["summary"],
        "edited_pages_main": [
            {k: v for k, v in x.items() if k != "rec"}
            for x in res_main["per_page"] if x["label_changed"] or x["line_grouped"] or x["old_g"] != x["new_g"]
        ],
        "edited_pages_test": [
            {k: v for k, v in x.items() if k != "rec"}
            for x in res_test["per_page"] if x["label_changed"] or x["line_grouped"] or x["old_g"] != x["new_g"]
        ],
    }
    (HERE / "changelog_v11_verified.json").write_text(json.dumps(changelog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved changelog to {HERE / 'changelog_v11_verified.json'}")


if __name__ == "__main__":
    main()
