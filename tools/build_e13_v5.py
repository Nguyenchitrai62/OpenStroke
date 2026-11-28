"""Build cleanly audited & synchronized HVAC dataset `datasets/e13_v5` + True-Polygon packs
`datasets/score_pack_v5_val` (13 Val pages, exact same split as v4) and `datasets/score_pack_v5_all` (all 201 pages).

100% deterministic CAD geometry + existing human annotation / active CAD duct-layer rules
(ZERO neural classifier weights or model predictions used in generating ground-truth labels!):
  - GT25 (25 AI_Takeoff pages): preserves human SQLite polygon objects verbatim, fixes rare geometric
    impossible typos (straight rectangular Reducers -> Duct), and adds verified omitted wide trunk
    duct runs (ss >= 3.8pt, area >= 45pt^2, asp >= 2.1, CC >= 2 objects & >= 120pt^2) on positive
    duct layers (syncing stroke `label`, `oinst`, `ocls`, `octr`, and `gt/<stem>.json`).
  - VW176 (176 Viewer Labels V1 pages): atomizes coarse/unsplit Viewer boxes cleanly to closed CAD
    faces of `y`, merges mitered 2-triangle square elbow halves into `Elbow vuông` (matching GT25),
    fixes geometric class errors (R1a..R1f: inline Reducers labeled Chân rẽ, straight long Ducts
    labeled Chân rẽ, non-tapered/side-tap boxes labeled Reducer, straight Elbows -> Duct), and
    adds verified omitted wide trunk duct runs cleanly (R2).
  - Keeps `datasets/e13_v4` and `datasets/score_pack_v4_val` untouched for apples-to-apples ablation.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ != "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DB = Path(r"F:\Source_code\AI_Takeoff\BE\data\ai_takeoff.sqlite3")
NON_DUCT_TOK = (
    "GRILLE", "DIFF", "FLEX", "EQUIP", "VAV", "FCU", "AHU", "FAN",
    "DAMPER", "VCD", "TXT", "TEXT", "DIM", "RAG", "SAG", "EAG", "FAG",
    "LOUVER", "CLOUD", "REV", "AXIS", "GRID",
)

_SQL_GT: dict[str, list[dict]] | None = None


def _init_worker(sql_gt: dict[str, list[dict]]):
    global _SQL_GT
    _SQL_GT = sql_gt


def _norm_cls_idx(name: str | None) -> int | None:
    """Keep 6 canonical classes (+ Tee for face classifier training / monitoring)."""
    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import base6, class_of

    n = str(name or "")
    if n.startswith("Tee"):
        return class_of(n)
    b = base6(n)
    return merge6_any(b) if b is not None else None


def _best_cal_gt_polys(db_objs: list[dict], segs, y: np.ndarray, page_w: float, page_h: float) -> list[dict]:
    """Align SQLite GT objects cleanly to payload display frame using geometry.calibrate."""
    from openstroke.geometry import IDENTITY, calibrate, transform_points
    from openstroke.labels import segment_lines

    keep_objs = [o for o in db_objs if _norm_cls_idx(o.get("shape_name")) is not None and len(o.get("vertices") or []) >= 3]
    if not keep_objs or not y.any():
        return [{"shape_name": o["shape_name"], "vertices": o["vertices"]} for o in keep_objs]
    pos_segs = segs.seg[y[segs.owner]]
    if not len(pos_segs):
        return [{"shape_name": o["shape_name"], "vertices": o["vertices"]} for o in keep_objs]
    tr = shapely.STRtree(segment_lines(pos_segs))
    verts = [np.asarray(o["vertices"], float) for o in keep_objs]
    closed = [True] * len(verts)
    best_tr = IDENTITY
    try:
        cal = calibrate(tr, verts, closed, page_w, page_h)
        if cal and cal.get("transform"):
            best_tr = cal["transform"]
    except Exception:
        best_tr = IDENTITY
    out = []
    for o in keep_objs:
        v = np.asarray(o["vertices"], float)
        if best_tr != IDENTITY:
            v = transform_points(best_tr, v, page_w, page_h)
        out.append({"shape_name": o["shape_name"], "vertices": np.round(v, 3).tolist()})
    return out


def _apply_r1_class_rule(gn: str, f: Polygon, x: np.ndarray, col: dict[str, int], n_nb: int, is_vw: bool) -> str:
    import openstroke.hvac_faces as hf

    crn = int(round(x[col["corners"]]))
    rcrn = int(round(x[col["right_corners"]]))
    sr = float(x[col["side_ratio"]])
    sk = float(x[col["skew_deg"]])
    arc = float(x[col["arc_share"]])
    asp = float(x[col["aspect"]])
    ts = float(x[col["nb_t_side_cnt"]])
    coax = float(x[col["coaxial_ends"]])
    ovh = float(x[col["wide_end_overhang"]])
    ai = float(x[col["all_ink_in_ratio"]])
    wdiff = float(x[col["nb_width_ratio_diff"]])
    csp = int(round(x[col["cusp_cnt"]]))
    hf_v = float(x[col["hull_fill"]])

    if is_vw:
        ls_f, ss_f, _ = hf._mrr_axes(f)
        if gn == "Chân rẽ":
            if crn == 4 and 0.15 <= sr < 0.89 and sk >= 3.8 and arc < 0.15 and ts == 0 and n_nb >= 2 and coax >= 0.5 and ovh <= 1.38:
                return hf.reducer_kind(f)
            if crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.90 and arc < 0.05 and f.area >= 30.0 and ls_f >= 15.0 and (
                (asp >= 2.3 and ai < 1.2) or (ts == 0 and ai < 0.25 and asp >= 1.35 and n_nb >= 2 and wdiff < 0.18)
            ):
                return "Duct"
        elif gn in ("Concentric Reducer", "Eccentric Reducer"):
            if crn == 4 and rcrn == 4 and sk < 1.6 and sr >= 0.91 and arc < 0.05:
                if ts >= 1 or (n_nb <= 1 and asp < 2.2):
                    return "Chân rẽ"
                if asp >= 1.4:
                    return "Duct"
            if crn == 4 and ts >= 1 and ovh > 1.38 and f.area < 35.0 and sk >= 3.0:
                return "Chân rẽ"
        elif gn == "Duct":
            if crn == 4 and 0.15 <= sr < 0.86 and sk >= 3.8 and arc < 0.10 and ts == 0 and n_nb >= 2 and ovh <= 1.38:
                return hf.reducer_kind(f)
            if crn == 4 and 0.15 <= sr < 0.88 and sk >= 5.0 and arc < 0.10 and ts >= 1 and f.area < 35.0 and ovh > 1.38:
                return "Chân rẽ"
            if arc >= 0.30 and csp >= 2 and hf_v < 0.88 and 10.0 <= f.area <= 2500.0:
                return "Elbow"
        elif gn == "Elbow":
            if crn == 4 and rcrn == 4 and arc < 0.02 and asp >= 2.0:
                return "Duct"
    else:
        if gn in ("Concentric Reducer", "Eccentric Reducer") and crn == 4 and rcrn == 4 and sk < 1.0 and sr >= 0.96 and arc < 0.02 and ts == 0 and asp >= 2.0:
            return "Duct"
    return gn


def _build_one_page(args):
    st, src_npz, dst_npz, sp_gt_json, sp_npz, is_val, val_gt_json = args
    import openstroke.hvac_faces as hf
    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import ANY_REDUCER, HVAC_CLASSES, assign_objects, base6, class_of
    from openstroke.relabel import page_segments_of

    with np.load(src_npz, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    segs = page_segments_of(d)
    y = d["label"].astype(bool).copy()
    L = d["length"].astype(np.float64)
    cur = d["op_counts"][:, 1] > 0
    raw_oi = d["oinst"].astype(np.int32).copy()
    raw_oc = d["ocls"].astype(np.int8).copy()
    is_vw = st.startswith("vw_")
    col = {n: i for i, n in enumerate(hf.FEATURES)}
    stats = Counter()

    # GT map from existing e13_v4 labels (preserving Tee for 8-class face training)
    ginst = np.full(len(y), -1, dtype=np.int64)
    gmap: dict[int, int] = {}
    ok = np.flatnonzero(y & (raw_oi >= 0) & (raw_oc > 0))
    for gid in np.unique(raw_oi[ok]).tolist():
        m = ok[raw_oi[ok] == gid]
        cm = int(np.bincount(raw_oc[m], weights=L[m]).argmax())
        if 0 < cm < len(HVAC_CLASSES):
            nc = _norm_cls_idx(HVAC_CLASSES[cm])
            if nc is not None:
                ginst[m] = int(gid)
                gmap[int(gid)] = nc

    gt_json_objs: list[dict] = []

    if not is_vw:
        # --- GT25: preserve exact SQLite / score_pack_v4_val human polygons, only fix rare impossible non-taper typos + add strict R2 ---
        sql_objs = _SQL_GT.get(st, []) if _SQL_GT else []
        src_sp4_gt = Path(val_gt_json.replace("score_pack_v5_val", "score_pack_v4_val")) if (is_val and val_gt_json) else None
        if src_sp4_gt is not None and src_sp4_gt.exists():
            gt_json_objs = json.loads(src_sp4_gt.read_text(encoding="utf-8"))
        elif sql_objs:
            bb = d.get("bbox")
            pw = float(bb[:, 2].max()) if bb is not None and len(bb) else 2384.0
            ph = float(bb[:, 3].max()) if bb is not None and len(bb) else 1684.0
            gt_json_objs = _best_cal_gt_polys(sql_objs, segs, y, pw, ph)
        faces, _, _ = hf.priority_candidates(segs, y, curved=cur)
        faces, _, _ = hf._split_tangent_seams(faces, [0] * len(faces), [0] * len(faces), segs, y, cur)
        if faces and gmap:
            X = hf.face_features(faces, segs, y, cur)
            nb = hf.neighbours(faces)
            cands = [{"shape_name": "Duct", "vertices": np.asarray(shapely.simplify(f, 0.3).exterior.coords)[:-1].tolist()} for f in faces]
            _, fi_e, _ = assign_objects(segs, cands, y, by_edge=True)
            both = (fi_e >= 0) & (ginst >= 0)
            if both.any():
                mg = int(ginst.max()) + 1
                uk, ik = np.unique(fi_e[both].astype(np.int64) * mg + ginst[both].astype(np.int64), return_inverse=True)
                iv = np.bincount(ik, weights=L[both])
                pl = np.bincount(fi_e[fi_e >= 0], weights=L[fi_e >= 0], minlength=len(faces))
                gl = {int(g): float(L[ginst == g].sum()) for g in gmap}
                uf, ug = set(), set()
                for _, fi, gi in sorted(((v / max(pl[int(kv // mg)] + gl[int(kv % mg)] - v, 1e-9), int(kv // mg), int(kv % mg))
                                         for kv, v in zip(uk.tolist(), iv.tolist())), reverse=True):
                    if fi in uf or gi in ug:
                        continue
                    uf.add(fi); ug.add(gi)
                    gn = HVAC_CLASSES[gmap[gi]]
                    new_gn = _apply_r1_class_rule(gn, faces[fi], X[fi], col, len(nb[fi]), False)
                    if new_gn != gn:
                        nc_gt = _norm_cls_idx(new_gn)
                        if nc_gt is not None:
                            gmap[gi] = nc_gt
                        raw_oc[ginst == gi] = class_of(new_gn)
                        stats[f"gt_r1:{gn}->{new_gn}"] += 1
    else:
        # --- VW176: Atomize Viewer V1 labels cleanly onto closed CAD faces of `y`, merge mitered square elbows, apply R1a..R1f ---
        faces, _, _ = hf.priority_candidates(segs, y, curved=cur)
        faces, _, _ = hf._split_tangent_seams(faces, [0] * len(faces), [0] * len(faces), segs, y, cur)
        kept_polys: list[Polygon] = []
        kept_names: list[str] = []
        matched_orig_g: set[int] = set()
        if faces and gmap:
            X = hf.face_features(faces, segs, y, cur)
            nb = hf.neighbours(faces)
            cands = [{"shape_name": "Duct", "vertices": np.asarray(shapely.simplify(f, 0.3).exterior.coords)[:-1].tolist()} for f in faces]
            _, fi_e, _ = assign_objects(segs, cands, y, by_edge=True)
            for fi, f in enumerate(faces):
                ms = fi_e == fi
                if not ms.any():
                    continue
                idx_ms = np.flatnonzero(ms)
                l_ms = float(L[idx_ms].sum())
                g_sub = ginst[idx_ms] >= 0
                if float(L[idx_ms[g_sub]].sum()) < 0.60 * max(l_ms, 1e-9):
                    continue
                # Inherit majority class of overlapping Viewer objects
                cls_w = np.bincount(raw_oc[idx_ms[g_sub]], weights=L[idx_ms[g_sub]], minlength=len(HVAC_CLASSES))
                cls_w[0] = 0.0
                cm = int(np.argmax(cls_w))
                nc_vw = _norm_cls_idx(HVAC_CLASSES[cm]) if 0 < cm < len(HVAC_CLASSES) else None
                if nc_vw is None:
                    continue
                gn = HVAC_CLASSES[nc_vw]
                new_gn = _apply_r1_class_rule(gn, f, X[fi], col, len(nb[fi]), True)
                if new_gn != gn:
                    stats[f"vw_r1:{gn}->{new_gn}"] += 1
                kept_polys.append(f)
                kept_names.append(new_gn)
                for g_hit in np.unique(ginst[idx_ms[g_sub]]).tolist():
                    matched_orig_g.add(int(g_hit))

        # Preserve any original unclosed VW GT objects that didn't match a closed face
        for gid in sorted(gmap):
            if gid in matched_orig_g:
                continue
            pts = segs.seg[ginst[segs.owner] == gid].reshape(-1, 2)
            if len(pts) >= 3:
                pm = shapely.MultiPoint(pts).minimum_rotated_rectangle
                if pm.geom_type == "Polygon" and pm.area > 0:
                    kept_polys.append(pm)
                    kept_names.append(HVAC_CLASSES[gmap[gid]])
                    stats["vw_unclosed_kept"] += 1

        # Merge mitered 2-triangle square elbow halves into Elbow vuông (matching GT25)
        tmp_objs = [
            {
                "shape_name": nm,
                "vertices": np.asarray(shapely.simplify(p, 0.3).exterior.coords)[:-1].round(3).tolist(),
            }
            for p, nm in zip(kept_polys, kept_names) if p.area > 0
        ]
        n_before = len(tmp_objs)
        merged_objs = hf._merge_mitered_square_elbows(tmp_objs)
        stats["vw_mitered_merged"] += max(0, n_before - len(merged_objs))
        gt_json_objs = merged_objs

        # Re-assign clean atomic VW polygons onto strokes (oinst, ocls)
        if gt_json_objs:
            new_oc, new_oi, _ = assign_objects(segs, gt_json_objs, y, by_edge=True)
            raw_oi = np.where(y & (new_oi >= 0), new_oi + 1, -1).astype(np.int32)
            raw_oc = np.where(y & (new_oi >= 0), new_oc, 0).astype(np.int8)
            ginst = raw_oi.astype(np.int64)
            gmap = {
                i + 1: nc
                for i, o in enumerate(gt_json_objs)
                if (nc := _norm_cls_idx(o.get("shape_name"))) is not None
            }

    # --- R2: Add ONLY high-confidence omitted wide double-line CAD trunk duct networks on TRAIN (`ls>=40, ss>=7.5, area>=280, asp>=3.2`, touches old GT) ---
    lid = d["layer_id"]
    lnames = [str(x) for x in d["layer_names"]]
    pos_lays = {
        ul for ul in np.unique(lid).tolist()
        if lnames[ul].strip()
        and not any(tok in lnames[ul].upper() for tok in NON_DUCT_TOK)
        and float(L[(lid == ul) & y].sum()) >= 400.0
        and float(L[(lid == ul) & y].sum()) / max(float(L[lid == ul].sum()), 1e-6) >= 0.15
    }
    if pos_lays and not is_val:
        tc = d["type_code"]
        extra_r2 = (~y) & np.isin(lid, list(pos_lays)) & (tc != 1) & (L >= 3.0)
        if int(extra_r2.sum()) > 25000:
            extra_r2 = extra_r2 & (L >= 4.0)
        y_sup = y | extra_r2
        fs_s, _, _ = hf.priority_candidates(segs, y_sup, curved=cur)
        fs_s, _, _ = hf._split_tangent_seams(fs_s, [0] * len(fs_s), [0] * len(fs_s), segs, y_sup, cur)
        if fs_s:
            cands_s = [{"shape_name": "Duct", "vertices": np.asarray(shapely.simplify(f, 0.3).exterior.coords)[:-1].tolist()} for f in fs_s]
            _, fi_s, _ = assign_objects(segs, cands_s, y_sup, by_edge=True)
            Xs = hf.face_features(fs_s, segs, y_sup, cur)
            is_new = np.zeros(len(fs_s), dtype=bool)
            for i in range(len(fs_s)):
                ms = fi_s == i
                if ms.any() and float(L[ms & (~y)].sum()) >= 0.70 * float(L[ms].sum()):
                    is_new[i] = True
            qual = np.zeros(len(fs_s), dtype=bool)
            geom_cls = [""] * len(fs_s)
            for i in range(len(fs_s)):
                if not is_new[i]:
                    continue
                x = Xs[i]; f = fs_s[i]
                crn = int(round(x[col["corners"]])); rcrn = int(round(x[col["right_corners"]]))
                asp = float(x[col["aspect"]]); hf_v = float(x[col["hull_fill"]]); rf_v = float(x[col["rect_fill"]])
                sr = float(x[col["side_ratio"]]); sk = float(x[col["skew_deg"]]); arc = float(x[col["arc_share"]])
                csp = int(round(x[col["cusp_cnt"]])); ai = float(x[col["all_ink_in_ratio"]])
                ss_val = float(np.expm1(x[col["log_short"]]))
                ls_val = float(np.expm1(x[col["log_long"]]))
                if (crn >= 12 and csp >= 4 and asp < 2.2) or (f.area > 2500.0 and asp < 2.2) or f.area < 45.0 or ss_val < 7.5:
                    continue
                if asp < 1.8 and ai >= 0.25 and arc < 0.20:
                    continue
                if arc >= 0.25 and hf_v < 0.90 and 1 <= csp <= 3 and 45.0 <= f.area <= 2500.0:
                    qual[i] = True; geom_cls[i] = "Elbow"
                elif crn == 4 and rcrn == 4 and sk < 2.5 and asp >= 3.2 and ls_val >= 40.0 and f.area >= 280.0 and hf_v >= 0.88 and ai < 4.5:
                    qual[i] = True; geom_cls[i] = "Duct"
                elif crn == 4 and 0.15 <= sr < 0.86 and sk >= 4.0 and arc < 0.10 and hf_v >= 0.88 and rf_v >= 0.50 and ai < 0.60:
                    qual[i] = True; geom_cls[i] = hf.reducer_kind(f)
            q_idx = np.flatnonzero(qual)
            if len(q_idx) >= 2 and gt_json_objs:
                old_ps = [Polygon(np.asarray(o["vertices"], float)).buffer(0) for o in gt_json_objs if len(o.get("vertices") or []) >= 3]
                old_tr = shapely.STRtree([p for p in old_ps if p.area > 0]) if old_ps else None
                qp = np.asarray([fs_s[i] for i in q_idx], dtype=object)
                ti, tj = shapely.STRtree(qp).query(shapely.buffer(qp, 2.5), predicate="intersects")
                mk = ti != tj; ti, tj = ti[mk], tj[mk]
                _, clab = connected_components(coo_matrix((np.ones(len(ti)), (ti, tj)), shape=(len(qp), len(qp))), directed=False)
                good_c = set()
                for c in np.unique(clab):
                    gids = [int(q_idx[k]) for k in np.flatnonzero(clab == c)]
                    tot_a = sum(fs_s[g].area for g in gids)
                    has_trunk = any(geom_cls[g] == "Duct" and Xs[g, col["aspect"]] >= 3.2 and fs_s[g].area >= 280.0 and float(np.expm1(Xs[g, col["log_short"]])) >= 7.5 for g in gids)
                    comp_u = shapely.union_all([fs_s[g] for g in gids])
                    touches_gt = (old_tr is not None) and len(old_tr.query(comp_u.buffer(2.5), predicate="intersects")) >= 1
                    if has_trunk and touches_gt and tot_a >= 350.0 and len(gids) >= 2:
                        good_c.add(int(c))
                next_gid = int(raw_oi.max()) + 1 if (raw_oi >= 0).any() else 1
                added_objs = []
                for k, gi_f in enumerate(q_idx):
                    if int(clab[k]) not in good_c:
                        continue
                    ms = fi_s == gi_f
                    if not ms.any() or not (y_sup[ms] & (~y[ms])).any():
                        continue
                    y[ms] = True
                    raw_oi[ms] = next_gid
                    raw_oc[ms] = class_of(geom_cls[gi_f])
                    poly_g = shapely.simplify(fs_s[gi_f], 0.3)
                    added_objs.append({
                        "shape_name": geom_cls[gi_f],
                        "vertices": np.asarray(poly_g.exterior.coords)[:-1].round(3).tolist(),
                    })
                    next_gid += 1
                    stats[f"r2_added:{'vw' if is_vw else 'gt'}"] += 1
                if added_objs:
                    gt_json_objs.extend(added_objs)

    # Synchronize `octr` centroids
    new_octr = d["octr"].copy() if "octr" in d else np.zeros((len(y), 2), np.float32)
    valid_oi = np.flatnonzero(y & (raw_oi >= 0))
    if len(valid_oi):
        bb = d["bbox"]
        for gid in np.unique(raw_oi[valid_oi]).tolist():
            m = valid_oi[raw_oi[valid_oi] == gid]
            new_octr[m, 0] = 0.5 * (float(bb[m, 0].min()) + float(bb[m, 2].max()))
            new_octr[m, 1] = 0.5 * (float(bb[m, 1].min()) + float(bb[m, 3].max()))

    d["label"] = y.astype(np.uint8)
    d["oinst"] = raw_oi
    d["ocls"] = raw_oc
    d["octr"] = new_octr

    np.savez_compressed(dst_npz, **d)
    Path(sp_gt_json).write_text(json.dumps(gt_json_objs, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(dst_npz, sp_npz)
    if is_val and val_gt_json:
        val_gt_p = Path(val_gt_json)
        val_gt_p.parent.mkdir(parents=True, exist_ok=True)
        val_gt_p.write_text(json.dumps(gt_json_objs, ensure_ascii=False), encoding="utf-8")
        val_npz_p = val_gt_p.parent.parent / "npz" / f"{st}.npz"
        val_npz_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dst_npz, val_npz_p)
    return st, stats, len(gt_json_objs)


def main():
    from openstroke.sources import load_gt_pages

    e4 = ROOT / "datasets/e13_v4"
    e5 = ROOT / "datasets/e13_v5"
    sp4 = ROOT / "datasets/score_pack_v4_val"
    sp5_val = ROOT / "datasets/score_pack_v5_val"
    sp5_all = ROOT / "datasets/score_pack_v5_all"
    for p in (e5, sp5_val / "gt", sp5_val / "npz", sp5_all / "gt", sp5_all / "npz"):
        p.mkdir(parents=True, exist_ok=True)

    man = json.loads((e4 / "manifest.json").read_text(encoding="utf-8"))
    for fname in ("folds.json", "folds_gt20.json"):
        if (e4 / fname).exists():
            shutil.copyfile(e4 / fname, e5 / fname)
    for fname in ("pages.json", "names.json"):
        shutil.copyfile(sp4 / fname, sp5_val / fname)
        if fname == "names.json":
            shutil.copyfile(sp4 / fname, sp5_all / fname)

    val_pages_info = json.loads((sp4 / "pages.json").read_text(encoding="utf-8"))
    val_stems = {r["stem"] for r in val_pages_info}

    sql_gt = {p.stem: p.objects for p in load_gt_pages(DB) if p.mode == "hvac"}
    folds_d = json.loads((e4 / "folds.json").read_text(encoding="utf-8"))
    f_map = folds_d.get("groups", {})

    jobs = []
    all_pages_meta = []
    for r in sorted([x for x in man["records"] if x.get("status") == "ok"], key=lambda x: x["stem"]):
        st = r["stem"]
        is_val = st in val_stems
        val_gt_json = str(sp4 / "gt" / f"{st}.json") if is_val else ""
        # Write sp5_val into sp5_val/{gt,npz}, wait don't overwrite sp4!
        val_out_json = str(sp5_val / "gt" / f"{st}.json") if is_val else ""
        # Wait: pass sp4 path for reading original GT5 SQLite transform? Let's just use sql_gt + sp4 read carefully!
        jobs.append((
            st, str(e4 / r["npz"]), str(e5 / r["npz"]),
            str(sp5_all / "gt" / f"{st}.json"), str(sp5_all / "npz" / f"{st}.npz"),
            is_val, val_out_json,
        ))
        all_pages_meta.append({
            "stem": st, "filename": r.get("filename", ""),
            "split": "val" if is_val else "train",
            "fold": int(r.get("fold", 0)) if "fold" in r else (0 if is_val else -1),
        })

    # For GT5-Val preserve exact sp4 gt/*.json transform before R2
    sp4_map = {}
    for vp in val_pages_info:
        if not vp["stem"].startswith("vw_"):
            sp4_map[vp["stem"]] = json.loads((sp4 / "gt" / f"{vp['stem']}.json").read_text(encoding="utf-8"))
    for st_v, objs_v in sp4_map.items():
        sql_gt[st_v] = objs_v

    t0 = time.time()
    print(f"Building clean e13_v5 + score_pack_v5_all across {len(jobs)} pages (6 workers)...", flush=True)
    tot_stats = Counter()
    tot_objs = 0
    with ProcessPoolExecutor(max_workers=6, initializer=_init_worker, initargs=(sql_gt,)) as ex:
        for idx, (st, sts, nobj) in enumerate(ex.map(_build_one_page, jobs, chunksize=1), 1):
            tot_stats.update(sts)
            tot_objs += nobj
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  [{idx}/{len(jobs)}] elapsed={time.time()-t0:.1f}s stats={dict(tot_stats.most_common(6))}", flush=True)

    # If sp5_val GT5-Val used R2, make sure base came from sp4_map (`_build_one_page` read val_gt_json only if exists -> wait val_out_json didn't exist yet, so it used sql_gt[st] = sp4_map[st]!). Clean!
    (e5 / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    (e5 / "clean_summary_v5.json").write_text(
        json.dumps({"total_pages": len(jobs), "total_objects": tot_objs, "stats": dict(tot_stats)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (sp5_all / "pages.json").write_text(json.dumps(all_pages_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"DONE e13_v5 ({len(jobs)} pages, {tot_objs} objs) in {time.time()-t0:.1f}s!", flush=True)
    print("Summary stats:", dict(tot_stats))


if __name__ == "__main__":
    main()
