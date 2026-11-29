"""Build cleanly audited & 100%-synchronized HVAC dataset `datasets/e13_v6` + True-Polygon score packs
`datasets/score_pack_v7_all` (201 pages, exact frozen split from `e13_v4`/`e13_v5`) and
`datasets/score_pack_v7_val` (13 Val pages).

100% deterministic CAD geometry + existing GT polygons ONLY
(ZERO neural predictions, ZERO Val leakage, ZERO edits to `e13_v4`, `e13_v5`, `score_pack_v6_*`, or AI_Takeoff DB!):

1. Sync `ocls` drift (`e13_v5` vs `score_pack_v6_all`): starts from `score_pack_v6_all` BIM v6 objects & npz
   and enforces 100.0% sync between `gt/<stem>.json` and `.npz` `ocls`/`oinst`/`octr` across all 201 pages.
2. Stroke-Label Fixes:
   - Rule S1: Recover missing boundary strokes (`label==0`, `0.5 <= L <= 1.5*max(w,h)+20`) on existing GT
     polygons whose current `y=1` boundary coverage is `< 0.45`, when >= 60% of sampled stroke points lie
     within `<= 1.5 pt` of the polygon exterior AND tangent within `<= 22 deg` to the nearest exterior edge.
   - Rule S2: Verify orphan non-duct grille/VAV strokes (e.g. `M-GRILLES-50`, `M-VAV`); ONLY drop strictly
     orphan (`oinst < 0`) leaks — NEVER break any real GT polygon and NEVER drop `M-EQUIP` or `MEP-M-TXT`.
   - Rule S3: Full synchronization of `.npz` `oinst` (0-indexed into `gt/<stem>.json`), `ocls`, and `octr`.
3. Visually-Verified Object-Label BIM Fixes (applied to BOTH `gt/<stem>.json` AND `.npz` `ocls`):
   - Rule O1: Steep inline tapered reducers missed by v6 `sk < 22` cap (`Duct`/`Chân rẽ`, `crn==4, rcrn<=2`,
     `0.15<=sr<0.945`, `22.0<=sk<=75.0`, `pgap<=3.5`, `arc<0.10`, `ts==0`, `ovh<=1.38`, opposite-end nbs)
     -> `hf.reducer_kind(f)`.
   - Rule O2: 2-right-corner `Concentric Reducer` (`crn==4, rcrn==2, arc<0.10, 0.15<=sr<0.95, sk>=5.0`)
     -> `Chân rẽ` if `((ts>=1 or ovh>1.38) and coax==0)` else `Eccentric Reducer`.
   - Rule O3: Beveled side shoe-tap `Eccentric Reducer -> Chân rẽ` (`crn==4, rcrn<=2, ts>=1, sk>=20.0, coax==0`,
     and `ovh>1.38 or sk>=35.0`; preserves large trunk/AHU Eccentric Reducers).
   - Rule O4: Straight rectangular 4-rcrn `Chân rẽ -> Duct` (VW ONLY: `crn==4, rcrn==4, sk<2.0, sr>=0.92`,
     `arc<0.05, ts==0, area>=30.0, asp>=1.4` and `coax>=1` or `nb>=2` or (`nb==1, area>=35.0, asp>=1.8` and
     `ai<1.2 or asp>=3.2`)). Guardrail: NEVER touches compact `area<30` or `ts>=1` (`Chân rẽ vuông tròn`) or
     compact hatched grille/FCU/plenum boxes.
   - Rule O5: Straight rectangular 4-rcrn `Elbow -> Duct` (`sk<3.0, sr>=0.92, arc<0.05, asp>=1.45`; preserves
     square riser elbows `asp<1.35`) & 4-rcrn `Tee -> Duct` (`arc<0.05, nb<=2`).
   - Rule O6: Viewer V1 swapped small beveled side collar `Duct -> Chân rẽ` (`4<=area<=25, ts>=1, coax==0`,
     either 4-corner beveled trapezoid `rcrn<=2, sr<0.88, sk>=15, ovh>1.38` OR obtuse beveled 3-corner collar
     `crn==3, asp<=7.0, e0/e1>=0.55, e1/e2<=0.85`), 3-way curved `Duct -> Tee` (`arc>=0.30, hf<0.88, nb==3`,
     `25<=area<=2500, asp<=1.5`; excludes flex-duct ribs & round end-caps), and 3-way curved `Elbow -> Tee`
     (`nb>=3, arc>=0.15, cusps>=2, 0.70<=hf<0.85, asp<=2.1`; excludes crossing 90-deg elbows).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ != "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import shapely
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import openstroke.hvac_faces as hf
from openstroke.labels import segment_lines
from openstroke.obb.object_score import merge6_any
from openstroke.objects import HVAC_CLASSES, assign_objects, base6, class_of
from openstroke.relabel import page_segments_of

_COL = {nm: i for i, nm in enumerate(hf.FEATURES)}
_COS_22 = float(np.cos(np.deg2rad(22.0)))
_S2_ORPHAN_RE = re.compile(r"(M-GRILLES-50|M-VAV)", re.I)


def _poly(v) -> Polygon:
    if not v or len(v) < 3:
        return Polygon()
    p = Polygon(np.asarray(v, float)).buffer(0)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda q: q.area)
    return p if p.geom_type == "Polygon" and p.area > 0 else Polygon()


def _canon7(name: str | None) -> str | None:
    c = class_of(name)
    if c == 9:
        return "Tee"
    b = base6(name)
    if b is None:
        return None
    return HVAC_CLASSES[merge6_any(b)]


def _has_opposite_end_nbs(f: Polygon, fi: int, nb: list[list[int]], faces: list[Polygon]) -> bool:
    if len(nb[fi]) < 2:
        return False
    coords = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
    if len(coords) != 4:
        return False
    d = np.roll(coords, -1, axis=0) - coords
    el = np.hypot(d[:, 0], d[:, 1])
    if el.min() < 0.8:
        return False
    p01 = abs(float(d[0] @ d[2])) / (el[0] * el[2])
    p12 = abs(float(d[1] @ d[3])) / (el[1] * el[3])
    ends = ((coords[0], coords[1]), (coords[2], coords[3])) if p01 >= p12 else ((coords[1], coords[2]), (coords[3], coords[0]))
    m0 = [j for j in nb[fi] if shapely.distance(shapely.LineString(ends[0]), faces[j]) <= 1.2]
    m1 = [j for j in nb[fi] if shapely.distance(shapely.LineString(ends[1]), faces[j]) <= 1.2]
    return any(a != b for a in m0 for b in m1)


def _poly_edges(pg: Polygon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.asarray(pg.exterior.coords, dtype=np.float64)
    p0, p1 = coords[:-1], coords[1:]
    dv = p1 - p0
    ln = np.hypot(dv[:, 0], dv[:, 1])
    ok = ln > 1e-6
    p0, p1, dv, ln = p0[ok], p1[ok], dv[ok], ln[ok]
    return p0, p1, dv / ln[:, None]


def _point_to_edges_dist_cos(pts: np.ndarray, pu: np.ndarray,
                             ep0: np.ndarray, ep1: np.ndarray, eu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = ep1 - ep0
    ab2 = np.sum(ab * ab, axis=1)
    ap = pts[:, None, :] - ep0[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / np.maximum(ab2[None, :], 1e-12), 0.0, 1.0)
    proj = ep0[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = np.sum((pts[:, None, :] - proj) ** 2, axis=2)
    bm = np.argmin(d2, axis=1)
    min_d = np.sqrt(d2[np.arange(len(pts)), bm])
    cos_a = np.abs(np.sum(pu * eu[bm], axis=1))
    return min_d, cos_a


def _is_obtuse_bevel_triangle(f: Polygon) -> bool:
    """True for 3-vertex obtuse beveled side takeoff collars (e.g. vw_f4af), False for acute crossing slivers."""
    v = np.asarray(shapely.simplify(f, 0.1).exterior.coords)[:-1]
    if len(v) != 3:
        return False
    e = np.roll(v, -1, axis=0) - v
    el = sorted(np.hypot(e[:, 0], e[:, 1]).tolist())
    if el[0] < 1.5 or el[1] < 1e-6 or el[2] < 1e-6:
        return False
    return (el[0] / el[1] >= 0.55) and (el[1] / el[2] <= 0.85)


def _process_page(job):
    st, split, npz_v6, gt_v6, npz_e5, dst_e6_npz, dst_v7_npz, dst_v7_gt, val_v7_npz, val_v7_gt = job
    is_vw = st.startswith("vw_")
    cohort = f"{'vw' if is_vw else 'gt'}_{'val' if split == 'val' else 'tr'}"

    with np.load(npz_v6, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    gt_in = json.loads(Path(gt_v6).read_text(encoding="utf-8"))

    # --- 1. Measure pre-existing e13_v5 vs score_pack_v6_all ocls drift ---
    drift_ocls_v5_v6 = 0
    drift_label_v5_v6 = 0
    if npz_e5 and Path(npz_e5).exists():
        with np.load(npz_e5, allow_pickle=True) as ze:
            if len(ze["ocls"]) == len(d["ocls"]):
                drift_ocls_v5_v6 = int((ze["ocls"] != d["ocls"]).sum())
                drift_label_v5_v6 = int((ze["label"].astype(bool) != d["label"].astype(bool)).sum())

    segs = page_segments_of(d)
    y = d["label"].astype(bool).copy()
    L = d["length"].astype(np.float64)
    cur = d["op_counts"][:, 1] > 0

    gt_polys: list[Polygon] = []
    gt_meta: list[tuple[int, str, str, Polygon]] = []
    for gi, o in enumerate(gt_in):
        c7 = _canon7(o.get("shape_name"))
        pg = _poly(o.get("vertices"))
        if c7 is None or pg.is_empty or pg.area <= 1.0:
            continue
        gt_polys.append(pg)
        gt_meta.append((gi, c7, str(o.get("shape_name")), pg))

    # --- 2. Rule S1: Recover dropped boundary strokes on existing GT polygons with cov_y1 < 0.45 ---
    seg_y_mask = y[segs.owner]
    y_segs = segs.seg[seg_y_mask]
    y_slens = np.hypot(y_segs[:, 2] - y_segs[:, 0], y_segs[:, 3] - y_segs[:, 1]) if len(y_segs) else np.zeros(0)
    y_tree = shapely.STRtree(segment_lines(y_segs)) if len(y_segs) else None

    neg_idx = np.flatnonzero(~seg_y_mask)
    neg_segs = segs.seg[neg_idx]
    neg_own = segs.owner[neg_idx]
    neg_tree = shapely.STRtree(segment_lines(neg_segs)) if len(neg_segs) else None

    s1_owner: dict[int, tuple[float, int]] = {}  # shape_id -> (poly_area, gi)
    s1_objs_fixed = 0
    s1_samples: list[dict] = []

    for gi, c7, raw_nm, pg in gt_meta:
        perim = max(pg.length, 1e-9)
        y1_b = 0.0
        if y_tree is not None:
            cand = y_tree.query(pg.buffer(1.8), predicate="intersects")
            if len(cand):
                mids = 0.5 * (y_segs[cand, :2] + y_segs[cand, 2:])
                on_b = shapely.distance(shapely.points(mids), pg.boundary) <= 1.8
                y1_b = float(y_slens[cand[on_b]].sum())
        cov_y1 = y1_b / perim
        if cov_y1 >= 0.45 or neg_tree is None:
            continue

        cand_n = neg_tree.query(pg.buffer(1.6), predicate="intersects")
        if not len(cand_n):
            continue
        cand_shapes = np.unique(neg_own[cand_n])
        bx0, by0, bx1, by1 = pg.bounds
        max_len = 1.5 * max(bx1 - bx0, by1 - by0) + 20.0
        ep0, ep1, eu = _poly_edges(pg)
        if not len(ep0):
            continue

        matched_sh = []
        matched_len = 0.0
        for sh in cand_shapes.tolist():
            if L[sh] < 0.5 or L[sh] > max_len:
                continue
            a, b = int(segs.shape_offsets[sh]), int(segs.shape_offsets[sh + 1])
            ss = segs.seg[a:b]
            if not len(ss):
                continue
            dv = ss[:, 2:] - ss[:, :2]
            sl = np.hypot(dv[:, 0], dv[:, 1])
            ok = sl > 1e-6
            if not ok.any():
                continue
            ss, dv, sl = ss[ok], dv[ok], sl[ok]
            su = dv / sl[:, None]
            k = np.maximum(np.ceil(sl / 2.0).astype(np.int64), 1)
            rep = np.repeat(np.arange(len(ss)), k)
            t = (np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[rep]
            pts = ss[rep, :2] + dv[rep] * t[:, None]
            pw = (sl / k)[rep]
            pu = su[rep]
            min_d, cos_a = _point_to_edges_dist_cos(pts, pu, ep0, ep1, eu)
            good = (min_d <= 1.5) & (cos_a >= _COS_22)
            if float(pw[good].sum()) / max(float(pw.sum()), 1e-9) >= 0.60:
                matched_sh.append(sh)
                matched_len += float(L[sh])

        if matched_sh:
            s1_objs_fixed += 1
            for sh in matched_sh:
                prev = s1_owner.get(sh)
                if prev is None or pg.area < prev[0]:
                    s1_owner[sh] = (float(pg.area), gi)
            if len(s1_samples) < 5:
                s1_samples.append({
                    "stem": st, "split": split, "gi": gi, "cls": c7,
                    "cov_y1": round(cov_y1, 2), "n_sh": len(matched_sh),
                    "add_len": round(matched_len, 1),
                    "new_cov": round((y1_b + matched_len) / perim, 2),
                    "bounds": [round(float(v), 1) for v in pg.bounds],
                })

    s1_shapes = sorted(s1_owner.keys())
    s1_len_pt = float(L[s1_shapes].sum()) if s1_shapes else 0.0
    if s1_shapes:
        y[s1_shapes] = True

    # --- 3. Rule S2: Verify orphan non-duct grille/VAV strokes (strictly orphan only) ---
    s2_dropped_sh = 0
    s2_dropped_len = 0.0
    lid = d["layer_id"].astype(np.int64)
    lnames = [str(x) for x in d["layer_names"].tolist()]
    orig_oi = d["oinst"].astype(np.int64)
    for ul, nm in enumerate(lnames):
        if _S2_ORPHAN_RE.search(nm):
            m_orp = y & (orig_oi < 0) & (lid == ul)
            if s1_shapes:
                m_orp[s1_shapes] = False
            if m_orp.any():
                s2_dropped_sh += int(m_orp.sum())
                s2_dropped_len += float(L[m_orp].sum())
                y[m_orp] = False

    # --- 4. Rules O1..O6: Deterministic BIM object-label fixes ---
    new_gt = [dict(o) for o in gt_in]
    rule_cnt: Counter[str] = Counter()
    rule_samples: dict[str, list[dict]] = defaultdict(list)

    if gt_polys:
        X = hf.face_features(gt_polys, segs, y, cur)
        nb = hf.neighbours(gt_polys)
        for idx_g, (gi, gnm, raw_nm, f) in enumerate(gt_meta):
            x = X[idx_g]
            crn = int(round(x[_COL["corners"]]))
            rcrn = int(round(x[_COL["right_corners"]]))
            sr = float(x[_COL["side_ratio"]])
            sk = float(x[_COL["skew_deg"]])
            arc = float(x[_COL["arc_share"]])
            ts = int(round(x[_COL["nb_t_side_cnt"]]))
            coax = int(round(x[_COL["coaxial_ends"]]))
            ovh = float(x[_COL["wide_end_overhang"]])
            asp = float(x[_COL["aspect"]])
            nb_cnt = int(round(x[_COL["nb_shared_cnt"]]))
            hf_v = float(x[_COL["hull_fill"]])
            cusps = int(round(x[_COL["cusp_cnt"]]))
            ai = float(x[_COL["all_ink_in_ratio"]])
            area = float(f.area)
            simp = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
            pgap = hf._par_gap_deg(simp) if len(simp) == 4 else 99.0

            rule = None
            new_nm = gnm

            # Rule O1: Steep inline tapered reducers missed by v6 sk < 22 cap
            if (
                gnm in ("Duct", "Chân rẽ")
                and crn == 4 and rcrn <= 2
                and 0.15 <= sr < 0.945 and 22.0 <= sk <= 75.0
                and pgap <= 3.5 and arc < 0.10 and ts == 0 and ovh <= 1.38
                and len(nb[idx_g]) >= 2
                and _has_opposite_end_nbs(f, idx_g, nb, gt_polys)
            ):
                new_nm = hf.reducer_kind(f)
                rule = "O1_steep_red"

            # Rule O2: 2-right-corner Concentric Reducer -> Eccentric Reducer (or Chân rẽ only if coax==0 & side takeoff)
            elif (
                gnm == "Concentric Reducer"
                and crn == 4 and rcrn == 2 and arc < 0.10
                and 0.15 <= sr < 0.95 and sk >= 5.0
            ):
                new_nm = "Chân rẽ" if ((ts >= 1 or ovh > 1.38) and coax == 0) else "Eccentric Reducer"
                rule = "O2_2rcrn_conc"

            # Rule O3: Beveled side shoe-tap Eccentric Reducer -> Chân rẽ (GT25 & VW176)
            elif (
                gnm == "Eccentric Reducer"
                and crn == 4 and rcrn <= 2 and ts >= 1 and sk >= 20.0 and coax == 0
                and (ovh > 1.38 or sk >= 35.0)
            ):
                new_nm = "Chân rẽ"
                rule = "O3_shoetap_ecc"

            # Rule O4: Straight rectangular 4-rcrn Chân rẽ -> Duct (VW ONLY; strict guardrails on collars & hatched grilles)
            elif (
                is_vw and gnm == "Chân rẽ"
                and crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.92
                and arc < 0.05 and ts == 0 and area >= 30.0 and asp >= 1.4
                and (
                    coax >= 1
                    or nb_cnt >= 2
                    or (nb_cnt == 1 and area >= 35.0 and asp >= 1.8 and (ai < 1.2 or asp >= 3.2))
                )
            ):
                new_nm = "Duct"
                rule = "O4_4rcrn_cr_duct"

            # Rule O5a: Straight rectangular 4-rcrn Elbow -> Duct (preserves square riser elbows asp < 1.35)
            elif (
                gnm == "Elbow"
                and crn == 4 and rcrn == 4 and sk < 3.0 and sr >= 0.92
                and arc < 0.05 and asp >= 1.45
            ):
                new_nm = "Duct"
                rule = "O5a_4rcrn_elbow_duct"

            # Rule O5b: Straight rectangular 4-rcrn Tee -> Duct
            elif (
                gnm == "Tee"
                and crn == 4 and rcrn == 4 and arc < 0.05 and nb_cnt <= 2
            ):
                new_nm = "Duct"
                rule = "O5b_4rcrn_tee_duct"

            # Rule O6a: Viewer V1 swapped small beveled side collar Duct -> Chân rẽ
            elif (
                is_vw and gnm == "Duct"
                and 4.0 <= area <= 25.0 and ts >= 1 and coax == 0
                and (
                    (crn == 4 and rcrn <= 2 and sr < 0.88 and sk >= 15.0 and ovh > 1.38)
                    or (crn == 3 and rcrn == 0 and asp <= 7.0 and _is_obtuse_bevel_triangle(f))
                )
            ):
                new_nm = "Chân rẽ"
                rule = "O6a_vw_bevel_collar"

            # Rule O6b: Viewer V1 3-way curved Duct -> Tee (excludes flex-duct ribs & round-duct end-caps)
            elif (
                is_vw and gnm == "Duct"
                and arc >= 0.30 and hf_v < 0.88 and nb_cnt == 3 and 25.0 <= area <= 2500.0 and asp <= 1.5
            ):
                new_nm = "Tee"
                rule = "O6b_vw_curved_duct"

            # Rule O6c: Viewer V1 3-way curved Elbow -> Tee (excludes crossing 90-deg elbows)
            elif (
                is_vw and gnm == "Elbow"
                and nb_cnt >= 3 and arc >= 0.15 and cusps >= 2
                and 0.70 <= hf_v < 0.85 and asp <= 2.1
            ):
                new_nm = "Tee"
                rule = "O6c_vw_3way_tee"

            if rule is not None and new_nm != gnm:
                new_gt[gi]["shape_name"] = new_nm
                rule_cnt[f"{rule}|{cohort}|{gnm}->{new_nm}"] += 1
                if len(rule_samples[rule]) < 4:
                    rule_samples[rule].append({
                        "stem": st, "split": split, "gi": gi, "old": gnm, "new": new_nm,
                        "area": round(area, 1), "asp": round(asp, 2), "crn": crn, "rcrn": rcrn,
                        "sr": round(sr, 3), "sk": round(sk, 1), "arc": round(arc, 2),
                        "ts": ts, "coax": coax, "ovh": round(ovh, 2), "nb": nb_cnt,
                        "cusps": cusps, "hf": round(hf_v, 2), "ai": round(ai, 2),
                        "bounds": [round(float(v), 1) for v in f.bounds],
                    })

    # --- 5. Rule S3: 100.0% Full Synchronization of oinst, ocls, octr with new_gt ---
    new_oc, new_oi, new_ctr = assign_objects(segs, new_gt, y, by_edge=is_vw)

    # Guarantee every S1-recovered stroke gets assigned to its recovering GT object if assign_objects missed it
    if s1_owner:
        for sh, (_, gi) in s1_owner.items():
            if new_oi[sh] < 0:
                c_gi = class_of(new_gt[gi].get("shape_name"))
                if c_gi > 0:
                    new_oi[sh] = int(gi)
                    new_oc[sh] = np.int8(c_gi)
                    pg_gi = _poly(new_gt[gi].get("vertices"))
                    if not pg_gi.is_empty:
                        cpt = pg_gi.centroid
                        new_ctr[sh, 0] = np.float32(cpt.x)
                        new_ctr[sh, 1] = np.float32(cpt.y)

    # Verify 100.0% ocls <-> new_gt[oinst] consistency!
    assigned = np.flatnonzero(y & (new_oi >= 0))
    mismatches = 0
    if len(assigned):
        gt_cls_arr = np.array([class_of(o.get("shape_name")) for o in new_gt], dtype=np.int8)
        expected = gt_cls_arr[new_oi[assigned]]
        mismatches = int((new_oc[assigned] != expected).sum())
        if mismatches > 0:
            new_oc[assigned] = expected

    # Track total ocls shapes changed vs v6 npz (on originally positive strokes)
    orig_y = d["label"].astype(bool)
    ocls_changed_vs_v6 = int((new_oc[orig_y] != d["ocls"][orig_y]).sum())

    d["label"] = y.astype(np.uint8)
    d["oinst"] = new_oi.astype(np.int32)
    d["ocls"] = new_oc.astype(np.int8)
    d["octr"] = new_ctr.astype(np.float32)

    # Write outputs cleanly
    np.savez_compressed(dst_e6_npz, **d)
    shutil.copyfile(dst_e6_npz, dst_v7_npz)
    gt_txt = json.dumps(new_gt, ensure_ascii=False)
    Path(dst_v7_gt).write_text(gt_txt, encoding="utf-8")
    if val_v7_npz and val_v7_gt:
        shutil.copyfile(dst_e6_npz, val_v7_npz)
        Path(val_v7_gt).write_text(gt_txt, encoding="utf-8")

    # Class distribution after build
    cls_after = Counter()
    for o in new_gt:
        c7 = _canon7(o.get("shape_name"))
        if c7 is not None:
            cls_after[c7] += 1

    return {
        "stem": st, "split": split, "is_vw": is_vw, "cohort": cohort,
        "n_objs": len(new_gt),
        "cls_after": dict(cls_after),
        "drift_ocls_v5_v6": drift_ocls_v5_v6,
        "drift_label_v5_v6": drift_label_v5_v6,
        "ocls_changed_vs_v6": ocls_changed_vs_v6,
        "s1_objs": s1_objs_fixed,
        "s1_shapes": len(s1_shapes),
        "s1_len_pt": s1_len_pt,
        "s1_samples": s1_samples,
        "s2_dropped_sh": s2_dropped_sh,
        "s2_dropped_len": s2_dropped_len,
        "s3_mismatches_before_assert": mismatches,
        "rule_cnt": dict(rule_cnt),
        "rule_samples": dict(rule_samples),
    }


def main():
    t0 = time.time()
    e5 = ROOT / "datasets/e13_v5"
    e6 = ROOT / "datasets/e13_v6"
    sp6_all = ROOT / "datasets/score_pack_v6_all"
    sp6_val = ROOT / "datasets/score_pack_v6_val"
    sp7_all = ROOT / "datasets/score_pack_v7_all"
    sp7_val = ROOT / "datasets/score_pack_v7_val"

    for p in (e6, sp7_all / "gt", sp7_all / "npz", sp7_val / "gt", sp7_val / "npz"):
        p.mkdir(parents=True, exist_ok=True)

    # Copy exact frozen metadata files (preserving 100% compatible schema & splits)
    for fn in ("folds.json", "folds_gt20.json"):
        shutil.copyfile(e5 / fn, e6 / fn)
    for fn in ("pages.json", "names.json"):
        shutil.copyfile(sp6_all / fn, sp7_all / fn)
        shutil.copyfile(sp6_val / fn, sp7_val / fn)

    man = json.loads((e5 / "manifest.json").read_text(encoding="utf-8"))
    val_pages = json.loads((sp6_val / "pages.json").read_text(encoding="utf-8"))
    val_stems = {r["stem"] for r in val_pages}
    all_pages = json.loads((sp6_all / "pages.json").read_text(encoding="utf-8"))

    # Verify exact 201-page alignment between manifest ok records and score_pack_v6_all
    ok_stems = {r["stem"] for r in man["records"] if r.get("status") == "ok"}
    sp6_stems = {r["stem"] for r in all_pages}
    assert ok_stems == sp6_stems, f"Stem mismatch: {ok_stems ^ sp6_stems}"

    jobs = []
    for r in sorted(all_pages, key=lambda x: x["stem"]):
        st = r["stem"]
        is_val = st in val_stems
        split = "val" if is_val else "train"
        jobs.append((
            st, split,
            str(sp6_all / "npz" / f"{st}.npz"),
            str(sp6_all / "gt" / f"{st}.json"),
            str(e5 / f"{st}.npz"),
            str(e6 / f"{st}.npz"),
            str(sp7_all / "npz" / f"{st}.npz"),
            str(sp7_all / "gt" / f"{st}.json"),
            str(sp7_val / "npz" / f"{st}.npz") if is_val else "",
            str(sp7_val / "gt" / f"{st}.json") if is_val else "",
        ))

    print(f"Building e13_v6 + score_pack_v7_all + score_pack_v7_val across {len(jobs)} pages (6 workers)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx, res in enumerate(ex.map(_process_page, jobs, chunksize=2), 1):
            results.append(res)
            if idx % 25 == 0 or idx == len(jobs):
                print(f"  [{idx:3d}/{len(jobs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Aggregate statistics cleanly
    tot_rules = Counter()
    by_rule = Counter()
    by_rule_cohort = defaultdict(Counter)
    rule_samples = defaultdict(list)
    s1_by_cohort = defaultdict(lambda: Counter())
    s1_samples_all = []
    drift_by_cohort = defaultdict(lambda: Counter())
    cls_after_all = Counter()
    cls_after_gt = Counter()
    cls_after_vw = Counter()
    s2_tot_sh = 0
    s2_tot_len = 0.0
    s3_tot_mm = 0

    for r in results:
        coh = r["cohort"]
        for k, v in r["rule_cnt"].items():
            rule, c_k, _ = k.split("|")
            tot_rules[k] += v
            by_rule[rule] += v
            by_rule_cohort[rule][c_k] += v
        for rule, sl in r["rule_samples"].items():
            rule_samples[rule].extend(sl)
        s1_by_cohort[coh]["objs"] += r["s1_objs"]
        s1_by_cohort[coh]["shapes"] += r["s1_shapes"]
        s1_by_cohort[coh]["len_pt"] += r["s1_len_pt"]
        s1_samples_all.extend(r["s1_samples"])
        drift_by_cohort[coh]["drift_ocls_v5_v6"] += r["drift_ocls_v5_v6"]
        drift_by_cohort[coh]["drift_label_v5_v6"] += r["drift_label_v5_v6"]
        drift_by_cohort[coh]["ocls_changed_vs_v6"] += r["ocls_changed_vs_v6"]
        s2_tot_sh += r["s2_dropped_sh"]
        s2_tot_len += r["s2_dropped_len"]
        s3_tot_mm += r["s3_mismatches_before_assert"]
        cls_after_all.update(r["cls_after"])
        (cls_after_vw if r["is_vw"] else cls_after_gt).update(r["cls_after"])

    # Update manifest cleanly (preserving all original fields + adding e13_v6 provenance)
    man["e13_v6"] = {
        "source_pack": "datasets/score_pack_v6_all",
        "source_e13": "datasets/e13_v5",
        "rules": ["sync_v5_v6", "S1_boundary_recovery", "S2_orphan_leak_check", "S3_full_sync",
                  "O1_steep_red", "O2_2rcrn_conc", "O3_shoetap_ecc", "O4_4rcrn_cr_duct",
                  "O5a_4rcrn_elbow_duct", "O5b_4rcrn_tee_duct",
                  "O6a_vw_bevel_collar", "O6b_vw_curved_duct", "O6c_vw_3way_tee"],
        "pages": len(results),
        "total_obj_edits": int(sum(by_rule.values())),
        "s1_objs_fixed": int(sum(c["objs"] for c in s1_by_cohort.values())),
        "s1_shapes_recovered": int(sum(c["shapes"] for c in s1_by_cohort.values())),
        "s1_length_recovered_pt": round(sum(c["len_pt"] for c in s1_by_cohort.values()), 1),
    }
    (e6 / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "pages": len(results),
        "drift_v5_vs_v6": {k: dict(v) for k, v in drift_by_cohort.items()},
        "drift_v5_vs_v6_total_ocls": int(sum(v["drift_ocls_v5_v6"] for v in drift_by_cohort.values())),
        "s1_recovery": {k: {"objs": int(v["objs"]), "shapes": int(v["shapes"]), "len_pt": round(float(v["len_pt"]), 1)}
                        for k, v in s1_by_cohort.items()},
        "s2_dropped": {"shapes": s2_tot_sh, "len_pt": round(s2_tot_len, 1)},
        "s3_mismatches_before_assert": s3_tot_mm,
        "obj_edits_by_rule": dict(sorted(by_rule.items())),
        "obj_edits_by_rule_cohort": {k: dict(v) for k, v in sorted(by_rule_cohort.items())},
        "obj_edits_detail": dict(sorted(tot_rules.items())),
        "classes_after": {"all201": dict(cls_after_all), "gt25": dict(cls_after_gt), "vw176": dict(cls_after_vw)},
        "rule_samples": {k: v[:25] for k, v in sorted(rule_samples.items())},
        "s1_samples": s1_samples_all[:40],
    }
    sum_txt = json.dumps(summary, ensure_ascii=False, indent=2)
    (e6 / "clean_summary_v6.json").write_text(sum_txt, encoding="utf-8")
    (sp7_all / "clean_summary_v7.json").write_text(sum_txt, encoding="utf-8")
    (sp7_val / "clean_summary_v7.json").write_text(sum_txt, encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"DONE e13_v6 + score_pack_v7_{{all,val}} in {time.time()-t0:.1f}s!")
    print("=" * 72)
    print(f"Pre-existing e13_v5 vs score_pack_v6_all ocls drift synced: {summary['drift_v5_vs_v6_total_ocls']:,} shapes")
    for k, v in sorted(drift_by_cohort.items()):
        print(f"  {k:8s}: v5_v6_drift={v['drift_ocls_v5_v6']:,} sh | total_ocls_updated_vs_v6={v['ocls_changed_vs_v6']:,} sh")
    print("\nObject-Label Fixes (total =", sum(by_rule.values()), "):")
    for rule in sorted(by_rule):
        print(f"  {rule:22s}: {by_rule[rule]:4d} | {dict(sorted(by_rule_cohort[rule].items()))}")
        for k, v in sorted(tot_rules.items()):
            if k.startswith(rule + "|"):
                print(f"      {k}: {v}")
    print("\nStroke-Label Fixes:")
    for ck in ("gt_tr", "gt_val", "vw_tr", "vw_val"):
        c = s1_by_cohort[ck]
        print(f"  S1 {ck:8s}: objs={int(c['objs']):3d} shapes={int(c['shapes']):4d} len={float(c['len_pt']):8.1f}pt")
    print(f"  S1 TOTAL   : objs={man['e13_v6']['s1_objs_fixed']} shapes={man['e13_v6']['s1_shapes_recovered']} len={man['e13_v6']['s1_length_recovered_pt']:.1f}pt")
    print(f"  S2 orphan grille/VAV dropped: {s2_tot_sh} shapes ({s2_tot_len:.1f}pt)")
    print(f"  S3 ocls<->gt consistency mismatches: {s3_tot_mm}")
    print("\nClasses AFTER (ALL-201):", dict(cls_after_all))


if __name__ == "__main__":
    main()
