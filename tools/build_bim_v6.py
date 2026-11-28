"""Apply strict BIM CAD geometric + port-topology class rules on top of score_pack_v5_{all,val}
to produce clean score_pack_v6_{all,val} (keeping v4 & v5 completely intact for A/B comparison).

BIM Rules enforced cleanly (all verified visually on GT25 & VW176):
  B1. Inline shallow/steep Taper Reducer (`Duct` or inline `Chân rẽ` -> `Concentric/Eccentric Reducer`):
      crn==4, rcrn<=2, 0.15<=sr<0.945, 2.0<=sk<20.0, par_gap<=3.5, arc<0.10, ts==0, ovh<=1.38,
      and either two opposite end neighbors (m0 != m1) or coaxial_ends >= 1 with nb >= 2.
      (Fixes 12 shallow RAD/SAD Reducers on 2D.pdf, 2 on doc000194, 2 on doc000201, doc000180#21, + VW!)
  B2. Straight Uniform Rectangle != Reducer (VW `Reducer` -> `Duct` or `Chân rẽ`):
      crn==4, rcrn==4, sk<2.0, sr>=0.92, arc<0.05 -> `Duct` (when ts==0) or `Chân rẽ` (when ts>=1 and coax==0).
  B3. Inline Straight Uniform Duct != Elbow (VW `Elbow` -> `Duct`):
      crn==4, rcrn==4, sk<3.0, sr>=0.92, coax==1, asp>=1.8, arc<0.08 -> `Duct`.
      (Preserves compact/square riser elbows where coax==0 or asp<1.8.)
  B4. Beveled Shoe-Tap Side Takeoff (`ts>=1` or `coax==0 & ovh>1.38`) != Reducer (VW -> `Chân rẽ`):
      crn==4, rcrn<=2, sk>=5.0, arc<0.10, coax==0, (ts>=1 or ovh>1.38) -> `Chân rẽ`.
  B5. Inline Coaxial Straight Rectangle != Chân rẽ (VW `Chân rẽ` -> `Duct`):
      crn==4, rcrn==4, sk<2.0, sr>=0.92, arc<0.05, ts==0, coax==1, ovh<=1.38, asp>=1.4 -> `Duct`.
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import shapely
from shapely.geometry import Polygon

ROOT = Path(r"F:\Source_code\OpenStroke")
sys.path.insert(0, str(ROOT))

import openstroke.hvac_faces as hf
from openstroke.obb.object_score import merge6_any
from openstroke.objects import ANY_REDUCER, HVAC_CLASSES, assign_objects, base6, class_of
from openstroke.relabel import page_segments_of

_COL = {nm: i for i, nm in enumerate(hf.FEATURES)}


def _poly(v):
    if not v or len(v) < 3:
        return Polygon()
    p = Polygon(np.asarray(v, float)).buffer(0)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda q: q.area)
    return p if p.geom_type == "Polygon" and p.area > 0 else Polygon()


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
    # Opposite ends are the more parallel pair
    ends = ((coords[0], coords[1]), (coords[2], coords[3])) if p01 >= p12 else ((coords[1], coords[2]), (coords[3], coords[0]))
    m0 = [j for j in nb[fi] if shapely.distance(shapely.LineString(ends[0]), faces[j]) <= 1.2]
    m1 = [j for j in nb[fi] if shapely.distance(shapely.LineString(ends[1]), faces[j]) <= 1.2]
    return any(a != b for a in m0 for b in m1)


def _clean_page(job: tuple[str, str, str, str, str]):
    st, npz_in, gt_in, npz_out, gt_out = job
    is_vw = st.startswith("vw_")
    with np.load(npz_in, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    gt = json.loads(Path(gt_in).read_text(encoding="utf-8"))

    segs = page_segments_of(d)
    y = d["label"].astype(bool)
    cur = d["op_counts"][:, 1] > 0
    faces, _, _ = hf.priority_candidates(segs, y, curved=cur)
    faces, _, _ = hf._split_tangent_seams(faces, [0] * len(faces), [0] * len(faces), segs, y, cur)

    changes = Counter()
    samples = []
    if faces:
        X = hf.face_features(faces, segs, y, cur)
        nb = hf.neighbours(faces)
        tr = shapely.STRtree(faces)
        new_gt = []
        changed_polys = []

        for gi, o in enumerate(gt):
            o = dict(o)
            sn = o.get("shape_name") or ""
            b = base6(sn)
            gp = _poly(o.get("vertices"))
            if b is None or gp.area <= 1.0:
                new_gt.append(o)
                continue
            gnm = HVAC_CLASSES[merge6_any(b)]
            bf, biou = -1, 0.0
            for fi in tr.query(gp, predicate="intersects"):
                fi = int(fi)
                ia = gp.intersection(faces[fi]).area
                u = ia / max(gp.area + faces[fi].area - ia, 1e-9)
                if u > biou:
                    biou, bf = u, fi
            if bf < 0 or biou < 0.50:
                new_gt.append(o)
                continue

            f = faces[bf]
            x = X[bf]
            crn = int(round(x[_COL["corners"]]))
            rcrn = int(round(x[_COL["right_corners"]]))
            sr = float(x[_COL["side_ratio"]])
            sk = float(x[_COL["skew_deg"]])
            arc = float(x[_COL["arc_share"]])
            ts = int(round(x[_COL["nb_t_side_cnt"]]))
            coax = int(round(x[_COL["coaxial_ends"]]))
            ovh = float(x[_COL["wide_end_overhang"]])
            asp = float(x[_COL["aspect"]])
            simp = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
            pgap = hf._par_gap_deg(simp) if len(simp) == 4 else 99.0

            new_nm = gnm
            # B1: Inline coaxial/opposite-end tapered Reducer mislabeled Duct (GT25 & VW176) or Chân rẽ
            if crn == 4 and rcrn <= 2 and 0.15 <= sr < 0.945 and 2.0 <= sk < 22.0 and pgap <= 3.5 and arc < 0.10 and ts == 0 and ovh <= 1.38 and len(nb[bf]) >= 2:
                if gnm in ("Duct", "Chân rẽ") and (coax >= 1 or _has_opposite_end_nbs(f, bf, nb, faces)):
                    # Check it is not a square-to-round / beveled shoe-tap on a tee corner unless opposite parallel ends meet two neighbors
                    if _has_opposite_end_nbs(f, bf, nb, faces):
                        new_nm = hf.reducer_kind(f)
            if new_nm == gnm and is_vw:
                # B2: Straight uniform rect labeled Reducer -> Duct or Chân rẽ
                if gnm in ("Concentric Reducer", "Eccentric Reducer") and crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.92 and arc < 0.05:
                    new_nm = "Chân rẽ" if (ts >= 1 and coax == 0) else "Duct"
                # B3: Straight inline Duct labeled Elbow -> Duct
                elif gnm == "Elbow" and crn == 4 and rcrn == 4 and sk < 3.0 and sr >= 0.92 and coax == 1 and asp >= 1.8 and arc < 0.08:
                    new_nm = "Duct"
                # B4: Beveled shoe-tap side takeoff labeled Reducer -> Chân rẽ (or clear beveled side tap labeled Duct)
                elif crn == 4 and rcrn <= 2 and sk >= 5.0 and arc < 0.10 and coax == 0 and (ts >= 1 or ovh > 1.38):
                    if gnm in ("Concentric Reducer", "Eccentric Reducer"):
                        new_nm = "Chân rẽ"
                    elif gnm == "Duct" and sk >= 12.0 and sr < 0.88 and ts >= 1:
                        new_nm = "Chân rẽ"
                # B5: Inline coaxial straight rect labeled Chân rẽ -> Duct
                elif gnm == "Chân rẽ" and crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.92 and arc < 0.05 and ts == 0 and coax == 1 and ovh <= 1.38 and asp >= 1.4:
                    new_nm = "Duct"

            if new_nm != gnm:
                changes[f"{'vw' if is_vw else 'gt'}:{gnm}->{new_nm}"] += 1
                o["shape_name"] = new_nm
                changed_polys.append((o, f"{gnm}->{new_nm}", gi, gp))
                if len(samples) < 3:
                    samples.append((st, gi, f"{gnm}->{new_nm}", list(gp.bounds)))
            new_gt.append(o)
    else:
        new_gt = gt
        changed_polys = []

    Path(gt_out).write_text(json.dumps(new_gt, ensure_ascii=False), encoding="utf-8")

    # Sync ocls in npz only for changed objects if any, else hardlink!
    if Path(npz_out).exists():
        Path(npz_out).unlink()
    if changed_polys and "ocls" in d:
        ch_objs = [q[0] for q in changed_polys]
        ccls, cinst, _ = assign_objects(segs, ch_objs, y, by_edge=True)
        ocls = d["ocls"].copy()
        m_upd = (cinst >= 0) & (ccls > 0) & y
        ocls[m_upd] = ccls[m_upd]
        d["ocls"] = ocls
        np.savez_compressed(npz_out, **d)
    else:
        try:
            os.link(npz_in, npz_out)
        except OSError:
            shutil.copy2(npz_in, npz_out)

    return st, changes, samples


def build_pack(src_name: str, dst_name: str):
    src = ROOT / "datasets" / src_name
    dst = ROOT / "datasets" / dst_name
    (dst / "npz").mkdir(parents=True, exist_ok=True)
    (dst / "gt").mkdir(parents=True, exist_ok=True)
    for fn in ("pages.json", "names.json"):
        shutil.copy2(src / fn, dst / fn)
    rows = json.loads((src / "pages.json").read_text(encoding="utf-8"))
    jobs = [
        (r["stem"], str(src / "npz" / f"{r['stem']}.npz"), str(src / "gt" / f"{r['stem']}.json"),
         str(dst / "npz" / f"{r['stem']}.npz"), str(dst / "gt" / f"{r['stem']}.json"))
        for r in rows
    ]
    tot_c = Counter()
    all_s = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for st, ch, smp in ex.map(_clean_page, jobs, chunksize=1):
            tot_c += ch
            all_s.extend(smp)
    summary = {"source": src_name, "dest": dst_name, "pages": len(rows), "changes": dict(tot_c), "samples": all_s[:25]}
    (dst / "bim_clean_summary_v6.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {dst_name} ({len(rows)} pages): {dict(tot_c)}")
    return summary


if __name__ == "__main__":
    t0 = time.time()
    build_pack("score_pack_v5_all", "score_pack_v6_all")
    build_pack("score_pack_v5_val", "score_pack_v6_val")
    print(f"Done BIM v6 build in {time.time()-t0:.1f}s")
