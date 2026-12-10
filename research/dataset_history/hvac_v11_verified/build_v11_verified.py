"""Build `datasets/e13_v10_verified` + `datasets/score_pack_v11_verified` + Colab ZIP from frozen `e13_v9_verified`.

Applies all verified Round-3 GT fixes deterministically (zero mutation of frozen `e13_v9_verified` /
`score_pack_v10_verified`), recompiles per-stroke targets (`label`, `ocls`, `oinst`, `octr`, `pc_*`) on
every modified page, asserts 0 mismatches across all 201/201 pages, and archives `v11_verified_changelog.json`
in `research/dataset_history/hvac_v11_verified/` per `AGENTS.md` Rule 0.4.

Usage:
    py -3.12 research/dataset_history/hvac_v11_verified/build_v11_verified.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import shapely
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import openstroke.hvac_faces as hf
import openstroke.hvac_micro as hm
from openstroke.data import load_page
from openstroke.objects import HVAC_CLASSES, HVAC_TO_OBJ8, MIENG_GIO_CLS, assign_objects, class_of as hvac_class_of
from openstroke.relabel import STYLE_KEYS, object_strokes, page_segments_of

SRC_V9 = ROOT / "datasets" / "e13_v9_verified"
SRC_SP10 = ROOT / "datasets" / "score_pack_v10_verified"
OUT_V10 = ROOT / "datasets" / "e13_v10_verified"
OUT_SP11 = ROOT / "datasets" / "score_pack_v11_verified"
ZIP_OUT = ROOT / "datasets" / "openstroke_hvac_v10_verified_data.zip"

HIST_V10 = ROOT / "research" / "dataset_history" / "hvac_v10_verified"
HIST_V11 = ROOT / "research" / "dataset_history" / "hvac_v11_verified"

# 10 user-confirmed Train GT noise objects (Round-3 drop_ok, gt_iou=1.0)
CONFIRMED_DELETE_IDS = (
    "DUCT_051",
    "DUCT_052",
    "DUCT_053",
    "DUCT_054",
    "DUCT_055",
    "ELBOW_064",
    "ELBOW_065",
    "ELBOW_066",
    "ELBOW_067",
    "REDUCER_104",
)

# User-confirmed class relabels
CONFIRMED_RELABEL = {
    "REDUCER_105": "Concentric Reducer vuông tròn",
}


def _dedup_verts(verts: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in verts:
        x, y = round(float(pt[0]), 2), round(float(pt[1]), 2)
        if not out or abs(x - out[-1][0]) > 1e-3 or abs(y - out[-1][1]) > 1e-3:
            out.append([x, y])
    if len(out) >= 2 and abs(out[0][0] - out[-1][0]) <= 1e-3 and abs(out[0][1] - out[-1][1]) <= 1e-3:
        out.pop()
    return out


def _poly_key(verts: list[list[float]]) -> tuple[int, float, float, float, float]:
    arr = np.asarray(verts, dtype=np.float64)
    return (
        len(arr),
        round(float(arr[:, 0].min()), 1),
        round(float(arr[:, 1].min()), 1),
        round(float(arr[:, 0].max()), 1),
        round(float(arr[:, 1].max()), 1),
    )


def _same_geom(va: list[list[float]], vb: list[list[float]], tol: float = 0.05) -> bool:
    if len(va) != len(vb) or not va:
        return False
    a = np.asarray(va, dtype=np.float64)
    b = np.asarray(vb, dtype=np.float64)
    if np.all(np.abs(a - b) <= tol):
        return True
    pa = shapely.make_valid(Polygon(a))
    pb = shapely.make_valid(Polygon(b))
    if pa.is_empty or pb.is_empty:
        return False
    ia = float(pa.intersection(pb).area)
    ua = float(pa.area) + float(pb.area) - ia
    return ua > 0 and (ia / ua) >= 0.995


def _wall_objs(objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        o for o in objs
        if 1 <= hvac_class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS
        and len(o.get("vertices") or []) >= 3
    ]


def _load_gt_list(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("objects") or []), raw
    return list(raw), None


def _save_gt_list(path: Path, objs: list[dict[str, Any]], wrapper: dict[str, Any] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**wrapper, "objects": objs} if wrapper is not None else objs
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _compile_modified_page(
    stem: str,
    src_npz: Path,
    old_objs: list[dict[str, Any]],
    new_objs: list[dict[str, Any]],
    dst_npz: Path,
) -> dict[str, Any]:
    """Recompile per-stroke training targets (`label`, `ocls`, `oinst`, `octr`, `pc_*`) on a modified page.

    Preserves 100% of audited strokes on untouched wall polygons, returns deleted objects' exclusive
    strokes cleanly to `label=0`, and compiles newly added / merged / extended polygons via
    `object_strokes("hvac", ...)` + interior arc retention.
    """
    exp_wall = _wall_objs(old_objs)
    cur_wall = _wall_objs(new_objs)

    exp_by_key: dict[tuple, list[int]] = {}
    for ei, o in enumerate(exp_wall):
        exp_by_key.setdefault(_poly_key(o["vertices"]), []).append(ei)

    used_exp: set[int] = set()
    unchanged: dict[int, int] = {}
    renamed = 0
    for ci, o in enumerate(cur_wall):
        matched_ei = None
        for ei in exp_by_key.get(_poly_key(o["vertices"]), []):
            if ei not in used_exp and _same_geom(exp_wall[ei]["vertices"], o["vertices"]):
                matched_ei = ei
                break
        if matched_ei is not None:
            used_exp.add(matched_ei)
            unchanged[matched_ei] = ci
            if str(exp_wall[matched_ei].get("shape_name") or "").strip() != str(o.get("shape_name") or "").strip():
                renamed += 1

    unchanged_cur_set = set(unchanged.values())
    new_or_edited = [ci for ci in range(len(cur_wall)) if ci not in unchanged_cur_set]

    with np.load(src_npz, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
        segs = page_segments_of(z)
        attrs = {k: z[k] for k in (*STYLE_KEYS, "op_counts") if k in z.files}
        length = z["length"].astype(np.float64)
        prev_label = z["label"].astype(np.uint8)
        prev_ocls = z["ocls"].astype(np.int8)
        prev_oinst = z["oinst"].astype(np.int32)

    n = len(length)
    prev_true = prev_label > 0
    label = np.zeros(n, dtype=np.uint8)
    oinst = np.full(n, -1, dtype=np.int32)
    ocls = np.zeros(n, dtype=np.int8)
    octr = np.zeros((n, 2), dtype=np.float32)

    geo = lambda objs: [{"shape_name": "Duct", "vertices": o["vertices"]} for o in objs]

    if not new_or_edited and len(exp_wall) == len(unchanged) and renamed == 0:
        # Only non-wall objects (e.g. Miệng gió) were added/changed -> wall targets identical!
        label = prev_label.copy()
        ocls = prev_ocls.copy()
        oinst = prev_oinst.copy()
        octr = arrays["octr"].astype(np.float32).copy()
    else:
        # 1. Preserve audited strokes of untouched wall objects directly via existing oinst (with fallback assign)
        use_prev_inst = (
            len(exp_wall) > 0
            and int(prev_oinst.max()) < len(exp_wall)
            and np.any(prev_oinst >= 0)
        )
        if use_prev_inst:
            inst_e = prev_oinst
        elif exp_wall and prev_true.any():
            inst_e = assign_objects(segs, geo(exp_wall), prev_true, by_edge=True)[1]
        else:
            inst_e = np.full(n, -1, dtype=np.int32)

        for ei, ci in unchanged.items():
            m = prev_true & (inst_e == ei)
            if m.any():
                label[m] = 1
                oinst[m] = ci
                ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])

        # 2. Compile newly added / merged / extended polygons
        if new_or_edited:
            lab = object_strokes("hvac", geo(cur_wall), segs, attrs, length) & (label == 0)
            if lab.any():
                _, inst_n, _ = assign_objects(segs, geo(cur_wall), lab, by_edge=True)
                for ci in new_or_edited:
                    m = lab & (inst_n == ci)
                    if m.any():
                        label[m] = 1
                        oinst[m] = ci
                        ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])

            # Retain prior positive strokes lying inside merged / extended polygons
            if prev_true.any():
                seg = segs.seg
                mid = 0.5 * (seg[:, :2] + seg[:, 2:])
                sl = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
                tot = np.bincount(segs.owner, weights=sl, minlength=n)
                for ci in new_or_edited:
                    poly = shapely.make_valid(Polygon(np.asarray(cur_wall[ci]["vertices"], dtype=np.float64))).buffer(1.0)
                    ins = np.bincount(segs.owner, weights=sl * shapely.contains_xy(poly, mid[:, 0], mid[:, 1]), minlength=n)
                    m = prev_true & (label == 0) & (ins >= 0.55 * np.maximum(tot, 1e-9))
                    if m.any():
                        label[m] = 1
                        oinst[m] = ci
                        ocls[m] = hvac_class_of(cur_wall[ci]["shape_name"])

        # 3. Recompute object centroids for all assigned strokes
        for ci, o in enumerate(cur_wall):
            m = oinst == ci
            if not m.any():
                continue
            vs = np.asarray(o["vertices"], dtype=np.float64)
            poly = shapely.make_valid(Polygon(vs))
            c = poly.centroid if not poly.is_empty else shapely.Point(vs.mean(axis=0))
            octr[m, 0] = float(c.x)
            octr[m, 1] = float(c.y)

        # 4. Sync piece targets cleanly if present on this page
        if "pc_shape" in arrays and "pc_inst" in arrays and "pc_cls" in arrays:
            sh = arrays["pc_shape"].astype(np.int64)
            old_pc_inst = arrays["pc_inst"].astype(np.int32)
            new_pc_inst = oinst[sh].astype(arrays["pc_inst"].dtype)
            new_pc_cls = arrays["pc_cls"].copy()
            new_pc_fg = arrays["pc_fg"].copy() if "pc_fg" in arrays else None
            # Remap untouched/changed strokes
            chg_p = (old_pc_inst != new_pc_inst) | (ocls[sh] != prev_ocls[sh])
            if chg_p.any():
                new_pc_cls[chg_p] = ocls[sh[chg_p]].astype(new_pc_cls.dtype)
                if new_pc_fg is not None:
                    new_pc_fg[chg_p] = label[sh[chg_p]].astype(new_pc_fg.dtype)
                arrays["pc_inst"] = new_pc_inst
                arrays["pc_cls"] = new_pc_cls
                if new_pc_fg is not None:
                    arrays["pc_fg"] = new_pc_fg

    arrays["label"] = label
    arrays["ocls"] = ocls
    arrays["oinst"] = oinst
    arrays["octr"] = octr

    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dst_npz)

    return {
        "stem": stem,
        "wall_before": len(exp_wall),
        "wall_after": len(cur_wall),
        "unchanged": len(unchanged),
        "renamed": renamed,
        "new_or_edited": len(new_or_edited),
        "deleted_wall": len(exp_wall) - len(unchanged),
        "true_shapes_before": int(prev_true.sum()),
        "true_shapes_after": int((label > 0).sum()),
        "ocls_changed_shapes": int((ocls != prev_ocls).sum()),
    }


def verify_dir(npz_dir: Path, gt_dir: Path, label: str) -> int:
    mm_objs = 0
    mm_pages = 0
    oob_pages = 0
    npzs = sorted(p for p in npz_dir.glob("*.npz") if not p.name.startswith("faces_"))
    for npzf in npzs:
        objs, _ = _load_gt_list(gt_dir / f"{npzf.stem}.json")
        cur_wall = _wall_objs(objs)
        with np.load(npzf, allow_pickle=True) as z:
            ocls = z["ocls"].astype(np.int64)
            oinst = z["oinst"].astype(np.int64)
        if len(oinst) and int(oinst.max()) >= len(cur_wall):
            oob_pages += 1
        pm = 0
        for ci, o in enumerate(cur_wall):
            want = int(hvac_class_of(str(o.get("shape_name") or "")))
            m = oinst == ci
            if m.any() and not np.all(ocls[m] == want):
                pm += 1
        if pm:
            mm_pages += 1
            mm_objs += pm
    print(f"[VERIFY {label}] {len(npzs)} pages -> ocls_mismatches={mm_objs} ({mm_pages} pages), oinst_oob={oob_pages}")
    return mm_objs + oob_pages


def main() -> None:
    t0 = time.perf_counter()
    assert SRC_V9.is_dir(), f"Missing frozen source {SRC_V9}"
    assert SRC_SP10.is_dir(), f"Missing frozen source {SRC_SP10}"

    raw_c = json.loads((HIST_V10 / "review_round3_raw_closed_cases.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in (raw_c["cases"] if isinstance(raw_c, dict) else raw_c)}
    additions = json.loads((HIST_V11 / "v11_verified_additions.json").read_text(encoding="utf-8"))

    # Group deletions, relabels, additions by page
    del_by_page: dict[str, list[dict[str, Any]]] = {}
    for cid in CONFIRMED_DELETE_IDS:
        c = cases[cid]
        del_by_page.setdefault(c["page"], []).append(c)

    rel_by_page: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for cid, new_cls in CONFIRMED_RELABEL.items():
        c = cases[cid]
        rel_by_page.setdefault(c["page"], []).append((c, new_cls))

    add_by_page: dict[str, list[dict[str, Any]]] = {}
    for rec in additions:
        add_by_page.setdefault(rec["page"], []).append(rec)

    # Clean output directories before fresh build
    if OUT_V10.exists():
        shutil.rmtree(OUT_V10)
    if OUT_SP11.exists():
        shutil.rmtree(OUT_SP11)
    (OUT_V10 / "gt").mkdir(parents=True, exist_ok=True)
    (OUT_SP11 / "gt").mkdir(parents=True, exist_ok=True)
    (OUT_SP11 / "npz").mkdir(parents=True, exist_ok=True)

    # Copy metadata files cleanly
    for mf in ("folds.json", "folds_gt20.json", "manifest.json"):
        shutil.copy2(SRC_V9 / mf, OUT_V10 / mf)
    if (SRC_SP10 / "pages.json").exists():
        shutil.copy2(SRC_SP10 / "pages.json", OUT_SP11 / "pages.json")

    gt_files = sorted((SRC_V9 / "gt").glob("*.json"))
    changelog: list[dict[str, Any]] = []
    stats = Counter()
    modified_pages: list[str] = []

    for gtf in gt_files:
        st = gtf.stem
        old_objs, wrapper = _load_gt_list(gtf)
        new_objs = [dict(o) for o in old_objs]
        page_events: list[dict[str, Any]] = []

        # --- Step 1: Delete user-confirmed Train GT noise objects ---
        if st in del_by_page:
            to_remove: set[int] = set()
            for c in del_by_page[st]:
                b = box(*c["bounds"])
                want_cls = str(c.get("gt_cls") or "")
                best_i = None
                best_iou = 0.0
                for idx, o in enumerate(new_objs):
                    if idx in to_remove or str(o.get("shape_name") or "") != want_cls:
                        continue
                    v = o.get("vertices") or []
                    if len(v) < 3:
                        continue
                    p = Polygon(v).buffer(0)
                    if p.area <= 0 or not p.intersects(b):
                        continue
                    ia = float(p.intersection(b).area)
                    iou = ia / max(float(p.area) + float(b.area) - ia, 1e-9)
                    ioa = ia / max(min(float(p.area), float(b.area)), 1e-9)
                    if ioa >= 0.90 and iou >= 0.45 and abs(p.area - float(c["area"])) <= max(2.0, 0.25 * float(c["area"])):
                        if iou > best_iou:
                            best_iou = iou
                            best_i = idx
                assert best_i is not None, f"Could not match deletion {c['id']} on {st}"
                to_remove.add(best_i)
                page_events.append({
                    "action": "delete_noise",
                    "source_id": c["id"],
                    "old_idx": best_i,
                    "shape_name": new_objs[best_i]["shape_name"],
                    "area": round(float(Polygon(new_objs[best_i]["vertices"]).area), 2),
                })
                stats["deleted_noise"] += 1
            new_objs = [o for idx, o in enumerate(new_objs) if idx not in to_remove]

        # --- Step 2: Relabel user-confirmed class corrections ---
        if st in rel_by_page:
            for c, new_cls in rel_by_page[st]:
                b = box(*c["bounds"])
                want_old = str(c.get("gt_cls") or "")
                best_i = None
                best_iou = 0.0
                for idx, o in enumerate(new_objs):
                    if str(o.get("shape_name") or "") != want_old:
                        continue
                    v = o.get("vertices") or []
                    if len(v) < 3:
                        continue
                    p = Polygon(v).buffer(0)
                    if p.area <= 0 or not p.intersects(b):
                        continue
                    ia = float(p.intersection(b).area)
                    iou = ia / max(float(p.area) + float(b.area) - ia, 1e-9)
                    ioa = ia / max(min(float(p.area), float(b.area)), 1e-9)
                    if ioa >= 0.90 and iou >= 0.40 and abs(p.area - float(c["area"])) <= max(1.0, 0.25 * float(c["area"])):
                        if iou > best_iou:
                            best_iou = iou
                            best_i = idx
                assert best_i is not None, f"Could not match relabel {c['id']} on {st}"
                old_sn = new_objs[best_i]["shape_name"]
                new_objs[best_i]["shape_name"] = new_cls
                page_events.append({
                    "action": "relabel",
                    "source_id": c["id"],
                    "old_cls": old_sn,
                    "new_cls": new_cls,
                    "area": round(float(Polygon(new_objs[best_i]["vertices"]).area), 2),
                })
                stats["relabeled"] += 1

        # --- Step 3: Merge split half-triangle Elbow vuông pairs (verified 34/34 across 201 pages) ---
        ev_idxs = [
            (idx, Polygon(o["vertices"]).buffer(0))
            for idx, o in enumerate(new_objs)
            if str(o.get("shape_name") or "") == "Elbow vuông" and len(o.get("vertices") or []) >= 3
        ]
        ev_idxs = [(idx, p) for idx, p in ev_idxs if p.geom_type == "Polygon" and p.area > 0]
        used_ev: set[int] = set()
        merged_ev_adds: list[dict[str, Any]] = []
        for a_i in range(len(ev_idxs)):
            gi1, p1 = ev_idxs[a_i]
            if gi1 in used_ev:
                continue
            ls1, ss1, _ = hf._mrr_axes(p1)
            rf1 = float(p1.area) / max(ls1 * ss1, 1e-9)
            if rf1 > 0.65:
                continue
            for b_i in range(a_i + 1, len(ev_idxs)):
                gi2, p2 = ev_idxs[b_i]
                if gi2 in used_ev:
                    continue
                if not p1.buffer(0.8).intersects(p2):
                    continue
                sh = float(p1.exterior.intersection(p2.exterior.buffer(0.75, quad_segs=2)).length)
                if sh < 3.0:
                    continue
                ar = min(float(p1.area), float(p2.area)) / max(float(p1.area), float(p2.area))
                if ar < 0.85:
                    continue
                ls2, ss2, _ = hf._mrr_axes(p2)
                rf2 = float(p2.area) / max(ls2 * ss2, 1e-9)
                if rf2 > 0.65:
                    continue
                u = p1.union(p2).buffer(0)
                if u.geom_type != "Polygon" or u.area <= 0:
                    continue
                lsu, ssu, _ = hf._mrr_axes(u)
                rfu = float(u.area) / max(lsu * ssu, 1e-9)
                if rfu >= 0.95:
                    u_simp = shapely.simplify(u, 0.15, preserve_topology=True)
                    if u_simp.geom_type != "Polygon" or u_simp.area < 0.95 * u.area:
                        u_simp = u
                    vs = _dedup_verts(np.asarray(u_simp.exterior.coords)[:-1].tolist())
                    used_ev.add(gi1)
                    used_ev.add(gi2)
                    merged_ev_adds.append({"shape_name": "Elbow vuông", "vertices": vs})
                    page_events.append({
                        "action": "merge_split_elbow_vuong",
                        "areas_before": [round(float(p1.area), 1), round(float(p2.area), 1)],
                        "area_after": round(float(u_simp.area), 1),
                        "rfu": round(rfu, 3),
                    })
                    stats["merged_split_ev_pairs"] += 1
                    break
        if used_ev:
            new_objs = [o for idx, o in enumerate(new_objs) if idx not in used_ev] + merged_ev_adds

        # --- Step 4: Add user-confirmed missing Val-13 CAD objects ---
        if st in add_by_page:
            for rec in add_by_page[st]:
                vs = _dedup_verts(rec["vertices"])
                pa = Polygon(vs).buffer(0)
                # Guard against accidental duplicate
                dup = False
                for o in new_objs:
                    if str(o.get("shape_name") or "") != rec["shape_name"]:
                        continue
                    v0 = o.get("vertices") or []
                    if len(v0) < 3:
                        continue
                    p0 = Polygon(v0).buffer(0)
                    if p0.area > 0 and pa.intersects(p0):
                        ia = float(pa.intersection(p0).area)
                        if ia / max(float(pa.area) + float(p0.area) - ia, 1e-9) >= 0.70:
                            dup = True
                            break
                assert not dup, f"Duplicate addition {rec['source_id']} on {st}"
                new_objs.append({"shape_name": rec["shape_name"], "vertices": vs})
                page_events.append({
                    "action": "add_missing_cad",
                    "source_id": rec["source_id"],
                    "shape_name": rec["shape_name"],
                    "area": round(float(pa.area), 2),
                })
                stats["added_cad"] += 1

        # --- Step 5: Extend vw_f4afa52daee9_p0004 branch Ducts flush to Chân rẽ vuông tròn ---
        if st == "vw_f4afa52daee9_p0004":
            with np.load(SRC_V9 / f"{st}.npz", allow_pickle=True) as zf:
                d_f4 = {k: zf[k] for k in ("segments", "shape_offsets", "label") if k in zf.files}
            sg_f4 = page_segments_of(d_f4)
            pk_f4 = d_f4["label"] > 0
            wall_idxs = [i for i, o in enumerate(new_objs) if 1 <= hvac_class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS and len(o.get("vertices") or []) >= 3]
            wall_polys = [Polygon(new_objs[i]["vertices"]).buffer(0) for i in wall_idxs]
            ext_polys, n_ext = hm.bridge_thin_end_flanges(wall_polys, sg_f4, pk_f4)
            if n_ext > 0:
                cr_polys = [
                    Polygon(o["vertices"]).buffer(0)
                    for o in new_objs
                    if str(o.get("shape_name") or "").startswith("Chân rẽ") and len(o.get("vertices") or []) >= 3
                ]
                ext_arr = np.asarray(ext_polys, dtype=object)
                ext_tree = shapely.STRtree(ext_arr)
                for loc_i, orig_p in enumerate(wall_polys):
                    oi = wall_idxs[loc_i]
                    if str(new_objs[oi].get("shape_name") or "") != "Duct":
                        continue
                    best_np = None
                    for ei in ext_tree.query(orig_p, predicate="intersects").tolist():
                        np_cand = ext_polys[int(ei)]
                        if np_cand.area <= orig_p.area + 0.5 or np_cand.area > 1.35 * orig_p.area:
                            continue
                        if float(orig_p.intersection(np_cand).area) >= 0.95 * float(orig_p.area):
                            if best_np is None or np_cand.area > best_np.area:
                                best_np = np_cand
                    if best_np is None:
                        continue
                    # Confirm extension bridges onto an adjacent Chân rẽ
                    if not any(best_np.buffer(0.4, quad_segs=2).intersects(cp) for cp in cr_polys):
                        continue
                    new_objs[oi]["vertices"] = _dedup_verts(np.asarray(best_np.exterior.coords)[:-1].tolist())
                    page_events.append({
                        "action": "extend_duct_to_chanre",
                        "obj_idx": oi,
                        "area_before": round(float(orig_p.area), 1),
                        "area_after": round(float(best_np.area), 1),
                    })
                    stats["extended_f4af_ducts"] += 1

        # Save gt/*.json in both output datasets
        _save_gt_list(OUT_V10 / "gt" / f"{st}.json", new_objs, wrapper)
        _save_gt_list(OUT_SP11 / "gt" / f"{st}.json", new_objs, wrapper)

        src_npz = SRC_V9 / f"{st}.npz"
        dst_v10_npz = OUT_V10 / f"{st}.npz"
        dst_sp11_npz = OUT_SP11 / "npz" / f"{st}.npz"

        if page_events:
            modified_pages.append(st)
            comp = _compile_modified_page(st, src_npz, old_objs, new_objs, dst_v10_npz)
            _link_or_copy(dst_v10_npz, dst_sp11_npz)
            changelog.append({"page": st, "events": page_events, "compile": comp})
            print(f"  [MOD] {st:24s}: {len(page_events):2d} edits | wall {comp['wall_before']}->{comp['wall_after']} | true_sh {comp['true_shapes_before']}->{comp['true_shapes_after']}", flush=True)
        else:
            # Untouched page: copy cleanly from frozen v9 so v9 stays decoupled, link sp11 to v10
            shutil.copy2(src_npz, dst_v10_npz)
            _link_or_copy(dst_v10_npz, dst_sp11_npz)

    # Verify 0 mismatches across ALL 201/201 pages
    m1 = verify_dir(OUT_V10, OUT_V10 / "gt", "e13_v10_verified")
    m2 = verify_dir(OUT_SP11 / "npz", OUT_SP11 / "gt", "score_pack_v11_verified/npz")
    assert m1 == 0 and m2 == 0, f"Verification failed: {m1}, {m2}"

    # Verify openstroke.data.load_page(..., no_layers=True) on modified pages
    with tempfile.TemporaryDirectory(prefix="v11_load_") as td:
        cache_d = Path(td)
        for st in modified_pages[:5]:
            pg = load_page(OUT_V10, st, "hvac", cache_d, no_layers=True)
            assert len(pg.label) > 0 and pg.ocls is not None and len(pg.ocls) == len(pg.label)
    print(f"[LOAD_PAGE OK] Verified openstroke.data.load_page(..., no_layers=True) on {min(5, len(modified_pages))} modified pages.")

    # Save changelog in repo + both datasets
    ch_obj = {
        "version": "hvac_v11_verified / e13_v10_verified",
        "source": "e13_v9_verified / score_pack_v10_verified",
        "total_pages": len(gt_files),
        "modified_pages": len(modified_pages),
        "summary": dict(stats),
        "pages": changelog,
    }
    ch_text = json.dumps(ch_obj, indent=2, ensure_ascii=False)
    for dst_ch in (
        HIST_V11 / "v11_verified_changelog.json",
        OUT_V10 / "v11_verified_changelog.json",
        OUT_SP11 / "v11_verified_changelog.json",
    ):
        dst_ch.write_text(ch_text, encoding="utf-8")

    # Build Colab ZIP cleanly (exact 406-file layout: 4 meta + 201 npz + 201 gt)
    t_zip = time.perf_counter()
    tmp_zip = ZIP_OUT.with_suffix(".tmp.zip")
    meta_files = ["folds.json", "folds_gt20.json", "manifest.json", "v11_verified_changelog.json"]
    npz_files = sorted(p for p in OUT_V10.glob("*.npz") if not p.name.startswith("faces_"))
    gt_out = sorted((OUT_V10 / "gt").glob("*.json"))
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for mf in meta_files:
            p = OUT_V10 / mf
            assert p.exists(), f"Missing metadata file {p}"
            zf.write(p, arcname=f"e13_v10_verified/{mf}")
        for p in npz_files:
            zf.write(p, arcname=f"e13_v10_verified/{p.name}")
        for p in gt_out:
            zf.write(p, arcname=f"e13_v10_verified/gt/{p.name}")

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
        n_entries = len(zf.namelist())

    tmp_zip.replace(ZIP_OUT)
    print(f"\n[BUILD v11_verified COMPLETE in {time.perf_counter()-t0:.1f}s]")
    print(f"  modified_pages={len(modified_pages)}/{len(gt_files)} | summary={dict(stats)}")
    print(f"  ZIP={ZIP_OUT} ({n_entries} files, {ZIP_OUT.stat().st_size/1e6:.2f} MB, testzip=None, zip={time.perf_counter()-t_zip:.1f}s)")


if __name__ == "__main__":
    main()
