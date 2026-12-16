"""Stage 1 + Stage 2 of Code-Detect -> Close-Up Vision-Verify Pipeline across ALL 201 HVAC pages.

1. Scans EVERY object on ALL 201 pages (`datasets/score_pack_v8_clean`) using 12 workers for ALL
   geometric / topological / interior-stroke anomalies (A1-A7).
2. Saves exact manifest `datasets/closeup_audit/anomalies.json` (with per-category counts).
3. With `--render`, renders tight 3x3 close-up real-PDF contact sheets (600x600 px per object!)
   using AI_Takeoff's PyMuPDF venv so vision agents inspect EVERY flagged object at razor-sharp zoom!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from openstroke.objects import class_of as hvac_class_of
from tools.clean_hvac_gt import (
    _ang_diff_180,
    _build_topology,
    _clean_poly,
    _geom_info,
    _has_interior_turning_vanes_or_miter,
    _trapezoid_v_triangle,
)

PACK = ROOT / "datasets" / "score_pack_v8_clean"
OUT_DIR = ROOT / "datasets" / "closeup_audit"


def _load_prev_keep_keys(prev_dir: Path | None) -> set[tuple[str, float, float, str]]:
    """Build (stem, cx1, cy1, cur) keys for objects explicitly marked KEEP in a prior close-up round."""
    if prev_dir is None or not (prev_dir / "sheets_manifest.json").is_file():
        return set()
    man = json.loads((prev_dir / "sheets_manifest.json").read_text(encoding="utf-8"))
    dec_dir = prev_dir / "decisions"
    anoms_p = prev_dir / "anomalies.json"
    bounds_by_key: dict[tuple[str, int], list[float]] = {}
    if anoms_p.is_file():
        for a in json.loads(anoms_p.read_text(encoding="utf-8")):
            bounds_by_key[(a["stem"], int(a["id"]))] = a["bounds"]
    kept: set[tuple[str, float, float, str]] = set()
    for s in man:
        fp = dec_dir / f"sheet_{int(s['sheet_id']):04d}.json"
        if not fp.is_file():
            continue
        try:
            dm = {int(d["slot"]): d for d in (json.loads(fp.read_text(encoding="utf-8")).get("decisions") or [])}
        except Exception:
            continue
        for it in s["items"]:
            d = dm.get(int(it["slot"]))
            if d and str(d.get("action") or "").strip().upper() == "KEEP":
                b = bounds_by_key.get((it["stem"], int(it["id"])))
                if b:
                    cx = round(0.5 * (b[0] + b[2]), 1)
                    cy = round(0.5 * (b[1] + b[3]), 1)
                    kept.add((it["stem"], cx, cy, str(it["cur"])))
    return kept


def _scan_page(rec: dict[str, Any]) -> list[dict[str, Any]]:
    stem = rec["stem"]
    split = str(rec.get("split") or "train")
    is_gt = not stem.startswith("vw_")
    gt_path = PACK / "gt" / f"{stem}.json"
    npz_path = PACK / "npz" / f"{stem}.npz"
    objs = json.loads(gt_path.read_text(encoding="utf-8"))
    if not objs:
        return []

    polys: list[Polygon] = []
    names: list[str] = []
    orig_ids: list[int] = []
    for i, o in enumerate(objs):
        p = _clean_poly(o.get("vertices"))
        if p is None:
            continue
        polys.append(p)
        names.append(str(o.get("shape_name") or "").strip())
        orig_ids.append(i)

    ginfos = [_geom_info(p) for p in polys]
    topo = _build_topology(polys, names, ginfos)

    # Load CAD segments from .npz for A8/A9 curve rules + A10/A11/A12 interior stroke rules
    curved_tree = None
    c_lines = None
    all_seg = None
    all_w = None
    all_cur = None
    all_lines = None
    all_tree = None
    if npz_path.is_file():
        z = np.load(npz_path, allow_pickle=False)
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        op = z["op_counts"] if "op_counts" in z else np.zeros((len(off) - 1, 4), np.int32)
        sw_raw = z["width"] if "width" in z else np.zeros(len(off) - 1, np.float32)
        sw_raw = np.nan_to_num(sw_raw.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        shp_of = np.repeat(np.arange(len(off) - 1, dtype=np.int64), np.diff(off))
        is_c = (op[shp_of, 1] > 0) if (op.ndim == 2 and op.shape[1] >= 2) else np.zeros(len(seg), bool)
        if len(seg):
            all_seg = seg
            all_w = sw_raw[shp_of]
            all_cur = is_c
            all_lines = shapely.linestrings(seg.reshape(-1, 2, 2))
            all_tree = STRtree(all_lines)
        if is_c.any():
            c_seg = seg[is_c]
            c_lines = shapely.linestrings(c_seg.reshape(-1, 2, 2))
            curved_tree = STRtree(c_lines)

    # Check non-X overlaps once
    ptree = STRtree(polys)
    ov_flag: dict[int, str] = {}
    for i, (p, g) in enumerate(zip(polys, ginfos)):
        ai = g["area"]
        for j in ptree.query(p, predicate="intersects"):
            j = int(j)
            if j <= i:
                continue
            aj = ginfos[j]["area"]
            ia = float(p.intersection(polys[j]).area)
            ma = min(ai, aj)
            if ia >= 0.35 * ma:
                ci, cj = hvac_class_of(names[i]), hvac_class_of(names[j])
                is_x = (ci == 1 and cj == 1 and _ang_diff_180(g["axis_ang"], ginfos[j]["axis_ang"]) >= 60.0 and ia < 0.78 * ma)
                if not is_x:
                    sm = i if ai <= aj else j
                    bg = j if ai <= aj else i
                    ov_flag[sm] = f"OVERLAP({ia/ma:.2f} in {names[bg]})"

    # Compute page median duct width
    dws = [g["ss"] for nm, g in zip(names, ginfos) if hvac_class_of(nm) == 1 and g["ss"] >= 2.0]
    med_dw = float(np.median(dws)) if dws else 8.0

    flagged: list[dict[str, Any]] = []
    for k, (oid, nm, p, g, t) in enumerate(zip(orig_ids, names, polys, ginfos, topo)):
        c = hvac_class_of(nm)
        reasons: list[str] = []
        prio = 3  # 1 = highest priority (almost certainly wrong), 2 = suspicious, 3 = borderline

        # A1: Non-rectangular Duct (catches doc 632 id 27/291/516, doc 470 id 183, curved elbows, trapezoids, darts!)
        if c == 1:
            if not g["is_rect"]:
                if g["is_trap"] and g["sk"] >= 5.0:
                    reasons.append(f"A1_DUCT_TRAP(sr={g['sr']:.2f},sk={g['sk']:.0f})")
                    prio = 1
                elif g["hf"] < 0.94 or g["rf"] < 0.85 or g["has_curve"]:
                    reasons.append(f"A1_DUCT_NONRECT(rf={g['rf']:.2f},hf={g['hf']:.2f},nv={g['nv']})")
                    prio = 1
                elif g["rf"] < 0.965:
                    reasons.append(f"A1_DUCT_SLIGHT_NONRECT(rf={g['rf']:.2f},nv={g['nv']})")
                    prio = 2
            # A5a: Isolated Duct (0 neighbours!) or micro thin collar sliver
            if len(t["nbs"]) == 0:
                reasons.append(f"A5_DUCT_ISO(a={g['area']:.1f},ss={g['ss']:.1f})")
                prio = min(prio, 1 if g["area"] < 40.0 else 2)
            elif g["ss"] < min(1.5, 0.22 * med_dw) and g["area"] < 12.0 and not t["coax"]:
                reasons.append(f"A5_DUCT_TINY_SLIVER(a={g['area']:.1f},ss={g['ss']:.1f})")
                prio = min(prio, 2)

        # A2: Rectangular non-Duct (straight rect labeled Elbow / EV / CR / Reducer / Tee)
        elif c in (2, 3, 4, 5, 6, 7, 8, 9):
            if g["is_rect"]:
                if c in (2, 9):
                    reasons.append(f"A2_RECT_{nm}(asp={g['asp']:.2f})")
                    prio = 1
                elif c == 3 and (g["asp"] >= 1.40 or not t["perp_ports"]):
                    reasons.append(f"A2_RECT_EV(asp={g['asp']:.2f},perp={t['perp_ports']})")
                    prio = 1
                elif c in (4, 5) and "vuông tròn" not in nm:
                    reasons.append(f"A2_RECT_RED(asp={g['asp']:.2f})")
                    prio = 1
                elif c == 7 and (not t["wide_on_duct_side"] or g["area"] >= 45.0):
                    reasons.append(f"A2_RECT_CR(a={g['area']:.1f},side={t['wide_on_duct_side']})")
                    prio = 1

        # A3: Trapezoid / Chân rẽ / Reducer topology & symmetry conflicts
        if c in (7, 8):  # Chân rẽ / Chân rẽ vuông tròn
            if not t["any_duct_touch"]:
                reasons.append(f"A3_CR_NO_DUCT(nbs={len(t['nbs'])},a={g['area']:.1f})")
                prio = min(prio, 1)
            elif g["is_trap"] and not t["wide_on_duct_side"] and t["wide_nb_n"] == 0 and t["nar_nb_n"] >= 1:
                reasons.append(f"A3_CR_WIDE_FREE_NAR_TOUCH")
                prio = min(prio, 1)
            elif g["is_tri"] or g["has_curve"]:
                reasons.append(f"A3_CR_TRI_OR_CURVE(tri={g['is_tri']},cur={g['has_curve']})")
                prio = min(prio, 1)
        elif c in (4, 5, 6):  # Reducer
            if g["is_trap"] and t["wide_on_duct_side"] and not t["wide_on_duct_end"] and not t["coax"]:
                reasons.append(f"A3_RED_ON_DUCT_SIDE(ovh={t['ovh_max']:.1f})")
                prio = min(prio, 1)
            elif g["is_trap"] and c in (4, 5):
                # Concentric vs Eccentric symmetry check
                want = g["reducer_kind"]
                cur_base = "Concentric Reducer" if nm.startswith("Concentric") else "Eccentric Reducer"
                if want != cur_base:
                    ang_w0 = float(g["angs"][g["wide_e"]])
                    ang_w1 = float(g["angs"][(g["wide_e"] + 1) % 4])
                    if abs(ang_w0 - ang_w1) >= 6.5:
                        reasons.append(f"A3_RED_SYM_MISMATCH(cur={cur_base[:4]},want={want[:4]},da={abs(ang_w0-ang_w1):.0f})")
                        prio = min(prio, 1)
            if len(t["nbs"]) == 0:
                reasons.append(f"A5_RED_ISO(a={g['area']:.1f})")
                prio = min(prio, 2)

        # A4/A6: Elbow / Elbow vuông / Tee weirdness
        if c == 2:  # Elbow
            if g["is_trap"] and g["sk"] >= 5.0:
                reasons.append(f"A6_ELBOW_TRAP(sr={g['sr']:.2f},sk={g['sk']:.0f})")
                prio = min(prio, 1)
            elif not g["has_curve"] and g["rf"] >= 0.86 and g["asp"] <= 1.35:
                reasons.append(f"A4_ELBOW_SQUARE_BOX(rf={g['rf']:.2f},nv={g['nv']})")
                prio = min(prio, 1)
            elif g["asp"] >= 2.0 and not g["has_curve"]:
                reasons.append(f"A6_ELBOW_LONG(asp={g['asp']:.2f},rf={g['rf']:.2f})")
                prio = min(prio, 1)
            elif t["n_distinct_ports"] >= 3 and g["hf"] <= 0.96:
                reasons.append(f"A6_ELBOW_3PORT_TEE(hf={g['hf']:.2f})")
                prio = min(prio, 2)
        elif c == 3:  # Elbow vuông
            if g["has_curve"] and g["rf"] <= 0.86:
                reasons.append(f"A6_EV_CURVED(rf={g['rf']:.2f})")
                prio = min(prio, 1)
            elif g["asp"] >= 1.50:
                reasons.append(f"A6_EV_LONG(asp={g['asp']:.2f})")
                prio = min(prio, 1)
        elif c == 9:  # Tee
            if len(t["nbs"]) <= 1 or g["hf"] >= 0.985:
                reasons.append(f"A6_TEE_SUSPECT(nbs={len(t['nbs'])},hf={g['hf']:.2f})")
                prio = min(prio, 1)

        # A8: User rule — curved Elbow (non-vuông) & Tee MUST have curved arc geometry or curved CAD strokes!
        if c in (2, 9) and not g["has_curve"]:
            has_cad_curve = False
            if curved_tree is not None:
                ebuf = p.exterior.buffer(1.2, quad_segs=2)
                if len(curved_tree.query(ebuf, predicate="intersects")) >= 2:
                    has_cad_curve = True
            if not has_cad_curve:
                if g["nv"] <= 4 or g["rcrn"] >= 2 or g["rf"] >= 0.86:
                    reasons.append(f"A8_{nm}_ALL_STRAIGHT(nv={g['nv']},rc={g['rcrn']},rf={g['rf']:.2f})")
                    prio = min(prio, 1)

        # A9: User symmetric rule — Duct / Reducer / Chân rẽ whose outline actually contains curved CAD arcs!
        if c in (1, 4, 5, 6, 7, 8):
            if g["has_curve"]:
                reasons.append(f"A9_{nm[:4]}_POLY_CURVED(rf={g['rf']:.2f},nv={g['nv']})")
                prio = min(prio, 1)
            elif curved_tree is not None and not g["is_rect"] and g["rf"] < 0.94:
                ebuf = p.exterior.buffer(0.9, quad_segs=2)
                chits = curved_tree.query(ebuf, predicate="intersects")
                if len(chits) >= 3:
                    # Measure curved stroke length lying along polygon exterior (exclude single touching flex duct!)
                    clen = sum(float(shapely.length(shapely.intersection(c_lines[int(h)], ebuf))) for h in chits[:40])
                    cshare = clen / max(float(p.exterior.length), 1e-6)
                    if cshare >= 0.18:
                        reasons.append(f"A9_{nm[:4]}_CAD_CURVED(csh={cshare:.2f},rf={g['rf']:.2f})")
                        prio = min(prio, 1)

        # A10: Duct sitting on L-corner / carrying turning vanes, OR Reducer with nearly constant width
        if c == 1 and g["asp"] <= 1.42 and g["area"] >= 16.0:
            if all_tree is not None and _has_interior_turning_vanes_or_miter(p, g, all_seg, all_cur, all_tree, all_lines):
                reasons.append(f"A10_DUCT_HAS_VANES(asp={g['asp']:.2f},a={g['area']:.0f})")
                prio = min(prio, 1)
            elif t["perp_ports"] and not t["coax"]:
                reasons.append(f"A10_DUCT_L_CORNER(asp={g['asp']:.2f},a={g['area']:.0f})")
                prio = min(prio, 2)
        if c in (4, 5) and "vuông tròn" not in nm and g["is_trap"] and g["sr"] >= 0.92 and not g["is_rect"]:
            reasons.append(f"A10_RED_CONST_WIDTH(sr={g['sr']:.2f})")
            prio = min(prio, 1)

        # A11: Missing 'vuông tròn' suffix when clear CAD V-triangle apex sits inside trapezoid
        if c in (4, 5, 7) and "vuông tròn" not in nm and all_tree is not None and g["nv"] <= 5 and g["area"] >= 6.0:
            has_vt, vt_why = _trapezoid_v_triangle(p, g, all_seg, all_w, all_cur, all_tree, all_lines, strict_apex=True)
            if has_vt and vt_why == "v_apex":
                reasons.append(f"A11_MISSING_VT({nm[:4]})")
                prio = min(prio, 1)

        # A12: Elbow vuông without interior turning vanes/miter AND without perpendicular ports
        if c == 3 and all_tree is not None and not t["perp_ports"]:
            if not _has_interior_turning_vanes_or_miter(p, g, all_seg, all_cur, all_tree, all_lines):
                reasons.append(f"A12_EV_NO_VANES(asp={g['asp']:.2f},a={g['area']:.0f})")
                prio = min(prio, 1)

        # A7: Non-X Overlap
        if k in ov_flag:
            reasons.append(f"A7_{ov_flag[k]}")
            prio = min(prio, 2)

        if reasons:
            flagged.append({
                "stem": stem,
                "split": split,
                "is_gt": is_gt,
                "id": oid,            # 0-based index in gt/<stem>.json
                "sid": oid + 1,       # 1-based source_id in AI_Takeoff Web
                "cur": nm,
                "prio": prio,
                "reasons": reasons,
                "area": round(g["area"], 1),
                "bounds": [round(float(x), 1) for x in p.bounds],
            })

    return flagged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-prio", type=int, default=2, help="1=high-conf anomalies only, 2=all prio 1+2")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--skip-prev-keep", nargs="*", default=[], help="Prior audit dir(s) whose KEEP objects skip redundant re-flagging unless new A10-A12/A7 fires")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_keep: set[tuple[str, float, float, str]] = set()
    for pd in (args.skip_prev_keep or []):
        prev_keep.update(_load_prev_keep_keys(Path(pd)))
    if prev_keep:
        print(f"[scan_anomalies] Loaded {len(prev_keep)} prior VLM-verified KEEP keys to avoid redundant re-review.", flush=True)

    pages = json.loads((PACK / "pages.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    raw_flags: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_page, pages):
            raw_flags.extend(res)

    all_flags: list[dict[str, Any]] = []
    skipped_prev = 0
    for f in raw_flags:
        b = f["bounds"]
        key = (f["stem"], round(0.5 * (b[0] + b[2]), 1), round(0.5 * (b[1] + b[3]), 1), f["cur"])
        has_new_rule = any(r.startswith(("A10_", "A11_", "A12_")) for r in f["reasons"])
        if key in prev_keep and not has_new_rule:
            skipped_prev += 1
            continue
        all_flags.append(f)

    by_prio = Counter(f["prio"] for f in all_flags)
    by_tag_p1 = Counter(r.split("(")[0] for f in all_flags if f["prio"] == 1 for r in f["reasons"])
    by_tag_p2 = Counter(r.split("(")[0] for f in all_flags if f["prio"] == 2 for r in f["reasons"])
    print(f"[scan_anomalies] 201 pages scanned in {time.perf_counter()-t0:.1f}s | raw={len(raw_flags)} skipped_prev_keep={skipped_prev} | TOTAL flagged: {len(all_flags)} | by_prio={dict(by_prio)}")
    print("\n=== PRIORITY-1 ANOMALIES (must-inspect close-up!) ===")
    for k, v in by_tag_p1.most_common():
        print(f"  {k:28s}: {v:5d}")
    print("\n=== PRIORITY-2 ANOMALIES ===")
    for k, v in by_tag_p2.most_common():
        print(f"  {k:28s}: {v:5d}")

    # Check doc 632 and doc 470 specifically!
    for st, lbl in [("vw_fcdf240ef63c_p0004", "doc 632"), ("vw_0b52e76afb2b_p0001", "doc 470")]:
        sf = [f for f in all_flags if f["stem"] == st]
        p1 = [f for f in sf if f["prio"] == 1]
        print(f"\n[{lbl}] total flagged={len(sf)} (prio1={len(p1)}):")
        for f in p1[:15]:
            print(f"  sid={f['sid']:3d} cur={f['cur']:24s} reasons={f['reasons']}")

    (out_dir / "anomalies.json").write_text(json.dumps(all_flags, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_dir / 'anomalies.json'}")


if __name__ == "__main__":
    main()
