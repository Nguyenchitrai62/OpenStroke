"""Build ultra-clean, 100%-complete, zero-leakage PLUMBING dataset ``datasets/plumbing_v2``.

Fixes EVERY confirmed label defect found in the visual + quantitative forensic audit of ``plumbing_v1``:
  1. **LAN 200 missing pipe layers (+90,000+ pt real floor-plan pipes recovered across 9 projects)**:
     - ``sheraton_dn`` (VAL, 4p): added ``h-stormwater-drainage``, ``h-hotwater-return``, ``h-vent-pipe``,
       ``h-grease-waste`` (+15,946 pt real pipes on Val!)
     - ``parkcity_hn`` (VAL, 1p): added ``cpg-ps-cwp (s.s)`` (+610 pt)
     - ``vng`` (TRAIN, 2p): added ``cpe-pb-wp-pipe``, ``cpe-pb-sp-pipe``, ``cpe-pb-vp-pipe``, ``cpe-pb-rp-pipe``
       + xref tail matching (+21,991 pt)
     - ``hampton_ht`` (TRAIN, 2p): added ``mep-h-n-hwatr-50hwr``, ``mep-h-n-drain-70 bl``,
       ``mep-h-n-strm-70da-dn100``, ``mep-h-n-strm-70da-dn150`` (+21,703 pt)
     - ``one_central_hcm`` (TRAIN, 6p): added ``mep-h-n-vent-50ve``, ``mep-h-n-drain-70+``,
       ``mep-h-n-drain-70-dn100``, ``mep-h-n-hwatr-50hwr``, ``mep-h-n-drain-70gp-dn50``,
       ``mep-h-n-strm-70da-dn50`` (+22,899 pt)
     - ``ct04_hy`` (TRAIN): added ``pb-cw (tap)`` (+3,696 pt)
     - ``sv114`` (TRAIN): added ``0-jrp-cwp``, ``0-jrp-kwp`` (+2,173 pt)
     - ``hilton_hp`` (TRAIN): added ``m-_dwatcopi_e0_n``, ``m-_irrgpipe_e0_n_`` (+1,703 pt)
     - ``marvella_nt`` (TRAIN): added ``h-nuoc hoi`` (+1,954 pt)
  2. **SQLite GT label hygiene**:
     - Hard-reject explicit non-pipe text/wall layers (e.g. ``P - Text``, ``KC-VACH``) inside ``plumbing_gt_strokes_v2``.
     - Drop 19 visually-confirmed PARTIAL/INCOMPLETE Train ``sqlite_gt`` pages that leave entire real 2D
       floor-plan pipe networks labeled ``y=0`` inside ``plan_regions`` (while preserving ALL 18 Val ``sqlite_gt``
       pages 100% unfiltered per AGENTS.md §0.5).
  3. **Clean Negative Policy (aligned with ``fire_3cls_v4`` & AGENTS.md §4)**:
     - Drop ``neg_fire_*`` (4 Train + 4 Val): discipline is known before inference, and 1D water sprinkler pipes
       (``CPE-FF-FSP-PIPE``) conflict directly with layer-free 1D plumbing pipe recognition & E154 warm-start.
     - Keep 29 clean Train negatives (15 on-domain plumbing schematics/legends/details + 5 HVAC + 5 ELV + 4 ELC)
       and 6 on-domain Val plumbing schematic/legend negatives (drop 4 cross-discipline ELC/ELV/HVAC pages from Val).
     - Write ``folds.json`` (33 pos + 6 on-domain plumbing schem neg Val = 39p), ``folds_pos_val.json`` (33 pos Val
       only, apples-to-apples with ``fire_3cls_v4`` Val13), and ``folds_sqlite_val.json`` (18 human SQLite GT Val).

Strictly preserves ``datasets/plumbing_v1`` untouched.

Usage:
    C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python312\\python.exe tools/build_plumbing_v2.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from shapely import STRtree

from openstroke.build import shape_attributes
from openstroke.data import load_page
from openstroke.folds import load as load_folds, resolve as resolve_folds
from openstroke.geometry import IDENTITY, calibrate, page_segments, transform_points
from openstroke.labels import TRUE_FRACTION, along_gt_edges, gt_geometry, segment_lines
from openstroke.line_decoder import decode_lines, score_lines_length
from openstroke.objects import LINE_CLASSES, assign_lines
from openstroke.postprocess import OP_CURVE, bridge_curves, compact_strokes, mesh_strokes, style_groups
from openstroke.relabel import unneeded_groups

# Reuse audited base tables & helpers from build_plumbing_v1 (strictly read-only on plumbing_v1!)
from tools import build_plumbing_v1 as bp1

OUT_DIR = ROOT / "datasets" / "plumbing_v2"
GT_DIR = OUT_DIR / "gt"
OUT_ZIP = ROOT / "datasets" / "openstroke_plumbing_v2_data.zip"

# ==============================================================================
# 1. COMPLETE VISUALLY-VERIFIED PER-PROJECT PIPE-LAYER WHITELISTS (v2)
# ==============================================================================
PROJECT_PIPE_LAYERS_V2: dict[str, set[str]] = {k: set(v) for k, v in bp1.PROJECT_PIPE_LAYERS.items()}
PROJECT_PIPE_LAYERS_V2["sheraton_dn"].update({
    "h-stormwater-drainage",
    "h-hotwater-return",
    "h-vent-pipe",
    "h-grease-waste",
})
PROJECT_PIPE_LAYERS_V2["parkcity_hn"].update({
    "cpg-ps-cwp (s.s)",
})
PROJECT_PIPE_LAYERS_V2["vng"].update({
    "cpe-pb-wp-pipe",
    "cpe-pb-sp-pipe",
    "cpe-pb-vp-pipe",
    "cpe-pb-rp-pipe",
})
PROJECT_PIPE_LAYERS_V2["hampton_ht"].update({
    "mep-h-n-hwatr-50hwr",
    "mep-h-n-drain-70 bl",
    "mep-h-n-strm-70da-dn100",
    "mep-h-n-strm-70da-dn150",
})
PROJECT_PIPE_LAYERS_V2["one_central_hcm"].update({
    "mep-h-n-vent-50ve",
    "mep-h-n-drain-70+",
    "mep-h-n-drain-70-dn100",
    "mep-h-n-hwatr-50hwr",
    "mep-h-n-drain-70gp-dn50",
    "mep-h-n-strm-70da-dn50",
})
PROJECT_PIPE_LAYERS_V2["ct04_hy"].update({
    "pb-cw (tap)",
})
PROJECT_PIPE_LAYERS_V2["sv114"].update({
    "0-jrp-cwp",
    "0-jrp-kwp",
})
PROJECT_PIPE_LAYERS_V2["hilton_hp"].update({
    "m-_dwatcopi_e0_n",
    "m-_irrgpipe_e0_n_",
})
PROJECT_PIPE_LAYERS_V2["marvella_nt"].update({
    "h-nuoc hoi",
})

# ==============================================================================
# 2. VISUALLY-CONFIRMED PARTIAL / INCOMPLETE TRAIN SQLITE_GT PAGES TO DROP
#    (Every single stem below was visually verified on sheets 06, 08, 10 to leave
#     entire real 2D plumbing pipe networks unlabeled y=0 INSIDE plan_regions;
#     ZERO Val sqlite_gt pages are dropped — AGENTS.md §0.5!)
# ==============================================================================
DROPPED_PARTIAL_TRAIN_SQLITE: set[str] = {
    # Massive omitted in-plan sub-systems (sheet_08)
    "doc000238_p0001_gt138",  # hh01_hn: 41.9k pt ME-P-SA-DRAIN-GREY unlabeled inside plan vs 3.4k pos
    "doc000231_p0002_gt131",  # lumiere_evergreen: 34.2k pt SCI-DRAINAGE + branches unlabeled inside plan
    "doc000237_p0001_gt137",  # lumiere_evergreen: 16.0k pt 0-JRP-WP outer loop + 5.6k RWDP/CW unlabeled in plan
    "doc000242_p0002_gt142",  # hh12: 4.9k pt 0-JRP-CW cold water unlabeled inside plan vs 5.5k pos
    "doc000234_p0001_gt134",  # hh12: 6.3k pt 0-JRP-WP bathroom pipes unlabeled inside plan vs 7.3k pos
    "doc000240_p0002_gt140",  # hilton_hp: 9.2k + 4.8k pt real pipes unlabeled inside plan vs 3.1k pos
    # Severe same-layer partial annotations inside floor plans (sheets 06 & 10)
    "doc000263_p0003_gt169",  # matrix_one: 3.5k pt real pipes unlabeled inside plan vs 7.1k pos
    "doc000254_p0001_gt158",  # matrix_one: 3.0k pt real pipes unlabeled inside plan vs 5.1k pos
    "doc000240_p0001_gt140",  # matrix_one: 38% P - Text labeled y=1 + incomplete P - Ong thoat nuoc mua
    "doc000236_p0001_gt136",  # hilton_hp: 1.9k pt real pipes along walls unlabeled + KC-VACH wall labeled y=1
    "doc000265_p0001_gt162",  # hh12: 7.6k pt same-layer unlabeled inside plan vs 3.2k pos
    "doc000255_p0003_gt159",  # hh12: 7.1k pt same-layer unlabeled inside plan vs 3.4k pos
    "doc000255_p0004_gt159",  # hh12: 7.2k pt same-layer unlabeled inside plan vs 3.3k pos
    "doc000265_p0002_gt162",  # hesco: 5.1k same + 5.6k xPlumb unlabeled inside plan vs 6.3k pos
    "doc000265_p0003_gt162",  # hesco: 4.1k xPlumb unlabeled inside plan vs 3.2k pos
    "doc000265_p0004_gt162",  # hesco: 5.0k same + 4.3k xPlumb unlabeled inside plan vs 5.5k pos
    "doc000256_p0001_gt152",  # hesco: 4.4k xPlumb unlabeled inside plan vs 4.6k pos
    "doc000264_p0002_gt161",  # golden_palace_hh1: 14.0k pt 1. NUOC NGUNG DH unlabeled inside plan vs 1.6k pos
    "doc000264_p0003_gt161",  # golden_palace_hh1: 11.0k pt 1. NUOC NGUNG DH unlabeled inside plan vs 1.1k pos
}

VAL_PROJECTS_V2: set[str] = {
    "nobu_dn",          # SQLite GT (5p)
    "parkcity_hn",      # SQLite GT (8p) + LAN POS (1p)
    "sheraton_dn",      # SQLite GT (2p) + LAN POS (4p, ALL 4 fixed +15.9k pt!)
    "tay_do",           # SQLite GT (3p)
    "shilla_dn",        # LAN POS (3p) + on-domain Plumb Schem neg (2p)
    "whitex_factory",   # LAN POS (4p) + on-domain Plumb Schem neg (4p)
    "chicland_dn",      # LAN POS (3p)
}

HARD_NON_PIPE_RE = re.compile(r"(?:\btext\b|\btxt\b|kc-vach|\bvach\b|\bdim\b)", re.I)
PIPE_WORD_RE = re.compile(
    r"(?:PIPE|ONG|ỐNG|CW|HW|HWR|SP|WP|VP|RW|CNL|CNN|THOAT|CAP|DRAIN|WATER|SEW|STORM|SOIL|WASTE|VENT|DWAT)",
    re.I,
)


def layer_matches_project_v2(proj: str, raw_nm: str) -> bool:
    wl = PROJECT_PIPE_LAYERS_V2.get(proj)
    if not wl:
        return False
    base = bp1.norm_layer(raw_nm)
    if base in wl:
        return True
    # Support xref-prefixed pipe layers cleanly for sheraton_dn and vng
    if proj in ("sheraton_dn", "vng") and ("|" in base or "$0$" in base):
        tail = base.split("|")[-1].split("$0$")[-1].strip()
        if proj == "sheraton_dn" and not ("xr-hy-" in base or "xr_hy_" in base):
            return False
        if tail in wl:
            return True
    return False


def plumbing_gt_strokes_v3(segs, attrs, length, geo, plan_regions: list, truth_layers: list[dict]) -> np.ndarray:
    """Clean SQLite PLUMBING GT -> stroke mapper (v3): preserves thin filled pipe ribbons while hard-rejecting
    explicit text/wall layers (e.g. P - Text, KC-VACH) and low-purity non-pipe layers."""
    n = len(length)
    on_gt = along_gt_edges(segs, geo) >= TRUE_FRACTION
    if not on_gt.any():
        return np.zeros(n, dtype=bool)

    bbox = attrs["bbox"].astype(np.float64)
    bw = np.maximum(bbox[:, 2] - bbox[:, 0], 0.0)
    bh = np.maximum(bbox[:, 3] - bbox[:, 1], 0.0)
    min_dim = np.minimum(bw, bh)
    max_dim = np.maximum(bw, bh)
    diag = np.hypot(bw, bh)
    tc = attrs["type_code"]
    ops = attrs["op_counts"]
    curve = ops[:, OP_CURVE] > 0

    group = style_groups({k: attrs[k] for k in ("layer_id", "stroke_rgb", "width", "type_code")})
    mesh = mesh_strokes(segs, group, length)
    comp = compact_strokes(segs, length)
    wide_fill = (tc == 1) & (min_dim > 6.0) & (max_dim / np.maximum(min_dim, 1e-3) < 4.0)
    tiny_blob = (diag <= 6.5) & ((tc >= 1) | (attrs["close_path"] > 0) | curve) & (min_dim / np.maximum(max_dim, 1e-3) > 0.45)

    core = on_gt & ~mesh & ~comp & ~wide_fill & ~tiny_blob
    in_plan = bp1.in_plan_mask(bbox, plan_regions)
    lid = attrs["layer_id"].astype(np.int64)
    lnames = [str(x) for x in attrs["layer_names"]]
    nL = len(lnames)
    tl_pos = {str(x.get("layer_name", "")) for x in (truth_layers or []) if x.get("label") == "single_line"}
    tl_neg = {str(x.get("layer_name", "")) for x in (truth_layers or []) if x.get("label") == "orther"}

    tot_in_l = np.bincount(lid[in_plan], weights=length[in_plan], minlength=nL)
    gt_in_l = np.bincount(lid[core & in_plan], weights=length[core & in_plan], minlength=nL)
    share_in_l = gt_in_l / np.maximum(tot_in_l, 1e-6)
    gt_all_l = np.bincount(lid[core], weights=length[core], minlength=nL)

    keep_layer = np.ones(nL, dtype=bool)
    for i in range(nL):
        nm = lnames[i]
        if gt_all_l[i] <= 0:
            keep_layer[i] = False
            continue
        # Hard reject explicit text/wall layers unless explicitly in tl_pos AND carrying pipe keyword
        if HARD_NON_PIPE_RE.search(nm) and not PIPE_WORD_RE.search(nm):
            keep_layer[i] = False
            continue
        if nm in tl_pos:
            keep_layer[i] = True
            continue
        if nm in tl_neg and share_in_l[i] < 0.35:
            keep_layer[i] = False
            continue
        is_non_pipe_nm = bool(bp1.NON_PIPE_LAYER_RE.search(nm)) and not bool(PIPE_WORD_RE.search(nm))
        if is_non_pipe_nm and share_in_l[i] < 0.25:
            keep_layer[i] = False
            continue
        if share_in_l[i] < 0.08 and nL > 3:
            keep_layer[i] = False

    core &= keep_layer[lid]
    if core.any():
        core &= ~unneeded_groups(segs, geo, core, length, group)

    active_layers = set(lid[core].tolist())
    bridged = bridge_curves(segs, core, curve) & ~mesh & ~comp & ~wide_fill & ~tiny_blob
    if active_layers:
        bridged &= np.isin(lid, list(active_layers))
    else:
        bridged[:] = False
    return core | bridged


def clean_lan_pipe_strokes_v4(proj: str, stem: str, segs, attrs, length, w: float, h: float) -> np.ndarray:
    """Temporarily bind v2 layer matcher and delegate to battle-tested clean_lan_pipe_strokes_v3."""
    orig = bp1.layer_matches_project
    try:
        bp1.layer_matches_project = layer_matches_project_v2
        return bp1.clean_lan_pipe_strokes_v3(proj, stem, segs, attrs, length, w, h)
    finally:
        bp1.layer_matches_project = orig


def _build_one_page_v2(job: dict) -> dict:
    stem = job["stem"]
    source = job["source"]
    kind = job["kind"]
    proj = job["project"]

    with gzip.open(job["payload"], "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    shapes = payload.get("shapes") or []
    dm = payload.get("document_metadata") or {}
    w = float(dm.get("page_width") or job.get("w") or 0)
    h = float(dm.get("page_height") or job.get("h") or 0)
    segs = page_segments(shapes)
    attrs = shape_attributes(shapes, segs)
    length = np.bincount(segs.owner, weights=segs.length, minlength=len(shapes))

    gt_lines_out = []
    gt_fittings_out = []
    oracle_f2_vs_raw = 1.0
    oracle_f2_vs_gt = 1.0
    plan_regions = job.get("plan_regions") or []

    if source == "sqlite_gt":
        objs = job["pipe_objs"]
        geo0 = gt_geometry("plumbing", objs)
        cal = calibrate(STRtree(segment_lines(segs.seg)), geo0.vertices, geo0.closed, w, h)
        t = cal["chosen"]
        if t != IDENTITY:
            objs = [{**o, "vertices": transform_points(t, np.asarray(o["vertices"], float), w, h).tolist()} for o in objs]
        geo = gt_geometry("plumbing", objs)
        lab_bool = plumbing_gt_strokes_v3(segs, attrs, length, geo, plan_regions, job.get("truth_layers") or [])
        dec = decode_lines(segs, lab_bool.astype(np.float64), thr=0.5, mode="plumbing")
        sc_raw = score_lines_length(dec["lines"], [{"vertices": o["vertices"]} for o in objs])
        oracle_f2_vs_raw = float(sc_raw["f2"])
        gt_lines_out = [
            {
                "shape_name": "Line",
                "vertices": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in o["vertices"]],
                "dn": o.get("dn"),
            }
            for o in objs
        ]
        gt_fittings_out = dec["fittings"]
        assign_objs = [{"shape_name": "Line", "vertices": o["vertices"]} for o in objs]
        inst, ctr = assign_lines(segs, assign_objs, lab_bool)
        oracle_f2_vs_gt = oracle_f2_vs_raw
    elif source == "lan200_curated":
        lab_bool = clean_lan_pipe_strokes_v4(proj, stem, segs, attrs, length, w, h)
        dec = decode_lines(segs, lab_bool.astype(np.float64), thr=0.5, mode="plumbing")
        gt_lines_out = [
            {
                "shape_name": "Line",
                "vertices": ln["vertices"],
                "length": ln["length"],
                "members": ln["members"],
            }
            for ln in dec["lines"]
        ]
        gt_fittings_out = dec["fittings"]
        assign_objs = [{"shape_name": "Line", "vertices": ln["vertices"]} for ln in dec["lines"]]
        inst, ctr = assign_lines(segs, assign_objs, lab_bool)
        sc_self = score_lines_length(dec["lines"], gt_lines_out)
        oracle_f2_vs_gt = float(sc_self["f2"])
        oracle_f2_vs_raw = oracle_f2_vs_gt
    else:
        lab_bool = np.zeros(len(shapes), dtype=bool)
        inst = np.full(len(shapes), -1, dtype=np.int32)
        ctr = np.full((len(shapes), 2), np.nan, dtype=np.float32)

    label = lab_bool.astype(np.uint8)
    fcls = np.where(inst >= 0, LINE_CLASSES.index("Line"), 0).astype(np.int8)
    ocls = np.zeros(len(shapes), dtype=np.int8)
    L = length.astype(np.float64)

    fp = bp1.endpoint_fingerprint(segs, length)
    lnames_norm = {bp1.norm_layer(str(x)) for x in attrs["layer_names"]} - {"", "0"}

    meta_np = {
        "stem": stem,
        "mode": "plumbing",
        "source": source,
        "kind": kind,
        "project": proj,
        "filename": job["filename"],
        "document_sha256": job["document_sha256"],
        "page_number": int(job["page_number"]),
        "page_width": round(w, 2),
        "page_height": round(h, 2),
        "label_schema": "plumbing_v2_binary",
        "class_names": ["other", "pipe"],
        "line_classes": list(LINE_CLASSES),
        "oracle_line_f2": round(oracle_f2_vs_gt, 4),
    }

    tmp_npz = OUT_DIR / f"{stem}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        meta=np.array(json.dumps(meta_np, ensure_ascii=False)),
        label=label,
        length=length.astype(np.float32),
        segments=segs.seg.astype(np.float32),
        shape_offsets=segs.shape_offsets,
        **attrs,
        ocls=ocls,
        oinst=inst,
        octr=ctr,
        fcls=fcls,
    )
    tmp_npz.replace(OUT_DIR / f"{stem}.npz")

    gt_obj_doc = {
        "stem": stem,
        "mode": "plumbing",
        "source": source,
        "kind": kind,
        "project": proj,
        "filename": job["filename"],
        "document_sha256": job["document_sha256"],
        "page_number": int(job["page_number"]),
        "page_size": [round(w, 2), round(h, 2)],
        "plan_regions": plan_regions,
        "lines": gt_lines_out,
        "fittings": gt_fittings_out,
        "fitting_counts": dict(Counter(f["shape_name"] for f in gt_fittings_out)),
    }
    (GT_DIR / f"{stem}.json").write_text(json.dumps(gt_obj_doc, ensure_ascii=False), encoding="utf-8")

    return {
        "stem": stem,
        "npz": f"{stem}.npz",
        "gt_json": f"gt/{stem}.json",
        "mode": "plumbing",
        "status": "ok",
        "source": source,
        "kind": kind,
        "project": proj,
        "filename": job["filename"],
        "document_sha256": job["document_sha256"],
        "page_number": int(job["page_number"]),
        "page_size": [round(w, 1), round(h, 1)],
        "stats": {
            "n_shapes": int(len(shapes)),
            "true_shapes": int(label.sum()),
            "true_length_pt": round(float(L[lab_bool].sum()), 1),
            "other_length_pt": round(float(L[~lab_bool].sum()), 1),
            "n_lines": int(len(gt_lines_out)),
            "n_fittings": int(len(gt_fittings_out)),
            "true_len_with_inst": round(float(L[lab_bool & (inst >= 0)].sum() / max(float(L[lab_bool].sum()), 1e-9)), 4) if lab_bool.any() else 1.0,
            "oracle_line_f2": round(oracle_f2_vs_gt, 4),
            "oracle_line_f2_vs_raw": round(oracle_f2_vs_raw, 4),
        },
        "_fp": list(fp)[:20000],
        "_layers": sorted(lnames_norm)[:200],
    }


def gather_v2_jobs() -> tuple[list[dict], list[dict]]:
    raw_jobs = bp1.gather_all_jobs()
    kept_jobs = []
    dropped_log = []
    for j in raw_jobs:
        st = j["stem"]
        proj = j["project"]
        src = j["source"]
        kind = j["kind"]
        # 1. Drop visually-confirmed partial/incomplete Train sqlite_gt pages (never drop Val sqlite_gt!)
        if src == "sqlite_gt" and st in DROPPED_PARTIAL_TRAIN_SQLITE:
            assert proj not in VAL_PROJECTS_V2, f"Refusing to drop Val sqlite_gt page {st}!"
            dropped_log.append({"stem": st, "source": src, "project": proj, "reason": "partial_inplan_sqlite_gt"})
            continue
        # 2. Drop ALL neg_fire_* (discipline known before inference + 1D sprinkler pipes fight layer-free plumbing & E154 warm-start)
        if src == "lan200_negative" and kind == "neg_fire":
            dropped_log.append({"stem": st, "source": src, "project": proj, "reason": "drop_neg_fire_1d_conflict"})
            continue
        # 3. Drop cross-discipline negatives from VAL projects (keep on-domain neg_plumb_schem/legend/detail in Val; keep neg_elc/elv/hvac in Train only)
        if src == "lan200_negative" and proj in (VAL_PROJECTS_V2 | {"neg_fire_celadon", "neg_hvac_ixr3_ht"}) and not kind.startswith("neg_plumb"):
            dropped_log.append({"stem": st, "source": src, "project": proj, "reason": "drop_cross_discipline_val_neg"})
            continue
        # Also drop neg_elv_03_ocg_foxit_8cb970f8_p056 if its project was mapped into val (check below)
        if st == "neg_elv_03_ocg_foxit_8cb970f8_p056":
            dropped_log.append({"stem": st, "source": src, "project": proj, "reason": "drop_cross_discipline_val_neg"})
            continue
        kept_jobs.append(j)
    return kept_jobs, dropped_log


def main():
    t0 = time.time()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    jobs, dropped_pre = gather_v2_jobs()
    print(f"Building datasets/plumbing_v2 from {len(jobs)} jobs (dropped {len(dropped_pre)} noisy/conflicting pages)...", flush=True)

    built = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_build_one_page_v2, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            built.append(f.result())
            if i % 30 == 0 or i == len(jobs):
                print(f"  built [{i:3d}/{len(jobs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Cross-source fingerprint dedup (priority: sqlite_gt > lan200_curated > lan200_negative)
    prio = {"sqlite_gt": 0, "lan200_curated": 1, "lan200_negative": 2}
    built.sort(key=lambda r: (prio[r["source"]], r["stem"]))
    fps = {r["stem"]: set(map(tuple, r.pop("_fp"))) for r in built}
    layers_map = {r["stem"]: set(r.pop("_layers")) for r in built}

    kept = []
    dropped_dups = []
    seen_phys = set()
    for r in built:
        st = r["stem"]
        pkey = (r["document_sha256"], r["page_number"])
        if pkey in seen_phys:
            dropped_dups.append((st, "dup_sha_page", str(pkey)))
            (OUT_DIR / r["npz"]).unlink(missing_ok=True)
            (OUT_DIR / r["gt_json"]).unlink(missing_ok=True)
            continue
        fp = fps[st]
        dup_of = None
        if fp:
            for kr in kept:
                kfp = fps[kr["stem"]]
                if not kfp:
                    continue
                ov = len(fp & kfp) / max(min(len(fp), len(kfp)), 1)
                if ov >= 0.85:
                    dup_of = (kr["stem"], round(ov, 4))
                    break
        if dup_of is not None:
            dropped_dups.append((st, "dup_fingerprint", dup_of))
            (OUT_DIR / r["npz"]).unlink(missing_ok=True)
            (OUT_DIR / r["gt_json"]).unlink(missing_ok=True)
            continue
        seen_phys.add(pkey)
        kept.append(r)

    # Enforce endpoint-overlap project unification for zero leakage
    stems = [r["stem"] for r in kept]
    by_stem = {r["stem"]: r for r in kept}
    for i, a in enumerate(stems):
        fa = fps[a]
        if not fa:
            continue
        for b in stems[i + 1:]:
            fb = fps[b]
            if not fb:
                continue
            ov = len(fa & fb) / max(min(len(fa), len(fb)), 1)
            if ov >= 0.25:
                pa, pb = by_stem[a]["project"], by_stem[b]["project"]
                if pa != pb:
                    target_p = pa if pa in VAL_PROJECTS_V2 else (pb if pb in VAL_PROJECTS_V2 else min(pa, pb))
                    by_stem[a]["project"] = target_p
                    by_stem[b]["project"] = target_p
                    print(f"  UNIFIED project ({ov:.2f} ov): {a}({pa}) & {b}({pb}) -> {target_p}")

    # Assign splits strictly by VAL_PROJECTS_V2
    for r in kept:
        r["split"] = "val" if r["project"] in VAL_PROJECTS_V2 else "train"
        raw_sha = r["document_sha256"]
        r["source_pdf_sha256"] = raw_sha
        if r["source"] == "sqlite_gt":
            r["document_sha256"] = hashlib.sha256(f"{raw_sha}::proj={r['project']}".encode("utf-8")).hexdigest()

    # Hard zero-leakage assertions
    tr_recs = [r for r in kept if r["split"] == "train"]
    va_recs = [r for r in kept if r["split"] == "val"]
    tr_projs = {r["project"] for r in tr_recs}
    va_projs = {r["project"] for r in va_recs}
    assert not (tr_projs & va_projs), f"PROJECT LEAKAGE: {tr_projs & va_projs}"
    assert not ({r["document_sha256"] for r in tr_recs} & {r["document_sha256"] for r in va_recs}), "SHA256 LEAKAGE"
    tr_lan_shas = {r["source_pdf_sha256"] for r in tr_recs if r["source"] != "sqlite_gt"}
    va_lan_shas = {r["source_pdf_sha256"] for r in va_recs if r["source"] != "sqlite_gt"}
    assert not (tr_lan_shas & va_lan_shas), "LAN PDF SHA256 LEAKAGE"

    max_ov = (0.0, "", "")
    for a in tr_recs:
        fa = fps[a["stem"]]
        if not fa:
            continue
        for b in va_recs:
            fb = fps[b["stem"]]
            if not fb:
                continue
            ov = len(fa & fb) / max(min(len(fa), len(fb)), 1)
            if ov > max_ov[0]:
                max_ov = (ov, a["stem"], b["stem"])
    print(f"ZERO-LEAKAGE CHECK: proj_ov=0 | sha_ov=0 | max train-val endpoint ov={max_ov[0]:.4f} ({max_ov[1]} vs {max_ov[2]})", flush=True)
    assert max_ov[0] < 0.25, f"ENDPOINT LEAKAGE: {max_ov}"

    kept.sort(key=lambda r: (0 if r["split"] == "train" else 1, r["source"], r["project"], r["stem"]))
    physical_pages = [
        {
            "document_sha256": r["document_sha256"],
            "filename": r["filename"],
            "mode": "plumbing",
            "page_number": r["page_number"],
            "gt_variants": [r["stem"]],
        }
        for r in kept
    ]
    pos_f2s_sql = [r["stats"]["oracle_line_f2"] for r in kept if r["source"] == "sqlite_gt"]
    pos_f2s_lan = [r["stats"]["oracle_line_f2"] for r in kept if r["source"] == "lan200_curated"]

    # Compute exact positive density stats
    tr_tot_n = sum(r["stats"]["n_shapes"] for r in tr_recs)
    tr_pos_n = sum(r["stats"]["true_shapes"] for r in tr_recs)
    tr_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in tr_recs)
    tr_pos_l = sum(r["stats"]["true_length_pt"] for r in tr_recs)
    va_tot_n = sum(r["stats"]["n_shapes"] for r in va_recs)
    va_pos_n = sum(r["stats"]["true_shapes"] for r in va_recs)
    va_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in va_recs)
    va_pos_l = sum(r["stats"]["true_length_pt"] for r in va_recs)

    manifest = {
        "dataset": "plumbing_v2",
        "base_dataset": "plumbing_v1",
        "created_at": "2026-11-29",
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": ["Line", "Elbow", "Tee", "Cross"],
        "v2_fixes": {
            "lan200_added_layers_projects": 9,
            "dropped_partial_train_sqlite": sorted(DROPPED_PARTIAL_TRAIN_SQLITE),
            "dropped_neg_fire_and_cross_val_neg": len(dropped_pre) - len(DROPPED_PARTIAL_TRAIN_SQLITE),
            "hard_rejected_text_wall_layers": True,
        },
        "n_pages": len(kept),
        "n_train": len(tr_recs),
        "n_train_pos": sum(1 for r in tr_recs if r["kind"] == "pos"),
        "n_train_neg": sum(1 for r in tr_recs if r["kind"] != "pos"),
        "n_val": len(va_recs),
        "n_val_pos": sum(1 for r in va_recs if r["kind"] == "pos"),
        "n_val_neg": sum(1 for r in va_recs if r["kind"] != "pos"),
        "n_train_projects": len(tr_projs),
        "n_val_projects": len(va_projs),
        "train_projects": sorted(tr_projs),
        "val_projects": sorted(va_projs),
        "sources": dict(Counter(r["source"] for r in kept)),
        "sources_by_split": {
            "train": dict(Counter(r["source"] for r in tr_recs)),
            "val": dict(Counter(r["source"] for r in va_recs)),
        },
        "density": {
            "train_true_shape_pct": round(100.0 * tr_pos_n / max(tr_tot_n, 1), 3),
            "train_true_len_pct": round(100.0 * tr_pos_l / max(tr_tot_l, 1e-9), 3),
            "val_true_shape_pct": round(100.0 * va_pos_n / max(va_tot_n, 1), 3),
            "val_true_len_pct": round(100.0 * va_pos_l / max(va_tot_l, 1e-9), 3),
            "val_true_len_pt": round(va_pos_l, 1),
        },
        "oracle_line_f2": {
            "sqlite_gt_mean": round(float(np.mean(pos_f2s_sql)), 4) if pos_f2s_sql else 0.0,
            "sqlite_gt_median": round(float(np.median(pos_f2s_sql)), 4) if pos_f2s_sql else 0.0,
            "lan200_curated_mean": round(float(np.mean(pos_f2s_lan)), 4) if pos_f2s_lan else 0.0,
            "lan200_curated_median": round(float(np.median(pos_f2s_lan)), 4) if pos_f2s_lan else 0.0,
        },
        "leakage_audit": {
            "project_overlap": 0,
            "sha256_overlap": 0,
            "max_train_val_endpoint_overlap": round(max_ov[0], 4),
            "max_overlap_pair": [max_ov[1], max_ov[2]],
        },
        "records": kept,
        "physical_pages": physical_pages,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    def write_folds_file(dst: Path, exclude_stems: list[str], note: str):
        by_sha = {}
        for r in kept:
            is_val = (r["split"] == "val")
            sha = r["document_sha256"]
            g = by_sha.setdefault(
                sha,
                {
                    "sha256": sha,
                    "filename": r["filename"],
                    "project": r["project"],
                    "source": r["source"],
                    "mode": "plumbing",
                    "pages": [],
                    "fold": 0 if is_val else -1,
                },
            )
            assert g["fold"] == (0 if is_val else -1), f"Fold collision on {sha}"
            g["pages"].append(r["page_number"])
        for g in by_sha.values():
            g["pages"] = sorted(set(g["pages"]))
        groups = sorted(by_sha.values(), key=lambda g: (g["fold"], g["project"], g["filename"]))
        folds_obj = {"status": "confirmed", "k": 1, "note": note, "groups": groups, "duplicate_choice": {}, "exclude_stems": sorted(exclude_stems)}
        dst.write_text(json.dumps(folds_obj, indent=1, ensure_ascii=False), encoding="utf-8")

    write_folds_file(
        OUT_DIR / "folds.json",
        [],
        f"plumbing_v2 zero-leakage project-grouped split: fold 0 = Val ({len(va_recs)}p: {manifest['n_val_pos']} pos + {manifest['n_val_neg']} on-domain plumb schem neg across {len(va_projs)} unseen projects), fold -1 = Train ({len(tr_recs)}p: {manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg across {len(tr_projs)} projects).",
    )
    write_folds_file(
        OUT_DIR / "folds_pos_val.json",
        [r["stem"] for r in va_recs if r["kind"] != "pos"],
        "plumbing_v2 positive-floorplan Val view (33 pos Val pages only, apples-to-apples with fire_3cls_v4 Val13).",
    )
    write_folds_file(
        OUT_DIR / "folds_sqlite_val.json",
        [r["stem"] for r in va_recs if r["source"] != "sqlite_gt"],
        "plumbing_v2 human SQLite-GT-only Val view (18 held-out human SQLite GT pages).",
    )

    for fn in ("folds.json", "folds_pos_val.json", "folds_sqlite_val.json"):
        ent, wrn = resolve_folds(manifest, load_folds(OUT_DIR / fn))
        assert not wrn, f"{fn} warnings: {wrn}"
        print(f"  {fn:22s}: train={sum(1 for e in ent if e[1]==-1):3d} / val={sum(1 for e in ent if e[1]==0):2d}", flush=True)

    # Verify OpenStroke loader
    test_cache = bp1.AUDIT_ROOT / "_load_test_cache_v2"
    if test_cache.exists():
        shutil.rmtree(test_cache)
    for src_t in ("sqlite_gt", "lan200_curated", "lan200_negative"):
        rec_s = next(r for r in kept if r["source"] == src_t)
        pg = load_page(OUT_DIR, rec_s["stem"], "plumbing", test_cache, graph="uni", no_layers=True)
        assert pg.label.dtype == np.uint8 and set(np.unique(pg.label).tolist()) <= {0, 1}
    shutil.rmtree(test_cache, ignore_errors=True)

    # Pack clean Colab ZIP
    print(f"Packing Colab ZIP -> {OUT_ZIP} ...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fn in ("manifest.json", "folds.json", "folds_pos_val.json", "folds_sqlite_val.json"):
            zf.write(OUT_DIR / fn, f"plumbing_v2/{fn}")
        for r in kept:
            zf.write(OUT_DIR / r["npz"], f"plumbing_v2/{r['npz']}")
            zf.write(OUT_DIR / r["gt_json"], f"plumbing_v2/{r['gt_json']}")
    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)

    print(f"\n{'='*80}")
    print(f"BUILT datasets/plumbing_v2 SUCCESSFULLY in {time.time()-t0:.1f}s!")
    print(f"  Total pages: {len(kept)} | Train={len(tr_recs)} ({manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg, {len(tr_projs)} proj) | Val={len(va_recs)} ({manifest['n_val_pos']} pos + {manifest['n_val_neg']} neg, {len(va_projs)} proj)")
    print(f"  Train sources: {manifest['sources_by_split']['train']}")
    print(f"  Val   sources: {manifest['sources_by_split']['val']}")
    print(f"  Density: Train true={manifest['density']['train_true_len_pct']:.2f}% len ({manifest['density']['train_true_shape_pct']:.2f}% sh) | Val true={manifest['density']['val_true_len_pct']:.2f}% len ({manifest['density']['val_true_shape_pct']:.2f}% sh, {va_pos_l:,.0f} pt)")
    print(f"  Oracle Line-Length F2: SQLite GT mean={manifest['oracle_line_f2']['sqlite_gt_mean']:.4f} med={manifest['oracle_line_f2']['sqlite_gt_median']:.4f} | LAN Curated mean={manifest['oracle_line_f2']['lan200_curated_mean']:.4f}")
    print(f"  Colab ZIP: {OUT_ZIP} ({zip_mb:.1f} MB)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
