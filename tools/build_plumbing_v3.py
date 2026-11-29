"""Build expanded, 100%-visually-audited, zero-leakage PLUMBING dataset ``datasets/plumbing_v3``.

Directly addresses the Train scale & diversity deficits proven in the ``e157_os48_plumbing_v2`` forensic audit
while keeping ALL 39 held-out Val pages across the 7 Val projects 100% FROZEN & BYTE-CONSISTENT for exact
apples-to-apples comparison with ``plumbing_v2`` (AGENTS.md §0.5):
  1. **2.5x Expansion of Clean 2D Floor-Plan Training Data (Wave-3 + Wave-3B)**:
     - Adds ~65–70 newly extracted, 100%-visually-audited (contact sheets 01–16 & 3b_01–3b_10) pure 2D floor plans
       strictly outside the 7 frozen Val projects, including 4 brand-new projects (``ct01_hn``, ``new_oriental``,
       ``s4_tower``, ``uoa2_hcm``) + major expansions of ``matrix_one``, ``jd``/``hh12``, ``ct04_hy``, ``sv114``,
       ``one_central_hcm``, ``hilton_hp``, ``hampton_ht``, ``lumiere_evergreen``, ``marvella_nt``, ``vng``, ``vgl_1915``,
       ``hesco``, ``golden_palace_hh1``, ``time_square``.
     - Doubles total positive training pipe length (~720k pt -> ~1.5M+ pt) and adds abundant equal-width &
       thin-line floor plans (``ct04_hy w=0.24/0.24``, ``hampton_ht w=0.36/0.36``, ``one_central_hcm w=0.72/0.72``,
       ``sv114 w=0.12/0.12``).
  2. **CAD Outer-Frame Strip & Missing Pipe Sub-Layers**:
     - Strips double-lined ``type="fs"`` outer CAD border frames (e.g. ``matrix_one`` ``L = 8*(bw+bh)``) so all 11
       dense ``matrix_one`` basement/tower floor plans are 100% spotless.
     - Adds verified sub-layers caught by ORANGE visual QA overlay (``pb-st (mai)``, ``pb-st (4 tang)``,
       ``mep-h-n-drain-70gp/dn50/dn40/dn80/dn110``, ``mep-h-n-drain-70-dn100``, ``mep-h-n-rwatr-50rw``,
       ``n_1-cap nuoc lanh``, ``me-p-sa-vp/sp/wp``, ``ống thoát bếp``, ``p - ong thoat nuoc xi``).
  3. **5 Additional On-Domain Train-Only Plumbing Schematic/Detail Hard Negatives**:
     - Adds visually-confirmed pure riser schematics/details from unseen Train CAD styles (``phoenix_legend``,
       ``jd``, ``uoa2_hcm``, ``ct01_hn``, ``hh01_hn``) strictly on the Train side.
  4. **Zero-Leakage Guarantee**:
     - Keeps all 7 Val projects (``nobu_dn``, ``parkcity_hn``, ``sheraton_dn``, ``tay_do``, ``shilla_dn``,
       ``whitex_factory``, ``chicland_dn`` — 39 Val pages) 100% frozen.
     - Enforces ``project_overlap == 0``, ``sha256_overlap == 0``, ``max_train_val_endpoint_overlap < 0.25``,
       and verifies ``load_page(..., graph="uni", no_layers=True)`` including the new plumbing ``g3p1``
       long-dash graph bridge.

Strictly preserves ``datasets/plumbing_v1`` and ``datasets/plumbing_v2`` untouched.

Usage:
    C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python312\\python.exe tools/build_plumbing_v3.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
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
import orjson
from shapely import STRtree

from openstroke.build import shape_attributes
from openstroke.data import load_page
from openstroke.folds import load as load_folds, resolve as resolve_folds
from openstroke.geometry import IDENTITY, calibrate, page_segments, transform_points
from openstroke.labels import gt_geometry, segment_lines
from openstroke.line_decoder import decode_lines, score_lines_length
from openstroke.objects import LINE_CLASSES, assign_lines

from tools import build_plumbing_v1 as bp1
from tools import build_plumbing_v2 as bp2

OUT_DIR = ROOT / "datasets" / "plumbing_v3"
GT_DIR = OUT_DIR / "gt"
OUT_ZIP = ROOT / "datasets" / "openstroke_plumbing_v3_data.zip"
AUDIT = bp1.AUDIT_ROOT

# ==============================================================================
# 1. COMPLETE VISUALLY-VERIFIED PER-PROJECT PIPE-LAYER WHITELISTS (v3)
# ==============================================================================
PROJECT_PIPE_LAYERS_V3: dict[str, set[str]] = {k: set(v) for k, v in bp2.PROJECT_PIPE_LAYERS_V2.items()}
PROJECT_PIPE_LAYERS_V3["ct04_hy"].update({"pb-st (mai)", "pb-st (4 tang)"})
PROJECT_PIPE_LAYERS_V3["hampton_ht"].update({
    "mep-h-n-drain-70gp", "mep-h-n-drain-70gp-dn50", "mep-h-n-drain-70gp-dn40",
    "mep-h-n-drain-70-dn100", "mep-h-n-drain-70gp-dn110", "mep-h-n-drain-70gp-dn80",
})
PROJECT_PIPE_LAYERS_V3["hilton_hp"].update({"m-_sanivent_t-"})
PROJECT_PIPE_LAYERS_V3["matrix_one"].update({"lhp-pipe", "p-ong", "p - ong thoat nuoc xi"})
PROJECT_PIPE_LAYERS_V3["one_central_hcm"].update({"mep-h-n-rwatr-50rw"})
PROJECT_PIPE_LAYERS_V3["van_lang_vt"].update({"p - ong thoat nuoc mua 0000000000", "ong"})
PROJECT_PIPE_LAYERS_V3["vgl_1915"].update({"pb-st-hg (hàm)", "pl-cwp"})
PROJECT_PIPE_LAYERS_V3["lumiere_evergreen"].update({"0-jrp-plumbing"})

# Wave-3 / Wave-3B Train projects
PROJECT_PIPE_LAYERS_V3["ct01_hn"] = {
    "0-jrp-rwdp", "0-jrp-vent", "0-jrp-soil", "0-jrp-sp", "0-jrp-waste",
    "0-jrp-cw", "0-jrp-hw", "0-jrp-wp", "0-jrp-vp", "0-jrp-cwp", "0-jrp-kwp", "me-p-pipe",
}
PROJECT_PIPE_LAYERS_V3["golden_palace_hh1"] = {
    "00-n-4-nuoc lanh", "ống thoát rửa", "1. nuoc ngung dh", "ống thông hơi",
    "ống thoát xí", "cấp nước nóng", "hydraulic - thoat xi", "ống thoát mưa",
    "ống thoát bếp + giặt", "ống thoát bếp", "ống máy giặt",
}
PROJECT_PIPE_LAYERS_V3["hesco"] = {
    "av-p-wt-nước lạnh", "av-p-ve-hơi", "av-p-dr-nước thải mưa", "av-p-dr-nước thải rửa",
    "av-p-wt-nước nóng", "av-p-dr-nước thải bẩn", "av-p-dr-truc thoat nuoc bep",
    "av-p-dr-nước thải bếp", "av-p-dr-truc thoat nuoc mua", "0.ctn_thoat_ham", "0.ctn_tnm",
    "lhp-cn",
}
PROJECT_PIPE_LAYERS_V3["hh12"] = {
    "b-p-sewage", "b-p-hot water", "b-p-cold water", "b-p-vent pipe 2",
    "b-p-soil piping", "b-p-vent pipe 1", "b-p-kitchen water", "b-p-storm water",
    "tnm_cong d300", "tnm_cong d600", "n_1-cap nuoc lanh", "00-n-4-nuoc lanh", "h-n-cwatr-50cw",
    "0-jrp-cw", "0-jrp-hw", "0-jrp-wp", "0-jrp-sp", "0-jrp-vp", "0-jrp-rwdp", "0-jrp-waste",
}
PROJECT_PIPE_LAYERS_V3["new_oriental"] = {
    "0-jrp-drain pipe", "0-jrp-cw pipe", "-cw-pipe", "1cn",
}
PROJECT_PIPE_LAYERS_V3["s4_tower"] = {
    "recovered_rp_rda_light_blue", "recovered_wp_wpl_cyan",
    "recovered_kp_orange", "recovered_vp_green",
}
PROJECT_PIPE_LAYERS_V3["uoa2_hcm"] = {
    "me-p-sa-storm", "m-_dwatcopi_e-n", "m-_dwatcopi_e-n1", "m-_dwat_t-n",
    "m-_sanivent_e-n", "ong cap nuoc lanh", "me-p-sa-kwp",
    "me-p-sa-vp", "me-p-sa-sp", "me-p-sa-wp",
}

# ==============================================================================
# 2. 100% VISUALLY-VERIFIED WAVE-3 & WAVE-3B TRAIN FLOOR PLANS
#    (Every single stem inspected via read_file on sheets 01-16, fixed_verify_01-02,
#     and sheet3b_01-10; ZERO Val projects, ZERO 3D isometrics, ZERO schematics!)
# ==============================================================================
APPROVED_WAVE3_POS_STEMS: set[str] = {
    # ct01_hn (brand-new Train project, 3p)
    "lan_ct01_hn_df2882cd_p066",
    "lan_ct01_hn_df2882cd_p111",
    "lan_ct01_hn_efaa4dfe_p010",
    # ct04_hy (+3p, incl. equal-width 0.24/0.24)
    "lan_ct04_hy_10b861af_p023",
    "lan_ct04_hy_10b861af_p027",
    "lan_ct04_hy_10b861af_p029",
    # golden_palace_hh1 (+1p pure 2D floor plan, zero 3D isometrics)
    "lan_golden_palace_hh1_a06f5d37_p015",
    # hampton_ht (+3p, incl. equal-width 0.36/0.36)
    "lan_hampton_ht_66d982fa_p007",
    "lan_hampton_ht_66d982fa_p009",
    "lan_hampton_ht_66d982fa_p021",
    # hesco (+1p pure 2D floor plan, zero 3D isometrics)
    "lan_hesco_9b751f9c_p006",
    # hh12 / jd (unified canonical project 'hh12' per bp1.canonical_sqlite_project)
    "lan_hh12_8c1a297c_p025",
    "lan_hh12_8c1a297c_p061",
    "lan_hh12_8c1a297c_p065",
    "lan_jd_551b1e6b_p007",
    "lan_jd_c48a75d3_p020",
    "lan_jd_c48a75d3_p030",
    "lan_jd_c48a75d3_p050",
    "lan_jd_c48a75d3_p060",
    "lan_jd_551b1e6b_p015",
    "lan_jd_551b1e6b_p016",
    "lan_jd_551b1e6b_p017",
    "lan_jd_551b1e6b_p018",
    # hilton_hp (+5p dense corridor/hotel plans)
    "lan_hilton_hp_101f7c8f_p009",
    "lan_hilton_hp_80e00f30_p040",
    "lan_hilton_hp_e43687b7_p041",
    "lan_hilton_hp_e43687b7_p049",
    "lan_hilton_hp_e43687b7_p057",
    # lumiere_evergreen (+4p)
    "lan_lumiere_evergreen_20cd4868_p011",
    "lan_lumiere_evergreen_9de2e82a_p007",
    "lan_lumiere_evergreen_9de2e82a_p025",
    "lan_lumiere_evergreen_fd04755d_p024",
    # marvella_nt (+3p)
    "lan_marvella_nt_8c389a2f_p013",
    "lan_marvella_nt_8c389a2f_p016",
    "lan_marvella_nt_e12b7e05_p010",
    # matrix_one (+11p spotless dense basement/tower plans, outer CAD border stripped!)
    "lan_matrix_one_bbb68c7c_p002",
    "lan_matrix_one_bbb68c7c_p007",
    "lan_matrix_one_bbb68c7c_p011",
    "lan_matrix_one_bbb68c7c_p012",
    "lan_matrix_one_f8b564b9_p002",
    "lan_matrix_one_f8b564b9_p011",
    "lan_matrix_one_f8b564b9_p015",
    "lan_matrix_one_f8b564b9_p016",
    "lan_matrix_one_f8b564b9_p019",
    "lan_matrix_one_f8b564b9_p024",
    "lan_matrix_one_f8b564b9_p028",
    # new_oriental (brand-new Train project, 3p)
    "lan_new_oriental_64ca850a_p004",
    "lan_new_oriental_64ca850a_p009",
    "lan_new_oriental_a4c30ebd_p006",
    # one_central_hcm (+8p, 5 equal-width 0.72/0.72!)
    "lan_one_central_hcm_af136ec6_p010",
    "lan_one_central_hcm_af136ec6_p013",
    "lan_one_central_hcm_af136ec6_p016",
    "lan_one_central_hcm_fe131d21_p017",
    "lan_one_central_hcm_19673281_p004",
    "lan_one_central_hcm_19673281_p010",
    "lan_one_central_hcm_19673281_p013",
    "lan_one_central_hcm_19673281_p020",
    # s4_tower (brand-new Train project, 3p)
    "lan_s4_tower_66ebf47b_p030",
    "lan_s4_tower_66ebf47b_p040",
    "lan_s4_tower_66ebf47b_p050",
    # sv114 (+9p, incl. equal thin width 0.12/0.12)
    "lan_sv114_0a74a53e_p019",
    "lan_sv114_0a74a53e_p043",
    "lan_sv114_0a74a53e_p121",
    "lan_sv114_0a74a53e_p141",
    "lan_sv114_8c740091_p014",
    "lan_sv114_8c740091_p016",
    "lan_sv114_8c740091_p022",
    "lan_sv114_8c740091_p023",
    "lan_sv114_8c740091_p025",
    # time_square (+1p)
    "lan_time_square_4fa556b3_p013",
    # uoa2_hcm (brand-new Train project, 7p)
    "lan_uoa2_hcm_ea2aad4c_p015",
    "lan_uoa2_hcm_ea2aad4c_p017",
    "lan_uoa2_hcm_ea2aad4c_p019",
    "lan_uoa2_hcm_ea2aad4c_p021",
    "lan_uoa2_hcm_ea2aad4c_p022",
    "lan_uoa2_hcm_ea2aad4c_p027",
    "lan_uoa2_hcm_ea2aad4c_p050",
    # vgl_1915 (+2p)
    "lan_vgl_1915_710cfa68_p005",
    "lan_vgl_1915_710cfa68_p031",
    # vng (+2p)
    "lan_vng_d0672113_p010",
    "lan_vng_d0672113_p018",
}

# 5 visually-verified pure Train-only plumbing schematic / detail negatives (unseen CAD styles)
APPROVED_WAVE3_NEG_STEMS: dict[str, tuple[str, str]] = {
    "lan_phoenix_legend_e3a867e1_p008": ("phoenix_legend", "neg_plumb_schem"),
    "lan_jd_c48a75d3_p010": ("hh12", "neg_plumb_schem"),
    "lan_uoa2_hcm_ea2aad4c_p035": ("uoa2_hcm", "neg_plumb_schem"),
    "lan_ct01_hn_df2882cd_p051": ("ct01_hn", "neg_plumb_schem"),
    "lan_hh01_hn_c937901c_p043": ("hh01_hn", "neg_plumb_detail"),
}


def layer_matches_project_v3(proj: str, raw_nm: str) -> bool:
    wl = PROJECT_PIPE_LAYERS_V3.get(proj)
    if not wl:
        return False
    base = bp1.norm_layer(raw_nm)
    if base in wl:
        return True
    if "|" in base or "$0$" in base:
        tail = base.split("|")[-1].split("$0$")[-1].strip()
        if proj == "sheraton_dn" and not ("xr-hy-" in base or "xr_hy_" in base):
            return False
        if proj in ("sheraton_dn", "vng", "hh01_hn", "hh12", "lumi_hn", "ct01_hn", "one_central_hcm") and tail in wl:
            return True
    return False


def clean_lan_pipe_strokes_v5(proj: str, stem: str, segs, attrs, length, w: float, h: float) -> np.ndarray:
    orig = bp1.layer_matches_project
    try:
        bp1.layer_matches_project = layer_matches_project_v3
        lab = bp1.clean_lan_pipe_strokes_v3(proj, stem, segs, attrs, length, w, h)
    finally:
        bp1.layer_matches_project = orig
    # Strip double-lined outer CAD border frames (e.g. matrix_one fs border with L = 8*(bw+bh))
    bbox = attrs["bbox"].astype(np.float64)
    bw = np.maximum(bbox[:, 2] - bbox[:, 0], 0.0)
    bh = np.maximum(bbox[:, 3] - bbox[:, 1], 0.0)
    outer_frame = (bw > 0.65 * w) & (bh > 0.65 * h) & (
        (bbox[:, 0] < 0.06 * w) | (bbox[:, 1] < 0.06 * h) | (bbox[:, 3] > 0.94 * h)
    )
    lab &= ~outer_frame
    return lab


def _build_one_page_v3(job: dict) -> dict:
    stem = job["stem"]
    source = job["source"]
    kind = job["kind"]
    proj = job["project"]

    with gzip.open(job["payload"], "rb") as fh:
        payload = orjson.loads(fh.read())
    shapes = payload.get("shapes") or []
    dm = payload.get("document_metadata") or {}
    w = float(dm.get("page_width") or job.get("w") or 0)
    h = float(dm.get("page_height") or job.get("h") or 0)
    segs = page_segments(shapes)
    attrs = shape_attributes(shapes, segs)
    del payload, shapes
    n_sh = len(segs.shape_offsets) - 1
    length = np.bincount(segs.owner, weights=segs.length, minlength=n_sh)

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
        lab_bool = bp2.plumbing_gt_strokes_v3(segs, attrs, length, geo, plan_regions, job.get("truth_layers") or [])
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
        lab_bool = clean_lan_pipe_strokes_v5(proj, stem, segs, attrs, length, w, h)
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
        lab_bool = np.zeros(n_sh, dtype=bool)
        inst = np.full(n_sh, -1, dtype=np.int32)
        ctr = np.full((n_sh, 2), np.nan, dtype=np.float32)

    label = lab_bool.astype(np.uint8)
    fcls = np.where(inst >= 0, LINE_CLASSES.index("Line"), 0).astype(np.int8)
    ocls = np.zeros(n_sh, dtype=np.int8)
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
        "label_schema": "plumbing_v3_binary",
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
            "n_shapes": int(n_sh),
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


def gather_v3_jobs() -> list[dict]:
    # 1. Start with all verified plumbing_v2 jobs (guarantees 100% frozen 39 Val pages!)
    v2_jobs, _ = bp2.gather_v2_jobs()
    existing_stems = {j["stem"] for j in v2_jobs}

    # 2. Load extracted Wave-3 & Wave-3B manifests
    extra_recs = {}
    for fn in ("v3_wave3_extracted.json", "v3_wave3b_extracted.json"):
        p = AUDIT / fn
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                extra_recs[r["stem"]] = r

    added_pos = 0
    for st in sorted(APPROVED_WAVE3_POS_STEMS):
        if st in existing_stems:
            continue
        r = extra_recs.get(st)
        assert r is not None, f"Approved Wave-3 stem missing from extracted manifest: {st}"
        proj = "hh12" if r["proj"] == "jd" else r["proj"]
        assert proj not in bp2.VAL_PROJECTS_V2, f"Refusing to add VAL project {proj} in Wave-3: {st}"
        v2_jobs.append({
            "stem": st,
            "source": "lan200_curated",
            "kind": "pos",
            "project": proj,
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["page"]),
            "w": float(r["w"]),
            "h": float(r["h"]),
            "payload": r["payload"],
        })
        existing_stems.add(st)
        added_pos += 1

    added_neg = 0
    for st, (proj, kind) in sorted(APPROVED_WAVE3_NEG_STEMS.items()):
        if st in existing_stems:
            continue
        r = extra_recs.get(st)
        assert r is not None, f"Approved Wave-3 neg missing: {st}"
        assert proj not in bp2.VAL_PROJECTS_V2, f"Refusing to add VAL neg: {st}"
        v2_jobs.append({
            "stem": f"neg_{st[4:]}" if st.startswith("lan_") else f"neg_{st}",
            "source": "lan200_negative",
            "kind": kind,
            "project": proj,
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["page"]),
            "w": float(r["w"]),
            "h": float(r["h"]),
            "payload": r["payload"],
        })
        added_neg += 1

    print(f"Gathered {len(v2_jobs)} plumbing_v3 jobs (+{added_pos} Wave-3/3B POS, +{added_neg} Wave-3 NEG)", flush=True)
    return v2_jobs


def main():
    t0 = time.time()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = gather_v3_jobs()
    built = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_build_one_page_v3, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            built.append(f.result())
            if i % 30 == 0 or i == len(jobs):
                print(f"  built [{i:3d}/{len(jobs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Cross-source fingerprint dedup (priority: sqlite_gt > lan200_curated > lan200_negative)
    prio = {"sqlite_gt": 0, "lan200_curated": 1, "lan200_negative": 2}
    built.sort(key=lambda r: (prio[r["source"]], r["stem"]))
    fps = {r["stem"]: set(map(tuple, r.pop("_fp"))) for r in built}
    _ = [r.pop("_layers") for r in built]

    kept = []
    dropped_dups = []
    seen_phys = set()
    for r in built:
        st = r["stem"]
        # Drop any accidentally empty POS page
        if r["kind"] == "pos" and r["stats"]["true_length_pt"] < 100.0:
            dropped_dups.append((st, "empty_pos", r["stats"]["true_length_pt"]))
            (OUT_DIR / r["npz"]).unlink(missing_ok=True)
            (OUT_DIR / r["gt_json"]).unlink(missing_ok=True)
            continue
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

    print(f"Dedup kept {len(kept)}/{len(built)} pages (dropped {len(dropped_dups)} dups).", flush=True)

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
                    target_p = pa if pa in bp2.VAL_PROJECTS_V2 else (pb if pb in bp2.VAL_PROJECTS_V2 else min(pa, pb))
                    by_stem[a]["project"] = target_p
                    by_stem[b]["project"] = target_p
                    print(f"  UNIFIED project ({ov:.2f} ov): {a}({pa}) & {b}({pb}) -> {target_p}")

    # Assign splits strictly by frozen VAL_PROJECTS_V2
    for r in kept:
        r["split"] = "val" if r["project"] in bp2.VAL_PROJECTS_V2 else "train"
        raw_sha = r["document_sha256"]
        r["source_pdf_sha256"] = raw_sha
        if r["source"] == "sqlite_gt":
            r["document_sha256"] = hashlib.sha256(f"{raw_sha}::proj={r['project']}".encode("utf-8")).hexdigest()

    tr_recs = [r for r in kept if r["split"] == "train"]
    va_recs = [r for r in kept if r["split"] == "val"]
    tr_projs = {r["project"] for r in tr_recs}
    va_projs = {r["project"] for r in va_recs}

    # Verify frozen 39 Val stems match plumbing_v2 EXACTLY!
    v2_val_stems = {
        r["stem"]
        for r in json.loads((ROOT / "datasets/plumbing_v2/manifest.json").read_text(encoding="utf-8"))["records"]
        if r["split"] == "val"
    }
    v3_val_stems = {r["stem"] for r in va_recs}
    assert v3_val_stems == v2_val_stems, f"VAL STEM DRIFT! added={v3_val_stems - v2_val_stems} missing={v2_val_stems - v3_val_stems}"

    # Hard zero-leakage assertions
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
    print(f"ZERO-LEAKAGE CHECK: val_frozen=39/39 | proj_ov=0 | sha_ov=0 | max train-val endpoint ov={max_ov[0]:.4f} ({max_ov[1]} vs {max_ov[2]})", flush=True)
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

    tr_tot_n = sum(r["stats"]["n_shapes"] for r in tr_recs)
    tr_pos_n = sum(r["stats"]["true_shapes"] for r in tr_recs)
    tr_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in tr_recs)
    tr_pos_l = sum(r["stats"]["true_length_pt"] for r in tr_recs)
    va_tot_n = sum(r["stats"]["n_shapes"] for r in va_recs)
    va_pos_n = sum(r["stats"]["true_shapes"] for r in va_recs)
    va_tot_l = sum(r["stats"]["true_length_pt"] + r["stats"]["other_length_pt"] for r in va_recs)
    va_pos_l = sum(r["stats"]["true_length_pt"] for r in va_recs)

    manifest = {
        "dataset": "plumbing_v3",
        "base_dataset": "plumbing_v2",
        "created_at": "2026-11-29",
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": ["Line", "Elbow", "Tee", "Cross"],
        "v3_upgrades": {
            "frozen_val_39p_identical_to_v2": True,
            "wave3_and_3b_visually_audited_pos_added": len([r for r in tr_recs if r["source"] == "lan200_curated"]) - 39,
            "outer_cad_border_frame_stripped": True,
            "added_orange_qa_sublayers": True,
            "added_train_schem_negatives": len([r for r in tr_recs if r["source"] == "lan200_negative"]) - 29,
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
            "train_true_len_pt": round(tr_pos_l, 1),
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
        f"plumbing_v3 zero-leakage project-grouped split: fold 0 = frozen Val ({len(va_recs)}p: {manifest['n_val_pos']} pos + {manifest['n_val_neg']} on-domain plumb schem neg across {len(va_projs)} unseen projects, identical to v2), fold -1 = Train ({len(tr_recs)}p: {manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg across {len(tr_projs)} projects).",
    )
    write_folds_file(
        OUT_DIR / "folds_pos_val.json",
        [r["stem"] for r in va_recs if r["kind"] != "pos"],
        "plumbing_v3 positive-floorplan Val view (33 frozen pos Val pages).",
    )
    write_folds_file(
        OUT_DIR / "folds_sqlite_val.json",
        [r["stem"] for r in va_recs if r["source"] != "sqlite_gt"],
        "plumbing_v3 human SQLite-GT-only Val view (18 frozen human SQLite GT pages).",
    )

    for fn in ("folds.json", "folds_pos_val.json", "folds_sqlite_val.json"):
        ent, wrn = resolve_folds(manifest, load_folds(OUT_DIR / fn))
        assert not wrn, f"{fn} warnings: {wrn}"
        print(f"  {fn:22s}: train={sum(1 for e in ent if e[1]==-1):3d} / val={sum(1 for e in ent if e[1]==0):2d}", flush=True)

    # Verify OpenStroke loader + new plumbing g3p1 long-dash graph bridge!
    test_cache = AUDIT / "_load_test_cache_v3"
    if test_cache.exists():
        shutil.rmtree(test_cache)
    for src_t in ("sqlite_gt", "lan200_curated", "lan200_negative"):
        rec_s = next(r for r in kept if r["source"] == src_t)
        pg = load_page(OUT_DIR, rec_s["stem"], "plumbing", test_cache, graph="uni", no_layers=True)
        assert pg.label.dtype == np.uint8 and set(np.unique(pg.label).tolist()) <= {0, 1}
        assert (test_cache / f"{rec_s['stem']}.graph.g3p1.npz").exists(), "Expected plumbing g3p1 long-dash graph!"
    shutil.rmtree(test_cache, ignore_errors=True)

    # Pack clean Colab ZIP
    print(f"Packing Colab ZIP -> {OUT_ZIP} ...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fn in ("manifest.json", "folds.json", "folds_pos_val.json", "folds_sqlite_val.json"):
            zf.write(OUT_DIR / fn, f"plumbing_v3/{fn}")
        for r in kept:
            zf.write(OUT_DIR / r["npz"], f"plumbing_v3/{r['npz']}")
            zf.write(OUT_DIR / r["gt_json"], f"plumbing_v3/{r['gt_json']}")
    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)

    print(f"\n{'='*84}")
    print(f"BUILT datasets/plumbing_v3 SUCCESSFULLY in {time.time()-t0:.1f}s!")
    print(f"  Total pages: {len(kept)} | Train={len(tr_recs)} ({manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg, {len(tr_projs)} proj) | Val={len(va_recs)} ({manifest['n_val_pos']} pos + {manifest['n_val_neg']} neg, {len(va_projs)} proj)")
    print(f"  Train sources: {manifest['sources_by_split']['train']}")
    print(f"  Val   sources: {manifest['sources_by_split']['val']}")
    print(f"  Pipe length  : Train={tr_pos_l:,.0f} pt ({manifest['density']['train_true_len_pct']:.2f}%) | Val={va_pos_l:,.0f} pt ({manifest['density']['val_true_len_pct']:.2f}%)")
    print(f"  Oracle Line-Length F2: SQLite GT mean={manifest['oracle_line_f2']['sqlite_gt_mean']:.4f} med={manifest['oracle_line_f2']['sqlite_gt_median']:.4f} | LAN Curated mean={manifest['oracle_line_f2']['lan200_curated_mean']:.4f}")
    print(f"  Colab ZIP    : {OUT_ZIP} ({zip_mb:.1f} MB)")
    print(f"{'='*84}")


if __name__ == "__main__":
    main()
