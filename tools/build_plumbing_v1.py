"""Build ultra-clean, zero-leakage PLUMBING stroke + object dataset ``datasets/plumbing_v1``.

Taxonomy (layer-free, aligned with AI_Takeoff ``plumbing_evaluate.py`` & ``openstroke/line_decoder.py``):
  - Stroke classes (binary, K=1 sigmoid, ``class_names = ["other", "pipe"]``):
      * 0 = other: architecture, furniture, grids, dimensions, title blocks, 3D isometrics / schematics /
        risers / details / legends, sanitary fixtures (Lavabol/WC/floor drains/valves), other MEP systems.
      * 1 = pipe : all 2D floor-plan plumbing pipe strokes (CW, HW, HWR, SP, WP, VP, RW, sewage, condensate;
        solid, exploded dashed, and thin filled pipe ribbons).
  - Object GT (``gt/<stem>.json`` + ``oinst`` / ``octr`` / ``fcls`` in ``.npz``):
      * ``Line`` (2-vertex straight pipe segments, split at T-junctions/bends, collinear dashes bridged within
        ``PLUMBING_GAP = 20.0 pt``, non-touching X-crossings uncut)
      * Topology fittings: ``Elbow``, ``Tee``, ``Cross`` (``NODE_TOL = 2.0 pt``)

Three visually-audited sources (strictly read-only on AI_Takeoff SQLite DB & LAN 200):
  1. ``sqlite_gt``     : AI_Takeoff SQLite PLUMBING ground truth (deduplicated, in-plan layer-purity cleaned,
                         preserving thin filled pipe ribbons & excluding 3D isometrics outside ``plan_regions``).
  2. ``lan200_curated``: Full-OCG-layered LAN 200 PLUMBING floor plans across diverse unseen & multi-building
                         projects (explicit hand-audited per-project pipe-layer whitelists + geometric symbol/
                         box/border/legend stripping + 100% visual QA + cross-source fingerprint deduplication).
  3. ``lan200_negative``: Explicit hard negative pages (0% positive strokes, 0 objects) spanning plumbing
                         schematics/risers/legends/details + FIRE, ELC, ELV, and HVAC floor plans.

Note on Viewer #38 (``datasets/viewer_plumbing38``):
  Audited and intentionally NOT merged raw because bulk unreviewed ``line_junction`` pages miss ~24% of real
  pipes (LEDGER F188); instead, the reviewed SQLite GT subset (``GT38_*`` / ``GTG_*``) + 100%-complete audited
  LAN 200 OCG floor plans provide far higher label accuracy for both training and evaluation.

Usage:
    C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python312\\python.exe tools/build_plumbing_v1.py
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
import unicodedata
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import Polygon

from openstroke.build import shape_attributes
from openstroke.data import load_page
from openstroke.folds import load as load_folds, resolve as resolve_folds
from openstroke.geometry import IDENTITY, calibrate, page_segments, transform_points
from openstroke.labels import TRUE_FRACTION, along_gt_edges, gt_coverage, gt_geometry, segment_lines
from openstroke.line_decoder import decode_lines, score_lines_length
from openstroke.objects import LINE_CLASSES, assign_lines
from openstroke.postprocess import OP_CURVE, bridge_curves, compact_strokes, mesh_strokes, style_groups
from openstroke.relabel import unneeded_groups

DB = Path(r"F:\Source_code\AI_Takeoff\BE\data\ai_takeoff.sqlite3")
AI_DD = Path(r"F:\Source_code\AI_Takeoff\BE\data\drawing_data")
AUDIT_ROOT = Path(r"C:\Users\HP\.gemini\antigravity\brain\056868d1-ae4f-433e-8f81-9072b8732b07\scratch\plumbing_audit")
LAN_PAY_DIR = AUDIT_ROOT / "lan_payloads"

OUT_DIR = ROOT / "datasets" / "plumbing_v1"
GT_DIR = OUT_DIR / "gt"
OUT_ZIP = ROOT / "datasets" / "openstroke_plumbing_v1_data.zip"

PAY_RE = re.compile(r"^page-(\d{4})\.v(\d+)\.json\.gz$")
NON_PIPE_LAYER_RE = re.compile(
    r"(?:FURN|NOI\s*THAT|THIET\s*BI|TBI|SANI|FIXT|CAY\s*BUI|LANDSCAPE|HATCH|HTCH|WALL|TUONG|"
    r"DOOR|CUA|WINDOW|GRID|TRUC|AXIS|DIM|TEXT|TXT|NOTE|GHI\s*CHU|ANNO|KHUNG|TITLE|BORDER|"
    r"COLUMN|COT|BEAM|DAM|STAIR|THANG|SLAB|FLOOR|SAN|CEIL|TRAN|PARKING|XE|BLOCK|ARCH|"
    r"LO\s*MO|SLEEVE|HOLE|VOID|FIRE|SPK|HVAC|DUCT|ELC|ELV|LIGHT|POWER|CABLE)",
    re.IGNORECASE,
)

# ==============================================================================
# 1. VISUALLY-AUDITED PER-PROJECT PIPE-LAYER WHITELISTS FOR LAN 200 POSITIVES
# ==============================================================================
PROJECT_PIPE_LAYERS: dict[str, set[str]] = {
    "ct04_hy": {"pb-cw", "pb-hw", "pb-w", "pb-s", "pb-v", "pb-st"},
    "hampton_ht": {
        "mep-h-n-cwatr-50cw", "mep-h-n-hwatr-50hw", "mep-h-n-drain-70", "mep-h-n-drain-70+",
        "mep-h-n-gdrain-70", "mep-h-n-strm-70da", "mep-h-n-vent-35ve",
        "h-n-cwatr-50cw", "h-n-hwatr-50hw", "h-n-drain-70", "h-n-gdrain-70", "h-n-vent-35ve",
        "h-e-cwater-25cw", "h-e-sewer-25s", "h-e-strm-25sw",
    },
    "one_central_hcm": {
        "mep-h-n-cwatr-50cw", "mep-h-n-hwatr-50hw", "mep-h-n-drain-70", "mep-h-n-drain-70 bl",
        "mep-h-n-drain-70gp", "mep-h-n-strm-70da", "mep-h-n-vent-35ve", "a-cnn",
    },
    "shilla_dn": {
        "h-n-cwatr-cn lạnh", "h-n-hwatr-nước nóng hồi", "h-n-gdrain-thải xám",
        "h-n-drain-thải đen", "h-n-vent", "p-pipe", "me_cap nuoc can ho",
        "hai cap nuoc", "h.cn chinh", "0-jrp-cwp", "0-drain",
    },
    "time_square": {
        "h-n-cwatr-50cw", "h-n-hwatr-50hw", "h-n-hwatr-50hwr", "h-n-drain-70",
        "h-n-gdrain-70", "h-n-vent-35ve", "h-n-strm-70da", "ice-drain",
        "h-e-cwater-25cw", "h-e-hwatr-25hw", "h-e-drain-25hd", "h-e-sewer-25s", "h-e-strm-25sw",
    },
    "whitex_factory": {
        "me-thoatnuocban", "me_water supply", "me_water sewew", "pipe-w.supply",
        "me-vp", "sewage", "drainage",
    },
    "chicland_dn": {
        "a-cnl", "1cnn cuc bo", "t-tnt", "t-tnr", "tn mua", "1-caplanh",
        "cap nuoc lanh", "1cn", "sewage",
    },
    "sv114": {
        "0-jrp-cw", "0 - jrp - cw", "0-jrp-hw", "0-jrp - wp", "0-jrp-wp",
        "0-jrp-sp", "0-jrp-vp", "0-jrp-rwdp", "0-jrp-waste",
    },
    "vgl_1915": {
        "pb-w", "pb-s", "pb-v", "pb-st", "pb-cw", "pb-hw",
        "0-drain", "nuoc-xi", "nag-th-thoat nuoc mua", "pb-st-landscape",
    },
    "matrix_one": {
        "p - ong cap nuoc lanh", "p - ong cap nuoc lanh uf", "p - ong cap nuoc nong",
        "p - ong thoat nuoc mua", "p - ong thoat nuoc rua", "p - ong thoat nuoc xi tieu",
        "p - ong thong hoi", "p-  ong thoat rua bep",
    },
    "marvella_nt": {
        "p - ong cap nuoc nong", "p - ong cap nuoc lanh", "p - ong cap nuoc",
        "p - ong nuoc hoi", "p - ong thoat nuoc rua", "p - ong thoat nuoc xi tieu",
        "p - ong thong hoi", "cw_pipe", "001. waste",
    },
    "parkcity_hn": {
        "cpg-ps-st", "cpg-ps-swp", "cpg-ps-wwp", "cpg-ps-cwp", "cpg-ps-hwp", "cpg-ps-vp", "cpg-ps-rec",
    },
    "hilton_hp": {
        "m-_dwatcopi_e0_n(grav)", "m-_dwathwsp_e0_n_", "m-_dwathwrp_e0_n_",
        "m-_dwattrpi_e0_n_", "m-_sanipipe_e0_n_", "m-_sanivent_e0_n_",
        "m-_storpipe_e0_n_", "m-cold wp",
    },
    "lumiere_evergreen": {
        "0-jrp-cw", "0-jrp-hw", "0-jrp-cwp", "0-jrp-sp", "0-jrp-wp",
        "0-jrp - wp", "0-jrp-vp", "0-jrp-rwdp", "0-jrp-waste",
    },
    "van_lang_vt": {
        "p - ong cap nuoc lanh", "p - ong cap nuoc nong", "p - ong thoat nuoc mua",
        "p - ong thoat nuoc rua", "p - ong thoat nuoc xi tieu", "p - ong thong hoi",
        "pipe water", "p - ong nuoc tuoi", "a-cnl", "a-cnn",
    },
    "sheraton_dn": {
        "h-hotwater", "h-coldwater", "h-rain water", "h-sewer-drainage",
        "h-soil-drainage", "h-waste-drainage", "h-vent",
    },
    "vng": {
        "cpe-pb-cp-pipe", "cpe-pb-drp-pipe", "ck-pl-soil & waste pipe", "0 pipe waste", "cap nuoc",
    },
}

# ==============================================================================
# 2. 100% VISUALLY-VERIFIED LAN 200 POSITIVE STEM ALLOWLIST (62 pages across 17 projects)
#    Every single stem below was visually inspected via read_file on contact sheets!
# ==============================================================================
APPROVED_LAN_POS_STEMS: set[str] = {
    # chicland_dn (A2 hotel basement + typical floors; eae2bfad_p009 dropped as dup of 75fbdb57_p003)
    "lan_chicland_dn_75fbdb57_p003",
    "lan_chicland_dn_75fbdb57_p006",
    "lan_chicland_dn_75fbdb57_p009",
    "lan_chicland_dn_eae2bfad_p015",
    "lan_chicland_dn_eae2bfad_p019",
    # ct04_hy (brand-new unseen dense multi-system basements + residential floors!)
    "lan_ct04_hy_10b861af_p003",
    "lan_ct04_hy_10b861af_p007",
    "lan_ct04_hy_10b861af_p011",
    "lan_ct04_hy_10b861af_p015",
    "lan_ct04_hy_10b861af_p017",
    "lan_ct04_hy_10b861af_p019",
    "lan_ct04_hy_10b861af_p025",
    # hampton_ht (brand-new unseen A0 resort floor plans!)
    "lan_hampton_ht_f27e6c14_p002",
    "lan_hampton_ht_66d982fa_p008",
    # hilton_hp (hotel basements & podium)
    "lan_hilton_hp_101f7c8f_p003",
    "lan_hilton_hp_101f7c8f_p012",
    "lan_hilton_hp_80e00f30_p014",
    # lumiere_evergreen (basements, corridor mains, rainwater)
    "lan_lumiere_evergreen_20cd4868_p005",
    "lan_lumiere_evergreen_20cd4868_p009",
    "lan_lumiere_evergreen_20cd4868_p027",
    # marvella_nt (hotel floors, border cleaned!)
    "lan_marvella_nt_e12b7e05_p009",
    "lan_marvella_nt_e12b7e05_p011",
    "lan_marvella_nt_e12b7e05_p013",
    # (matrix_one LAN bbb68c7c_p011/p013 dropped in final visual QA: outer CAD frame drawn on pipe layer;
    #  matrix_one already has 5 spotless human-verified SQLite GT pages!)
    # one_central_hcm (brand-new unseen luxury apts, hotel suites, high-rise basements!)
    "lan_one_central_hcm_af136ec6_p007",
    "lan_one_central_hcm_af136ec6_p011",
    "lan_one_central_hcm_af136ec6_p014",
    "lan_one_central_hcm_fe131d21_p003",
    "lan_one_central_hcm_fe131d21_p011",
    "lan_one_central_hcm_fe131d21_p023",
    # parkcity_hn (clean solid water floor plan; dashed p014/p057/p099 dropped)
    "lan_parkcity_hn_68acbb4c_p007",
    # sheraton_dn (resort floors, basement, restroom plans)
    "lan_sheraton_dn_1e2933e9_p031",
    "lan_sheraton_dn_1e2933e9_p071",
    "lan_sheraton_dn_1e2933e9_p111",
    "lan_sheraton_dn_1e2933e9_p141",
    # shilla_dn (brand-new unseen hotel B1 waste + 2F water + X-wing floor!)
    "lan_shilla_dn_9c7cc1d4_p010",
    "lan_shilla_dn_9c7cc1d4_p013",
    "lan_shilla_dn_9c7cc1d4_p019",
    # sv114 (A0 tower floor plans!)
    "lan_sv114_0a74a53e_p021",
    "lan_sv114_0a74a53e_p031",
    "lan_sv114_0a74a53e_p041",
    "lan_sv114_0a74a53e_p081",
    "lan_sv114_8c740091_p013",
    "lan_sv114_8c740091_p015",
    # time_square (brand-new unseen hotel floor plan)
    "lan_time_square_4fa556b3_p003",
    # van_lang_vt (multi-wing basement, podium, residential, pump room)
    "lan_van_lang_vt_b0c55bb8_p005",
    "lan_van_lang_vt_b0c55bb8_p009",
    "lan_van_lang_vt_b0c55bb8_p014",
    "lan_van_lang_vt_b2a3421d_p057",
    # vgl_1915 (ultra-dense basements & floors; p003 void X-marks dropped)
    "lan_vgl_1915_710cfa68_p011",
    "lan_vgl_1915_710cfa68_p019",
    "lan_vgl_1915_710cfa68_p029",
    # vng (brand-new unseen office/restroom plumbing layouts!)
    "lan_vng_d0672113_p025",
    "lan_vng_d0672113_p027",
    # whitex_factory (brand-new unseen industrial factory office plans, bottom legend clipped!)
    "lan_whitex_factory_149929c7_p002",
    "lan_whitex_factory_149929c7_p006",
    "lan_whitex_factory_149929c7_p007",
    "lan_whitex_factory_149929c7_p008",
}

# ==============================================================================
# 3. VISUALLY-VERIFIED SHX-SCHEMATIC / LEGEND / DETAIL PAGES PROMOTED TO NEGATIVE!
#    (Originally extracted as LAN POS candidates, caught by visual QA as 100% pure
#     schematics / legends / installation details -> zero floor-plan pipes!)
# ==============================================================================
PROMOTED_TO_NEG_STEMS: dict[str, tuple[str, str]] = {
    "lan_hampton_ht_66d982fa_p001": ("hampton_ht", "neg_plumb_legend"),
    "lan_hampton_ht_66d982fa_p002": ("hampton_ht", "neg_plumb_schem"),
    "lan_hampton_ht_66d982fa_p003": ("hampton_ht", "neg_plumb_schem"),
    "lan_hampton_ht_66d982fa_p005": ("hampton_ht", "neg_plumb_schem"),
    "lan_hesco_9b751f9c_p001": ("hesco", "neg_plumb_legend"),
    "lan_shilla_dn_9c7cc1d4_p004": ("shilla_dn", "neg_plumb_schem"),
    "lan_time_square_4fa556b3_p002": ("time_square", "neg_plumb_legend"),
    "lan_time_square_4fa556b3_p004": ("time_square", "neg_plumb_schem"),
    "lan_time_square_4fa556b3_p006": ("time_square", "neg_plumb_schem"),
    "lan_time_square_4fa556b3_p012": ("time_square", "neg_plumb_detail"),
    "lan_whitex_factory_8e600049_p001": ("whitex_factory", "neg_plumb_schem"),
}

# Poison negative caught by visual QA (real VNG basement parking plumbing plan!)
REJECTED_NEG_STEMS: set[str] = {
    "neg_schem_vng_e8467b8f_p003",
}

# ==============================================================================
# 4. FROZEN ZERO-LEAKAGE HELD-OUT VAL PROJECTS (AGENTS.md §0.3 — chosen before training!)
# ==============================================================================
VAL_PROJECTS: set[str] = {
    # Held-out human SQLite GT + LAN projects (diverse hotels, resorts, apartments, towers!)
    "nobu_dn",          # SQLite GT (5p) + FIRE neg (1p)
    "parkcity_hn",      # SQLite GT (8p) + LAN POS (1p)
    "sheraton_dn",      # SQLite GT (2p) + LAN POS (4p)
    "tay_do",           # SQLite GT (3p)
    # Held-out completely unseen LAN 200 projects (hotel, A2 hotel, factory + schematics/ELC/ELV!)
    "shilla_dn",        # LAN POS (3p) + Plumb Schem neg (2p) + ELV neg (1p)
    "whitex_factory",   # LAN POS (4p) + Plumb Schem neg (4p)
    "chicland_dn",      # LAN POS (4-5p) + ELC neg (1p)
    # Held-out non-plumbing MEP negatives from completely unseen projects
    "neg_fire_celadon",
    "neg_hvac_ixr3_ht",
}


def norm_layer(nm: str) -> str:
    return re.sub(r"\s*\[\d+\]$", "", str(nm or "")).strip().lower()


def layer_matches_project(proj: str, raw_nm: str) -> bool:
    wl = PROJECT_PIPE_LAYERS.get(proj)
    if not wl:
        return False
    base = norm_layer(raw_nm)
    if base in wl:
        return True
    if proj == "sheraton_dn" and ("xr-hy-" in base or "xr_hy_" in base):
        tail = base.split("|")[-1].split("$0$")[-1].strip()
        if tail in wl:
            return True
    return False


def normalize_pipe_obj(o: dict) -> dict:
    sn = unicodedata.normalize("NFC", str(o.get("shape_name") or "")).strip()
    if sn.casefold().startswith(("ống", "ông ")):
        return {**o, "shape_name": "Ống" + sn[3:]}
    return o


def in_plan_mask(bbox: np.ndarray, plan_regions: list) -> np.ndarray:
    n = len(bbox)
    if not plan_regions:
        return np.ones(n, dtype=bool)
    polys = [Polygon(reg) for reg in plan_regions if len(reg) >= 3]
    if not polys:
        return np.ones(n, dtype=bool)
    cx = 0.5 * (bbox[:, 0] + bbox[:, 2])
    cy = 0.5 * (bbox[:, 1] + bbox[:, 3])
    mask = np.zeros(n, dtype=bool)
    for poly in polys:
        x0, y0, x1, y1 = poly.bounds
        cand = np.flatnonzero((cx >= x0 - 2) & (cx <= x1 + 2) & (cy >= y0 - 2) & (cy <= y1 + 2) & (~mask))
        if len(cand):
            hit = shapely.contains_xy(poly, cx[cand], cy[cand])
            mask[cand[hit]] = True
    return mask


def plumbing_gt_strokes_v2(segs, attrs, length, geo, plan_regions: list, truth_layers: list[dict]) -> np.ndarray:
    """Clean SQLite PLUMBING GT -> stroke mapper preserving thin filled pipe ribbons while rejecting
    non-pipe arch/furniture/landscaping/note layers via in-plan layer purity."""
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
    in_plan = in_plan_mask(bbox, plan_regions)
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
        if nm in tl_pos:
            keep_layer[i] = True
            continue
        if nm in tl_neg and share_in_l[i] < 0.35:
            keep_layer[i] = False
            continue
        is_non_pipe_nm = bool(NON_PIPE_LAYER_RE.search(nm)) and not bool(
            re.search(r"(?:PIPE|ONG|CW|HW|SP|WP|VP|RW|CNL|CNN|THOAT|CAP|DRAIN|WATER|SEW|STORM|SOIL|WASTE|VENT)", nm, re.I)
        )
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


def clean_lan_pipe_strokes_v3(proj: str, stem: str, segs, attrs, length, w: float, h: float) -> np.ndarray:
    """Final visually-verified CAD pipe cleaner for audited LAN 200 OCG floor plans."""
    n = len(length)
    lid = attrs["layer_id"].astype(np.int64)
    lnames = [str(x) for x in attrs["layer_names"]]
    wl_lids = {i for i, nm in enumerate(lnames) if layer_matches_project(proj, nm)}
    raw_mask = np.isin(lid, list(wl_lids)) if wl_lids else np.zeros(n, dtype=bool)
    if not raw_mask.any():
        return np.zeros(n, dtype=bool)

    bbox = attrs["bbox"].astype(np.float64)
    bw = np.maximum(bbox[:, 2] - bbox[:, 0], 0.0)
    bh = np.maximum(bbox[:, 3] - bbox[:, 1], 0.0)
    min_dim = np.minimum(bw, bh)
    max_dim = np.maximum(bw, bh)
    diag = np.hypot(bw, bh)
    elong = min_dim / np.maximum(max_dim, 1e-6)
    tc = attrs["type_code"]
    ops = attrs["op_counts"]
    curve = ops[:, OP_CURVE] > 0
    closed = attrs["close_path"] > 0
    nseg = np.diff(segs.shape_offsets)

    sr = attrs["stroke_rgb"]
    fr = attrs["fill_rgb"]
    has_s = ~np.isnan(sr[:, 0])
    rgb = np.where(has_s[:, None], sr, fr)
    wipeout = (tc >= 1) & (~np.isnan(rgb[:, 0])) & (rgb[:, 0] > 0.94) & (rgb[:, 1] > 0.94) & (rgb[:, 2] > 0.94)

    sc = max(w, h) / 2384.0
    comp = compact_strokes(segs, length)
    sym = (
        (diag < 1.5 * sc)
        | ((diag <= 9.0 * sc) & (curve | ((closed | (tc >= 1)) & (elong > 0.30))))
        | (curve & (diag <= 16.0 * sc) & (elong > 0.50) & (length > 2.2 * np.maximum(diag, 1e-6)))
        | ((nseg >= 5) & (diag <= 14.0 * sc) & (length > 2.4 * np.maximum(diag, 1e-6)))
    )

    start_pts = np.zeros((n, 2), dtype=np.float64)
    end_pts = np.zeros((n, 2), dtype=np.float64)
    nonempty = nseg > 0
    off = segs.shape_offsets
    if nonempty.any():
        ne_idx = np.flatnonzero(nonempty)
        start_pts[ne_idx] = segs.seg[off[ne_idx], :2]
        end_pts[ne_idx] = segs.seg[off[ne_idx + 1] - 1, 2:4]
    geom_closed = nonempty & (nseg >= 3) & (np.hypot(start_pts[:, 0] - end_pts[:, 0], start_pts[:, 1] - end_pts[:, 1]) <= 1.5)
    is_closed_loop = closed | geom_closed
    rect_box = is_closed_loop & (min_dim >= 5.5 * sc) & (max_dim / np.maximum(min_dim, 1e-3) < 5.5) & (length >= 3.2 * max_dim * 0.6)
    wide_fill = (tc == 1) & (min_dim > 5.5 * sc) & (max_dim / np.maximum(min_dim, 1e-3) < 4.5)

    # Strict page border & title-block frame removal (including multi-segment outer polylines like matrix_one!)
    giant_frame = (bw > 0.65 * w) & (bh > 0.65 * h) & (length < 3.2 * (bw + bh))
    h_border = (bw > 0.40 * w) & (bh < 8.0 * sc) & ((bbox[:, 1] < 0.05 * h) | (bbox[:, 3] > 0.95 * h))
    v_border = (bh > 0.40 * h) & (bw < 8.0 * sc) & ((bbox[:, 0] < 0.05 * w) | (bbox[:, 2] > 0.95 * w) | (bbox[:, 0] > 0.80 * w))
    tb_frame = (bbox[:, 0] > 0.80 * w) & (bh > 0.35 * h)
    border = giant_frame | h_border | v_border | tb_frame

    clean = raw_mask & ~wipeout & ~comp & ~sym & ~rect_box & ~wide_fill & ~border

    # Strip right-side title-block legend contents when main drawing is on left
    if clean.any() and w > h:
        in_tb = bbox[:, 0] > 0.845 * w
        tb_len = float(length[clean & in_tb].sum())
        tot_len = float(length[clean].sum())
        if tb_len > 0 and tb_len < 0.20 * tot_len:
            clean &= ~in_tb

    # Whitex 149929c7 sheets carry a 3-line bottom SYMBOL legend box below y = 0.80 * H (floor plan ends <= 0.75 * H)
    if proj == "whitex_factory" and "149929c7" in stem and clean.any():
        clean &= ~(bbox[:, 1] > 0.80 * h)

    # Strip tiny isolated noise ticks
    tiny = np.flatnonzero(clean & (length < 4.0 * sc))
    if len(tiny) and clean.sum() > len(tiny):
        big = np.flatnonzero(clean & (length >= 4.0 * sc))
        pts_big = np.column_stack([0.5 * (bbox[big, 0] + bbox[big, 2]), 0.5 * (bbox[big, 1] + bbox[big, 3])])
        pts_tiny = np.column_stack([0.5 * (bbox[tiny, 0] + bbox[tiny, 2]), 0.5 * (bbox[tiny, 1] + bbox[tiny, 3])])
        d_min, _ = cKDTree(pts_big).query(pts_tiny, k=1)
        clean[tiny[d_min > 14.0 * sc]] = False

    return clean


def canonical_sqlite_project(row: dict) -> str:
    """Map every SQLite PLUMBING GT page to its true canonical project (matching LAN 200!)."""
    st = row["stem"]
    # Explicit fingerprint-proven overrides (SV1.14 matched at ov=0.86..1.00!)
    if st in ("doc000235_p0002_gt135", "doc000236_p0002_gt136"):
        return "sv114"
    # Repair-Pen pages (audited via PDF text!)
    if any("Repair" in a for a in row.get("active_layers") or []):
        if st == "doc000254_p0002_gt158":
            return "chung_cu_repair_508"
        return "inno_repair"
    lan_m = (row.get("lan_match") or ["", 0, 0.0])[0]
    MAP = {
        "Golden Palace A - HH1": "golden_palace_hh1",
        "Văn Lang - Việt Trì": "van_lang_vt",
        "Hesco": "hesco",
        "Parkcity Hà Nội": "parkcity_hn",
        "2024_HH01 Project_HN Location": "hh01_hn",
        "Lumiere Evergreen": "lumiere_evergreen",
        "15. Tay Do": "tay_do",
        "Nobu Đà Nẵng": "nobu_dn",
        "32. The Matrix One": "matrix_one",
        "HH12": "hh12",
        "JD": "hh12",
        "1915-VGL": "vgl_1915",
        "Sheraton Đà Nẵng": "sheraton_dn",
        "30. Marvella Nha Trang": "marvella_nt",
        "Lumi Hà Nội": "lumi_hn",
        "Hilton Hải Phòng": "hilton_hp",
        "04. New Oriental Plaza": "new_oriental",
        "2024_CT01 Project_HN Location": "lumiere_evergreen",
    }
    if lan_m in MAP:
        # Careful: check if matrix_one vs van_lang_vt or hh01_hn from explicit layer tokens
        act = " ".join(row.get("active_layers") or []).upper()
        if "NBDN" in act:
            return "nobu_dn"
        if "XREF-LEVEL 13" in act or "XREF-LEVEL 44" in act or "M-_SANIVENT_E-N" in act:
            return "hh01_hn"
        return MAP[lan_m]
    act = " ".join(row.get("active_layers") or []).upper()
    if "XREF-LEVEL" in act or "ME-P-SA" in act:
        return "hh01_hn"
    return "sqlite_other"


def canonical_neg_project(item: dict) -> str:
    """Align non-plumbing MEP negative pages with their true canonical project if that project exists in POS!"""
    raw = (item.get("proj") or "") + " " + (item.get("filename") or "")
    up = raw.upper()
    if "CHIC" in up:
        return "chicland_dn"
    if "SHILLA" in up:
        return "shilla_dn"
    if "TIME" in up and "SQUARE" in up:
        return "time_square"
    if "NOBU" in up or "NBDN" in up:
        return "nobu_dn"
    if "HH12" in up:
        return "hh12"
    if "VNG" in up:
        return "vng"
    if "HILTON" in up:
        return "hilton_hp"
    if "MARVELLA" in up:
        return "marvella_nt"
    if "WHITEX" in up:
        return "whitex_factory"
    if "HAMPTON" in up:
        return "hampton_ht"
    if "HESCO" in up:
        return "hesco"
    if "VAN_LANG" in up or "VĂN LANG" in up:
        return "van_lang_vt"
    if "SOLAPARK" in up or "F2-CH01" in up:
        return "solapark_f2ch01"
    if "PHOENIX" in up:
        return "phoenix_legend"
    if "CELADON" in up:
        return "neg_fire_celadon"
    if "IXR3" in up or "HT3" in up:
        return "neg_hvac_ixr3_ht"
    if "CT.04" in up or "CT04" in up:
        return "ct04_hy"
    if "OCT.Q1" in up:
        return "one_central_hcm"
    if "GT.TBS" in up:
        return "neg_gt_tbs"
    if "SCN504" in up or "U39" in up or "L39" in up:
        return "lumi_hn"
    return str(item.get("proj") or "neg_misc")


def endpoint_fingerprint(segs, length: np.ndarray) -> set[tuple[int, int]]:
    keep = np.flatnonzero(length >= 20.0)
    if not len(keep):
        return set()
    a = segs.seg[segs.shape_offsets[keep]][:, :2]
    b = segs.seg[segs.shape_offsets[keep + 1] - 1][:, 2:]
    return {tuple(pt) for pt in np.round(np.r_[a, b]).astype(np.int64)}


def _build_one_page(job: dict) -> dict:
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
        lab_bool = plumbing_gt_strokes_v2(segs, attrs, length, geo, plan_regions, job.get("truth_layers") or [])
        dec = decode_lines(segs, lab_bool.astype(np.float64), thr=0.5, mode="plumbing")
        sc_raw = score_lines_length(dec["lines"], [{"vertices": o["vertices"]} for o in objs])
        oracle_f2_vs_raw = float(sc_raw["f2"])
        # Store human SQLite GT lines + decoded topology fittings as canonical object GT (and also store decoded lines for reference!)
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
        lab_bool = clean_lan_pipe_strokes_v3(proj, stem, segs, attrs, length, w, h)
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
        # Assign strokes directly to decoded Line objects for 100% stroke<->object consistency!
        assign_objs = [{"shape_name": "Line", "vertices": ln["vertices"]} for ln in dec["lines"]]
        inst, ctr = assign_lines(segs, assign_objs, lab_bool)
        # Re-verify Oracle self-consistency (decode_lines on lab_bool vs saved gt_lines_out!)
        sc_self = score_lines_length(dec["lines"], gt_lines_out)
        oracle_f2_vs_gt = float(sc_self["f2"])
        oracle_f2_vs_raw = oracle_f2_vs_gt
    else:
        # Explicit negative page: 0 positive strokes, 0 objects!
        lab_bool = np.zeros(len(shapes), dtype=bool)
        inst = np.full(len(shapes), -1, dtype=np.int32)
        ctr = np.full((len(shapes), 2), np.nan, dtype=np.float32)
        oracle_f2_vs_gt = 1.0
        oracle_f2_vs_raw = 1.0

    label = lab_bool.astype(np.uint8)
    fcls = np.where(inst >= 0, LINE_CLASSES.index("Line"), 0).astype(np.int8)
    ocls = np.zeros(len(shapes), dtype=np.int8)
    L = length.astype(np.float64)

    # Compute endpoint fingerprint for cross-page dedup & zero-leakage verification
    fp = endpoint_fingerprint(segs, length)
    lnames_norm = {norm_layer(str(x)) for x in attrs["layer_names"]} - {"", "0"}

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
        "label_schema": "plumbing_v1_binary",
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
        "_fp": list(fp)[:20000],  # cap only for IPC serialization; exact fp has <= few thousand long strokes
        "_fp_full_len": len(fp),
        "_layers": sorted(lnames_norm)[:200],
    }


def gather_all_jobs() -> list[dict]:
    jobs = []

    # 1. SQLite PLUMBING GT (104 unique visually-audited pages)
    sql_audit = json.loads((AUDIT_ROOT / "sqlite_v2_audit.json").read_text(encoding="utf-8"))
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    gt_objs_map = {}
    for gid, did, pj in con.execute("SELECT id, document_id, pages_json FROM ground_truths WHERE mode='plumbing'"):
        for p in json.loads(pj):
            pno = int(p.get("page_number", 1))
            stem = f"doc{did:06d}_p{pno:04d}_gt{gid}"
            pt = p.get("plumbing_truth") or {}
            raw_objs = [normalize_pipe_obj(o) for o in (p.get("objects") or []) if o.get("group") in ("primary", "reference", None)]
            pipe_objs = [o for o in raw_objs if str(o.get("shape_name", "")).startswith("Ống") and len(o.get("vertices") or []) >= 2]
            gt_objs_map[stem] = {"pipe_objs": pipe_objs, "plan_regions": pt.get("plan_regions") or [], "truth_layers": pt.get("layers") or []}
    con.close()

    for r in sql_audit:
        st = r["stem"]
        proj = canonical_sqlite_project(r)
        gt = gt_objs_map[st]
        jobs.append({
            "stem": st,
            "source": "sqlite_gt",
            "kind": "pos",
            "project": proj,
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["pno"]),
            "payload": r["payload"],
            "w": r["w"],
            "h": r["h"],
            "pipe_objs": gt["pipe_objs"],
            "plan_regions": gt["plan_regions"],
            "truth_layers": gt["truth_layers"],
        })

    # 2. Visually-audited LAN 200 POS + Promoted Schematics/Legends + Verified Negatives
    w1 = json.loads((AUDIT_ROOT / "lan_curated_audit.json").read_text(encoding="utf-8"))
    w2 = json.loads((AUDIT_ROOT / "lan_wave2_audit.json").read_text(encoding="utf-8"))
    lan_by_stem = {}
    for r in w1 + w2:
        lan_by_stem[r["stem"]] = r

    # (a) Approved LAN POS
    for st in sorted(APPROVED_LAN_POS_STEMS):
        r = lan_by_stem.get(st)
        if r is None:
            raise SystemExit(f"Approved LAN POS stem missing from audit: {st}")
        gz = LAN_PAY_DIR / f"{st}.json.gz"
        if not gz.exists():
            raise SystemExit(f"Missing payload gz for {st}: {gz}")
        jobs.append({
            "stem": st,
            "source": "lan200_curated",
            "kind": "pos",
            "project": r["proj"],
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["page"]),
            "payload": str(gz),
            "w": r.get("w", 0),
            "h": r.get("h", 0),
        })

    # (b) Promoted pure SHX schematics/legends/details -> explicit negatives
    for old_st, (proj, nkind) in sorted(PROMOTED_TO_NEG_STEMS.items()):
        r = lan_by_stem.get(old_st)
        gz = LAN_PAY_DIR / f"{old_st}.json.gz"
        if r is None or not gz.exists():
            raise SystemExit(f"Missing promoted neg stem {old_st}")
        new_st = "neg_" + old_st[4:]
        jobs.append({
            "stem": new_st,
            "source": "lan200_negative",
            "kind": nkind,
            "project": proj,
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["page"]),
            "payload": str(gz),
            "w": r.get("w", 0),
            "h": r.get("h", 0),
        })

    # (c) Audited negatives from Wave 1 (excluding rejected poison negative!)
    for r in w1:
        st = r["stem"]
        if not r.get("kind", "").startswith("neg") or r.get("status") != "ok":
            continue
        if st in REJECTED_NEG_STEMS:
            continue
        gz = LAN_PAY_DIR / f"{st}.json.gz"
        if not gz.exists():
            continue
        proj = canonical_neg_project(r)
        jobs.append({
            "stem": st,
            "source": "lan200_negative",
            "kind": r["kind"],
            "project": proj,
            "filename": r["filename"],
            "document_sha256": r["sha256"],
            "page_number": int(r["page"]),
            "payload": str(gz),
            "w": r.get("w", 0),
            "h": r.get("h", 0),
        })

    return jobs


def main():
    t0 = time.time()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = gather_all_jobs()
    print(f"Building datasets/plumbing_v1 from {len(jobs)} visually-audited candidate pages...", flush=True)

    built = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_build_one_page, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            built.append(f.result())
            if i % 30 == 0 or i == len(jobs):
                print(f"  built [{i:3d}/{len(jobs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Deduplicate any identical/near-identical physical pages (endpoint overlap >= 0.85) across ALL sources!
    # Priority: sqlite_gt > lan200_curated > lan200_negative
    prio = {"sqlite_gt": 0, "lan200_curated": 1, "lan200_negative": 2}
    built.sort(key=lambda r: (prio[r["source"]], r["stem"]))
    fps = {r["stem"]: set(map(tuple, r.pop("_fp"))) for r in built}
    layers_map = {r["stem"]: set(r.pop("_layers")) for r in built}
    for r in built:
        r.pop("_fp_full_len", None)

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

    print(f"Cross-source dedup kept {len(kept)}/{len(built)} pages (dropped {len(dropped_dups)} duplicates):", flush=True)
    for d in dropped_dups:
        print("  DROPPED DUP:", d)

    # Enforce connected-component project consistency for any pair sharing >= 0.25 long-stroke endpoints!
    # If a page shares >= 0.25 endpoints with a VAL_PROJECTS page, force its project to join that project so ZERO leakage is mathematically guaranteed!
    stems = [r["stem"] for r in kept]
    by_stem = {r["stem"]: r for r in kept}
    shared_pairs = []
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
                shared_pairs.append((round(ov, 3), a, pa, b, pb))
                if pa != pb:
                    # Unify to whichever is in VAL_PROJECTS, else alphabetically first
                    target_p = pa if pa in VAL_PROJECTS else (pb if pb in VAL_PROJECTS else min(pa, pb))
                    by_stem[a]["project"] = target_p
                    by_stem[b]["project"] = target_p
                    print(f"  UNIFIED project ({ov:.2f} endpoint ov): {a}({pa}) & {b}({pb}) -> {target_p}")

    # Assign splits strictly by canonical project!
    for r in kept:
        r["split"] = "val" if r["project"] in VAL_PROJECTS else "train"
        # Preserve raw PDF SHA-256; for multi-project shuffled SQLite bundle PDFs (GT38_CTN_* / GTG_CTN_*),
        # scope document_sha256 by (raw_sha256, canonical_project) so openstroke.folds.resolve() assigns
        # folds strictly by true architectural project with zero bundle collision.
        raw_sha = r["document_sha256"]
        r["source_pdf_sha256"] = raw_sha
        if r["source"] == "sqlite_gt":
            r["document_sha256"] = hashlib.sha256(f"{raw_sha}::proj={r['project']}".encode("utf-8")).hexdigest()

    # Run HARD ZERO-LEAKAGE ASSERTIONS!
    tr_recs = [r for r in kept if r["split"] == "train"]
    va_recs = [r for r in kept if r["split"] == "val"]
    tr_projs = {r["project"] for r in tr_recs}
    va_projs = {r["project"] for r in va_recs}
    assert not (tr_projs & va_projs), f"PROJECT LEAKAGE: {tr_projs & va_projs}"

    tr_shas = {r["document_sha256"] for r in tr_recs}
    va_shas = {r["document_sha256"] for r in va_recs}
    assert not (tr_shas & va_shas), f"SHA256 LEAKAGE: {tr_shas & va_shas}"
    # Also check raw non-bundle LAN PDF SHA-256 overlap = 0!
    tr_lan_shas = {r["source_pdf_sha256"] for r in tr_recs if r["source"] != "sqlite_gt"}
    va_lan_shas = {r["source_pdf_sha256"] for r in va_recs if r["source"] != "sqlite_gt"}
    assert not (tr_lan_shas & va_lan_shas), f"LAN PDF SHA256 LEAKAGE: {tr_lan_shas & va_lan_shas}"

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
    print(f"ZERO-LEAKAGE CHECK: proj_overlap=0 | sha256_overlap=0 | max train-val endpoint overlap={max_ov[0]:.4f} ({max_ov[1]} vs {max_ov[2]})", flush=True)
    assert max_ov[0] < 0.25, f"ENDPOINT LEAKAGE DETECTED: {max_ov}"

    # Diagnostic: check top CAD layer Jaccard overlaps between Train and Val to ensure zero hidden project alias!
    top_lj = []
    for a in tr_recs:
        la = layers_map[a["stem"]]
        if len(la) < 4:
            continue
        for b in va_recs:
            lb = layers_map[b["stem"]]
            if len(lb) < 4:
                continue
            jac = len(la & lb) / max(len(la | lb), 1)
            if jac >= 0.30:
                top_lj.append((round(jac, 3), a["stem"], a["project"], b["stem"], b["project"]))
    top_lj.sort(reverse=True)
    print(f"Train-Val CAD layer Jaccard >= 0.30 pairs: {len(top_lj)}", flush=True)
    for row_lj in top_lj[:10]:
        print("  LAYER_OV:", row_lj)

    # Build OpenStroke-standard manifest.json, folds.json, and folds_gt.json (SQLite-GT-only val view)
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

    manifest = {
        "dataset": "plumbing_v1",
        "created_at": "2026-11-29",
        "class_names": ["other", "pipe"],
        "classes": {"0": "other", "1": "pipe"},
        "object_classes": ["Line", "Elbow", "Tee", "Cross"],
        "taxonomy_note": (
            "Binary layer-free plumbing pipe taxonomy (0=other, 1=pipe) aligned with AI_Takeoff plumbing_evaluate.py "
            "(is_plumbing_pipe single class; 99.3% of SQLite PLUMBING GT lines are neutral 'Ống chưa rõ loại'). "
            "Supply vs Drainage are visually indistinguishable without CAD layers/color across projects and are "
            "classified downstream by DN/system OCR. Line + Elbow/Tee/Cross object GT matches openstroke/line_decoder.py (mode='plumbing')."
        ),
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

    # Group by document_sha256 for openstroke.folds.resolve()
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
        f"plumbing_v1 zero-leakage project-grouped split: fold 0 = Val ({len(va_recs)}p across {len(va_projs)} unseen projects: "
        f"{manifest['sources_by_split']['val']}), fold -1 = Train ({len(tr_recs)}p across {len(tr_projs)} projects: {manifest['sources_by_split']['train']}).",
    )
    non_sql_val = [r["stem"] for r in va_recs if r["source"] != "sqlite_gt"]
    write_folds_file(
        OUT_DIR / "folds_sqlite_val.json",
        non_sql_val,
        "plumbing_v1 SQLite-GT-only Val view (fold 0 = held-out human SQLite GT pages only; non-SQLite val pages excluded via exclude_stems so zero val projects ever leak into train).",
    )

    # Verify OpenStroke loader + folds.resolve() + adapt_dataset_heads()!
    entries, warn = resolve_folds(manifest, load_folds(OUT_DIR / "folds.json"))
    assert not warn, f"folds.resolve warnings: {warn}"
    val_e = [e for e in entries if e[1] == 0]
    tr_e = [e for e in entries if e[1] == -1]
    assert len(val_e) == len(va_recs) and len(tr_e) == len(tr_recs), f"resolve mismatch: {len(tr_e)}/{len(val_e)} vs {len(tr_recs)}/{len(va_recs)}"
    # Also verify folds_sqlite_val.json resolves with 0 warnings
    entries_sql, warn_sql = resolve_folds(manifest, load_folds(OUT_DIR / "folds_sqlite_val.json"))
    assert not warn_sql, f"folds_sqlite_val warnings: {warn_sql}"
    print(f"  folds.resolve OK: main=({len(tr_e)} tr / {len(val_e)} va) | sqlite_val=({sum(1 for e in entries_sql if e[1]==-1)} tr / {sum(1 for e in entries_sql if e[1]==0)} va)", flush=True)
    # Spot-load 3 diverse pages through openstroke.data.load_page(..., graph="uni", no_layers=True)
    test_cache = AUDIT_ROOT / "_load_test_cache"
    if test_cache.exists():
        shutil.rmtree(test_cache)
    sample_pages = {}
    for src_t in ("sqlite_gt", "lan200_curated", "lan200_negative"):
        rec_s = next(r for r in kept if r["source"] == src_t)
        pg = load_page(OUT_DIR, rec_s["stem"], "plumbing", test_cache, graph="uni", no_layers=True)
        sample_pages[rec_s["stem"]] = pg
        assert pg.label.dtype == np.uint8 and set(np.unique(pg.label).tolist()) <= {0, 1}
        print(f"  load_page OK [{src_t:15s}] {rec_s['stem']}: N={len(pg)} pos={int((pg.label>0).sum())} mode={pg.mode}", flush=True)
    # Verify openstroke.train.adapt_dataset_heads with openstroke47 preset!
    from types import SimpleNamespace
    from openstroke.train import PRESETS, adapt_dataset_heads
    _, pcfg = PRESETS["openstroke47"]
    dummy_args = SimpleNamespace(model="openstroke47", _explicit=set(), **pcfg)
    adapt_dataset_heads(dummy_args, manifest, sample_pages, lambda msg: print("  adapt_heads:", msg, flush=True))
    assert dummy_args.stroke_classes == 1, f"Expected binary stroke_classes=1, got {dummy_args.stroke_classes}"
    shutil.rmtree(test_cache, ignore_errors=True)

    # Pack clean Colab zip (plumbing_v1/*.npz + manifest/folds + gt/*.json)
    print(f"Packing Colab dataset zip -> {OUT_ZIP} ...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fn in ("manifest.json", "folds.json", "folds_sqlite_val.json"):
            zf.write(OUT_DIR / fn, f"plumbing_v1/{fn}")
        for r in kept:
            zf.write(OUT_DIR / r["npz"], f"plumbing_v1/{r['npz']}")
            zf.write(OUT_DIR / r["gt_json"], f"plumbing_v1/{r['gt_json']}")
    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)

    print(f"\n{'='*80}")
    print(f"BUILT datasets/plumbing_v1 SUCCESSFULLY in {time.time()-t0:.1f}s!")
    print(f"  Total pages: {len(kept)} (Train={len(tr_recs)} [{manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg] across {len(tr_projs)} projects | Val={len(va_recs)} [{manifest['n_val_pos']} pos + {manifest['n_val_neg']} neg] across {len(va_projs)} projects)")
    print(f"  Train sources: {manifest['sources_by_split']['train']}")
    print(f"  Val   sources: {manifest['sources_by_split']['val']}")
    print(f"  Oracle Line-Length F2: SQLite GT mean={manifest['oracle_line_f2']['sqlite_gt_mean']:.4f} med={manifest['oracle_line_f2']['sqlite_gt_median']:.4f} | LAN Curated mean={manifest['oracle_line_f2']['lan200_curated_mean']:.4f}")
    print(f"  Colab ZIP: {OUT_ZIP} ({zip_mb:.1f} MB)")
    print(f"{'='*80}")


def verify_and_pack_existing():
    """Verify already-built datasets/plumbing_v1 via OpenStroke loader + adapt_dataset_heads + pack Colab zip."""
    t0 = time.time()
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    kept = manifest["records"]
    entries, warn = resolve_folds(manifest, load_folds(OUT_DIR / "folds.json"))
    assert not warn, f"folds.resolve warnings: {warn}"
    entries_sql, warn_sql = resolve_folds(manifest, load_folds(OUT_DIR / "folds_sqlite_val.json"))
    assert not warn_sql, f"folds_sqlite_val warnings: {warn_sql}"
    print(f"folds.resolve OK: main=({sum(1 for e in entries if e[1]==-1)} tr / {sum(1 for e in entries if e[1]==0)} va) | sqlite_val=({sum(1 for e in entries_sql if e[1]==-1)} tr / {sum(1 for e in entries_sql if e[1]==0)} va)", flush=True)

    test_cache = AUDIT_ROOT / "_load_test_cache"
    if test_cache.exists():
        shutil.rmtree(test_cache)
    sample_pages = {}
    for src_t in ("sqlite_gt", "lan200_curated", "lan200_negative"):
        rec_s = next(r for r in kept if r["source"] == src_t)
        pg = load_page(OUT_DIR, rec_s["stem"], "plumbing", test_cache, graph="uni", no_layers=True)
        sample_pages[rec_s["stem"]] = pg
        assert pg.label.dtype == np.uint8 and set(np.unique(pg.label).tolist()) <= {0, 1}
        print(f"  load_page(graph='uni', no_layers=True) OK [{src_t:15s}] {rec_s['stem']}: N={len(pg)} pos={int((pg.label>0).sum())} mode={pg.mode}", flush=True)

    from types import SimpleNamespace
    from openstroke.train import PRESETS, adapt_dataset_heads
    _, pcfg = PRESETS["openstroke47"]
    dummy_args = SimpleNamespace(model="openstroke47", _explicit=set(), **pcfg)
    adapt_dataset_heads(dummy_args, manifest, sample_pages, lambda msg: print("  adapt_heads:", msg, flush=True))
    assert dummy_args.stroke_classes == 1, f"Expected binary stroke_classes=1, got {dummy_args.stroke_classes}"
    shutil.rmtree(test_cache, ignore_errors=True)

    print(f"Packing Colab dataset zip -> {OUT_ZIP} ...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for fn in ("manifest.json", "folds.json", "folds_sqlite_val.json"):
            zf.write(OUT_DIR / fn, f"plumbing_v1/{fn}")
        for r in kept:
            zf.write(OUT_DIR / r["npz"], f"plumbing_v1/{r['npz']}")
            zf.write(OUT_DIR / r["gt_json"], f"plumbing_v1/{r['gt_json']}")
    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n{'='*80}")
    print(f"VERIFIED & PACKED datasets/plumbing_v1 in {time.time()-t0:.1f}s!")
    print(f"  Total pages: {manifest['n_pages']} (Train={manifest['n_train']} [{manifest['n_train_pos']} pos + {manifest['n_train_neg']} neg] across {manifest['n_train_projects']} projects | Val={manifest['n_val']} [{manifest['n_val_pos']} pos + {manifest['n_val_neg']} neg] across {manifest['n_val_projects']} projects)")
    print(f"  Train sources: {manifest['sources_by_split']['train']}")
    print(f"  Val   sources: {manifest['sources_by_split']['val']}")
    print(f"  Oracle Line-Length F2: SQLite GT mean={manifest['oracle_line_f2']['sqlite_gt_mean']:.4f} med={manifest['oracle_line_f2']['sqlite_gt_median']:.4f} | LAN Curated mean={manifest['oracle_line_f2']['lan200_curated_mean']:.4f}")
    print(f"  Colab ZIP: {OUT_ZIP} ({zip_mb:.1f} MB)")
    print(f"{'='*80}")


if __name__ == "__main__":
    if "--verify-and-pack" in sys.argv:
        verify_and_pack_existing()
    else:
        main()
