"""Unit & integration tests for "Miệng gió" restoration and full downstream HVAC FE parity enrichment."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.geometry import page_segments
from openstroke.hvac_enrich import (
    ALL_TEXT_FITTING_NAMES,
    build_hvac_topology,
    enrich_hvac_standalone,
)
from openstroke.hvac_faces import detect_inner_mieng_gio, faces_first_hybrid, load_classifier
from openstroke.objects import HVAC6_MERGE, HVAC_CLASSES, MIENG_GIO_CLS, class_of, merge6


def _seg_shape(pts_pairs, layer="0", fill=False):
    items = [["l", [float(x0), float(y0)], [float(x1), float(y1)]] for x0, y0, x1, y1 in pts_pairs]
    return {
        "items": items,
        "type": "fs" if fill else "s",
        "color": [0.0, 0.0, 0.0],
        "fill": [0.0, 0.0, 0.0] if fill else None,
        "width": 0.35,
        "layer": layer,
    }


def _rect_box(x0, y0, x1, y1):
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def test_mieng_gio_taxonomy_and_legacy_compat():
    assert "Miệng gió" in HVAC_CLASSES
    assert HVAC_CLASSES[MIENG_GIO_CLS] == "Miệng gió"
    assert class_of("Miệng gió") == MIENG_GIO_CLS
    assert class_of("Volume Control Damper") == MIENG_GIO_CLS
    assert HVAC6_MERGE["Miệng gió"] is None
    assert merge6(MIENG_GIO_CLS) is None


def test_detect_inner_mieng_gio_variants_and_anti_fp_guards():
    # Duct 1: x=0..100, y=0..20 (horizontal)
    # Duct 2: x=150..250, y=0..20 (horizontal)
    # Duct 3 (crossed by architectural/pipe grid pass-through lines): x=300..400, y=0..20
    ducts = [
        {"shape_name": "Duct", "vertices": [[0, 0], [100, 0], [100, 20], [0, 20]]},
        {"shape_name": "Duct", "vertices": [[150, 0], [250, 0], [250, 20], [150, 20]]},
        {"shape_name": "Duct", "vertices": [[300, 0], [400, 0], [400, 20], [300, 20]]},
    ]

    shapes = []
    # 1) Louver-grid damper inside Duct 1 (4 outer walls + centerline splitting into 2 halves): x=20..32, y=6..14
    for seg_p in _rect_box(20, 6, 32, 14):
        shapes.append(_seg_shape([seg_p]))
    shapes.append(_seg_shape([(20, 10, 32, 10)]))  # internal louver divider
    shapes.append(_seg_shape([(24, 6, 24, 14), (28, 6, 28, 14)]))

    # 2) Single-item closed 4-edge empty damper inside Duct 1: x=60..70, y=7..13
    shapes.append(_seg_shape(_rect_box(60, 7, 70, 13)))

    # 3) Damper covering a dimension size_label (should be REJECTED!): x=170..182, y=6..14
    shapes.append(_seg_shape(_rect_box(170, 6, 182, 14)))
    shapes.append(_seg_shape([(173, 10, 179, 10)]))

    # 4) Filled damper on Duct 2: x=210..220, y=7..13
    shapes.append(_seg_shape(_rect_box(210, 7, 220, 13), fill=True))

    # 5) Xref-layer damper inside Duct 2 (should be REJECTED): x=230..240, y=7..13
    shapes.append(_seg_shape(_rect_box(230, 7, 240, 13), layer="ARCH|DAMPER"))

    # 6) Empty multi-segment accidental splice inside Duct 2 (NOT single4, NO interior strokes -> REJECTED): x=155..165, y=7..13
    for seg_p in _rect_box(155, 7, 165, 13):
        shapes.append(_seg_shape([seg_p]))

    # 7) EI60 hatch / pass-through grid inside Duct 3 (long pass-through lines extending across entire duct -> REJECTED):
    shapes.append(_seg_shape([(302, 7, 398, 7), (302, 13, 398, 13), (340, 1, 340, 19), (350, 1, 350, 19)]))

    segs = page_segments(shapes)
    layer_names = ["0", "ARCH|DAMPER"]
    attrs = {
        "layer_names": np.array(layer_names),
        "layer_id": np.array([layer_names.index(s["layer"]) for s in shapes], dtype=np.int32),
        "type_code": np.array([1 if s["type"] == "fs" else 0 for s in shapes], dtype=np.int8),
        "fill_opacity": np.array([1.0 if s["type"] == "fs" else 0.0 for s in shapes], dtype=np.float32),
    }

    detected = detect_inner_mieng_gio(ducts, segs, attrs=attrs, size_labels=[(176.0, 10.0)])
    assert len(detected) == 3, f"Expected 3 valid Miệng gió (louver, single4, filled), got {len(detected)}: {detected}"
    assert all(o["shape_name"] == "Miệng gió" for o in detected)
    cxs = sorted(Polygon(o["vertices"]).centroid.x for o in detected)
    assert cxs == pytest.approx([26.0, 65.0, 215.0], abs=0.5)

    # Without layer_names (0-layer mode), still detects cleanly (4 since xref filter disabled without layer metadata)
    det_nl = detect_inner_mieng_gio(ducts, segs, attrs=None, size_labels=[(176.0, 10.0)])
    assert len(det_nl) == 4


def test_detect_inner_mieng_gio_square_wide_short_duct_and_reject_transverse_vcd():
    """Verify square diffusers (across 85-95%, along/across ~1.0) & wide grilles in short ducts are detected,
    while narrow transverse VCD dampers (along/across < 0.85) stay rejected."""
    ducts = [
        {"shape_name": "Duct", "vertices": [[0, 0], [80, 0], [80, 20], [0, 20]]},     # hosts square 4-way diffuser + transverse VCD
        {"shape_name": "Duct", "vertices": [[100, 0], [125, 0], [125, 16], [100, 16]]},  # short duct hosting wide 90% egg-crate grille
    ]
    shapes = []
    # 1) Square 4-way ceiling diffuser (17x17 inside 20-wide duct: across=0.85, along/across=1.0, X diagonals)
    shapes.append(_seg_shape(_rect_box(15, 1.5, 32, 18.5)))
    shapes.append(_seg_shape([(15, 1.5, 32, 18.5), (15, 18.5, 32, 1.5)]))
    # 2) Narrow transverse VCD damper (6x16 inside 20-wide duct: along/across=0.375 -> REJECTED!)
    shapes.append(_seg_shape(_rect_box(55, 2.0, 61, 18.0)))
    shapes.append(_seg_shape([(55, 2.0, 61, 18.0)]))
    # 3) Wide rectangular egg-crate grille inside short 25-long duct (18x14.5: across=0.91, along/dlen=0.72, grid lines)
    shapes.append(_seg_shape(_rect_box(103, 0.75, 121, 15.25)))
    shapes.append(_seg_shape([(103, 8.0, 121, 8.0), (109, 0.75, 109, 15.25), (115, 0.75, 115, 15.25)]))

    segs = page_segments(shapes)
    det = detect_inner_mieng_gio(ducts, segs, attrs=None)
    assert len(det) == 2, f"Expected 2 Miệng gió (square diffuser + wide short-duct grille), got {len(det)}: {det}"
    cxs = sorted(Polygon(o["vertices"]).centroid.x for o in det)
    assert cxs == pytest.approx([23.5, 112.0], abs=0.5)


def test_build_hvac_topology_and_standalone_enrichment():
    # Two connected runs + Elbow 90 + Chân rẽ + 1 Miệng gió + OCR/text labels for all 12 text fittings + 800x400 DN
    objs = [
        {"shape_name": "Duct", "vertices": [[0, 0], [50, 0], [50, 16], [0, 16]], "DN": ["800x400"]},
        {"shape_name": "Elbow", "vertices": [[50, 0], [66, 0], [66, 16], [50, 16]]},
        {"shape_name": "Duct", "vertices": [[50, 16], [66, 16], [66, 70], [50, 70]], "DN": ["800x400"]},
        {"shape_name": "Chân rẽ", "vertices": [[20, -6], [28, -6], [30, 0], [18, 0]]},
        {"shape_name": "Miệng gió", "vertices": [[15, 5], [25, 5], [25, 11], [15, 11]]},
    ]
    topo = build_hvac_topology(objs)
    assert len({o["pipe_id"] for o in topo[:4]}) == 1
    assert topo[4]["pipe_id"] == topo[0]["pipe_id"]
    assert topo[4]["DN"] == ["800x400"]
    assert topo[4]["connectors"] == []
    assert 2 in topo[0]["connectors"] and 1 in topo[1]["connectors"]

    # Text data with exact + embedded + multiplier labels + note rejection
    text_data = {
        "rec_texts": [
            "VCD", "MFD", "FD", "NRD", "MD", "PBD", "VAV", "FSD", "CSD", "PRD",
            "6xEAG+OBD", "C/W VD", "LINEAR BAR GRILLE c/w OBD - FREE AREA 65%", "800x400",
        ],
        "rec_boxes": [
            [10, 18, 22, 22], [30, 18, 42, 22], [44, 18, 52, 22], [10, 26, 20, 30], [25, 26, 35, 30],
            [40, 26, 50, 30], [10, 34, 22, 38], [26, 34, 36, 38], [40, 34, 52, 38], [54, 18, 66, 22],
            [70, 5, 95, 10], [70, 12, 86, 16], [200, 200, 320, 210], [72, 17, 94, 22],
        ],
    }
    enr = enrich_hvac_standalone(objs, text_data=text_data)
    names = [o["shape_name"] for o in enr]
    for tf_name in ALL_TEXT_FITTING_NAMES:
        assert tf_name in names, f"Missing text fitting {tf_name} in {names}"
    assert names.count("OBD") == 1, "Prose legend note must be rejected"
    obd = next(o for o in enr if o["shape_name"] == "OBD")
    assert obd.get("quantity") == 6
    assert obd["DN"] == ["800x400"]
    vcd = next(o for o in enr if o["shape_name"] == "VCD")
    assert vcd["DN"] == ["800x400"]


def test_doc191_full_extract_hvac_parity_in_aitakeoff_venv():
    """Verify OpenStroke + enrich_hvac_with_extract_hvac preserves Miệng gió, 12 text fittings, DN, Elbow angles & graph on doc 191."""
    py_ai = Path(r"F:\Source_code\AI_Takeoff\BE\.venv\Scripts\python.exe")
    job_res = Path(r"F:\Source_code\AI_Takeoff\BE\data\runs\job-002034\result.json")
    draw_dir = Path(r"F:\Source_code\AI_Takeoff\BE\data\drawing_data\document-000191")
    gt_file = ROOT / "datasets/e13_v7_clean/gt/doc000191_p0001_gt120.json"
    draw_cands = sorted(p for p in draw_dir.glob("page-0001.v*.json.gz") if ".view." not in p.name) if draw_dir.exists() else []
    if not (py_ai.exists() and job_res.exists() and draw_cands and gt_file.exists()):
        pytest.skip("AI_Takeoff venv or doc 191 run artifacts unavailable")
    draw_gz = draw_cands[-1]

    code = f"""
import gzip, json, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, r"{ROOT}")
from openstroke.hvac_enrich import enrich_hvac_with_extract_hvac
from openstroke.hvac_faces import detect_inner_mieng_gio
from openstroke.geometry import page_segments
from openstroke.build import shape_attributes

old = json.loads(Path(r"{job_res}").read_text(encoding="utf-8"))["pages"][0]["result"]
pay = json.loads(gzip.decompress(Path(r"{draw_gz}").read_bytes()))
shapes = pay.get("shapes") or pay.get("drawings") or []
gt = json.loads(Path(r"{gt_file}").read_text(encoding="utf-8"))
base = [o for o in gt if o["shape_name"] != "Miệng gió"]
segs = page_segments(shapes)
attrs = shape_attributes(shapes, segs)
dampers = detect_inner_mieng_gio(base, segs, attrs=attrs)
po = old.get("provider_outputs") or {{}}
out = enrich_hvac_with_extract_hvac(
    base + dampers,
    shapes,
    ocr=po.get("ocr"),
    vector_text=po.get("vector_text"),
    symbol_detections=po.get("symbol_detections"),
    page_width=old.get("page_width"),
    page_height=old.get("page_height"),
    page_number=1,
    graph_id="g191",
    axis_id="a191",
    document_id="doc191",
    path_file="C3-CH01_BASEMENT [14].pdf",
)
c = Counter(o["shape_name"] for o in out["detected_shapes"])
print(json.dumps({{
    "counts": dict(c),
    "scale_k": out["scale_k"],
    "has_text_result": bool(out["text_result"]),
    "n_norm": len(out["normalized_objects"]),
    "n_graph": len(out["graph"]),
    "n_dn": sum(1 for o in out["detected_shapes"] if o.get("DN")),
    "n_conn": sum(1 for o in out["detected_shapes"] if o.get("connectors")),
}}, ensure_ascii=False))
"""
    proc = subprocess.run([str(py_ai), "-c", code], capture_output=True, text=True, check=True)
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    cnt = summary["counts"]
    assert cnt.get("Miệng gió", 0) >= 188
    assert cnt.get("MFD", 0) == 87 or cnt.get("MFD", 0) >= 60  # matches extract_hvac add_text_fittings
    assert cnt.get("FD", 0) >= 50
    assert cnt.get("OBD", 0) >= 35
    assert cnt.get("NRD", 0) >= 30
    assert cnt.get("Elbow 90", 0) >= 50
    assert summary["scale_k"] and abs(summary["scale_k"] - 123.76) < 2.0
    assert summary["has_text_result"] is True
    assert summary["n_dn"] > 300
    assert summary["n_conn"] > 300
    assert summary["n_graph"] > 100
