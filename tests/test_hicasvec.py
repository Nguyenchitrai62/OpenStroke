"""Bit-exact parity and integration tests for HicasVec (HVC1) columnar loading and inference."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from openstroke.hicasvec import (
    HVCPage,
    decode_bytes,
    decode_columnar,
    encode_hvc,
    hvc_shape_layers,
    hvc_to_e0_arrays,
    hvc_visual_style,
    is_hicasvec_file,
    is_hicasvec_page,
    strip_payload_suffix,
)
from openstroke.infer import _is_payload_file, list_sources, payload_arrays, validate_payload
from openstroke.line_decoder import _visual_style_from_shapes, postprocess_lines
from openstroke.results import Results, Strokes
from openstroke.sources import default_drawings_dir, latest_payload_path, load_payload, load_source, payload_version


def _rich_cad_payload() -> dict:
    """Synthetic CAD page covering every HVC1 op, compound split rule, guard, extra shape, and style edge case."""
    shapes: list[dict] = [
        # 0: single straight line (high-precision float64 coords to exercise f64_patches)
        {
            "items": [["l", [10.1234567890123, 20.9876543210987], [110.5555555555555, 20.9876543210987]]],
            "type": "s",
            "color": [1.0, 0.0, 0.0],
            "width": 0.48,
            "layer": "L_PIPE_B",
            "seqno": 100,
            "dashes": "[3 3] 0",
            "stroke_opacity": 0.9,
        },
        # 1: continuous polyline + cubic bezier (OP_LINE + OP_LINE_CONT + OP_CURVE_CONT)
        {
            "items": [
                ["l", [0.0, 0.0], [30.0, 0.0]],
                ["l", [30.0, 0.0], [30.0, 20.0]],
                ["c", [30.0, 20.0], [40.0, 20.0], [45.0, 30.0], [45.0, 40.0]],
            ],
            "type": "s",
            "color": [0.0, 0.5, 1.0],
            "width": 0.35,
            "layer": "L_PIPE_A",
            "seqno": 101,
            "dashes": "[] 0",
            "closePath": False,
        },
        # 2: compound stroked closed collar (4 lines) + inner V-crease (2 lines) -> MUST split into 2 shapes
        {
            "items": [
                ["l", [50.0, 50.0], [90.0, 50.0]],
                ["l", [90.0, 50.0], [85.0, 70.0]],
                ["l", [85.0, 70.0], [55.0, 70.0]],
                ["l", [55.0, 70.0], [50.0, 50.0]],
                ["l", [60.0, 55.0], [70.0, 65.0]],
                ["l", [70.0, 65.0], [80.0, 55.0]],
            ],
            "type": "s",
            "color": [0.0, 0.0, 0.0],
            "width": 0.24,
            "layer": "L_PIPE_A",
            "seqno": 105,
            "closePath": True,
        },
        # 3: disconnected stroked sub-paths + OP_RECT atomic inside compound -> MUST split into 3 shapes
        {
            "items": [
                ["l", [10.0, 100.0], [25.0, 100.0]],
                ["re", [30.0, 100.0, 50.0, 120.0], 1],
                ["l", [80.0, 100.0], [95.0, 100.0]],
            ],
            "type": "s",
            "color": [0.2, 0.2, 0.2],
            "width": 0.18,
            "layer": None,
            "closePath": True,
        },
        # 4: filled compound (type='f') -> MUST NOT split
        {
            "items": [
                ["l", [120.0, 10.0], [140.0, 10.0]],
                ["l", [160.0, 10.0], [180.0, 10.0]],
                ["re", [120.0, 20.0, 140.0, 30.0], -1],
            ],
            "type": "f",
            "fill": [0.1, 0.8, 0.2],
            "fill_opacity": 0.5,
            "even_odd": True,
            "layer": "L_FILL",
            "seqno": 200,
        },
        # 5: extra_shape with 'qu' quad + line (compound stroked) -> exercises extra_shapes splice + split!
        {
            "items": [
                ["l", [10.0, 140.0], [30.0, 140.0]],
                ["qu", [[40.0, 140.0], [60.0, 140.0], [40.0, 155.0], [60.0, 155.0]]],
            ],
            "type": "s",
            "color": [0.4, 0.1, 0.7],
            "width": 0.30,
            "layer": "L_QUAD",
            "seqno": "305",  # non-int seqno -> exercises seqno_overrides
            "closePath": True,
        },
        # 6: empty shape (no items)
        {
            "items": [],
            "type": "s",
            "color": [0.0, 0.0, 0.0],
            "width": 0.24,
            "layer": "L_EMPTY",
        },
        # 7: invisible white compound (>= 64 disconnected items, rgb >= 0.98) -> MUST NOT split (F361 guard)
        {
            "items": [["l", [float(k * 5), 170.0], [float(k * 5 + 2), 170.0]] for k in range(70)],
            "type": "s",
            "color": [0.99, 0.99, 1.0],
            "width": 0.12,
            "layer": "L_WHITE",
            "seqno": 400,
        },
        # 8: stipple dot cloud (>= 256 tiny disconnected 0.10pt strokes) -> MUST NOT split (F361 guard)
        {
            "items": [["l", [float(k * 2), 185.0], [float(k * 2) + 0.10, 185.0]] for k in range(260)],
            "type": "s",
            "color": [0.3, 0.3, 0.3],
            "width": 0.10,
            "layer": "L_STIPPLE",
            "seqno": 401,
        },
        # 9: fill-and-stroke ('fs') with standalone bezier + rect
        {
            "items": [
                ["c", [150.0, 80.0], [160.0, 70.0], [170.0, 70.0], [180.0, 80.0]],
                ["re", [150.0, 90.0, 180.0, 110.0], 1],
            ],
            "type": "fs",
            "color": [0.0, 0.0, 0.0],
            "fill": [0.9, 0.9, 0.0],
            "width": 0.25,
            "layer": "L_PIPE_B",
            "seqno": 450,
        },
    ]
    return {
        "shapes": shapes,
        "bbox_all": [0.0, 0.0, 220.0, 200.0],
        "document_metadata": {"page_width": 220.0, "page_height": 200.0, "rotation": 0},
    }


def _assert_e0_equal(a_arr: dict, a_info: dict, b_arr: dict, b_info: dict) -> None:
    assert set(a_arr.keys()) == set(b_arr.keys())
    for k in a_arr:
        va, vb = a_arr[k], b_arr[k]
        assert va.dtype == vb.dtype, f"dtype mismatch on {k}: {va.dtype} vs {vb.dtype}"
        assert va.shape == vb.shape, f"shape mismatch on {k}: {va.shape} vs {vb.shape}"
        if np.issubdtype(va.dtype, np.floating):
            np.testing.assert_array_equal(np.isnan(va), np.isnan(vb), err_msg=f"NaN mask mismatch on {k}")
            m = ~np.isnan(va)
            np.testing.assert_array_equal(va[m], vb[m], err_msg=f"float mismatch on {k}")
        else:
            np.testing.assert_array_equal(va, vb, err_msg=f"array mismatch on {k}")

    for k in ("shapes", "raw_shapes", "canonicalized", "width", "height"):
        assert a_info[k] == b_info[k], f"info[{k}] mismatch: {a_info[k]} vs {b_info[k]}"
    np.testing.assert_array_equal(a_info["parent_index"], b_info["parent_index"])
    np.testing.assert_array_equal(a_info["segments"].seg, b_info["segments"].seg)
    np.testing.assert_array_equal(a_info["segments"].owner, b_info["segments"].owner)
    np.testing.assert_array_equal(a_info["segments"].shape_offsets, b_info["segments"].shape_offsets)


@pytest.mark.parametrize("canonicalize", [True, False])
@pytest.mark.parametrize("compression", ["none", "gzip", "zstd"])
def test_hvc_columnar_e0_bit_exact_parity(canonicalize: bool, compression: str):
    if compression == "zstd":
        pytest.importorskip("zstandard")
    pay = _rich_cad_payload()
    blob = encode_hvc(pay, compression=compression, level=3, include_svg=False, include_f64_patches=True)

    page = decode_columnar(blob)
    assert is_hicasvec_page(page)

    # Columnar fast path vs legacy dict path
    arr_hvc, info_hvc = hvc_to_e0_arrays(page, mode="hvac", stem="test_page", canonicalize=canonicalize)
    arr_ref, info_ref = payload_arrays(pay, mode="hvac", stem="test_page", canonicalize=canonicalize)
    _assert_e0_equal(arr_hvc, info_hvc, arr_ref, info_ref)

    # Also verify payload_arrays() auto-dispatches on both HVCPage and raw bytes
    arr_b, info_b = payload_arrays(blob, mode="hvac", stem="test_page", canonicalize=canonicalize)
    _assert_e0_equal(arr_b, info_b, arr_ref, info_ref)

    # Verify visual style and layer helpers match dict versions exactly
    ref_shapes = pay["shapes"]
    assert hvc_shape_layers(page) == [str(s.get("layer") or "") for s in ref_shapes]
    vs_hvc = hvc_visual_style(page)
    vs_ref = _visual_style_from_shapes(ref_shapes)
    for k in vs_ref:
        np.testing.assert_array_equal(vs_hvc[k], vs_ref[k])


def test_hvc_empty_page_and_no_extra_shapes_fast_path():
    # Empty page
    empty = {"shapes": [], "document_metadata": {"page_width": 100.0, "page_height": 50.0}}
    blob_e = encode_hvc(empty, compression="gzip", level=1)
    arr_h, info_h = payload_arrays(blob_e, canonicalize=True)
    arr_r, info_r = payload_arrays(empty, canonicalize=True)
    _assert_e0_equal(arr_h, info_h, arr_r, info_r)

    # Standard-only page (no extra_shapes): exercises zero-copy segment split fast path
    pay = _rich_cad_payload()
    pay["shapes"] = [s for i, s in enumerate(pay["shapes"]) if i != 5]
    blob_s = encode_hvc(pay, compression="gzip", level=1)
    arr_h2, info_h2 = payload_arrays(blob_s, canonicalize=True)
    arr_r2, info_r2 = payload_arrays(pay, canonicalize=True)
    _assert_e0_equal(arr_h2, info_h2, arr_r2, info_r2)
    assert info_h2["canonicalized"] is True and info_h2["shapes"] > info_h2["raw_shapes"]


def test_sources_discovery_and_loaders(tmp_path: Path):
    pay = _rich_cad_payload()
    be = tmp_path / "BE"
    dd = be / "data" / "drawing_data"
    doc_dir = dd / "document-000042"
    doc_dir.mkdir(parents=True)

    # Legacy v3 + HVC1 gz + HVC1 zst + SVG sidecar + view file
    p_v3 = doc_dir / "page-0001.v3.json.gz"
    p_v3.write_bytes(gzip.compress(json.dumps(pay).encode("utf-8")))
    (doc_dir / "page-0001.v11.view.json.gz").write_bytes(b"view")
    (doc_dir / "page-0001.hvc1.svg.gz").write_bytes(b"svg")
    assert default_drawings_dir(be) == dd
    assert latest_payload_path(dd, 42, 1) == p_v3
    assert payload_version(p_v3) == 3

    p_hvc_gz = doc_dir / "page-0001.hvc1.gz"
    p_hvc_gz.write_bytes(encode_hvc(pay, compression="gzip", level=1))
    assert latest_payload_path(dd, 42, 1) == p_hvc_gz
    assert payload_version(p_hvc_gz) == 1

    if importlib_has("zstandard"):
        p_hvc_zst = doc_dir / "page-0001.hvc1.zst"
        p_hvc_zst.write_bytes(encode_hvc(pay, compression="zstd", level=3))
        assert latest_payload_path(dd, 42, 1) == p_hvc_zst
        src_fast = load_source(p_hvc_zst)
        assert is_hicasvec_page(src_fast)
        src_dict = load_payload(p_hvc_zst)
        assert isinstance(src_dict, dict) and len(src_dict["shapes"]) == len(pay["shapes"])

    # Sidecar and view files must NOT be treated as payload files
    assert not is_hicasvec_file(doc_dir / "page-0001.hvc1.svg.gz")
    assert not _is_payload_file(doc_dir / "page-0001.hvc1.svg.gz")
    assert not _is_payload_file(doc_dir / "page-0001.v11.view.json.gz")
    assert _is_payload_file(p_hvc_gz)
    assert strip_payload_suffix("page-0001.hvc1.zst") == "page-0001"
    assert strip_payload_suffix("page-0001.hvc1.gz") == "page-0001"
    assert strip_payload_suffix("page-0001.v3.json.gz") == "page-0001.v3"


def test_postprocess_lines_accepts_hvc1(tmp_path: Path):
    pay = _rich_cad_payload()
    blob = encode_hvc(pay, compression="gzip", level=1)
    p_hvc = tmp_path / "page-0001.hvc1.gz"
    p_hvc.write_bytes(blob)

    _, info_ref = payload_arrays(pay, canonicalize=True)
    n = info_ref["shapes"]
    prob = np.zeros(n, dtype=np.float32)
    prob[:4] = 0.95
    raw = Results(Strokes(prob, np.ones(n, dtype=bool)), path="p", threshold=0.5, arch="test")

    # Binary stroke model path (cls_prob=None -> decode_lines)
    out_dict = postprocess_lines(pay, raw, mode="plumbing")
    out_file = postprocess_lines(p_hvc, raw, mode="plumbing")
    out_bytes = postprocess_lines(blob, raw, mode="plumbing")
    out_page = postprocess_lines(decode_columnar(blob), raw, mode="plumbing")
    for out in (out_file, out_bytes, out_page):
        assert out["lines"] == out_dict["lines"]
        assert out["fittings"] == out_dict["fittings"]

    # Multi-class stroke model path (cls_prob != None -> decode_fire_network, exercises hvc_visual_style)
    cls_prob = np.zeros((n, 3), dtype=np.float32)
    cls_prob[:, 0] = 0.95
    cls_prob[:4, 0] = 0.05
    cls_prob[:2, 1] = 0.90
    cls_prob[2:4, 2] = 0.90
    raw_mc = Results(
        Strokes(prob, np.ones(n, dtype=bool), cls_prob=cls_prob, class_names=["other", "main", "branch"]),
        path="p", threshold=0.5, arch="test",
    )
    mc_dict = postprocess_lines(pay, raw_mc, mode="fire")
    mc_page = postprocess_lines(decode_columnar(blob), raw_mc, mode="fire")
    assert mc_page["lines"] == mc_dict["lines"]
    assert mc_page["fittings"] == mc_dict["fittings"]


def test_openstroke_predict_hvc1_parity(tmp_path: Path):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    from openstroke import OpenStroke, Predictor
    from openstroke.features import FEATURE_NAMES, N_FEATURES
    from openstroke.models import build

    m = build("openstroke45", N_FEATURES, dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32, img_pretrained=False).eval()
    ckpt = tmp_path / "tiny.pt"
    torch.save({
        "model": m.state_dict(),
        "config": dict(m.config),
        "args": {"window": 256},
        "feature_names": list(FEATURE_NAMES),
        "threshold": 0.5,
        "tta": 1,
    }, ckpt)

    pay = _rich_cad_payload()
    blob_gz = encode_hvc(pay, compression="gzip", level=1)
    page_col = decode_columnar(blob_gz)

    src_dir = tmp_path / "pages"
    src_dir.mkdir()
    (src_dir / "p1.json").write_text(json.dumps(pay), encoding="utf-8")
    p_hvc = src_dir / "p2.hvc1.gz"
    p_hvc.write_bytes(blob_gz)
    (src_dir / "p2.hvc1.svg.gz").write_bytes(gzip.compress(b"{}"))  # sidecar must be ignored!

    model = OpenStroke(ckpt, device="cpu", threads=1)
    r_dict = model.predict(pay)[0]
    r_col = model.predict(page_col)[0]
    r_bytes = model.predict(blob_gz)[0]
    r_file = model.predict(p_hvc, save=True, project=tmp_path / "out", name="run")[0]
    r_dir = model.predict(src_dir)

    assert len(r_dir) == 2
    assert (tmp_path / "out" / "run" / "p2.npz").exists()
    for r in (r_col, r_bytes, r_file, r_dir[0], r_dir[1]):
        np.testing.assert_array_equal(r.prob, r_dict.prob)
        np.testing.assert_array_equal(r.valid, r_dict.valid)

    # Legacy Predictor.predict_payload also accepts HVCPage and bytes directly
    pred = Predictor(ckpt, device="cpu", threads=1)
    leg_col = pred.predict_payload(page_col)
    leg_bytes = pred.predict_payload(blob_gz)
    np.testing.assert_array_equal(leg_col["prob"], r_dict.prob)
    np.testing.assert_array_equal(leg_bytes["prob"], r_dict.prob)


def importlib_has(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None
