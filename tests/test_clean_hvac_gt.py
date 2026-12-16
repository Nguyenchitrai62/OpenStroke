"""Regression tests for deterministic HVAC Ground Truth Cleaner (`tools/clean_hvac_gt.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.clean_hvac_gt import clean_one_page


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _save_synth_page(tmp_path: Path, stem: str, objs: list[dict], extra_segs: list[tuple[list[float], float, int]] | None = None):
    """Build minimal valid .npz + .json pair for clean_one_page."""
    segs = []
    offs = [0]
    widths = []
    rgbs = []
    ops = []
    # Add perimeter segments of all objects
    for o in objs:
        vs = o["vertices"]
        for k in range(len(vs)):
            p0, p1 = vs[k], vs[(k + 1) % len(vs)]
            segs.append([p0[0], p0[1], p1[0], p1[1]])
            offs.append(len(segs))
            widths.append(0.48)
            rgbs.append([0.0, 0.0, 0.0])
            ops.append([1, 0, 0, 0])
    for s_xy, w, is_c in (extra_segs or []):
        segs.append(s_xy)
        offs.append(len(segs))
        widths.append(w)
        rgbs.append([0.0, 0.0, 0.0])
        ops.append([0 if is_c else 1, 1 if is_c else 0, 0, 0])

    seg_arr = np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 4), np.float32)
    off_arr = np.asarray(offs, dtype=np.int64)
    w_arr = np.asarray(widths, dtype=np.float32)
    rgb_arr = np.asarray(rgbs, dtype=np.float32) if rgbs else np.zeros((0, 3), np.float32)
    op_arr = np.asarray(ops, dtype=np.int32) if ops else np.zeros((0, 4), np.int32)
    lengths = np.hypot(seg_arr[:, 2] - seg_arr[:, 0], seg_arr[:, 3] - seg_arr[:, 1]) if len(seg_arr) else np.zeros((0,), np.float32)

    src_gt = tmp_path / f"{stem}_in.json"
    dst_gt = tmp_path / f"{stem}_out.json"
    src_npz = tmp_path / f"{stem}.npz"
    src_gt.write_text(json.dumps(objs, ensure_ascii=False), encoding="utf-8")
    np.savez(
        src_npz,
        segments=seg_arr,
        shape_offsets=off_arr,
        width=w_arr,
        stroke_rgb=rgb_arr,
        op_counts=op_arr,
        length=lengths,
        label=np.ones(len(w_arr), dtype=np.uint8),
    )
    return src_gt, src_npz, dst_gt


def test_clean_hvac_gt_core_rules(tmp_path: Path):
    """Verify C1 sliver delete, C5 nested damper delete, inline Chân rẽ -> Eccentric Reducer,
    straight Elbow -> Duct, trapezoid Duct -> Concentric Reducer vuông tròn, and rect Tee -> Duct."""
    objs = [
        # 0: Main horizontal Duct [0..100, 0..20]
        {"shape_name": "Duct", "vertices": _rect(0, 0, 100, 20)},
        # 1: C5 nested MFD damper strictly inside main Duct [40..48, 0.5..19.5] -> DELETED
        {"shape_name": "Chân rẽ", "vertices": _rect(40, 0.5, 48, 19.5)},
        # 2: Inline right-trapezoid at right end of main Duct [100..115, 0..20->0..10] mislabeled Chân rẽ -> Eccentric Reducer
        {"shape_name": "Chân rẽ", "vertices": [[100, 0], [115, 0], [115, 10], [100, 20]]},
        # 3: Straight 4-corner rect mislabeled Elbow [115..160, 0..10] -> Duct
        {"shape_name": "Elbow", "vertices": _rect(115, 0, 160, 10)},
        # 4: Straight 4-corner rect mislabeled Tee [160..210, 0..10] -> Duct
        {"shape_name": "Tee", "vertices": _rect(160, 0, 210, 10)},
        # 5: Tapered Concentric trapezoid mislabeled Duct [210..224, 0..10 -> 2..8] with V-triangle -> Concentric Reducer vuông tròn
        {"shape_name": "Duct", "vertices": [[210, 0], [224, 2], [224, 8], [210, 10]]},
        # 6: Genuine side-wall Chân rẽ on bottom of main Duct [20..36, 20..28 -> 24..32]
        {"shape_name": "Chân rẽ", "vertices": [[20, 20], [36, 20], [32, 28], [24, 28]]},
        # 7: C1 flange sliver sitting on narrow end of Chân rẽ [24..32, 28..29.5] -> DELETED
        {"shape_name": "Chân rẽ", "vertices": _rect(24, 28, 32, 29.5)},
    ]
    # Add exact inscribed V-triangle inside object #5 (wide base (210,0)-(210,10), apex at (224,5))
    extra = [
        ([210.0, 0.0, 224.0, 5.0], 0.48, 0),
        ([210.0, 10.0, 224.0, 5.0], 0.48, 0),
    ]
    src_gt, src_npz, dst_gt = _save_synth_page(tmp_path, "vw_synth_test_p0001", objs, extra)
    res = clean_one_page({
        "stem": "vw_synth_test_p0001",
        "split": "train",
        "src_gt": str(src_gt),
        "src_npz": str(src_npz),
        "dst_gt": str(dst_gt),
    })
    out = json.loads(dst_gt.read_text(encoding="utf-8"))
    names = sorted(o["shape_name"] for o in out)
    assert res["n_after"] == 6, f"Expected 6 kept objects (2 deleted), got {names}"
    assert names == sorted([
        "Duct",
        "Eccentric Reducer",
        "Duct",
        "Duct",
        "Concentric Reducer vuông tròn",
        "Chân rẽ",
    ])


def test_clean_hvac_gt_shattered_triangles_and_branch_duct(tmp_path: Path):
    """Verify shattered 3-triangle Chân rẽ vuông tròn reassembly (VW-Val vw_f4af) + rect CR above it -> Duct."""
    objs = [
        # Main horizontal Duct [0..100, 20..40]
        {"shape_name": "Duct", "vertices": _rect(0, 20, 100, 40)},
        # Shattered 3-triangle Chân rẽ vuông tròn on top wall [30..50, 20] -> [35..45, 12]
        {"shape_name": "Chân rẽ", "vertices": [[30, 20], [35, 12], [40, 20]]},
        {"shape_name": "Chân rẽ", "vertices": [[35, 12], [45, 12], [40, 20]]},
        {"shape_name": "Chân rẽ", "vertices": [[45, 12], [50, 20], [40, 20]]},
        # Branch Duct above Chân rẽ [35..45, 0..12] mislabeled Chân rẽ (doesn't touch Duct!) -> Duct
        {"shape_name": "Chân rẽ", "vertices": _rect(35, 0, 45, 12)},
    ]
    src_gt, src_npz, dst_gt = _save_synth_page(tmp_path, "vw_synth_tri_p0001", objs)
    clean_one_page({
        "stem": "vw_synth_tri_p0001",
        "split": "val",
        "src_gt": str(src_gt),
        "src_npz": str(src_npz),
        "dst_gt": str(dst_gt),
    })
    out = json.loads(dst_gt.read_text(encoding="utf-8"))
    names = sorted(o["shape_name"] for o in out)
    assert names == sorted(["Duct", "Chân rẽ vuông tròn", "Duct"])
