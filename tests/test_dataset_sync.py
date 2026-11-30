"""Unit tests for bidirectional AI_Takeoff <-> OpenStroke dataset sync (HVAC, FIRE, PLUMBING)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for p in (str(ROOT), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from publish_dataset_to_aitakeoff import make_display_filename  # noqa: E402
from sync_dataset_from_aitakeoff import (  # noqa: E402
    classify_fire_object,
    classify_plumbing_object,
    compile_fire_objects_to_strokes,
    compile_hvac_objects_to_strokes,
    compile_plumbing_objects_to_strokes,
)


class _DictNpz(dict):
    """Minimal np.load-like container for unit tests."""

    @property
    def files(self) -> list[str]:
        return list(self.keys())


def _make_synthetic_page(
    shapes_segs: list[list[tuple[float, float, float, float]]],
    *,
    labels: list[int],
    ocls: list[int] | None = None,
    oinst: list[int] | None = None,
    type_codes: list[int] | None = None,
    fcls: list[int] | None = None,
    bboxes: list[tuple[float, float, float, float]] | None = None,
) -> _DictNpz:
    n = len(shapes_segs)
    offsets = [0]
    flat = []
    lengths = []
    comp_bboxes = []
    for i, s_list in enumerate(shapes_segs):
        L = 0.0
        xs, ys = [], []
        for x0, y0, x1, y1 in s_list:
            flat.append([x0, y0, x1, y1])
            L += float(np.hypot(x1 - x0, y1 - y0))
            xs.extend([x0, x1])
            ys.extend([y0, y1])
        offsets.append(len(flat))
        lengths.append(L)
        if bboxes is not None:
            comp_bboxes.append(list(bboxes[i]))
        else:
            comp_bboxes.append([min(xs), min(ys), max(xs), max(ys)])

    arr = _DictNpz(
        segments=np.asarray(flat, dtype=np.float32),
        shape_offsets=np.asarray(offsets, dtype=np.int64),
        length=np.asarray(lengths, dtype=np.float32),
        bbox=np.asarray(comp_bboxes, dtype=np.float32),
        label=np.asarray(labels, dtype=np.uint8),
        ocls=np.asarray(ocls if ocls is not None else labels, dtype=np.int8),
        oinst=np.asarray(oinst if oinst is not None else [-1] * n, dtype=np.int32),
        octr=np.zeros((n, 2), dtype=np.float32),
        fcls=np.asarray(fcls if fcls is not None else [0] * n, dtype=np.int8),
        type_code=np.asarray(type_codes if type_codes is not None else [0] * n, dtype=np.int8),
        layer_id=np.zeros(n, dtype=np.int32),
        width=np.full(n, 0.72, dtype=np.float32),
        stroke_rgb=np.zeros((n, 3), dtype=np.float32),
        fill_rgb=np.zeros((n, 3), dtype=np.float32),
        stroke_opacity=np.ones(n, dtype=np.float32),
        fill_opacity=np.zeros(n, dtype=np.float32),
        close_path=np.zeros(n, dtype=np.uint8),
        dashed=np.zeros(n, dtype=np.uint8),
        even_odd=np.zeros(n, dtype=np.uint8),
        op_counts=np.tile(np.array([[1, 0, 0, 0]], dtype=np.int32), (n, 1)),
    )
    return arr


def test_display_filename_tags():
    assert make_display_filename({"stem": "s1", "split": "val", "kind": "pos", "filename": "A.pdf", "page_number": 2}).startswith("[VAL] s1 - A_p2.pdf")
    assert make_display_filename({"stem": "s2", "split": "train", "kind": "pos", "filename": "B.pdf", "page_number": 1}).startswith("[TRN] s2 - B_p1.pdf")
    assert make_display_filename({"stem": "s3", "split": "val", "kind": "neg", "filename": "C.pdf", "page_number": 5}).startswith("[VAL-NEG] s3 - C_p5.pdf")
    assert make_display_filename({"stem": "s4", "split": "train", "kind": "neg_detail", "filename": "D.pdf", "page_number": 3}).startswith("[TRN-NEG] s4 - D_p3.pdf")


def test_hvac_sync_lossless_rename_delete_add():
    # Two rectangular ducts (shapes 0..3 for duct A, shapes 4..7 for duct B) + one background line (shape 8)
    duct_a = [(0, 0, 100, 0), (100, 0, 100, 20), (100, 20, 0, 20), (0, 20, 0, 0)]
    duct_b = [(200, 0, 300, 0), (300, 0, 300, 20), (300, 20, 200, 20), (200, 20, 200, 0)]
    bg_line = [(0, 200, 100, 200)]
    shapes = [[s] for s in duct_a] + [[s] for s in duct_b] + [bg_line]
    # Initial GT has only duct A labeled
    z = _make_synthetic_page(
        shapes,
        labels=[1, 1, 1, 1, 0, 0, 0, 0, 0],
        ocls=[1, 1, 1, 1, 0, 0, 0, 0, 0],
        oinst=[0, 0, 0, 0, -1, -1, -1, -1, -1],
    )
    exp = [{
        "review_id": "p:0",
        "shape_name": "Duct",
        "vertices": [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
    }]

    # 1) Unchanged -> exact lossless zero drift
    upd, gt_out, info = compile_hvac_objects_to_strokes(z, exp, exp)
    assert info["changed"] is False
    assert np.array_equal(upd["label"], z["label"])
    assert np.array_equal(upd["ocls"], z["ocls"])
    assert len(gt_out) == 1

    # 2) Rename Duct -> Elbow vuông (class 3) + add new Duct B polygon
    cur = [
        {"review_id": "p:0", "shape_name": "Elbow vuông", "vertices": exp[0]["vertices"]},
        {"shape_name": "Duct", "vertices": [[200.0, 0.0], [300.0, 0.0], [300.0, 20.0], [200.0, 20.0]]},
    ]
    upd2, gt_out2, info2 = compile_hvac_objects_to_strokes(z, exp, cur)
    assert info2["changed"] is True
    assert info2["objects_renamed"] == 1
    assert info2["objects_new_or_edited"] == 1
    assert np.all(upd2["ocls"][0:4] == 3)
    assert np.all(upd2["label"][4:8] == 1)
    assert np.all(upd2["ocls"][4:8] == 1)
    assert upd2["label"][8] == 0
    assert len(gt_out2) == 2

    # 3) Delete Duct A -> all strokes become 0
    upd3, gt_out3, info3 = compile_hvac_objects_to_strokes(z, exp, [])
    assert info3["objects_deleted"] == 1
    assert int(upd3["label"].sum()) == 0
    assert gt_out3 == []


def test_fire_sync_3cls_lossless_reclassify_add_delete():
    # Shape 0: Main horizontal pipe (0,0)->(100,0)
    # Shape 1: Branch vertical pipe (50,0)->(50,60)
    # Shape 2: Unlabeled vertical pipe (80,0)->(80,60) (user adds it later)
    # Shape 3: Unrelated background line (0,200)->(100,200)
    z = _make_synthetic_page(
        [[(0, 0, 100, 0)], [(50, 0, 50, 60)], [(80, 0, 80, 60)], [(0, 200, 100, 200)]],
        labels=[1, 2, 0, 0],
        ocls=[1, 2, 0, 0],
        oinst=[0, 1, -1, -1],
        fcls=[2, 2, 0, 0],
    )
    exp = [
        {"review_id": "f:L:0", "shape_name": "Main", "kind": "line", "closed": False, "vertices": [[0.0, 0.0], [100.0, 0.0]]},
        {"review_id": "f:L:1", "shape_name": "Branch", "kind": "line", "closed": False, "vertices": [[50.0, 0.0], [50.0, 60.0]]},
        {"review_id": "f:F:0", "shape_name": "Tee", "kind": "fitting", "point_geometry": True, "vertices": [[50.0, 0.0]]},
    ]
    members = {"f:L:0": [0], "f:L:1": [1]}

    assert classify_fire_object(exp[0]) == ("line", 1)
    assert classify_fire_object(exp[1]) == ("line", 2)
    assert classify_fire_object(exp[2]) == ("fitting", 2)

    # 1) Unchanged -> exact lossless
    upd, _, info = compile_fire_objects_to_strokes(z, exp, members, exp)
    assert info["changed"] is False
    assert np.array_equal(upd["label"], z["label"])
    assert np.array_equal(upd["fcls"], z["fcls"])

    # 2) Reclassify Main->Branch on L:0, delete L:1, add new Main on shape 2 + Tee at (80, 0)
    cur = [
        {"review_id": "f:L:0", "shape_name": "Branch", "kind": "line", "closed": False, "vertices": [[0.0, 0.0], [100.0, 0.0]]},
        {"shape_name": "Main", "kind": "line", "closed": False, "vertices": [[80.0, 0.0], [80.0, 60.0]]},
        {"shape_name": "Tee", "kind": "fitting", "point_geometry": True, "vertices": [[80.0, 0.0]]},
    ]
    upd2, gt2, info2 = compile_fire_objects_to_strokes(z, exp, members, cur)
    assert info2["changed"] is True
    assert info2["objects_renamed"] == 1
    assert info2["objects_deleted"] == 1
    assert info2["objects_new_or_edited"] == 1
    assert upd2["label"].tolist() == [2, 0, 1, 0]
    assert upd2["fcls"][2] == 2  # Tee touches (80, 0) endpoint of shape 2
    assert len(gt2["lines"]) == 2 and len(gt2["fittings"]) == 1

    # 3) Plain 'Line' drawn touching Main inherits Main (cls=1)
    cur3 = [
        {"review_id": "f:L:0", "shape_name": "Main", "kind": "line", "closed": False, "vertices": [[0.0, 0.0], [100.0, 0.0]]},
        {"shape_name": "Line", "kind": "line", "closed": False, "vertices": [[100.0, 0.0], [100.0, 50.0]]},
    ]
    _, gt3, _ = compile_fire_objects_to_strokes(z, exp, members, cur3)
    assert [ln["class_id"] for ln in gt3["lines"]] == [1, 1]


def test_plumbing_sync_lossless_thin_ribbon_and_thick_fill_filter():
    # Shape 0: existing pipe line (0,0)->(100,0)
    # Shape 1: newly drawn thin stroked pipe (0,50)->(100,50)
    # Shape 2: newly drawn thin filled ribbon pipe (type_code=1, thickness=2pt) along (0,50)->(100,50)
    # Shape 3: thick filled structural slab (type_code=1, thickness=20pt) overlapping (0,50)->(100,50) -> must stay 0!
    z = _make_synthetic_page(
        [
            [(0, 0, 100, 0)],
            [(0, 50, 100, 50)],
            [(0, 49, 100, 49), (100, 51, 0, 51)],
            [(0, 50, 100, 50)],
        ],
        labels=[1, 0, 0, 0],
        ocls=[1, 0, 0, 0],
        oinst=[0, -1, -1, -1],
        type_codes=[0, 0, 1, 1],
        bboxes=[(0, 0, 100, 0), (0, 50, 100, 50), (0, 49, 100, 51), (0, 40, 100, 60)],
    )
    exp = [
        {"review_id": "p:L:0", "shape_name": "Line", "kind": "line", "display_family": "pipe", "closed": False, "vertices": [[0.0, 0.0], [100.0, 0.0]]},
    ]
    members = {"p:L:0": [0]}

    assert classify_plumbing_object({"shape_name": "Ống cấp nước", "closed": False, "vertices": [[0, 0], [10, 0]]}) == ("line", 1)
    assert classify_plumbing_object({"shape_name": "Elbow", "point_geometry": True, "vertices": [[0, 0]]}) == ("fitting", 1)

    # 1) Unchanged -> exact lossless
    upd, _, info = compile_plumbing_objects_to_strokes(z, exp, members, exp, plan_regions=[[[0, 0], [200, 0], [200, 200], [0, 200]]])
    assert info["changed"] is False
    assert np.array_equal(upd["label"], z["label"])

    # 2) Add new pipe along y=50 + Elbow at (0, 50)
    cur = exp + [
        {"shape_name": "Ống thoát nước", "kind": "line", "closed": False, "vertices": [[0.0, 50.0], [100.0, 50.0]]},
        {"shape_name": "Elbow", "kind": "fitting", "point_geometry": True, "vertices": [[0.0, 50.0]]},
    ]
    upd2, gt2, info2 = compile_plumbing_objects_to_strokes(z, exp, members, cur, plan_regions=[[[0, 0], [200, 0], [200, 200], [0, 200]]])
    assert info2["changed"] is True
    assert upd2["label"].tolist() == [1, 1, 1, 0]  # thin filled ribbon matched; thick 20pt slab excluded!
    assert upd2["fcls"][1] == 1  # Elbow
    assert len(gt2["plan_regions"]) == 1
