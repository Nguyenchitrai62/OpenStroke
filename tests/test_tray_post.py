"""TRAY post-processing (cable tray / busway fittings) through the app path: app/hvac_app.py -> app/phu_kien_app.py -> phu_kien_thang_mang."""
from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "app"):          # app/ is on sys.path when the app runs as a script
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app import hvac_app  # noqa: E402
from openstroke.geometry import canonicalize_shapes, page_segments  # noqa: E402

NAMES = ["other", "cable_tray", "busway"]
# 10 pt wide trays, one drawing per wall line
ELBOW = [(0, -5, 105, -5), (0, 5, 95, 5), (105, -5, 105, 100), (95, 5, 95, 100)]
TEE = [(0, -5, 200, -5), (0, 5, 95, 5), (105, 5, 200, 5), (95, 5, 95, 100), (105, 5, 105, 100)]


def _shape(*lines, layer="A"):
    return {"items": [["l", [x0, y0], [x1, y1]] for x0, y0, x1, y1 in lines], "type": "s", "color": [0, 0, 0],
            "fill": None, "width": 0.5, "dashes": "[] 0", "closePath": False, "layer": layer}


def _job(tmp_path, groups, names=NAMES):
    """groups: [(class index, [shape, ...]), ...] -> a finished app job whose model output gives each shape that class."""
    raw, cls = [], []
    for c, shapes in groups:
        raw += shapes
        cls += [c] * len(shapes)
    for i, s in enumerate(raw):
        s["seqno"] = i
    f = tmp_path / "page.json.gz"
    f.write_bytes(gzip.compress(json.dumps({"shapes": raw, "width": 600, "height": 600}).encode()))
    shapes, parents = canonicalize_shapes(raw, return_parents=True)
    k = np.asarray(cls)[np.asarray(parents)]
    cp = np.full((len(shapes), 3), 0.02)
    cp[np.arange(len(shapes)), k] = 0.96
    data = {"payload": str(f), "prob": 1 - cp[:, 0], "cls_prob": cp, "class_names": names,
            "segs": page_segments(shapes), "parent_index": np.asarray(parents)}
    return {"page": 1, "data": data}


def _run(job, thr=0.5):
    return hvac_app._run_tray(job, {"name": "page.pdf"}, thr)


def _arr(res, key, dtype):
    return np.frombuffer(base64.b64decode(res[key]), dtype)


@pytest.mark.parametrize("walls, name", [(ELBOW, "co"), (TEE, "tê")])
def test_one_fitting_per_junction(tmp_path, walls, name):
    noise = [_shape((300, 300, 420, 310)), _shape((310, 400, 330, 480))]
    job = _job(tmp_path, [(1, [_shape(w) for w in walls]), (0, noise)])
    res = _run(job)
    assert res["counts"] == {name: 1}, res["counts"]
    assert res["system"] == "tray" and res["objects"] == len(res["polys"]) == 1
    assert res["selected"] == len(walls)
    json.dumps(res)                                                 # the app sends it as JSON

    n, m = len(job["data"]["prob"]), len(job["data"]["segs"].seg)
    inst, sinst = _arr(res, "inst", np.int32), _arr(res, "sinst", np.int32)
    assert len(inst) == len(_arr(res, "cls", np.int8)) == n and len(sinst) == len(_arr(res, "scls", np.int8)) == m
    assert inst.max() <= 0 and (inst[len(walls):] == -1).all()      # strokes the model calls "other" are never painted


def test_result_is_repeatable_and_module_state_is_restored(tmp_path):
    from phu_kien_app import _mod

    pk, cm = _mod()
    before = (pk.gom_dai, cm.gom_dai, cm._bo_khe_giua, cm.PHU_CHI_MANH_RA)
    job = _job(tmp_path, [(1, [_shape(w) for w in TEE])])
    a, b = _run(job), _run(job)
    assert a["counts"] == b["counts"] and a["polys"] == b["polys"]
    assert (pk.gom_dai, cm.gom_dai, cm._bo_khe_giua, cm.PHU_CHI_MANH_RA) == before


def test_busway_is_counted_apart_from_tray(tmp_path):
    far = [(x0, y0 + 300, x1, y1 + 300) for x0, y0, x1, y1 in TEE]
    res = _run(_job(tmp_path, [(1, [_shape(w) for w in ELBOW]), (2, [_shape(w) for w in far])]))
    assert res["counts"] == {"co": 1, "tê busway": 1}, res["counts"]
    assert {t["name"] for t in res["tray_lop"]} == {"cable_tray", "busway"}


def test_threshold_and_empty_page(tmp_path):
    job = _job(tmp_path, [(1, [_shape(w) for w in ELBOW])])
    assert _run(job, thr=0.99)["objects"] == 0                      # nothing above the threshold: empty result, no error
    assert _run(_job(tmp_path, [(0, [_shape(w) for w in ELBOW])]))["counts"] == {}


@pytest.mark.parametrize("names", [None, ["other", "main", "branch"]])
def test_model_without_tray_classes_gets_a_clear_error(tmp_path, names):
    with pytest.raises(RuntimeError, match="cable_tray"):
        _run(_job(tmp_path, [(1, [_shape(w) for w in ELBOW])], names=names))


def test_run_logic_dispatches_tray(tmp_path, monkeypatch):
    job = dict(_job(tmp_path, [(1, [_shape(w) for w in TEE])]), doc="d1")
    monkeypatch.setitem(hvac_app.DOCS, "d1", {"name": "page.pdf"})
    res = hvac_app.run_logic(job, 0.5, system="tray")
    assert res["system"] == "tray" and res["counts"] == {"tê": 1}
    assert hvac_app.run_logic(job, 0.5, system="none")["objects"] == 0


def test_viewer_offers_tray():
    html = (ROOT / "app" / "hvac_viewer.html").read_text(encoding="utf-8")
    assert 'name="postsys" value="tray"' in html


def test_tray_walls_outside_the_fittings_are_returned_for_the_viewer(tmp_path):
    """The run between fittings keeps its own colour; walls are cut exactly at the fitting outline, so nothing is left bare."""
    import shapely

    res = _run(_job(tmp_path, [(1, [_shape(w) for w in ELBOW]), (2, [_shape((300, 300, 500, 300)), _shape((300, 310, 500, 310))]),
                               (0, [_shape((300, 400, 500, 400))])]))
    body, cls = _arr(res, "body", np.float32).reshape(-1, 4), _arr(res, "body_cls", np.int8)
    assert res["body_names"][1:] == ["thân máng", "thân busway"]
    assert (cls == 2).sum() == 2 and len(body) == len(cls)
    fit = shapely.unary_union([shapely.Polygon(p["v"]) for p in res["polys"]])
    green = shapely.unary_union(shapely.linestrings(body[cls == 1].reshape(-1, 2, 2)))
    assert green.intersection(fit.buffer(-0.05)).length < 1e-3
    walls = shapely.unary_union(shapely.linestrings(np.array(ELBOW, float).reshape(-1, 2, 2)))
    assert walls.difference(fit.buffer(0.2)).difference(green.buffer(0.05)).length < 1e-3


# ------------------------------------------------------------------ outlines from the drawn strokes (theo_mat)
JOINTED_TEE = [(0, 0, 0, 100), (10, 0, 10, 35), (10, 35, 20, 45), (20, 45, 26, 45), (26, 45, 26, 55), (26, 55, 20, 55), (20, 55, 10, 65),
               (10, 65, 10, 100), (0, 28, 10, 28), (0, 72, 10, 72), (0, 0, 10, 0), (0, 100, 10, 100)]


def test_tee_outline_follows_the_strokes_and_an_unconnected_branch_counts(tmp_path):
    """Branch capped at once (nothing attached): still a tee, and its outline is the drawn one between the two joint lines."""
    import shapely

    res = _run(_job(tmp_path, [(1, [_shape(w) for w in JOINTED_TEE])]))
    assert res["counts"] == {"tê": 1}
    want = shapely.Polygon([(0, 28), (10, 28), (10, 35), (20, 45), (26, 45), (26, 55), (20, 55), (10, 65), (10, 72), (0, 72)])
    got = shapely.Polygon(res["polys"][0]["v"])
    assert got.symmetric_difference(want).area < 0.02 * want.area


def _box(cx, cy, u, length, w=10):
    u = np.asarray(u, float) / np.hypot(*u)
    n = np.array([-u[1], u[0]]) * w / 2
    p = np.array([cx, cy], float)
    q = p + u * length
    c = [p + n, q + n, q - n, p - n]
    return [_shape((*c[i], *c[(i + 1) % 4])) for i in range(4)]


def test_two_straight_runs_meeting_at_an_angle_are_an_elbow(tmp_path):
    a = np.radians(30)
    runs = _box(200, 200, (-1, 0), 100) + _box(200, 200, (np.cos(a), np.sin(a)), 100)
    res = _run(_job(tmp_path, [(1, runs)]))
    assert res["counts"].get("co") == 1 and "tê" not in res["counts"]


def test_crossing_runs_and_slanted_cuts_are_not_fittings():
    hvac_app._run_tray   # the app puts the module on sys.path
    import phu_kien_app

    phu_kien_app._mod()
    from phu_kien_thang_mang.theo_mat import tinh_chinh

    def seg(*boxes):
        return np.array([it for b in boxes for s in b for it in [(*s["items"][0][1], *s["items"][0][2])]], float)

    cross = seg(_box(100, 200, (1, 0), 200), _box(200, 100, (0.2, 1), 200))
    assert tinh_chinh([], cross, np.arange(len(cross)), [10.0]) == []
