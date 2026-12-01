"""F279: ribbon canonicalizer is a per-model setting; ribbon_aug draws the same features a real triangulated ribbon has."""
import numpy as np
import pytest

from openstroke import ribbon
from openstroke.data import (_RIBBON_COLS, _I, LOG_WIDTH, heavy_pen_window, page_from_arrays, ribbonize_window,
                             triangulated_ribbon)
from openstroke.infer import payload_arrays

C_SHAPE = np.array([[150.0, 46.0], [150.0, 70.0], [0.0, 70.0], [0.0, 0.0], [150.0, 0.0], [150.0, 24.0]]) + 100.0


def _payload(shapes):
    return {"shapes": shapes, "document_metadata": {"page_width": 500.0, "page_height": 500.0}}


def _stroke_shape(v, width=0.6, rgb=(0.5, 0.5, 0.5)):
    items = [["l", list(a), list(b)] for a, b in zip(v[:-1], v[1:])]
    return {"items": items, "type": "s", "color": list(rgb), "width": width, "layer": "0",
            "rect": [float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max())]}


def _ribbon_shape(v, half_width, rgb=(0.5, 0.5, 0.5)):
    segs = triangulated_ribbon(v, half_width)
    items = [["l", [s[0], s[1]], [s[2], s[3]]] for s in segs]
    p = segs.reshape(-1, 2)
    return {"items": items, "type": "fs", "color": list(rgb), "fill": list(rgb), "width": 0.0, "layer": "0",
            "rect": [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]}


def _features(shapes, canon: bool):
    with ribbon.enabled(canon):
        arrays, _ = payload_arrays(_payload(shapes), mode="hvac")
        page = page_from_arrays(arrays, "t", mode="hvac", graph=False, no_layers=True)
    order = np.argsort(page.index)
    return page.x[order], page.xy[order], page.pts[order]


def test_resolve_legacy_and_explicit():
    assert ribbon.resolve({"arch": "openstroke49"}) is True
    assert ribbon.resolve({"arch": "openstroke48"}) is False
    assert ribbon.resolve({"arch": "openstroke48", "page_gate": True}) is True
    assert ribbon.resolve({"arch": "openstroke49", "ribbon_canon": False}) is False
    assert ribbon.resolve({}) is False


def test_switch_controls_canonicalizer_and_cache_names():
    shapes = [_ribbon_shape(C_SHAPE, 0.54)]
    arrays, _ = payload_arrays(_payload(shapes), mode="hvac")
    with ribbon.enabled(True):
        assert ribbon.canonicalize_triangulated_ribbons(arrays)[1] == 1
        assert ribbon.cache_tag() == ""
    with ribbon.enabled(False):
        assert ribbon.canonicalize_triangulated_ribbons(arrays)[1] == 0
        assert ribbon.cache_tag() == "r0"


def test_canonicalizer_turns_ribbon_into_heaviest_stroke():
    """The F279 failure: a 1.08 pt grey parking stripe becomes a closed 's' stroke heavier than a 0.96 pt duct."""
    x_on, _, _ = _features([_ribbon_shape(C_SHAPE, 0.54)], canon=True)
    x_off, _, _ = _features([_ribbon_shape(C_SHAPE, 0.54)], canon=False)
    assert x_on[0, _I["type_s"]] == 1 and x_off[0, _I["type_fs"]] == 1
    assert np.expm1(x_on[0, LOG_WIDTH]) / 10 == pytest.approx(1.08, abs=0.02)
    assert x_off[0, LOG_WIDTH] == 0


def test_ribbon_aug_reproduces_real_ribbon_features():
    """ribbonize_window on the stroke version == features the pipeline computes for the real exported ribbon (canon off)."""
    x_real, xy_real, pts_real = _features([_ribbon_shape(C_SHAPE, 0.54)], canon=False)
    x_s, xy_s, pts_s = _features([_stroke_shape(C_SHAPE)], canon=False)
    n = 4   # ribbonize needs a few candidate strokes
    w = {"x": np.repeat(x_s, n, 0), "xy": np.repeat(xy_s.astype(np.float64), n, 0),
         "pts": np.repeat(pts_s.astype(np.float32), n, 0), "label": np.zeros(n, np.int64)}

    class _Rng:   # the real generator, with the drawn ribbon width forced to the exported one
        def __init__(self):
            self.g = np.random.default_rng(0)

        def uniform(self, lo, hi, *a, **k):
            if (lo, hi) == (np.log(0.3), np.log(2.5)):
                return np.full(a[0] if a else k.get("size", 1), np.log(1.08))
            return self.g.uniform(lo, hi, *a, **k)

        def __getattr__(self, k):
            return getattr(self.g, k)

    rng = _Rng()
    ribbonize_window(w, rng)
    got, want = w["x"][0, _RIBBON_COLS], x_real[0, _RIBBON_COLS]
    names = [k for k, v in sorted(_I.items(), key=lambda t: t[1]) if v in set(_RIBBON_COLS.tolist())]
    for n, g, r in zip(names, got, want):
        assert g == pytest.approx(r, abs=0.03), n
    assert np.allclose(w["xy"][0], xy_real[0], atol=0.6)
    assert np.abs(w["pts"][0].astype(np.float64) - pts_real[0].astype(np.float64)).max() < 1.0


def test_heavy_pen_makes_a_style_the_heaviest():
    x_d, _, _ = _features([_stroke_shape(C_SHAPE, width=0.96, rgb=(0, 0, 0))], canon=False)
    x_b, _, _ = _features([_stroke_shape(C_SHAPE + 5, width=0.3, rgb=(0.5, 0.5, 0.5))], canon=False)
    x = np.concatenate([np.repeat(x_d, 3, 0), np.repeat(x_b, 3, 0)])
    before = np.expm1(x[:, LOG_WIDTH].astype(np.float64)).max() / 10
    heavy_pen_window(x, np.random.default_rng(1))
    w = np.expm1(x[:, LOG_WIDTH].astype(np.float64)) / 10
    assert w.max() >= 1.15 * before - 1e-6


def test_straight_fast_path_matches_real_ribbon():
    """Vectorized path for straight strokes == a real exported single-segment ribbon through the pipeline."""
    line = np.array([[120.0, 200.0], [320.0, 260.0]])
    x_real, xy_real, pts_real = _features([_ribbon_shape(line, 0.4)], canon=False)
    x_s, xy_s, pts_s = _features([_stroke_shape(line)], canon=False)
    n = 4
    w = {"x": np.repeat(x_s, n, 0), "xy": np.repeat(xy_s.astype(np.float64), n, 0),
         "pts": np.repeat(pts_s.astype(np.float32), n, 0), "label": np.zeros(n, np.int64)}

    class _Rng:
        def __init__(self):
            self.g = np.random.default_rng(0)

        def uniform(self, lo, hi, *a, **k):
            if (lo, hi) == (np.log(0.3), np.log(2.5)):
                return np.full(a[0] if a else k.get("size", 1), np.log(0.8))
            return self.g.uniform(lo, hi, *a, **k)

        def __getattr__(self, k):
            return getattr(self.g, k)

    ribbonize_window(w, _Rng())
    for c in _RIBBON_COLS:
        assert w["x"][0, c] == pytest.approx(x_real[0, c], abs=0.03), c
    assert np.abs(w["pts"][0].astype(np.float64) - pts_real[0].astype(np.float64)).max() < 0.5
