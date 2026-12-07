"""F280: a white text mask (wipeout) inside a duct is not an air grille; a visible filled damper still is."""
import numpy as np
from shapely.geometry import Polygon

from openstroke.build import shape_attributes
from openstroke.geometry import page_segments
from openstroke.hvac_faces import _invisible_shapes, detect_inner_mieng_gio


def _box(x0, y0, x1, y1, fill, color):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return {"items": [["l", list(a), list(b)] for a, b in zip(pts[:-1], pts[1:])], "type": "fs", "fill": fill, "color": color,
            "width": 0.0, "layer": "AC - Duct exhaust", "closePath": True}


def test_wipeout_is_not_an_air_grille():
    ducts = [{"shape_name": "Duct", "vertices": [[0, 0], [200, 0], [200, 20], [0, 20]]}]
    shapes = [
        _box(30, 6, 46, 14, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),   # text background mask under "1900x400" (blank on paper)
        _box(120, 6, 136, 14, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),   # a visible filled damper
    ]
    segs = page_segments(shapes)
    attrs = shape_attributes(shapes, segs)
    inv = _invisible_shapes(attrs, len(shapes))
    assert inv.tolist() == [True, False]
    det = detect_inner_mieng_gio(ducts, segs, attrs=attrs)
    xs = sorted(Polygon(o["vertices"]).centroid.x for o in det)
    assert len(xs) == 1 and abs(xs[0] - 128.0) < 0.5


def test_white_fill_with_dark_outline_stays_visible():
    shapes = [_box(0, 0, 10, 5, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])]
    segs = page_segments(shapes)
    attrs = shape_attributes(shapes, segs)
    assert _invisible_shapes(attrs, 1).tolist() == [False]
    assert np.isfinite(attrs["fill_rgb"]).all()
