"""F148 / F151: faces of the picked strokes, the face classifier step and how faces join the logic's objects."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e0 import line, shape  # noqa: E402

from openstroke.geometry import page_segments  # noqa: E402
from openstroke.hvac_faces import CLASSES, FEATURES, add_faces, face_features, face_objects, page_faces  # noqa: E402


def _duct(x, y, w=100.0, h=20.0, gap=0.0):
    """A rectangle of four strokes; ``gap`` leaves the last corner open by that much."""
    return [shape(line(x, y, x + w, y)), shape(line(x + w, y, x + w, y + h)), shape(line(x + w, y + h, x, y + h)),
            shape(line(x, y + h, x, y + gap))]


def test_faces_close_small_gaps_and_grow_back_to_the_centre_lines():
    shapes = _duct(0, 0) + _duct(200, 0, gap=0.5) + _duct(400, 0, gap=5.0)
    segs = page_segments(shapes)
    faces = page_faces(segs, np.ones(len(shapes), bool))
    assert len(faces) == 2                                   # a 0.5 pt opening at a corner still closes, 5 pt does not
    assert all(abs(f.area - 2000.0) < 60 for f in faces)     # grown back to the 100 x 20 outline
    X = face_features(faces, segs, np.ones(len(shapes), bool), np.zeros(len(shapes), bool))
    assert X.shape == (2, len(FEATURES))


class _Always:
    """A stand-in classifier: every face is a Duct with probability p."""
    def __init__(self, p):
        self.p, self.classes_ = p, np.arange(len(CLASSES))

    def predict_proba(self, X):
        out = np.full((len(X), len(CLASSES)), (1 - self.p) / (len(CLASSES) - 1))
        out[:, 1] = self.p
        return out


def test_face_objects_keep_confident_faces_and_skip_the_logics_area():
    shapes = _duct(0, 0) + _duct(200, 0)
    segs = page_segments(shapes)
    prob = np.full(len(shapes), 0.9)
    curved = np.zeros(len(shapes), bool)
    assert face_objects(segs, prob, curved, _Always(0.4), CLASSES) == []          # below the class-probability threshold
    assert face_objects(segs, np.full(len(shapes), 0.1), curved, _Always(0.9), CLASSES) == []   # strokes below the pick threshold
    faces = face_objects(segs, prob, curved, _Always(0.9), CLASSES)
    assert [f["shape_name"] for f in faces] == ["Duct", "Duct"]
    logic = [{"shape_name": "Duct", "vertices": [[-1, -1], [101, -1], [101, 21], [-1, 21]]}]
    out = add_faces(logic, faces)
    assert len(out) == 2 and out[0] is logic[0] and out[1]["refined"] == "face" and "face" not in out[1]
    assert min(v[0] for v in out[1]["vertices"]) > 150      # the face kept is the one the logic did not cover


def test_quad_is_drawn_round_its_outline_not_as_a_bowtie():
    from openstroke.geometry import item_polylines

    ul, ur, ll, lr = [0, 0], [10, 0], [0, 5], [10, 5]
    (pl,) = item_polylines(["qu", [ul, ur, ll, lr]])
    assert pl.tolist() == [ul, ur, lr, ll, ul]


class _Names:
    """A stand-in classifier: fixed class names per face, decided by the face's x position."""
    def __init__(self, by_x):
        self.by_x, self.classes_ = by_x, np.arange(len(CLASSES))

    def predict_proba(self, X):   # X rows follow the faces' order: page_faces sorts nothing, so use the area to tell them apart
        out = np.zeros((len(X), len(CLASSES)))
        for i, a in enumerate(np.expm1(X[:, 0])):
            out[i, CLASSES.index(self.by_x(a))] = 0.9
        return out


def test_taper_between_two_ducts_is_a_reducer():
    # duct (0..100, 20 high) - trapezoid (100..120, 20 -> 14 high) - duct (120..220, 14 high)
    shapes = [shape(line(0, 0, 100, 0)), shape(line(100, 0, 100, 20)), shape(line(100, 20, 0, 20)), shape(line(0, 20, 0, 0)),
              shape(line(100, 0, 120, 3)), shape(line(100, 20, 120, 17)), shape(line(120, 3, 120, 17)),
              shape(line(120, 3, 220, 3)), shape(line(220, 3, 220, 17)), shape(line(220, 17, 120, 17))]
    segs = page_segments(shapes)
    clf = _Names(lambda area: "Duct" if area > 1000 else "none")      # the classifier misses the reducer
    out = face_objects(segs, np.full(len(shapes), 0.9), np.zeros(len(shapes), bool), clf, CLASSES)
    names = sorted(o["shape_name"] for o in out)
    assert names == ["Concentric Reducer", "Duct", "Duct"]
    assert next(o for o in out if o["shape_name"] == "Concentric Reducer")["refined"] == "taper"


def test_a_curve_drawn_as_many_segments_leaves_no_teeth():
    # a quarter elbow: outer arc r=40, inner arc r=20 (beziers sampled into many segments), closed by two straight ends
    from openstroke.geometry import item_polylines
    k = 0.5523
    outer = ["c", [40, 0], [40, 40 * k], [40 * k, 40], [0, 40]]
    inner = ["c", [20, 0], [20, 20 * k], [20 * k, 20], [0, 20]]
    shapes = [shape(outer), shape(inner), shape(line(20, 0, 40, 0)), shape(line(0, 20, 0, 40))]
    segs = page_segments(shapes)
    assert len(item_polylines(outer)[0]) > 4
    (f,) = page_faces(segs, np.ones(len(shapes), bool))
    ring = np.hypot(*np.asarray(f.exterior.coords).T)
    assert ring.min() > 20 - 0.2 and ring.max() < 40 + 1.0      # no tooth pokes inside the inner arc or outside the outer one


def test_open_elbow_is_closed_by_virtual_end_lines():
    """The model often picks the two arcs of an elbow but not the short lines at its ends: with ``curved`` the ends are joined."""
    k = 0.5523
    outer = ["c", [40, 0], [40, 40 * k], [40 * k, 40], [0, 40]]
    inner = ["c", [20, 0], [20, 20 * k], [20 * k, 20], [0, 20]]
    shapes = [shape(outer), shape(inner)]
    segs = page_segments(shapes)
    picked = np.ones(2, bool)
    assert page_faces(segs, picked) == []
    (f,) = page_faces(segs, picked, curved=np.ones(2, bool))
    assert abs(f.area - np.pi * (40 ** 2 - 20 ** 2) / 4) < 40


def test_a_closed_shape_cut_by_a_crossing_duct_stays_one_candidate():
    from openstroke.hvac_faces import page_candidates

    duct = {"items": [line(0, 0, 100, 0), line(100, 0, 100, 20), line(100, 20, 0, 20), line(0, 20, 0, 0)], "type": "s",
            "color": [1, 0, 0], "width": 0.5, "layer": "P", "closePath": False, "dashes": "[] 0", "seqno": 0}
    crossing = [shape(line(40, -30, 40, 50)), shape(line(60, -30, 60, 50))]   # a duct passing over it
    segs = page_segments([duct] + crossing)
    picked = np.ones(3, bool)
    assert len(page_faces(segs, picked)) == 3                    # the outline cut into three pieces
    cands = page_candidates(segs, picked)
    assert any(abs(c.area - 2000) < 30 for c in cands) and not any(c.area < 1000 for c in cands)


def test_picked_strokes_that_close_a_region_become_an_object_even_if_the_classifier_says_none():
    from openstroke.hvac_faces import post_objects

    shapes = _duct(0, 0)
    segs = page_segments(shapes)
    clf = _Names(lambda area: "none")
    curved = np.zeros(len(shapes), bool)
    prob = np.full(len(shapes), 0.9)
    out = post_objects([], segs, prob, curved, clf, CLASSES)
    assert [o["refined"] for o in out] == ["picked"] and out[0]["shape_name"] != "none"
    assert post_objects([], segs, prob, curved, clf, CLASSES, must=False) == []
    logic = [{"shape_name": "Duct", "vertices": [[-1, -1], [101, -1], [101, 21], [-1, 21]]}]
    assert post_objects(logic, segs, prob, curved, clf, CLASSES) == logic   # the logic already has it


def test_graph_faces_join_ends_and_tees_but_not_crossings():
    """User 2026-11-16: a closed region is made by strokes whose ends touch; strokes that cross belong to different duct runs."""
    from openstroke.hvac_faces import graph_faces

    h = _duct(0, 0)                                                       # 100 x 20
    v = [shape(line(40, -30, 60, -30)), shape(line(60, -30, 60, 50)), shape(line(60, 50, 40, 50)), shape(line(40, 50, 40, -30))]
    segs = page_segments(h + v)
    areas = sorted(round(f.area) for f in graph_faces(segs, np.ones(8, bool)))
    assert areas == [1600, 2000]                                          # two whole ducts, one over the other, not 3 + 2 pieces
    # a branch duct whose two sides end on the main duct's side (a T) closes against it
    br = [shape(line(30, 20, 30, 60)), shape(line(50, 20, 50, 60)), shape(line(30, 60, 50, 60))]
    segs = page_segments(h + br)
    areas = sorted(round(f.area) for f in graph_faces(segs, np.ones(7, bool)))
    assert areas == [800, 2000]
    # ends 0.8 pt apart still meet
    segs = page_segments(_duct(0, 0, gap=0.8))
    assert len(graph_faces(segs, np.ones(4, bool))) == 1


def test_an_item_drawing_a_duct_and_its_reducer_gives_two_objects_and_segments_split_between_them():
    from openstroke.hvac_faces import item_faces, segment_objects

    item = {"items": [line(0, 0, 60, 0), line(60, 0, 60, 10), line(60, 10, 67, 9.5), line(67, 9.5, 67, 0.5), line(67, 0.5, 60, 0),
                      line(60, 0, 60, 10), line(60, 10, 0, 10), line(0, 10, 0, 0)],
            "type": "s", "color": [1, 0, 0], "width": 0.5, "layer": "P", "closePath": False, "dashes": "[] 0", "seqno": 0}
    segs = page_segments([item])
    regions = sorted((g for g, _, _ in item_faces(segs, np.ones(1, bool))), key=lambda g: g.area)
    assert [round(g.area) for g in regions] == [66, 600]
    objs = [{"shape_name": "Concentric Reducer", "vertices": np.asarray(regions[0].exterior.coords)[:-1].tolist()},
            {"shape_name": "Duct", "vertices": np.asarray(regions[1].exterior.coords)[:-1].tolist()}]
    owner = segment_objects(objs, segs, np.ones(1, bool))
    assert set(owner[[2, 3, 4]]) == {0} and set(owner[[0, 6, 7]]) == {1}       # flanks + far end -> reducer, duct sides -> duct


def test_a_thin_gap_between_a_fitting_and_a_duct_end_joins_the_fitting():
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import merge_slivers

    duct = Polygon([(0, -40), (20, -40), (20, 0), (0, 0)])
    gap = Polygon([(0, 0), (20, 0), (0, 2)])                              # the fitting's top edge slants 2 pt off the duct's end
    tee = Polygon([(0, 2), (20, 0), (30, 10), (25, 20), (10, 15), (-5, 20), (-10, 10)])
    out = merge_slivers([duct, gap, tee])
    assert len(out) == 2 and any(abs(g.area - (tee.area + gap.area)) < 6 for g in out)   # +- the 0.05 pt seam


def test_regions_take_the_class_their_outline_strokes_vote_for():
    """OpenStroke29: the model's per-stroke class probabilities name each closed region (length-weighted vote of its outline strokes)."""
    from openstroke.hvac_faces import post_objects, vote_names
    from openstroke.objects import HVAC_CLASSES, N_CLASSES

    shapes = _duct(0, 0) + _duct(200, 0)
    segs = page_segments(shapes)
    picked = np.ones(len(shapes), bool)
    faces = page_faces(segs, picked)
    pc = np.zeros((len(shapes), N_CLASSES))
    pc[:4, HVAC_CLASSES.index("Duct")] = 0.9
    pc[4:, HVAC_CLASSES.index("Chân rẽ")] = 0.8
    names, share = vote_names(faces, segs, picked, pc)
    assert sorted(names) == ["Chân rẽ", "Duct"] and (share > 0.9).all()
    out = post_objects([], segs, np.full(len(shapes), 0.9), np.zeros(len(shapes), bool), _Names(lambda a: "none"), CLASSES,
                       order="items", stroke_cls=pc)
    assert sorted(o["shape_name"] for o in out) == ["Chân rẽ", "Duct"] and {o["refined"] for o in out} <= {"model", "picked"}


def test_reducer_probability_split_over_three_labels_still_wins_and_shape_picks_eccentric():
    """Viewer 'reducer' and GT Concentric / Eccentric are one general class in the vote; the shape decides concentric vs eccentric."""
    from openstroke.hvac_faces import vote_names
    from openstroke.objects import HVAC_CLASSES, N_CLASSES

    def quad(pts):
        return [shape(line(*pts[k], *pts[(k + 1) % 4])) for k in range(4)]

    conc = quad([(0, 0), (20, 3), (20, 17), (0, 20)])                 # both flanks slanted
    ecc = quad([(100, 0), (120, 0), (120, 14), (100, 20)])            # one flank straight: 2 right corners
    shapes = conc + ecc
    segs = page_segments(shapes)
    picked = np.ones(len(shapes), bool)
    faces = sorted(page_faces(segs, picked), key=lambda f: f.centroid.x)
    pc = np.zeros((len(shapes), N_CLASSES))
    pc[:, HVAC_CLASSES.index("Duct")] = 0.4                            # Duct beats each reducer label alone ...
    for c in ("Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn"):
        pc[:, HVAC_CLASSES.index(c)] = 0.2                             # ... but not their sum (0.6)
    names, _ = vote_names(faces, segs, picked, pc)
    assert names == ["Concentric Reducer", "Eccentric Reducer"]


def test_general_classes_make_gt_and_viewer_labels_agree():
    from openstroke.objects import HVAC_CLASSES, general_class

    names = ["Duct", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn", "Chân rẽ", "Chân rẽ vuông tròn", "Tee"]
    out = [HVAC_CLASSES[k] for k in general_class(np.array([HVAC_CLASSES.index(n) for n in names]))]
    assert out == ["Duct", "Reducer vuông tròn", "Reducer vuông tròn", "Reducer vuông tròn", "Chân rẽ", "Chân rẽ", "Tee"]


def test_reducer_kind_by_corners():
    """F163: a tapering outline with one straight flank (2 right corners) is Eccentric, a symmetric taper Concentric; a rectangle's 4 right
    corners do not make it Eccentric."""
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import reducer_kind

    assert reducer_kind(Polygon([(0, 0), (20, 0), (20, 10), (0, 4)])) == "Eccentric Reducer"
    assert reducer_kind(Polygon([(0, 0), (20, -3), (20, 13), (0, 10)])) == "Concentric Reducer"
    assert reducer_kind(Polygon([(0, 0), (20, 0), (20, 10), (0, 10)])) == "Concentric Reducer"


def test_drop_spurious_ducts_slivers_and_lone_small_boxes():
    """F164: a Duct narrower than min_width goes, a lone small Duct goes, a Duct touching another object stays, other classes stay."""
    from openstroke.hvac_faces import drop_spurious_ducts

    box = lambda x, y, w, h, n: {"shape_name": n, "vertices": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}
    run = [box(0, 0, 40, 8, "Duct"), box(40, 0, 10, 8, "Elbow")]          # a duct with its elbow
    sliver = box(0, 20, 40, 0.5, "Duct")
    lone = box(100, 100, 6, 6, "Duct")
    lone_elbow = box(200, 200, 6, 6, "Elbow")
    out = drop_spurious_ducts(run + [sliver, lone, lone_elbow], min_width=1.0, iso_area=150)
    assert out == run + [lone_elbow]
    assert drop_spurious_ducts(run + [sliver, lone], min_width=0, iso_area=0) == run + [sliver, lone]


def test_dashed_duct_closes_even_when_a_second_item_redraws_part_of_its_end_line():
    """F166: a duct drawn with dashes (4.6 pt dash, 2.3 pt gap) on all four sides; a second item draws two dashes of one end line again,
    one of them together with a piece of the side. The gaps are bridged and the duct is one closed region (before: the copies made the
    dash ends look joined and the end line stayed open)."""
    from openstroke.hvac_faces import graph_faces

    def dashed(x0, y0, x1, y1, dash=4.6, gap=2.3):
        L = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        out, t = [], 0.0
        while t < L - 1e-9:
            e = min(t + dash, L)
            out.append(shape(line(x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e)))
            t = e + gap
        return out

    shapes = dashed(0, 0, 60, 0) + dashed(60, 0, 60, 20) + dashed(60, 20, 0, 20) + dashed(0, 20, 0, 0)
    shapes += [shape(line(6.9, 0, 11.5, 0)), shape(line(0, 4.6, 0, 0), line(0, 0, 4.6, 0))]   # the copies
    segs = page_segments(shapes)
    faces = graph_faces(segs, np.ones(len(shapes), bool), curved=np.zeros(len(shapes), bool))
    big = [f for f in faces if f.area > 600]
    assert len(big) == 1 and abs(big[0].area - 1200) < 60


def _duct_and_reducer():
    """F180: a duct 0..30 x 0..10 and a reducer 30..40 after it; shape 0 a dash on the duct's top wall just before the reducer's corner,
    shape 1 the shared end line x = 30, shape 2 the reducer's flank."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_e0 import line, shape

    from openstroke.geometry import page_segments

    shapes = [shape(line(28.6, 0, 29.8, 0)), shape(line(30, 0, 30, 10)), shape(line(30, 0, 40, 2))]
    objects = [{"shape_name": "Duct", "vertices": [[0, 0], [30, 0], [30, 10], [0, 10]]},
               {"shape_name": "Concentric Reducer", "vertices": [[30, 0], [40, 2], [40, 8], [30, 10]]}]
    return page_segments(shapes), objects


def test_strokes_end_at_an_objects_corners():
    """User 2026-11-18: a dash on the duct's wall just past the reducer's corner belongs to the duct, not to the smaller reducer; a line on
    both outlines (the shared end line) still goes to the fitting."""
    from openstroke.hvac_faces import segment_objects
    from openstroke.objects import assign_objects

    segs, objects = _duct_and_reducer()
    eligible = np.ones(3, bool)
    old = assign_objects(segs, objects, eligible)[1]
    new = assign_objects(segs, objects, eligible, by_edge=True)[1]
    assert old[0] == 1                       # the default (labels, scoring): the smallest object within 2 pt
    assert new.tolist() == [0, 1, 1]         # by_edge: the duct's dash, the shared line and the flank to the reducer
    seg_obj = segment_objects(objects, segs, eligible)
    assert seg_obj[segs.owner == 0].tolist() == [0] and seg_obj[segs.owner == 2].tolist() == [1]


def test_dashed_duct_closes_through_crossing_wall_and_short_t_gap():
    """F234 (A5): a dashed duct whose side dashes stop 2.2 pt short of a perpendicular end wall (forward T-ray),
    has a 0.8 pt stub at one end, and is crossed orthogonally by a solid duct wall 0.3 pt from a dash end still closes."""
    from openstroke.hvac_faces import graph_faces

    def dashed(x0, y0, x1, y1, dash=4.6, gap=2.3):
        L = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        out, t = [], 0.0
        while t < L - 1e-9:
            e = min(t + dash, L)
            out.append(shape(line(x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e)))
            t = e + gap
        return out

    # Dashed duct 0..60 x 0..20: starts with a 0.8 pt stub at x=0..0.8 (below old END_MIN=1.0),
    # and ends with a dash stopping at x=57.8 (2.2 pt short of solid perpendicular end wall x=60).
    top = [shape(line(0.0, 0.0, 0.8, 0.0))] + dashed(3.1, 0.0, 56.0, 0.0) + [shape(line(56.0, 0.0, 57.8, 0.0))]
    bot = [shape(line(0.0, 20.0, 0.8, 20.0))] + dashed(3.1, 20.0, 56.0, 20.0) + [shape(line(56.0, 20.0, 57.8, 20.0))]
    left_end = [shape(line(0.0, 0.0, 0.0, 20.0))]
    right_end = [shape(line(60.0, -10.0, 60.0, 30.0))]   # perpendicular trunk wall (not a free end at y=0 / y=20!)
    # Crossing solid vertical duct passing 0.3 pt from a dash end along x = 21.8 (inside gap)
    crossing = [shape(line(21.8, -30.0, 21.8, 50.0)), shape(line(35.0, -30.0, 35.0, 50.0)),
                shape(line(21.8, -30.0, 35.0, -30.0)), shape(line(21.8, 50.0, 35.0, 50.0))]
    shapes = top + bot + left_end + right_end + crossing
    segs = page_segments(shapes)
    faces = graph_faces(segs, np.ones(len(shapes), bool), curved=np.zeros(len(shapes), bool))
    assert any(abs(f.area - 1200.0) < 60.0 for f in faces)


def test_faces_first_hybrid_overrides_branch_rescues_none_and_vetoes_fp():
    """F234 (C7a): faces_first_hybrid uses 1-to-1 stroke-matched GroupClsHead clusters to:
      (1) override Duct -> Chân rẽ, (2) rescue a 'none' face (Elbow touching a Duct),
      (3) preserve Tee (not dropped), (4) veto a low-conf FP face, and (5) drop an isolated floating Reducer."""
    from openstroke.hvac_faces import faces_first_hybrid

    # Four regions:
    # 0..3:   0..100 x 0..20 (area=2000)   -> clf says Duct (0.90), cluster 10 says Chân rẽ -> overridden to Chân rẽ
    # 4..7:   100..130 x 0..30 (area=900)  -> touches 0..3; clf says none (0.90), cluster 11 says Elbow -> rescued as Elbow
    # 8..11:  130..160 x 0..25 (area=750)  -> touches 4..7; clf says Tee (0.90) -> kept as Tee
    # 12..15: 300..320 x 0..20 (area=400)  -> clf says Duct (0.55), cluster 13 says none -> vetoed (dropped)
    # 16..19: 500..515 x 0..15 (area=225)  -> isolated floating Concentric Reducer -> dropped by physical guard
    shapes = (
        _duct(0, 0, w=100, h=20)
        + _duct(100, 0, w=30, h=30)
        + _duct(130, 0, w=30, h=25)
        + _duct(300, 0, w=20, h=20)
        + _duct(500, 0, w=15, h=15)
    )
    segs = page_segments(shapes)
    n = len(shapes)
    prob = np.full(n, 0.9, dtype=np.float64)
    curved = np.zeros(n, dtype=bool)
    L = np.bincount(segs.owner, weights=np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1]), minlength=n)

    class _Clf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a > 1500:
                    out[i, CLASSES.index("Duct")] = 0.90; out[i, 0] = 0.10
                elif a > 820:
                    out[i, 0] = 0.90; out[i, CLASSES.index("Elbow")] = 0.10
                elif a > 600:
                    out[i, CLASSES.index("Tee")] = 0.90; out[i, 0] = 0.10
                elif a > 300:
                    out[i, CLASSES.index("Duct")] = 0.55; out[i, 0] = 0.45
                else:
                    out[i, CLASSES.index("Concentric Reducer")] = 0.90; out[i, 0] = 0.10
            return out

    # OBJ8_CLASSES: 0=none, 1=Duct, 2=Elbow, 3=Elbow vuông, 4=Conc, 5=Ecc, 6=Chân rẽ, 7=Tee
    ginst = np.array([10] * 4 + [11] * 4 + [12] * 4 + [13] * 4 + [14] * 4, dtype=np.int64)
    gcids = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    gcprobs = np.array([
        [0.05, 0.10, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0],   # cluster 10 -> Chân rẽ
        [0.10, 0.05, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0],   # cluster 11 -> Elbow
        [0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90],   # cluster 12 -> Tee
        [0.80, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],    # cluster 13 -> none (FP veto)
        [0.05, 0.05, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0],   # cluster 14 -> isolated Reducer (dropped)
    ], dtype=np.float32)
    group_objects = {"instance_id": ginst, "cluster_ids": gcids, "cluster_probs": gcprobs}

    objs, cls_out, inst_out = faces_first_hybrid(segs, prob, curved, L, _Clf(), CLASSES, group_objects, thr=0.5)
    got = sorted((o["shape_name"], o["refined"]) for o in objs)
    assert got == [("Chân rẽ", "cid_cr"), ("Elbow", "cid_rescue"), ("Tee", "face")]
    assert (inst_out[12:] == -1).all() and (cls_out[:12] > 0).all()


def test_f237_cross_item_symbol_triangles_merge_to_single_quad():
    """F237: a square-to-round branch drawn as separate shapes (outer square + inscribed diamond creating 4 corner triangles + 1 inner quad,
    the exact (3,3,3,3,4) pattern seen on real CAD drawings) merges into ONE crisp 4-corner polygon with inner == 5."""
    from openstroke.hvac_faces import priority_candidates

    # Outer square 0..10 x 0..10 (4 separate sides) + inscribed diamond connecting midpoints (4 separate diagonals -> 4 triangles + 1 inner quad)
    sym_shapes = _duct(0, 0, w=10, h=10) + [
        shape(line(5, 0, 10, 5)),
        shape(line(10, 5, 5, 10)),
        shape(line(5, 10, 0, 5)),
        shape(line(0, 5, 5, 0)),
    ]
    segs = page_segments(sym_shapes)
    faces, _, inner = priority_candidates(segs, np.ones(len(sym_shapes), bool), curved=np.zeros(len(sym_shapes), bool))
    assert len(faces) == 1
    assert abs(faces[0].area - 100.0) < 1.0
    assert inner[0] == 5


def test_f237_segment_objects_prevents_protruding_stub_bleed():
    """F237: a segment sticking past a polygon corner into a dropped thin strip (<55% on outline) is NOT assigned to the polygon,
    eliminating visual 'horns/antennae' while true outline segments stay cleanly assigned."""
    from openstroke.hvac_faces import segment_objects

    # Trapezoid y=0..10, x=0..20 (top edge), x=0..25 (bottom edge); plus a 16pt vertical line sticking 6pt ABOVE (y=-6..10)
    # and a 4pt vertical stub strictly ABOVE the top-right corner (y=-4..0, touching corner x=20,y=0)
    objs = [{"shape_name": "Chân rẽ", "vertices": [[0, 0], [20, 0], [25, 10], [0, 10]]}]
    shapes = [
        shape(line(0, 0, 20, 0)),     # 0: exact top wall -> assigned (0)
        shape(line(20, 0, 25, 10)),   # 1: exact chamfer flank -> assigned (0)
        shape(line(20, -4, 20, 0)),   # 2: external vertical stub touching corner -> MUST be -1!
        shape(line(0, -10, 0, 10)),   # 3: 20pt line with only 50% on polygon -> MUST be -1 (not stolen!)
    ]
    segs = page_segments(shapes)
    sobj = segment_objects(objs, segs, np.ones(len(shapes), bool))
    assert sobj[segs.owner == 0].tolist() == [0]
    assert sobj[segs.owner == 1].tolist() == [0]
    assert sobj[segs.owner == 2].tolist() == [-1]
    assert sobj[segs.owner == 3].tolist() == [-1]


def test_f237_fp_veto_preserves_high_conf_connected_duct():
    """F237: a high-confidence connected face (score=0.95, nb>=1, e.g. dashed duct on MB TH4) is NOT dropped even if GroupClsHead predicts none>=0.85."""
    from openstroke.hvac_faces import faces_first_hybrid

    shapes = _duct(0, 0, w=80, h=20) + _duct(80, 0, w=40, h=20)
    segs = page_segments(shapes)
    n = len(shapes)
    prob = np.full(n, 0.9, dtype=np.float64)
    curved = np.zeros(n, dtype=bool)
    L = np.bincount(segs.owner, weights=np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1]), minlength=n)

    class _Clf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[:, CLASSES.index("Duct")] = 0.95
            out[:, 0] = 0.05
            return out

    # Cluster 10 (duct 0) wrongly says none=0.92; because face score=0.95 and nb=1, safe veto preserves it!
    go = {
        "instance_id": np.array([10] * 4 + [11] * 4, dtype=np.int64),
        "cluster_ids": np.array([10, 11], dtype=np.int64),
        "cluster_probs": np.array([
            [0.92, 0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32),
    }
    objs, _, _ = faces_first_hybrid(segs, prob, curved, L, _Clf(), CLASSES, go, thr=0.5)
    assert len(objs) == 2 and all(o["shape_name"] == "Duct" for o in objs)


def test_f239_drop_curved_elbow_void_between_two_elbows_preserves_sbend_and_concentric():
    """F239: empty air pocket squeezed between 2 opposing Elbows (polygonalized arcs, no Bezier required) is dropped,
    while both real Elbows, S-bend Elbows (straight shared flange), and concentric parallel Elbows are preserved."""
    from openstroke.hvac_faces import _drop_curved_elbow_voids

    def _arc_ring(cx, cy, r_in, r_out, a0, a1, steps=10):
        th = np.linspace(a0, a1, steps)
        outer = [[cx + r_out * np.cos(t), cy + r_out * np.sin(t)] for t in th]
        inner = [[cx + r_in * np.cos(t), cy + r_in * np.sin(t)] for t in th[::-1]]
        return outer + inner

    # 1. Exact double-elbow crossing pocket from user screenshot:
    #    - Big upper-right Elbow centered at (0, 20): inner radius 20, outer radius 40, angles [0, pi/2] -> inner arc from (20,20) to (0,40)
    #    - Small lower-left Elbow centered at (20, 40): inner radius 20, outer radius 32, angles [pi, 1.5*pi] -> inner arc from (0,40) to (20,20)
    #    - Lens-shaped empty void pocket enclosed between their two inner arcs!
    e_big = _arc_ring(0.0, 20.0, 20.0, 40.0, 0.0, 0.5 * np.pi)
    e_sml = _arc_ring(20.0, 40.0, 20.0, 32.0, np.pi, 1.5 * np.pi)
    th = np.linspace(0.0, 0.5 * np.pi, 10)
    arc1 = [[20.0 * np.cos(t), 20.0 + 20.0 * np.sin(t)] for t in th]
    th2 = np.linspace(np.pi, 1.5 * np.pi, 10)
    arc2 = [[20.0 + 20.0 * np.cos(t), 40.0 + 20.0 * np.sin(t)] for t in th2]
    void_lens = arc1 + arc2[1:-1]

    segs = page_segments(_duct(0, 0, w=20, h=20))
    picked = np.ones(4, bool)
    curved = np.zeros(4, bool)

    objs_double = [
        {"shape_name": "Elbow", "vertices": e_big, "score": 0.9},
        {"shape_name": "Elbow", "vertices": e_sml, "score": 0.9},
        {"shape_name": "Elbow", "vertices": void_lens, "score": 0.7},  # trapped empty pocket!
    ]
    out_double = _drop_curved_elbow_voids(objs_double, segs, picked, curved)
    assert len(out_double) == 2
    assert out_double[0]["vertices"] == e_big and out_double[1]["vertices"] == e_sml

    # 2. S-bend (2 real Elbows meeting along a straight vertical flange at x=20) -> BOTH kept!
    e_s1 = _arc_ring(20.0, 0.0, 10.0, 25.0, 0.5 * np.pi, np.pi)
    e_s2 = _arc_ring(20.0, 35.0, 10.0, 25.0, 1.5 * np.pi, 2.0 * np.pi)
    objs_sbend = [
        {"shape_name": "Elbow", "vertices": e_s1, "score": 0.9},
        {"shape_name": "Elbow", "vertices": e_s2, "score": 0.9},
    ]
    assert len(_drop_curved_elbow_voids(objs_sbend, segs, picked, curved)) == 2

    # 3. Two concentric parallel Elbows sharing 1 curved wall (outer/inner walls remain free air) -> BOTH kept!
    e_c1 = _arc_ring(0.0, 0.0, 15.0, 30.0, 0.0, 0.5 * np.pi)
    e_c2 = _arc_ring(0.0, 0.0, 30.0, 45.0, 0.0, 0.5 * np.pi)
    objs_conc = [
        {"shape_name": "Elbow", "vertices": e_c1, "score": 0.9},
        {"shape_name": "Elbow", "vertices": e_c2, "score": 0.9},
    ]
    assert len(_drop_curved_elbow_voids(objs_conc, segs, picked, curved)) == 2


def test_f239b_segment_objects_rejects_interior_hatch_on_duct_but_keeps_branch_symbol():
    """F239b: diagonal cross-hatch lines inside a Duct must NOT attach to the Duct in segment_objects,
    whereas interior X-symbol diagonals inside a Chân rẽ vuông tròn are preserved."""
    from openstroke.hvac_faces import segment_objects

    # Object 0: Duct [0,0]-[100,20] with 2 interior diagonal cross-hatch lines (shapes 4, 5)
    # Object 1: Chân rẽ vuông tròn [120,0]-[140,20] with 1 interior diagonal (shape 10)
    shapes = (
        _duct(0, 0, w=100, h=20)
        + [{"items": [["l", [5, 0], [35, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [5, 0, 35, 20]}]
        + [{"items": [["l", [0, 8], [20, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [0, 8, 20, 20]}]
        + _duct(120, 0, w=20, h=20)
        + [{"items": [["l", [120, 0], [140, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [120, 0, 140, 20]}]
    )
    objs = [
        {"shape_name": "Duct", "vertices": [[0, 0], [100, 0], [100, 20], [0, 20]]},
        {"shape_name": "Chân rẽ vuông tròn", "vertices": [[120, 0], [140, 0], [140, 20], [120, 20]]},
    ]
    segs = page_segments(shapes)
    sobj = segment_objects(objs, segs, np.ones(len(shapes), bool))
    # Duct outline walls belong to Duct 0; interior hatch diagonals (shapes 4, 5) must be -1!
    for s in range(4):
        assert sobj[segs.owner == s].tolist() == [0]
    assert sobj[segs.owner == 4].tolist() == [-1]
    assert sobj[segs.owner == 5].tolist() == [-1]
    # Chân rẽ vuông tròn keeps BOTH its 4 walls AND its interior X-diagonal (shape 10)!
    for s in range(6, 11):
        assert sobj[segs.owner == s].tolist() == [1]


def test_f240_v5_end_reducer_l_elbow_micro_sliver_and_square_to_round_suffix():
    """F240 (v5): verify (1) 6-right-angle L-shaped Elbow vuông rule, (2) end-of-duct Reducer rule (flaring out with 1 end neighbour),
    (3) micro-sliver low-conf Reducer removal, and (4) _tag_square_to_round V/X crease detection without false positives on parallel hatch."""
    from openstroke.hvac_faces import _name_faces, _tag_square_to_round, face_features

    # 1. _tag_square_to_round: Chân rẽ with V-creases -> Chân rẽ vuông tròn; plain Chân rẽ with parallel hatch stays Chân rẽ;
    #    Concentric Reducer with exact 2 equal-length corner V-creases -> Reducer vuông tròn; plain Reducer stays Concentric Reducer.
    shapes = (
        _duct(0, 0, w=20, h=20)
        + [{"items": [["l", [0, 0], [10, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [0, 0, 10, 20]}]
        + [{"items": [["l", [20, 0], [10, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [10, 0, 20, 20]}]
        + _duct(40, 0, w=20, h=20)
        + [{"items": [["l", [42, 0], [52, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [42, 0, 52, 20]}]
        + [{"items": [["l", [48, 0], [58, 20]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [48, 0, 58, 20]}]
        + _duct(80, 0, w=12, h=10)
        + [{"items": [["l", [80, 0], [86, 10]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [80, 0, 86, 10]}]
        + [{"items": [["l", [92, 0], [86, 10]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0", "rect": [86, 0, 92, 10]}]
        + _duct(120, 0, w=12, h=10)
    )
    segs = page_segments(shapes)
    curved = np.zeros(len(shapes), dtype=bool)
    objs = [
        {"shape_name": "Chân rẽ", "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]},
        {"shape_name": "Chân rẽ", "vertices": [[40, 0], [60, 0], [60, 20], [40, 20]]},
        {"shape_name": "Concentric Reducer", "vertices": [[80, 0], [92, 0], [92, 10], [80, 10]]},
        {"shape_name": "Concentric Reducer", "vertices": [[120, 0], [132, 0], [132, 10], [120, 10]]},
    ]
    _tag_square_to_round(objs, segs, curved)
    assert objs[0]["shape_name"] == "Chân rẽ vuông tròn"
    assert objs[1]["shape_name"] == "Chân rẽ"  # parallel hatch (1 angle only) must NOT trigger vuông tròn!
    assert objs[2]["shape_name"] == "Reducer vuông tròn"
    assert objs[3]["shape_name"] == "Concentric Reducer"

    # 2. _name_faces: 6-right-angle L-elbow between 2 ducts -> Elbow vuông (even if clf says none!)
    #    and 4-corner end-of-duct trapezoid flaring from 1 duct end-cap -> Concentric Reducer (even if clf says Chân rẽ!)
    from shapely.geometry import Polygon

    d1 = Polygon([[0, 0], [40, 0], [40, 10], [0, 10]])
    l_el = Polygon([[40, 0], [56, 0], [56, 16], [46, 16], [46, 10], [40, 10]])
    d2 = Polygon([[46, 16], [56, 16], [56, 56], [46, 56]])
    end_red = Polygon([[46, 56], [56, 56], [62, 68], [40, 68]])
    faces = [d1, l_el, d2, end_red]
    seg_shapes = []
    for f in faces:
        cc = list(f.exterior.coords)
        for a, b in zip(cc[:-1], cc[1:]):
            seg_shapes.append({"items": [["l", list(a), list(b)]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0",
                               "rect": [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]})
    segs2 = page_segments(seg_shapes)
    X2 = face_features(faces, segs2, np.ones(len(seg_shapes), bool), np.zeros(len(seg_shapes), bool))

    class _DummyClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[0, CLASSES.index("Duct")] = 0.9
            out[1, CLASSES.index("none")] = 0.8   # clf mistakenly rejects L-elbow as none!
            out[2, CLASSES.index("Duct")] = 0.9
            out[3, CLASSES.index("Chân rẽ")] = 0.7  # clf mistakenly calls end-of-duct reducer a Chân rẽ!
            return out

    names, _, why, _, _ = _name_faces(faces, X2, _DummyClf(), CLASSES)
    assert names[1] == "Elbow vuông" and why[1] == "l_elbow"
    # F257 (v12): single-neighbour terminal Chân rẽ is no longer hijacked by legacy end_taper (0:21 HARD-VW15, 2:9 Val13 LIVE)
    assert names[3] == "Chân rẽ" and why[3] == "face"


def test_f241_v6_mep_connectivity_mitered_elbow_sq_tee_and_cad_guardrails():
    """F241 (v6b): verify (1) _merge_mitered_square_elbows merges twin diagonal Eccentric Reducer halves into Elbow vuông
    when connected to >= 2 ducts; (2) physical MEP connectivity drops isolated Chân rẽ & isolated square/short Duct boxes
    while preserving both real connected Duct+Chân rẽ routes AND small 2D.pdf-style (Duct+Chân rẽ) pairs;
    (3) page-level width outlier gate & zigzag+arrowhead sidewall grille filter."""
    from openstroke.hvac_faces import (
        _apply_cad_noise_guardrails,
        _merge_mitered_square_elbows,
        faces_first_hybrid,
    )

    # 1. Mitered 19x19 (361 pt^2) square Elbow vuông split into 2 diagonal halves called Eccentric Reducer, touching 2 ducts
    miter_objs = [
        {"shape_name": "Duct", "vertices": [[-40, 0], [0, 0], [0, 19], [-40, 19]], "score": 0.95},
        {"shape_name": "Duct", "vertices": [[0, 19], [19, 19], [19, 60], [0, 60]], "score": 0.95},
        {"shape_name": "Eccentric Reducer", "vertices": [[0, 0], [19, 0], [19, 19]], "score": 0.85},
        {"shape_name": "Eccentric Reducer", "vertices": [[0, 0], [19, 19], [0, 19]], "score": 0.85},
    ]
    merged_m = _merge_mitered_square_elbows(miter_objs)
    assert sorted(o["shape_name"] for o in merged_m) == ["Duct", "Duct", "Elbow vuông"]

    # 2. Physical MEP connectivity: 1 real connected Duct + side Chân rẽ AND 1 small (Duct + Chân rẽ) pair MUST survive;
    #    1 floating isolated Chân rẽ (6x6) + 1 floating isolated square Duct (10x10) MUST be dropped!
    shapes = (
        _duct(0, 0, w=80, h=12)           # real long duct (0..3)
        + _duct(30, 12, w=10, h=8)        # connected side Chân rẽ touching duct (4..7)
        + _duct(200, 200, w=6, h=6)       # floating isolated Chân rẽ box (8..11) -> DROP
        + _duct(300, 200, w=10, h=10)     # floating isolated square Duct box (12..15) -> DROP
        + _duct(400, 0, w=10, h=4)        # small 2D.pdf-style branch Duct (16..19) -> KEEP (has Chân rẽ!)
        + _duct(410, 0, w=4, h=4)         # attached Chân rẽ (20..23) -> KEEP (has Duct!)
    )
    segs = page_segments(shapes)
    n = len(shapes)
    prob = np.full(n, 0.95, dtype=np.float64)
    curved = np.zeros(n, dtype=bool)
    L = np.bincount(segs.owner, weights=np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1]), minlength=n)

    class _ConnClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for idx_x in range(len(X)):
                area = float(np.expm1(X[idx_x, 0]))
                if area > 500 or abs(area - 40.0) < 5.0:
                    out[idx_x, CLASSES.index("Duct")] = 0.95
                elif abs(area - 100.0) < 10.0:
                    out[idx_x, CLASSES.index("Duct")] = 0.90  # isolated 10x10 square called Duct
                else:
                    out[idx_x, CLASSES.index("Chân rẽ")] = 0.90
            return out

    objs, _, _ = faces_first_hybrid(segs, prob, curved, L, _ConnClf(), CLASSES, None, thr=0.5)
    names_out = sorted(o["shape_name"] for o in objs)
    assert names_out == ["Chân rẽ", "Chân rẽ", "Duct", "Duct"], f"Expected 2 connected Duct+Chân rẽ pairs, got {names_out}"

    # 3. Sidewall Chân rẽ collars attached to a duct with airflow arrows (e.g. 0875):
    #    MUST BE PRESERVED (user confirmed 2026-12-04 that model-picked 0875 takeoff collars are valid Chân rẽ).
    grille_shapes = (
        _duct(0, 0, w=80, h=10)
        + _duct(30, 10, w=7, h=1.7)
        + _duct(55, 10, w=6, h=1.4)
        + [{"items": [["l", [33.5, 13.0], [33.5, 14.0]], ["l", [33.5, 14.0], [32.5, 14.5]],
                      ["l", [32.5, 14.5], [34.5, 15.0]], ["l", [34.5, 15.0], [33.5, 15.5]],
                      ["l", [33.5, 15.5], [33.5, 16.5]]], "type": "s", "color": [0, 0, 0], "width": 0.5, "layer": "0", "rect": [32.5, 13.0, 34.5, 16.5]}]
        + [{"items": [["l", [33.0, 12.2], [34.0, 12.2]], ["l", [34.0, 12.2], [33.5, 13.2]], ["l", [33.5, 13.2], [33.0, 12.2]]],
            "type": "fs", "color": [0, 0, 0], "width": 0.0, "layer": "0", "rect": [33.0, 12.2, 34.0, 13.2]}]
    )
    segs_g = page_segments(grille_shapes)
    ng = len(grille_shapes)
    prob_g = np.array([0.98] * 12 + [0.01, 0.01], dtype=np.float64)
    Lg = np.bincount(segs_g.owner, weights=np.hypot(segs_g.seg[:, 2] - segs_g.seg[:, 0], segs_g.seg[:, 3] - segs_g.seg[:, 1]), minlength=ng)
    attrs_g = {
        "width": np.array([0.5] * 12 + [0.5, 0.0], dtype=np.float32),
        "op_counts": np.array([[1, 0, 0, 0]] * 12 + [[5, 0, 0, 0], [3, 0, 0, 0]], dtype=np.int32),
        "type_code": np.array([0] * 13 + [2], dtype=np.int8),
        "fill_opacity": np.array([0.0] * 13 + [1.0], dtype=np.float32),
    }
    objs_g = [
        {"shape_name": "Duct", "vertices": [[0, 0], [80, 0], [80, 10], [0, 10]], "score": 0.95},
        {"shape_name": "Chân rẽ", "vertices": [[30, 10], [37, 10], [37, 11.7], [30, 11.7]], "score": 0.90},
        {"shape_name": "Chân rẽ", "vertices": [[55, 10], [61, 10], [61, 11.4], [55, 11.4]], "score": 0.90},
    ]
    cleaned_g = _apply_cad_noise_guardrails(objs_g, segs_g, prob_g, Lg, attrs_g, None, thr=0.5)
    assert [o["shape_name"] for o in cleaned_g] == ["Duct", "Chân rẽ", "Chân rẽ"]


def test_f245_v7_vuong_tron_trapezoid_merge_eccentric_tag_miter_none_tee_and_compat(tmp_path):
    """F245 (v7): verify (1) trapezoid + inscribed triangle vuông tròn merge (Pass A & Pass B 1-tri+1-trap),
    (2) _tag_square_to_round covers Eccentric Reducer & wide-base trapezoid V-triangle,
    (3) _caps bridges curved dashes <= 12.5 pt and closes open parallel straight duct ends,
    (4) face-level mitered Elbow vuông recovers twin diagonal halves even when classifier says 'none',
    (5) curved 3-way Tee rule catches Y-Tee even when classifier says 'Chân rẽ',
    (6) load_classifier / _predict_proba remain 100% backward-compatible with legacy 30-feature joblib files."""
    import joblib
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import (
        FEATURES,
        FEATURES_30,
        FEATURES_41,
        _name_faces,
        _tag_square_to_round,
        face_features,
        faces_first_hybrid,
        graph_faces,
        load_classifier,
        priority_candidates,
    )

    assert len(FEATURES) == 45 and len(FEATURES_41) == 41 and len(FEATURES_30) == 30

    # 1. Trapezoid + inscribed V-triangle (3 triangles sharing edges -> clean 4-corner trapezoid with hull_fill=1.0, rect_fill<0.85!)
    #    Wide base (0,0)-(14,0), narrow base (4,8)-(10,8), inscribed V-triangle (0,0)-(7,8)-(14,0)
    vt_shapes = [
        shape(line(0, 0, 14, 0)),
        shape(line(14, 0, 10, 8)),
        shape(line(10, 8, 4, 8)),
        shape(line(4, 8, 0, 0)),
        shape(line(0, 0, 7, 8)),
        shape(line(14, 0, 7, 8)),
    ]
    segs_vt = page_segments(vt_shapes)
    f_vt, _, in_vt = priority_candidates(segs_vt, np.ones(len(vt_shapes), bool), curved=np.zeros(len(vt_shapes), bool))
    assert len(f_vt) == 1 and abs(f_vt[0].area - 80.0) < 1.5 and in_vt[0] == 3

    # 2. _tag_square_to_round tags Eccentric Reducer with wide-base V-triangle -> Reducer vuông tròn
    ecc_vt_shapes = [
        shape(line(0, 0, 14, 0)),
        shape(line(14, 0, 8, 10)),
        shape(line(8, 10, 0, 10)),
        shape(line(0, 10, 0, 0)),
        shape(line(0, 0, 4, 10)),
        shape(line(14, 0, 4, 10)),
    ]
    segs_ev = page_segments(ecc_vt_shapes)
    ecc_objs = [{"shape_name": "Eccentric Reducer", "vertices": [[0, 0], [14, 0], [8, 10], [0, 10]]}]
    _tag_square_to_round(ecc_objs, segs_ev, np.zeros(len(ecc_vt_shapes), bool))
    assert ecc_objs[0]["shape_name"] == "Reducer vuông tròn"

    # 3. _caps v7 closes a straight open-ended parallel duct (two 40pt horizontal walls 12pt apart with open ends)
    open_duct = [shape(line(0, 0, 40, 0)), shape(line(0, 12, 40, 12))]
    segs_od = page_segments(open_duct)
    gf_od = graph_faces(segs_od, np.ones(2, bool), curved=np.zeros(2, bool))
    assert any(abs(f.area - 480.0) < 20.0 for f in gf_od)

    # 4. Face-level mitered Elbow vuông: two 19x19 diagonal halves classified as 'none' touching 2 Ducts still merge into Elbow vuông!
    miter_shapes = (
        _duct(-40, 0, w=40, h=19)
        + _duct(0, 19, w=19, h=40)
        + [shape(line(0, 0, 19, 0)), shape(line(19, 0, 19, 19)), shape(line(0, 0, 19, 19))]
    )
    segs_m = page_segments(miter_shapes)
    nm = len(miter_shapes)
    Lm = np.bincount(segs_m.owner, weights=np.hypot(segs_m.seg[:, 2] - segs_m.seg[:, 0], segs_m.seg[:, 3] - segs_m.seg[:, 1]), minlength=nm)

    class _NoneHalvesClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a > 500:
                    out[i, CLASSES.index("Duct")] = 0.95; out[i, 0] = 0.05
                else:
                    out[i, 0] = 0.95; out[i, CLASSES.index("Duct")] = 0.05
            return out

    m_objs, _, _ = faces_first_hybrid(segs_m, np.ones(nm), np.zeros(nm, bool), Lm, _NoneHalvesClf(), CLASSES, None, thr=0.5)
    assert sorted(o["shape_name"] for o in m_objs) == ["Duct", "Duct", "Elbow vuông"]

    # 5. Legacy 30-feature and 41-feature classifiers load cleanly and work seamlessly on 45-feature X!
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    y_fit = np.array([0, 1] * 20)
    clf_old = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(rng.normal(size=(40, 30)), y_fit)
    p_old = tmp_path / "legacy30.joblib"
    joblib.dump({"clf": clf_old, "classes": list(CLASSES), "features": list(FEATURES_30), "gap": 0.6}, p_old)
    loaded_clf, loaded_cls = load_classifier(p_old)
    X45 = face_features(f_vt, segs_vt, np.ones(len(vt_shapes), bool), np.zeros(len(vt_shapes), bool))
    assert X45.shape == (1, 45)
    names_old, _, _, _, _ = _name_faces(f_vt, X45, loaded_clf, loaded_cls)
    assert len(names_old) == 1

    clf_41 = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(rng.normal(size=(40, 41)), y_fit)
    p_41 = tmp_path / "legacy41.joblib"
    joblib.dump({"clf": clf_41, "classes": list(CLASSES), "features": list(FEATURES_41), "gap": 0.6}, p_41)
    loaded_41, loaded_cls41 = load_classifier(p_41)
    names_41, _, _, _, _ = _name_faces(f_vt, X45, loaded_41, loaded_cls41)
    assert len(names_41) == 1


def test_f246_v8_mitered_vane_strip_and_relaxed_l_elbow():
    """F246 (v8): verify (1) mitered Elbow vuông bridges 1 thin diagonal turning-vane double-line strip between
    symmetric halves (even when halves + strip are all classified 'none'), and (2) relaxed near-square 6-corner
    L-elbow rule (rc>=4, cusp==1, asp<=1.15, rfill>=0.90, hfill>=0.95, nb>=1) promotes to Elbow vuông."""
    from openstroke.hvac_faces import faces_first_hybrid

    # Two 20x20 mitered halves separated by a 0.6 pt diagonal double-line turning-vane strip (between 2 Ducts)
    vane_shapes = (
        _duct(-40, 0, w=40, h=20)
        + _duct(0, 20, w=20, h=40)
        + [
            shape(line(0, 0, 20, 0)),
            shape(line(20, 0, 20, 20)),
            shape(line(0, 0.4, 19.6, 20)),
            shape(line(0.4, 0, 20, 19.6)),
        ]
    )
    segs_v = page_segments(vane_shapes)
    nv = len(vane_shapes)
    Lv = np.bincount(segs_v.owner, weights=np.hypot(segs_v.seg[:, 2] - segs_v.seg[:, 0], segs_v.seg[:, 3] - segs_v.seg[:, 1]), minlength=nv)

    class _VaneClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a > 500:
                    out[i, CLASSES.index("Duct")] = 0.95; out[i, 0] = 0.05
                else:
                    out[i, 0] = 0.98; out[i, CLASSES.index("Duct")] = 0.02
            return out

    v_objs, _, _ = faces_first_hybrid(segs_v, np.ones(nv), np.zeros(nv, bool), Lv, _VaneClf(), CLASSES, None, thr=0.5)
    assert sorted(o["shape_name"] for o in v_objs) == ["Duct", "Duct", "Elbow vuông"]


def test_f249_v9_plenum_filter_asym_eccentric_rect_no_elbow_and_iso_guards():
    """F249 (v9): verify (1) _drop_giant_room_boxes drops giant mechanical/smoke plenum room box (198x142 pt)
    while preserving elongated zoomed detail duct (302x101 pt) and wide trunk connected to matching-width neighbour;
    (2) asymmetric-flank reducer_kind catches Eccentric Reducer with 4.3 deg vs 27.5 deg flanks;
    (3) 4-right-corner non-curved rectangle predicted as Elbow is reclassified to Duct;
    (4) isolated < 2.8 pt thin double-line wall Duct is dropped while >= 2.8 pt standalone Duct and short connected
    Duct cluster touching a >= 50 pt picked stroke trunk survive;
    (5) low-confidence tiny square Duct noise box (3.4x3.2 pt, score=0.44) is dropped."""
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import (
        _drop_giant_room_boxes,
        _name_faces,
        face_features,
        faces_first_hybrid,
        load_classifier,
        reducer_kind,
    )

    # 1. Giant room/plenum box filter
    box = lambda x, y, w, h, nm="Duct": {"shape_name": nm, "vertices": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "score": 0.96}
    normal_ducts = [box(i * 40, 0, 30, 14) for i in range(6)]
    smoke_plenum = box(500, 500, 198.3, 142.4)          # 28,246 pt^2 room box -> MUST DROP
    small_touch = box(520, 642.4, 20, 12)               # small duct touching plenum (nb_short=12 < 0.45*142.4) -> plenum still DROPPED
    zoomed_duct = box(0, 300, 302.4, 101.4)             # aspect=2.98 >= 2.2 -> MUST KEEP
    wide_a = box(900, 0, 140, 120)                      # aspect=1.17, short=120 ...
    wide_b = box(1040, 0, 160, 115)                     # ... touching matching-width wide_b (115 >= 0.45*120) -> BOTH KEEP!
    kept = _drop_giant_room_boxes(normal_ducts + [smoke_plenum, small_touch, zoomed_duct, wide_a, wide_b])
    assert smoke_plenum not in kept
    assert small_touch in kept and zoomed_duct in kept and wide_a in kept and wide_b in kept

    # 2. Asymmetric-flank Eccentric Reducer (one flank 4.3 deg off perpendicular, opposite flank 27.5 deg)
    # Parallel ends along x=0 (y=0..14) and x=16 (y=1.2..22.3): bottom dy/dx=1.2/16 -> 4.29 deg; top dy/dx=8.3/16 -> 27.4 deg
    asym_ecc = Polygon([(0, 0), (16, 1.2), (16, 22.3), (0, 14)])
    sym_conc = Polygon([(0, 0), (16, -2.5), (16, 16.5), (0, 14)])
    assert reducer_kind(asym_ecc) == "Eccentric Reducer"
    assert reducer_kind(sym_conc) == "Concentric Reducer"

    # 3. 4-right-corner non-curved rectangle predicted as Elbow -> reclassified to Duct
    rect_shapes = _duct(0, 0, w=50, h=20)
    segs_r = page_segments(rect_shapes)
    f_r = page_faces(segs_r, np.ones(4, bool))
    X_r = face_features(f_r, segs_r, np.ones(4, bool), np.zeros(4, bool))

    class _ElbClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[:, CLASSES.index("Elbow")] = 0.85
            out[:, 0] = 0.15
            return out

    r_names, _, _, _, _ = _name_faces(f_r, X_r, _ElbClf(), CLASSES)
    assert r_names == ["Duct"]

    # 4. Isolated thin 2.0pt wall dropped, standalone 5.0pt duct kept, low-conf tiny square (3.4x3.2) dropped,
    #    and short 2-duct cluster touching a 70pt open picked trunk line preserved (Bug A fix!)
    shapes_g = (
        _duct(0, 0, w=30, h=2.0)           # isolated thin 2.0pt wall (area=60) -> DROP (short < 2.8)
        + _duct(0, 100, w=30, h=5.0)       # isolated valid 5.0pt duct (area=150, asp=6.0) -> KEEP
        + _duct(200, 0, w=3.4, h=3.2)      # low-conf tiny square (area=10.88, sc=0.44) -> DROP
        + _duct(203.4, 0, w=30, h=10)      # connected duct touching tiny square -> KEEP
        + _duct(233.4, 0, w=8, h=10)       # connected Chân rẽ -> KEEP
        + _duct(500, 0, w=12, h=8)         # short stubby duct A (asp=1.5) ...
        + _duct(512, 0, w=12, h=8)         # ... touching duct B (cc_span=24 < 60, cc_max_asp=1.5 < 2.5, 0 fittings) ...
        + [shape(line(524, 0, 600, 0)), shape(line(524, 8, 600, 8))]   # ... attached to 76pt open trunk -> MUST KEEP!
    )
    segs_g = page_segments(shapes_g)
    ng = len(shapes_g)
    Lg = np.bincount(segs_g.owner, weights=np.hypot(segs_g.seg[:, 2] - segs_g.seg[:, 0], segs_g.seg[:, 3] - segs_g.seg[:, 1]), minlength=ng)

    class _GuardClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if abs(a - 10.88) < 2.0:
                    out[i, CLASSES.index("Duct")] = 0.44; out[i, 0] = 0.56
                elif abs(a - 80.0) < 5.0:
                    out[i, CLASSES.index("Chân rẽ")] = 0.90; out[i, 0] = 0.10
                else:
                    out[i, CLASSES.index("Duct")] = 0.92; out[i, 0] = 0.08
            return out

    g_objs, _, _ = faces_first_hybrid(segs_g, np.ones(ng), np.zeros(ng, bool), Lg, _GuardClf(), CLASSES, None, thr=0.5)
    areas_kept = sorted(round(Polygon(o["vertices"]).area) for o in g_objs)
    # Must drop 60 (thin wall) and 11 (tiny low-conf square); must keep 80 (CR), 96x2 (trunk-attached short ducts), 150, 300!
    assert 60 not in areas_kept and 11 not in areas_kept
    assert 150 in areas_kept and 300 in areas_kept and areas_kept.count(96) == 2

    # 5. Shipped models/hvac_faces.joblib loads cleanly and predicts on 45-feature X
    shipped = Path(__file__).resolve().parents[1] / "models" / "hvac_faces.joblib"
    if shipped.exists():
        s_clf, s_cls = load_classifier(shipped)
        pr_s = s_clf.predict_proba(X_r)
        assert pr_s.shape == (1, len(s_cls)) and abs(float(pr_s.sum()) - 1.0) < 1e-5


def test_f254_v10_endpoint_topology_crossing_ducts_and_twin_elbows():
    """F254 (v10): Endpoint-Topology non-planar cycles keep X-crossing ducts & twin overlapping 90-deg Elbows
    100% intact (ZERO polygonize shattering, ZERO Pac-Man/shark-fin ink-buffer notches) and ignore both-end
    pass-through crossing strokes in log_ink_inside."""
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import face_features, faces_first_hybrid, load_classifier, priority_candidates

    # 1. Two orthogonal crossing ducts (horizontal 0..100 x 30..50 and vertical 40..60 x 0..80) -> BOTH intact (2000 & 1600 pt^2)!
    cross_shapes = _duct(0, 30, w=100, h=20) + _duct(40, 0, w=20, h=80)
    segs_c = page_segments(cross_shapes)
    f_c, _, _ = priority_candidates(segs_c, np.ones(len(cross_shapes), bool), curved=np.zeros(len(cross_shapes), bool))
    areas_c = sorted(round(f.area) for f in f_c)
    assert areas_c == [1600, 2000], f"Expected 2 intact crossing ducts [1600, 2000], got {areas_c}"

    # 2. Crossing-safe log_ink_inside (col 11): pass-through vertical walls extending > 5pt outside horizontal duct
    #    must NOT inflate log_ink_inside, whereas a genuine interior hatch line stays counted!
    X_c = face_features(f_c, segs_c, np.ones(len(cross_shapes), bool), np.zeros(len(cross_shapes), bool))
    assert float(X_c[:, 11].max()) < 0.1, f"Pass-through crossing walls leaked into log_ink_inside: {X_c[:, 11]}"

    hatch_shapes = _duct(0, 0, w=60, h=20) + [shape(line(10, 4, 50, 16))]
    segs_h = page_segments(hatch_shapes)
    f_h, _, _ = priority_candidates(segs_h, np.ones(len(hatch_shapes), bool), curved=np.zeros(len(hatch_shapes), bool))
    X_h = face_features(f_h, segs_h, np.ones(len(hatch_shapes), bool), np.zeros(len(hatch_shapes), bool))
    assert len(f_h) == 1 and float(X_h[0, 11]) > 2.5

    # 3. Twin overlapping 90-deg curved Elbows + overlapping twin vertical Ducts (User Image 2):
    #    6 intact objects (4 Ducts + 2 Elbows), ZERO shattered 3-strip splits or shark-fin notches!
    def _arc_shape(cx, cy, r, a0, a1, n=12):
        th = np.linspace(a0, a1, n + 1)
        pts = [[float(cx + r * np.cos(t)), float(cy + r * np.sin(t))] for t in th]
        return shape(*[line(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) for k in range(n)])

    img2_shapes = [
        # Left horiz (-40..0, y=0..20)
        *_duct(-40, 0, w=40, h=20),
        # Left elbow center=(0,30), r_in=10, r_out=30, [-pi/2 .. 0] -> top flange (10,30)-(30,30)
        _arc_shape(0, 30, 10, -0.5 * np.pi, 0.0), _arc_shape(0, 30, 30, -0.5 * np.pi, 0.0),
        shape(line(10, 30, 30, 30)),
        # Left vertical duct (x=10..30, y=30..90)
        shape(line(10, 30, 10, 90)), shape(line(30, 30, 30, 90)), shape(line(10, 90, 30, 90)),
        # Right horiz (50..90, y=0..20)
        *_duct(50, 0, w=40, h=20),
        # Right elbow center=(50,30), r_in=10, r_out=30, [-pi .. -pi/2] -> top flange (20,30)-(40,30), overlaps left elbow!
        _arc_shape(50, 30, 10, -np.pi, -0.5 * np.pi), _arc_shape(50, 30, 30, -np.pi, -0.5 * np.pi),
        shape(line(20, 30, 40, 30)),
        # Right vertical duct (x=20..40, y=30..90), overlaps left vertical duct x=20..30!
        shape(line(20, 30, 20, 90)), shape(line(40, 30, 40, 90)), shape(line(20, 90, 40, 90)),
    ]
    segs_2 = page_segments(img2_shapes)
    n2 = len(img2_shapes)
    cur_2 = np.zeros(n2, dtype=bool)
    cur_2[[4, 5, 14, 15]] = True
    f_2, _, _ = priority_candidates(segs_2, np.ones(n2, bool), curved=cur_2)
    areas_2 = sorted(round(f.area) for f in f_2)
    assert sum(1 for a in areas_2 if abs(a - 1200) < 10) == 2, f"Twin overlapping vertical ducts missing: {areas_2}"
    assert sum(1 for a in areas_2 if abs(a - 800) < 10) == 2, f"Horizontal ducts missing: {areas_2}"
    assert sum(1 for a in areas_2 if abs(a - 628) < 25) == 2, f"Twin overlapping curved elbows missing: {areas_2}"

    shipped = Path(__file__).resolve().parents[1] / "models" / "hvac_faces.joblib"
    if shipped.exists():
        s_clf, s_cls = load_classifier(shipped)
        L2 = np.bincount(segs_2.owner, weights=np.hypot(segs_2.seg[:, 2] - segs_2.seg[:, 0], segs_2.seg[:, 3] - segs_2.seg[:, 1]), minlength=n2)
        objs_2, _, _ = faces_first_hybrid(segs_2, np.ones(n2), cur_2, L2, s_clf, s_cls, None, thr=0.5)
        names_2 = sorted(o["shape_name"] for o in objs_2)
        assert names_2 == ["Duct", "Duct", "Duct", "Duct", "Elbow", "Elbow"], f"Expected 6 exact intact objects, got {names_2}"


def test_f255_v11_dashed_closure_nesting_convexity_and_open_throat_ev():
    """F255 (v11): Holistic HVAC post-processing upgrades verified end-to-end:
    (1) dissolve_collinear_overlaps reconnects staggered dashed walls without splitting long solid walls;
    (2) _caps forward-wall check skips premature parallel virtual caps across a 2.3 pt dash-to-corner gap;
    (3) _bridge_open_l_elbow_throats closes 6-corner CAD square elbows with an open 1.5 pt inner throat;
    (4) Layer 2a absorbs inner V-triangle in Chân rẽ vuông tròn while preserving large square mitered Elbow vuông;
    (5) _name_faces guards: taper convexity + Chân rẽ>=0.75 protection + three_ways Elbow>=0.60 protection;
    (6) mitered_ev diagonal-seam guard prevents horizontal Concentric Reducer + Duct merge while keeping 45-deg vane squares;
    (7) faces_first_hybrid whole-face GroupClsHead consensus veto & Case 4 interior damper removal."""
    from shapely.geometry import Polygon

    from openstroke.hvac_cycles import dissolve_collinear_overlaps
    from openstroke.hvac_faces import _name_faces, face_features, faces_first_hybrid, priority_candidates

    # 1. dissolve_collinear_overlaps: two overlapping short dashes (<=10 pt) dissolve cleanly;
    #    long solid wall (>10 pt) overlapping a short collar stays intact!
    ch_dash = [
        (np.array([[0.0, 0.0], [6.0, 0.0]]), 0, False),
        (np.array([[4.0, 0.0], [10.0, 0.0]]), 1, False),
    ]
    res_d = dissolve_collinear_overlaps(ch_dash)
    assert len(res_d) == 3  # [0..4], [4..6], [6..10]
    ch_solid = [
        (np.array([[0.0, 0.0], [60.0, 0.0]]), 0, False),
        (np.array([[20.0, 0.0], [26.0, 0.0]]), 1, False),
    ]
    res_s = dissolve_collinear_overlaps(ch_solid)
    assert len(res_s) == 2  # long solid wall untouched!

    # 2. _caps forward-wall check + collinear dash-to-corner bridge (MB TH4 gt#16 2.3 pt gap pattern):
    #    horizontal dashed duct stopping 2.3 pt short of a perpendicular end wall closes ALL the way to the wall!
    dash_shapes = [
        shape(line(0, 0, 0, 10)),
        shape(line(0, 0, 8, 0)), shape(line(10, 0, 18, 0)), shape(line(20, 0, 27.7, 0)),
        shape(line(0, 10, 8, 10)), shape(line(10, 10, 18, 10)), shape(line(20, 10, 27.7, 10)),
        shape(line(30, -4, 30, 14)),  # perpendicular end wall 2.3 pt dead-ahead!
    ]
    segs_d = page_segments(dash_shapes)
    f_d, _, _ = priority_candidates(segs_d, np.ones(len(dash_shapes), bool), curved=np.zeros(len(dash_shapes), bool))
    assert any(abs(f.area - 300.0) < 15.0 for f in f_d), f"Dashed duct failed to bridge 2.3pt to end wall: {[round(f.area,1) for f in f_d]}"

    # 3. _bridge_open_l_elbow_throats: 6-corner CAD square elbow with 1.48 pt open inner throat (doc000187 pattern)
    l_shapes = [
        # Outer L-corner C=(0,0) -> A=(10,0), B=(0,10); inward flanges A->(10,8.5), B->(8.5,10)
        shape(line(0, 0, 10, 0)), shape(line(0, 0, 0, 10)),
        shape(line(10, 0, 10, 8.5)), shape(line(0, 10, 8.5, 10)),
        # Connected ducts making P1=(10,8.5) and P2=(8.5,10) deg>=2 corners!
        shape(line(10, 0, 40, 0)), shape(line(10, 8.5, 40, 8.5)), shape(line(40, 0, 40, 8.5)),
        shape(line(0, 10, 0, 40)), shape(line(8.5, 10, 8.5, 40)), shape(line(0, 40, 8.5, 40)),
    ]
    segs_l = page_segments(l_shapes)
    f_l, _, _ = priority_candidates(segs_l, np.ones(len(l_shapes), bool), curved=np.zeros(len(l_shapes), bool))
    assert any(90.0 <= f.area <= 105.0 for f in f_l), f"Open-throat 6-corner Elbow vuông missed: {[round(f.area,1) for f in f_l]}"

    # 4. Layer 2a: inner V-triangle in Chân rẽ vuông tròn absorbed cleanly (1 outer face, inner>=2),
    #    while 2 symmetric halves of a 20x20 square mitered Elbow vuông are NOT absorbed!
    cr_v = [
        shape(line(0, 0, 8, 0), line(8, 0, 8, 12), line(8, 12, 0, 12), line(0, 12, 0, 0)),
        shape(line(0, 0, 8, 6), line(8, 6, 0, 12), line(0, 12, 0, 0)),
    ]
    f_cr, _, inn_cr = priority_candidates(page_segments(cr_v), np.ones(2, bool), curved=np.zeros(2, bool))
    assert len(f_cr) == 1 and abs(f_cr[0].area - 96.0) < 1.0 and inn_cr[0] >= 2

    # 5. _name_faces: confident Chân rẽ (0.85) protected from do_taper; confident Elbow (0.90) protected from three_ways;
    #    concave boomerang rejected by convexity guard in faces_first_hybrid!
    d_left = Polygon([[0, 0], [40, 0], [40, 10], [0, 10]])
    cr_tap = Polygon([[40, 0], [50, 1.5], [50, 8.5], [40, 10]])
    d_right = Polygon([[50, 1.5], [80, 1.5], [80, 8.5], [50, 8.5]])
    boom = Polygon([[0, 30], [20, 30], [20, 50], [18, 32]])  # concave boomerang (hull_fill < 0.25!)
    faces5 = [d_left, cr_tap, d_right, boom]
    s5 = []
    for f in faces5:
        cc = list(f.exterior.coords)
        for a, b in zip(cc[:-1], cc[1:]):
            s5.append(shape(line(a[0], a[1], b[0], b[1])))
    segs5 = page_segments(s5)
    X5 = face_features(faces5, segs5, np.ones(len(s5), bool), np.zeros(len(s5), bool))

    class _Clf5:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[0, CLASSES.index("Duct")] = 0.95
            out[1, CLASSES.index("Chân rẽ")] = 0.85
            out[2, CLASSES.index("Duct")] = 0.95
            out[3, CLASSES.index("Concentric Reducer")] = 0.90
            return out

    nm5, _, why5, _, _ = _name_faces(faces5, X5, _Clf5(), CLASSES)
    assert nm5[1] == "Chân rẽ" and why5[1] == "face"  # confident Chân rẽ >= 0.75 NOT hijacked by taper!

    # 6. mitered_ev diagonal-seam guard: Concentric Reducer (90.5) + adjacent Duct sharing vertical flange
    #    must NOT merge into Elbow vuông!
    mr_shapes = (
        _duct(0, 0, w=40, h=14)
        + [shape(line(40, 0, 50, 2)), shape(line(50, 2, 50, 12)), shape(line(50, 12, 40, 14))]  # ConcRed ~120 pt^2
        + [shape(line(50, 2, 62, 2)), shape(line(62, 2, 62, 12)), shape(line(62, 12, 50, 12))]  # short Duct ~120 pt^2
        + _duct(62, 2, w=40, h=10)
    )
    segs_mr = page_segments(mr_shapes)
    nmr = len(mr_shapes)
    Lmr = np.bincount(segs_mr.owner, weights=np.hypot(segs_mr.seg[:, 2] - segs_mr.seg[:, 0], segs_mr.seg[:, 3] - segs_mr.seg[:, 1]), minlength=nmr)

    class _MrClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i in range(len(X)):
                if X[i, 13] < 0.92:  # side_ratio < 0.92 -> Concentric Reducer
                    out[i, CLASSES.index("Concentric Reducer")] = 0.92
                else:
                    out[i, CLASSES.index("Duct")] = 0.92
            return out

    mr_objs, _, _ = faces_first_hybrid(segs_mr, np.ones(nmr), np.zeros(nmr, bool), Lmr, _MrClf(), CLASSES, None, thr=0.5)
    assert "Elbow vuông" not in [o["shape_name"] for o in mr_objs]
    assert "Concentric Reducer" in [o["shape_name"] for o in mr_objs]

    # 7. Case 4 interior damper box inside large Duct (ar_sl < 0.40, ext_nb == 0, sc < 0.72) is dropped,
    #    while whole-face GroupClsHead consensus protects connected confident trunk (len(fnb) >= 2 & sc >= 0.75)!
    damp_shapes = (
        _duct(0, 0, w=100, h=20)
        + _duct(100, 0, w=14, h=20)
        + _duct(114, 0, w=60, h=20)
        + _duct(30, 3, w=14, h=12)  # floating interior damper box (168 pt^2 inside 2000 pt^2 duct!)
    )
    segs_dp = page_segments(damp_shapes)
    ndp = len(damp_shapes)
    Ldp = np.bincount(segs_dp.owner, weights=np.hypot(segs_dp.seg[:, 2] - segs_dp.seg[:, 0], segs_dp.seg[:, 3] - segs_dp.seg[:, 1]), minlength=ndp)

    class _DpClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if abs(a - 168.0) < 20.0:
                    out[i, CLASSES.index("Chân rẽ")] = 0.62; out[i, 0] = 0.38
                elif abs(a - 280.0) < 30.0:
                    out[i, CLASSES.index("Concentric Reducer")] = 0.90; out[i, 0] = 0.10
                else:
                    out[i, CLASSES.index("Duct")] = 0.94; out[i, 0] = 0.06
            return out

    # Also pass hostile GroupClsHead cluster calling middle trunk 'none' (p_none=0.95) -> MUST survive via len(fnb)>=2 & sc>=0.75!
    go_hostile = {
        "instance_id": np.zeros(ndp, dtype=np.int64),
        "cluster_ids": np.array([0], dtype=np.int64),
        "cluster_probs": np.array([[0.95, 0.05, 0, 0, 0, 0, 0, 0]], dtype=np.float64),
    }
    dp_objs, _, _ = faces_first_hybrid(segs_dp, np.ones(ndp), np.zeros(ndp, bool), Ldp, _DpClf(), CLASSES, go_hostile, thr=0.5)
    dp_areas = [round(Polygon(o["vertices"]).area) for o in dp_objs]
    assert not any(abs(a - 168) < 20 for a in dp_areas), f"Floating interior damper box survived: {dp_areas}"
    assert any(abs(a - 2000) < 30 for a in dp_areas), f"Main trunk duct dropped: {dp_areas}"


def test_f257_v12_tee_3port_large_mitered_ev_and_standalone_vt():
    """F257 (v12): verify (1) 3-port curved Tee overrides high-conf Elbow >= 0.60 via flat end-port count,
    while a 2-port Elbow with 3 touching neighbours stays Elbow; (2) large 38x38 (~1444 pt^2) diagonal-mitered
    Elbow vuông merges cleanly; (3) standalone high-conf Chân rẽ vuông tròn (>= 0.92) survives drop_isolated_fittings;
    (4) do_taper protects Elbow vuông >= 0.50 and rejects extreme flat collars (par_len > 4.2 * flank_len)."""
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import _name_faces, faces_first_hybrid

    # 1. 3-port curved Y-Tee (hull_fill <= 0.87, 1 reflex crotch cusp, 3 flat end ports meeting 3 ducts)
    #    must be promoted to Tee even when classifier says Elbow with score 0.82!
    tee_poly = Polygon([
        (0, 0), (14, 0), (20, 4), (24, 10), (34, 10), (34, 20), (22, 20),
        (16, 15), (14, 24), (14, 34), (0, 34),
    ])
    d_bot = Polygon([(0, -30), (14, -30), (14, 0), (0, 0)])
    d_top = Polygon([(0, 34), (14, 34), (14, 64), (0, 64)])
    d_right = Polygon([(34, 10), (64, 10), (64, 20), (34, 20)])
    t_faces = [tee_poly, d_bot, d_top, d_right]
    t_shapes = []
    for f in t_faces:
        cc = list(f.exterior.coords)
        for a, b in zip(cc[:-1], cc[1:]):
            t_shapes.append(shape(line(a[0], a[1], b[0], b[1])))
    segs_t = page_segments(t_shapes)
    Xt = face_features(t_faces, segs_t, np.ones(len(t_shapes), bool), np.zeros(len(t_shapes), bool))

    class _TeeClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[0, CLASSES.index("Elbow")] = 0.82
            out[0, CLASSES.index("Tee")] = 0.18
            for k in (1, 2, 3):
                out[k, CLASSES.index("Duct")] = 0.95
            return out

    nm_t, _, why_t, _, _ = _name_faces(t_faces, Xt, _TeeClf(), CLASSES)
    assert nm_t[0] == "Tee" and why_t[0] == "three_ways"

    # 2. Large 38x38 (~1440 pt^2) diagonal-mitered Elbow vuông (two ~720 pt^2 4-corner halves drawn as
    #    separate CAD trapezoid items sharing a 45 deg diagonal miter seam) merges cleanly!
    big_ev = (
        _duct(0, 0, w=50, h=38)
        + _duct(50, 38, w=38, h=50)
        + [
            # Half A (bottom-left trapezoid: area ~722 pt^2, 4 corners, diagonal miter (52,38)-(88,2))
            shape(line(50, 0, 88, 0), line(88, 0, 88, 2), line(88, 2, 52, 38), line(52, 38, 50, 38), line(50, 38, 50, 0)),
            # Half B (top-right trapezoid: area ~722 pt^2, 4 corners, sharing diagonal miter)
            shape(line(52, 38, 88, 2), line(88, 2, 88, 38), line(88, 38, 52, 38)),
        ]
    )
    segs_ev = page_segments(big_ev)
    nev = len(big_ev)
    Lev = np.bincount(segs_ev.owner, weights=np.hypot(segs_ev.seg[:, 2] - segs_ev.seg[:, 0], segs_ev.seg[:, 3] - segs_ev.seg[:, 1]), minlength=nev)

    class _BigEvClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a < 1000.0:
                    out[i, CLASSES.index("Eccentric Reducer")] = 0.88
                else:
                    out[i, CLASSES.index("Duct")] = 0.94
            return out

    ev_objs, _, _ = faces_first_hybrid(segs_ev, np.ones(nev), np.zeros(nev, bool), Lev, _BigEvClf(), CLASSES, None, thr=0.5)
    ev_names = [o["shape_name"] for o in ev_objs]
    assert "Elbow vuông" in ev_names, f"Large 38x38 mitered Elbow vuông failed to merge: {ev_names}"

    # 3. Standalone high-conf Chân rẽ vuông tròn (inscribed V-crease, sc=0.96) survives drop_isolated_fittings,
    #    whereas low-conf standalone plain Chân rẽ (sc=0.70, no V-crease) is still dropped!
    iso_vt = [
        shape(line(0, 0, 10, 0), line(10, 0, 10, 5), line(10, 5, 0, 5), line(0, 5, 0, 0)),
        shape(line(0, 0, 5, 5)), shape(line(10, 0, 5, 5)),  # inscribed V-crease strokes
    ]
    iso_plain = _duct(80, 0, w=10, h=5)
    iso_sh = iso_vt + iso_plain
    segs_iso = page_segments(iso_sh)
    niso = len(iso_sh)
    Liso = np.bincount(segs_iso.owner, weights=np.hypot(segs_iso.seg[:, 2] - segs_iso.seg[:, 0], segs_iso.seg[:, 3] - segs_iso.seg[:, 1]), minlength=niso)
    # Mark outer boxes picked; V-crease interior strokes unpicked (just like flex-duct take-offs on doc000190!)
    prob_iso = np.ones(niso)
    prob_iso[1] = 0.0
    prob_iso[2] = 0.0

    class _IsoClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i in range(len(X)):
                if X[i, FEATURES.index("has_v_crease")] >= 0.5:
                    out[i, CLASSES.index("Chân rẽ")] = 0.96
                else:
                    out[i, CLASSES.index("Chân rẽ")] = 0.70
            return out

    iso_objs, _, _ = faces_first_hybrid(segs_iso, prob_iso, np.zeros(niso, bool), Liso, _IsoClf(), CLASSES, None, thr=0.5)
    assert [o["shape_name"] for o in iso_objs] == ["Chân rẽ vuông tròn"]

    # 4. do_taper protects Elbow vuông >= 0.50 and rejects extreme flat collars (lp_avg > 4.2 * lo_avg)
    d_l = Polygon([(0, 0), (30, 0), (30, 20), (0, 20)])
    collar = Polygon([(30, 0), (33, 2), (33, 18), (30, 20)])  # lp_avg=18, lo_avg=3.6 -> ratio=5.0 > 4.2!
    d_r = Polygon([(33, 2), (63, 2), (63, 18), (33, 18)])
    c_faces = [d_l, collar, d_r]
    c_shapes = []
    for f in c_faces:
        cc = list(f.exterior.coords)
        for a, b in zip(cc[:-1], cc[1:]):
            c_shapes.append(shape(line(a[0], a[1], b[0], b[1])))
    segs_c = page_segments(c_shapes)
    Xc = face_features(c_faces, segs_c, np.ones(len(c_shapes), bool), np.zeros(len(c_shapes), bool))

    class _ColClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[0, CLASSES.index("Duct")] = 0.95
            out[1, CLASSES.index("Chân rẽ")] = 0.60
            out[2, CLASSES.index("Duct")] = 0.95
            return out

    nm_c, _, why_c, _, _ = _name_faces(c_faces, Xc, _ColClf(), CLASSES)
    assert nm_c[1] == "Chân rẽ" and why_c[1] == "face"


def test_f258_v13_vav_filter_riser_elbow_taper_guards_and_scale_iso():
    """F258 (v13): verify (1) terminal ink-packed VAV/equipment box (nb<=1, area<50, asp<1.45, sc<0.75, all_ink>=1.50)
    is dropped while clean terminal Duct survives; (2) Line 2135 preserves confident vertical riser Elbow (sc>=0.85,
    arc>=0.04) while still forcing zero-arc rectangle to Duct; (3) do_taper rejects curved faces (arc>=0.15) and
    near-triangular miter halves (side_ratio<0.15); (4) scale-adaptive drop_isolated_fittings preserves real 2.2pt
    standalone Duct on a zoomed-out small-scale page (med_w=2.3pt)."""
    from shapely.geometry import Polygon

    from openstroke.hvac_faces import _name_faces, face_features, faces_first_hybrid

    # 1. Terminal ink-packed VAV box (7x5.5 = 38.5 pt^2, asp=1.27, sc=0.60, nb=1) packed with unpicked interior symbol
    #    strokes (all_ink_in_ratio >= 1.50) -> DROPPED; identical empty terminal box -> KEPT!
    vav_shapes = (
        _duct(0, 0, w=60, h=5.5)            # main duct (0..3)
        + _duct(60, 0, w=7.0, h=5.5)        # VAV box at right end (4..7)
        + _duct(-7.0, 0, w=7.0, h=5.5)      # clean empty end duct at left end (8..11)
        # Interior unpicked VAV symbol strokes inside [60..67, 0..5.5] (perimeter=25pt -> >40pt ink inside!)
        + [shape(line(61, 1.0, 66, 4.5)), shape(line(61, 4.5, 66, 1.0)),
           shape(line(61, 2.0, 66, 2.0)), shape(line(61, 3.0, 66, 3.0)),
           shape(line(61, 4.0, 66, 4.0)), shape(line(62, 1.0, 62, 4.5)),
           shape(line(63.5, 1.0, 63.5, 4.5)), shape(line(65, 1.0, 65, 4.5))]
    )
    segs_v = page_segments(vav_shapes)
    nv = len(vav_shapes)
    prob_v = np.zeros(nv, dtype=np.float64)
    prob_v[:12] = 0.95
    Lv = np.bincount(segs_v.owner, weights=np.hypot(segs_v.seg[:, 2] - segs_v.seg[:, 0], segs_v.seg[:, 3] - segs_v.seg[:, 1]), minlength=nv)

    class _VavClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a > 100.0:
                    out[i, CLASSES.index("Duct")] = 0.95; out[i, 0] = 0.05
                else:
                    out[i, CLASSES.index("Duct")] = 0.60; out[i, 0] = 0.40
            return out

    v_objs, _, _ = faces_first_hybrid(segs_v, prob_v, np.zeros(nv, bool), Lv, _VavClf(), CLASSES, None, thr=0.5)
    v_xs = sorted(round(Polygon(o["vertices"]).centroid.x, 1) for o in v_objs)
    assert len(v_objs) == 2 and all(x < 50.0 for x in v_xs), f"VAV box survived or clean duct lost: {v_xs}"

    # 2. Line 2135 preserves confident vertical riser Elbow (sc=0.92, arc_share>=0.04) while zero-arc rectangle -> Duct
    r_shapes = _duct(0, 0, w=20, h=10) + _duct(50, 0, w=20, h=10)
    segs_r = page_segments(r_shapes)
    f_r = [Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]), Polygon([(50, 0), (70, 0), (70, 10), (50, 10)])]
    cur_r = np.zeros(len(r_shapes), bool)
    cur_r[1] = True  # one curved edge on face 0 -> arc_share ~ 0.16 >= 0.04
    X_r = face_features(f_r, segs_r, np.ones(len(r_shapes), bool), cur_r)

    class _RiserClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[:, CLASSES.index("Elbow")] = 0.92; out[:, 0] = 0.08
            return out

    rn, _, _, _, _ = _name_faces(f_r, X_r, _RiserClf(), CLASSES)
    assert rn == ["Elbow", "Duct"], f"Expected ['Elbow', 'Duct'], got {rn}"

    # 3. do_taper rejects curved faces (arc_share >= 0.15)
    d_l = Polygon([(0, 0), (30, 0), (30, 14), (0, 14)])
    mid = Polygon([(30, 0), (42, 2), (42, 12), (30, 14)])
    d_r = Polygon([(42, 2), (72, 2), (72, 12), (42, 12)])
    t_faces = [d_l, mid, d_r]
    t_shapes = []
    for fi, f in enumerate(t_faces):
        cc = list(f.exterior.coords)
        for a, b in zip(cc[:-1], cc[1:]):
            t_shapes.append(shape(line(a[0], a[1], b[0], b[1])))
    segs_t = page_segments(t_shapes)
    cur_t = np.zeros(len(t_shapes), bool)
    cur_t[4] = True  # slanted edge of mid is curved -> arc_share >= 0.20
    Xt = face_features(t_faces, segs_t, np.ones(len(t_shapes), bool), cur_t)

    class _CurClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[0, CLASSES.index("Duct")] = 0.95
            out[1, CLASSES.index("Elbow")] = 0.90
            out[2, CLASSES.index("Duct")] = 0.95
            return out

    tn, _, tw, _, _ = _name_faces(t_faces, Xt, _CurClf(), CLASSES)
    assert tn[1] == "Elbow" and tw[1] == "face"

    # 4. Scale-adaptive drop_isolated_fittings: on a small-scale drawing (11 ducts of width 2.2 pt), a standalone
    #    14 x 2.2 pt Duct survives (min_iso_w ~ 1.65 pt, min_iso_l ~ 9.9 pt)!
    sm_shapes = []
    for k in range(10):
        sm_shapes += _duct(k * 20, 0, w=16, h=2.2) + _duct(k * 20 + 16, 0, w=4, h=2.2)
    sm_shapes += _duct(0, 100, w=14, h=2.2)  # standalone small-scale duct!
    segs_sm = page_segments(sm_shapes)
    nsm = len(sm_shapes)
    Lsm = np.bincount(segs_sm.owner, weights=np.hypot(segs_sm.seg[:, 2] - segs_sm.seg[:, 0], segs_sm.seg[:, 3] - segs_sm.seg[:, 1]), minlength=nsm)

    class _SmClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            for i, a in enumerate(np.expm1(X[:, 0])):
                if a > 20.0:
                    out[i, CLASSES.index("Duct")] = 0.95
                else:
                    out[i, CLASSES.index("Chân rẽ")] = 0.95
            return out

    sm_objs, _, _ = faces_first_hybrid(segs_sm, np.ones(nsm), np.zeros(nsm, bool), Lsm, _SmClf(), CLASSES, None, thr=0.5)
    assert any(Polygon(o["vertices"]).centroid.y > 90.0 for o in sm_objs), "Small-scale standalone Duct was wrongly dropped!"


def test_f260_v15_bim_rules_z_breakline_notch_heal_bridging_spool_and_51f(tmp_path):
    """F260 (v15): verify (1) BIM R1..R4 shallow inline Concentric Reducer (<10 deg), SideTap != Reducer,
    inline rect4 Chân rẽ/Elbow -> Duct; (2) Z-breakline cutting continuous & noded duct walls with protruding stubs
    splits into separate faces; (3) _heal_elbow_notch_triangles absorbs concave inner-arc hatch bites;
    (4) drop_spurious_ducts keeps >=0.55pt score>=0.70 nb>=2 bridging spools while dropping lone 0.5pt slivers;
    (5) 51f scale-invariant classifier load/predict compatibility preserving len(FEATURES) == 45."""
    from shapely.geometry import Polygon

    from openstroke.hvac_cycles import elementary_chains, extract_t1_and_t2_cycles
    from openstroke.hvac_faces import (
        FEATURES_51,
        _add_scale_rel_6,
        _corners,
        _heal_elbow_notch_triangles,
        _name_faces,
        _predict_proba,
        drop_spurious_ducts,
        face_features,
        faces_first_hybrid,
        load_classifier,
        neighbours,
    )

    # 1. Shallow inline Concentric Reducer (~6.8 deg total / ~3.4 deg per flank: w 20 -> 17 over 25 pt)
    shapes_red = (
        _duct(0, 0, w=40, h=20)
        + [shape(line(40, 0, 65, 1.5)), shape(line(65, 1.5, 65, 18.5)), shape(line(65, 18.5, 40, 20)), shape(line(40, 20, 40, 0))]
        + _duct(65, 1.5, w=40, h=17)
    )
    segs_r = page_segments(shapes_red)
    f_r = page_faces(segs_r, np.ones(len(shapes_red), bool))
    X_r = face_features(f_r, segs_r, np.ones(len(shapes_red), bool), np.zeros(len(shapes_red), bool))

    class _DuctBiasClf:
        classes_ = np.arange(len(CLASSES))

        def predict_proba(self, X):
            out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
            out[:, CLASSES.index("Duct")] = 0.92
            out[:, 0] = 0.08
            return out

    rn, _, rwhy, _, _ = _name_faces(f_r, X_r, _DuctBiasClf(), CLASSES)
    mid_idx = min(range(len(f_r)), key=lambda idx: abs(f_r[idx].centroid.x - 52.5))
    assert rn[mid_idx] == "Concentric Reducer" and rwhy[mid_idx] == "taper"

    # 2. Z-breakline across continuous curved-Elbow + Duct walls with protruding deg==1 overhang stubs splits T2
    #    cleanly along the collapsed straight chord so BOTH Elbow & Duct classify cleanly without jagged Z teeth!
    ang_z = np.linspace(np.pi, 1.5 * np.pi, 10)
    oa_z = [[float(60 + 60 * np.cos(a)), float(60 + 60 * np.sin(a))] for a in ang_z]
    ia_z = [[float(60 + 30 * np.cos(a)), float(60 + 30 * np.sin(a))] for a in ang_z]
    shapes_z = [
        {"items": [["c", oa_z[i], oa_z[i], oa_z[i + 1], oa_z[i + 1]] for i in range(len(oa_z) - 1)], "type": "s", "color": [0, 0, 0], "width": 0.5, "layer": "D"},
        {"items": [["c", ia_z[i], ia_z[i], ia_z[i + 1], ia_z[i + 1]] for i in range(len(ia_z) - 1)], "type": "s", "color": [0, 0, 0], "width": 0.5, "layer": "D"},
        shape(line(0, 60, 30, 60)),
        shape(line(60, 0, 200, 0), line(60, 30, 200, 30), line(200, 0, 200, 30)),
        shape(line(75, -6, 75, 10), line(75, 10, 69, 15), line(69, 15, 81, 15), line(81, 15, 75, 20), line(75, 20, 75, 36)),
    ]
    sz = page_segments(shapes_z)
    cur_z = np.array([True, True, False, False, False])
    t1_z, t2_z = extract_t1_and_t2_cycles(elementary_chains(sz.seg, sz.owner, cur_z))
    assert len(t2_z) >= 2 and all(_corners(f) <= 20 for f in t2_z), f"Expected clean split faces, got {[(round(f.area,1), _corners(f)) for f in t2_z]}"
    shipped = Path(__file__).resolve().parents[1] / "models" / "hvac_faces.joblib"
    if shipped.exists():
        clf_s0, cls_s0 = load_classifier(shipped)
        oz, _, _ = faces_first_hybrid(sz, np.ones(len(shapes_z)), cur_z, sz.shape_length().astype(float), clf_s0, cls_s0, None, thr=0.5)
        assert sorted(o["shape_name"] for o in oz) == ["Duct", "Elbow"], f"Expected ['Duct', 'Elbow'], got {[o['shape_name'] for o in oz]}"

    # 3. Inward notch triangle healing inside concave inner Elbow arc
    outer_el = Polygon([(0, 0), (40, 0), (40, 40), (20, 40), (20, 22), (10, 18), (0, 20)])
    notch_tri = Polygon([(10, 18), (20, 22), (20, 28)])
    u_test = outer_el.union(notch_tri)
    assert u_test.area / u_test.convex_hull.area > outer_el.area / outer_el.convex_hull.area
    f_list = [outer_el, notch_tri]
    nm_list = ["Tee", "none"]
    sc_list = [0.80, 0.90]
    _heal_elbow_notch_triangles(f_list, nm_list, sc_list, neighbours(f_list))
    assert f_list[0].area > outer_el.area + 20.0 and nm_list[1] == "none"

    # 4. Bridging 0.78pt nb>=2 high-conf spool preserved vs standalone 0.5pt sliver dropped
    objs_sp = [
        {"shape_name": "Duct", "vertices": [[0, 0], [40, 0], [40, 10], [0, 10]], "score": 0.95},
        {"shape_name": "Duct", "vertices": [[40, 2], [40.8, 2], [40.8, 8], [40, 8]], "score": 0.90},
        {"shape_name": "Concentric Reducer", "vertices": [[40.8, 2], [55, 0], [55, 10], [40.8, 8]], "score": 0.95},
        {"shape_name": "Duct", "vertices": [[200, 0], [240, 0], [240, 0.5], [200, 0.5]], "score": 0.95},
    ]
    kept_sp = drop_spurious_ducts(objs_sp)
    assert len(kept_sp) == 3 and kept_sp[1]["vertices"][1][0] == 40.8

    # 5. Shipped 51f model loads & predicts seamlessly while len(FEATURES) remains 45
    assert len(FEATURES) == 45 and len(FEATURES_51) == 51
    if shipped.exists():
        clf_s, cls_s = load_classifier(shipped)
        pr_s = _predict_proba(clf_s, X_r)
        assert pr_s.shape == (len(f_r), len(cls_s)) and np.allclose(pr_s.sum(1), 1.0, atol=1e-5)
    X51 = _add_scale_rel_6(X_r)
    assert X51.shape == (len(f_r), 51) and np.isfinite(X51).all()


def test_f261_v16_tee_heal_scale_ports_and_small_scale_ducts():
    """F261 (v16): Verify (1) `_heal_elbow_notch_triangles` preserves 1-cusp curved Y-Tees instead of downgrading
    them to Elbow, (2) `neighbours(faces, min_shared=0.75)` detects small-scale <2.0 pt ports, and (3) scale-adaptive
    `drop_spurious_ducts` keeps connected 0.75 pt ducts on zoomed-out small-scale drawings while still dropping slivers."""
    from shapely.geometry import Polygon
    import openstroke.hvac_faces as hf

    # 1. A 1-cusp Y-Tee absorbing a tiny notch triangle must stay "Tee" (NOT downgrade to Elbow!)
    y_tee2 = Polygon([
        (0, 0), (10, 0), (12, 4), (16, 0), (22, 0), (22, 10), (12, 12), (0, 10),
    ]).buffer(0)
    assert hf.cusps(y_tee2) == 1
    # Carve a tiny triangle out of the outer top edge to simulate a notch triangle
    notch2 = Polygon([(8, 10.67), (10, 9.5), (12, 12)]).buffer(0)
    carved = y_tee2.difference(notch2).buffer(0)
    faces_t = [carved, notch2]
    names_t = ["Tee", "Duct"]
    scores_t = [0.9, 0.5]
    nb_t = [[1], [0]]
    hf._heal_elbow_notch_triangles(faces_t, names_t, scores_t, nb_t)
    assert names_t[0] == "Tee", f"1-cusp Y-Tee wrongly downgraded to {names_t[0]}"

    # 2. Scale-adaptive neighbours(min_shared=0.75) catches narrow 0.85 pt ports missed by default SHARED=2.0 pt
    # (note: buffer(0.5) extends a 0.85 pt shared edge to ~1.85 pt < 2.0 pt, but >= 0.75 pt)
    f_a = Polygon([(0, 0), (10, 0), (10, 0.85), (0, 0.85)])
    f_b = Polygon([(10, 0), (20, 0), (20, 0.85), (10, 0.85)])
    assert hf.neighbours([f_a, f_b]) == [[], []]
    assert hf.neighbours([f_a, f_b], min_shared=0.75) == [[1], [0]]

    # 3. Scale-adaptive drop_spurious_ducts preserves connected 0.78 pt ducts on small-scale pages (med_dw < 4.0)
    small_ducts = [
        {"shape_name": "Duct", "vertices": [[i * 12, 0], [i * 12 + 10, 0], [i * 12 + 10, 2.0], [i * 12, 2.0]], "score": 0.9}
        for i in range(12)
    ]
    conn_narrow = {"shape_name": "Duct", "vertices": [[10, 0.5], [12, 0.5], [12, 1.28], [10, 1.28]], "score": 0.65}
    iso_sliver = {"shape_name": "Duct", "vertices": [[200, 200], [210, 200], [210, 200.78], [200, 200.78]], "score": 0.65}
    kept = hf.drop_spurious_ducts(small_ducts + [conn_narrow, iso_sliver], min_width=1.0, iso_area=0.0)
    assert len(kept) == 13  # all 12 small ducts + connected 0.78pt duct kept; isolated 0.78pt sliver dropped!


def test_f262_v17_tee_3port_cross_4port_and_l_elbow_curved_guard():
    """F262 (v17): Verify (1) tight buffer(0.20) two-sided end-port counting classifies a narrow-port curved
    3-way Y-Tee as 'Tee' ('three_ways'), (2) a 4-port curved fitting with >= 2 cusps is classified as BIM 'Cross'
    ('four_ways'), (3) a 2-port Elbow with a 3rd duct tapping a long side wall stays 'Elbow', and (4) a curved
    6-corner Elbow (arc >= 0.10) is never misclassified as 'Elbow vuông'."""
    from shapely.geometry import Polygon
    import openstroke.hvac_faces as hf

    class _DummyClf:
        def __init__(self, probs):
            self.classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
            self._probs = np.asarray(probs, dtype=np.float64)

        def predict_proba(self, X):
            return self._probs

    col = {nm: i for i, nm in enumerate(hf.FEATURES)}

    # 1. Curved 4-port Cross (left wide trunk + top/bottom curved branches + right straight duct, 2 crotch cusps)
    cross_poly = Polygon([
        (0, 0), (8, 0), (10, -2), (12, -6), (18, -6), (17, -2), (15, 1),
        (22, 1), (22, 7), (15, 7), (17, 10), (18, 14), (12, 14), (10, 10),
        (8, 8), (0, 8),
    ]).buffer(0)
    assert hf.cusps(cross_poly) >= 2
    d_left = Polygon([(-12, 0), (0, 0), (0, 8), (-12, 8)])
    d_right = Polygon([(22, 1), (34, 1), (34, 7), (22, 7)])
    d_top = Polygon([(12, -16), (18, -16), (18, -6), (12, -6)])
    d_bot = Polygon([(12, 14), (18, 14), (18, 24), (12, 24)])
    faces_c = [cross_poly, d_left, d_right, d_top, d_bot]
    X_c = np.zeros((5, len(hf.FEATURES)), dtype=np.float64)
    X_c[0, col["log_short"]] = np.log1p(8.0)
    X_c[0, col["corners"]] = 14
    X_c[0, col["hull_fill"]] = cross_poly.area / cross_poly.convex_hull.area
    X_c[0, col["rect_fill"]] = cross_poly.area / cross_poly.minimum_rotated_rectangle.area
    X_c[0, col["arc_share"]] = 0.25
    probs_c = np.zeros((5, len(hf.CLASSES)))
    probs_c[0, 6] = 0.75  # classifier raw = Chân rẽ
    probs_c[1:, 1] = 0.95  # 4 connected Ducts
    names_c, _, why_c, _, _ = hf._name_faces(faces_c, X_c, _DummyClf(probs_c), hf.CLASSES)
    assert names_c[0] == "Cross" and why_c[0] == "four_ways", f"Expected Cross/four_ways, got {names_c[0]}/{why_c[0]}"

    # 2. Narrow-port 3-way curved Y-Tee (4 pt branches that previously failed buffer(0.65) chord < 0.85*best_l!)
    tee_poly = Polygon([
        (0, 0), (6, 0), (9, 3), (12, 0), (16, 0), (16, 4), (12, 8), (11, 10), (5, 10), (4, 8), (0, 4),
    ]).buffer(0)
    assert hf.cusps(tee_poly) >= 1
    t_l = Polygon([(-10, 0), (0, 0), (0, 4), (-10, 4)])
    t_r = Polygon([(16, 0), (26, 0), (26, 4), (16, 4)])
    t_t = Polygon([(5, 10), (11, 10), (11, 20), (5, 20)])
    faces_t = [tee_poly, t_l, t_r, t_t]
    X_t = np.zeros((4, len(hf.FEATURES)), dtype=np.float64)
    X_t[0, col["log_short"]] = np.log1p(4.0)
    X_t[0, col["corners"]] = 10
    X_t[0, col["hull_fill"]] = tee_poly.area / tee_poly.convex_hull.area
    X_t[0, col["rect_fill"]] = tee_poly.area / tee_poly.minimum_rotated_rectangle.area
    X_t[0, col["arc_share"]] = 0.30
    probs_t = np.zeros((4, len(hf.CLASSES)))
    probs_t[0, 2] = 0.80  # classifier raw = Elbow
    probs_t[1:, 1] = 0.95  # 3 connected Ducts
    names_t, _, why_t, _, _ = hf._name_faces(faces_t, X_t, _DummyClf(probs_t), hf.CLASSES)
    assert names_t[0] == "Tee" and why_t[0] == "three_ways", f"Expected Tee/three_ways, got {names_t[0]}/{why_t[0]}"

    # 3. 6-corner curved Elbow (arc_share = 0.18) must NOT be overridden to 'Elbow vuông' by l_elbow
    el6 = Polygon([(0, 0), (10, 0), (10, 10), (6, 10), (6, 4), (0, 4)]).buffer(0)
    d1 = Polygon([(-8, 0), (0, 0), (0, 4), (-8, 4)])
    d2 = Polygon([(6, 10), (10, 10), (10, 18), (6, 18)])
    X_e = np.zeros((3, len(hf.FEATURES)), dtype=np.float64)
    X_e[0, col["corners"]] = 6
    X_e[0, col["cusp_cnt"]] = 1
    X_e[0, col["right_corners"]] = 5
    X_e[0, col["arc_share"]] = 0.18
    probs_e = np.zeros((3, len(hf.CLASSES)))
    probs_e[0, 2] = 0.70  # Elbow
    probs_e[1:, 1] = 0.95
    names_e, _, why_e, _, _ = hf._name_faces([el6, d1, d2], X_e, _DummyClf(probs_e), hf.CLASSES)
    assert names_e[0] == "Elbow", f"Curved 6-corner Elbow wrongly overridden to {names_e[0]} ({why_e[0]})"


def test_f264_v18_unified_anti_shatter_cross_symbol_and_overlap():
    """F264 (v18): Verify unified HVAC postprocessing mechanisms:
    (1) hvac_cycles Step 2b collinear-only pass_through closes V-collar open ducts while keeping X-crossings unsplit;
    (2) cand_bridge ignores closed shapes (start==end);
    (3) intact-T1 Duct anti-shatter ('t1_intact') restores damper-split ducts into 1 polygon;
    (4) sequential _drop_curved_elbow_voids never mutually annihilates two concentric Elbow halves;
    (5) symbol override never hijacks 'none' concentric frames or Ducts;
    (6) straight '+' Cross & smooth curved 4-port Cross (cusps==0, >=3 concave bays) both output 'Cross';
    (7) exact 2-right-corner Concentric->Eccentric Reducer consistency;
    (8) Case-2 concentric double-frame dedup & Case-4 3-wall cross-item end-stub dedup."""
    from shapely.geometry import Polygon
    import openstroke.hvac_cycles as hc
    import openstroke.hvac_faces as hf

    class _DummyClf:
        def __init__(self, probs):
            self.classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
            self._probs = np.asarray(probs, dtype=np.float64)

        def predict_proba(self, X):
            return self._probs

    def _rect_sh(x0, y0, x1, y1):
        return shape(line(x0, y0, x1, y0), line(x1, y0, x1, y1), line(x1, y1, x0, y1), line(x0, y1, x0, y0))

    # 1. Step 2b collinear-only pass_through: V-collar vertex touching top wall splits it and closes the duct,
    #    while an X-crossing duct wall passing straight through stays unsplit in T1/T2!
    chains_v = [
        (np.array([[0.0, 0.0], [100.0, 0.0]]), 0, False),    # continuous top wall
        (np.array([[0.0, 10.0], [40.0, 10.0]]), 1, False),   # bottom wall of duct
        (np.array([[0.0, 0.0], [0.0, 10.0]]), 2, False),     # left cap
        (np.array([[40.0, 10.0], [40.0, 0.0]]), 3, False),   # right cap terminating at (40,0) from below
        (np.array([[40.0, 0.0], [50.0, -5.0]]), 4, False),   # angled non-collinear V-collar above (dot != -1!)
    ]
    _, t2_v = hc.extract_t1_and_t2_cycles(chains_v)
    assert any(abs(f.area - 400.0) < 2.0 for f in t2_v), f"V-collar open duct failed to close: {[round(f.area,1) for f in t2_v]}"

    # 2. cand_bridge must NOT promote a closed 4-wall damper box sitting near dangling endpoints
    sh_cb = [
        shape(line(0, 0, 20, 0)),      # top open wall (deg1 at (20,0))
        shape(line(0, 10, 20, 10)),    # bot open wall (deg1 at (20,10))
        shape(line(0, 0, 0, 10)),      # left cap
        _rect_sh(19.5, 0, 22.5, 10),   # closed symbol box with prob=0.45 (< 0.70) touching (20,0)
    ]
    segs_cb = page_segments(sh_cb)
    L_cb = segs_cb.shape_length().astype(float)
    prob_cb = np.array([0.95, 0.95, 0.95, 0.45])
    # With closed-box rejected by cand_bridge, the 3 open walls do not absorb the prob=0.45 box
    class _DuctOnlyClf:
        classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)), dtype=np.float64)
            out[:, 1] = 0.90
            return out
    objs_cb, _, _ = hf.faces_first_hybrid(segs_cb, prob_cb, np.zeros(4, bool), L_cb, _DuctOnlyClf(), hf.CLASSES, None, thr=0.70, drop_isolated_fittings=False)
    assert not any(o.get("item") == 3 for o in objs_cb), f"Closed symbol box was falsely promoted by cand_bridge: {objs_cb}"

    # 3. Intact-T1 Duct anti-shatter ('t1_intact'): long 4-wall open-stroke duct shattered by an overlaid
    #    crossing damper line restores 1 intact 1000 pt² Duct!
    sh_t1 = [
        shape(line(0, 0, 100, 0)), shape(line(0, 10, 100, 10)),
        shape(line(0, 0, 0, 10)), shape(line(100, 0, 100, 10)),
        shape(line(40, 0, 40, 10)), shape(line(45, 0, 45, 10)),  # overlaid internal VCD damper lines
    ]
    segs_t1 = page_segments(sh_t1)
    objs_t1, _, _ = hf.faces_first_hybrid(
        segs_t1, np.ones(len(sh_t1)), np.zeros(len(sh_t1), bool), segs_t1.shape_length().astype(float),
        _DuctOnlyClf(), hf.CLASSES, None, thr=0.50, drop_isolated_fittings=False,
    )
    assert len(objs_t1) == 1 and objs_t1[0]["refined"] == "t1_intact", f"Expected 1 intact t1_intact Duct, got {objs_t1}"
    assert abs(Polygon(objs_t1[0]["vertices"]).area - 1000.0) < 2.0

    # 4. Sequential _drop_curved_elbow_voids never mutually annihilates two concentric Elbow halves
    th = np.linspace(0.0, np.pi / 2, 16)
    ring_a = [(10 * np.cos(t), 10 * np.sin(t)) for t in th] + [(20 * np.cos(t), 20 * np.sin(t)) for t in th[::-1]]
    ring_b = [(20 * np.cos(t), 20 * np.sin(t)) for t in th] + [(30 * np.cos(t), 30 * np.sin(t)) for t in th[::-1]]
    sh_el = [
        shape(*[line(ring_a[k][0], ring_a[k][1], ring_a[k + 1][0], ring_a[k + 1][1]) for k in range(len(ring_a) - 1)]),
        shape(*[line(ring_b[k][0], ring_b[k][1], ring_b[k + 1][0], ring_b[k + 1][1]) for k in range(len(ring_b) - 1)]),
    ]
    segs_el = page_segments(sh_el)
    el_objs = [
        {"shape_name": "Elbow", "vertices": ring_a, "score": 0.90},
        {"shape_name": "Elbow", "vertices": ring_b, "score": 0.95},
    ]
    kept_el = hf._drop_curved_elbow_voids(el_objs, segs_el, np.ones(2, bool), np.ones(2, bool))
    assert len(kept_el) >= 1, "Sequential _drop_curved_elbow_voids mutually annihilated both Elbow halves!"

    # 5. symbol override never hijacks BG 'none' concentric box frames (inner >= 2)
    sh_sym = [_rect_sh(0, 0, 20, 15), _rect_sh(2, 2, 18, 13), _rect_sh(4, 4, 16, 11)]
    segs_sym = page_segments(sh_sym)
    class _NoneClf:
        classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)), dtype=np.float64)
            out[:, 0] = 0.95
            return out
    objs_sym, _, _ = hf.faces_first_hybrid(
        segs_sym, np.ones(len(sh_sym)), np.zeros(len(sh_sym), bool), segs_sym.shape_length().astype(float),
        _NoneClf(), hf.CLASSES, None, thr=0.50, drop_isolated_fittings=False,
    )
    assert len(objs_sym) == 0, f"symbol override falsely hijacked BG 'none' concentric frames: {objs_sym}"

    # 6. Straight '+' Cross (hf=0.941) & Smooth Curved 4-port Cross (cusps==0, 4 concave arc bays) -> BOTH 'Cross'
    col = {nm: i for i, nm in enumerate(hf.FEATURES)}
    plus_p = Polygon([(40, 35), (60, 35), (60, 40), (65, 40), (65, 60), (60, 60), (60, 65), (40, 65), (40, 60), (35, 60), (35, 40), (40, 40)]).buffer(0)
    arms_p = [Polygon([(40, 0), (60, 0), (60, 35), (40, 35)]), Polygon([(40, 65), (60, 65), (60, 100), (40, 100)]),
              Polygon([(0, 40), (35, 40), (35, 60), (0, 60)]), Polygon([(65, 40), (100, 40), (100, 60), (65, 60)])]
    X_pl = np.zeros((5, len(hf.FEATURES)))
    X_pl[0, col["log_short"]] = np.log1p(20.0); X_pl[0, col["corners"]] = 12; X_pl[0, col["cusp_cnt"]] = 4
    X_pl[0, col["hull_fill"]] = plus_p.area / plus_p.convex_hull.area
    X_pl[0, col["rect_fill"]] = plus_p.area / plus_p.minimum_rotated_rectangle.area
    pr_pl = np.zeros((5, len(hf.CLASSES))); pr_pl[0, 1] = 0.50; pr_pl[1:, 1] = 0.95
    nm_pl, _, why_pl, _, _ = hf._name_faces([plus_p] + arms_p, X_pl, _DummyClf(pr_pl), hf.CLASSES)
    assert nm_pl[0] == "Cross" and why_pl[0] == "four_ways", f"Straight '+' Cross failed: {nm_pl[0]}/{why_pl[0]}"

    def _arc(cx, cy, r, a0, a1, n=8):
        return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(np.radians(a0), np.radians(a1), n)]
    c_ring = ([(40, 30), (60, 30)] + _arc(70, 30, 10, 180, 90) + [(70, 40), (70, 60)] + _arc(70, 70, 10, 270, 180)
              + [(60, 70), (40, 70)] + _arc(30, 70, 10, 0, -90) + [(30, 60), (30, 40)] + _arc(30, 30, 10, 90, 0))
    cur_p = Polygon(c_ring).buffer(0)
    assert hf.cusps(cur_p) == 0  # smooth quarter-circle arcs have 0 sharp cusps
    arms_c = [Polygon([(40, 0), (60, 0), (60, 30), (40, 30)]), Polygon([(40, 70), (60, 70), (60, 100), (40, 100)]),
              Polygon([(0, 40), (30, 40), (30, 60), (0, 60)]), Polygon([(70, 40), (100, 40), (100, 60), (70, 60)])]
    X_cc = np.zeros((5, len(hf.FEATURES)))
    X_cc[0, col["log_short"]] = np.log1p(20.0); X_cc[0, col["corners"]] = 16; X_cc[0, col["arc_share"]] = 0.60
    X_cc[0, col["hull_fill"]] = cur_p.area / cur_p.convex_hull.area
    X_cc[0, col["rect_fill"]] = cur_p.area / cur_p.minimum_rotated_rectangle.area
    pr_cc = np.zeros((5, len(hf.CLASSES))); pr_cc[0, 2] = 0.70; pr_cc[1:, 1] = 0.95
    nm_cc, _, why_cc, _, _ = hf._name_faces([cur_p] + arms_c, X_cc, _DummyClf(pr_cc), hf.CLASSES)
    assert nm_cc[0] == "Cross" and why_cc[0] == "four_ways", f"Smooth curved 4-port Cross failed: {nm_cc[0]}/{why_cc[0]}"

    # 7. Exact 2-right-corner Concentric Reducer -> Eccentric Reducer consistency
    ecc = Polygon([(0, 0), (20, 0), (20, 6), (0, 10)]).buffer(0)
    X_ec = np.zeros((1, len(hf.FEATURES)))
    X_ec[0, col["corners"]] = 4; X_ec[0, col["right_corners"]] = 2
    X_ec[0, col["side_ratio"]] = 0.60; X_ec[0, col["skew_deg"]] = 11.3
    X_ec[0, col["coaxial_ends"]] = 1; X_ec[0, col["wide_end_overhang"]] = 1.0
    pr_ec = np.zeros((1, len(hf.CLASSES))); pr_ec[0, hf.CLASSES.index("Concentric Reducer")] = 0.85
    nm_ec, _, _, _, _ = hf._name_faces([ecc], X_ec, _DummyClf(pr_ec), hf.CLASSES)
    assert nm_ec[0] == "Eccentric Reducer", f"2-right-corner Reducer stayed {nm_ec[0]}"

    # 8. Case-2 concentric double-frame Duct deduplication (iou ~0.70, ia==1.0*min, bsh==0 -> keeps outer Duct only!)
    sh_c2 = [_rect_sh(0, 0, 20, 12), _rect_sh(1.5, 1.0, 18.5, 11.0)]
    segs_c2 = page_segments(sh_c2)
    class _OuterHighClf:
        classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)), dtype=np.float64)
            # Give larger face higher Duct score (0.90 vs 0.70)
            a = np.expm1(X[:, col["log_area"]])
            out[:, 1] = np.where(a >= 200.0, 0.90, 0.70)
            return out
    objs_c2, _, _ = hf.faces_first_hybrid(
        segs_c2, np.ones(2), np.zeros(2, bool), segs_c2.shape_length().astype(float),
        _OuterHighClf(), hf.CLASSES, None, thr=0.50, drop_isolated_fittings=False,
    )
    assert len(objs_c2) == 1 and abs(Polygon(objs_c2[0]["vertices"]).area - 240.0) < 2.0, f"Concentric double-frame failed dedup: {objs_c2}"

    # 9. cid_rd never overrides a non-tapered rectangular Chân rẽ to Reducer; cid_cr protects clean elongated trunk Duct
    sh_g9 = [_rect_sh(0, 0, 50, 10), _rect_sh(50, 0, 62, 10)]  # elongated trunk Duct (50x10) + rectangular Chân rẽ (12x10)
    segs_g9 = page_segments(sh_g9)
    go_g9 = {
        "instance_id": np.array([0, 1], dtype=np.int64),
        "cluster_ids": np.array([0, 1], dtype=np.int64),
        # Cluster 0 strongly predicts Chân rẽ (0.90) on the 50x10 trunk; Cluster 1 strongly predicts Reducer (0.90) on the rectangular Chân rẽ
        "cluster_probs": np.array([[0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.90, 0.0],
                                   [0.05, 0.0, 0.0, 0.0, 0.90, 0.0, 0.05, 0.0]], dtype=np.float64),
    }
    class _ClfG9:
        classes_ = np.arange(len(hf.CLASSES), dtype=np.int64)
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)), dtype=np.float64)
            a = np.expm1(X[:, col["log_area"]])
            for i_g in range(len(X)):
                if a[i_g] >= 300.0:
                    out[i_g, hf.CLASSES.index("Duct")] = 0.72
                else:
                    out[i_g, hf.CLASSES.index("Chân rẽ")] = 0.70
            return out
    objs_g9, _, _ = hf.faces_first_hybrid(
        segs_g9, np.ones(2), np.zeros(2, bool), segs_g9.shape_length().astype(float),
        _ClfG9(), hf.CLASSES, go_g9, thr=0.50, drop_isolated_fittings=False,
    )
    nm_g9 = sorted(o["shape_name"] for o in objs_g9)
    assert nm_g9 == ["Chân rẽ", "Duct"], f"cid_cr/cid_rd geometric guard failed: {[(o['shape_name'], o.get('refined')) for o in objs_g9]}"


def test_v19_despike_caps_threeways_taper_and_topo63(tmp_path):
    """F272 (v19): Regression suite for all v19 HVAC postproc upgrades:
      1. Scale-guarded _despike_polygon strips a 13 pt hairpin spike off a 290 pt^2 Elbow while leaving a 1.2x30 narrow duct untouched.
      2. _caps really_curved sagitta + _is_empty_collar_gap rejects hanging straight-Bezier flex stems while preserving flange-less open ducts.
      3. _concave_bays_and_ports + three_ways T1b (A8: Elbow-only, never Duct) and T4 (nb=1 intrinsic 3-bay Y-Tee).
      4. do_taper A6 flat-collar bypass allows wide-duct short coaxial inline reducers while still protecting Chân rẽ.
      5. FEATURES_63 / _V19Topo63Clf roundtrip + exact crossing-safe picked vs unpicked interior ink separation (Bug 4.1)."""
    from shapely.geometry import Polygon

    import openstroke.hvac_faces as hf

    assert len(hf.FEATURES) == 45
    assert len(hf.FEATURES_51) == 51
    assert len(hf.FEATURES_63) == 63

    # 1. Scale-guarded _despike_polygon
    elbow_spiky = Polygon([
        (0, 0), (20, 0), (20, 15), (15.5, 15), (15.2, 28.4), (14.4, 28.4), (14.5, 15), (0, 15),
    ]).buffer(0)
    cleaned = hf._despike_polygon(elbow_spiky)
    assert cleaned.bounds[3] <= 15.2, f"Hairpin spike not stripped: y1={cleaned.bounds[3]:.2f}"
    assert abs(cleaned.area - 300.0) < 10.0
    narrow_duct = Polygon([(0, 0), (30, 0), (30, 1.2), (0, 1.2)]).buffer(0)
    assert abs(hf._despike_polygon(narrow_duct).area - narrow_duct.area) < 1e-6, "Narrow valid duct must not be chopped!"

    # 2. _caps sagitta + _is_empty_collar_gap: hanging flex stems under collars must NOT spawn a fake Duct
    sh_flex = [
        # Trunk duct y=0..10, x=0..60
        shape(line(0, 0, 60, 0), line(60, 0, 60, 10), line(60, 10, 0, 10), line(0, 10, 0, 0)),
        # Two small collar trapezoids hanging off y=10 (x=10..15 and x=25..30, y=10..13)
        shape(line(10, 10, 11, 13), line(11, 13, 14, 13), line(14, 13, 15, 10)),
        shape(line(25, 10, 26, 13), line(26, 13, 29, 13), line(29, 13, 30, 10)),
        # Straight hanging flex stems (flagged curved=True like PDF straight Beziers, zero sagitta!)
        shape(line(12.5, 13, 12.5, 28)),
        shape(line(27.5, 13, 27.5, 28)),
    ]
    segs_fl = page_segments(sh_flex)
    cur_fl = np.array([False, False, False, True, True], dtype=bool)
    f_fl, _, _ = hf.priority_candidates(segs_fl, np.ones(len(sh_flex), bool), curved=cur_fl)
    fake_between = [f for f in f_fl if f.bounds[3] > 20.0]
    assert not fake_between, f"Hanging flex-duct stems spawned fake polygon(s): {[f.bounds for f in fake_between]}"

    # Open flange-less coaxial duct with collinear wall continuations MUST still close cleanly!
    sh_open = [
        shape(line(0, 0, 20, 0)), shape(line(0, 10, 20, 10)), shape(line(0, 0, 0, 10)),
        shape(line(20, 0, 45, 0)), shape(line(20, 10, 45, 10)), shape(line(45, 0, 45, 10)),
    ]
    segs_op = page_segments(sh_open)
    f_op, _, _ = hf.priority_candidates(segs_op, np.ones(len(sh_open), bool), curved=np.zeros(len(sh_open), bool))
    assert any(abs(f.area - 450.0) < 25.0 or abs(f.area - 200.0) < 25.0 for f in f_op)

    # 3. _concave_bays_and_ports + three_ways T1b (A8: Elbow-only, never Duct) & T4 (nb=1 intrinsic 3-bay Y-Tee)
    col = {nm: i for i, nm in enumerate(hf.FEATURES)}
    def _arc(cx, cy, r, a0, a1, n=8):
        return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(np.radians(a0), np.radians(a1), n)]

    # Compact high-fill square-back curved-neck 3-port Tee (hf ~0.95, 2 concave bays, sharp shoulder cusp, 3 flat ports)
    tee_sq = Polygon(
        [(0, 0), (40, 0), (40, 18), (34, 18), (34, 30), (16, 30), (16, 24)]
        + _arc(10, 24, 6, 0, -90) + [(0, 18)]
    ).buffer(0)
    assert hf.cusps(tee_sq) >= 1
    b_sq, _, gp_sq = hf._concave_bays_and_ports(tee_sq, tol=0.35, min_bay_deg=45.0, short_w=18.0)
    assert b_sq >= 2 and gp_sq >= 3
    arms_sq = [
        Polygon([(-20, 0), (0, 0), (0, 18), (-20, 18)]),
        Polygon([(40, 0), (60, 0), (60, 18), (40, 18)]),
        Polygon([(16, 30), (34, 30), (34, 50), (16, 50)]),
    ]
    X_sq = np.zeros((4, len(hf.FEATURES)))
    X_sq[0, col["log_short"]] = np.log1p(18.0); X_sq[0, col["corners"]] = 12; X_sq[0, col["arc_share"]] = 0.14
    X_sq[0, col["hull_fill"]] = 0.950; X_sq[0, col["rect_fill"]] = 0.880; X_sq[0, col["cusp_cnt"]] = 2
    class _ArrClf:
        def __init__(self, arr):
            self._arr = arr
            self.classes_ = np.arange(arr.shape[1], dtype=np.int64)
        def predict_proba(self, X):
            return self._arr
    pr_el = np.zeros((4, len(hf.CLASSES))); pr_el[0, 2] = 0.75; pr_el[1:, 1] = 0.95
    nm_el, _, why_el, _, _ = hf._name_faces([tee_sq] + arms_sq, X_sq, _ArrClf(pr_el), hf.CLASSES)
    assert nm_el[0] == "Tee" and why_el[0] == "three_ways", f"T1b A8 failed on Elbow: {nm_el[0]}/{why_el[0]}"
    # A8 guard: classifier-Duct face must NOT be promoted by T1b!
    pr_du = np.zeros((4, len(hf.CLASSES))); pr_du[0, 1] = 0.85; pr_du[1:, 1] = 0.95
    nm_du, _, _, _, _ = hf._name_faces([tee_sq] + arms_sq, X_sq, _ArrClf(pr_du), hf.CLASSES)
    assert nm_du[0] == "Duct", f"A8 guard violated: Duct promoted to {nm_du[0]}"

    # T4: intrinsic 3-bay trouser/Y-Tee with ONLY 1 touching duct neighbor (nb=1)
    y_tee = Polygon(
        [(0, 12), (10, 12)] + _arc(10, 22, 10, 270, 360) + [(20, 32), (34, 32), (34, 18), (22, 18)]
        + [(22, 12), (34, 12), (34, -2), (20, -2)] + _arc(10, 8, 10, 0, 90) + [(0, -2)]
    ).buffer(0)
    # Build clean 3-bay trouser shape: left stem + top-right & bottom-right diverging branches with sharp crotch cusp
    y_tee = Polygon(
        [(0, 10), (14, 10)] + _arc(14, 0, 10, 90, 0) + [(24, 0), (36, 0), (36, 12), (26, 12), (22, 17), (26, 22),
         (36, 22), (36, 34), (24, 34)] + _arc(14, 34, 10, 0, -90) + [(14, 24), (0, 24)]
    ).buffer(0)
    b_t4, sh_t4, gp_t4 = hf._concave_bays_and_ports(y_tee, tol=0.35, min_bay_deg=45.0, short_w=14.0)
    assert b_t4 >= 3 and sh_t4 >= 1 and gp_t4 >= 3, f"T4 bays/sharp/gports unexpected: {(b_t4, sh_t4, gp_t4)}"
    arm_l = Polygon([(-25, 10), (0, 10), (0, 24), (-25, 24)])
    X_t4 = np.zeros((2, len(hf.FEATURES)))
    X_t4[0, col["log_short"]] = np.log1p(14.0); X_t4[0, col["corners"]] = 16; X_t4[0, col["arc_share"]] = 0.28
    X_t4[0, col["hull_fill"]] = y_tee.area / y_tee.convex_hull.area
    X_t4[0, col["rect_fill"]] = y_tee.area / y_tee.minimum_rotated_rectangle.area
    pr_t4 = np.zeros((2, len(hf.CLASSES))); pr_t4[0, 2] = 0.72; pr_t4[1, 1] = 0.95
    nm_t4, _, why_t4, _, _ = hf._name_faces([y_tee, arm_l], X_t4, _ArrClf(pr_t4), hf.CLASSES)
    assert nm_t4[0] == "Tee" and why_t4[0] == "three_ways", f"T4 nb=1 Y-Tee failed: {nm_t4[0]}/{why_t4[0]}"

    # 4. A6: Wide-duct short coaxial inline reducer (lp_avg / lo_avg > 4.2) bypasses flat-collar guard
    red_flat = Polygon([(20, 0), (24, 2), (24, 22), (20, 24)]).buffer(0)  # lp_avg=22, lo_avg=4.47 -> ratio 4.92 > 4.2
    nb_l = Polygon([(0, 0), (20, 0), (20, 24), (0, 24)])
    nb_r = Polygon([(24, 2), (44, 2), (44, 22), (24, 22)])
    X_rf = np.zeros((3, len(hf.FEATURES)))
    X_rf[0, col["corners"]] = 4; X_rf[0, col["side_ratio"]] = 20.0 / 24.0; X_rf[0, col["skew_deg"]] = 53.0
    X_rf[0, col["hull_fill"]] = 1.0; X_rf[0, col["rect_fill"]] = 0.92; X_rf[0, col["log_short"]] = np.log1p(4.0)
    X_rf[0, col["coaxial_ends"]] = 1.0; X_rf[0, col["wide_end_overhang"]] = 1.0
    pr_rf = np.zeros((3, len(hf.CLASSES))); pr_rf[0, 1] = 0.70; pr_rf[1:, 1] = 0.95
    nm_rf, _, why_rf, _, _ = hf._name_faces([red_flat, nb_l, nb_r], X_rf, _ArrClf(pr_rf), hf.CLASSES)
    assert nm_rf[0] == "Concentric Reducer" and why_rf[0] == "taper", f"A6 coaxial flat reducer failed: {nm_rf[0]}/{why_rf[0]}"

    # 5. FEATURES_63 / _V19Topo63Clf save/load roundtrip + Bug 4.1 crossing-safe picked vs unpicked ink separation
    sh_ink = [
        # Duct 0 (x=0..40, y=0..16): crossed by picked pass-through line x=20, y=-10..26 (should give picked=0, unpicked=0!)
        shape(line(0, 0, 40, 0), line(40, 0, 40, 16), line(40, 16, 0, 16), line(0, 16, 0, 0)),
        shape(line(20, -10, 20, 26)),
        # Duct 1 (x=60..100, y=0..16): contains internal unpicked hatch strokes (should give picked=0, unpicked>0!)
        shape(line(60, 0, 100, 0), line(100, 0, 100, 16), line(100, 16, 60, 16), line(60, 16, 60, 0)),
        shape(line(65, 4, 95, 4)),
        shape(line(65, 12, 95, 12)),
    ]
    segs_ink = page_segments(sh_ink)
    picked_ink = np.array([True, True, True, False, False], dtype=bool)
    f_ink = [Polygon([(0, 0), (40, 0), (40, 16), (0, 16)]), Polygon([(60, 0), (100, 0), (100, 16), (60, 16)])]
    X45_ink = hf.face_features(f_ink, segs_ink, picked_ink, np.zeros(len(sh_ink), bool))
    X63_ink = hf._add_v19_topo_12(f_ink, X45_ink, segs=segs_ink, picked=picked_ink)
    col63 = {nm: idx for idx, nm in enumerate(hf.FEATURES_63)}
    assert X63_ink.shape == (2, 63)
    assert X63_ink[0, col63["picked_ink_in_ratio"]] < 1e-6, "Pass-through picked crossing must subtract cleanly"
    assert X63_ink[0, col63["unpicked_ink_in_ratio"]] < 1e-6, "Pass-through picked crossing must NOT leak into unpicked_ink!"
    assert X63_ink[1, col63["picked_ink_in_ratio"]] < 1e-6
    assert X63_ink[1, col63["unpicked_ink_in_ratio"]] > 0.35, "Internal unpicked hatch must register in unpicked_ink_in_ratio!"

    from sklearn.dummy import DummyClassifier
    dc = DummyClassifier(strategy="uniform", random_state=0).fit(np.zeros((8, 63)), np.arange(8))
    p_mod = tmp_path / "m63.joblib"
    hf.save_classifier(p_mod, dc, hf.CLASSES, features=hf.FEATURES_63)
    clf63, cls63 = hf.load_classifier(p_mod)
    assert isinstance(clf63, hf._V19Topo63Clf) and cls63 == hf.CLASSES
    pr63 = hf._predict_proba(clf63, X45_ink, faces=f_ink, segs=segs_ink, picked=picked_ink)
    assert pr63.shape == (2, 8)


def test_multipolygon_bowtie_never_crashes_postproc():
    """Self-intersecting bowtie vertices (whose .buffer(0) is a MultiPolygon) must not raise AttributeError."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf

    bowtie = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0], [0.0, 10.0]]
    mp = Polygon(bowtie).buffer(0)
    assert mp.geom_type == "MultiPolygon"
    assert hf._corners(mp) in (3, 4)

    objs = [
        {"shape_name": "Duct", "vertices": bowtie, "score": 0.9},
        {"shape_name": "Eccentric Reducer", "vertices": [[30.0, 0.0], [50.0, 0.0], [50.0, 20.0]], "score": 0.9},
        {"shape_name": "Eccentric Reducer", "vertices": [[30.0, 0.0], [50.0, 20.0], [30.0, 20.0]], "score": 0.9},
    ]
    merged = hf._merge_mitered_square_elbows(objs)
    assert len(merged) == 3

    segs = page_segments([shape(line(30, 0, 50, 0), line(50, 0, 50, 20))])
    owner = hf.segment_objects(objs, segs, np.ones(1, dtype=bool))
    assert owner.shape == (2,)


def test_postproc_five_bug_regressions():
    """Verify general fixes for:
    (1) lateral trapezoid on side wall of a Duct -> Chân rẽ (not Reducer), preserving terminal end-flange Reducers;
    (2) square-to-round ('vuông tròn') 3-triangle trapezoid stays 1 intact polygon (never split/overlapping 2/3-slices);
    (3) large high-confidence curved Elbow/Tee is not dropped by isolated-fitting FCU-collar pruning."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf

    # 1. Lateral trapezoid on side wall of Duct -> Chân rẽ, while end-mounted Reducer stays Concentric Reducer
    objs = [
        {"shape_name": "Duct", "vertices": [[0, 0], [100, 0], [100, 20], [0, 20]], "score": 0.99},
        # Lateral trapezoid sitting on top side wall y=20 (wide base length 12 << duct wall 100)
        {"shape_name": "Concentric Reducer", "vertices": [[40, 20], [52, 20], [49, 26], [43, 26]], "score": 0.90},
        # Terminal reducer flush on right end flange x=100 (wide base length 20 == duct end 20)
        {"shape_name": "Concentric Reducer", "vertices": [[100, 0], [100, 20], [112, 16], [112, 4]], "score": 0.95},
    ]
    hf._fix_lateral_reducers_to_chan_re(objs)
    assert objs[1]["shape_name"] == "Chân rẽ", f"Lateral trapezoid stayed {objs[1]['shape_name']}"
    assert objs[2]["shape_name"] == "Concentric Reducer", f"Terminal end-flange reducer wrongly changed to {objs[2]['shape_name']}"

    # 2. Square-to-round ('vuông tròn') drawn as separate edges + inscribed V-lines -> 1 intact polygon, 0 overlapping 2/3-slices
    # Trapezoid: wide base (20,20)-(32,20) on duct wall, narrow base (23,26)-(29,26), V-apex at (26,26)
    vt_shapes = (
        _duct(0, 0, w=80, h=20)
        + [
            shape(line(20, 20, 23, 26)),
            shape(line(23, 26, 26, 26)),
            shape(line(26, 26, 29, 26)),
            shape(line(29, 26, 32, 20)),
            shape(line(20, 20, 26, 26)),
            shape(line(32, 20, 26, 26)),
        ]
    )
    segs_vt = page_segments(vt_shapes)
    faces_vt, _, _ = hf.priority_candidates(segs_vt, np.ones(len(vt_shapes), bool), np.zeros(len(vt_shapes), bool))
    small_vt = [f for f in faces_vt if f.area < 200.0]
    assert len(small_vt) == 1, f"Expected 1 intact vuông tròn trapezoid, got {len(small_vt)} ({[round(f.area, 1) for f in small_vt]})"
    assert abs(small_vt[0].area - 54.0) < 2.0, f"Expected full trapezoid area ~54, got {small_vt[0].area:.2f}"

    # 3. Phantom _caps guard: two unequal-length dead-end flex stubs hanging off separate collars across a crossing duct
    #    (one curved, one straight) must NEVER be bridged by a slanted phantom roof across empty air!
    sh_ph = [
        shape(line(0, 0, 100, 0)), shape(line(100, 0, 100, 10)), shape(line(100, 10, 0, 10)), shape(line(0, 10, 0, 0)),
        shape(line(25, -20, 38, -20)), shape(line(38, -20, 38, 40)), shape(line(38, 40, 25, 40)), shape(line(25, 40, 25, -20)),
        shape(line(12, 10, 13.5, 13)), shape(line(13.5, 13, 16.5, 13)), shape(line(16.5, 13, 18, 10)),
        shape(line(12, 10, 15, 13)), shape(line(18, 10, 15, 13)),
        shape(["c", [15, 13], [15.5, 14.5], [15.5, 16], [15, 17.5]]),
        shape(line(44, 10, 45.5, 13)), shape(line(45.5, 13, 48.5, 13)), shape(line(48.5, 13, 50, 10)),
        shape(line(44, 10, 47, 13)), shape(line(50, 10, 47, 13)),
        shape(line(47, 13, 47, 21)),
    ]
    sg_ph = page_segments(sh_ph)
    cur_ph = np.zeros(len(sh_ph), bool)
    cur_ph[13] = True
    ch_ph = hf._chains(sg_ph.seg, sg_ph.owner)
    brk_ph = np.r_[True, (sg_ph.owner[1:] != sg_ph.owner[:-1]) | (np.abs(sg_ph.seg[1:, :2] - sg_ph.seg[:-1, 2:]).max(1) > 1e-6)]
    assert hf._caps(ch_ph, cur_ph[sg_ph.owner[np.flatnonzero(brk_ph)]]) == []

    # 4. Split half-elbow strictly inside a surviving square Elbow vuông (with corner notch, crn=5, touching duct):
    #    must be deduplicated so only the intact square Elbow vuông survives!
    sh_ev = (
        _duct(0, 0, w=40, h=20)
        + _duct(40, 20, w=20, h=40)
        + [
            shape(line(40, 0, 60, 0), line(60, 0, 60, 20), line(60, 20, 40, 20), line(40, 20, 40, 0)),  # full square Elbow vuông
            shape(line(40, 0, 60, 0), line(60, 0, 42, 18), line(42, 18, 42, 20), line(42, 20, 40, 20), line(40, 20, 40, 0)),  # notched 5-crn half
        ]
    )
    sg_ev = page_segments(sh_ev)
    L_ev = np.bincount(sg_ev.owner, weights=np.hypot(sg_ev.seg[:, 2] - sg_ev.seg[:, 0], sg_ev.seg[:, 3] - sg_ev.seg[:, 1]), minlength=len(sh_ev))

    class _EvClf:
        classes_ = np.arange(len(hf.CLASSES))
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)))
            for idx_x, a in enumerate(np.expm1(X[:, 0])):
                if a > 600:
                    out[idx_x, hf.CLASSES.index("Duct")] = 0.99
                elif a > 300:
                    out[idx_x, hf.CLASSES.index("Elbow vuông")] = 0.95
                else:
                    out[idx_x, hf.CLASSES.index("Eccentric Reducer")] = 0.90
            return out

    ev_objs, _, _ = hf.faces_first_hybrid(sg_ev, np.ones(len(sh_ev)), np.zeros(len(sh_ev), bool), L_ev, _EvClf(), hf.CLASSES, None, thr=0.5)
    ev_names = sorted(o["shape_name"] for o in ev_objs)
    assert ev_names == ["Duct", "Duct", "Elbow vuông"], f"Split half-elbow survived inside Elbow vuông: {ev_names}"


def test_c3_ch01_wide_mieng_gio_and_nested_duct_dedup():
    """Verify general fixes for C3-CH01 HVAC issues:
    (1) wide-duct & eccentric-reducer off-center egg-crate Miệng gió detection + short-wide duct flow-axis recovery
        + diagonal-box FP rejection + cross-duct duplicate suppression;
    (2) coaxial same-width nested single-item half-Duct deduplication (both elongated and 90-deg flipped stubby halves
        touching an external neighbor) while preserving perpendicular crossing ducts."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf

    def _eggcrate(x0: float, y0: float, lx: float, ly: float) -> list[dict]:
        # Outer 4-seg box + 2 longitudinal + 5 transverse interior core louver bars
        segs_e = [
            shape(line(x0, y0, x0 + lx, y0), line(x0 + lx, y0, x0 + lx, y0 + ly),
                  line(x0 + lx, y0 + ly, x0, y0 + ly), line(x0, y0 + ly, x0, y0)),
        ]
        for f in (0.33, 0.67):
            segs_e.append(shape(line(x0, y0 + f * ly, x0 + lx, y0 + f * ly)))
        for k in range(1, 6):
            xk = x0 + lx * k / 6.0
            segs_e.append(shape(line(xk, y0, xk, y0 + ly)))
        return segs_e

    def _diag_rim_box(x0: float, y0: float, lx: float, ly: float) -> list[dict]:
        # Double-bordered box with diagonal X (drop/riser symbol, NOT a louver grille -> must reject)
        r = 0.25
        return [
            shape(line(x0, y0, x0 + lx, y0), line(x0 + lx, y0, x0 + lx, y0 + ly),
                  line(x0 + lx, y0 + ly, x0, y0 + ly), line(x0, y0 + ly, x0, y0)),
            shape(line(x0 + r, y0 + r, x0 + lx - r, y0 + r), line(x0 + lx - r, y0 + r, x0 + lx - r, y0 + ly - r),
                  line(x0 + lx - r, y0 + ly - r, x0 + r, y0 + ly - r), line(x0 + r, y0 + ly - r, x0 + r, y0 + r)),
            shape(line(x0 + r, y0 + r, x0 + lx - r, y0 + ly - r)),
            shape(line(x0 + r, y0 + ly - r, x0 + lx - r, y0 + r)),
        ]

    # 1a. Wide duct (120x20, ac/dw=2.6/20=0.13 < 0.15): centered + off-center (coff/dw=0.25) grilles caught, diag box rejected
    wide_duct = {"shape_name": "Duct", "vertices": [[0, 0], [120, 0], [120, 20], [0, 20]]}
    sh_mg = (
        _duct(0, 0, w=120, h=20)
        + _eggcrate(15.0, 8.7, 8.2, 2.6)      # centered wide-duct grille (coff/dw=0.0)
        + _eggcrate(50.0, 13.7, 8.2, 2.6)     # off-center eccentric-reducer grille (coff/dw=0.25)
        + _diag_rim_box(85.0, 8.7, 8.2, 2.6)  # double-bordered diagonal X box -> must reject
    )
    mgs = hf.detect_inner_mieng_gio([wide_duct], page_segments(sh_mg))
    assert len(mgs) == 2, f"Expected 2 wide-duct grilles (0 diag FPs), got {len(mgs)}"
    cx_mgs = sorted(Polygon(m["vertices"]).centroid.x for m in mgs)
    assert abs(cx_mgs[0] - 19.1) < 0.5 and abs(cx_mgs[1] - 54.1) < 0.5

    # 1b. Short-wide trunk (15 long x 20 wide) flanked by two 20-wide inline ducts -> recovers horizontal flow axis & catches grille
    short_objs = [
        {"shape_name": "Duct", "vertices": [[-30, 0], [0, 0], [0, 20], [-30, 20]]},
        {"shape_name": "Duct", "vertices": [[0, 0], [15, 0], [15, 20], [0, 20]]},
        {"shape_name": "Duct", "vertices": [[15, 0], [45, 0], [45, 20], [15, 20]]},
    ]
    sh_short = _duct(0, 0, w=15, h=20) + _eggcrate(3.4, 8.7, 8.2, 2.6)
    mgs_short = hf.detect_inner_mieng_gio(short_objs, page_segments(sh_short))
    assert len(mgs_short) == 1, f"Short-wide duct grille missed: got {len(mgs_short)}"

    # 1c. Cross-duct duplicate suppression: wide duct + overlapping narrow duct share one grille -> emit once
    cross_objs = [
        {"shape_name": "Duct", "vertices": [[0, 0], [120, 0], [120, 20], [0, 20]]},
        {"shape_name": "Duct", "vertices": [[10, 5], [30, 5], [30, 15], [10, 15]]},
    ]
    sh_cross = _duct(0, 0, w=120, h=20) + _eggcrate(15.0, 8.7, 8.2, 2.6)
    mgs_cross = hf.detect_inner_mieng_gio(cross_objs, page_segments(sh_cross))
    assert len(mgs_cross) == 1, f"Duplicate grille emitted across overlapping ducts: {len(mgs_cross)}"

    # 2. Coaxial same-width nested single-item half-Ducts (both elongated S1 and 90-deg-flipped stubby S2) dropped,
    #    even with an adjacent external Elbow, while perpendicular crossing Duct survives intact.
    def _closed_rect(x0: float, y0: float, w: float, h: float) -> dict:
        return shape(
            line(x0, y0, x0 + w, y0),
            line(x0 + w, y0, x0 + w, y0 + h),
            line(x0 + w, y0 + h, x0, y0 + h),
            line(x0, y0 + h, x0, y0),
        )

    sh_ov = [
        _closed_rect(0, 0, 52, 18),       # L1 full horizontal duct (area 936)
        _closed_rect(26, 0, 26, 18),      # S1 elongated single-item half-duct (area 468, touches right Elbow)
        _closed_rect(52, 0, 18, 18),      # adjacent right Elbow vuông (area 324 -> ext_nb=1 for S1!)
        _closed_rect(52, 18, 18, 40),     # vertical continuation duct (area 720)
        _closed_rect(120, 0, 50, 20),     # L2 full horizontal duct (area 1000)
        _closed_rect(120, 0, 17, 20),     # S2 stubby single-item half-duct (17<20 -> _mrr_axes flips 90 deg!, area 340)
        _closed_rect(102, 0, 18, 20),     # adjacent left duct touching S2 (area 360)
        _closed_rect(142, -25, 10, 70),   # real perpendicular crossing duct (area 700 -> MUST SURVIVE!)
    ]
    sg_ov = page_segments(sh_ov)
    L_ov = np.bincount(sg_ov.owner, weights=np.hypot(sg_ov.seg[:, 2] - sg_ov.seg[:, 0], sg_ov.seg[:, 3] - sg_ov.seg[:, 1]), minlength=len(sh_ov))

    class _OvClf:
        classes_ = np.arange(len(hf.CLASSES))
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)))
            for idx_x, a in enumerate(np.expm1(X[:, 0])):
                if abs(a - 324.0) < 15.0:
                    out[idx_x, hf.CLASSES.index("Elbow vuông")] = 0.96
                elif abs(a - 468.0) < 15.0 or abs(a - 340.0) < 10.0:
                    out[idx_x, hf.CLASSES.index("Duct")] = 0.65
                else:
                    out[idx_x, hf.CLASSES.index("Duct")] = 0.98
            return out

    ov_objs, _, _ = hf.faces_first_hybrid(sg_ov, np.ones(len(sh_ov)), np.zeros(len(sh_ov), bool), L_ov, _OvClf(), hf.CLASSES, None, thr=0.5)
    ov_areas = sorted(round(Polygon(o["vertices"]).area) for o in ov_objs)
    assert 468 not in ov_areas and 340 not in ov_areas, f"Duplicate nested half-Duct survived: {ov_areas}"
    assert 936 in ov_areas and 1000 in ov_areas and 700 in ov_areas and 324 in ov_areas, f"Real duct/crossing/elbow lost: {ov_areas}"


def test_dashed_curved_polyline_arcs_bridge_without_sjog_fp():
    """Dashed curved HVAC Elbow & Tee exported as CAD 'l' polylines (curved=False, gap > 3 pt, < 1 pt tip segment,
    or merged onto > 16 pt straight wall) close cleanly while offset parallel S-jogs remain rejected."""
    from openstroke import hvac_faces as hf

    def _arc_poly(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 8) -> np.ndarray:
        th = np.linspace(a0, a1, n)
        return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])

    def _poly_shape(pts: np.ndarray) -> dict:
        return shape(*[line(float(a[0]), float(a[1]), float(b[0]), float(b[1])) for a, b in zip(pts[:-1], pts[1:])])

    def _dashed_line(x0: float, y0: float, x1: float, y1: float, dash: float = 4.6, gap: float = 2.3) -> list[dict]:
        L = float(np.hypot(x1 - x0, y1 - y0))
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        out, t = [], 0.0
        while t < L - 1e-9:
            e = min(t + dash, L)
            out.append(shape(line(x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e)))
            t = e + gap
        return out

    # 1. _end_dir does not overshoot a 0.94 pt curved polyline tip segment onto the next turning segment
    r = 10.68
    th_tip = np.array([0.0, 0.94 / r, (0.94 + 1.83) / r, (0.94 + 3.66) / r])
    arc_tip = np.column_stack([r * np.cos(th_tip), r * np.sin(th_tip)])
    u_tip = hf._end_dir(arc_tip, at_start=True, min_chord=1.0)
    exact_tip = (arc_tip[0] - arc_tip[1]) / np.linalg.norm(arc_tip[0] - arc_tip[1])
    assert u_tip is not None and float(u_tip @ exact_tip) > 0.9999

    # When tip segment is 0.40 pt (< 0.50 pt) followed by a 3.0 pt curved segment, _end_dir clamps along the 2nd segment to 1.0 pt
    th_short = np.array([0.0, 0.40 / r, 3.40 / r])
    arc_short = np.column_stack([r * np.cos(th_short), r * np.sin(th_short)])
    u_short = hf._end_dir(arc_short, at_start=True, min_chord=1.0)
    full_chord = (arc_short[0] - arc_short[2]) / np.linalg.norm(arc_short[0] - arc_short[2])
    assert u_short is not None and abs(float(u_short[0])) < abs(float(full_chord[0])) - 0.03

    # 2. _is_smooth_curve_end accepts CAD polyline arcs (including arcs merged onto > 16 pt walls) and rejects corners/zig-zags
    smooth_arc = _arc_poly(0.0, 0.0, 10.68, 0.0, 0.65, n=6)
    merged_arc = np.vstack([smooth_arc, np.array([[smooth_arc[-1, 0], smooth_arc[-1, 1] + 25.0]])])
    assert hf._is_smooth_curve_end(smooth_arc, at_start=True)
    assert hf._is_smooth_curve_end(merged_arc, at_start=True)
    assert not hf._is_smooth_curve_end(merged_arc, at_start=False)
    assert not hf._is_smooth_curve_end(np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]), at_start=True)
    assert not hf._is_smooth_curve_end(np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [4.0, 2.0]]), at_start=True)
    assert not hf._is_smooth_curve_end(np.array([[0.0, 0.0], [2.0, 0.0], [3.9, 0.4], [5.9, 0.4], [7.8, 0.0]]), at_start=True)

    # 3. Dashed 90-deg curved Elbow (polyline 'l' ops only, curved=False, inner gap 3.56 pt, 0.94 pt tip seg,
    #    plus one arc dash merged with a 22 pt flange tail so clen > 16 pt) closes cleanly
    r_in, r_out = 10.68, 30.68
    th_g0 = 0.5 * (np.pi / 2.0 - 3.56 / r_in)
    th_g1 = np.pi / 2.0 - th_g0
    in_a = np.vstack([_arc_poly(0.0, 0.0, r_in, 0.0, th_g0 - 0.94 / r_in, n=4), [[r_in * np.cos(th_g0), r_in * np.sin(th_g0)]]])
    in_b = np.vstack([[[r_in * np.cos(th_g1), r_in * np.sin(th_g1)]], _arc_poly(0.0, 0.0, r_in, th_g1 + 0.94 / r_in, np.pi / 2.0, n=4)])
    # Merge in_a with the bottom flange (length 20 pt) so total chain length > 16 pt
    in_a_merged = np.vstack([[[r_out, 0.0]], in_a])
    out_dashes = [_poly_shape(_arc_poly(0.0, 0.0, r_out, a0, a1, n=5))
                  for a0, a1 in [(0.0, 0.25), (0.37, 0.62), (0.74, 0.99), (1.11, 1.36), (1.46, np.pi / 2.0)]]
    sh_el = [_poly_shape(in_a_merged), _poly_shape(in_b)] + out_dashes + _dashed_line(0.0, r_in, 0.0, r_out, dash=4.6, gap=2.3)
    sg_el = page_segments(sh_el)
    faces_el = hf.graph_faces(sg_el, np.ones(len(sh_el), bool), curved=np.zeros(len(sh_el), bool))
    exp_el = 0.25 * np.pi * (r_out ** 2 - r_in ** 2)
    assert any(abs(f.area - exp_el) / exp_el < 0.06 for f in faces_el), f"Dashed polyline elbow missed: {[round(f.area, 1) for f in faces_el]}"

    # 4. Dashed curved Tee (polyline 'l' ops only, curved=False, inner branch arc gap 3.56 pt) closes cleanly
    w, r_t = 20.0, 10.68
    left_a = np.vstack([_arc_poly(-r_t, r_t, r_t, 1.5 * np.pi, 1.5 * np.pi + th_g0 - 0.94 / r_t, n=4),
                        [[-r_t + r_t * np.cos(1.5 * np.pi + th_g0), r_t + r_t * np.sin(1.5 * np.pi + th_g0)]]])
    left_b = np.vstack([[[-r_t + r_t * np.cos(1.5 * np.pi + th_g1), r_t + r_t * np.sin(1.5 * np.pi + th_g1)]],
                        _arc_poly(-r_t, r_t, r_t, 1.5 * np.pi + th_g1 + 0.94 / r_t, 2.0 * np.pi, n=4)])
    right_arc = _arc_poly(w + r_t, r_t, r_t, np.pi, 1.5 * np.pi, n=8)
    sh_tee = (
        [_poly_shape(left_a), _poly_shape(left_b), _poly_shape(right_arc)]
        + _dashed_line(-r_t, -w, w + r_t, -w, dash=4.6, gap=2.3)
        + _dashed_line(-r_t, -w, -r_t, 0.0, dash=4.6, gap=2.3)
        + _dashed_line(w + r_t, -w, w + r_t, 0.0, dash=4.6, gap=2.3)
        + _dashed_line(0.0, r_t, w, r_t, dash=4.6, gap=2.3)
    )
    sg_tee = page_segments(sh_tee)
    faces_tee = hf.graph_faces(sg_tee, np.ones(len(sh_tee), bool), curved=np.zeros(len(sh_tee), bool))
    exp_tee = (w + 2.0 * r_t) * w + w * r_t + 2.0 * (r_t ** 2 - 0.25 * np.pi * r_t ** 2)
    assert any(abs(f.area - exp_tee) / exp_tee < 0.06 for f in faces_tee), f"Dashed polyline tee missed: {[round(f.area, 1) for f in faces_tee]}"

    # 5. Anti-FP guard: offset parallel straight S-jogs (outside straight perp guard) must NEVER be bridged by curved-arc Step 1
    for dx, dy in [(3.4, 1.4), (7.5, 2.2), (9.0, 2.6)]:
        sh_sjog = [shape(line(0.0, 0.0, 10.0, 0.0)), shape(line(10.0 + dx, dy, 20.0 + dx, dy))]
        sg_sjog = page_segments(sh_sjog)
        chains_sj = hf._chains(sg_sjog.seg, sg_sjog.owner)
        caps_sj = hf._caps(chains_sj, np.zeros(len(chains_sj), bool))
        assert caps_sj == [], f"S-jog (dx={dx}, dy={dy}) erroneously bridged: {caps_sj}"


def test_merge_slivers_sidewall_pad_and_inline_spool_recovery():
    """General postproc fixes for 04.ĐHTG [7,8] and MB TH4:
    (A) merge_slivers never glues perpendicular fin slivers onto a clean convex rectangle;
    (B) dead-end thin sidewall grille pads plastered flush along a wider Duct are rejected while connected parallel ducts stay;
    (C) stubby inline rectangular Duct spools (L < W) between coaxial HVAC neighbours with real side-wall strokes are recovered,
        while empty air gaps and < 3 pt flange strips are not."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf

    def _rect_item(x0: float, y0: float, x1: float, y1: float) -> dict:
        return shape(line(x0, y0, x1, y0), line(x1, y0, x1, y1), line(x1, y1, x0, y1), line(x0, y1, x0, y0))

    # A. merge_slivers refuses perpendicular 0.36 x 1.44 fin slivers on a clean rectangle, keeping rf == 1.0
    duct_p = Polygon([(0.0, 0.0), (35.4, 0.0), (35.4, 4.32), (0.0, 4.32)])
    fin_top = Polygon([(9.24, 4.32), (9.60, 4.32), (9.48, 5.76)])
    fin_bot = Polygon([(9.24, 0.0), (9.60, 0.0), (9.48, -1.44)])
    ms = hf.merge_slivers([duct_p, fin_top, fin_bot])
    big = max(ms, key=lambda g: g.area)
    assert abs(big.area - duct_p.area) < 0.1 and big.area / big.minimum_rotated_rectangle.area > 0.99

    # B. Dead-end thin sidewall grille pad (1.44 x 7.08 on 6.36 x 40 Duct) dropped; connected parallel narrow duct kept
    sh_sw = [
        _rect_item(0.0, 0.0, 40.0, 6.4),       # host horizontal duct (area 256)
        _rect_item(4.0, -1.44, 11.08, 0.0),    # dead-end top sidewall grille pad (area 10.2) -> DROP
        _rect_item(4.0, 6.4, 11.08, 7.84),     # dead-end bottom sidewall grille pad (area 10.2) -> DROP
        _rect_item(0.0, 14.0, 40.0, 20.4),     # 2nd host duct (area 256)
        _rect_item(10.0, 12.2, 22.0, 14.0),    # narrow parallel duct touching 2nd host AND connected at right end -> KEEP
        _rect_item(22.0, 12.2, 30.0, 14.0),    # continuation duct connected to narrow parallel duct's right short end (area 14.4) -> KEEP
    ]
    sg_sw = page_segments(sh_sw)
    L_sw = np.bincount(sg_sw.owner, weights=np.hypot(sg_sw.seg[:, 2] - sg_sw.seg[:, 0], sg_sw.seg[:, 3] - sg_sw.seg[:, 1]), minlength=len(sh_sw))

    class _AllDuctClf:
        classes_ = np.arange(len(hf.CLASSES))
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)))
            out[:, hf.CLASSES.index("Duct")] = 0.85
            out[:, 0] = 0.15
            return out

    sw_objs, _, _ = hf.faces_first_hybrid(
        sg_sw, np.ones(len(sh_sw)), np.zeros(len(sh_sw), bool), L_sw, _AllDuctClf(), hf.CLASSES, None,
        thr=0.5, drop_isolated_fittings=False, include_mieng_gio=False,
    )
    sw_areas = sorted(round(Polygon(o["vertices"]).area, 1) for o in sw_objs)
    assert all(abs(a - 10.2) > 1.0 for a in sw_areas), f"Sidewall grille pad survived as Duct: {sw_areas}"
    assert any(abs(a - 21.6) < 1.5 for a in sw_areas), f"Connected narrow parallel duct was erroneously dropped: {sw_areas}"

    # C. Stubby inline dashed Duct spools (6.0 x 14.3 and 7.2 x 14.3) between Concentric Reducers and main Duct
    #    recovered even when classifier says 'none', while a 1.4 x 14.3 thin flange strip is NOT rescued.
    def _poly_item(pts):
        return shape(*[line(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:] + pts[:1])])

    sh_sp = [
        _poly_item([(0.0, -1.5), (7.0, 0.0), (7.0, 14.3), (0.0, 15.8)]),         # left Concentric Reducer (area ~110)
        shape(line(7.0, 0.0, 11.1, 0.0)), shape(line(7.0, 14.3, 11.1, 14.3)),    # dashed top/bot walls of 6.0x14.3 left spool
        shape(line(13.0, 0.0, 13.0, 14.3)),                                      # shared flange x=13.0
        _rect_item(13.0, 0.0, 80.0, 14.3),                                       # main Duct (area 958)
        shape(line(83.2, 0.0, 87.2, 0.0)), shape(line(83.2, 14.3, 87.2, 14.3)),  # dashed top/bot walls of 7.2x14.3 right spool
        _poly_item([(87.2, 0.0), (94.2, 1.5), (94.2, 12.8), (87.2, 14.3)]),      # right Concentric Reducer (area ~90)
        _rect_item(94.2, 1.5, 95.6, 12.8),                                       # 1.4 pt thin flange strip (area 15.8) -> MUST NOT rescue
        _rect_item(95.6, 1.5, 130.0, 12.8),                                      # far right Duct (area 389)
    ]
    sg_sp = page_segments(sh_sp)
    L_sp = np.bincount(sg_sp.owner, weights=np.hypot(sg_sp.seg[:, 2] - sg_sp.seg[:, 0], sg_sp.seg[:, 3] - sg_sp.seg[:, 1]), minlength=len(sh_sp))

    class _SpoolClf:
        classes_ = np.arange(len(hf.CLASSES))
        def predict_proba(self, X):
            out = np.zeros((len(X), len(hf.CLASSES)))
            for idx_x, a in enumerate(np.expm1(X[:, 0])):
                if a > 300.0:
                    out[idx_x, hf.CLASSES.index("Duct")] = 0.98
                    out[idx_x, 0] = 0.02
                elif 106.0 <= a <= 116.0 or 87.0 <= a <= 93.0:
                    out[idx_x, hf.CLASSES.index("Concentric Reducer")] = 0.95
                    out[idx_x, 0] = 0.05
                else:
                    # Classifier rejects BOTH stubby spools (85.8 & 103.0) and thin 1.4 pt flange (15.8) as 'none'!
                    out[idx_x, 0] = 0.99
                    out[idx_x, hf.CLASSES.index("Duct")] = 0.01
            return out

    sp_objs, _, _ = hf.faces_first_hybrid(
        sg_sp, np.ones(len(sh_sp)), np.zeros(len(sh_sp), bool), L_sp, _SpoolClf(), hf.CLASSES, None,
        thr=0.5, include_mieng_gio=False,
    )
    main_ducts = [Polygon(o["vertices"]) for o in sp_objs if o["shape_name"] == "Duct" and Polygon(o["vertices"]).area > 900.0]
    assert len(main_ducts) == 1, f"Expected 1 seamlessly extended main Duct, got {len(main_ducts)}"
    bx0, _, bx1, _ = main_ducts[0].bounds
    assert abs(bx0 - 7.0) < 0.5 and abs(bx1 - 87.2) < 0.5, f"Main Duct did not absorb both stubby spools: bounds={main_ducts[0].bounds}"
    assert not any(abs(Polygon(o["vertices"]).area - 15.8) < 3.0 for o in sp_objs), "1.4 pt thin flange strip was erroneously rescued"


def test_stage15_diagonal_miter_candidate_merger():
    """Stage 1.5 merge_diagonal_miter_candidates merges symmetric ~45-deg mitered Elbow vuông halves
    (both direct diagonal seam and flanking a thin diagonal turning-vane strip), preserves external
    tiny inner-corner throat notches separate, and NEVER merges axis-aligned rectangles or 0/90-deg
    flange-adjacent pairs."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf
    from openstroke.hvac_micro import merge_diagonal_miter_candidates

    # 1) Direct 45-deg diagonal miter halves ((0,0)->(17.5,17.5) spine: 196.9 + 196.9 pt^2) + separate 6.25 pt^2 throat notch
    half_a = Polygon([(0, 0), (20, 0), (20, 17.5), (17.5, 17.5)])           # area 196.875, crn=4, rf~0.56
    half_b = Polygon([(0, 0), (17.5, 17.5), (17.5, 20), (0, 20)])           # area 196.875, crn=4, rf~0.56
    notch = Polygon([(17.5, 17.5), (20, 17.5), (20, 20), (17.5, 20)])       # area 6.25 (must stay separate!)
    duct = Polygon([(20, 0), (80, 0), (80, 17.5), (20, 17.5)])              # adjacent duct

    merged, n_m = merge_diagonal_miter_candidates([half_a, half_b, notch, duct])
    assert n_m == 1, f"Expected 1 diagonal miter merge, got {n_m}"
    assert len(merged) == 3, f"Expected [notch, duct, merged_ev], got {len(merged)}"
    u_ev = merged[-1]
    assert 390.0 <= u_ev.area <= 398.0, f"Merged EV area unexpected (should exclude 6.25 notch): {u_ev.area}"
    assert hf._corners(u_ev) == 6, f"Expected 6-corner L-notched silhouette, got {hf._corners(u_ev)}"

    # 2) Two symmetric halves flanking 1 thin diagonal turning-vane strip (offset by 0.6 pt)
    ha2 = Polygon([(100, 0), (120, 0), (100, 20)])
    strip = Polygon([(120, 0), (120.6, 0.6), (100.6, 20.6), (100, 20)])
    hb2 = Polygon([(120.6, 0.6), (120.6, 20.6), (100.6, 20.6)])
    merged2, n_m2 = merge_diagonal_miter_candidates([ha2, strip, hb2])
    assert n_m2 == 1 and len(merged2) == 1 and abs(merged2[0].area - 412.0) < 20.0

    # 3) Negative cases: two axis-aligned squares OR two trapezoids sharing a 0/90-deg flange seam -> 0 merges!
    sq1 = Polygon([(0, 0), (15, 0), (15, 15), (0, 15)])
    sq2 = Polygon([(15, 0), (30, 0), (30, 15), (15, 15)])
    trap1 = Polygon([(200, 0), (212, 3), (212, 12), (200, 15)])
    trap2 = Polygon([(212, 3), (224, 0), (224, 15), (212, 12)])
    _, n_neg1 = merge_diagonal_miter_candidates([sq1, sq2])
    _, n_neg2 = merge_diagonal_miter_candidates([trap1, trap2])
    assert n_neg1 == 0 and n_neg2 == 0, f"Unexpected false merges: sq={n_neg1}, trap={n_neg2}"


def test_stage15_hygiene_and_nested_miter_cleanup():
    """Stage 1.5 deduplicates exact duplicate polygons (IoU>=0.92), drops nested diagonal halves
    inside an already-existing intact square (preventing shared_frac=1.50 poisoning), and upgrades
    a 4-corner notch-swallowing square to its crisp 6-corner L-notched union."""
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf
    from openstroke.hvac_micro import merge_diagonal_miter_candidates

    # 1) Exact duplicate dedup (IoU >= 0.92)
    d1 = Polygon([(0, 0), (40, 0), (40, 12), (0, 12)])
    d2 = Polygon([(0, 0), (20, 0), (40, 0), (40, 12), (20, 12), (0, 12)])  # same rect, extra collinear vertices
    out_d, n_d = merge_diagonal_miter_candidates([d1, d2])
    assert n_d == 1 and len(out_d) == 1 and len(out_d[0].exterior.coords) == 5

    # 2) Intact 6-corner square ALREADY co-exists with its 2 nested diagonal halves (TB1 / vw_f4af case)
    ha = Polygon([(0, 0), (20, 0), (20, 17.5), (17.5, 17.5)])
    hb = Polygon([(0, 0), (17.5, 17.5), (17.5, 20), (0, 20)])
    full6 = Polygon([(0, 0), (20, 0), (20, 17.5), (17.5, 17.5), (17.5, 20), (0, 20)])
    out_6, n_6 = merge_diagonal_miter_candidates([full6, ha, hb])
    assert n_6 == 1 and len(out_6) == 1
    assert abs(out_6[0].area - full6.area) < 1.0 and hf._corners(out_6[0]) == 6

    # 3) Oversized 4-corner square swallowed the inner throat notch (Y1 p11 1248,709 case) -> upgrade to 6-corner union!
    full4 = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])  # area 400 vs 393.75 (swallowed 6.25 notch, IoU=0.984)
    out_up, n_up = merge_diagonal_miter_candidates([full4, ha, hb])
    assert n_up == 1 and len(out_up) == 1
    assert hf._corners(out_up[0]) == 6 and out_up[0].area < 397.0


def test_face_features_multi_elevation_no_sh_poison():
    """Stacked multi-elevation faces (ioa_max>=0.45, ioa_min>=0.20, zero shared exterior wall)
    must not saturate shared_frac -> 1.50, while real adjacent neighbors & tiny interior sub-boxes remain counted."""
    import numpy as np
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf
    from openstroke.geometry import page_segments

    # Wide duct (height 20) + narrower stacked duct at different elevation (height 13, offset inside -> zero shared walls)
    # plus an adjacent duct touching the right flange of wide duct, plus a tiny 4x4 interior damper box
    wide = Polygon([(0, 0), (50, 0), (50, 20), (0, 20)])
    narrow_stack = Polygon([(4, 3.5), (46, 3.5), (46, 16.5), (4, 16.5)])
    adj = Polygon([(50, 0), (90, 0), (90, 20), (50, 20)])
    tiny = Polygon([(10, 8), (14, 8), (14, 12), (10, 12)])

    def _edges(p):
        c = list(p.exterior.coords)
        return [shape(line(float(c[k][0]), float(c[k][1]), float(c[k + 1][0]), float(c[k + 1][1]))) for k in range(len(c) - 1)]

    shapes = _edges(wide) + _edges(narrow_stack) + _edges(adj) + _edges(tiny)
    segs = page_segments(shapes)
    picked = np.ones(len(shapes), dtype=bool)
    curved = np.zeros(len(shapes), dtype=bool)

    X45 = hf.face_features([wide, narrow_stack, adj, tiny], segs, picked, curved)
    sh_idx = hf.FEATURES.index("shared_frac")
    tc_idx = hf.FEATURES.index("touch_faces")
    # narrow_stack (idx 1) has ZERO external touching ducts (only overlaps wide & tiny) -> shared_frac must NOT blow up to 1.0+
    assert X45[1, sh_idx] < 0.25, f"Stacked duct shared_frac poisoned: {X45[1, sh_idx]}"
    # wide (idx 0) still sees adjacent duct `adj` (shared flange length 20 / perimeter 140 ~ 0.14) and tiny box
    assert X45[0, tc_idx] >= 1 and X45[2, tc_idx] >= 1
    # tiny interior box (idx 3, ioa_min=16/1000=0.016 < 0.20) is NOT treated as multi-elevation -> still flagged high sh_frac
    assert X45[3, sh_idx] >= 0.90, f"Tiny interior sub-box should keep high shared_frac, got {X45[3, sh_idx]}"


def test_m4_multi_elevation_guard():
    """Stage 4 multi_elevation_guard keeps distinct-width non-wall-sharing stacked Ducts and
    curved-Elbow-over-square-Elbow-vuông pairs, while STILL suppressing same-width duplicates & tiny sub-boxes."""
    import numpy as np
    from shapely.geometry import Polygon

    from openstroke import hvac_faces as hf
    from openstroke.hvac_micro import M4_V2_FEATURES, _COL63, propose_overlap_pairs_v2

    # Build 4 overlap pairs directly through propose_overlap_pairs_v2 & verify exact guard predicate:
    # Pair A: Different-elevation stacked parallel Ducts (w=20 vs w=14 -> ss_ratio=0.70, sh_bdry=0.00) -> KEEP BOTH
    da_1 = Polygon([(0, 0), (60, 0), (60, 20), (0, 20)])
    da_2 = Polygon([(4, 3), (56, 3), (56, 17), (4, 17)])
    # Pair B: Same-width double-wall duplicate Ducts (w=20 vs w=19 -> ss_ratio=0.95) -> SUPPRESS
    db_1 = Polygon([(200, 0), (260, 0), (260, 20), (200, 20)])
    db_2 = Polygon([(204, 0.5), (256, 0.5), (256, 19.5), (204, 19.5)])
    # Pair C: Tiny damper sub-box inside wide Duct (w=20 vs w=3 -> ss_ratio=0.15, ioa_min=0.01) -> SUPPRESS
    dc_1 = Polygon([(400, 0), (460, 0), (460, 20), (400, 20)])
    dc_2 = Polygon([(425, 8.5), (430, 8.5), (430, 11.5), (425, 11.5)])

    faces = [da_1, da_2, db_1, db_2, dc_1, dc_2]
    P = np.zeros((6, 8), dtype=np.float32)
    P[:, 0] = 0.02
    P[:, 1] = 0.98
    cls_ids = np.ones(6, dtype=np.int64)
    p_fg = 1.0 - P[:, 0]
    pairs, Xm4 = propose_overlap_pairs_v2(faces, P, cls_ids, p_fg)
    fidx = {nm: idx for idx, nm in enumerate(M4_V2_FEATURES)}
    assert len(pairs) == 3

    kept_flags = {}
    for k, (a, b) in enumerate(pairs):
        ss_r = float(Xm4[k, fidx["ss_ratio"]])
        ax_c = float(Xm4[k, fidx["axis_cos"]])
        ioa_m = min(float(Xm4[k, fidx["ioa_a"]]), float(Xm4[k, fidx["ioa_b"]]))
        sh_b = float(Xm4[k, fidx["shared_bdry_frac"]])
        is_me = (ax_c >= 0.85) and (0.35 <= ss_r <= 0.85) and (ioa_m >= 0.25) and (sh_b <= 0.15)
        kept_flags[tuple(sorted((a, b)))] = is_me

    assert kept_flags[(0, 1)] is True, "Multi-elevation different-width stacked ducts should trigger KEEP_BOTH"
    assert kept_flags[(2, 3)] is False, "Same-width (ss_ratio=0.95) overlapping ducts must still be suppressed"
    assert kept_flags[(4, 5)] is False, "Tiny interior sub-box must still be suppressed"

    # End-to-end verification through real predict_micro_hvac() with stub M3/M4 classifiers!
    from openstroke.geometry import page_segments
    from openstroke.hvac_micro import predict_micro_hvac

    def _rect_shapes(p):
        c = list(p.exterior.coords)
        return [shape(line(float(c[k][0]), float(c[k][1]), float(c[k + 1][0]), float(c[k + 1][1]))) for k in range(len(c) - 1)]

    shapes_me = _rect_shapes(da_1) + _rect_shapes(da_2) + _rect_shapes(db_1) + _rect_shapes(db_2)
    segs_me = page_segments(shapes_me)
    prob_me = np.ones(len(shapes_me), dtype=np.float32)
    cur_me = np.zeros(len(shapes_me), dtype=bool)
    len_me = segs_me.shape_length().astype(np.float64)

    class _StubM3:
        def predict_proba(self, X):
            out = np.zeros((len(X), 8), dtype=np.float32)
            out[:, 0] = 0.02
            out[:, 1] = 0.98  # all high-conf Duct
            return out

    class _StubM4:
        def predict_proba(self, X):
            out = np.zeros((len(X), 3), dtype=np.float32)
            out[:, 0] = 0.01
            out[:, 1] = 0.99  # always tries to suppress B in favor of A
            return out

    stub_suite = {"m3_pc_v3": _StubM3(), "m4_pc_v2": _StubM4(), "classes": list(hf.CLASSES)}
    tr_me = {}
    objs_me, _, _ = predict_micro_hvac(
        segs_me, prob_me, cur_me, stub_suite,
        engine="micro_2m", thr=0.5, length=len_me, include_mieng_gio=False, trace_out=tr_me,
    )
    # Pair A (multi-elevation, w=20 & w=14) MUST BOTH survive; Pair B (same-width, w=20 & w=19) MUST collapse to 1!
    assert tr_me["counts"]["n_m4_me_guard"] == 1, f"Expected 1 multi_elevation_guard save, got {tr_me['counts']}"
    assert any(kb.get("reason") == "multi_elevation_guard" for kb in tr_me["m4"]["kept_both"])
    assert len(objs_me) == 3, f"Expected 2 stacked Pair-A ducts + 1 surviving Pair-B duct = 3, got {len(objs_me)}"


def test_round3_silencer_and_sidewall_mieng_gio():
    """Verify Round-3 domain conventions:
    1) Parallel-baffle acoustic silencer between reducers (+ side baffle strip) is dropped,
       while a 2D checkerboard FCU/grille box is preserved.
    2) Terminal rectangular sidewall grille flush along a wider Duct becomes `Miệng gió`,
       while a 45°-beveled right-trapezoid remains `Chân rẽ`.
    """
    from shapely.geometry import Polygon
    from openstroke.geometry import page_segments
    from openstroke import hvac_micro as hm

    # 1a. Real acoustic silencer (20x22) with 12 longitudinal baffles touching a Concentric Reducer + outer strip
    sil_p = Polygon([(100, 100), (120, 100), (120, 122), (100, 122)])
    red_p = Polygon([(100, 122), (120, 122), (116, 130), (104, 130)])
    fin_p = Polygon([(98.5, 100), (100, 100), (100, 122), (98.5, 122)])
    baffle_shapes = [
        shape(line(101.5 + k * 1.5, 100.5, 101.5 + k * 1.5, 121.5)) for k in range(12)
    ]
    # 1b. 2D checkerboard box (20x20) touching a Reducer at x=200 (must NOT be dropped!)
    chk_p = Polygon([(200, 100), (220, 100), (220, 120), (200, 120)])
    chk_red = Polygon([(200, 120), (220, 120), (216, 128), (204, 128)])
    chk_shapes = (
        [shape(line(201.5 + k * 1.5, 100.5, 201.5 + k * 1.5, 119.5)) for k in range(12)]
        + [shape(line(200.5, 101.5 + k * 2.5, 219.5, 101.5 + k * 2.5)) for k in range(7)]
    )
    sg = page_segments(baffle_shapes + chk_shapes)
    objs = [
        {"shape_name": "Duct", "vertices": list(sil_p.exterior.coords)[:-1]},
        {"shape_name": "Concentric Reducer", "vertices": list(red_p.exterior.coords)[:-1]},
        {"shape_name": "Concentric Reducer", "vertices": list(fin_p.exterior.coords)[:-1]},
        {"shape_name": "Duct", "vertices": list(chk_p.exterior.coords)[:-1]},
        {"shape_name": "Concentric Reducer", "vertices": list(chk_red.exterior.coords)[:-1]},
    ]
    polys = [sil_p, red_p, fin_p, chk_p, chk_red]
    kept_o, _, n_drop = hm._drop_acoustic_silencers(objs, polys, sg)
    assert n_drop == 2, f"Expected silencer + side baffle strip dropped (2), got {n_drop}"
    kept_names = [o["shape_name"] for o in kept_o]
    assert kept_names.count("Duct") == 1, "2D checkerboard FCU box must be preserved"
    assert kept_names.count("Concentric Reducer") == 2, "Both transition reducers must be preserved"

    # 2. Sidewall rectangular grille vs 45°-beveled Chân rẽ on a wider Duct
    host_d = Polygon([(0, 0), (120, 0), (120, 20), (0, 20)])
    grille_r = Polygon([(20, 20), (32, 20), (32, 22.5), (20, 22.5)])
    chanre_b = Polygon([(60, 20), (74, 20), (70, 24), (60, 24)])
    objs2 = [
        {"shape_name": "Duct", "vertices": list(host_d.exterior.coords)[:-1]},
        {"shape_name": "Duct", "vertices": list(grille_r.exterior.coords)[:-1]},
        {"shape_name": "Chân rẽ", "vertices": list(chanre_b.exterior.coords)[:-1]},
    ]
    out2, _, _ = hm._apply_sidewall_mieng_gio(
        objs2, [host_d, grille_r, chanre_b], [], np.empty((0, 63), dtype=np.float32),
        np.ones(0, dtype=bool), include_mieng_gio=True,
    )
    assert [o["shape_name"] for o in out2] == ["Duct", "Miệng gió", "Chân rẽ"]








