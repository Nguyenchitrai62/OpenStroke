"""F324: OpenStroke61 / 62 class-agnostic objects -> ``group_objects`` for HVAC post-processing (openstroke/obj_groups.py)."""
from __future__ import annotations

import numpy as np

from openstroke.obj_groups import N_OBJ8, group_objects_from_edges


def _toy():
    # 6 strokes: 0-1-2 one object (strong same_obj links), 3-4 another, 5 below threshold
    prob = np.array([0.95, 0.90, 0.85, 0.80, 0.90, 0.10])
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    logit = np.array([6.0, 6.0, -6.0, 6.0, 6.0])
    length = np.full(6, 10.0)
    return prob, pairs, logit, length


def test_format_and_flat_class_vote():
    prob, pairs, logit, length = _toy()
    g = group_objects_from_edges(prob, (pairs, logit), length, thr=0.5)
    assert g is not None and g["source"] == "obj_v61"
    inst, ids, cp = g["instance_id"], g["cluster_ids"], g["cluster_probs"]
    assert inst.shape == (6,) and cp.shape == (len(ids), N_OBJ8)
    assert inst[5] == -1                          # below threshold: no object
    assert inst[0] == inst[1] == inst[2] != inst[3] == inst[4]
    assert set(inst[inst >= 0].tolist()) <= set(ids.tolist())
    np.testing.assert_allclose(cp.sum(1), 1.0)
    fg = cp[:, 1:]
    np.testing.assert_allclose(fg, fg[:, :1].repeat(N_OBJ8 - 1, axis=1))   # no class preference
    k = int(np.flatnonzero(ids == inst[0])[0])
    np.testing.assert_allclose(cp[k, 0], 1.0 - np.mean(prob[[0, 1, 2]]), atol=1e-6)


def test_probability_edges_match_logit_edges():
    prob, pairs, logit, length = _toy()
    a = group_objects_from_edges(prob, (pairs, logit), length, thr=0.5)
    b = group_objects_from_edges(prob, (pairs, 1.0 / (1.0 + np.exp(-logit))), length, thr=0.5, edge_logits=False)
    np.testing.assert_array_equal(a["instance_id"], b["instance_id"])
    np.testing.assert_allclose(a["cluster_probs"], b["cluster_probs"])


def test_nothing_to_group():
    prob, pairs, logit, length = _toy()
    assert group_objects_from_edges(prob, None, length) is None
    assert group_objects_from_edges(prob, (np.zeros((0, 2), int), np.zeros(0)), length) is None
    assert group_objects_from_edges(np.zeros(6), (pairs, logit), length, thr=0.5) is None


def _attrs(n, pen):
    rgb = np.zeros((n, 3))
    w = np.where(np.asarray(pen) == 0, 1.14, 0.25)
    return {"stroke_rgb": rgb, "width": w, "type_code": np.zeros(n, np.int64)}


def test_promote_dash_chains_lifts_collinear_micro_dash_wall_only():
    from openstroke.geometry import PageSegments
    from openstroke.obj_groups import promote_dash_chains

    # shape 0: confident elbow leg ending at x=0; shapes 1..40: 0.36 pt dashes along y=0 (pitch 0.54);
    # shapes 41..80: a parallel BACKGROUND dash line at y=5 of the same pen that is not linked to any confident stroke;
    # shapes 81..90: a short 10-dash chain touching the elbow (below min_chain)
    segs, prob, L, pen = [], [], [], []
    segs.append([-20.0, 0.0, 0.0, 0.0]); prob.append(0.99); L.append(20.0); pen.append(0)
    for k in range(40):
        x = 0.18 + 0.54 * k
        segs.append([x, 0.0, x + 0.36, 0.0]); prob.append(0.01); L.append(0.36); pen.append(0)
    for k in range(40):
        x = 0.18 + 0.54 * k
        segs.append([x, 5.0, x + 0.36, 5.0]); prob.append(0.01); L.append(0.36); pen.append(0)
    for k in range(10):
        y = -0.18 - 0.54 * k
        segs.append([-20.0, y, -20.0, y - 0.36]); prob.append(0.01); L.append(0.36); pen.append(0)
    n = len(segs)
    ps = PageSegments(seg=np.asarray(segs), owner=np.arange(n), shape_offsets=np.arange(n + 1))
    pairs = [[0, 1]] + [[k, k + 1] for k in range(1, 40)] + [[k, k + 1] for k in range(41, 80)] + [[0, 81]] + [[k, k + 1] for k in range(81, 90)]
    logit = np.full(len(pairs), 3.0)
    prob, L = np.asarray(prob), np.asarray(L)
    out, up = promote_dash_chains(prob, (np.asarray(pairs), logit), ps, L, _attrs(n, pen), thr=0.5, min_chain=30)
    assert up[1:41].all()                 # the 40-dash wall tied to the elbow
    assert not up[41:81].any()            # unanchored background dash line
    assert not up[81:].any()              # chain shorter than min_chain
    assert not up[0]
    np.testing.assert_allclose(out[up], 0.5)
    up_p = promote_dash_chains(prob, (np.asarray(pairs), 1 / (1 + np.exp(-logit))), ps, L, _attrs(n, pen), thr=0.5,
                               min_chain=30, edge_logits=False)[1]
    np.testing.assert_array_equal(up, up_p)


def test_color_groups_neighbours_differ():
    from openstroke.geometry import PageSegments
    from openstroke.obj_groups import color_groups

    # 4 vertical bars 5 pt apart (each touches the next within 10 pt), one bar far away; groups = one bar each
    segs = [[x, 0.0, x, 100.0] for x in (0.0, 5.0, 10.0, 15.0)] + [[500.0, 0.0, 500.0, 100.0]]
    n = len(segs)
    ps = PageSegments(seg=np.asarray(segs), owner=np.arange(n), shape_offsets=np.arange(n + 1))
    inst = np.arange(n)
    col = color_groups(inst, ps, n_colors=10, radius=10.0)
    assert col.shape == (n,)
    for a in range(4):
        for b in range(a + 1, 4):
            if abs(a - b) <= 2:  # within 10 pt
                assert col[a] != col[b]
    assert color_groups(np.full(3, -1), ps) .shape == (0,)


def test_stroke_networks_joins_tees_and_dashes_not_crossings():
    from openstroke.obj_groups import stroke_networks
    # main: 3 dashes along y=0 (gap 2 pt); branch tee from (5,0) up; a separate pipe crossing the main at x=15 without a joint
    segs = np.array([
        [0, 0, 10, 0], [12, 0, 22, 0], [24, 0, 34, 0],      # 0, 1, 2: dashed main
        [5, 0, 5, 20],                                        # 3: tee branch
        [15, -10, 15, 10],                                    # 4: crossing pipe (body crosses body, no end on the main)
        [100, 100, 120, 100],                                 # 5: far away
    ], float)
    owner = np.arange(len(segs))
    keep = np.ones(len(segs), bool)
    inst = stroke_networks(segs, owner, keep)
    assert inst[0] == inst[1] == inst[2] == inst[3]
    assert inst[4] != inst[0] and inst[5] != inst[0] and inst[4] != inst[5]
    keep[3] = False
    assert stroke_networks(segs, owner, keep)[3] == -1


def test_stroke_networks_splits_classes_and_visual_pens():
    from openstroke.obj_groups import stroke_networks

    # 0-1: red 0.8pt cls=1 T-junction (same class & pen -> 1 group)
    # 2:   red 0.8pt cls=2 touching shape 0 at (20, 0) (different class -> separate group!)
    # 3:   blue 0.8pt cls=1 touching shape 0 at (40, 0) (different RGB -> separate group!)
    # 4:   red 2.4pt cls=1 touching shape 0 at (60, 0) (different width -> separate group!)
    segs = np.array([
        [0, 0, 80, 0],
        [10, 0, 10, 30],
        [20, 0, 20, 30],
        [40, 0, 40, 30],
        [60, 0, 60, 30],
    ], float)
    owner = np.arange(5)
    keep = np.ones(5, bool)
    cls = np.array([1, 1, 2, 1, 1], np.int64)
    attrs = {
        "stroke_rgb": np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0]], np.float32),
        "fill_rgb": np.zeros((5, 3), np.float32),
        "width": np.array([0.8, 0.8, 0.8, 0.8, 2.4], np.float32),
        "type_code": np.zeros(5, np.int64),
    }
    inst = stroke_networks(segs, owner, cls, attrs=attrs)
    assert inst[0] == inst[1] >= 0
    assert len({int(inst[0]), int(inst[2]), int(inst[3]), int(inst[4])}) == 4


def test_stroke_networks_dashed_bends_tees_long_gaps_and_solid_split():
    from openstroke.obj_groups import stroke_networks

    segs, owner = [], []
    sid = 0

    def add_seg(x0, y0, x1, y1):
        nonlocal sid
        segs.append([x0, y0, x1, y1])
        owner.append(sid)
        sid += 1

    # Group A (Test-2 style apartment dashed branch network):
    # horizontal dashed trunk y=0 (x=0..70, dash=4, gap=3) + 90-deg corner down at x=71.5 + tee branch down at x=29.5 (gap below)
    a_start = sid
    for k in range(10):
        x = k * 7.0
        add_seg(x, 0.0, x + 4.0, 0.0)
    for k in range(6):
        y = 2.0 + k * 7.0
        add_seg(71.5, y, 71.5, y + 4.0)
    for k in range(5):
        y = 2.5 + k * 7.0
        add_seg(29.5, y, 29.5, y + 4.0)
    a_end = sid

    # Group B: parallel dashed pipe 8 pt above Group A (must stay SEPARATE!)
    b_start = sid
    for k in range(10):
        x = k * 7.0
        add_seg(x, -8.0, x + 4.0, -8.0)
    b_end = sid

    # Group C: long unbroken solid pipe touching Group A at x=0, y=0 (same RGB & width, different dash pattern -> SEPARATE!)
    c_id = sid
    add_seg(-90.0, 0.0, 0.0, 0.0)

    # Group D: long-dash run (L=35, gap=31.8 like lan_tcb_q9) at y=200
    d_start = sid
    for k in range(4):
        x = k * 66.8
        add_seg(x, 200.0, x + 35.0, 200.0)
    d_end = sid

    # Group E: dash-dot-dot network with a 45-degree elbow (like doc000267) at y=350
    e_start = sid
    x = 0.0
    for L in (12.0, 1.5, 1.5, 12.0, 1.5, 1.5, 12.0):
        add_seg(x, 350.0, x + L, 350.0)
        x += L + 2.0
    # 45-deg elbow starting 1.5 pt from end of horizontal leg
    px, py = x - 0.5, 350.0
    inv = 1.0 / np.sqrt(2.0)
    for L in (10.0, 1.5, 1.5, 10.0):
        add_seg(px, py, px + L * inv, py + L * inv)
        px += (L + 2.0) * inv
        py += (L + 2.0) * inv
    e_end = sid

    n = sid
    attrs = {
        "stroke_rgb": np.zeros((n, 3), np.float32),
        "fill_rgb": np.zeros((n, 3), np.float32),
        "width": np.full(n, 0.8, np.float32),
        "type_code": np.zeros(n, np.int64),
    }
    inst = stroke_networks(np.asarray(segs, float), np.asarray(owner), np.ones(n, np.int64), attrs=attrs)
    assert len(set(inst[a_start:a_end].tolist())) == 1, "Connected dashed trunk + corner + tee must form 1 group"
    assert len(set(inst[b_start:b_end].tolist())) == 1
    assert inst[a_start] != inst[b_start], "Parallel dashed pipe 8 pt away must stay separate"
    assert inst[c_id] != inst[a_start], "Long unbroken solid pipe must stay separate from dense periodic dashed pipe"
    assert len(set(inst[d_start:d_end].tolist())) == 1, "35pt/31.8pt long-dash run must unify into 1 group"
    assert len(set(inst[e_start:e_end].tolist())) == 1, "Dash-dot-dot run + 45-deg elbow must unify into 1 group"


def test_stroke_networks_filled_right_triangle_dashes():
    from openstroke.obj_groups import stroke_networks

    # Paired overlapping filled right triangles forming 10.5 x 1.0 pt rectangular dashes (exactly like lan_cciii_p009)
    # with 9.5 pt gap along y=0 + 90-deg corner going down at x=100
    segs, owner = [], []
    sid = 0
    for k in range(5):
        x = k * 20.0
        for pts in (
            [(x, 0.0), (x + 10.5, 0.0), (x, 1.0)],
            [(x + 10.5, 1.0), (x, 1.0), (x + 10.5, 0.0)],
        ):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                segs.append([pts[a][0], pts[a][1], pts[b][0], pts[b][1]])
                owner.append(sid)
            sid += 1
    for k in range(4):
        y = 5.0 + k * 20.0
        for pts in (
            [(100.0, y), (100.0, y + 10.5), (101.0, y)],
            [(101.0, y + 10.5), (101.0, y), (100.0, y + 10.5)],
        ):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                segs.append([pts[a][0], pts[a][1], pts[b][0], pts[b][1]])
                owner.append(sid)
            sid += 1
    n = sid
    attrs = {
        "stroke_rgb": np.zeros((n, 3), np.float32),
        "fill_rgb": np.tile(np.array([1.0, 0.0, 0.0], np.float32), (n, 1)),
        "width": np.zeros(n, np.float32),
        "type_code": np.ones(n, np.int64),
    }
    inst = stroke_networks(np.asarray(segs, float), np.asarray(owner), np.ones(n, np.int64), attrs=attrs)
    assert len(set(inst.tolist())) == 1 and inst[0] >= 0


def test_network_groups_returns_cluster_cls_and_separates_classes():
    from openstroke.geometry import PageSegments
    from openstroke.obj_groups import network_groups

    segs = np.array([
        [0, 0, 50, 0],     # 0: main (cls 1)
        [50, 0, 100, 0],   # 1: main (cls 1)
        [25, 0, 25, 40],   # 2: branch (cls 2) teeing off main
        [25, 40, 60, 40],  # 3: branch (cls 2) corner
        [0, 200, 50, 200], # 4: below threshold
    ], float)
    ps = PageSegments(seg=segs, owner=np.arange(5), shape_offsets=np.arange(6))
    prob = np.array([0.95, 0.92, 0.90, 0.88, 0.10], np.float32)
    cls_prob = np.array([
        [0.05, 0.90, 0.05],
        [0.08, 0.87, 0.05],
        [0.10, 0.05, 0.85],
        [0.12, 0.04, 0.84],
        [0.90, 0.05, 0.05],
    ], np.float32)
    attrs = {
        "stroke_rgb": np.zeros((5, 3), np.float32),
        "fill_rgb": np.zeros((5, 3), np.float32),
        "width": np.full(5, 0.8, np.float32),
        "type_code": np.zeros(5, np.int64),
    }
    g = network_groups(prob, ps, cls_prob=cls_prob, attrs=attrs)
    assert g is not None and g["source"] == "network"
    inst = g["instance_id"]
    assert inst[0] == inst[1] >= 0 and inst[2] == inst[3] >= 0 and inst[0] != inst[2] and inst[4] == -1
    assert g["cluster_cls"][inst[0]] == 1 and g["cluster_cls"][inst[2]] == 2
    assert len(g["cluster_ids"]) == 2
