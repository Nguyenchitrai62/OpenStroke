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


def test_f346_stroke_networks_splits_solid_apartments_and_cross_main_while_preserving_dashed_pipes():
    """F346:
    1) Two solid L-shaped apartment branches facing each other across an 18pt wall must NOT merge;
    2) Two opposite-side branches tapping a 7pt-wide corridor main must NOT jump across the main;
    3) Periodic dashed pipes (incl. a 2-dash 45-deg zigzag leg of the same pen) MUST unify via pen calibration;
    4) A periodic dashed main crossed by a perpendicular branch inside a 31.8pt dash gap MUST stay 1 item."""
    from openstroke.obj_groups import stroke_networks

    segs, owner, cls_list = [], [], []
    sid = 0

    def add(x0, y0, x1, y1, c):
        nonlocal sid
        segs.append([x0, y0, x1, y1])
        owner.append(sid)
        cls_list.append(c)
        sid += 1

    # 1) Corridor main (cls=1): 2 parallel vertical walls 7 pt apart at x=0 and x=7, y=0..200
    m0 = sid
    add(0.0, 0.0, 0.0, 200.0, 1)
    add(7.0, 0.0, 7.0, 200.0, 1)
    add(0.0, 0.0, 7.0, 0.0, 1)
    add(0.0, 200.0, 7.0, 200.0, 1)

    # Apt 1 (top-left, cls=2): taps main at (0, 40), runs left to x=-30, turns down to y=60
    a1 = sid
    add(-30.0, 40.0, 0.0, 40.0, 2)
    add(-30.0, 40.0, -30.0, 60.0, 2)
    # Apt 2 (mid-left, cls=2): collinear vertical stub 18 pt below Apt 1 (y=78..100), runs right to main (0, 100)
    a2 = sid
    add(-30.0, 78.0, -30.0, 100.0, 2)
    add(-30.0, 100.0, 0.0, 100.0, 2)
    # Apt 3 (mid-right, cls=2): collinear opposite-side tap from main right wall (7, 100) -> (40, 100)
    a3 = sid
    add(7.0, 100.0, 40.0, 100.0, 2)
    add(40.0, 100.0, 40.0, 125.0, 2)

    # 2) Periodic dashed pipe (cls=2, different width -> its own pen, like PLUMBING doc000249):
    #    4 horizontal dashes (L=14, gap=16) + 2-dash 45-deg zigzag leg (L=14, gap=16)
    d0 = sid
    for k in range(4):
        x = 200.0 + k * 30.0
        add(x, 0.0, x + 14.0, 0.0, 2)
    inv = 1.0 / np.sqrt(2.0)
    px, py = 200.0 + 3 * 30.0 + 14.0, 0.0
    for k in range(2):
        add(px, py, px + 14.0 * inv, py + 14.0 * inv, 2)
        px += 30.0 * inv
        py += 30.0 * inv
    d1 = sid

    # 3) Periodic dashed main (cls=1, L=35, gap=31.8 like GRP-B7/tcb_q9) crossed by a branch (cls=2) inside gap #1
    dm0 = sid
    for k in range(4):
        x = 200.0 + k * 66.8
        add(x, 300.0, x + 35.0, 300.0, 1)
    dm1 = sid
    add(250.0, 260.0, 250.0, 340.0, 2)  # crossing branch inside (235..266.8) gap

    n = sid
    w = np.full(n, 0.6, np.float32)
    w[d0:d1] = 1.2
    attrs = {
        "stroke_rgb": np.zeros((n, 3), np.float32),
        "fill_rgb": np.zeros((n, 3), np.float32),
        "width": w,
        "type_code": np.zeros(n, np.int64),
    }
    inst = stroke_networks(np.asarray(segs, float), np.asarray(owner, np.int64), np.asarray(cls_list, np.int64), attrs=attrs)
    assert len({int(inst[a1]), int(inst[a2]), int(inst[a3])}) == 3, (
        f"Apartments across 18pt wall or 7pt corridor main must stay 3 separate items, got {[inst[a1], inst[a2], inst[a3]]}"
    )
    assert inst[a1] == inst[a1 + 1] and inst[a2] == inst[a2 + 1] and inst[a3] == inst[a3 + 1]
    assert len(set(inst[d0:d1].tolist())) == 1, "Periodic dashed pipe + 2-dash 45-deg zigzag leg must unify into 1 item"
    assert len(set(inst[dm0:dm1].tolist())) == 1, "Periodic dashed main crossed by perpendicular branch must stay 1 item"
    assert len(set(inst[m0:m0 + 4].tolist())) == 1


def test_group_objects_from_edges_attaches_raw_cluster_cls_without_filtering_edges():
    """F346: Raw model viewer decodes multi-class line objects directly from learned same_obj edges + cluster_cls."""
    prob, pairs, logit, length = _toy()
    cls_prob = np.array([
        [0.05, 0.90, 0.05],  # 0..2: main
        [0.10, 0.85, 0.05],
        [0.15, 0.80, 0.05],
        [0.20, 0.05, 0.75],  # 3..4: branch
        [0.10, 0.05, 0.85],
        [0.90, 0.05, 0.05],  # 5: bg
    ], dtype=np.float32)
    g = group_objects_from_edges(prob, (pairs, logit), length, thr=0.5, cls_prob=cls_prob, edge_logits=True)
    assert g is not None and g["source"] == "obj_v61"
    inst = g["instance_id"]
    assert inst[0] == inst[1] == inst[2] != inst[3] == inst[4] and inst[5] == -1
    assert g["cluster_cls"][inst[0]] == 1 and g["cluster_cls"][inst[3]] == 2


def test_stroke_networks_zero_length_dash_dots_join_parent_pipe():
    """Zero-length CAD dash-dot / dash-dot-dot points (L=0) must attach to their parent same-pen pipe,
    NOT become isolated singletons, while an off-line dot of a different pen stays separate."""
    from openstroke.obj_groups import stroke_networks

    segs, owner = [], []
    sid = 0
    # Horizontal dash-dot-dot pipe along y=0: 4 dashes (L=14, gap=8) + 2 zero-length dots inside each gap + 1 trailing dot
    for k in range(4):
        x = k * 22.0
        segs.append([x, 0.0, x + 14.0, 0.0])
        owner.append(sid)
        sid += 1
        if k < 3:
            for dx in (16.5, 19.5):
                segs.append([x + dx, 0.0, x + dx, 0.0])
                owner.append(sid)
                sid += 1
    # Trailing dot 2.5 pt after last dash
    segs.append([3 * 22.0 + 16.5, 0.0, 3 * 22.0 + 16.5, 0.0])
    owner.append(sid)
    sid += 1
    pipe_end = sid

    # Unrelated zero-length dot of a DIFFERENT color sitting on y=0 must NOT merge into the pipe
    diff_pen_dot = sid
    segs.append([16.5, 0.0, 16.5, 0.0])
    owner.append(sid)
    sid += 1

    # Unrelated same-pen dot 30 pt away off-line must NOT merge into the pipe
    far_dot = sid
    segs.append([30.0, 30.0, 30.0, 30.0])
    owner.append(sid)
    sid += 1

    n = sid
    rgb = np.zeros((n, 3), np.float32)
    rgb[diff_pen_dot] = [1.0, 0.0, 0.0]
    attrs = {
        "stroke_rgb": rgb,
        "fill_rgb": np.zeros((n, 3), np.float32),
        "width": np.full(n, 0.8, np.float32),
        "type_code": np.zeros(n, np.int64),
    }
    inst = stroke_networks(np.asarray(segs, float), np.asarray(owner, np.int64), np.ones(n, np.int64), attrs=attrs)
    assert len(set(inst[:pipe_end].tolist())) == 1 and inst[0] >= 0, f"All dashes + interior/trailing dots must unify, got {inst[:pipe_end]}"
    assert inst[diff_pen_dot] != inst[0], "Different-pen dot must not merge into pipe"
    assert inst[far_dot] != inst[0], "Far off-line dot must not merge into pipe"


def test_stroke_networks_inline_text_dash_dot_and_capsule_dashes():
    """PLUMBING v7 fixes:
    1) Short-dash + tiny-dot (1.2..1.6pt, 5.64pt gaps) + periodic 17pt inline-text gaps unify into 1 pipe,
       while an identical parallel pipe 4.5pt away stays strictly separate;
    2) Rounded-cap filled dashes (tc=2, nseg=12, h=0.12) alternating with same-width stroked dashes (tc=0, w=0.12)
       and touching an uncollapsed filled polygon unify cleanly;
    3) same_cls_direct_touch=True unifies touching diameter reducers (w=1.14 <-> w=0.72) within one lineK system
       while default same_cls_direct_touch=False keeps different widths separate."""
    from openstroke.obj_groups import stroke_networks

    # Part 1: Two parallel dash-dot-dot pipes with 17pt inline text gaps (bs251_p5 pattern)
    segs, owner = [], []
    sid = 0

    def add_line(x0, y0, x1, y1):
        nonlocal sid
        segs.append([x0, y0, x1, y1])
        owner.append(sid)
        sid += 1

    pipes = []
    for y_p in (0.0, 4.5):
        s0 = sid
        x = 0.0
        for _blk in range(4):
            # 8.5pt dash + 5.64 gap + 1.5pt dot + 5.64 gap + 1.5pt dot + 5.64 gap + 8.5pt dash + 8.5 gap + 1.7pt dot
            for L, g in ((8.5, 5.64), (1.5, 5.64), (1.5, 5.64), (8.5, 8.5), (1.7, 17.0)):
                add_line(x, y_p, x + L, y_p)
                x += L + g
        pipes.append((s0, sid))
    n1 = sid
    attrs1 = {
        "stroke_rgb": np.zeros((n1, 3), np.float32),
        "fill_rgb": np.zeros((n1, 3), np.float32),
        "width": np.full(n1, 0.96, np.float32),
        "type_code": np.zeros(n1, np.int64),
    }
    inst1 = stroke_networks(np.asarray(segs, float), np.asarray(owner, np.int64), np.ones(n1, np.int64), attrs=attrs1)
    assert len(set(inst1[pipes[0][0]:pipes[0][1]].tolist())) == 1, f"Pipe 0 fragmented: {set(inst1[pipes[0][0]:pipes[0][1]].tolist())}"
    assert len(set(inst1[pipes[1][0]:pipes[1][1]].tolist())) == 1, f"Pipe 1 fragmented: {set(inst1[pipes[1][0]:pipes[1][1]].tolist())}"
    assert inst1[pipes[0][0]] != inst1[pipes[1][0]], "Parallel pipes 4.5pt apart must stay separate"

    # Part 2: Rounded-cap filled dashes (tc=2, 12 segs, h=0.12) alternating with tc=0 w=0.12 stroke dashes (svf_p26)
    segs2, owner2, tc2, w2 = [], [], [], []
    sid2 = 0

    def add_capsule(x0, x1, y, h=0.12):
        nonlocal sid2
        # 12-segment rounded-cap thin horizontal capsule
        pts = [
            (x0, y - h / 2), (x1, y - h / 2),
            (x1 + 0.03, y - h / 3), (x1 + 0.05, y - h / 6), (x1 + 0.06, y),
            (x1 + 0.05, y + h / 6), (x1 + 0.03, y + h / 3),
            (x1, y + h / 2), (x0, y + h / 2),
            (x0 - 0.03, y + h / 3), (x0 - 0.06, y), (x0 - 0.03, y - h / 3),
        ]
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            segs2.append([a[0], a[1], b[0], b[1]])
            owner2.append(sid2)
        tc2.append(2)
        w2.append(0.0)
        sid2 += 1

    add_capsule(0.0, 19.0, 0.0)
    add_capsule(24.0, 43.0, 0.0)
    segs2.append([48.0, 0.0, 65.0, 0.0])
    owner2.append(sid2)
    tc2.append(0)
    w2.append(0.12)
    sid2 += 1
    add_capsule(70.0, 89.0, 0.0)
    attrs2 = {
        "stroke_rgb": np.zeros((sid2, 3), np.float32),
        "fill_rgb": np.zeros((sid2, 3), np.float32),
        "width": np.asarray(w2, np.float32),
        "type_code": np.asarray(tc2, np.int64),
    }
    inst2 = stroke_networks(np.asarray(segs2, float), np.asarray(owner2, np.int64), np.ones(sid2, np.int64), attrs=attrs2)
    assert len(set(inst2.tolist())) == 1 and inst2[0] >= 0, f"Alternating capsule+stroke dashes must unify, got {inst2}"

    # Part 3: Touching diameter reducer (w=1.14 <-> w=0.72) + separate parallel pipe 3.5pt away
    segs3 = np.array([
        [0.0, 0.0, 50.0, 0.0],    # DN110 pipe (w=1.14)
        [50.0, 0.0, 100.0, 0.0],  # DN75 continuation touching at (50, 0) (w=0.72)
        [0.0, 3.5, 100.0, 3.5],   # parallel pipe 3.5pt away (w=0.72)
    ], float)
    attrs3 = {
        "stroke_rgb": np.zeros((3, 3), np.float32),
        "fill_rgb": np.zeros((3, 3), np.float32),
        "width": np.array([1.14, 0.72, 0.72], np.float32),
        "type_code": np.zeros(3, np.int64),
    }
    inst3_def = stroke_networks(segs3, np.arange(3), np.ones(3, np.int64), attrs=attrs3, same_cls_direct_touch=False)
    inst3_sdt = stroke_networks(segs3, np.arange(3), np.ones(3, np.int64), attrs=attrs3, same_cls_direct_touch=True)
    assert inst3_def[0] != inst3_def[1], "Default mode keeps different stroke widths separate"
    assert inst3_sdt[0] == inst3_sdt[1] and inst3_sdt[0] != inst3_sdt[2], (
        f"same_cls_direct_touch must join touching reducer but keep parallel pipe 3.5pt away separate, got {inst3_sdt}"
    )

    # Part 4: ISO long-dash triple-dot (51pt dashes + 51pt gap containing three 0.6pt filled 10-gon dots ● ● ●)
    # Must unify all dashes + round dots into 1 group, while an EMPTY 51pt collinear gap stays strictly separate!
    segs4, owner4, tc4, w4 = [], [], [], []
    sid4 = 0

    def add_dot(cx, cy, r=0.3, n_gon=10):
        nonlocal sid4
        ang = np.linspace(0.0, 2.0 * np.pi, n_gon, endpoint=False)
        pts = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])
        for k in range(n_gon):
            a, b = pts[k], pts[(k + 1) % n_gon]
            segs4.append([float(a[0]), float(a[1]), float(b[0]), float(b[1])])
            owner4.append(sid4)
        tc4.append(2)
        w4.append(0.0)
        sid4 += 1

    # Dotted pipe at y=0
    p4_a0 = sid4
    for blk in range(3):
        x = blk * 102.0
        segs4.append([x, 0.0, x + 51.0, 0.0])
        owner4.append(sid4); tc4.append(0); w4.append(0.72); sid4 += 1
        if blk < 2:
            for dx in (63.75, 76.5, 89.25):
                add_dot(x + dx, 0.0)
    p4_a1 = sid4
    # Empty 51pt gap between two 51pt solid pipes at y=30 (NO dots inside gap -> must NOT bridge!)
    e_a = sid4
    segs4.append([0.0, 30.0, 51.0, 30.0]); owner4.append(sid4); tc4.append(0); w4.append(0.72); sid4 += 1
    e_b = sid4
    segs4.append([102.0, 30.0, 153.0, 30.0]); owner4.append(sid4); tc4.append(0); w4.append(0.72); sid4 += 1
    attrs4 = {
        "stroke_rgb": np.zeros((sid4, 3), np.float32),
        "fill_rgb": np.zeros((sid4, 3), np.float32),
        "width": np.asarray(w4, np.float32),
        "type_code": np.asarray(tc4, np.int64),
    }
    inst4 = stroke_networks(np.asarray(segs4, float), np.asarray(owner4, np.int64), np.ones(sid4, np.int64), attrs=attrs4)
    assert len(set(inst4[p4_a0:p4_a1].tolist())) == 1 and inst4[p4_a0] >= 0, (
        f"ISO 51pt dash-triple-round-dot must unify into 1 group, got {inst4[p4_a0:p4_a1]}"
    )
    assert inst4[e_a] != inst4[e_b], "Empty 51pt gap without dots must stay separate"
