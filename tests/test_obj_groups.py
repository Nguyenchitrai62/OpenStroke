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
