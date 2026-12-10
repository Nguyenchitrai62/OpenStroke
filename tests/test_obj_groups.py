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
