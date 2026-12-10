"""Class-agnostic OpenStroke61 / 62 objects -> the ``group_objects`` clusters HVAC post-processing reads (F324).

Since OpenStroke61 dropped the 6-class ``GroupClsHead``, ``faces_first_hybrid`` ran with ``group_objects=None``: its
cluster-based refinements (same-cluster sub-face merge, cluster FP veto, ``none``-face rescue, Bayesian class fusion)
were off, although the model now decodes objects of its own (``decode_objects_v61`` on stroke probabilities and the
learned ``same_obj`` edge logits). This module turns those objects into the cluster format the post-processing expects:

- ``instance_id`` (N,): the decoded object of each shape, -1 for none;
- ``cluster_ids`` (K,): object ids;
- ``cluster_probs`` (K, 8) in ``OBJ8_CLASSES`` order: ``p_none = 1 - object score`` (mean stroke probability) and the
  foreground mass spread evenly over the 7 classes. The objects carry no class, so class-dependent steps (fusion,
  Chân rẽ / Elbow vuông override) see a flat class vote and leave the face classifier's class in charge.

Measured on E180 os62 (``openstroke62-poly``, ``e13_v10_verified``, POLY50 after ``faces_first_hybrid`` @0.50):
ALL-201 92.24 % -> 93.25 % (P 0.881 -> 0.890, R 0.933 -> 0.944, FP/page 50.4 -> 46.8, worst page 0.726 -> 0.740);
Val-13 TTA x8 92.96 % -> 93.28 % (@0.25: 93.28 % -> 93.58 %).
"""
from __future__ import annotations

import numpy as np

N_OBJ8 = 8   # OBJ8_CLASSES: none + 7 HVAC object classes


def group_objects_from_edges(
    prob: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray] | None,
    length: np.ndarray | None = None,
    *,
    thr: float = 0.65,
    edge_logits: bool = True,
) -> dict | None:
    """Decode class-agnostic objects and return a ``group_objects`` dict, or ``None`` when there is nothing to group.

    ``edges`` = (pairs (E, 2) shape indices, values (E,)): ``same_obj`` logits (``all_scores.npz`` ``__eij`` / ``__elog``)
    or, with ``edge_logits=False``, probabilities (``Predictor.predict_payload(...)["edges"]``).
    """
    from .models.openstroke61_obj import decode_objects_v61

    prob = np.asarray(prob, np.float64)
    n = len(prob)
    if edges is None or len(edges[0]) == 0 or n == 0:
        return None
    pairs = np.asarray(edges[0], np.int64).reshape(-1, 2)
    vals = np.asarray(edges[1], np.float64).reshape(-1)
    if not edge_logits:
        p = np.clip(vals, 1e-6, 1.0 - 1e-6)
        vals = np.log(p / (1.0 - p))
    inst, objs = decode_objects_v61(prob, (pairs, vals.astype(np.float32)), thr=thr, shared_boundary=False,
                                    lengths=None if length is None else np.asarray(length, np.float64))
    if not objs:
        return None
    ids = np.array([int(o["id"]) for o in objs], np.int64)
    p_none = np.clip(1.0 - np.array([float(o["score"]) for o in objs], np.float64), 0.0, 1.0)
    cp = np.empty((len(ids), N_OBJ8), np.float64)
    cp[:, 0] = p_none
    cp[:, 1:] = ((1.0 - p_none) / (N_OBJ8 - 1))[:, None]
    return {"instance_id": np.asarray(inst, np.int64), "cluster_ids": ids, "cluster_probs": cp, "source": "obj_v61"}
