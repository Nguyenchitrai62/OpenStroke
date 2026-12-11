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


def style_keys(attrs: dict) -> np.ndarray:
    """Visual pen of each shape (stroke RGB, width, stroke / fill type), 0 PDF layers."""
    n = len(attrs["width"])
    rgb = np.nan_to_num(np.asarray(attrs["stroke_rgb"], np.float64).reshape(n, -1), nan=-1.0)
    w = np.nan_to_num(np.asarray(attrs["width"], np.float64), nan=-1.0)
    tc = np.asarray(attrs["type_code"]).astype(np.int64)
    return (np.round(rgb * 50).astype(np.int64) @ np.array([10**6, 10**3, 1], np.int64)) * 1000 + np.round(w * 50).astype(np.int64) * 10 + tc


def promote_dash_chains(
    prob: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray] | None,
    segs,
    length: np.ndarray,
    attrs: dict,
    *,
    thr: float = 0.5,
    link: float = 0.65,
    seed: float = 0.5,
    max_len: float = 3.0,
    min_chain: int = 30,
    edge_logits: bool = True,
    anchor_spread: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """F324: lift micro-dash duct walls the stroke head misses, from the model's own ``same_obj`` links.

    A stroke is lifted to ``thr`` when it is straight, at most ``max_len`` pt and below ``thr``, and lies on a collinear
    chain (direction within ~10 deg, mid-point off the line <= 0.6 pt) of at least ``min_chain`` such dashes joined by
    same-pen links with ``same_obj >= link``, and the chain touches a same-pen stroke with ``prob >= seed`` through such a
    link. On ``1.TKCS-NOXH1-HVAC [9]`` (1,369 dashes of 0.36 pt, stroke probability median 0.012) the micro post-processing
    goes 4 -> 6 / 10 ducts with 0 other strokes lifted; ALL-201 (E180 os62, TTA x1, micro_2m @0.50) and the 7 OOD pages are
    unchanged. A looser rule (any short same-pen stroke in a seeded ``same_obj`` component) lifted 838,956 background
    strokes on ALL-201 (POLY50 94.64 % -> 92.94 %): ``same_obj`` links background strokes to each other as well.
    Returns ``(prob', lifted mask)``.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    prob = np.asarray(prob, np.float64)
    n = len(prob)
    up = np.zeros(n, dtype=bool)
    if edges is None or len(edges[0]) == 0 or n == 0:
        return prob, up
    pairs = np.asarray(edges[0], np.int64).reshape(-1, 2)
    vals = np.asarray(edges[1], np.float64).reshape(-1)
    p_e = 1.0 / (1.0 + np.exp(-np.clip(vals, -30.0, 30.0))) if edge_logits else vals
    L = np.asarray(length, np.float64)
    seg = np.asarray(segs.seg, np.float64)
    off = np.asarray(segs.shape_offsets, np.int64)
    first = np.minimum(off[:-1], len(seg) - 1)
    last = np.maximum(off[1:] - 1, 0)
    a0, b0 = seg[first, :2], seg[last, 2:4]
    d = b0 - a0
    ch = np.hypot(d[:, 0], d[:, 1])
    u = d / np.maximum(ch, 1e-9)[:, None]
    short = (np.diff(off) > 0) & (ch > 0.05) & (L <= 1.05 * ch + 1e-6) & (L <= max_len) & (prob < thr)
    if not short.any():
        return prob, up
    sk = style_keys(attrs)
    i, j = pairs[:, 0], pairs[:, 1]
    same = (sk[i] == sk[j]) & (p_e >= link)
    v = 0.5 * (a0[j] + b0[j]) - 0.5 * (a0[i] + b0[i])
    perp = np.abs(v[:, 0] * u[i, 1] - v[:, 1] * u[i, 0])
    col = same & short[i] & short[j] & (np.abs((u[i] * u[j]).sum(1)) >= 0.985) & (perp <= 0.6)
    lab = connected_components(coo_matrix((np.ones(int(col.sum())), (i[col], j[col])), shape=(n, n)), directed=False)[1]
    cnt = np.bincount(lab[short], minlength=int(lab.max()) + 1)
    anchor = same & (((prob[i] >= seed) & short[j]) | ((prob[j] >= seed) & short[i]))
    has_anchor = np.zeros(int(lab.max()) + 1, dtype=bool)
    has_anchor[lab[np.where(prob[i[anchor]] >= seed, j[anchor], i[anchor])]] = True
    if anchor_spread:
        # a chain with no direct link to a confident stroke inherits the anchor of a qualifying chain it is tied to by a
        # same-pen same_obj link (the opposite wall of the same duct, the piece of a wall on the other side of a symbol)
        ok_lab = cnt >= min_chain
        cross = same & short[i] & short[j] & (lab[i] != lab[j]) & ok_lab[lab[i]] & ok_lab[lab[j]]
        li, lj = lab[i[cross]], lab[j[cross]]
        for _ in range(8):
            new_a = has_anchor.copy()
            new_a[lj[has_anchor[li]]] = True
            new_a[li[has_anchor[lj]]] = True
            if (new_a == has_anchor).all():
                break
            has_anchor = new_a
    up = short & (cnt[lab] >= min_chain) & has_anchor[lab]
    if not up.any():
        return prob, up
    out = prob.copy()
    out[up] = thr
    return out, up
