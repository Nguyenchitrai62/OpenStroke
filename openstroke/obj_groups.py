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
    min_small: int = 4,
    edge_logits: bool = True,
    anchor_spread: bool = True,
    gap_fill: bool = True,
    gap_len: float = 25.0,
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
        # Chains tied by same-pen same_obj links (the opposite wall of the same duct, its short end caps, the pieces of a
        # wall split by a grille symbol) form one group; every chain of >= min_small dashes in a group holding an anchored
        # chain of >= min_chain dashes is lifted. Short chains never lift on their own.
        nl = int(lab.max()) + 1
        ok_small = cnt >= min_small
        cross = same & short[i] & short[j] & (lab[i] != lab[j]) & ok_small[lab[i]] & ok_small[lab[j]]
        g = connected_components(coo_matrix((np.ones(int(cross.sum())), (lab[i[cross]], lab[j[cross]])), shape=(nl, nl)), directed=False)[1]
        seed_grp = np.zeros(int(g.max()) + 1, dtype=bool)
        seed_grp[g[has_anchor & (cnt >= min_chain)]] = True
        up = short & ok_small[lab] & seed_grp[g[lab]]
    else:
        up = short & (cnt[lab] >= min_chain) & has_anchor[lab]
    if gap_fill and up.any():
        # Close the gaps the lifted walls leave: a same-pen stroke (<= gap_len pt) still below thr, tied by same_obj >= link
        # to >= 2 strokes that are picked after the lift with at least one of them lifted (a reducer just under thr between two
        # dashed duct runs, the 0.7 pt corner pieces at a duct end). One pass, never chained.
        sel = (prob >= thr) | up
        cand = (prob < thr) & ~up & (L <= gap_len)
        e_ok = same & ((cand[i] & sel[j]) | (cand[j] & sel[i]))
        c_node = np.where(cand[i[e_ok]], i[e_ok], j[e_ok])
        o_node = np.where(cand[i[e_ok]], j[e_ok], i[e_ok])
        n_sel = np.bincount(c_node, minlength=n)
        n_up = np.bincount(c_node, weights=up[o_node].astype(float), minlength=n)
        up = up | (cand & (n_sel >= 2) & (n_up >= 1))
    if not up.any():
        return prob, up
    out = prob.copy()
    out[up] = thr
    return out, up


def stroke_networks(seg: np.ndarray, owner: np.ndarray, keep: np.ndarray, *, long_gap: bool = True) -> np.ndarray:
    """Pipe-network objects of 1D line systems (FIRE / PLUMBING, F331): (n,) object id of every kept shape, -1 elsewhere.

    One object = every kept shape connected through the universal CAD links computed on the kept shapes alone
    (``graph.all_edges``: end-to-end, dash gap / collinear long-dash bridge, tee). Main and branch, the branches at every
    tee and all dashes of a run end in one object. Two pipes that cross without a joint share no link (a crossing touches
    neither shape's end), so separate systems drawn over each other stay apart. Ids are 0..K-1 in order of first shape.
    The same function labels the dataset (``oinst``) and groups model strokes in the app, so both share one definition.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .graph import all_edges

    keep = np.asarray(keep, bool)
    n = len(keep)
    out = np.full(n, -1, np.int64)
    idx = np.flatnonzero(keep)
    if not len(idx):
        return out
    owner = np.asarray(owner, np.int64)
    m = keep[owner]
    sub_own = np.searchsorted(idx, owner[m])
    e, _ = all_edges(np.asarray(seg, np.float64)[m], sub_own, long_gap=long_gap)
    k = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(k, k)), directed=False)
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    out[idx] = rank[inv]
    return out


def network_groups(prob: np.ndarray, segs, *, thr: float = 0.5) -> dict | None:
    """``group_objects``-style dict of the pipe networks of the strokes at ``prob >= thr`` (view layer of line models)."""
    inst = stroke_networks(segs.seg, segs.owner, np.asarray(prob) >= thr)
    if (inst < 0).all():
        return None
    ids = np.arange(int(inst.max()) + 1, dtype=np.int64)
    return {"instance_id": inst, "cluster_ids": ids, "source": "network"}


def color_groups(instance_id, segs, *, n_colors: int = 10, radius: float = 10.0, step: float = 5.0,
                 max_points: int = 400_000) -> np.ndarray:
    """Colour index (K,) uint8 per object so that objects within ``radius`` pt of each other get different colours.

    Strokes are sampled every ``step`` pt along their segments; two objects are neighbours when any of their samples lie
    within ``radius``. Greedy colouring, most-connected object first, each picking the globally least used colour its
    neighbours do not use (or, when all are taken, the one fewest neighbours use)."""
    from scipy.spatial import cKDTree

    inst = np.asarray(instance_id, np.int64)
    k = int(inst.max()) + 1 if inst.size else 0
    if k <= 0:
        return np.zeros(0, np.uint8)
    m = inst[segs.owner] >= 0
    s = np.asarray(segs.seg, np.float64)[m]
    g = inst[segs.owner[m]]
    if not len(s):
        return np.zeros(k, np.uint8)
    seg_len = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    step = max(step, float(seg_len.sum()) / max_points)
    n = np.maximum(1, np.ceil(seg_len / step)).astype(np.int64)
    rep = np.repeat(np.arange(len(s)), n)
    first = np.repeat(np.cumsum(n) - n, n)
    t = ((np.arange(len(rep)) - first) + 0.5) / n[rep]
    pts = s[rep, :2] + t[:, None] * (s[rep, 2:4] - s[rep, :2])
    pg = g[rep]
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    a, b = pg[pairs[:, 0]], pg[pairs[:, 1]]
    keep = a != b
    e = np.unique(np.sort(np.stack([a[keep], b[keep]], 1), axis=1), axis=0) if keep.any() else np.zeros((0, 2), np.int64)
    nbr: list[list[int]] = [[] for _ in range(k)]
    for u, v in e.tolist():
        nbr[u].append(v)
        nbr[v].append(u)
    col = np.full(k, -1, np.int64)
    used = np.zeros(n_colors, np.int64)
    for u in sorted(range(k), key=lambda q: -len(nbr[q])):
        cnt = np.zeros(n_colors, np.int64)
        for v in nbr[u]:
            if col[v] >= 0:
                cnt[col[v]] += 1
        free = np.flatnonzero(cnt == 0)
        c = int(free[np.argmin(used[free])]) if len(free) else int(np.lexsort((used, cnt))[0])
        col[u] = c
        used[c] += 1
    return col.astype(np.uint8)
