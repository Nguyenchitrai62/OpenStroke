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
    cls_prob: np.ndarray | None = None,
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
    len_arr = None if length is None else np.asarray(length, np.float64)
    inst, objs = decode_objects_v61(prob, (pairs, vals.astype(np.float32)), thr=thr, shared_boundary=False,
                                    lengths=len_arr)
    if not objs:
        return None
    ids = np.array([int(o["id"]) for o in objs], np.int64)
    p_none = np.clip(1.0 - np.array([float(o["score"]) for o in objs], np.float64), 0.0, 1.0)
    cp = np.empty((len(ids), N_OBJ8), np.float64)
    cp[:, 0] = p_none
    cp[:, 1:] = ((1.0 - p_none) / (N_OBJ8 - 1))[:, None]
    out: dict = {"instance_id": np.asarray(inst, np.int64), "cluster_ids": ids, "cluster_probs": cp, "source": "obj_v61"}
    if cls_prob is not None and np.asarray(cls_prob).ndim == 2 and np.asarray(cls_prob).shape[1] >= 2:
        cpa = np.asarray(cls_prob, np.float64)
        w = np.ones(n, np.float64) if len_arr is None else np.maximum(len_arr, 1e-6)
        inst_a = out["instance_id"]
        k = int(ids.max()) + 1
        g_cls = np.zeros(k, np.int64)
        fg = inst_a >= 0
        if fg.any():
            n_fg_cls = cpa.shape[1] - 1
            scores = np.zeros((k, n_fg_cls), np.float64)
            gi_fg = inst_a[fg]
            w_fg = w[fg]
            for c_i in range(n_fg_cls):
                scores[:, c_i] = np.bincount(gi_fg, weights=w_fg * cpa[fg, 1 + c_i], minlength=k)
            g_cls = 1 + np.argmax(scores, axis=1)
        out["cluster_cls"] = g_cls
    return out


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


def _filled_dash_centerlines(
    s_ord: np.ndarray,
    offs: np.ndarray,
    tc_fg: np.ndarray,
    max_w: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse small filled dashes / right-triangle dash pairs (``tc >= 1, nseg <= 8``) to exact 0-deg centerlines."""
    k_fg = len(offs) - 1
    eff_w = np.zeros(k_fg, np.float64)
    seg_parts, own_parts = [], []

    for ci in range(k_fg):
        a0, a1 = int(offs[ci]), int(offs[ci + 1])
        if a1 <= a0:
            continue
        ss = s_ord[a0:a1]
        if tc_fg[ci] >= 1 and len(ss) <= 8:
            raw_pts = np.vstack([ss[:, :2], ss[:, 2:4]])
            _, uidx = np.unique(np.round(raw_pts, 3), axis=0, return_index=True)
            vpts = raw_pts[np.sort(uidx)]
            cl = None
            w_est = 0.0
            if len(vpts) == 3:
                e = np.array([vpts[1] - vpts[0], vpts[2] - vpts[1], vpts[0] - vpts[2]], np.float64)
                el = np.hypot(e[:, 0], e[:, 1])
                ord_e = np.argsort(el)
                if el[ord_e[1]] >= 1.0 and el[ord_e[0]] <= max_w and el[ord_e[1]] >= 2.2 * max(el[ord_e[0]], 1e-6):
                    i_ax = int(ord_e[1])
                    p_a = vpts[i_ax]
                    p_b = vpts[(i_ax + 1) % 3]
                    p_c = vpts[(i_ax + 2) % 3]
                    axis = (p_b - p_a) / float(el[i_ax])
                    perp = np.array([-axis[1], axis[0]], np.float64)
                    h = float((p_c - p_a) @ perp)
                    if abs(h) <= max_w and float(el[i_ax]) >= 2.2 * max(abs(h), 1e-6):
                        shift = 0.5 * h * perp
                        q0, q1 = p_a + shift, p_b + shift
                        cl = np.array([[q0[0], q0[1], q1[0], q1[1]]], dtype=np.float64)
                        w_est = max(0.2, abs(h))
            elif len(vpts) >= 4:
                ctr = vpts.mean(0)
                d = vpts - ctr
                _, vecs = np.linalg.eigh(d.T @ d)
                axis, perp = vecs[:, 1], vecs[:, 0]
                pa, pp = d @ axis, d @ perp
                long_s = float(pa.max() - pa.min())
                short_s = float(pp.max() - pp.min())
                if long_s >= 1.0 and short_s <= max_w and long_s >= 2.2 * max(short_s, 1e-6):
                    q0 = ctr + axis * pa.min()
                    q1 = ctr + axis * pa.max()
                    cl = np.array([[q0[0], q0[1], q1[0], q1[1]]], dtype=np.float64)
                    w_est = max(0.2, short_s)
            if cl is not None:
                eff_w[ci] = w_est
                seg_parts.append(cl)
                own_parts.append(np.full(len(cl), ci, np.int64))
                continue
        seg_parts.append(ss)
        own_parts.append(np.full(len(ss), ci, np.int64))

    if seg_parts:
        return np.vstack(seg_parts), np.concatenate(own_parts), eff_w
    return np.zeros((0, 4), np.float64), np.zeros(0, np.int64), eff_w


def _extract_visual_pen(
    attrs: dict | None, n: int, fg_idx: np.ndarray, eff_w_fg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_fg = len(fg_idx)
    if attrs is None:
        return np.zeros((k_fg, 3), np.float64), np.zeros(k_fg, np.float64), np.zeros(k_fg, dtype=bool)
    tc = np.asarray(attrs["type_code"], np.int64)[:n]
    is_fill = tc >= 1
    srgb = np.asarray(attrs["stroke_rgb"], np.float64)[:n]
    frgb = np.asarray(attrs["fill_rgb"], np.float64)[:n]
    rgb = np.where(is_fill[:, None], np.where(np.isnan(frgb), srgb, frgb), srgb)
    rgb = np.nan_to_num(rgb, nan=-1.0)
    w = np.nan_to_num(np.asarray(attrs["width"], np.float64)[:n], nan=0.0)
    rgb_k = rgb[fg_idx]
    w_k = w[fg_idx].copy()
    fill_k = is_fill[fg_idx]
    w_k = np.where(fill_k & (eff_w_fg > 0), eff_w_fg, w_k)
    return rgb_k, w_k, fill_k


def _same_pen(
    a: np.ndarray,
    b: np.ndarray,
    cls_k: np.ndarray,
    rgb_k: np.ndarray,
    w_k: np.ndarray,
    fill_k: np.ndarray,
    check_pen: bool,
) -> np.ndarray:
    ok = cls_k[a] == cls_k[b]
    if not check_pen or not ok.any():
        return ok
    ok &= fill_k[a] == fill_k[b]
    if not ok.any():
        return ok
    drgb = np.abs(rgb_k[a] - rgb_k[b]).max(axis=1)
    ok &= drgb <= 0.08
    wa, wb = w_k[a], w_k[b]
    dw = np.abs(wa - wb)
    w_tol = np.maximum(0.09, 0.22 * np.minimum(wa, wb))
    ok &= dw <= w_tol
    return ok


def stroke_networks(
    seg: np.ndarray,
    owner: np.ndarray,
    keep: np.ndarray,
    attrs: dict | None = None,
    *,
    long_gap: bool = True,
    max_dash_gap: float = 42.0,
    solid_touch_tol: float = 2.0,
) -> np.ndarray:
    """Pattern-aware, class-pure pipe-network objects of 1D line systems (FIRE / PLUMBING, F331/F334, 0 PDF layers).

    ``keep`` can be either a boolean foreground mask or an integer class array (``0`` background, ``1..C`` pipe classes
    such as ``1=main, 2=branch``). Every resulting object ``0..K-1`` (in order of first shape; ``-1`` for background)
    satisfies:
      1. **Class-pure**: shapes of different classes never share a group (class is a group-level attribute).
      2. **Pattern-consistent** (when ``attrs`` is supplied): stroke vs fill, RGB (``<= 0.08``), stroke width, and
         solid vs dense periodic dashed linetype stay separate.
      3. **Full connected network within (class, pattern)**: bridges collinear dashes (including 32-40 pt dashed mains,
         dash-dot / dash-dot-dot, filled right-triangle dashes, and inline text gaps), preserves every original segment
         endpoint touch, and links dashed T-junctions and L-bend corners onto reconstructed virtual dash lines — while
         keeping non-touching X-crossings and side-by-side parallel pipes strictly apart.

    The exact same function builds dataset ``oinst`` labels (``fire_3cls_v8``, ``plumbing_v6``) and viewer groups.
    """
    import shapely
    from shapely import STRtree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    cls_arr = np.asarray(keep)
    cls = cls_arr.astype(np.int64) if cls_arr.dtype != bool else cls_arr.astype(np.int64)
    n = len(cls)
    out = np.full(n, -1, np.int64)
    fg_idx = np.flatnonzero(cls > 0)
    if not len(fg_idx):
        return out

    owner = np.asarray(owner, np.int64)
    seg = np.asarray(seg, np.float64)
    k_fg = len(fg_idx)
    fg_mask = cls > 0
    m = fg_mask[owner]
    s_raw = seg[m]
    o_raw = np.searchsorted(fg_idx, owner[m])

    # Step 0: Exact centerlines for small filled dashes / right-triangle dash pairs (tc >= 1, nseg <= 8)
    check_pen = attrs is not None
    if attrs is not None and len(s_raw):
        tc = np.asarray(attrs["type_code"], np.int64)[:n]
        tc_fg = tc[fg_idx]
        if (tc_fg >= 1).any():
            ord_o = np.argsort(o_raw, kind="stable")
            s_ord = s_raw[ord_o]
            o_ord = o_raw[ord_o]
            cnts = np.bincount(o_ord, minlength=k_fg)
            offs = np.zeros(k_fg + 1, np.int64)
            np.cumsum(cnts, out=offs[1:])
            s_fg, o_fg, eff_w_fg = _filled_dash_centerlines(s_ord, offs, tc_fg)
        else:
            s_fg, o_fg = s_raw, o_raw
            eff_w_fg = np.zeros(k_fg, np.float64)
    else:
        s_fg, o_fg = s_raw, o_raw
        eff_w_fg = np.zeros(k_fg, np.float64)

    if len(s_fg):
        dv = s_fg[:, 2:4] - s_fg[:, :2]
        sl = np.hypot(dv[:, 0], dv[:, 1])
        nz = sl > 1e-6
        s_fg, o_fg, dv, sl = s_fg[nz], o_fg[nz], dv[nz], sl[nz]
    else:
        dv = np.zeros((0, 2), np.float64)
        sl = np.zeros(0, np.float64)

    if not len(s_fg):
        out[fg_idx] = np.arange(k_fg, dtype=np.int64)
        return out

    cls_k = cls[fg_idx]
    multi_cls = len(np.unique(cls_k)) > 1
    rgb_k, w_k, fill_k = _extract_visual_pen(attrs, n, fg_idx, eff_w_fg)

    u = dv / sl[:, None]
    n_seg = len(s_fg)
    pts = np.vstack([s_fg[:, :2], s_fg[:, 2:4]])
    p_seg = np.r_[np.arange(n_seg, dtype=np.int64), np.arange(n_seg, dtype=np.int64)]
    p_out = np.vstack([-u, u])

    # Pre-build segment STRtree once (reused in Step 3b) to detect 90-deg solid corners/tees & cross-class trunk taps (F346)
    s_env = np.empty((n_seg, 2, 2), np.float64)
    s_env[:, 0, 0] = np.minimum(s_fg[:, 0], s_fg[:, 2]) - 2.5
    s_env[:, 0, 1] = np.minimum(s_fg[:, 1], s_fg[:, 3]) - 2.5
    s_env[:, 1, 0] = np.maximum(s_fg[:, 0], s_fg[:, 2]) + 2.5
    s_env[:, 1, 1] = np.maximum(s_fg[:, 1], s_fg[:, 3]) + 2.5
    stree = STRtree(shapely.linestrings(s_env))
    sqi_all, sri_all = stree.query(shapely.points(pts), predicate=None)

    ep_ortho_corner = np.zeros(2 * n_seg, dtype=bool)
    seg_ortho_solid = np.zeros(n_seg, dtype=bool)
    ep_oth_trunk = np.zeros(2 * n_seg, dtype=bool)
    seg_oth_trunk = np.zeros(n_seg, dtype=bool)
    seg_cls = cls_k[o_fg]

    ord_so = np.argsort(o_fg, kind="stable")
    so_own = o_fg[ord_so]
    so_seg = ord_so
    same_o = so_own[1:] == so_own[:-1]
    if same_o.any():
        sa_o, sb_o = so_seg[:-1][same_o], so_seg[1:][same_o]
        ortho = (np.abs((u[sa_o] * u[sb_o]).sum(1)) < 0.35) & (sl[sa_o] >= 6.0) & (sl[sb_o] >= 6.0)
        if ortho.any():
            ba, bb = sa_o[ortho], sb_o[ortho]
            seg_ortho_solid[ba] = True
            seg_ortho_solid[bb] = True
            for ea, eb in ((ba, bb), (ba, bb + n_seg), (ba + n_seg, bb), (ba + n_seg, bb + n_seg)):
                sh = np.hypot(pts[ea, 0] - pts[eb, 0], pts[ea, 1] - pts[eb, 1]) <= 1.0
                if sh.any():
                    ep_ortho_corner[ea[sh]] = True
                    ep_ortho_corner[eb[sh]] = True

    if len(sqi_all):
        sa_c, sb_c = p_seg[sqi_all], sri_all
        neq = sa_c != sb_c
        if neq.any():
            q_i, sa_c, sb_c = sqi_all[neq], sa_c[neq], sb_c[neq]
            oa_c, ob_c = o_fg[sa_c], o_fg[sb_c]
            p_e, b0, bv = pts[q_i], s_fg[sb_c, :2], dv[sb_c]
            bl2 = np.maximum(bv[:, 0] * bv[:, 0] + bv[:, 1] * bv[:, 1], 1e-12)
            tp = np.clip(((p_e - b0) * bv).sum(1) / bl2, 0.0, 1.0)
            dpt = np.hypot((b0 + tp[:, None] * bv - p_e)[:, 0], (b0 + tp[:, None] * bv - p_e)[:, 1])
            cab_c = np.abs((u[sa_c] * u[sb_c]).sum(1))
            same_p = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen)
            hit_ortho = same_p & (dpt <= 2.0) & (cab_c < 0.35) & (sl[sb_c] >= 6.0)
            if hit_ortho.any():
                ep_ortho_corner[q_i[hit_ortho]] = True
                seg_ortho_solid[sa_c[hit_ortho]] = True
                seg_ortho_solid[sb_c[hit_ortho]] = True
            if multi_cls:
                oth = (cls_k[oa_c] != cls_k[ob_c]) & (dpt <= 2.5) & (cab_c < 0.70) & (sl[sb_c] >= 15.0)
                if oth.any():
                    ep_oth_trunk[q_i[oth]] = True
                    seg_oth_trunk[sa_c[oth]] = True
                    seg_oth_trunk[sb_c[oth]] = True

    seg_geom_tree = STRtree(shapely.linestrings(s_fg.reshape(-1, 2, 2))) if multi_cls else None

    def _crosses_other_cls_barrier(gp0: np.ndarray, gp1: np.ndarray, gsa: np.ndarray, gd: np.ndarray) -> np.ndarray:
        """True when a short multi-class collinear gap jumps across a continuous perpendicular pipe of another class
        (e.g. opposite-side apartment branches tapping across a corridor main)."""
        m_len = len(gp0)
        blocked = np.zeros(m_len, dtype=bool)
        if not multi_cls or m_len == 0:
            return blocked
        blocked |= ep_oth_trunk[gp0] & ep_oth_trunk[gp1] & (gd >= 2.5)
        if seg_geom_tree is not None:
            pa_xy, pb_xy = pts[gp0], pts[gp1]
            bv_b = pb_xy - pa_xy
            bl_b = np.maximum(np.hypot(bv_b[:, 0], bv_b[:, 1]), 1e-6)
            bu_b = bv_b / bl_b[:, None]
            ext = np.minimum(1.5, 0.25 * bl_b)[:, None]
            b_lines = shapely.linestrings(np.stack([pa_xy - bu_b * ext, pb_xy + bu_b * ext], axis=1))
            bqi, bri = seg_geom_tree.query(b_lines, predicate="intersects")
            if len(bqi):
                diff_c = seg_cls[bri] != seg_cls[gsa[bqi]]
                if diff_c.any():
                    bqi, bri = bqi[diff_c], bri[diff_c]
                    bu_q = bu_b[bqi]
                    non_par = np.abs((bu_q * u[bri]).sum(1)) < 0.70
                    if non_par.any():
                        bqi, bri, bu_q = bqi[non_par], bri[non_par], bu_q[non_par]
                        n_q = np.stack([-bu_q[:, 1], bu_q[:, 0]], axis=1)
                        p0_q = pa_xy[bqi]
                        d0 = ((s_fg[bri, :2] - p0_q) * n_q).sum(1)
                        d1 = ((s_fg[bri, 2:4] - p0_q) * n_q).sum(1)
                        cuts_both = (np.minimum(d0, d1) <= -2.5) & (np.maximum(d0, d1) >= 2.5)
                        if cuts_both.any():
                            blocked[bqi[cuts_both]] = True
        return blocked

    if check_pen:
        pen_key = [
            (
                int(cls_k[i]), int(fill_k[i]),
                int(round(float(rgb_k[i, 0]) * 12)),
                int(round(float(rgb_k[i, 1]) * 12)),
                int(round(float(rgb_k[i, 2]) * 12)),
                int(round(float(w_k[i]) * 5)),
            )
            for i in range(k_fg)
        ]
    else:
        pen_key = [(int(cls_k[i]), 0, 0, 0, 0, 0) for i in range(k_fg)]

    # Step 1: Collinear straight runs (within same class & pen)
    tree = cKDTree(pts)
    run_a, run_b = [], []

    # 1a. Collinear touching / overlapping segments
    col_touched = np.zeros(len(pts), dtype=bool)
    t_pairs = tree.query_pairs(2.5, output_type="ndarray")
    if len(t_pairs):
        pa, pb = t_pairs[:, 0], t_pairs[:, 1]
        sa, sb = p_seg[pa], p_seg[pb]
        neq = sa != sb
        if neq.any():
            pa, pb, sa, sb = pa[neq], pb[neq], sa[neq], sb[neq]
            oa, ob = o_fg[sa], o_fg[sb]
            ok = _same_pen(oa, ob, cls_k, rgb_k, w_k, fill_k, check_pen)
            if ok.any():
                pa, pb, sa, sb, oa, ob = pa[ok], pb[ok], sa[ok], sb[ok], oa[ok], ob[ok]
                cab = np.abs((u[sa] * u[sb]).sum(1))
                v = pts[pb] - pts[pa]
                dist = np.hypot(v[:, 0], v[:, 1])
                perp = np.abs(u[sa, 0] * v[:, 1] - u[sa, 1] * v[:, 0])
                w_m = np.maximum(w_k[oa], w_k[ob])
                touch_d = np.minimum(2.5, np.maximum(0.8, 0.75 * w_m + 0.4))
                side_t = np.maximum(0.6, 0.5 * w_m + 0.3)
                opp_out = (p_out[pa] * p_out[pb]).sum(1) < -0.5
                near_col = (cab >= 0.995) & (perp <= side_t) & (dist <= 0.4) & opp_out
                if near_col.any():
                    col_touched[pa[near_col]] = True
                    col_touched[pb[near_col]] = True
                hi_sl = np.maximum(sl[sa], sl[sb])
                lo_sl = np.minimum(sl[sa], sl[sb])
                # Leave long-solid <-> short-dash collinear touches to Step 3b so solid vs dense-dashed stays split,
                # while genuine solid fragments (neutral stubs with no gaps) still merge cleanly in Step 3b.
                no_sd = ~((hi_sl > 25.0) & (lo_sl <= 15.0) & (hi_sl >= 3.0 * np.maximum(lo_sl, 0.5)))
                is_col = (cab >= 0.995) & (perp <= side_t) & (dist <= touch_d) & no_sd
                if is_col.any():
                    run_a.append(sa[is_col])
                    run_b.append(sb[is_col])

    # 1b. Nearest-1 collinear dash gap along outward ray (F346):
    # - Short-range (0.4..10 pt): all endpoints (sprinkler heads, valves, dense dashes, dash-dot ticks), rejecting
    #   back-to-back closed 90-deg solid elbows and cross-other-class barriers (opposite taps across a main pipe).
    # - Long-range ((10, max_dash_gap]): calibrated strictly from verified periodic CAD dashed runs (>=2 uniform
    #   >10 pt gaps per run) of the same (class, pen) so periodic dashed pipes in PLUMBING & FIRE unify cleanly
    #   (including 2-dash zigzag legs) while solid dead-end trees NEVER jump across walls or corridors.
    def _find_collinear_gaps(
        q_idx: np.ndarray, d_lo: float, d_hi: float, is_long: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if len(q_idx) < 2 or d_hi <= d_lo:
            return None
        q_pts = pts[q_idx]
        q_tree = cKDTree(q_pts) if len(q_idx) < len(pts) else tree
        k_use = min(24, len(q_idx))
        dd, ii = q_tree.query(q_pts, k=k_use, distance_upper_bound=d_hi)
        if dd.ndim == 1:
            dd, ii = dd[:, None], ii[:, None]
        valid = (dd > d_lo) & np.isfinite(dd) & (ii < len(q_idx))
        if not valid.any():
            return None
        r_idx, c_idx = np.nonzero(valid)
        p0 = q_idx[r_idx]
        p1 = q_idx[ii[r_idx, c_idx]]
        sa, sb = p_seg[p0], p_seg[p1]
        diff = sa != sb
        if not diff.any():
            return None
        p0, p1, sa, sb = p0[diff], p1[diff], sa[diff], sb[diff]
        dist = dd[r_idx[diff], c_idx[diff]]
        oa, ob = o_fg[sa], o_fg[sb]
        ok = _same_pen(oa, ob, cls_k, rgb_k, w_k, fill_k, check_pen)
        if is_long:
            ok &= ~(ep_ortho_corner[p0] | ep_ortho_corner[p1])
        else:
            ok &= ~(ep_ortho_corner[p0] & ep_ortho_corner[p1])
        if not ok.any():
            return None
        p0, p1, sa, sb, dist, oa, ob = p0[ok], p1[ok], sa[ok], sb[ok], dist[ok], oa[ok], ob[ok]
        v = pts[p1] - pts[p0]
        vu = v / dist[:, None]
        fwd0 = (p_out[p0] * vu).sum(1)
        fwd1 = (p_out[p1] * (-vu)).sum(1)
        cab = np.abs((u[sa] * u[sb]).sum(1))
        perp = np.abs(u[sa, 0] * v[:, 1] - u[sa, 1] * v[:, 0])
        w_m = np.maximum(w_k[oa], w_k[ob])
        side_t = np.maximum(0.75, 0.5 * w_m + 0.35)
        max_seg = np.maximum(sl[sa], sl[sb])
        min_seg = np.minimum(sl[sa], sl[sb])
        gap_ok = (
            ((dist <= 8.0) & (dist <= 2.4 * max_seg + 2.0))
            | ((dist > 8.0) & (dist <= 12.0) & (dist <= 2.0 * max_seg + 2.5))
            | ((dist > 12.0) & (min_seg >= 2.5) & (dist <= 1.8 * max_seg + 4.0))
        ) & (~((max_seg > 50.0) & (min_seg <= 15.0)))
        good = (fwd0 >= 0.992) & (fwd1 >= 0.992) & (cab >= 0.995) & (perp <= side_t) & gap_ok
        if not good.any():
            return None
        gp0, gp1, gsa, gsb, gd = p0[good], p1[good], sa[good], sb[good], dist[good]
        ord_d = np.lexsort((gd, gp0))
        gp0, gp1, gsa, gsb, gd = gp0[ord_d], gp1[ord_d], gsa[ord_d], gsb[ord_d], gd[ord_d]
        first = np.empty(len(gp0), dtype=bool)
        first[0] = True
        if len(gp0) > 1:
            first[1:] = gp0[1:] != gp0[:-1]
        gp0, gp1, gsa, gsb, gd = gp0[first], gp1[first], gsa[first], gsb[first], gd[first]
        if (not is_long) and multi_cls:
            blk = _crosses_other_cls_barrier(gp0, gp1, gsa, gd)
            if blk.any():
                kp = ~blk
                gp0, gp1, gsa, gsb, gd = gp0[kp], gp1[kp], gsa[kp], gsb[kp], gd[kp]
                if not len(gsa):
                    return None
        return gp0, gp1, gsa, gsb, gd

    short_cut = 10.0
    free_ep = np.flatnonzero(~col_touched)
    sh_res = _find_collinear_gaps(free_ep, 0.4, min(short_cut, float(max_dash_gap)), False)
    if sh_res is not None:
        run_a.append(sh_res[2])
        run_b.append(sh_res[3])
    if long_gap and max_dash_gap > short_cut:
        q_long = free_ep[sl[p_seg[free_ep]] >= 2.5]
        lg_res = _find_collinear_gaps(q_long, short_cut, float(max_dash_gap), True)
        if lg_res is not None:
            _, _, gsa, gsb, gd = lg_res
            ca = np.concatenate(run_a + [gsa]) if run_a else gsa
            cb = np.concatenate(run_b + [gsb]) if run_b else gsb
            n_tr, tr = connected_components(
                coo_matrix((np.ones(len(ca)), (ca, cb)), shape=(n_seg, n_seg)), directed=False
            )
            ord_tr = np.argsort(tr, kind="stable")
            tr_cnt = np.bincount(tr, minlength=n_tr)
            tr_off = np.zeros(n_tr + 1, np.int64)
            np.cumsum(tr_cnt, out=tr_off[1:])

            runs_with_long = np.unique(tr[gsa])
            verified_run = np.zeros(n_tr, dtype=bool)
            pen_gap_samples: dict[tuple[int, int, int, int, int, int], list[float]] = {}
            for r in runs_with_long.tolist():
                if tr_cnt[r] < 3:
                    continue
                sids = ord_tr[tr_off[r]:tr_off[r + 1]]
                if float(seg_ortho_solid[sids].mean()) > 0.55:
                    continue
                ss, ls = s_fg[sids], sl[sids]
                u0 = u[sids[int(np.argmax(ls))]]
                rpts = np.vstack([ss[:, :2], ss[:, 2:4]])
                ctr = rpts.mean(0)
                p0_t = (ss[:, :2] - ctr) @ u0
                p1_t = (ss[:, 2:4] - ctr) @ u0
                lo_t = np.minimum(p0_t, p1_t)
                hi_t = np.maximum(p0_t, p1_t)
                ord_iv = np.argsort(lo_t)
                lo_t, hi_t = lo_t[ord_iv], hi_t[ord_iv]
                dashes_t, gaps_t = [], []
                cur_a, cur_b = float(lo_t[0]), float(hi_t[0])
                for a_t, b_t in zip(lo_t[1:].tolist(), hi_t[1:].tolist()):
                    if a_t <= cur_b + 0.6:
                        if b_t > cur_b:
                            cur_b = b_t
                    else:
                        dashes_t.append(cur_b - cur_a)
                        gaps_t.append(a_t - cur_b)
                        cur_a, cur_b = a_t, b_t
                dashes_t.append(cur_b - cur_a)
                if len(gaps_t) < 2:
                    continue
                da = np.asarray(dashes_t, np.float64)
                ga = np.asarray(gaps_t, np.float64)
                long_gs = ga[ga > short_cut]
                if len(long_gs) < 2:
                    continue
                med_d = float(np.median(da))
                g_ratio = float(np.quantile(long_gs, 0.90)) / max(float(np.quantile(long_gs, 0.10)), 0.5)
                oth_frac = float(seg_oth_trunk[sids].mean()) if multi_cls else 0.0
                is_std_dash = (med_d <= 40.0) and (g_ratio <= 2.2)
                is_inline_dash = (med_d <= 85.0) and (g_ratio <= 1.65) and (oth_frac == 0.0)
                if is_std_dash or is_inline_dash:
                    verified_run[r] = True
                    pk = pen_key[int(o_fg[sids[0]])]
                    pen_gap_samples.setdefault(pk, []).extend(long_gs.tolist())

            pen_gap_max = {
                pk: min(
                    float(max_dash_gap),
                    max(float(np.quantile(gs, 0.90)) * 1.45 + 4.0, float(np.median(gs)) * 1.75 + 4.0),
                )
                for pk, gs in pen_gap_samples.items()
                if len(gs) >= 2
            }

            keep_l = np.zeros(len(gsa), dtype=bool)
            for idx_b in range(len(gsa)):
                s0, s1, d0 = int(gsa[idx_b]), int(gsb[idx_b]), float(gd[idx_b])
                if seg_ortho_solid[s0] and seg_ortho_solid[s1]:
                    continue
                if verified_run[int(tr[s0])]:
                    keep_l[idx_b] = True
                    continue
                gmax = pen_gap_max.get(pen_key[int(o_fg[s0])])
                if gmax is not None and d0 <= gmax:
                    keep_l[idx_b] = True
            if keep_l.any():
                run_a.append(gsa[keep_l])
                run_b.append(gsb[keep_l])

    if run_a:
        ra = np.concatenate(run_a)
        rb = np.concatenate(run_b)
        n_runs, seg_run = connected_components(
            coo_matrix((np.ones(len(ra)), (ra, rb)), shape=(n_seg, n_seg)), directed=False
        )
    else:
        n_runs = n_seg
        seg_run = np.arange(n_seg, dtype=np.int64)

    # Step 2: Virtual continuous line + clean CAD pattern signature per collinear run
    ord_r = np.argsort(seg_run, kind="stable")
    r_cnt = np.bincount(seg_run, minlength=n_runs)
    r_off = np.zeros(n_runs + 1, np.int64)
    np.cumsum(r_cnt, out=r_off[1:])

    vseg = np.zeros((n_runs, 4), np.float64)
    vdir = np.zeros((n_runs, 2), np.float64)
    vspan = np.zeros(n_runs, np.float64)
    r_kind = np.zeros(n_runs, np.int8)   # 0=neutral/short, 1=solid, 2=dashed/dash-dot
    r_dash = np.zeros(n_runs, np.float64)
    r_gap = np.zeros(n_runs, np.float64)
    r_own = np.zeros(n_runs, np.int64)
    r_reach = np.full(n_runs, solid_touch_tol, np.float64)
    r_ngaps = np.zeros(n_runs, np.int64)
    r_dense_dash = np.zeros(n_runs, dtype=bool)

    sing_r = np.flatnonzero(r_cnt == 1)
    if len(sing_r):
        s_s = ord_r[r_off[sing_r]]
        vseg[sing_r] = s_fg[s_s]
        vdir[sing_r] = u[s_s]
        vspan[sing_r] = sl[s_s]
        r_own[sing_r] = o_fg[s_s]
        r_dash[sing_r] = sl[s_s]
        r_kind[sing_r] = np.where(sl[s_s] > 20.0, 1, 0)
        r_reach[sing_r] = np.where(sl[s_s] > 20.0, solid_touch_tol, 5.5)

    for r in np.flatnonzero(r_cnt > 1).tolist():
        sids = ord_r[r_off[r]:r_off[r + 1]]
        r_own[r] = o_fg[sids[0]]
        ss = s_fg[sids]
        ls = sl[sids]
        u0 = u[sids[int(np.argmax(ls))]]
        rpts = np.vstack([ss[:, :2], ss[:, 2:4]])
        ctr = rpts.mean(0)
        ts = (rpts - ctr) @ u0
        t_min, t_max = float(ts.min()), float(ts.max())
        p_lo = ctr + u0 * t_min
        p_hi = ctr + u0 * t_max
        vseg[r] = [p_lo[0], p_lo[1], p_hi[0], p_hi[1]]
        vdir[r] = u0
        span = max(t_max - t_min, 1e-6)
        vspan[r] = span

        p0_t = (ss[:, :2] - ctr) @ u0
        p1_t = (ss[:, 2:4] - ctr) @ u0
        lo_t = np.minimum(p0_t, p1_t)
        hi_t = np.maximum(p0_t, p1_t)
        ord_iv = np.argsort(lo_t)
        lo_t, hi_t = lo_t[ord_iv], hi_t[ord_iv]
        dashes, gaps = [], []
        cur_a, cur_b = float(lo_t[0]), float(hi_t[0])
        for a_t, b_t in zip(lo_t[1:].tolist(), hi_t[1:].tolist()):
            if a_t <= cur_b + 0.6:
                if b_t > cur_b:
                    cur_b = b_t
            else:
                dashes.append(cur_b - cur_a)
                gaps.append(a_t - cur_b)
                cur_a, cur_b = a_t, b_t
        dashes.append(cur_b - cur_a)
        dashes_a = np.asarray(dashes, np.float64)
        gaps_a = np.asarray(gaps, np.float64)
        n_g = len(gaps_a)
        r_ngaps[r] = n_g
        ink_ratio = float(dashes_a.sum()) / span
        ref_d = float(np.quantile(dashes_a, 0.85))
        maj_d = dashes_a[dashes_a >= 0.35 * ref_d]
        dash_l = float(np.quantile(maj_d, 0.75)) if len(maj_d) else ref_d
        med_g = float(np.median(gaps_a)) if n_g else 0.0
        r_dash[r] = dash_l
        r_gap[r] = med_g

        if n_g == 0:
            r_kind[r] = 1 if span > 20.0 else 0
            r_reach[r] = solid_touch_tol if span > 20.0 else 5.5
        elif ink_ratio >= 0.88 and float(dashes_a.min()) >= 25.0:
            r_kind[r] = 1
            r_reach[r] = solid_touch_tol
        else:
            r_kind[r] = 2
            r_reach[r] = min(float(max_dash_gap), max(solid_touch_tol, 1.75 * med_g + 1.5))
            gap_reg = (float(np.quantile(gaps_a, 0.90)) / max(float(np.quantile(gaps_a, 0.10)), 0.3) <= 2.4) if n_g >= 3 else False
            if n_g >= 3 and gap_reg and dash_l <= 15.0 and ink_ratio <= 0.78 and med_g >= 0.25 * dash_l:
                r_dense_dash[r] = True

    # Step 3: Junction linking — original segment endpoint touches + virtual-run adaptive ray intersections
    core_edges: list[tuple[int, int]] = []
    stub_edges: list[tuple[int, int, float]] = []

    def _emit_checked(ra_c: np.ndarray, rb_c: np.ndarray, is_direct: np.ndarray, d_pt: np.ndarray) -> None:
        ka_l, kb_l = r_kind[ra_c], r_kind[rb_c]
        da_l, db_l = r_dash[ra_c], r_dash[rb_c]
        ga_l, gb_l = r_gap[ra_c], r_gap[rb_c]
        sa_l, sb_l = vspan[ra_c], vspan[rb_c]
        na_l, nb_l = r_ngaps[ra_c], r_ngaps[rb_c]
        dda, ddb = r_dense_dash[ra_c], r_dense_dash[rb_c]

        conflict_12 = (
            ((ka_l == 1) & (kb_l == 2) & ((~is_direct) | (ddb & (na_l == 0) & (sa_l > np.maximum(25.0, 3.0 * db_l)))))
            | ((kb_l == 1) & (ka_l == 2) & ((~is_direct) | (dda & (nb_l == 0) & (sb_l > np.maximum(25.0, 3.0 * da_l)))))
        )
        d_lim = np.where(is_direct, 4.5, 2.5)
        g_lim = np.where(is_direct, 3.5, 2.8)
        conflict_22 = (ka_l == 2) & (kb_l == 2) & (
            (np.maximum(da_l, db_l) / np.maximum(np.minimum(da_l, db_l), 0.5) > d_lim)
            | (np.maximum(ga_l, gb_l) / np.maximum(np.minimum(ga_l, gb_l), 0.5) > g_lim)
        )
        conflict_01 = (((ka_l == 0) & (kb_l == 1)) | ((kb_l == 0) & (ka_l == 1))) & (~is_direct)
        conflict_02 = (
            ((ka_l == 0) & (kb_l == 2) & (~is_direct) & (da_l > 2.0 * db_l + 1.5))
            | ((kb_l == 0) & (ka_l == 2) & (~is_direct) & (db_l > 2.0 * da_l + 1.5))
        )

        pat_ok = (~conflict_12) & (~conflict_22) & (~conflict_01) & (~conflict_02)
        if not pat_ok.any():
            return
        ra_p, rb_p, ka_p, kb_p, d_p = ra_c[pat_ok], rb_c[pat_ok], ka_l[pat_ok], kb_l[pat_ok], d_pt[pat_ok]
        is_st = (ka_p == 0) | (kb_p == 0) | (ka_p != kb_p)
        if (~is_st).any():
            core_edges.extend(zip(ra_p[~is_st].tolist(), rb_p[~is_st].tolist()))
        if is_st.any():
            stub_edges.extend(zip(ra_p[is_st].tolist(), rb_p[is_st].tolist(), d_p[is_st].tolist()))

    # 3a. Multi-segment shapes link their own runs directly
    so_run = seg_run[ord_so]
    m_sr = (so_own[1:] == so_own[:-1]) & (so_run[1:] != so_run[:-1])
    if m_sr.any():
        core_edges.extend(zip(so_run[:-1][m_sr].tolist(), so_run[1:][m_sr].tolist()))

    # 3b. Direct touches using all original segment endpoints -> original segments (reusing precomputed stree query)
    sqi, sri = sqi_all, sri_all
    if len(sqi):
        sa_c = p_seg[sqi]
        sb_c = sri
        ra_c, rb_c = seg_run[sa_c], seg_run[sb_c]
        ok = ra_c != rb_c
        if ok.any():
            sqi, sa_c, sb_c, ra_c, rb_c = sqi[ok], sa_c[ok], sb_c[ok], ra_c[ok], rb_c[ok]
            oa_c, ob_c = o_fg[sa_c], o_fg[sb_c]
            ok = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen)
            if ok.any():
                sqi, sa_c, sb_c, ra_c, rb_c, oa_c, ob_c = sqi[ok], sa_c[ok], sb_c[ok], ra_c[ok], rb_c[ok], oa_c[ok], ob_c[ok]
                p_e = pts[sqi]
                b0 = s_fg[sb_c, :2]
                bv = dv[sb_c]
                bl2 = np.maximum(bv[:, 0] * bv[:, 0] + bv[:, 1] * bv[:, 1], 1e-12)
                t_proj = np.clip(((p_e - b0) * bv).sum(1) / bl2, 0.0, 1.0)
                d_vec = (b0 + t_proj[:, None] * bv) - p_e
                d_pt = np.hypot(d_vec[:, 0], d_vec[:, 1])
                w_m = np.maximum(w_k[oa_c], w_k[ob_c])
                touch_ab = np.minimum(2.5, np.maximum(solid_touch_tol, 0.75 * w_m + 0.5))
                ua, ub = u[sa_c], u[sb_c]
                cos_ab = np.abs((ua * ub).sum(1))
                perp_ab = np.abs(ua[:, 0] * d_vec[:, 1] - ua[:, 1] * d_vec[:, 0])
                side_t = np.maximum(0.75, 0.5 * w_m + 0.35)
                hit = (d_pt <= touch_ab) & ((cos_ab < 0.95) | (d_pt <= 0.6) | (perp_ab <= side_t))
                if hit.any():
                    _emit_checked(ra_c[hit], rb_c[hit], np.ones(int(hit.sum()), dtype=bool), d_pt[hit])

    # 3c. Virtual-run adaptive ray intersections & T-junctions onto dashed virtual lines
    v_dv = vseg[:, 2:4] - vseg[:, :2]
    vep = np.vstack([vseg[:, :2], vseg[:, 2:4]])
    vep_r = np.r_[np.arange(n_runs, dtype=np.int64), np.arange(n_runs, dtype=np.int64)]
    vep_out = np.vstack([-vdir, vdir])

    pad = np.maximum(r_reach, solid_touch_tol)
    env = np.empty((n_runs, 2, 2), np.float64)
    env[:, 0, 0] = np.minimum(vseg[:, 0], vseg[:, 2]) - pad
    env[:, 0, 1] = np.minimum(vseg[:, 1], vseg[:, 3]) - pad
    env[:, 1, 0] = np.maximum(vseg[:, 0], vseg[:, 2]) + pad
    env[:, 1, 1] = np.maximum(vseg[:, 1], vseg[:, 3]) + pad
    rtree = STRtree(shapely.linestrings(env))
    q_pad = r_reach[vep_r]
    q_env = np.empty((len(vep), 2, 2), np.float64)
    q_env[:, 0, 0] = vep[:, 0] - q_pad
    q_env[:, 0, 1] = vep[:, 1] - q_pad
    q_env[:, 1, 0] = vep[:, 0] + q_pad
    q_env[:, 1, 1] = vep[:, 1] + q_pad
    qi, ri = rtree.query(shapely.linestrings(q_env), predicate=None)
    if len(qi):
        ra_c = vep_r[qi]
        rb_c = ri
        ok = ra_c != rb_c
        if ok.any():
            qi, ra_c, rb_c = qi[ok], ra_c[ok], rb_c[ok]
            oa_c, ob_c = r_own[ra_c], r_own[rb_c]
            ok = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen)
            if ok.any():
                qi, ra_c, rb_c, oa_c, ob_c = qi[ok], ra_c[ok], rb_c[ok], oa_c[ok], ob_c[ok]
                ka_c, kb_c = r_kind[ra_c], r_kind[rb_c]
                p_e = vep[qi]
                ray = vep_out[qi]
                ua, ub = vdir[ra_c], vdir[rb_c]
                b0, bv = vseg[rb_c, :2], v_dv[rb_c]
                bl2 = np.maximum(bv[:, 0] * bv[:, 0] + bv[:, 1] * bv[:, 1], 1e-12)
                t_proj = np.clip(((p_e - b0) * bv).sum(1) / bl2, 0.0, 1.0)
                d_vec = (b0 + t_proj[:, None] * bv) - p_e
                d_pt = np.hypot(d_vec[:, 0], d_vec[:, 1])

                cos_ab = np.abs((ua * ub).sum(1))
                w_m = np.maximum(w_k[oa_c], w_k[ob_c])
                touch_ab = np.minimum(2.5, np.maximum(solid_touch_tol, 0.75 * w_m + 0.5))
                perp_ab = np.abs(ua[:, 0] * d_vec[:, 1] - ua[:, 1] * d_vec[:, 0])
                side_t = np.maximum(0.75, 0.5 * w_m + 0.35)
                is_direct = (d_pt <= touch_ab) & ((cos_ab < 0.95) | (d_pt <= 0.6) | (perp_ab <= side_t))

                ray_a = np.maximum(touch_ab, r_reach[ra_c])
                ext_b = np.maximum(touch_ab, r_reach[rb_c])
                denom = ray[:, 0] * ub[:, 1] - ray[:, 1] * ub[:, 0]
                diff = b0 - p_e
                safe_d = np.where(np.abs(denom) > 1e-6, denom, 1.0)
                s_ray = (diff[:, 0] * ub[:, 1] - diff[:, 1] * ub[:, 0]) / safe_d
                t_b = (diff[:, 0] * ray[:, 1] - diff[:, 1] * ray[:, 0]) / safe_d
                is_ray = (
                    (cos_ab < 0.95) & (np.abs(denom) > 1e-6) & ((ka_c != 1) | (kb_c != 1))
                    & (s_ray >= -touch_ab) & (s_ray <= ray_a)
                    & (t_b >= -ext_b) & (t_b <= vspan[rb_c] + ext_b)
                )
                linked = is_direct | is_ray
                if linked.any():
                    _emit_checked(ra_c[linked], rb_c[linked], is_direct[linked], d_pt[linked])

    # Step 4: Union core runs first, then stubs closest-first (blocking unbroken solid <-> dense periodic dashed merges)
    par = np.arange(n_runs, dtype=np.int64)
    comp_dense_dash = r_dense_dash.copy()
    comp_pure_solid = (r_kind == 1) & (r_ngaps == 0) & (vspan > 25.0)

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = int(par[x])
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        if (comp_pure_solid[rx] and comp_dense_dash[ry]) or (comp_dense_dash[rx] and comp_pure_solid[ry]):
            return
        par[ry] = rx
        comp_dense_dash[rx] = bool(comp_dense_dash[rx] or comp_dense_dash[ry])
        comp_pure_solid[rx] = bool(comp_pure_solid[rx] or comp_pure_solid[ry])

    for a_i, b_i in core_edges:
        union(a_i, b_i)
    stub_edges.sort(key=lambda t: t[2])
    for a_i, b_i, _ in stub_edges:
        union(a_i, b_i)

    roots_run = np.array([find(r) for r in range(n_runs)], dtype=np.int64)
    shape_root = np.full(k_fg, -1, np.int64)
    shape_root[o_fg] = roots_run[seg_run]
    miss = np.flatnonzero(shape_root < 0)
    if len(miss):
        shape_root[miss] = n_runs + np.arange(len(miss), dtype=np.int64)

    _, first, inv = np.unique(shape_root, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    out[fg_idx] = rank[inv]
    return out


def network_groups(
    prob: np.ndarray,
    segs,
    *,
    thr: float = 0.5,
    cls_prob: np.ndarray | None = None,
    attrs: dict | None = None,
) -> dict | None:
    """``group_objects``-style dict of pattern-aware, class-pure pipe networks at ``prob >= thr`` (optional post-processing utility, never run in raw model view)."""
    p = np.asarray(prob)
    keep = p >= thr
    if cls_prob is not None and np.asarray(cls_prob).ndim == 2 and np.asarray(cls_prob).shape[1] >= 2:
        cp = np.asarray(cls_prob)
        cls = np.where(keep, 1 + np.argmax(cp[:, 1:], axis=1), 0).astype(np.int64)
    else:
        cls = keep.astype(np.int64)
    inst = stroke_networks(segs.seg, segs.owner, cls, attrs=attrs)
    if (inst < 0).all():
        return None
    k = int(inst.max()) + 1
    ids = np.arange(k, dtype=np.int64)
    # Class is a group-level property (every member of group g shares cls)
    fg = inst >= 0
    g_cls = np.zeros(k, dtype=np.int64)
    g_cls[inst[fg]] = cls[fg]
    return {"instance_id": inst, "cluster_ids": ids, "cluster_cls": g_cls, "source": "network"}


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
