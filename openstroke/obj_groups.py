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
    """Collapse small filled dashes / rounded-cap dashes / right-triangle dash pairs (``tc >= 1, nseg <= 24``) to exact 0-deg centerlines."""
    k_fg = len(offs) - 1
    eff_w = np.zeros(k_fg, np.float64)
    seg_parts, own_parts = [], []

    for ci in range(k_fg):
        a0, a1 = int(offs[ci]), int(offs[ci + 1])
        if a1 <= a0:
            continue
        ss = s_ord[a0:a1]
        if tc_fg[ci] >= 1 and len(ss) <= 24:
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
                        w_est = max(0.1, abs(h))
            elif len(vpts) >= 4:
                ctr = vpts.mean(0)
                d = vpts - ctr
                _, vecs = np.linalg.eigh(d.T @ d)
                axis, perp = vecs[:, 1], vecs[:, 0]
                pa, pp = d @ axis, d @ perp
                long_s = float(pa.max() - pa.min())
                short_s = float(pp.max() - pp.min())
                w_cap = max_w if len(ss) <= 8 else min(max_w, 2.5)
                if long_s >= 1.0 and short_s <= w_cap and long_s >= 2.2 * max(short_s, 1e-6):
                    q0 = ctr + axis * pa.min()
                    q1 = ctr + axis * pa.max()
                    cl = np.array([[q0[0], q0[1], q1[0], q1[1]]], dtype=np.float64)
                    w_est = max(0.1, short_s)
                elif len(ss) <= 16 and long_s <= 1.8 and short_s <= 1.8:
                    # Tiny filled circular/square CAD dash-dot (e.g. 0.6pt 10-gon dot in --- ● ● ● ---)
                    # Use rotation-invariant circumscribed diameter (not PCA axis of isotropic n-gon).
                    diam = 2.0 * float(np.hypot(d[:, 0], d[:, 1]).max())
                    cl = np.array([[ctr[0], ctr[1], ctr[0], ctr[1]]], dtype=np.float64)
                    w_est = max(0.1, diam)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_fg = len(fg_idx)
    if attrs is None:
        z = np.zeros(k_fg, dtype=bool)
        return np.zeros((k_fg, 3), np.float64), np.zeros(k_fg, np.float64), z, z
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
    cfill_k = fill_k & (eff_w_fg > 0)
    w_k = np.where(cfill_k, eff_w_fg, w_k)
    return rgb_k, w_k, fill_k, cfill_k


def _same_pen(
    a: np.ndarray,
    b: np.ndarray,
    cls_k: np.ndarray,
    rgb_k: np.ndarray,
    w_k: np.ndarray,
    fill_k: np.ndarray,
    check_pen: bool,
    cfill_k: np.ndarray | None = None,
) -> np.ndarray:
    ok = cls_k[a] == cls_k[b]
    if not check_pen or not ok.any():
        return ok
    same_f = fill_k[a] == fill_k[b]
    if cfill_k is not None:
        # Collapsed thin filled dashes (eff_w > 0) visually match same-RGB same-width strokes
        same_f = same_f | (cfill_k[a] & ~fill_k[b]) | (cfill_k[b] & ~fill_k[a])
    ok &= same_f
    if not ok.any():
        return ok
    drgb = np.abs(rgb_k[a] - rgb_k[b]).max(axis=1)
    ok &= drgb <= 0.08
    wa, wb = w_k[a], w_k[b]
    dw = np.abs(wa - wb)
    w_tol = np.maximum(0.09, 0.22 * np.minimum(wa, wb))
    w_ok = dw <= w_tol
    if cfill_k is not None:
        # Both filled, one collapsed (eff_w > 0) and one uncollapsed polygon (w == 0) of same RGB
        w_ok = w_ok | (fill_k[a] & fill_k[b] & ((wa == 0.0) | (wb == 0.0)))
    ok &= w_ok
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
    same_cls_direct_touch: bool = False,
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
        s_zero = s_fg[~nz]
        o_zero = o_fg[~nz]
        s_fg, o_fg, dv, sl = s_fg[nz], o_fg[nz], dv[nz], sl[nz]
    else:
        s_zero = np.zeros((0, 4), np.float64)
        o_zero = np.zeros(0, np.int64)
        dv = np.zeros((0, 2), np.float64)
        sl = np.zeros(0, np.float64)

    if not len(s_fg):
        out[fg_idx] = np.arange(k_fg, dtype=np.int64)
        return out

    cls_k = cls[fg_idx]
    multi_cls = len(np.unique(cls_k)) > 1
    rgb_k, w_k, fill_k, cfill_k = _extract_visual_pen(attrs, n, fg_idx, eff_w_fg)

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
            same_p = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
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
                int(cls_k[i]), int(fill_k[i] and not cfill_k[i]),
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
            ok = _same_pen(oa, ob, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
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
        ok = _same_pen(oa, ob, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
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
            ((dist <= 6.5) & (max_seg <= 3.0))
            | ((dist <= 8.0) & (dist <= 2.4 * max_seg + 2.0))
            | ((dist > 8.0) & (dist <= 12.0) & (dist <= 2.0 * max_seg + 2.5))
            | ((dist > 12.0) & (min_seg >= 2.5) & (dist <= 1.8 * max_seg + 4.0))
        ) & (~((dist > 8.0) & (max_seg > 50.0) & (min_seg <= 15.0)))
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

    # 1c. Dot-confirmed dash-dot-dot-dot gaps (e.g. ISO 51pt dash / 51pt gap containing 2-3 CAD dots ● ● ●):
    #     Only runs when foreground zero-length / tiny-filled dots exist, and ONLY bridges a collinear pair
    #     when >=1 same-pen foreground dot sits strictly inside the gap — impossible on wall gaps.
    if long_gap and len(o_zero):
        q_dot_l = free_ep[sl[p_seg[free_ep]] >= 2.5]
        dg_hi = max(float(max_dash_gap), 62.0)
        dg_res = _find_collinear_gaps(q_dot_l, short_cut, dg_hi, True)
        if dg_res is not None:
            dp0, dp1, dsa, dsb, dgd = dg_res
            z_pts_all = 0.5 * (s_zero[:, :2] + s_zero[:, 2:4])
            u_zown, u_zidx = np.unique(o_zero, return_index=True)
            z_xy = z_pts_all[u_zidx]
            z_tree = cKDTree(z_xy)
            mids_d = 0.5 * (pts[dp0] + pts[dp1])
            keep_dot = np.zeros(len(dsa), dtype=bool)
            for idx_d in range(len(dsa)):
                d_val = float(dgd[idx_d])
                cand_z = z_tree.query_ball_point(mids_d[idx_d], r=0.5 * d_val + 1.5)
                if not cand_z:
                    continue
                cz = np.asarray(cand_z, np.int64)
                oa_d = np.full(len(cz), int(o_fg[dsa[idx_d]]), np.int64)
                oz_d = u_zown[cz]
                ok_dz = (cls_k[oa_d] == cls_k[oz_d])
                if check_pen:
                    ok_dz &= np.abs(rgb_k[oa_d] - rgb_k[oz_d]).max(axis=1) <= 0.08
                    ok_dz &= (w_k[oz_d] == 0.0) | (w_k[oa_d] == 0.0) | (w_k[oz_d] <= w_k[oa_d] + 0.35)
                if not ok_dz.any():
                    continue
                cz = cz[ok_dz]
                p_start = pts[dp0[idx_d]]
                g_dir = (pts[dp1[idx_d]] - p_start) / max(d_val, 1e-6)
                rel = z_xy[cz] - p_start
                t_a = rel @ g_dir
                p_a = np.abs(rel[:, 0] * g_dir[1] - rel[:, 1] * g_dir[0])
                w_md = max(float(w_k[o_fg[dsa[idx_d]]]), float(w_k[o_fg[dsb[idx_d]]]))
                ptol = max(1.5, 0.75 * w_md + 0.5)
                if ((t_a >= 0.08 * d_val) & (t_a <= 0.92 * d_val) & (p_a <= ptol)).any():
                    keep_dot[idx_d] = True
            if keep_dot.any():
                run_a.append(dsa[keep_dot])
                run_b.append(dsb[keep_dot])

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
    def _build_virtual_runs(s_run: np.ndarray, n_r: int):
        ord_r_ = np.argsort(s_run, kind="stable")
        r_cnt_ = np.bincount(s_run, minlength=n_r)
        r_off_ = np.zeros(n_r + 1, np.int64)
        np.cumsum(r_cnt_, out=r_off_[1:])

        vseg_ = np.zeros((n_r, 4), np.float64)
        vdir_ = np.zeros((n_r, 2), np.float64)
        vspan_ = np.zeros(n_r, np.float64)
        r_kind_ = np.zeros(n_r, np.int8)   # 0=neutral/short, 1=solid, 2=dashed/dash-dot
        r_dash_ = np.zeros(n_r, np.float64)
        r_gap_ = np.zeros(n_r, np.float64)
        r_own_ = np.zeros(n_r, np.int64)
        r_reach_ = np.full(n_r, solid_touch_tol, np.float64)
        r_ngaps_ = np.zeros(n_r, np.int64)
        r_dense_dash_ = np.zeros(n_r, dtype=bool)

        sing_r_ = np.flatnonzero(r_cnt_ == 1)
        if len(sing_r_):
            s_s = ord_r_[r_off_[sing_r_]]
            vseg_[sing_r_] = s_fg[s_s]
            vdir_[sing_r_] = u[s_s]
            vspan_[sing_r_] = sl[s_s]
            r_own_[sing_r_] = o_fg[s_s]
            r_dash_[sing_r_] = sl[s_s]
            r_kind_[sing_r_] = np.where(sl[s_s] > 20.0, 1, 0)
            r_reach_[sing_r_] = np.where(sl[s_s] > 20.0, solid_touch_tol, 5.5)

        for r in np.flatnonzero(r_cnt_ > 1).tolist():
            sids = ord_r_[r_off_[r]:r_off_[r + 1]]
            r_own_[r] = o_fg[sids[0]]
            ss = s_fg[sids]
            ls = sl[sids]
            u0 = u[sids[int(np.argmax(ls))]]
            rpts = np.vstack([ss[:, :2], ss[:, 2:4]])
            ctr = rpts.mean(0)
            ts = (rpts - ctr) @ u0
            t_min, t_max = float(ts.min()), float(ts.max())
            p_lo = ctr + u0 * t_min
            p_hi = ctr + u0 * t_max
            vseg_[r] = [p_lo[0], p_lo[1], p_hi[0], p_hi[1]]
            vdir_[r] = u0
            span = max(t_max - t_min, 1e-6)
            vspan_[r] = span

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
            r_ngaps_[r] = n_g
            ink_ratio = float(dashes_a.sum()) / span
            ref_d = float(np.quantile(dashes_a, 0.85))
            maj_d = dashes_a[dashes_a >= 0.35 * ref_d]
            dash_l = float(np.quantile(maj_d, 0.75)) if len(maj_d) else ref_d
            med_g = float(np.median(gaps_a)) if n_g else 0.0
            r_dash_[r] = dash_l
            r_gap_[r] = med_g

            if n_g == 0:
                r_kind_[r] = 1 if span > 20.0 else 0
                r_reach_[r] = solid_touch_tol if span > 20.0 else 5.5
            elif ink_ratio >= 0.88 and float(dashes_a.min()) >= 25.0:
                r_kind_[r] = 1
                r_reach_[r] = solid_touch_tol
            else:
                r_kind_[r] = 2
                r_reach_[r] = min(float(max_dash_gap), max(solid_touch_tol, 1.75 * med_g + 1.5))
                gap_reg = (float(np.quantile(gaps_a, 0.90)) / max(float(np.quantile(gaps_a, 0.10)), 0.3) <= 2.4) if n_g >= 3 else False
                if n_g >= 3 and gap_reg and dash_l <= 15.0 and ink_ratio <= 0.78 and med_g >= 0.25 * dash_l:
                    r_dense_dash_[r] = True
        return vseg_, vdir_, vspan_, r_kind_, r_dash_, r_gap_, r_own_, r_reach_, r_ngaps_, r_dense_dash_

    vseg, vdir, vspan, r_kind, r_dash, r_gap, r_own, r_reach, r_ngaps, r_dense_dash = _build_virtual_runs(seg_run, n_runs)

    # Step 2b: Bridge inline-text gaps (<= max_dash_gap) between collinear already-verified dashed/dash-dot runs
    # (r_kind == 2, vspan >= 8 pt). Fixes short-dash + tiny-dot + inline-text pipes (--- · · --- HW --- · · ---)
    # where individual 0.4..1.5pt dots sit at run ends and 8.5pt dashes alone fail the single-dash gap cap,
    # while leaving unbroken solid pipes (r_kind == 1) 100% untouched.
    if long_gap and max_dash_gap > short_cut and n_runs >= 2:
        dr_ids = np.flatnonzero((r_kind == 2) & (vspan >= 8.0))
        if len(dr_ids) >= 2:
            # Map run endpoint -> whether any original segment endpoint near it is a 90-deg solid corner
            d_vep = np.vstack([vseg[dr_ids, :2], vseg[dr_ids, 2:4]])
            d_r = np.r_[dr_ids, dr_ids]
            d_out = np.vstack([-vdir[dr_ids], vdir[dr_ids]])
            d_tree = cKDTree(d_vep)
            k_q = min(16, len(d_vep))
            dd_d, ii_d = d_tree.query(d_vep, k=k_q, distance_upper_bound=float(max_dash_gap))
            if dd_d.ndim == 1:
                dd_d, ii_d = dd_d[:, None], ii_d[:, None]
            val_d = (dd_d > 0.4) & np.isfinite(dd_d) & (ii_d < len(d_vep))
            if val_d.any():
                ri_d, ci_d = np.nonzero(val_d)
                q0, q1 = ri_d, ii_d[ri_d, ci_d]
                ra_d, rb_d = d_r[q0], d_r[q1]
                neq_d = ra_d != rb_d
                if neq_d.any():
                    q0, q1, ra_d, rb_d = q0[neq_d], q1[neq_d], ra_d[neq_d], rb_d[neq_d]
                    dist_d = dd_d[ri_d[neq_d], ci_d[neq_d]]
                    oa_d, ob_d = r_own[ra_d], r_own[rb_d]
                    ok_d = _same_pen(oa_d, ob_d, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
                    if ok_d.any():
                        q0, q1, ra_d, rb_d, dist_d, oa_d, ob_d = (
                            q0[ok_d], q1[ok_d], ra_d[ok_d], rb_d[ok_d], dist_d[ok_d], oa_d[ok_d], ob_d[ok_d]
                        )
                        v_d = d_vep[q1] - d_vep[q0]
                        vu_d = v_d / dist_d[:, None]
                        fwd0_d = (d_out[q0] * vu_d).sum(1)
                        fwd1_d = (d_out[q1] * (-vu_d)).sum(1)
                        cab_d = np.abs((vdir[ra_d] * vdir[rb_d]).sum(1))
                        perp_d = np.abs(vdir[ra_d, 0] * v_d[:, 1] - vdir[ra_d, 1] * v_d[:, 0])
                        w_md = np.maximum(w_k[oa_d], w_k[ob_d])
                        side_td = np.maximum(0.90, 0.5 * w_md + 0.45)
                        d_rat = np.maximum(r_dash[ra_d], r_dash[rb_d]) / np.maximum(np.minimum(r_dash[ra_d], r_dash[rb_d]), 0.5)
                        g_rat = np.maximum(r_gap[ra_d], r_gap[rb_d]) / np.maximum(np.minimum(r_gap[ra_d], r_gap[rb_d]), 0.5)
                        max_sp = np.maximum(vspan[ra_d], vspan[rb_d])
                        good_d = (
                            (fwd0_d >= 0.990) & (fwd1_d >= 0.990) & (cab_d >= 0.994) & (perp_d <= side_td)
                            & (d_rat <= 2.8) & (g_rat <= 3.0) & (dist_d <= 2.2 * max_sp + 4.0)
                        )
                        if good_d.any():
                            q0, q1, ra_d, rb_d, dist_d = q0[good_d], q1[good_d], ra_d[good_d], rb_d[good_d], dist_d[good_d]
                            ord_dd = np.lexsort((dist_d, q0))
                            q0, q1, ra_d, rb_d, dist_d = q0[ord_dd], q1[ord_dd], ra_d[ord_dd], rb_d[ord_dd], dist_d[ord_dd]
                            fst_d = np.empty(len(q0), dtype=bool)
                            fst_d[0] = True
                            if len(q0) > 1:
                                fst_d[1:] = q0[1:] != q0[:-1]
                            ra_d, rb_d, dist_d = ra_d[fst_d], rb_d[fst_d], dist_d[fst_d]
                            # Chain-level periodic inline-text calibration on gaps > short_cut (mirrors Step 1b),
                            # so unrelated distant collinear runs never pollute q10/q90.
                            keep_d = dist_d <= short_cut
                            long_m = dist_d > short_cut
                            if long_m.any():
                                l_idx = np.flatnonzero(long_m)
                                la, lb, ld = ra_d[l_idx], rb_d[l_idx], dist_d[l_idx]
                                # Deduplicate undirected run pairs (keeping min gap)
                                u_a = np.minimum(la, lb)
                                u_b = np.maximum(la, lb)
                                ord_u = np.lexsort((ld, u_b, u_a))
                                u_a, u_b, ld_u = u_a[ord_u], u_b[ord_u], ld[ord_u]
                                uniq_u = np.ones(len(u_a), dtype=bool)
                                if len(u_a) > 1:
                                    uniq_u[1:] = (u_a[1:] != u_a[:-1]) | (u_b[1:] != u_b[:-1])
                                u_a, u_b, ld_u = u_a[uniq_u], u_b[uniq_u], ld_u[uniq_u]
                                n_ch, ch_id = connected_components(
                                    coo_matrix((np.ones(len(u_a)), (u_a, u_b)), shape=(n_runs, n_runs)), directed=False
                                )
                                ch_gaps: dict[int, list[float]] = {}
                                ch_pen: dict[int, tuple[int, int, int, int, int, int]] = {}
                                for a_r, gd_v in zip(u_a.tolist(), ld_u.tolist()):
                                    cid_c = int(ch_id[a_r])
                                    ch_gaps.setdefault(cid_c, []).append(gd_v)
                                    if cid_c not in ch_pen:
                                        ch_pen[cid_c] = pen_key[int(r_own[a_r])]
                                verified_ch: set[int] = set()
                                pen_ig: dict[tuple[int, int, int, int, int, int], list[float]] = {}
                                for cid_c, gs in ch_gaps.items():
                                    if len(gs) >= 2:
                                        ga = np.asarray(gs, np.float64)
                                        q10, q90 = float(np.quantile(ga, 0.10)), float(np.quantile(ga, 0.90))
                                        if q90 / max(q10, 0.5) <= 2.2:
                                            verified_ch.add(cid_c)
                                            pen_ig.setdefault(ch_pen[cid_c], []).extend(gs)
                                pen_ig_lim = {
                                    pk: min(float(max_dash_gap), max(float(np.quantile(gs, 0.90)) * 1.4 + 4.0, float(np.median(gs)) * 1.7 + 4.0))
                                    for pk, gs in pen_ig.items()
                                    if len(gs) >= 2
                                }
                                for orig_i, a_r, gd_v in zip(l_idx.tolist(), la.tolist(), ld.tolist()):
                                    if int(ch_id[a_r]) in verified_ch:
                                        keep_d[orig_i] = True
                                    else:
                                        lim_v = pen_ig_lim.get(pen_key[int(r_own[a_r])])
                                        if lim_v is not None and gd_v <= lim_v:
                                            keep_d[orig_i] = True
                            if keep_d.any():
                                ma, mb = ra_d[keep_d], rb_d[keep_d]
                                n_runs_new, r_map = connected_components(
                                    coo_matrix((np.ones(len(ma)), (ma, mb)), shape=(n_runs, n_runs)), directed=False
                                )
                                if n_runs_new < n_runs:
                                    seg_run = r_map[seg_run]
                                    n_runs = n_runs_new
                                    vseg, vdir, vspan, r_kind, r_dash, r_gap, r_own, r_reach, r_ngaps, r_dense_dash = _build_virtual_runs(seg_run, n_runs)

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
            if same_cls_direct_touch:
                # Within an already human-separated pipe system (e.g. Data Studio line1..line10),
                # direct physical touches unify stroke<->fill ribbons & diameter reducers of the same color.
                ok = cls_k[oa_c] == cls_k[ob_c]
                if check_pen:
                    ok &= np.max(np.abs(rgb_k[oa_c] - rgb_k[ob_c]), axis=1) <= 0.12
            else:
                ok = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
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
                if same_cls_direct_touch:
                    pen_eq = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
                    touch_ab = np.where(pen_eq, touch_ab, np.minimum(1.5, touch_ab))
                ua, ub = u[sa_c], u[sb_c]
                cos_ab = np.abs((ua * ub).sum(1))
                perp_ab = np.abs(ua[:, 0] * d_vec[:, 1] - ua[:, 1] * d_vec[:, 0])
                side_t = np.maximum(0.75, 0.5 * w_m + 0.35)
                hit = (d_pt <= touch_ab) & ((cos_ab < 0.95) | (d_pt <= 0.6) | (perp_ab <= side_t))
                if hit.any():
                    if same_cls_direct_touch:
                        core_edges.extend(zip(ra_c[hit].tolist(), rb_c[hit].tolist()))
                    else:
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
            ok = _same_pen(oa_c, ob_c, cls_k, rgb_k, w_k, fill_k, check_pen, cfill_k)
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
        if (not same_cls_direct_touch) and (
            (comp_pure_solid[rx] and comp_dense_dash[ry]) or (comp_dense_dash[rx] and comp_pure_solid[ry])
        ):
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
    # Attach zero-length CAD dash-dot / dash-dot-dot points (L <= 1e-6) to their parent same-pen pipe virtual run
    if len(miss) and len(o_zero):
        miss_mask = np.zeros(k_fg, dtype=bool)
        miss_mask[miss] = True
        zm = miss_mask[o_zero]
        if zm.any():
            z_own = o_zero[zm]
            z_pts = 0.5 * (s_zero[zm, :2] + s_zero[zm, 2:4])
            # Deduplicate to one representative point per missing shape
            u_own, u_idx = np.unique(z_own, return_index=True)
            z_pts = z_pts[u_idx]
            z_qi, z_ri = rtree.query(shapely.points(z_pts), predicate=None)
            if len(z_qi):
                oa_z = u_own[z_qi]
                ob_z = r_own[z_ri]
                ok_z = cls_k[oa_z] == cls_k[ob_z]
                if check_pen:
                    ok_z &= np.abs(rgb_k[oa_z] - rgb_k[ob_z]).max(axis=1) <= 0.08
                    ok_z &= (w_k[oa_z] == 0.0) | (w_k[ob_z] == 0.0) | (w_k[oa_z] <= w_k[ob_z] + 0.35)
                if ok_z.any():
                    z_qi, z_ri, oa_z, ob_z = z_qi[ok_z], z_ri[ok_z], oa_z[ok_z], ob_z[ok_z]
                    p_z = z_pts[z_qi]
                    b0_z = vseg[z_ri, :2]
                    ub_z = vdir[z_ri]
                    rel_z = p_z - b0_z
                    t_along = (rel_z * ub_z).sum(1)
                    perp_z = np.abs(rel_z[:, 0] * ub_z[:, 1] - rel_z[:, 1] * ub_z[:, 0])
                    w_mz = np.maximum(w_k[oa_z], w_k[ob_z])
                    perp_tol = np.maximum(1.5, 0.75 * w_mz + 0.5)
                    end_ext = np.where(r_kind[z_ri] == 2, np.minimum(18.0, r_reach[z_ri]), 2.0)
                    on_run = (perp_z <= perp_tol) & (t_along >= -end_ext) & (t_along <= vspan[z_ri] + end_ext)
                    if on_run.any():
                        z_qi, z_ri, oa_z = z_qi[on_run], z_ri[on_run], oa_z[on_run]
                        perp_ok = perp_z[on_run]
                        t_ok = t_along[on_run]
                        out_d = np.maximum(0.0, np.maximum(-t_ok, t_ok - vspan[z_ri]))
                        score_z = perp_ok + 0.5 * out_d
                        ord_z = np.lexsort((score_z, z_qi))
                        z_qi, z_ri, oa_z = z_qi[ord_z], z_ri[ord_z], oa_z[ord_z]
                        first_z = np.empty(len(z_qi), dtype=bool)
                        first_z[0] = True
                        if len(z_qi) > 1:
                            first_z[1:] = z_qi[1:] != z_qi[:-1]
                        shape_root[oa_z[first_z]] = roots_run[z_ri[first_z]]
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
