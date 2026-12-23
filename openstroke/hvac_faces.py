"""OpenStroke28 post-processing of its own (F148): HVAC objects from the stroke model's picks, without AI_Takeoff's logic and without layers.

The picked strokes are thickened by GAP and unioned; every closed hole of that ink is a face (a region the strokes enclose; an arc and a joint
line that end ~1 pt apart still close). Each face grows back by GAP to the strokes' centre lines and is described by its shape (size, how
rectangular, corners, share of its outline on curved strokes, ...). A classifier fitted on the GT train pages (faces of the GT strokes matched
to the GT objects) names it Duct / Elbow / Elbow vuông / Concentric Reducer / Eccentric Reducer / Chân rẽ or drops it.

    faces = page_faces(segs, picked)                      # list of shapely Polygons
    X = face_features(faces, segs, picked, curved)        # (n, F) float
"""
from __future__ import annotations

import numpy as np

GAP = 0.6
MIN_AREA = 1.0
FEATURES = (
    # Original 16 single-face geometric descriptors (keep exact order for back-compat)
    "log_area", "log_long", "log_short", "aspect", "rect_fill", "hull_fill", "corners", "arc_share", "log_perimeter",
    "compact", "n_strokes", "log_ink_inside", "touch_faces", "side_ratio", "skew_deg", "right_corners",
    # F225: 14 pure-geometry neighbourhood & T-junction topology descriptors (separates Chân rẽ vs Reducer vs Duct vs none)
    "nb_shared_cnt", "shared_frac", "nb_collinear_cnt", "nb_ortho_cnt", "nb_t_side_cnt", "nb_t_side_max_ratio",
    "nb_end_match_cnt", "nb_width_ratio_diff", "nb_max_area_ratio", "nb_min_area_ratio", "max_shared_short_ratio",
    "cusp_cnt", "par_gap_deg", "stroke_cov_frac",
    # F245 (v7): 11 physical CAD topology & all-stroke interior-symbol descriptors (0 PDF layers)
    "nb_edge_overhang_max", "nb_edge_overhang_min", "end_caps_touched",
    "wide_end_overhang", "narrow_end_touched", "coaxial_ends",
    "nb_max_short_ratio", "nb_min_short_ratio",
    "all_ink_in_ratio", "has_v_crease", "free_end_unpicked_log",
    # F249 (v9): 4 pure per-face geometric interaction descriptors (zero page-constant features)
    "taper_strength", "ink_density_ratio", "nb_short_span_ratio", "hull_rect_gap",
)
FEATURES_41 = FEATURES[:41]
FEATURES_30 = FEATURES[:30]
MITRE = 1.5   # growing a face back: corners stay sharp up to 1.5 x GAP (a rectangle needs 1.41); tangent arc joints no longer grow
# 3 pt spikes (default limit 5), at most 0.9 pt (F152). A round join would cut every rectangle corner into two vertices.
RIGHT_TOL = 3.0   # degrees: a corner this close to 90 counts as right (a 10-degree reducer flank turns 95 / 85: not right)


def _chains(seg: np.ndarray, owner: np.ndarray):
    """Consecutive segments of one shape that meet end to start become one linestring (a bezier sampled into many segments is one
    curve): thickened segment by segment, every joint of a bend left a wedge notch that a face filled and then grew into a tooth (F152)."""
    import shapely

    if not len(seg):
        return np.zeros(0, dtype=object)
    brk = np.r_[True, (owner[1:] != owner[:-1]) | (np.abs(seg[1:, :2] - seg[:-1, 2:]).max(1) > 1e-6)]
    start = np.flatnonzero(brk)
    end = np.r_[start[1:], len(seg)]
    n = end - start + 1                                    # points per chain
    chain = np.repeat(np.arange(len(start)), n)
    pts = np.empty((n.sum(), 2))
    first = np.r_[0, np.cumsum(n)[:-1]]
    k = np.arange(len(seg)) - np.repeat(start, end - start) + np.repeat(first, end - start)   # position of each segment's start point
    pts[k] = seg[:, :2]
    pts[first + n - 1] = seg[end - 1, 2:]
    return shapely.linestrings(pts, indices=chain)


TOUCH = 0.05   # pt: a vertex this close to another segment's body touches it (any vertex, not only free ends)
SNAP = 1.0   # pt: stroke ends this close are one node; an end this close to another stroke's body joins it there (a T)
BRIDGE_MAX = 15.0   # pt: open ends facing each other on one line this close are joined straight (F158)
CAP_MAX, CAP_PAR, CAP_PERP = 60.0, 0.9, 0.25   # pt; cos of the two end directions (parallel); |cos| connector vs direction (square)
END_MIN = 0.25   # pt: short dash stubs at T-junctions/collars (0.78-0.96 pt on MB TH4) still have open ends (F234; was 1.0)
CORNER_MAX, CORNER_COS = 4.5, 0.85   # pt along each ray to the meeting point; |cos| <= 0.85 covers 30-60 deg dashed reducer/branch corners (F234)
RAY_MAX = 3.5   # pt: forward ray T-extension from remaining open ends to meet a perpendicular wall/corner (closes dashed T-walls, F234)


def _merged_chains(chains, curved_chain: np.ndarray):
    """The picked ink as drawn, whatever item drew it: overlapping pieces dissolved (shapely.unary_union) and contiguous pieces joined
    (line_merge). F166: on a dashed duct, a second item drawing the same dashes again (whole or in part) made every dash end look joined to
    its copy, so the gaps were never bridged and the duct never closed. -> (chains, curved per chain: >= half its length on a curve)."""
    import shapely

    arr = np.asarray(list(chains), dtype=object)
    if len(arr) < 2:
        return arr, np.asarray(curved_chain, bool)
    merged = shapely.get_parts(shapely.line_merge(shapely.unary_union(arr)))
    mlen = shapely.length(merged)
    keep_m = mlen > 0
    merged = merged[keep_m]
    mlen = mlen[keep_m]
    cur = arr[np.asarray(curved_chain, bool)]
    if not len(cur) or not len(merged):
        return merged, np.zeros(len(merged), bool)
    # Index buffered curves with STRtree instead of intersecting every merged chain against one giant MultiPolygon
    cur_bufs = shapely.buffer(cur, 0.05)
    ctree = shapely.STRtree(cur_bufs)
    mi, ci = ctree.query(merged, predicate="intersects")
    on = np.zeros(len(merged), dtype=np.float64)
    if len(mi):
        order = np.argsort(mi, kind="quicksort")
        mi_s, ci_s = mi[order], ci[order]
        chg = np.flatnonzero(mi_s[1:] != mi_s[:-1]) + 1
        starts = np.r_[0, chg]
        ends = np.r_[chg, len(mi_s)]
        u_m = mi_s[starts]
        cnts = ends - starts
        single = cnts == 1
        if single.any():
            sm = u_m[single]
            sc = ci_s[starts[single]]
            on[sm] = shapely.length(shapely.intersection(merged[sm], cur_bufs[sc]))
        for idx in np.flatnonzero(~single):
            m_i = u_m[idx]
            local_band = shapely.union_all(cur_bufs[ci_s[starts[idx]:ends[idx]]])
            on[m_i] = float(shapely.length(shapely.intersection(merged[m_i], local_band)))
    return merged, on >= 0.5 * mlen


def _end_dir(xy: np.ndarray, at_start: bool, min_chord: float = 1.0) -> np.ndarray | None:
    """Robust outward unit direction at chain endpoint: walk inward up to ``min_chord`` skipping < 0.25 pt CAD micro-segments
    without crossing sharp (> ~30 deg) corners or overshooting curved polyline chords (F234)."""
    pts = xy if at_start else xy[::-1]
    a = pts[0]
    ref_u: np.ndarray | None = None
    best_u: np.ndarray | None = None
    best_n = 0.0
    for k in range(1, len(pts)):
        sv = pts[k - 1] - pts[k]
        sn = float(np.hypot(sv[0], sv[1]))
        if sn <= 1e-9:
            continue
        su = sv / sn
        if ref_u is None:
            if sn >= 0.25:
                ref_u = su
        else:
            dot_ref = float(su @ ref_u)
            if dot_ref < 0.85:
                break   # do not cross a sharp corner (e.g. 0.8 pt dash stub merged with a 90-deg end wall)
            if best_u is not None and best_n >= 0.50 and dot_ref < 0.996:
                break   # already have a clean >= 0.50 pt tip chord on a curved polyline: do not overshoot onto next arc segment
        d = a - pts[k]
        n = float(np.hypot(d[0], d[1]))
        if n > 1e-9:
            if ref_u is not None and n > min_chord and best_n < min_chord:
                # Clamp along segment (pts[k-1] -> pts[k]) to min_chord so tight polyline arcs never overshoot 2-3x
                t = min(1.0, max(0.0, min_chord - best_n) / sn)
                q = pts[k - 1] + t * (pts[k] - pts[k - 1])
                dc = a - q
                nc = float(np.hypot(dc[0], dc[1]))
                if nc > 1e-9:
                    return dc / nc
            best_u = d / n
            best_n = n
            if n >= min_chord and ref_u is not None:
                return best_u
    return best_u


def _is_smooth_curve_end(xy: np.ndarray, at_start: bool, max_walk: float = 12.0) -> bool:
    """True if the polyline within ``max_walk`` of the endpoint bends smoothly along a circular/Bezier arc
    (>= 2 consecutive same-sign smooth turns totaling >= 6 deg, without crossing a sharp corner).

    Detects CAD polyline-exported arcs (``'l'`` ops with ``op_counts[:, 1] == 0``) so curved dash bridging
    works identically whether a PDF exports arcs as Beziers or discretized polylines."""
    if len(xy) < 4:
        return False
    pts = xy if at_start else xy[::-1]
    prev_u: np.ndarray | None = None
    walked = 0.0
    sign = 0
    turns = 0
    tot_ang = 0.0
    for k in range(1, min(len(pts), 10)):
        sv = pts[k - 1] - pts[k]
        sn = float(np.hypot(sv[0], sv[1]))
        if sn < 0.25:
            continue
        walked += sn
        su = sv / sn
        if prev_u is not None:
            dot = float(prev_u @ su)
            if dot < 0.85:
                break
            if dot < 0.9994:
                cross = float(prev_u[0] * su[1] - prev_u[1] * su[0])
                s_k = 1 if cross > 0.0 else (-1 if cross < 0.0 else 0)
                if s_k == 0:
                    continue
                if sign == 0:
                    sign = s_k
                elif s_k != sign:
                    return False
                turns += 1
                tot_ang += float(np.degrees(np.arccos(max(-1.0, min(1.0, dot)))))
        prev_u = su
        if walked >= max_walk:
            break
    return turns >= 2 and tot_ang >= 6.0


def _caps(chains, curved_chain: np.ndarray, *, already_merged: bool = False):
    """Virtual closing segments for open ends (F153 / F166 / F234 A5 / F245 v7):
      1. Collinear & circular-arc curved dash bridges (twin-dash safe, up to 12.5 pt curved with arc symmetry + crossing guard);
      2. Curved elbow & strict parallel straight open-ended duct virtual end caps;
      3. Angled corner ray intersections (up to CORNER_MAX, |cos| <= CORNER_COS for 30-60 deg dashed fittings);
      4. Forward ray T-extensions (up to RAY_MAX) from remaining open ends onto a perpendicular wall/corner."""
    import shapely
    from scipy.spatial import cKDTree

    if already_merged:
        chains = np.asarray(chains, dtype=object)
        curved_chain = np.asarray(curved_chain, dtype=bool)
    else:
        chains, curved_chain = _merged_chains(chains, curved_chain)
    if not len(chains):
        return []
    n_chains = len(chains)
    clens = shapely.length(chains)
    # F272 (v19): Require real geometric sagitta (>= 0.15 pt off chord) for a chain to count as curved in Step 2,
    # so degenerate straight Bezier flex-duct lines (sagitta == 0.00 pt) are never mistaken for open curved Elbows!
    really_curved = np.zeros(n_chains, dtype=bool)

    coords_all, c_idx = shapely.get_coordinates(chains, return_index=True)
    if not len(c_idx):
        return []
    chg = np.flatnonzero(c_idx[1:] != c_idx[:-1]) + 1
    c_starts = np.r_[0, chg]
    c_ends = np.r_[chg, len(c_idx)]
    c_npts = c_ends - c_starts
    c_id_of_grp = c_idx[c_starts]

    is_2pt = c_npts == 2
    c_is2 = np.zeros(n_chains, dtype=bool)
    c_dir2 = np.zeros((n_chains, 2), dtype=np.float64)
    c_p0_2 = np.zeros((n_chains, 2), dtype=np.float64)
    c_p1_2 = np.zeros((n_chains, 2), dtype=np.float64)
    if is_2pt.any():
        g2 = np.flatnonzero(is_2pt)
        cid2 = c_id_of_grp[g2]
        st2 = c_starts[g2]
        p0_2 = coords_all[st2]
        p1_2 = coords_all[st2 + 1]
        dv2 = p1_2 - p0_2
        dn2 = np.hypot(dv2[:, 0], dv2[:, 1])
        ok2 = dn2 > 1e-9
        cid2_ok = cid2[ok2]
        c_is2[cid2_ok] = True
        c_dir2[cid2_ok] = dv2[ok2] / dn2[ok2, None]
        c_p0_2[cid2_ok] = p0_2[ok2]
        c_p1_2[cid2_ok] = p1_2[ok2]

    cid_to_se: dict[int, tuple[int, int]] = {}
    for g_k in np.flatnonzero(~is_2pt).tolist():
        cid_to_se[int(c_id_of_grp[g_k])] = (int(c_starts[g_k]), int(c_ends[g_k]))

    ge_min = clens >= END_MIN
    c2_use = np.flatnonzero(c_is2 & ge_min)
    c_multi = np.flatnonzero((~c_is2) & ge_min)

    pts_l: list[np.ndarray] = []
    oth_l: list[np.ndarray] = []
    dir_l: list[np.ndarray] = []
    own_l: list[np.ndarray] = []
    cln_l: list[np.ndarray] = []
    ec_l: list[np.ndarray] = []
    end_l: list[np.ndarray] = []
    if len(c2_use):
        n2 = len(c2_use)
        pts_l.extend([c_p0_2[c2_use], c_p1_2[c2_use]])
        oth_l.extend([c_p1_2[c2_use], c_p0_2[c2_use]])
        dir_l.extend([-c_dir2[c2_use], c_dir2[c2_use]])
        own_l.extend([c2_use, c2_use])
        cln_l.extend([clens[c2_use], clens[c2_use]])
        ec_l.extend([curved_chain[c2_use], curved_chain[c2_use]])
        end_l.extend([np.zeros(n2, dtype=np.int8), np.ones(n2, dtype=np.int8)])

    m_pts, m_oth, m_dir, m_own, m_cln, m_ec, m_end = [], [], [], [], [], [], []
    for i in c_multi.tolist():
        se = cid_to_se.get(i)
        if se is None:
            continue
        xy = coords_all[se[0]:se[1]]
        if len(xy) < 2:
            continue
        if curved_chain[i] and len(xy) >= 3:
            ch_v = xy[-1] - xy[0]
            ch_l = float(np.hypot(ch_v[0], ch_v[1]))
            if ch_l > 1e-6:
                dev = np.max(np.abs((-ch_v[1] * (xy[1:-1, 0] - xy[0, 0]) + ch_v[0] * (xy[1:-1, 1] - xy[0, 1])) / ch_l))
                if float(dev) >= 0.15:
                    really_curved[i] = True
            elif float(clens[i]) >= 1.0:
                really_curved[i] = True
        for end_k, at_start in ((0, True), (1, False)):
            a = xy[0] if at_start else xy[-1]
            oth = xy[-1] if at_start else xy[0]
            u = _end_dir(xy, at_start, min_chord=1.0)
            if u is not None:
                is_ec = bool(curved_chain[i]) or (len(xy) >= 4 and _is_smooth_curve_end(xy, at_start))
                m_pts.append(a); m_oth.append(oth); m_dir.append(u); m_own.append(i)
                m_cln.append(float(clens[i])); m_ec.append(is_ec); m_end.append(end_k)
    if m_pts:
        pts_l.append(np.asarray(m_pts, dtype=np.float64))
        oth_l.append(np.asarray(m_oth, dtype=np.float64))
        dir_l.append(np.asarray(m_dir, dtype=np.float64))
        own_l.append(np.asarray(m_own, dtype=np.int64))
        cln_l.append(np.asarray(m_cln, dtype=np.float64))
        ec_l.append(np.asarray(m_ec, dtype=bool))
        end_l.append(np.asarray(m_end, dtype=np.int8))
    if not pts_l:
        return []
    pts = np.vstack(pts_l)
    if len(pts) < 2:
        return []
    other_pts = np.vstack(oth_l)
    dirs = np.vstack(dir_l)
    owner = np.concatenate(own_l)
    clen_ep = np.concatenate(cln_l)
    ep_curved = np.concatenate(ec_l)
    ep_end = np.concatenate(end_l)
    # Restore exact deterministic chain-index + (start, end) order so all downstream tie-breaks match bit-for-bit.
    ep_ord = np.lexsort((ep_end, owner))
    pts = pts[ep_ord]
    other_pts = other_pts[ep_ord]
    dirs = dirs[ep_ord]
    owner = owner[ep_ord]
    clen_ep = clen_ep[ep_ord]
    ep_curved = ep_curved[ep_ord]

    # Only ends touching no other stroke are open; for short stubs (< 2 pt) scale snap so the stub's own root wall
    # never marks its free tip touched, ignore parallel twin dashes ending at the same gap (F245 v7), and track
    # short dashes only touched by an orthogonal crossing wall (F234).
    tree = shapely.STRtree(chains)
    pt_geoms = shapely.points(pts)
    pi, li = tree.query(pt_geoms, predicate="dwithin", distance=SNAP)
    touched = np.zeros(len(pts), bool)
    touched_ortho = np.zeros(len(pts), bool)
    if len(pi):
        # Ignore self-owner and tiny < 0.35 pt perpendicular CAD tick marks / corner dots attached to dash tips
        keep_h = (li != owner[pi]) & (clens[li] >= 0.35)
        pi_h, li_h = pi[keep_h], li[keep_h]
        if len(pi_h):
            dists = shapely.distance(pt_geoms[pi_h], chains[li_h])
            eff = np.where(clen_ep[pi_h] < 2.0, np.minimum(SNAP, 0.45 * clen_ep[pi_h]), SNAP)
            ok_d = dists <= eff
            if ok_d.any():
                pi_h, li_h, dists = pi_h[ok_d], li_h[ok_d], dists[ok_d]
                is2_hit = c_is2[li_h]
                dp_all = np.zeros(len(pi_h), dtype=np.float64)
                skip_twin = np.zeros(len(pi_h), dtype=bool)
                if is2_hit.any():
                    idx2 = np.flatnonzero(is2_hit)
                    p2 = pi_h[idx2]
                    l2 = li_h[idx2]
                    dv2 = dists[idx2]
                    dp2 = np.abs(dirs[p2, 0] * c_dir2[l2, 0] + dirs[p2, 1] * c_dir2[l2, 1])
                    dp_all[idx2] = dp2
                    par2 = (dp2 >= 0.85) & (dv2 > 0.05)
                    if par2.any():
                        k2 = idx2[par2]
                        pk = pi_h[k2]
                        lk = li_h[k2]
                        dvk = dists[k2]
                        f0 = (c_p0_2[lk, 0] - pts[pk, 0]) * dirs[pk, 0] + (c_p0_2[lk, 1] - pts[pk, 1]) * dirs[pk, 1]
                        f1 = (c_p1_2[lk, 0] - pts[pk, 0]) * dirs[pk, 0] + (c_p1_2[lk, 1] - pts[pk, 1]) * dirs[pk, 1]
                        fwd_ok = np.maximum(f0, f1) <= 1.0
                        col_ok = (dvk > 0.25) & (
                            np.abs(-dirs[pk, 1] * (c_p0_2[lk, 0] - pts[pk, 0]) + dirs[pk, 0] * (c_p0_2[lk, 1] - pts[pk, 1])) <= 0.15
                        )
                        skip_twin[k2] = fwd_ok | col_ok
                for k_m in np.flatnonzero(~is2_hit).tolist():
                    p_i = int(pi_h[k_m])
                    l_i = int(li_h[k_m])
                    dv = float(dists[k_m])
                    se = cid_to_se.get(l_i)
                    if se is None or se[1] - se[0] < 2:
                        dp_all[k_m] = 1.0
                        continue
                    xy_l = coords_all[se[0]:se[1]]
                    sa, sb = xy_l[:-1], xy_l[1:]
                    mid = 0.5 * (sa + sb)
                    kn = int(np.argmin(np.hypot(mid[:, 0] - pts[p_i, 0], mid[:, 1] - pts[p_i, 1])))
                    vl = sb[kn] - sa[kn]
                    nl = float(np.hypot(vl[0], vl[1]))
                    dp = abs(float(dirs[p_i] @ (vl / nl))) if nl > 1e-6 else 0.0
                    dp_all[k_m] = dp
                    if dp >= 0.85 and dv > 0.05:
                        fwd = float(np.max((xy_l - pts[p_i]) @ dirs[p_i]))
                        if fwd <= 1.0:
                            skip_twin[k_m] = True
                            continue
                        if dv > 0.25 and abs(float(-dirs[p_i, 1] * (xy_l[0, 0] - pts[p_i, 0]) + dirs[p_i, 0] * (xy_l[0, 1] - pts[p_i, 1]))) <= 0.15:
                            skip_twin[k_m] = True
                            continue
                real_m = ~skip_twin
                if real_m.any():
                    non_ortho = np.zeros(len(pts), dtype=bool)
                    touched[pi_h[real_m]] = True
                    non_ortho[pi_h[real_m & (dp_all > 0.35)]] = True
                    touched_ortho = touched & (~non_ortho)

    open_idx = np.flatnonzero(~touched)
    bridge_idx = np.flatnonzero((~touched) | (touched_ortho & (clen_ep <= 16.0)))
    if len(bridge_idx) < 2 and len(open_idx) < 2:
        return []

    used: set[int] = set()
    out = []

    # 1. Collinear & smooth circular-arc curved dash bridges (F158 / F234 / F245 v7) — vectorized NumPy scoring
    curved_dash_max = 12.5
    if len(bridge_idx) >= 2:
        bp = cKDTree(pts[bridge_idx]).query_pairs(max(BRIDGE_MAX, curved_dash_max), output_type="ndarray")
        if len(bp):
            a = bridge_idx[bp[:, 0]]
            b = bridge_idx[bp[:, 1]]
            ok = (owner[a] != owner[b]) & ~(touched[a] & touched[b] & ((clen_ep[a] > 10.0) | (clen_ep[b] > 10.0)))
            a, b = a[ok], b[ok]
            if len(a):
                v = pts[b] - pts[a]
                dist = np.hypot(v[:, 0], v[:, 1])
                ok = dist >= 1e-6
                a, b, v, dist = a[ok], b[ok], v[ok], dist[ok]
            if len(a):
                u = v / dist[:, None]
                da, db_v = dirs[a], dirs[b]
                cos_ab = da[:, 0] * db_v[:, 0] + da[:, 1] * db_v[:, 1]
                ca = u[:, 0] * da[:, 0] + u[:, 1] * da[:, 1]
                cb = -(u[:, 0] * db_v[:, 0] + u[:, 1] * db_v[:, 1])
                perp_a = np.abs(v[:, 0] * (-da[:, 1]) + v[:, 1] * da[:, 0])
                perp_b = np.abs(v[:, 0] * (-db_v[:, 1]) + v[:, 1] * db_v[:, 0])
                str_ok = (
                    (dist <= BRIDGE_MAX) & (cos_ab <= -CAP_PAR) & (ca >= CAP_PAR) & (cb >= CAP_PAR)
                    & ~((np.maximum(perp_a, perp_b) > np.maximum(0.8, 0.25 * dist)) & (dist > 3.0))
                )
                cur_elig = (
                    (~str_ok) & (dist <= curved_dash_max) & ~(touched[a] & touched[b])
                    & ((clen_ep[a] <= 16.0) | ep_curved[a]) & ((clen_ep[b] <= 16.0) | ep_curved[b])
                )
                cross_a = da[:, 0] * u[:, 1] - da[:, 1] * u[:, 0]
                cross_b = u[:, 0] * (-db_v[:, 1]) - u[:, 1] * (-db_v[:, 0])
                min_xp = np.where((cos_ab <= -CAP_PAR) & (dist > 3.0), 0.0, -0.02)
                arc_sym = (
                    (cos_ab <= -0.50) & (ca >= 0.76) & (cb >= 0.76)
                    & ((cross_a * cross_b) >= min_xp)
                    & (np.abs(cross_a - cross_b) <= 0.25)
                )
                is_sjog = (cos_ab <= -CAP_PAR) & ((cross_a * cross_b) <= 0.0)
                ok_ang = np.where(
                    dist <= 4.5,
                    arc_sym | ((~is_sjog) & (cos_ab <= -0.60) & (ca >= 0.78) & (cb >= 0.78) & (~touched[a]) & (~touched[b])),
                    arc_sym,
                )
                cur_ok = cur_elig & ok_ang
                keep_b = str_ok | cur_ok
                if keep_b.any():
                    scores = np.where(str_ok, dist, dist + 0.6)
                    ka, kb, ks = a[keep_b], b[keep_b], scores[keep_b]
                    ord_b = np.lexsort((kb, ka, ks))
                    for ai_v, bi_v in zip(ka[ord_b].tolist(), kb[ord_b].tolist()):
                        if ai_v in used or bi_v in used:
                            continue
                        seg_ab = shapely.LineString([pts[ai_v], pts[bi_v]])
                        if float(seg_ab.length) > 6.0:
                            hits_c = tree.query(seg_ab, predicate="crosses")
                            if any(int(c) != owner[ai_v] and int(c) != owner[bi_v] for c in hits_c):
                                continue
                        used |= {ai_v, bi_v}
                        out.append(seg_ab)

    # 2. Curved elbow + strict parallel straight open-ended duct virtual end caps (F153 / F157 / F245 v7 / F255 v11)
    # Filter remaining unused open endpoints BEFORE building otree (eliminates O(N^2) wasted pairs on micro-dashed pages!).
    rem_open = np.asarray([int(x) for x in open_idx if int(x) not in used], dtype=np.int64)
    otree = cKDTree(pts[rem_open]) if len(rem_open) >= 2 else None
    has_fwd_wall: set[int] = set()
    cand = []
    if otree is not None:
        # Map each endpoint index to its opposite endpoint on the same chain (for touched-root check)
        other_ep = np.full(len(pts), -1, dtype=np.int64)
        ep_by_own: dict[int, list[int]] = {}
        for k_e, o_e in enumerate(owner.tolist()):
            ep_by_own.setdefault(o_e, []).append(k_e)
        for elst in ep_by_own.values():
            if len(elst) == 2:
                other_ep[elst[0]] = elst[1]
                other_ep[elst[1]] = elst[0]

        def _has_collinear_cont(ep_idx: int) -> bool:
            """True if ``ep_idx`` meets another picked chain continuing collinearly (|dot| >= 0.85, len >= 2 pt),
            as on a real duct wall passing through a flange-less joint rather than a T-stem hanging off a collar."""
            own_e = int(owner[ep_idx])
            pt_e = shapely.Point(pts[ep_idx])
            d_e = dirs[ep_idx]
            for hc in tree.query(pt_e, predicate="dwithin", distance=SNAP):
                hc_i = int(hc)
                if hc_i == own_e:
                    continue
                ch = chains[hc_i]
                cl = float(clens[hc_i])
                if cl < 2.0:
                    continue
                s_pos = float(ch.project(pt_e))
                p0 = np.asarray(ch.interpolate(max(0.0, s_pos - 1.0)).coords[0])
                p1 = np.asarray(ch.interpolate(min(cl, s_pos + 1.0)).coords[0])
                tv = p1 - p0
                tl = float(np.hypot(tv[0], tv[1]))
                if tl > 1e-6 and abs(float((tv / tl) @ d_e)) >= 0.85:
                    return True
            return False

        def _is_empty_collar_gap(a_i: int, b_i: int, dist_ab: float) -> bool:
            """True when both chains' opposite ends are touched (e.g. hanging off 2 separate Chân rẽ collars),
            neither continues collinearly into a real duct wall, and the midpoint between those roots sits in
            empty air (> 1.0 pt from any picked chain)."""
            oa, ob = int(other_ep[a_i]), int(other_ep[b_i])
            if oa < 0 or ob < 0 or not (touched[oa] and touched[ob]):
                return False
            bl = float(np.hypot(*(other_pts[b_i] - other_pts[a_i])))
            if bl < 1.0 or bl > 1.35 * dist_ab:
                return False
            if _has_collinear_cont(oa) or _has_collinear_cont(ob):
                return False
            mid_pt = shapely.Point(0.5 * (other_pts[a_i] + other_pts[b_i]))
            hits_m = tree.query(mid_pt, predicate="dwithin", distance=1.0)
            return not any(int(c) != owner[a_i] and int(c) != owner[b_i] for c in hits_m)

        raw_str_ends: set[int] = set()
        raw_cand = []
        for ia, ib in otree.query_pairs(CAP_MAX):
            a, b = int(rem_open[ia]), int(rem_open[ib])
            if a in used or b in used or owner[a] == owner[b]:
                continue
            cur_a, cur_b = bool(really_curved[owner[a]]), bool(really_curved[owner[b]])
            is_cur = cur_a or cur_b
            v = pts[b] - pts[a]
            dist = float(np.hypot(v[0], v[1]))
            if dist < 1.0:
                continue
            u = v / dist
            if is_cur:
                if float(dirs[a] @ dirs[b]) < CAP_PAR:
                    continue
                if abs(float(u @ dirs[a])) > CAP_PERP or abs(float(u @ dirs[b])) > CAP_PERP:
                    continue
                oa_i, ob_i = int(other_ep[a]), int(other_ep[b])
                both_dead_stems = (
                    oa_i >= 0 and ob_i >= 0 and touched[oa_i] and touched[ob_i]
                    and (not _has_collinear_cont(oa_i)) and (not _has_collinear_cont(ob_i))
                )
                empty_roots = _is_empty_collar_gap(a, b, dist)
                if not (cur_a and cur_b):
                    if both_dead_stems and empty_roots:
                        continue
                else:
                    if min(clen_ep[a], clen_ep[b]) >= 8.0 and abs(clen_ep[a] - clen_ep[b]) <= 0.08 * dist:
                        if empty_roots:
                            continue
                raw_cand.append((dist, a, b, not (cur_a and cur_b)))
            else:
                if not (3.0 <= dist <= 32.0 and clen_ep[a] >= 6.0 and clen_ep[b] >= 6.0):
                    continue
                if float(dirs[a] @ dirs[b]) < 0.985:
                    continue
                if abs(float(u @ dirs[a])) > 0.12 or abs(float(u @ dirs[b])) > 0.12:
                    continue
                if _is_empty_collar_gap(a, b, dist):
                    continue
                raw_cand.append((dist + 2.0, a, b, True))
                raw_str_ends.add(a)
                raw_str_ends.add(b)
        if raw_str_ends and RAY_MAX > 0:
            se = np.asarray(sorted(raw_str_ends), dtype=np.int64)
            sp0, sd0 = pts[se], dirs[se]
            srays = shapely.linestrings(np.stack([sp0, sp0 + RAY_MAX * sd0], axis=1))
            sri, sci = tree.query(srays, predicate="intersects")
            if len(sri):
                ok_s = sci != owner[se[sri]]
                for rl in np.unique(sri[ok_s]).tolist():
                    has_fwd_wall.add(int(se[rl]))
        for item in raw_cand:
            if item[3] and (item[1] in has_fwd_wall or item[2] in has_fwd_wall):
                continue
            cand.append(item)
    for _, a, b, is_str in sorted(cand):
        if a in used or b in used:
            continue
        seg_ab = shapely.LineString([pts[a], pts[b]])
        if is_str:
            hits_c = tree.query(seg_ab, predicate="crosses")
            if any(int(c) != owner[a] and int(c) != owner[b] for c in hits_c):
                continue
        used |= {a, b}
        out.append(seg_ab)

    # 3. Corners (F166 / F234): two open ends whose forward rays meet within CORNER_MAX
    corners = []
    rem_open3 = np.asarray([int(x) for x in rem_open if int(x) not in used], dtype=np.int64)
    if CORNER_MAX > 0 and len(rem_open3) >= 2:
        otree3 = otree if len(rem_open3) == len(rem_open) else cKDTree(pts[rem_open3])
        for ia, ib in otree3.query_pairs(2 * CORNER_MAX):
            a, b = int(rem_open3[ia]), int(rem_open3[ib])
            if a in used or b in used or owner[a] == owner[b]:
                continue
            if abs(float(dirs[a] @ dirs[b])) > CORNER_COS:
                continue
            M = np.stack([dirs[a], -dirs[b]], 1)
            if abs(float(np.linalg.det(M))) < 1e-4:
                continue
            st = np.linalg.solve(M, pts[b] - pts[a])          # pts[a] + s dirs[a] = pts[b] + t dirs[b]
            if (st >= -1e-6).all() and (st <= CORNER_MAX).all():
                corners.append((float(st.max()), a, b, pts[a] + st[0] * dirs[a]))
    for _, a, b, x in sorted(corners, key=lambda q: q[0]):
        if a in used or b in used:
            continue
        used |= {a, b}
        out += [shapely.LineString([pts[a], x]), shapely.LineString([pts[b], x])]

    # 4. Vectorized forward ray T-extension to nearest chain body/vertex (F234: closes dashed wall stopping 1.2-3.5 pt short of T-wall/corner)
    if RAY_MAX > 0 and len(rem_open3):
        rem = np.asarray([int(a) for a in rem_open3 if int(a) not in used], dtype=np.int64)
        if len(rem):
            p0s = pts[rem]
            d0s = dirs[rem]
            ray_xy = np.stack([p0s, p0s + RAY_MAX * d0s], axis=1)
            rays = shapely.linestrings(ray_xy)
            ri, ci = tree.query(rays, predicate="intersects")
            if len(ri):
                ok_rc = ci != owner[rem[ri]]
                ri, ci = ri[ok_rc], ci[ok_rc]
                if len(ri):
                    inters = shapely.intersection(rays[ri], chains[ci])
                    best_s = np.full(len(rem), RAY_MAX + 1.0, dtype=np.float64)
                    best_pt = np.empty((len(rem), 2), dtype=np.float64)
                    has_hit = np.zeros(len(rem), dtype=bool)
                    for r_loc, inter in zip(ri.tolist(), inters):
                        if inter.is_empty:
                            continue
                        coords = shapely.get_coordinates(inter)
                        if not len(coords):
                            continue
                        p0 = p0s[r_loc]
                        da = d0s[r_loc]
                        dv = coords - p0
                        s_vals = dv[:, 0] * da[0] + dv[:, 1] * da[1]
                        valid = s_vals > 0.1
                        if valid.any():
                            k_min = int(np.argmin(np.where(valid, s_vals, 1e9)))
                            s_min = float(s_vals[k_min])
                            if s_min < best_s[r_loc]:
                                best_s[r_loc] = s_min
                                best_pt[r_loc] = coords[k_min]
                                has_hit[r_loc] = True
                    for r_loc in np.flatnonzero(has_hit).tolist():
                        out.append(shapely.LineString([p0s[r_loc], best_pt[r_loc]]))
                        used.add(int(rem[r_loc]))
    return out


def page_faces(segs, picked: np.ndarray, gap: float = GAP, curved: np.ndarray | None = None) -> list:
    """Closed regions enclosed by the picked strokes (holes of the thickened ink), grown back to the strokes' centre lines. With
    ``curved`` (per shape), open elbow ends are first closed by virtual end lines (_caps)."""
    import shapely
    from shapely.geometry import Polygon

    m = picked[segs.owner]
    if not m.any():
        return []
    own = segs.owner[m]
    sseg = segs.seg[m]
    chains = _chains(sseg, own)
    lines = list(chains)
    if curved is not None:
        brk = np.r_[True, (own[1:] != own[:-1]) | (np.abs(sseg[1:, :2] - sseg[:-1, 2:]).max(1) > 1e-6)]
        lines += _caps(chains, curved[own[np.flatnonzero(brk)]])
    ink = shapely.union_all(shapely.buffer(np.asarray(lines, dtype=object), gap, cap_style="flat", join_style="mitre", mitre_limit=MITRE))
    holes = [Polygon(r) for g in shapely.get_parts(ink) for r in g.interiors]
    out = []
    for h in holes:
        if h.area <= MIN_AREA:
            continue
        g = h.buffer(gap, join_style="mitre", mitre_limit=MITRE)
        if g.geom_type != "Polygon":   # an invalid ring can come back in pieces: keep the largest
            g = max(shapely.get_parts(g), key=lambda q: q.area)
        out.append(g)
    return out


RING_TOL = 0.5     # pt: a shape whose segments run end to start and come back to the first point draws one closed outline
SAME_IOU = 0.8     # a closed shape and a face this alike are one candidate
INSIDE = 0.8       # a face with this share of its area inside a closed shape is a piece of it (cut by a crossing stroke)


def closed_shapes(segs, picked: np.ndarray) -> list:
    """Outlines of the picked shapes that draw one closed ring on their own (user 2026-11-16: one PDF item with many commands draws one
    object; F153: ~87 % of the picked / GT stroke length on NOCOLOR and the GT pages is in such shapes)."""
    from shapely.geometry import Polygon

    import shapely
    from shapely.geometry import Polygon

    off = segs.shape_offsets
    out = []
    for s in np.flatnonzero(picked):
        a, b = off[s], off[s + 1]
        if b - a < 3:
            continue
        seg = segs.seg[a:b]
        if np.abs(seg[1:, :2] - seg[:-1, 2:]).max() > RING_TOL or np.hypot(*(seg[0, :2] - seg[-1, 2:])) > RING_TOL:
            continue
        g = Polygon(seg[:, :2]).buffer(0)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        if g.area > MIN_AREA:
            out.append(g)
    return out


def page_candidates(segs, picked: np.ndarray, curved: np.ndarray | None = None, graph: bool = True) -> list:
    """Object candidates: the faces of the picked strokes' graph (graph_faces) and the closed picked shapes (closed_shapes). A shape that is the same
    region as a face is not repeated; faces lying inside a closed shape (pieces of it cut by a crossing duct, a label...) give way to it."""
    import shapely

    if not graph:   # F152 faces (ink buffer), the measured default until the graph faces stop over-producing reducers (F155)
        return page_faces(segs, picked)
    faces = graph_faces(segs, picked, curved=curved)   # F155: joined only end-to-end or at a T, never where strokes cross
    shapes = closed_shapes(segs, picked)
    if not shapes:
        return faces
    f_arr = np.asarray(faces, dtype=object) if faces else None
    f_areas = shapely.area(f_arr) if faces else np.zeros(0)
    ftree = shapely.STRtree(f_arr) if faces else None
    s_areas = [float(g.area) for g in shapes]
    keep_s, keep_sa, drop_f = [], [], set()
    for si, g in enumerate(shapes):
        sa = s_areas[si]
        near = ftree.query(g, predicate="intersects") if ftree is not None else []
        if len(near):
            ia = shapely.area(shapely.intersection(f_arr[near], g))
            fa = f_areas[near]
            # Inclusion-exclusion: area(A | B) = area(A) + area(B) - area(A & B) (saves a full GEOS union!)
            if np.any(ia / np.maximum(fa + sa - ia, 1e-9) >= SAME_IOU):
                continue
            drop_f.update(int(j) for j, a_int, a_f in zip(near, ia, fa) if a_int >= INSIDE * a_f)
        keep_s.append(g)
        keep_sa.append(sa)
    # one shape drawn twice (or nested copies): keep one (STRtree replaces O(N^2) scan)
    uniq = []
    if keep_s:
        ks_arr = np.asarray(keep_s, dtype=object)
        ks_tree = shapely.STRtree(ks_arr)
        ai, bi = ks_tree.query(ks_arr, predicate="intersects")
        prev_map: dict[int, list[int]] = {}
        for a, b in zip(ai.tolist(), bi.tolist()):
            if b < a:
                prev_map.setdefault(a, []).append(b)
        accepted = np.zeros(len(keep_s), dtype=bool)
        for i, g in enumerate(keep_s):
            prev = [j for j in prev_map.get(i, ()) if accepted[j]]
            if prev:
                ia = shapely.area(shapely.intersection(ks_arr[prev], g))
                ua = np.maximum(np.asarray([keep_sa[j] for j in prev]) + keep_sa[i] - ia, 1e-9)
                if np.any(ia / ua >= SAME_IOU):
                    continue
            accepted[i] = True
            uniq.append(g)
    return [f for j, f in enumerate(faces) if j not in drop_f] + uniq


def graph_faces(segs, picked: np.ndarray, curved: np.ndarray | None = None, snap: float = SNAP) -> list:
    """Smallest closed regions of the picked strokes' graph across items (F155, user 2026-11-16): joined only end to end or at a T (free
    ends, F159), never where strokes cross; open elbow ends and collinear gaps are closed first (_caps)."""
    m = picked[segs.owner]
    if not m.any():
        return []
    own = segs.owner[m]
    sseg = segs.seg[m]
    allseg = [sseg]
    if curved is not None:
        chains = _chains(sseg, own)
        brk = np.r_[True, (own[1:] != own[:-1]) | (np.abs(sseg[1:, :2] - sseg[:-1, 2:]).max(1) > 1e-6)]
        caps = _caps(chains, curved[own[np.flatnonzero(brk)]])
        if caps:
            allseg.append(np.asarray([[*c.coords[0], *c.coords[-1]] for c in caps], float))
    return _polygonize_segments(np.vstack(allseg), snap)


def _polygonize_segments(seg: np.ndarray, snap: float = SNAP) -> list:
    """Smallest closed regions of straight segments (F155 / F159). Vertices shared by segments are nodes exactly where they are; only a
    free end (used by one segment) snaps to the nearest node within snap, or else to the body of a segment within snap (a T, splitting it
    there). Segments that cross are not joined; an edge drawn twice counts once."""
    import shapely
    from scipy.spatial import cKDTree

    seg = np.asarray(seg, float)
    slen = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    keep = slen > 1e-6
    seg = seg[keep]
    slen = slen[keep]
    if len(seg) < 3:
        return []
    s0 = seg[:, :2]
    sv_norm = (seg[:, 2:] - s0) / slen[:, None]
    P = seg.reshape(-1, 2)
    nodes, inv = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    inv = inv.ravel()
    n_nodes = len(nodes)
    deg = np.bincount(inv, minlength=n_nodes)
    parent = list(range(n_nodes))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lines = shapely.linestrings(seg.reshape(-1, 2, 2))
    ltree = shapely.STRtree(lines)
    splits: dict[int, list[tuple[float, int]]] = {}           # segment -> [(t along it, node)]
    extra: list[np.ndarray] = []

    free = np.flatnonzero(deg == 1)
    if len(free):
        ntree = cKDTree(nodes)
        near_all = ntree.query_ball_point(nodes[free], snap)
        no_node_free = []
        for idx_f, near_list in zip(free.tolist(), near_all):
            near = [j for j in near_list if j != idx_f]
            if near:
                nf = nodes[idx_f]
                j = min(near, key=lambda jj: (deg[jj] == 1, float(np.hypot(nodes[jj, 0] - nf[0], nodes[jj, 1] - nf[1]))))
                ra, rb = root(idx_f), root(j)
                if ra != rb:
                    parent[ra] = rb
            else:
                no_node_free.append(idx_f)
        if no_node_free:
            nf_arr = np.asarray(no_node_free, dtype=np.int64)
            f_pi, f_ki = ltree.query(shapely.points(nodes[nf_arr]), predicate="dwithin", distance=snap)
            if len(f_pi):
                f_nodes = nf_arr[f_pi]
                ok_hit = (inv[2 * f_ki] != f_nodes) & (inv[2 * f_ki + 1] != f_nodes)
                if ok_hit.any():
                    f_pi, f_ki, f_nodes = f_pi[ok_hit], f_ki[ok_hit], f_nodes[ok_hit]
                    px = nodes[f_nodes, 0]
                    py = nodes[f_nodes, 1]
                    t_proj = np.clip((px - s0[f_ki, 0]) * sv_norm[f_ki, 0] + (py - s0[f_ki, 1]) * sv_norm[f_ki, 1], 0.0, slen[f_ki])
                    qx = s0[f_ki, 0] + t_proj * sv_norm[f_ki, 0]
                    qy = s0[f_ki, 1] + t_proj * sv_norm[f_ki, 1]
                    d_hit = np.hypot(px - qx, py - qy)
                    # Best (minimum distance) segment per free end (preserve exact tie-break by first hit)
                    best_map: dict[int, tuple[float, int, float, float, float]] = {}
                    for fi_loc, k_s, d_v, t_v, qx_v, qy_v in zip(f_pi.tolist(), f_ki.tolist(), d_hit.tolist(), t_proj.tolist(), qx.tolist(), qy.tolist()):
                        prev = best_map.get(fi_loc)
                        if prev is None or d_v < prev[0]:
                            best_map[fi_loc] = (d_v, k_s, t_v, qx_v, qy_v)
                    for fi_loc in range(len(no_node_free)):
                        hit = best_map.get(fi_loc)
                        if hit is None:
                            continue
                        _, k_s, t_v, qx_v, qy_v = hit
                        f_id = no_node_free[fi_loc]
                        n_new = n_nodes + len(extra)
                        extra.append(np.array([qx_v, qy_v], dtype=np.float64))
                        splits.setdefault(k_s, []).append((t_v, n_new))
                        parent.append(n_new)
                        parent[root(f_id)] = n_new

    # any vertex lying on another segment's body (touching, <= TOUCH) splits it there: the V of a symbol meeting its base (F159)
    non_free = np.flatnonzero(deg != 1)
    if len(non_free):
        pi_nf, li = ltree.query(shapely.points(nodes[non_free]), predicate="dwithin", distance=TOUCH)
        if len(pi_nf):
            fi = non_free[pi_nf]
            ok_t = (inv[2 * li] != fi) & (inv[2 * li + 1] != fi)
            if ok_t.any():
                fi, li = fi[ok_t], li[ok_t]
                t_val = ((nodes[fi, 0] - s0[li, 0]) * sv_norm[li, 0] + (nodes[fi, 1] - s0[li, 1]) * sv_norm[li, 1])
                interior = (t_val > 1e-6) & (t_val < slen[li] - 1e-6)
                for f_id, k_s, tv in zip(fi[interior].tolist(), li[interior].tolist(), t_val[interior].tolist()):
                    splits.setdefault(k_s, []).append((tv, f_id))

    allnodes = np.vstack([nodes, np.asarray(extra)]) if extra else nodes
    edge_uv: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    seen_add = seen.add
    uv_append = edge_uv.append

    inv_l = inv.tolist()
    for k in range(len(seg)):
        a, b = inv_l[2 * k], inv_l[2 * k + 1]
        cuts = splits.get(k)
        if not cuts:
            u, v = root(a), root(b)
            if u != v:
                key = (u, v) if u < v else (v, u)
                if key not in seen:
                    seen_add(key)
                    uv_append((u, v))
        else:
            cuts.sort()
            prev = a
            for _, n_id in cuts:
                u, v = root(prev), root(n_id)
                if u != v:
                    key = (u, v) if u < v else (v, u)
                    if key not in seen:
                        seen_add(key)
                        uv_append((u, v))
                prev = n_id
            u, v = root(prev), root(b)
            if u != v:
                key = (u, v) if u < v else (v, u)
                if key not in seen:
                    seen_add(key)
                    uv_append((u, v))
    if not edge_uv:
        return []
    edges = shapely.linestrings(allnodes[np.asarray(edge_uv, dtype=np.int64)])
    out = []
    for g in shapely.get_parts(shapely.polygonize(edges)):
        g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        if g.area > MIN_AREA:
            out.append(g)
    return out


def _as_poly(g):
    """Coerce any Shapely geometry to a single Polygon (largest part if MultiPolygon/GeometryCollection), else empty Polygon."""
    import shapely
    from shapely.geometry import Polygon

    if g is None or g.is_empty:
        return Polygon()
    if g.geom_type == "Polygon":
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty and p.area > 0]
    return max(parts, key=lambda p: p.area) if parts else Polygon()


def _corners(g) -> int:
    import shapely

    p = _as_poly(g)
    if p.is_empty:
        return 0
    s = _as_poly(shapely.simplify(p, 0.5))
    if s.is_empty:
        return 0
    return len(np.asarray(s.exterior.coords)) - 1


def item_faces(segs, picked: np.ndarray) -> list:
    """-> [(region, item index, inner regions merged)]. Priority 1 (user 2026-11-16): the smallest closed regions each picked PDF item draws with its own strokes. An item drawing a duct
    piece and its reducer in one run gives two regions."""
    import shapely
    from shapely.geometry import Polygon

    off = segs.shape_offsets
    seg_all = segs.seg
    out = []
    for s in np.flatnonzero(picked):
        a, b = int(off[s]), int(off[s + 1])
        m = b - a
        if m < 3:
            continue
        sub = seg_all[a:b]
        # Fast path for simple single-ring closed CAD items (including curved elbows): avoids cKDTree + STRtree + polygonize
        if (np.abs(sub[1:, :2] - sub[:-1, 2:]).max() <= 1e-3
                and float(np.hypot(*(sub[0, :2] - sub[-1, 2:]))) <= 1e-3):
            g = Polygon(sub[:, :2])
            if g.is_valid and g.area > MIN_AREA:
                out.append((g, int(s), 1))
                continue
        faces = _polygonize_segments(sub)
        if len(faces) >= 2 and any(_corners(g) <= 3 for g in faces):
            # inner lines (the V of a square-to-round symbol, a cross) do not make separate objects: the item's outline is one (F158)
            u = shapely.union_all([g.buffer(0.05) for g in faces]).buffer(-0.05)
            if u.geom_type == "MultiPolygon":
                u = max(u.geoms, key=lambda q: q.area)
            out.append((Polygon(u.exterior), int(s), len(faces)))
        else:
            out += [(g, int(s), 1) for g in faces]
    return out


SLIVER_ASPECT = 6.0   # long side / height: a gap between two objects is long and flat; a symbol's triangle is not
SLIVER_W = 2.0   # pt of mean thickness (area / long side): a 3-corner region this thin (a fitting's edge not quite on the duct's end line) is a gap, not an object


def geometry_threads() -> int:
    """Threads for batched GEOS calls (they release the GIL). ``OPENSTROKE_GEOM_THREADS=1`` in worker processes that share the cores."""
    import os

    v = os.environ.get("OPENSTROKE_GEOM_THREADS", "")
    return max(1, int(v)) if v.isdigit() else min(8, os.cpu_count() or 1)


def pair_measure(measure, a: np.ndarray, b: np.ndarray, min_pairs: int = 200) -> np.ndarray:
    """``measure(shapely.intersection(a, b))`` of paired geometries, split over threads. Same values as one call per pair."""
    import shapely

    n, n_w = len(a), geometry_threads()
    if n < min_pairs or n_w < 2:
        return measure(shapely.intersection(a, b)) if n else np.zeros(0)
    from concurrent.futures import ThreadPoolExecutor

    step = max(64, -(-n // (4 * n_w)))   # pairs differ a lot in cost: more pieces than threads
    with ThreadPoolExecutor(max_workers=n_w) as ex:
        return np.concatenate(list(ex.map(lambda i: measure(shapely.intersection(a[i:i + step], b[i:i + step])), range(0, n, step))))


def _fast_inter_area(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    areas_a: np.ndarray,
    areas_b: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
) -> np.ndarray:
    """Exact ``shapely.area(shapely.intersection(arr_a[ia], arr_b[ib]))`` skipping boundary-only touches & using covers shortcut."""
    import shapely

    n = len(ia)
    out = np.zeros(n, dtype=np.float64)
    if not n:
        return out
    shapely.prepare(arr_a)
    if arr_b is not arr_a:
        shapely.prepare(arr_b)
    tch = shapely.touches(arr_a[ia], arr_b[ib])
    rem = np.flatnonzero(~tch)
    if not len(rem):
        return out
    ia_r = ia[rem]
    ib_r = ib[rem]
    ga = arr_a[ia_r]
    gb = arr_b[ib_r]
    aa = areas_a[ia_r]
    ab = areas_b[ib_r]
    a_ge = aa >= ab
    big_g = np.where(a_ge, ga, gb)
    sml_g = np.where(a_ge, gb, ga)
    cov = shapely.covers(big_g, sml_g)
    if cov.any():
        out[rem[cov]] = np.where(a_ge[cov], ab[cov], aa[cov])
    part = ~cov
    if part.any():
        rem_p = rem[part]
        out[rem_p] = pair_measure(shapely.area, ga[part], gb[part])
    return out


def merge_slivers(regions: list, return_index: bool = False):
    """Thin triangles join a neighbour (F156): the one with the most corners (a fitting: tee / elbow / reducer outline) among those
    sharing >= SHARED pt of outline, so the fitting reaches the duct's end line."""
    import shapely

    if len(regions) < 2:
        return (regions, list(range(len(regions)))) if return_index else regions
    out = list(regions)
    arr = np.asarray(out, dtype=object)
    simp_geoms = shapely.simplify(arr, 0.5)
    simp = np.array([len(v) for v in _bulk_ring_coords(simp_geoms)], dtype=np.int64)
    tri_cands = np.flatnonzero(simp <= 3)
    if not len(tri_cands):
        return (out, list(range(len(out)))) if return_index else out
    areas = shapely.area(arr)
    mrrs_tri = shapely.minimum_rotated_rectangle(arr[tri_cands])
    mrr_verts = _bulk_ring_coords(mrrs_tri)
    thin = []
    thin_long: dict[int, float] = {}
    for k_loc, i in enumerate(tri_cands.tolist()):
        rr = mrr_verts[k_loc]
        if len(rr) == 4:
            e0 = float(np.hypot(rr[1, 0] - rr[0, 0], rr[1, 1] - rr[0, 1]))
            e1 = float(np.hypot(rr[2, 0] - rr[1, 0], rr[2, 1] - rr[1, 1]))
            long_ = max(e0, e1, 1e-9)
        else:
            long_ = 1e-9
        ai = float(areas[i])
        if ai > 0.0 and ai / long_ < SLIVER_W and long_ * long_ / (2.0 * ai) >= SLIVER_ASPECT:   # thin and long: a gap
            thin.append(i)
            thin_long[i] = float(long_)
    if not thin:
        return (out, list(range(len(out)))) if return_index else out

    # Query STRtree neighbours ONLY for thin triangles (exact parity with neighbours(out), ~11x faster!)
    thin_arr = np.asarray(thin, dtype=np.int64)
    is_thin = np.zeros(len(out), dtype=bool)
    is_thin[thin_arr] = True
    thin_bufs = shapely.buffer(arr[thin_arr], 0.5, quad_segs=4)
    tree = shapely.STRtree(arr)
    ti_loc, tj = tree.query(thin_bufs, predicate="intersects")
    nb: dict[int, list[int]] = {i: [] for i in thin}
    if len(ti_loc):
        keep_nb = (thin_arr[ti_loc] != tj) & (~is_thin[tj])
        ti_loc, tj = ti_loc[keep_nb], tj[keep_nb]
        if len(ti_loc):
            thin_exts = shapely.get_exterior_ring(arr[thin_arr])
            uniq_j, inv_j = np.unique(tj, return_inverse=True)
            j_bufs = shapely.buffer(arr[uniq_j], 0.5, quad_segs=4)
            sl = shapely.length(shapely.intersection(thin_exts[ti_loc], j_bufs[inv_j]))
            ok = sl >= SHARED
            for t_l, j_i in zip(ti_loc[ok].tolist(), tj[ok].tolist()):
                nb[int(thin_arr[t_l])].append(j_i)

    gone = set()
    for i in thin:
        cand = [j for j in nb[i] if j not in gone]
        if not cand:
            continue
        # Only glue a thin sliver onto a neighbour it lies flush along (shared >= 50% of sliver's long side)
        # and never deform a clean convex/rectangular polygon into a horned cross (e.g. sidewall tick fins).
        for j in sorted(cand, key=lambda jj: (int(simp[jj]), out[jj].area), reverse=True):
            shared = float(out[i].boundary.intersection(out[j].buffer(0.15)).length)
            if shared < 0.50 * thin_long[i]:
                continue
            u = out[j].union(out[i].buffer(0.05)).buffer(-0.05)
            if u.geom_type != "Polygon" or u.area <= 0.0:
                continue
            hf_j = float(out[j].area) / max(float(out[j].convex_hull.area), 1e-9)
            if hf_j >= 0.94:
                hf_u = float(u.area) / max(float(u.convex_hull.area), 1e-9)
                if hf_u < hf_j - 0.04:
                    continue
                rf_j = float(out[j].area) / max(float(out[j].minimum_rotated_rectangle.area), 1e-9)
                if rf_j >= 0.985 and int(simp[j]) == 4:
                    rf_u = float(u.area) / max(float(u.minimum_rotated_rectangle.area), 1e-9)
                    if rf_u < rf_j - 0.015:
                        continue
                elif rf_j >= 0.92:
                    rf_u = float(u.area) / max(float(u.minimum_rotated_rectangle.area), 1e-9)
                    if rf_u < rf_j - 0.08:
                        continue
            out[j] = u
            gone.add(i)
            break
    keep = [i for i in range(len(out)) if i not in gone]
    return ([out[i] for i in keep], keep) if return_index else [out[i] for i in keep]


def priority_candidates(
    segs,
    picked: np.ndarray,
    curved: np.ndarray | None = None,
    *,
    ep_snap: float = 0.25,
    max_halfedge_steps: int = 512,
    return_t1_parents: bool = False,
):
    """F254 (v10): Endpoint-Topology overlap-safe candidate generator (ZERO ``shapely.polygonize``, ZERO ``unary_union``).

    1. Decomposes picked strokes into elementary chains (arcs stay 1 edge) + open-end virtual ``_caps``.
    2. Extracts single-item closed rings (``item_faces``) and two-tier non-planar endpoint-connectivity cycles
       (Tier-1 pure endpoint cycles + Tier-2 strictly non-passthrough T-junction cycles, ignoring interior X-crossings).
    3. Fuses candidates with boundary-stroke-aware deduplication (only suppresses overlapping polygons sharing >= 30%
       exterior boundary, 100% preserving crossing ducts and twin overlapping elbows), then merges slivers and
       square-to-round symbol triangles.
    -> ``(regions, source item per region (-1 = across items), inner regions merged per region)``."""
    from collections import defaultdict

    import shapely

    from .hvac_cycles import elementary_chains, extract_t1_and_t2_cycles

    m = picked[segs.owner]
    if not m.any():
        return ([], [], [], []) if return_t1_parents else ([], [], [])
    own = segs.owner[m]
    sseg = segs.seg[m]

    chains = elementary_chains(sseg, own, curved_shape=curved)
    cap_chains: list[tuple[np.ndarray, int, bool]] = []
    if curved is not None:
        raw_chains = _chains(sseg, own)
        brk = np.r_[True, (own[1:] != own[:-1]) | (np.abs(sseg[1:, :2] - sseg[:-1, 2:]).max(1) > 1e-6)]
        caps = _caps(raw_chains, curved[own[np.flatnonzero(brk)]])
        for c in caps:
            xy = np.asarray(c.coords, dtype=np.float64)
            if len(xy) >= 2:
                cap_chains.append((xy, -1, False))

    # 1. Single-item closed shapes
    items = sorted(item_faces(segs, picked), key=lambda q: q[0].area)
    uniq, src, inner = [], [], []
    if items:
        it_arr = np.asarray([q[0] for q in items], dtype=object)
        it_areas = shapely.area(it_arr)
        itree = shapely.STRtree(it_arr)
        ai, bi = itree.query(it_arr, predicate="intersects")
        ord_m = bi < ai
        ai_f, bi_f = ai[ord_m], bi[ord_m]
        prev_map: dict[int, list[tuple[int, float]]] = defaultdict(list)
        if len(ai_f):
            ia_all = _fast_inter_area(it_arr, it_arr, it_areas, it_areas, ai_f, bi_f)
            nz = ia_all > 0.0
            for a_i, b_i, ia_v in zip(ai_f[nz].tolist(), bi_f[nz].tolist(), ia_all[nz].tolist()):
                prev_map[a_i].append((b_i, ia_v))
        accepted = np.zeros(len(items), dtype=bool)
        for i, (g, it, n_in) in enumerate(items):
            hits = prev_map.get(i)
            if hits:
                ai_area = float(it_areas[i])
                if any(accepted[j] and ia_v / max(float(it_areas[j]) + ai_area - ia_v, 1e-9) >= SAME_IOU for j, ia_v in hits):
                    continue
            accepted[i] = True
            uniq.append(g)
            src.append(it)
            inner.append(n_in)

    # 2. Tier-1 + Tier-2 non-planar endpoint-connectivity cycles (shared Step-0 snapping, ignores X-crossings!)
    # Run on real picked chains FIRST so virtual `_caps` can never corrupt or break already-closed cycles
    # (e.g. curved Tees or small Ducts next to an open end). Then run `_caps` ONLY on the local chain subset
    # near caps and union any newly-closed open-end / dashed-end faces!
    t1_faces, t2_faces = extract_t1_and_t2_cycles(
        chains, ep_snap=ep_snap, free_snap=SNAP, min_area=MIN_AREA, max_halfedge_steps=max_halfedge_steps
    )
    if cap_chains and chains:
        cap_pad = 150.0
        cap_xy = np.vstack([xy for xy, _, _ in cap_chains])
        cap_boxes = np.empty((len(cap_chains), 4), dtype=np.float64)
        for ci_k, (cxy, _, _) in enumerate(cap_chains):
            cap_boxes[ci_k, 0] = cxy[:, 0].min() - cap_pad
            cap_boxes[ci_k, 1] = cxy[:, 1].min() - cap_pad
            cap_boxes[ci_k, 2] = cxy[:, 0].max() + cap_pad
            cap_boxes[ci_k, 3] = cxy[:, 1].max() + cap_pad
        ch_boxes = np.empty((len(chains), 4), dtype=np.float64)
        for ci_k, (cxy, _, _) in enumerate(chains):
            ch_boxes[ci_k, 0] = cxy[:, 0].min()
            ch_boxes[ci_k, 1] = cxy[:, 1].min()
            ch_boxes[ci_k, 2] = cxy[:, 0].max()
            ch_boxes[ci_k, 3] = cxy[:, 1].max()
        # Fast coarse bbox + per-cap box filter
        gx0, gy0 = float(cap_xy[:, 0].min()) - cap_pad, float(cap_xy[:, 1].min()) - cap_pad
        gx1, gy1 = float(cap_xy[:, 0].max()) + cap_pad, float(cap_xy[:, 1].max()) + cap_pad
        cand_loc = np.flatnonzero(
            (ch_boxes[:, 2] >= gx0) & (ch_boxes[:, 0] <= gx1)
            & (ch_boxes[:, 3] >= gy0) & (ch_boxes[:, 1] <= gy1)
        )
        loc_chains: list[tuple[np.ndarray, int, bool]] = []
        if len(cand_loc):
            cb_sub = ch_boxes[cand_loc]
            # Vectorized box-any overlap against cap_boxes (batched to avoid large broadcast)
            hit_loc = np.zeros(len(cand_loc), dtype=bool)
            for b0 in range(0, len(cap_boxes), 64):
                kb = cap_boxes[b0:b0 + 64]
                ov = (
                    (cb_sub[:, None, 2] >= kb[None, :, 0]) & (cb_sub[:, None, 0] <= kb[None, :, 2])
                    & (cb_sub[:, None, 3] >= kb[None, :, 1]) & (cb_sub[:, None, 1] <= kb[None, :, 3])
                )
                hit_loc |= ov.any(axis=1)
            loc_chains = [chains[int(idx_l)] for idx_l in cand_loc[hit_loc].tolist()]
        if loc_chains:
            t1_cap, t2_cap = extract_t1_and_t2_cycles(
                loc_chains + cap_chains, ep_snap=ep_snap, free_snap=SNAP, min_area=MIN_AREA, max_halfedge_steps=max_halfedge_steps
            )
            base_all = t2_faces + t1_faces
            if base_all:
                b_arr = np.asarray(base_all, dtype=object)
                b_areas = shapely.area(b_arr)
                b_tree = shapely.STRtree(b_arr)
                for src_list, dst_list in ((t1_cap, t1_faces), (t2_cap, t2_faces)):
                    if not src_list:
                        continue
                    s_arr = np.asarray(src_list, dtype=object)
                    s_areas = shapely.area(s_arr)
                    si_c, bi_c = b_tree.query(s_arr, predicate="intersects")
                    dup_s = np.zeros(len(src_list), dtype=bool)
                    if len(si_c):
                        ia_c = _fast_inter_area(s_arr, b_arr, s_areas, b_areas, si_c, bi_c)
                        min_ab = np.maximum(np.minimum(s_areas[si_c], b_areas[bi_c]), 1e-9)
                        max_ab = np.maximum(np.maximum(s_areas[si_c], b_areas[bi_c]), 1e-9)
                        # Reject cap-created shadow variants that strongly overlap an already-closed real cycle
                        dup_s[si_c[(ia_c / min_ab >= 0.80) & (ia_c / max_ab >= 0.65)]] = True
                    for idx_s in np.flatnonzero(~dup_s).tolist():
                        dst_list.append(src_list[idx_s])
            else:
                t1_faces.extend(t1_cap)
                t2_faces.extend(t2_cap)
    graph_pool = t2_faces + t1_faces
    if graph_pool:
        n_t2 = len(t2_faces)
        gp_arr = np.asarray(graph_pool, dtype=object)
        gp_areas = shapely.area(gp_arr)
        gtree = shapely.STRtree(gp_arr)
        gi, gj = gtree.query(gp_arr, predicate="intersects")
        mk = gi < gj
        gi, gj = gi[mk], gj[mk]
        drop_g: set[int] = set()
        t1_children: dict[int, list[tuple[int, float]]] = defaultdict(list)
        t1_over_t2: list[tuple[int, int]] = []
        if len(gi):
            ia_v = _fast_inter_area(gp_arr, gp_arr, gp_areas, gp_areas, gi, gj)
            nz_g = ia_v > 0.0
            gi, gj, ia_v = gi[nz_g], gj[nz_g], ia_v[nz_g]
        if len(gi):
            sa_v, sb_v = gp_areas[gi], gp_areas[gj]
            iou_v = ia_v / np.maximum(sa_v + sb_v - ia_v, 1e-9)
            same_m = iou_v >= SAME_IOU
            if same_m.any():
                hull_areas = shapely.area(shapely.convex_hull(gp_arr))
                for k_s in np.flatnonzero(same_m).tolist():
                    a_s, b_s = int(gi[k_s]), int(gj[k_s])
                    if a_s < n_t2 <= b_s and float(sb_v[k_s]) > float(sa_v[k_s]) + 5.0:
                        hf_t2 = float(sa_v[k_s]) / max(float(hull_areas[a_s]), 1e-9)
                        hf_t1 = float(sb_v[k_s]) / max(float(hull_areas[b_s]), 1e-9)
                        if hf_t1 >= hf_t2 + 0.02:
                            t1_over_t2.append((a_s, b_s))
                            continue
                    drop_g.add(b_s)
            cand_a = (~same_m) & (gi < n_t2) & (gj >= n_t2) & (ia_v >= 0.85 * sa_v) & (sb_v >= 1.25 * sa_v)
            cand_b = (~same_m) & (gj < n_t2) & (gi >= n_t2) & (ia_v >= 0.85 * sb_v) & (sa_v >= 1.25 * sb_v)
            if cand_a.any() or cand_b.any():
                ch_idx = np.concatenate([gi[cand_a], gj[cand_b]])
                pa_idx = np.concatenate([gj[cand_a], gi[cand_b]])
                ia_c = np.concatenate([ia_v[cand_a], ia_v[cand_b]])
                ch_exts = shapely.get_exterior_ring(gp_arr[ch_idx])
                pa_ebufs = shapely.buffer(shapely.get_exterior_ring(gp_arr[pa_idx]), 0.8, quad_segs=4)
                sh_frac = shapely.length(shapely.intersection(ch_exts, pa_ebufs)) / np.maximum(shapely.length(ch_exts), 1e-9)
                ok_ch = sh_frac >= 0.30
                for c_i, p_i, ia_0 in zip(ch_idx[ok_ch].tolist(), pa_idx[ok_ch].tolist(), ia_c[ok_ch].tolist()):
                    t1_children[p_i].append((c_i, ia_0))
        kept_t1: set[int] = set()
        kept_t1_inner: dict[int, int] = {}
        t1_deferred: list = []
        for p_idx, ch in t1_children.items():
            if p_idx in drop_g:
                continue
            valid_ch = [(c, ia) for c, ia in ch if c not in drop_g]
            if len(valid_ch) >= 2 and sum(ia for _, ia in valid_ch) >= 0.78 * float(gp_areas[p_idx]):
                p_a = float(gp_areas[p_idx])
                ch_a = sorted([float(gp_areas[c]) for c, _ in valid_ch], reverse=True)
                big_cnt = sum(1 for a in ch_a if a >= min(25.0, 0.08 * p_a))
                if ch_a[0] >= 0.85 * p_a and big_cnt < 2 and sum(ia for _, ia in valid_ch) < 0.985 * p_a:
                    drop_g.update(c for c, _ in valid_ch)
                    kept_t1.add(p_idx)
                    continue
                pf = graph_pool[p_idx]
                crn_p = _corners(pf)
                hf_p = p_a / max(float(pf.convex_hull.area), 1e-9)
                # F264 (v18): Anti-shatter Case A — turning-vane curved Elbow split by an internal curved arc
                # into concentric curved strips (e.g. 2D.pdf #832, hf=0.957): preserve the intact T1 Elbow!
                # Guard against S-bends (hf < 0.85) and two adjacent separate Elbows joined at a short straight
                # end-seam (where full-polygon buffering wrapped around the corner): require exterior-to-exterior
                # genuinely curved shared arc >= 28% of the longer child span, and require EVERY major child
                # (>= 15% of p_a) to participate in a curved turning-vane split so adjacent Elbows are never swallowed.
                if p_a >= 40.0 and crn_p >= 6 and 0.85 <= hf_p < 0.98 and sum(ia for _, ia in valid_ch) >= 0.85 * p_a:
                    _, ss_p, _ = _mrr_axes(pf)
                    ch_ids = [c for c, _ in valid_ch]
                    vane_linked: set[int] = set()
                    for ia_k in range(len(ch_ids)):
                        c_a_id = ch_ids[ia_k]
                        if float(gp_areas[c_a_id]) < 5.0:
                            continue
                        ls_a, ss_a, _ = _mrr_axes(graph_pool[c_a_id])
                        if ss_a > 0.78 * ss_p:
                            continue
                        ca_ext = graph_pool[c_a_id].exterior
                        for ib_k in range(ia_k + 1, len(ch_ids)):
                            c_b_id = ch_ids[ib_k]
                            if float(gp_areas[c_b_id]) < 5.0:
                                continue
                            ls_b, ss_b, _ = _mrr_axes(graph_pool[c_b_id])
                            if ss_b > 0.78 * ss_p:
                                continue
                            cb_ext = graph_pool[c_b_id].exterior
                            sg = ca_ext.intersection(cb_ext.buffer(0.35, quad_segs=2))
                            min_arc_len = max(3.0, 0.35 * max(ls_a, ls_b))
                            if float(sg.length) >= min_arc_len and _has_curved_shared_part(sg, min_len=min_arc_len, ratio=1.04):
                                vane_linked.add(c_a_id)
                                vane_linked.add(c_b_id)
                    maj_ch_a = [c for c in ch_ids if float(gp_areas[c]) >= 0.15 * p_a]
                    if vane_linked and maj_ch_a and all(c in vane_linked for c in maj_ch_a):
                        drop_g.update(ch_ids)
                        kept_t1.add(p_idx)
                        continue
                # Anti-shatter Case C: compact square-to-round ("vuông tròn") trapezoid/rect shattered by
                # inscribed V-crease triangles (and overlapping 2/3-union sub-quads) -> preserve intact T1!
                if p_a <= 300.0 and crn_p in (4, 5) and hf_p >= 0.94:
                    su_p = np.asarray(shapely.simplify(pf, 0.5).exterior.coords)[:-1]
                    rf_p = p_a / max(float(pf.minimum_rotated_rectangle.area), 1e-9)
                    if rf_p >= 0.60 and (len(su_p) != 4 or _par_gap_deg(su_p) <= 10.0):
                        ch_ids_c = [c for c, _ in valid_ch]
                        tri_ch = [c for c in ch_ids_c if _corners(graph_pool[c]) == 3]
                        if len(tri_ch) >= 2:
                            other_ch = [c for c in ch_ids_c if c not in tri_ch]
                            other_ok = True
                            n_disj_other = 0
                            for oc in other_ch:
                                oa = float(gp_areas[oc])
                                if oa > 0.85 * p_a or _corners(graph_pool[oc]) not in (4, 5):
                                    other_ok = False
                                    break
                                # Either an overlapping 2/3-sub-quad containing a triangle, or a small central quad
                                ov_tri = any(
                                    graph_pool[oc].intersection(graph_pool[tc]).area >= 0.75 * float(gp_areas[tc])
                                    for tc in tri_ch
                                )
                                if not ov_tri:
                                    if oa > 0.65 * p_a:
                                        other_ok = False
                                        break
                                    n_disj_other += 1
                            if other_ok:
                                drop_g.update(ch_ids_c)
                                kept_t1.add(p_idx)
                                kept_t1_inner[p_idx] = len(tri_ch) + n_disj_other
                                continue
                # F264 (v18): Anti-shatter Case B — crisp 4-corner unbroken-wall T1 Duct shattered by overlaid
                # VCD dampers / diffuser boxes / crossing lines. Record pf for classifier-aware resolution in
                # faces_first_hybrid without polluting T2 neighbour features!
                if return_t1_parents and crn_p == 4 and hf_p >= 0.96:
                    ls_p, ss_p, ax_p = _mrr_axes(pf)
                    rf_p = p_a / max(ls_p * ss_p, 1e-9)
                    if rf_p >= 0.94 and 2.0 <= ss_p <= 55.0 and ls_p / max(ss_p, 1e-6) >= 1.35:
                        perp_p = np.array([-ax_p[1], ax_p[0]])
                        p_proj = np.asarray(pf.exterior.coords) @ perp_p
                        p_span = max(float(p_proj.max() - p_proj.min()), 1e-6)
                        maj_ch = [graph_pool[c] for c, _ in valid_ch if float(gp_areas[c]) >= min(15.0, 0.08 * p_a)]
                        side_by_side = bool(maj_ch) and all(
                            float(np.ptp(np.asarray(c.exterior.coords) @ perp_p)) / p_span < 0.75
                            for c in maj_ch
                        )
                        if not side_by_side:
                            t1_deferred.append(pf)
                drop_g.add(p_idx)
        for a_t2, b_t1 in t1_over_t2:
            if b_t1 in drop_g:
                continue
            has_real_split = False
            for c_i, _ in t1_children.get(b_t1, ()):
                if c_i != a_t2 and c_i not in drop_g and float(gp_areas[c_i]) >= min(25.0, 0.08 * float(gp_areas[b_t1])):
                    has_real_split = True
                    break
            if not has_real_split:
                drop_g.add(a_t2)
                for c_i, _ in t1_children.get(b_t1, ()):
                    if float(gp_areas[c_i]) < 25.0:
                        drop_g.add(c_i)
            else:
                drop_g.add(b_t1)
        gfaces = [f for idx, f in enumerate(graph_pool) if idx not in drop_g]
        gfaces_inn = [kept_t1_inner.get(idx, 1) for idx in range(len(graph_pool)) if idx not in drop_g]
    else:
        gfaces = []
        gfaces_inn = []
        t1_deferred = []

    # 3. Vectorized boundary-stroke-aware fusion with item_faces (never drops crossing objects!)
    if uniq and gfaces:
        u_arr = np.asarray(uniq, dtype=object)
        u_areas = shapely.area(u_arr)
        gf_arr = np.asarray(gfaces, dtype=object)
        gf_areas = shapely.area(gf_arr)
        tree = shapely.STRtree(u_arr)
        fi, ui = tree.query(gf_arr, predicate="intersects")
        near_map: dict[int, list[tuple[int, float]]] = defaultdict(list)
        inside_of_u: dict[int, list[int]] = defaultdict(list)
        sub_check_pairs: list[tuple[int, int]] = []
        if len(fi):
            ia_all = _fast_inter_area(gf_arr, u_arr, gf_areas, u_areas, fi, ui)
            nz_f = ia_all > 0.0
            for f_idx, u_idx, ia_v in zip(fi[nz_f].tolist(), ui[nz_f].tolist(), ia_all[nz_f].tolist()):
                near_map[f_idx].append((u_idx, ia_v))
                if ia_v >= INSIDE * float(gf_areas[f_idx]):
                    inside_of_u[u_idx].append(f_idx)
                if ia_v >= 0.82 * float(gf_areas[f_idx]):
                    # Preserve large curved/bent fittings crossing underneath a much larger trunk duct (e.g. doc000194 gt#334)
                    # AND substantial >= 40 pt² 4+-corner Duct/Elbow/Fitting cycles sitting inside a much larger
                    # enclosing single-item CAD outline (>= 2.2x larger), while still dropping tiny interior sub-boxes!
                    gf_i = gfaces[f_idx]
                    gf_crn = _corners(gf_i)
                    keep_cross_fit = (
                        (
                            float(u_areas[u_idx]) >= 2.8 * float(gf_areas[f_idx])
                            and float(gf_areas[f_idx]) >= 30.0
                            and gf_crn >= 5
                            and float(gf_areas[f_idx]) / max(float(gf_i.convex_hull.area), 1e-9) < 0.92
                        )
                        or (
                            float(u_areas[u_idx]) >= 2.2 * float(gf_areas[f_idx])
                            and float(gf_areas[f_idx]) >= 40.0
                            and gf_crn >= 4
                            and (_corners(uniq[u_idx]) > 4 or float(u_areas[u_idx]) >= 1000.0)
                        )
                    )
                    if not keep_cross_fit:
                        sub_check_pairs.append((f_idx, u_idx))
        multi_u = set()
        drop_composite_u: set[int] = set()
        for u_idx, f_list in inside_of_u.items():
            if inner[u_idx] == 1 and len(f_list) >= 2 and _corners(uniq[u_idx]) > 4:
                sum_ch_a = sum(float(gf_areas[fi0]) for fi0 in f_list)
                u_a = float(u_areas[u_idx])
                if sum_ch_a >= 0.72 * u_a:
                    multi_u.add(u_idx)
                    # If >= 2 non-triangle (>= 4 corner) gfaces cleanly partition >= 88% of this composite
                    # multi-piece item_face (e.g. merged Duct + Eccentric Reducer outline), drop the composite
                    # wrapper so it does not poison its clean children with shared_frac=1.50 in Stage 3!
                    non_tri = [fi0 for fi0 in f_list if _corners(gfaces[fi0]) >= 4 and float(gf_areas[fi0]) >= 15.0]
                    if len(non_tri) >= 2:
                        nt_sum = sum(float(gf_areas[fi0]) for fi0 in non_tri)
                        if 0.88 * u_a <= nt_sum <= 1.12 * u_a:
                            u_nt = shapely.union_all([gfaces[fi0] for fi0 in non_tri])
                            if float(u_nt.intersection(uniq[u_idx]).area) >= 0.88 * u_a:
                                drop_composite_u.add(u_idx)
        sub_drop: set[int] = set()
        filt_pairs = [(fi0, ui0) for fi0, ui0 in sub_check_pairs if ui0 not in multi_u]
        if filt_pairs:
            p_fi = np.array([q[0] for q in filt_pairs], dtype=np.int64)
            p_ui = np.array([q[1] for q in filt_pairs], dtype=np.int64)
            f_ex = shapely.get_exterior_ring(gf_arr[p_fi])
            u_eb = shapely.buffer(shapely.get_exterior_ring(u_arr[p_ui]), 0.8, quad_segs=4)
            sh_r = shapely.length(shapely.intersection(f_ex, u_eb)) / np.maximum(shapely.length(f_ex), 1e-9)
            sub_drop.update(p_fi[sh_r >= 0.30].tolist())
        if drop_composite_u:
            uniq = [g for idx_u, g in enumerate(uniq) if idx_u not in drop_composite_u]
            src = [s for idx_u, s in enumerate(src) if idx_u not in drop_composite_u]
            inner = [v for idx_u, v in enumerate(inner) if idx_u not in drop_composite_u]
        for i, f in enumerate(gfaces):
            if i in sub_drop:
                continue
            hits = near_map.get(i)
            if hits:
                fa = float(gf_areas[i])
                if any(j not in drop_composite_u and ia_v / max(fa + float(u_areas[j]) - ia_v, 1e-9) >= SAME_IOU for j, ia_v in hits):
                    continue
            uniq.append(f)
            src.append(-1)
            inner.append(gfaces_inn[i])
    elif gfaces:
        for i, f in enumerate(gfaces):
            uniq.append(f)
            src.append(-1)
            inner.append(gfaces_inn[i])

    merged, keep = merge_slivers(uniq, return_index=True)
    m_src = [src[i] for i in keep]
    m_inn = [inner[i] for i in keep]
    # Run _merge_symbol_triangles BEFORE tris_in_parent so overlapping 2/3-sub-quads can never swallow
    # the 3 elementary triangles of a square-to-round ("vuông tròn") symbol before they merge into the full trapezoid.
    merged, m_src, m_inn = _merge_symbol_triangles(merged, m_src, m_inn)
    # F255 (v11): Absorb 3-corner inner V-crease triangles sitting >= 80% inside a larger 4..5-corner fitting
    # (even when drawn as two separate closed PDF items, e.g. Chân rẽ vuông tròn with inner V-triangle!),
    # incrementing inner[parent] so the outer fitting retains its square-to-round symbol tag cleanly.
    # Never absorb 2 symmetric diagonal halves of a mitered Elbow vuông square (each >= 35 pt², covering >= 85% of a square)!
    if len(merged) >= 2:
        m_arr = np.asarray(merged, dtype=object)
        m_areas = shapely.area(m_arr)
        m_crns = np.array([len(v) for v in _bulk_ring_coords(shapely.simplify(m_arr, 0.5))], dtype=np.int64)
        tri_idx = np.flatnonzero(m_crns == 3)
        if len(tri_idx):
            mtr = shapely.STRtree(m_arr)
            ti_loc, pj = mtr.query(m_arr[tri_idx], predicate="intersects")
            tris_in_parent: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for loc_k, p_i in zip(ti_loc.tolist(), pj.tolist()):
                t_i = int(tri_idx[loc_k])
                if t_i == p_i:
                    continue
                if m_crns[p_i] not in (4, 5) or m_areas[p_i] <= 1.15 * m_areas[t_i]:
                    continue
                ia_t = float(m_arr[t_i].intersection(m_arr[p_i]).area)
                if ia_t >= 0.80 * float(m_areas[t_i]):
                    tris_in_parent[p_i].append((t_i, ia_t))
            drop_tri: set[int] = set()
            for p_i, tlist in tris_in_parent.items():
                # Protect mitered / multi-vane Elbow vuông squares (area >= 65 pt², near-square aspect <= 1.30):
                # inner V-crease triangles of Chân rẽ vuông tròn never sit inside large >= 65 pt² square mitered elbows!
                if float(m_areas[p_i]) >= 65.0:
                    ls_p, ss_p, _ = _mrr_axes(m_arr[p_i])
                    rfill_p = float(m_areas[p_i]) / max(ls_p * ss_p, 1e-9)
                    if rfill_p >= 0.85 and ls_p / max(ss_p, 1e-6) <= 1.30:
                        continue
                for t_i, _ in tlist:
                    drop_tri.add(t_i)
                m_inn[p_i] = max(m_inn[p_i] + len(tlist), 2)
            if drop_tri:
                merged = [f for idx_m, f in enumerate(merged) if idx_m not in drop_tri]
                m_src = [s for idx_m, s in enumerate(m_src) if idx_m not in drop_tri]
                m_inn = [v for idx_m, v in enumerate(m_inn) if idx_m not in drop_tri]
    out_f, out_s, out_i = merged, m_src, m_inn
    # F272 (v19): Strip razor-thin protruding hairpin spikes BEFORE feature extraction and classification
    out_f = [_despike_polygon(f) for f in out_f]
    return (out_f, out_s, out_i, t1_deferred) if return_t1_parents else (out_f, out_s, out_i)


def _despike_polygon(
    poly,
    max_neck: float = 2.0,
    min_loop_ratio: float = 4.0,
    min_loop_len: float = 6.0,
    max_area_frac: float = 0.12,
    max_mean_w: float = 2.0,
    min_poly_area: float = 40.0,
    min_short_w: float = 4.5,
):
    """F272 (v19): Remove razor-thin protruding hairpin/needle spikes (e.g. parallel damper/flex-duct line pinching into
    an Elbow or Duct flange wall) by short-circuiting narrow pinch chords across the polygon exterior ring.

    Scale-guarded against chopping narrow valid ducts on zoomed-out drawings: skips faces with area < min_poly_area or
    MRR short width < min_short_w, and caps neck/mean width at 0.25 * short_w."""
    import shapely
    from shapely.geometry import Polygon

    if poly.geom_type != "Polygon" or poly.area < min_poly_area:
        return poly
    cur = poly
    for _ in range(4):
        if cur.geom_type != "Polygon" or float(cur.area) < min_poly_area:
            break
        if shapely.get_num_coordinates(cur.exterior) <= 5:
            break
        _, short_w, _ = _mrr_axes(cur)
        if short_w < min_short_w:
            break
        eff_neck = min(max_neck, 0.25 * short_w)
        eff_mean_w = min(max_mean_w, 0.25 * short_w)
        if eff_neck < 0.25:
            break
        coords = np.asarray(cur.exterior.coords, dtype=np.float64)[:-1]
        n = len(coords)
        if n < 5:
            break
        if n > 160:
            cur_s = shapely.simplify(cur, 0.15)
            coords = np.asarray(cur_s.exterior.coords, dtype=np.float64)[:-1]
            n = len(coords)
            if n < 5:
                break
        evec = np.roll(coords, -1, axis=0) - coords
        elen = np.hypot(evec[:, 0], evec[:, 1])
        tot_perim = float(elen.sum())
        if tot_perim < 12.0:
            break
        cum = np.concatenate([[0.0], np.cumsum(elen)])
        cur_area = float(cur.area)
        cur_hf = cur_area / max(float(cur.convex_hull.area), 1e-9)

        dmat = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
        best_cut = None
        ii, jj = np.where((np.triu(np.ones((n, n), dtype=bool), k=2)) & (dmat <= eff_neck))
        if len(ii):
            not_wrap = ~((ii == 0) & (jj == n - 1))
            ii, jj = ii[not_wrap], jj[not_wrap]
        if len(ii):
            dn_arr = dmat[ii, jj]
            af_arr = cum[jj] - cum[ii]
            ab_arr = tot_perim - af_arr
            fwd_le = af_arr <= ab_arr
            ll_arr = np.where(fwd_le, af_arr, ab_arr)
            keep_n = np.where(fwd_le, (ii + 1) + (n - jj), (jj - ii) + 1)
            ok_p = (keep_n >= 3) & (ll_arr >= min_loop_len) & (ll_arr >= min_loop_ratio * np.maximum(dn_arr, 0.3))
            ii = ii[ok_p]
            jj = jj[ok_p]
            dn_arr = dn_arr[ok_p]
            fwd_le = fwd_le[ok_p]
            ll_arr = ll_arr[ok_p]
        for i, j, d_neck, is_fwd, loop_len in zip(ii.tolist(), jj.tolist(), dn_arr.tolist() if len(ii) else (), fwd_le.tolist() if len(ii) else (), ll_arr.tolist() if len(ii) else ()):
            keep_pts = np.vstack([coords[:i + 1], coords[j:]]) if is_fwd else coords[i:j + 1]
            cand = Polygon(keep_pts).buffer(0)
            if cand.geom_type == "MultiPolygon":
                cand = max(cand.geoms, key=lambda q: q.area)
            if cand.geom_type != "Polygon" or cand.area <= 1.0:
                continue
            area_cut = cur_area - float(cand.area)
            if area_cut < -1.0 or area_cut > max_area_frac * cur_area:
                continue
            mean_w = max(area_cut, 0.0) / max(0.5 * loop_len, 1e-6)
            if mean_w > eff_mean_w:
                continue
            new_hf = float(cand.area) / max(float(cand.convex_hull.area), 1e-9)
            if new_hf >= cur_hf + 0.015 or (loop_len - d_neck >= 6.0 and mean_w <= min(1.5, eff_mean_w)):
                if best_cut is None or loop_len > best_cut[0]:
                    best_cut = (loop_len, cand)

        if best_cut is None:
            e_next = evec
            e_prev = np.roll(coords, 1, axis=0) - coords
            ln = elen
            lp = np.hypot(e_prev[:, 0], e_prev[:, 1])
            cos_a = np.sum(e_next * e_prev, axis=1) / np.maximum(ln * lp, 1e-9)
            ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            tips = np.flatnonzero((ang < 28.0) & (np.minimum(ln, lp) >= 3.0))
            for t in tips.tolist():
                a_idx = (t - 1) % n
                b_idx = (t + 1) % n
                for v_idx, e_start in ((a_idx, b_idx), (b_idx, (a_idx - 1) % n)):
                    p = coords[v_idx]
                    e0, e1 = coords[e_start], coords[(e_start + 1) % n]
                    dv = e1 - e0
                    dl2 = float(dv @ dv)
                    if dl2 < 1e-9:
                        continue
                    s = float(np.clip(((p - e0) @ dv) / dl2, 0.0, 1.0))
                    q = e0 + s * dv
                    d_neck = float(np.hypot(*(p - q)))
                    if d_neck > eff_neck:
                        continue
                    if v_idx == a_idx:
                        pts_new = [q]
                        k = (b_idx + 1) % n
                        while k != a_idx:
                            pts_new.append(coords[k])
                            k = (k + 1) % n
                        pts_new.append(coords[a_idx])
                        loop_len = float(ln[a_idx] + ln[t] + np.hypot(*(q - coords[b_idx])))
                    else:
                        pts_new = [coords[b_idx]]
                        k = (b_idx + 1) % n
                        while k != a_idx:
                            pts_new.append(coords[k])
                            k = (k + 1) % n
                        pts_new.append(q)
                        loop_len = float(np.hypot(*(coords[a_idx] - q)) + ln[a_idx] + ln[t])
                    if len(pts_new) < 3 or loop_len < min_loop_len or loop_len < min_loop_ratio * max(d_neck, 0.3):
                        continue
                    cand = Polygon(np.asarray(pts_new)).buffer(0)
                    if cand.geom_type == "MultiPolygon":
                        cand = max(cand.geoms, key=lambda qg: qg.area)
                    if cand.geom_type != "Polygon" or cand.area <= 1.0:
                        continue
                    area_cut = cur_area - float(cand.area)
                    if area_cut < -1.0 or area_cut > max_area_frac * cur_area:
                        continue
                    mean_w = max(area_cut, 0.0) / max(0.5 * loop_len, 1e-6)
                    if mean_w <= eff_mean_w and (best_cut is None or loop_len > best_cut[0]):
                        best_cut = (loop_len, cand)

        if best_cut is None:
            break
        cur = best_cut[1]
    return cur


def _merge_symbol_triangles(faces: list, src: list[int], inner: list[int]) -> tuple[list, list[int], list[int]]:
    """F237 / F241 / F245 (v7): General cross-item counterpart of ``item_faces`` inner-triangle merge (F158).

    Handles real CAD square-to-round (``vuông tròn``) transitions composed of a trapezoid + inscribed triangle(s):
      - Pass A: connected cluster of >= 2 small triangles (+ central trapezoid/quad sharing >= 50% perimeter OR
        touching >= 2 side triangles with >= 35% perimeter) whose union is a clean convex trapezoid/rectangle
        (``hull_fill >= 0.94``, ``rect_fill >= 0.62``, ``_corners in (4, 5)``, ``par_gap <= 10 deg``).
      - Pass B: strict 1 triangle + 1 compact trapezoid/quad sharing a common edge (``area <= 150``, ``_corners == 4``,
        ``hull_fill >= 0.97``, ``rect_fill >= 0.70``, ``par_gap <= 6 deg``).
    """
    import shapely
    from shapely.geometry import Polygon

    if len(faces) < 2:
        return faces, src, inner
    arr = np.asarray(faces, dtype=object)
    areas = shapely.area(arr)
    simps = shapely.simplify(arr, 0.5)
    crns = np.array([len(v) for v in _bulk_ring_coords(simps)], dtype=np.int64)
    is_tri = (crns == 3) & (areas <= 120.0)
    if int(is_tri.sum()) < 1:
        return faces, src, inner

    cand_m = ((crns == 3) & (areas <= 120.0)) | ((crns == 4) & (areas <= 160.0))
    cand_idx = np.flatnonzero(cand_m)
    if len(cand_idx) < 2:
        return faces, src, inner
    c_arr = arr[cand_idx]
    c_bufs = shapely.buffer(c_arr, 0.35, quad_segs=4)
    c_exts = shapely.get_exterior_ring(c_arr)
    c_perim = np.maximum(shapely.length(c_exts), 1e-9)
    tr = shapely.STRtree(c_arr)
    ai, bi = tr.query(c_bufs, predicate="intersects")
    mk = ai != bi
    ai, bi = ai[mk], bi[mk]
    if not len(ai):
        return faces, src, inner
    sl = shapely.length(shapely.intersection(c_exts[ai], c_bufs[bi]))
    good = sl >= 0.5
    ai, bi, sl = ai[good], bi[good], sl[good]
    c_is_tri = is_tri[cand_idx]
    c_areas = areas[cand_idx]

    # Only link DISJOINT pairs in Pass A (ia < 0.20 * min_area) so overlapping 2/3-sub-quads never pollute
    # elementary triangle clusters; instead, Pass A absorbs any sub-quad strictly contained in the merged trapezoid.
    ia_ab = shapely.area(shapely.intersection(c_arr[ai], c_arr[bi])) if len(ai) else np.zeros(0, dtype=np.float64)
    disj = ia_ab < 0.20 * np.minimum(c_areas[ai], c_areas[bi])
    ai, bi, sl = ai[disj], bi[disj], sl[disj]

    quad_tri_sh = np.zeros(len(cand_idx), dtype=np.float64)
    quad_tri_cnt = np.zeros(len(cand_idx), dtype=np.int64)
    for u_i, v_i, s_v in zip(ai.tolist(), bi.tolist(), sl.tolist()):
        if (not c_is_tri[u_i]) and c_is_tri[v_i]:
            quad_tri_sh[u_i] += s_v
            quad_tri_cnt[u_i] += 1
    valid_node = c_is_tri | (quad_tri_sh >= 0.50 * c_perim) | ((quad_tri_cnt >= 2) & (quad_tri_sh >= 0.35 * c_perim))

    adj: dict[int, list[int]] = {}
    for u_i, v_i in zip(ai.tolist(), bi.tolist()):
        if valid_node[u_i] and valid_node[v_i] and (c_is_tri[u_i] or c_is_tri[v_i]):
            adj.setdefault(u_i, []).append(v_i)
            adj.setdefault(v_i, []).append(u_i)

    visited: set[int] = set()
    drop_set: set[int] = set()
    new_f: list = []
    new_s: list[int] = []
    new_in: list[int] = []
    all_tr = shapely.STRtree(arr)
    # Pass A: >= 2 triangles (+ central trapezoid/quad)
    for u0 in np.flatnonzero(c_is_tri).tolist():
        if u0 in visited:
            continue
        comp: list[int] = []
        q = [u0]
        visited.add(u0)
        while q:
            cur_u = q.pop()
            comp.append(cur_u)
            for nb_u in adj.get(cur_u, ()):
                if nb_u not in visited:
                    visited.add(nb_u)
                    q.append(nb_u)
        if sum(1 for x in comp if c_is_tri[x]) < 2:
            continue
        orig_idxs = [int(cand_idx[x]) for x in comp]
        u = shapely.union_all([faces[k].buffer(0.08, join_style="mitre") for k in orig_idxs]).buffer(-0.08, join_style="mitre")
        if u.geom_type != "Polygon" or u.area <= MIN_AREA or u.area > 300.0:
            continue
        su = np.asarray(shapely.simplify(u, 0.5).exterior.coords)[:-1]
        nc = len(su)
        if nc not in (4, 5):
            continue
        hfill = float(u.area) / max(float(u.convex_hull.area), 1e-9)
        rfill = float(u.area) / max(float(u.minimum_rotated_rectangle.area), 1e-9)
        if hfill >= 0.94 and rfill >= 0.62 and (nc != 4 or _par_gap_deg(su) <= 10.0):
            drop_set.update(orig_idxs)
            # Absorb any partial overlapping sub-quad (e.g. 2/3-triangle union) strictly inside the full merged trapezoid
            u_area = float(u.area)
            for h_sub in all_tr.query(u, predicate="intersects"):
                h_sub = int(h_sub)
                if h_sub in drop_set:
                    continue
                ha = float(areas[h_sub])
                if ha <= 0.0 or ha >= 0.95 * u_area:
                    continue
                if u.intersection(faces[h_sub]).area >= 0.80 * ha:
                    drop_set.add(h_sub)
            new_f.append(Polygon(u.exterior))
            new_s.append(-1)
            new_in.append(len(orig_idxs))

    # Pass B: strict 1 triangle + 1 compact trapezoid/quad sharing a common edge
    used_p = set(drop_set)
    cands = []
    for u_i, v_i, s_v in zip(ai.tolist(), bi.tolist(), sl.tolist()):
        if not (c_is_tri[u_i] and (not c_is_tri[v_i])):
            continue
        oi_t, oi_q = int(cand_idx[u_i]), int(cand_idx[v_i])
        if oi_t in used_p or oi_q in used_p:
            continue
        if not (2.0 <= float(areas[oi_t]) <= 50.0 and float(areas[oi_q]) <= 90.0):
            continue
        if s_v < max(2.0, 0.30 * float(c_perim[u_i])):
            continue
        lq, sq, _ = _mrr_axes(faces[oi_q])
        if lq / max(sq, 1e-6) >= 1.8:
            continue
        u = shapely.union_all([faces[oi_t].buffer(0.08, join_style="mitre"), faces[oi_q].buffer(0.08, join_style="mitre")]).buffer(-0.08, join_style="mitre")
        if u.geom_type != "Polygon" or u.area > 150.0:
            continue
        su = np.asarray(shapely.simplify(u, 0.5).exterior.coords)[:-1]
        if len(su) == 4 and float(u.area) / max(float(u.convex_hull.area), 1e-9) >= 0.97 and _par_gap_deg(su) <= 6.0:
            rfill = float(u.area) / max(float(u.minimum_rotated_rectangle.area), 1e-9)
            if rfill >= 0.70:
                cands.append((rfill, oi_t, oi_q, u))
    for _, oi_t, oi_q, u in sorted(cands, key=lambda q: -q[0]):
        if oi_t in used_p or oi_q in used_p:
            continue
        used_p.add(oi_t); used_p.add(oi_q)
        drop_set.add(oi_t); drop_set.add(oi_q)
        new_f.append(Polygon(u.exterior)); new_s.append(-1); new_in.append(2)

    if not drop_set:
        return faces, src, inner
    out_f = [f for i, f in enumerate(faces) if i not in drop_set] + new_f
    out_s = [s for i, s in enumerate(src) if i not in drop_set] + new_s
    out_in = [v for i, v in enumerate(inner) if i not in drop_set] + new_in
    return out_f, out_s, out_in


def _curved_ink_faces(faces: list, src: list[int], inner: list[int], segs, picked: np.ndarray, curved: np.ndarray) -> tuple[list, list[int], list[int]]:
    """F237: Fast localized ink-hole fallback for unclosed curved Elbows missed by ``_polygonize_segments``.

    Runs ``page_faces(gap=GAP)`` ONLY on picked strokes within 35 pt of a picked curved stroke (avoiding full-page
    buffer cost) and appends only curved faces (>= 15% of perimeter on curves) that do not overlap existing candidates.
    """
    import shapely

    cur_picked = picked & curved
    if not cur_picked.any():
        return faces, src, inner
    m_pk = picked[segs.owner]
    if not m_pk.any():
        return faces, src, inner
    m_cur = cur_picked[segs.owner]
    if not m_cur.any():
        return faces, src, inner

    # Restrict ink buffer to shapes within 35 pt of any picked curved segment (fast numpy bbox pre-filter + STRtree)
    pk_seg = segs.seg[m_pk]
    pk_own = segs.owner[m_pk]
    cur_seg = segs.seg[m_cur]
    cx0 = float(min(cur_seg[:, 0].min(), cur_seg[:, 2].min())) - 36.0
    cx1 = float(max(cur_seg[:, 0].max(), cur_seg[:, 2].max())) + 36.0
    cy0 = float(min(cur_seg[:, 1].min(), cur_seg[:, 3].min())) - 36.0
    cy1 = float(max(cur_seg[:, 1].max(), cur_seg[:, 3].max())) + 36.0
    in_cbox = (
        (np.maximum(pk_seg[:, 0], pk_seg[:, 2]) >= cx0)
        & (np.minimum(pk_seg[:, 0], pk_seg[:, 2]) <= cx1)
        & (np.maximum(pk_seg[:, 1], pk_seg[:, 3]) >= cy0)
        & (np.minimum(pk_seg[:, 1], pk_seg[:, 3]) <= cy1)
    )
    if not in_cbox.any():
        return faces, src, inner
    pk_seg = pk_seg[in_cbox]
    pk_own = pk_own[in_cbox]
    pk_lines = shapely.linestrings(pk_seg.reshape(-1, 2, 2))
    cur_lines = shapely.linestrings(cur_seg.reshape(-1, 2, 2))
    ptree = shapely.STRtree(pk_lines)
    local_picked = np.zeros_like(picked, dtype=bool)
    for c0 in range(0, len(cur_lines), 512):
        _, hit_pk = ptree.query(cur_lines[c0:c0 + 512], predicate="dwithin", distance=35.0)
        if len(hit_pk):
            local_picked[pk_own[hit_pk]] = True
    if not local_picked.any():
        return faces, src, inner

    ink = page_faces(segs, local_picked, gap=GAP, curved=curved)
    if not ink:
        return faces, src, inner
    ctree = shapely.STRtree(cur_lines)
    ftree = shapely.STRtree(np.asarray(faces, dtype=object)) if faces else None
    added_f: list = []
    added_s: list[int] = []
    added_i: list[int] = []
    for f in ink:
        if f.area < 4.0 or f.area > 2500.0:
            continue
        band = f.exterior.buffer(GAP + 0.3, quad_segs=4)
        near_c = ctree.query(band, predicate="intersects")
        if not len(near_c):
            continue
        cl = float(shapely.length(shapely.intersection(cur_lines[near_c], band)).sum())
        if cl < 0.15 * max(f.exterior.length, 1e-9):
            continue
        dup = False
        if ftree is not None:
            for j in ftree.query(f, predicate="intersects"):
                ia = f.intersection(faces[int(j)]).area
                if ia >= 0.40 * min(f.area, faces[int(j)].area):
                    dup = True
                    break
        if not dup:
            added_f.append(f)
            added_s.append(-1)
            added_i.append(1)
    if not added_f:
        return faces, src, inner
    return list(faces) + added_f, list(src) + added_s, list(inner) + added_i


def _split_tangent_seams(faces: list, src: list[int], inner: list[int], segs, picked: np.ndarray, curved: np.ndarray) -> tuple[list, list[int], list[int]]:
    """F245 (v7) / F257 (v12): Split over-merged Duct+Elbow faces (missing CAD flange line) at straight <-> curved-arc tangent seams.

    v12 extends coverage to medium-small merged faces (area >= 25 pt²), gentle-bend merges (hull_fill < 0.92), and
    polyline-approximated arcs (even without PDF Bezier flags), strictly verifying that the cut separates a real
    straight rectangular Duct part (rect_fill >= 0.85, corners <= 5, aspect >= 1.35) from a curved Elbow part so
    clean pure Elbows never over-split."""
    import shapely
    from shapely.geometry import LineString, Point

    if not faces:
        return faces, src, inner
    m = picked[segs.owner]
    if not m.any():
        return faces, src, inner
    cur_m = m & curved[segs.owner]
    if cur_m.any():
        cur_lines = shapely.linestrings(segs.seg[cur_m].reshape(-1, 2, 2))
        ctree = shapely.STRtree(cur_lines)
    else:
        ctree = None

    out_f, out_s, out_in = [], [], []
    for f, s_i, in_i in zip(faces, src, inner):
        fa = float(f.area)
        if fa < 25.0 or f.geom_type != "Polygon":
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue
        hf_f = fa / max(float(f.convex_hull.area), 1e-9)
        if hf_f >= 0.92:
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue
        coords = np.asarray(f.exterior.coords)[:-1]
        nv = len(coords)
        if nv < 8:
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue
        has_cur_hit = bool(ctree is not None and len(ctree.query(f.exterior.buffer(1.0, quad_segs=4), predicate="intersects")))
        if not has_cur_hit and (nv < 10 or hf_f >= 0.90):
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue
        ev = np.roll(coords, -1, 0) - coords
        el = np.hypot(ev[:, 0], ev[:, 1])
        keep_e = el > 1e-4
        if not keep_e.all():
            coords = coords[keep_e]
            nv = len(coords)
            if nv < 8:
                out_f.append(f); out_s.append(s_i); out_in.append(in_i)
                continue
            ev = np.roll(coords, -1, 0) - coords
            el = np.hypot(ev[:, 0], ev[:, 1])
        eu = ev / el[:, None]
        e_lines = shapely.linestrings(np.stack([coords, np.roll(coords, -1, 0)], axis=1))
        e_mid_turn = np.degrees(np.arccos(np.clip(np.sum(eu * np.roll(eu, 1, 0), axis=1), -1.0, 1.0)))
        e_next_turn = np.roll(e_mid_turn, -1)
        is_arc_e = np.zeros(nv, dtype=bool)
        if has_cur_hit and ctree is not None:
            ei_h, _ = ctree.query(shapely.buffer(e_lines, 0.8, quad_segs=4), predicate="intersects")
            if len(ei_h):
                is_arc_e[np.unique(ei_h)] = True
        poly_arc = (el <= 4.0) & (((e_mid_turn >= 2.0) & (e_mid_turn <= 35.0)) | ((e_next_turn >= 2.0) & (e_next_turn <= 35.0)))
        if has_cur_hit:
            is_arc_e |= poly_arc
        else:
            for k_a in range(nv):
                if poly_arc[k_a] and poly_arc[(k_a - 1) % nv] and poly_arc[(k_a + 1) % nv]:
                    is_arc_e[(k_a - 1) % nv] = True
                    is_arc_e[k_a] = True
                    is_arc_e[(k_a + 1) % nv] = True
        if not is_arc_e.any() or is_arc_e.all():
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue

        str_run_len = np.zeros(nv, dtype=np.float64)
        for k in range(nv):
            if is_arc_e[k]:
                continue
            tot = float(el[k])
            j = (k - 1) % nv
            while j != k and (not is_arc_e[j]) and float(eu[j] @ eu[k]) >= 0.99:
                tot += float(el[j]); j = (j - 1) % nv
            j = (k + 1) % nv
            while j != k and (not is_arc_e[j]) and float(eu[j] @ eu[k]) >= 0.99:
                tot += float(el[j]); j = (j + 1) % nv
            str_run_len[k] = tot

        min_run = 5.5 if fa < 80.0 else 7.0
        cuts = []
        ext = f.exterior
        for k in range(nv):
            prev_e = (k - 1) % nv
            if (not is_arc_e[prev_e]) and is_arc_e[k] and str_run_len[prev_e] >= min_run and e_mid_turn[k] <= 25.0:
                st_dir = eu[prev_e]
            elif is_arc_e[prev_e] and (not is_arc_e[k]) and str_run_len[k] >= min_run and e_mid_turn[k] <= 25.0:
                st_dir = eu[k]
            else:
                continue
            pt = coords[k]
            n1 = np.array([-st_dir[1], st_dir[0]])
            if f.contains(Point(pt[0] + 0.5 * n1[0], pt[1] + 0.5 * n1[1])):
                nin = n1
            elif f.contains(Point(pt[0] - 0.5 * n1[0], pt[1] - 0.5 * n1[1])):
                nin = -n1
            else:
                continue
            ray = LineString([pt + 0.05 * nin, pt + 55.0 * nin])
            inter = ray.intersection(ext)
            if inter.is_empty:
                continue
            ic = shapely.get_coordinates(inter)
            dv = ic - pt
            s_vals = dv[:, 0] * nin[0] + dv[:, 1] * nin[1]
            ok_s = (s_vals >= 2.2) & (s_vals <= 55.0)
            if not ok_s.any():
                continue
            s_min = float(s_vals[ok_s].min())
            hit_pt = pt + s_min * nin
            mid_pt = pt + 0.5 * s_min * nin
            if not f.contains(Point(mid_pt[0], mid_pt[1])):
                continue
            if any(float(np.hypot(pt[0] - cp[0], pt[1] - cp[1])) < 4.0 for cp, _ in cuts):
                continue
            cuts.append((pt, hit_pt))

        if not cuts:
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
            continue
        cut_lines = [
            LineString([a - 0.1 * (b - a) / max(np.hypot(*(b - a)), 1e-6),
                        b + 0.1 * (b - a) / max(np.hypot(*(b - a)), 1e-6)])
            for a, b in cuts
        ]
        net = shapely.unary_union([ext, *cut_lines])
        parts = [
            p.buffer(0) for p in shapely.get_parts(shapely.polygonize(shapely.get_parts(net)))
            if p.geom_type == "Polygon" and p.area > MIN_AREA and f.intersection(p).area >= 0.85 * p.area
        ]
        ok_split = False
        if len(parts) >= 2 and abs(sum(p.area for p in parts) - fa) <= 0.05 * fa:
            # For newly expanded regime (fa < 60 or hf >= 0.88 or polyline-only), require a genuine straight Duct stub + curved Elbow!
            if fa >= 60.0 and hf_f < 0.88 and has_cur_hit:
                ok_split = True
            else:
                has_rect = False
                has_bend = False
                for p in parts:
                    pa = float(p.area)
                    lp, sp, _ = _mrr_axes(p)
                    rfill_p = pa / max(lp * sp, 1e-9)
                    crn_p = _corners(p)
                    if rfill_p >= 0.85 and crn_p <= 5 and lp / max(sp, 1e-6) >= 1.35:
                        has_rect = True
                    if rfill_p < 0.85 or crn_p >= 6:
                        has_bend = True
                ok_split = has_rect and has_bend
        if ok_split:
            for p in parts:
                out_f.append(p); out_s.append(-1); out_in.append(1)
        else:
            out_f.append(f); out_s.append(s_i); out_in.append(in_i)
    return out_f, out_s, out_in


def _taper(v: np.ndarray) -> tuple[float, float, int]:
    """For a 4-corner outline: (short / long length of its most parallel pair of opposite sides, angle in degrees between the other pair,
    corners within RIGHT_TOL degrees of a right angle). A duct is (1, 0, 4), a concentric reducer (< 1, > 0, 0), an eccentric one (< 1, > 0, 2).
    Other outlines: (1, 0, number of right corners)."""
    n = len(v)
    if n < 3:
        return 1.0, 0.0, 0
    e = np.roll(v, -1, 0) - v
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    turn = np.abs(((np.roll(ang, -1) - ang + 180) % 360) - 180)
    right = int(np.sum(np.abs(turn - 90) <= RIGHT_TOL))
    if n != 4:
        return 1.0, 0.0, right
    L = np.hypot(e[:, 0], e[:, 1])

    def gap(a, b):  # angle between two sides as lines (0 = parallel)
        d = abs(((ang[a] - ang[b]) % 180))
        return min(d, 180 - d)

    pairs = [(0, 2), (1, 3)]
    par = min(pairs, key=lambda q: gap(*q))
    oth = pairs[1 - pairs.index(par)]
    return float(min(L[par[0]], L[par[1]]) / max(L[par[0]], L[par[1]], 1e-9)), float(gap(*oth)), right


def _mrr_axes(f) -> tuple[float, float, np.ndarray]:
    """(long_side, short_side, unit_long_axis) of face f's minimum rotated rectangle."""
    rr = np.asarray(f.minimum_rotated_rectangle.exterior.coords)[:4]
    if len(rr) < 4:
        return 0.0, 0.0, np.array([1.0, 0.0])
    v0 = rr[1] - rr[0]
    v1 = rr[2] - rr[1]
    l0 = float(np.hypot(v0[0], v0[1]))
    l1 = float(np.hypot(v1[0], v1[1]))
    if l0 >= l1:
        ax = v0 / max(l0, 1e-9)
        return l0, l1, ax
    ax = v1 / max(l1, 1e-9)
    return l1, l0, ax


def _par_gap_deg(v: np.ndarray) -> float:
    """Minimum line-angle difference (deg) between opposite sides of a 4-corner polygon (0 = parallel pair)."""
    if len(v) != 4:
        return 45.0
    e = np.roll(v, -1, 0) - v
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    def gap(a, b):
        d = abs((ang[a] - ang[b]) % 180)
        return min(d, 180 - d)
    return float(min(gap(0, 2), gap(1, 3)))


def _shared_dir(geom) -> np.ndarray | None:
    """Unit direction vector of the dominant line segment in a shared-boundary intersection geometry."""
    import shapely

    best_l, best_v = 0.0, None
    for part in shapely.get_parts(geom):
        if part.geom_type in ("LineString", "LinearRing") and part.length > best_l:
            xy = np.asarray(part.coords)
            if len(xy) >= 2:
                v = xy[-1] - xy[0]
                n = float(np.hypot(v[0], v[1]))
                if n > 1e-6:
                    best_l, best_v = float(part.length), v / n
    return best_v


def _mrr_axes_from_rect(mrr) -> tuple[float, float, np.ndarray]:
    rr = np.asarray(mrr.exterior.coords)[:4]
    if len(rr) < 4:
        return 0.0, 0.0, np.array([1.0, 0.0])
    v0 = rr[1] - rr[0]
    v1 = rr[2] - rr[1]
    l0 = float(np.hypot(v0[0], v0[1]))
    l1 = float(np.hypot(v1[0], v1[1]))
    if l0 >= l1:
        ax = v0 / max(l0, 1e-9)
        return l0, l1, ax
    ax = v1 / max(l1, 1e-9)
    return l1, l0, ax


def _cusps_from_verts(v: np.ndarray) -> int:
    if len(v) < 4:
        return 0
    # Signed shoelace area > 0 means CCW; flip CW rings to match Shapely exterior.is_ccw
    nv = np.roll(v, -1, 0)
    if float(np.sum(v[:, 0] * nv[:, 1] - nv[:, 0] * v[:, 1])) < 0.0:
        v = v[::-1]
    e = np.roll(v, -1, 0) - v
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    turn = ((ang - np.roll(ang, 1) + 180) % 360) - 180
    return int(np.sum(turn <= -CUSP_TURN))


def _bulk_shared_dirs(geoms: np.ndarray) -> list[np.ndarray | None]:
    """Vectorized equivalent of ``[_shared_dir(g) for g in geoms]`` via bulk Shapely C calls."""
    import shapely

    n = len(geoms)
    out: list[np.ndarray | None] = [None] * n
    if not n:
        return out
    parts, idx = shapely.get_parts(geoms, return_index=True)
    if not len(parts):
        return out
    tids = shapely.get_type_id(parts)
    is_line = (tids == 1) | (tids == 2)   # LineString (1) or LinearRing (2)
    if not is_line.any():
        return out
    lparts = parts[is_line]
    lidx = idx[is_line]
    lens = shapely.length(lparts)
    # Keep the longest linear part per parent geometry
    order = np.lexsort((-lens, lidx))
    lidx_s = lidx[order]
    first = np.r_[True, lidx_s[1:] != lidx_s[:-1]]
    win = order[first]
    best_idx = lidx[win]
    best_parts = lparts[win]
    best_lens = lens[win]
    ok = best_lens > 0.0
    if not ok.any():
        return out
    best_idx = best_idx[ok]
    best_parts = best_parts[ok]
    p0 = shapely.get_coordinates(shapely.get_point(best_parts, 0))
    p1 = shapely.get_coordinates(shapely.get_point(best_parts, -1))
    dv = p1 - p0
    dn = np.hypot(dv[:, 0], dv[:, 1])
    valid = dn > 1e-6
    for k_i, v_i, n_i in zip(best_idx[valid].tolist(), dv[valid], dn[valid].tolist()):
        out[k_i] = v_i / n_i
    return out


def _bulk_ring_coords(geoms: np.ndarray) -> list[np.ndarray]:
    """Exterior ring coordinates (without closing duplicate) for an array of Polygons in ONE C call."""
    import shapely

    n = len(geoms)
    rings = shapely.get_exterior_ring(geoms)
    coords, idx = shapely.get_coordinates(rings, return_index=True)
    out = [np.empty((0, 2), dtype=np.float64) for _ in range(n)]
    if not len(idx):
        return out
    starts = np.r_[0, np.flatnonzero(idx[1:] != idx[:-1]) + 1]
    ends = np.r_[starts[1:], len(idx)]
    for g_i, a_i, b_i in zip(idx[starts].tolist(), starts.tolist(), ends.tolist()):
        if b_i - a_i >= 2:
            out[g_i] = coords[a_i:b_i - 1]
    return out


def _covered_line_inter_len(
    lines: np.ndarray,
    line_lens: np.ndarray,
    polys: np.ndarray,
    li: np.ndarray,
    pi: np.ndarray,
    *,
    seg_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Exact ``shapely.length(shapely.intersection(lines[li], polys[pi]))`` with fast-paths:
      1. Prepared ``shapely.covers`` shortcut for fully contained segments (4–10x faster);
      2. Vectorized NumPy Cyrus-Beck exact clipping for simple 4-vertex convex quads (max diff < 1e-12);
      3. GIL-free ThreadPoolExecutor chunking for large (>= 4000) remaining GEOS intersections."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    import shapely

    n = len(li)
    out = np.empty(n, dtype=np.float64)
    if not n:
        return out
    shapely.prepare(polys)
    cov = shapely.covers(polys[pi], lines[li])
    if cov.any():
        out[cov] = line_lens[li[cov]]
    rem = ~cov
    if not rem.any():
        return out

    rem_idx = np.flatnonzero(rem)
    li_r = li[rem_idx]
    pi_r = pi[rem_idx]

    quad_rem = np.zeros(len(rem_idx), dtype=bool)
    if seg_xy is not None and len(rem_idx) >= 64:
        uniq_p = np.unique(pi_r)
        sub_p = polys[uniq_p]
        is_q_sub = (
            (shapely.get_type_id(sub_p) == 3)
            & (shapely.get_num_coordinates(sub_p) == 5)
            & (shapely.get_num_interior_rings(sub_p) == 0)
        )
        if is_q_sub.any():
            q_polys_idx = uniq_p[is_q_sub]
            q_coords = shapely.get_coordinates(shapely.get_exterior_ring(polys[q_polys_idx])).reshape(-1, 5, 2)[:, :4, :]
            qarea2 = np.sum(
                q_coords[:, :, 0] * np.roll(q_coords[:, :, 1], -1, axis=1)
                - np.roll(q_coords[:, :, 0], -1, axis=1) * q_coords[:, :, 1],
                axis=1,
            )
            cw = qarea2 < 0.0
            if cw.any():
                q_coords[cw] = q_coords[cw, ::-1, :]
            qe = np.roll(q_coords, -1, axis=1) - q_coords
            qe_len = np.hypot(qe[:, :, 0], qe[:, :, 1])
            qe_next = np.roll(qe, -1, axis=1)
            q_convex = (
                (np.abs(qarea2) > 1e-9)
                & np.all(qe_len > 1e-9, axis=1)
                & np.all(qe[:, :, 0] * qe_next[:, :, 1] - qe[:, :, 1] * qe_next[:, :, 0] >= -1e-9, axis=1)
            )
            if q_convex.any():
                ok_q_idx = q_polys_idx[q_convex]
                q_coords = q_coords[q_convex]
                qe = qe[q_convex]
                qe_len = qe_len[q_convex]
                q_map = np.full(len(polys), -1, dtype=np.int64)
                q_map[ok_q_idx] = np.arange(len(ok_q_idx), dtype=np.int64)
                qm_all = q_map[pi_r]
                quad_rem = qm_all >= 0
                if quad_rem.any():
                    qm = qm_all[quad_rem]
                    V = q_coords[qm]  # (K, 4, 2)
                    # Unit inward normal for CCW convex quad: (-Ey, Ex) / |E|
                    inv_l = 1.0 / qe_len[qm]
                    Nx = -qe[qm, :, 1] * inv_l
                    Ny = qe[qm, :, 0] * inv_l
                    ss = seg_xy[li_r[quad_rem]]
                    p0x = ss[:, 0:1]
                    p0y = ss[:, 1:2]
                    dx = ss[:, 2:3] - p0x
                    dy = ss[:, 3:4] - p0y
                    num = Nx * (p0x - V[:, :, 0]) + Ny * (p0y - V[:, :, 1])
                    den = Nx * dx + Ny * dy
                    abs_den = np.abs(den)
                    par_out = (abs_den <= 1e-12) & (num < -1e-9)
                    safe_den = np.where(abs_den > 1e-12, den, 1.0)
                    t_hit = np.where(abs_den > 1e-12, -num / safe_den, 0.0)
                    t_enter = np.where(den > 1e-12, t_hit, 0.0)
                    t_exit = np.where(den < -1e-12, t_hit, 1.0)
                    t0_clip = np.maximum(0.0, np.max(t_enter, axis=1))
                    t1_clip = np.minimum(1.0, np.min(t_exit, axis=1))
                    ok_clip = (~np.any(par_out, axis=1)) & (t1_clip > t0_clip)
                    out[rem_idx[quad_rem]] = np.where(ok_clip, (t1_clip - t0_clip) * line_lens[li_r[quad_rem]], 0.0)

    gen = ~quad_rem
    if gen.any():
        gen_idx = rem_idx[gen]
        li_g = li_r[gen]
        pi_g = pi_r[gen]
        n_gen = len(gen_idx)
        if n_gen >= 4000:
            n_w = min(6, geometry_threads())
            chunks = [slice(i * n_gen // n_w, (i + 1) * n_gen // n_w) for i in range(n_w)]

            def _chunk_inter(sl: slice) -> np.ndarray:
                return shapely.length(shapely.intersection(lines[li_g[sl]], polys[pi_g[sl]]))

            with ThreadPoolExecutor(max_workers=n_w) as ex:
                out[gen_idx] = np.concatenate(list(ex.map(_chunk_inter, chunks)))
        else:
            out[gen_idx] = shapely.length(shapely.intersection(lines[li_g], polys[pi_g]))
    return out


def face_features(
    faces: list,
    segs,
    picked: np.ndarray,
    curved: np.ndarray,
    *,
    _ctx: dict | None = None,
    target_start: int = 0,
) -> np.ndarray:
    """Shape + neighbourhood-topology descriptors of every face (FEATURES).

    When ``target_start > 0``, keeps ``faces[:target_start]`` in the spatial index as neighbour context
    while computing expensive buffers, stroke intersections, and features ONLY for ``faces[target_start:]``
    (returning shape ``(len(faces) - target_start, 45)`` with exact parity).
    When ``_ctx`` dict is provided, caches shared geometry/trees for zero-duplication reuse in ``_add_v19_topo_12``.
    """
    import shapely

    n_faces = len(faces)
    t0_idx = max(0, int(target_start))
    n_tgt = n_faces - t0_idx
    if n_tgt <= 0:
        return np.zeros((0, len(FEATURES)))
    faces_arr = np.asarray(faces, dtype=object)
    tgt_faces = faces_arr if t0_idx == 0 else faces_arr[t0_idx:]

    if _ctx is not None and "_picked_cache" in _ctx:
        pc = _ctx["_picked_cache"]
        m = pc["m"]
        m_seg = pc["m_seg"]
        lines = pc["lines"]
        line_lens = pc["line_lens"]
        own = pc["own"]
        is_curve = pc["is_curve"]
        ltree = pc["ltree"]
    else:
        m = picked[segs.owner]
        m_seg = segs.seg[m]
        lines = shapely.linestrings(m_seg.reshape(-1, 2, 2))
        line_lens = np.hypot(m_seg[:, 2] - m_seg[:, 0], m_seg[:, 3] - m_seg[:, 1])
        own = segs.owner[m]
        is_curve = curved[own]
        ltree = shapely.STRtree(lines)

    ftree = shapely.STRtree(faces_arr)
    areas = shapely.area(faces_arr)
    tgt_areas = areas if t0_idx == 0 else areas[t0_idx:]

    # 3a. Query touching faces early so when target_start > 0 we compute MRR/simplify/buffers ONLY on target + touching neighbours!
    touch_bufs_t = shapely.buffer(tgt_faces, GAP * 2, quad_segs=4)
    ti_loc, tj = ftree.query(touch_bufs_t, predicate="intersects")
    keep_t = (ti_loc + t0_idx) != tj
    ti_loc, tj = ti_loc[keep_t], tj[keep_t]

    # Exclude multi-elevation stacked overlaps & strictly nested interior sub-faces from external-neighbor
    # topology so they do not saturate shared_frac -> 1.50:
    #   (1) Comparable-scale multi-elevation stacks (ioa_max >= 0.45, ioa_min >= 0.20, shared wall < 15%).
    #   (2) Small-fitting-over-giant-trunk crossings (ioa_i >= 0.45, a_j > 3*a_i, shared wall < 15%) ONLY
    #       when face i has another real non-overlapping external neighbor (keeping isolated interior
    #       damper/hatch boxes untouched!).
    #   (3) Strictly nested interior sub-faces j inside i (ioa_j >= 0.85, a_j <= 0.70*a_i) ONLY when all
    #       nested sub-faces inside i sum to < 0.80*a_i (unabsorbed V/X-triangles, NEVER composite wrappers!).
    # Fast NumPy bbox pre-filter skips >99% of adjacent non-overlapping pairs.
    if len(ti_loc):
        gi_arr = ti_loc + t0_idx
        fb_all = shapely.bounds(faces_arr)
        dx = np.minimum(fb_all[gi_arr, 2], fb_all[tj, 2]) - np.maximum(fb_all[gi_arr, 0], fb_all[tj, 0])
        dy = np.minimum(fb_all[gi_arr, 3], fb_all[tj, 3]) - np.maximum(fb_all[gi_arr, 1], fb_all[tj, 1])
        bb_ov = np.maximum(dx, 0.0) * np.maximum(dy, 0.0)
        a_i_all = areas[gi_arr]
        a_j_all = areas[tj]
        bb_cand = bb_ov >= 0.45 * np.minimum(a_i_all, a_j_all)
        if bb_cand.any():
            oi = np.flatnonzero(bb_cand)
            ia_o = shapely.area(shapely.intersection(faces_arr[gi_arr[oi]], faces_arr[tj[oi]]))
            a_i_o = a_i_all[oi]
            a_j_o = a_j_all[oi]
            keep_me = np.ones(len(ti_loc), dtype=bool)

            # (1) Comparable-scale multi-elevation stack
            cand_me1 = (ia_o >= 0.45 * np.minimum(a_i_o, a_j_o)) & (ia_o >= 0.20 * np.maximum(a_i_o, a_j_o))
            # (2) Small face i crossing over giant trunk j (> 3x larger) with near-zero shared exterior wall
            cand_me2 = (ia_o >= 0.45 * a_i_o) & (a_j_o > 3.0 * a_i_o)
            # (3) Strictly nested sub-face j sitting >= 85% inside i (a_j <= 0.70 * a_i)
            cand_nest = (ia_o >= 0.85 * a_j_o) & (a_j_o <= 0.70 * a_i_o)

            cand_wall = cand_me1 | cand_me2
            if cand_wall.any():
                ci_w = oi[cand_wall]
                ext_i = shapely.get_exterior_ring(faces_arr[gi_arr[ci_w]])
                ext_j = shapely.get_exterior_ring(faces_arr[tj[ci_w]])
                sh_ext = shapely.length(shapely.intersection(ext_i, shapely.buffer(ext_j, 0.6, quad_segs=2)))
                per_i_w = shapely.length(ext_i)
                per_min = np.minimum(per_i_w, shapely.length(ext_j))
                is_me1_local = cand_me1[cand_wall]
                is_me2_local = cand_me2[cand_wall] & (~is_me1_local)
                # Drop (1) whenever sh_ext < 0.15 * per_min
                drop1 = is_me1_local & (sh_ext < 0.15 * np.maximum(per_min, 1e-9))
                if drop1.any():
                    keep_me[ci_w[drop1]] = False
                # For (2), check that face i has at least one OTHER non-overlapping external neighbor
                cand2_pass = np.flatnonzero(is_me2_local & (sh_ext < 0.15 * np.maximum(per_i_w, 1e-9)))
                if len(cand2_pass):
                    # Build fast lookup of all candidate neighbors per i_loc involved in cand2_pass
                    me2_edges = ci_w[cand2_pass]
                    me2_ilocs = np.unique(ti_loc[me2_edges])
                    has_ext_nb: dict[int, bool] = {}
                    for il in me2_ilocs.tolist():
                        gi0 = t0_idx + il
                        fi0 = faces_arr[gi0]
                        fi0_ext = shapely.get_exterior_ring(fi0)
                        fi0_per = max(float(shapely.length(fi0_ext)), 1e-9)
                        ai0 = float(areas[gi0])
                        nbr_pos = np.flatnonzero(ti_loc == il)
                        ok_ext = False
                        for p_k in nbr_pos.tolist():
                            if not keep_me[p_k]:
                                continue
                            j0 = int(tj[p_k])
                            ia0 = float(fi0.intersection(faces_arr[j0]).area)
                            if ia0 < 0.10 * min(ai0, float(areas[j0])):
                                sw0 = float(fi0_ext.intersection(shapely.buffer(shapely.get_exterior_ring(faces_arr[j0]), 0.6, quad_segs=2)).length)
                                if sw0 >= 0.20 * fi0_per:
                                    ok_ext = True
                                    break
                        has_ext_nb[il] = ok_ext
                    for e_idx in me2_edges.tolist():
                        if has_ext_nb.get(int(ti_loc[e_idx]), False):
                            keep_me[e_idx] = False

            if cand_nest.any():
                # Group nested children per i_loc; drop them ONLY if their union/sum < 0.80 * a_i
                # (i.e. unabsorbed inner V/X triangles, NOT a 2-piece composite partition!)
                nest_by_i: dict[int, list[tuple[int, float]]] = {}
                for loc_n in np.flatnonzero(cand_nest).tolist():
                    e_idx = int(oi[loc_n])
                    if not keep_me[e_idx]:
                        continue
                    nest_by_i.setdefault(int(ti_loc[e_idx]), []).append((e_idx, float(a_j_o[loc_n])))
                for il, lst in nest_by_i.items():
                    ai0 = float(areas[t0_idx + il])
                    if sum(aj_v for _, aj_v in lst) < 0.80 * ai0:
                        for e_idx, _ in lst:
                            keep_me[e_idx] = False

            if not keep_me.all():
                ti_loc, tj = ti_loc[keep_me], tj[keep_me]

    if t0_idx == 0:
        need_idx = np.arange(n_faces, dtype=np.int64)
        uniq_nb = None
    else:
        uniq_nb = np.unique(tj) if len(tj) else np.zeros(0, dtype=np.int64)
        need_idx = np.union1d(np.arange(t0_idx, n_faces, dtype=np.int64), uniq_nb)

    # Vectorized per-face geometry computations in Shapely C (quad_segs=4 is ~3x faster with <0.02 pt diff on 0.6-1.2 pt buffers)
    mrrs_need = shapely.minimum_rotated_rectangle(faces_arr if t0_idx == 0 else faces_arr[need_idx])
    mrr_verts_need = _bulk_ring_coords(mrrs_need)
    mrr_info: list[tuple[float, float, np.ndarray]] = [(0.0, 0.0, np.array([1.0, 0.0]))] * n_faces
    for gi_m, rr in zip(need_idx.tolist(), mrr_verts_need):
        if len(rr) < 4:
            continue
        v0 = rr[1] - rr[0]
        v1 = rr[2] - rr[1]
        l0 = float(np.hypot(v0[0], v0[1]))
        l1 = float(np.hypot(v1[0], v1[1]))
        if l0 >= l1:
            mrr_info[gi_m] = (l0, l1, v0 / max(l0, 1e-9))
        else:
            mrr_info[gi_m] = (l1, l0, v1 / max(l1, 1e-9))

    hull_areas_t = shapely.area(shapely.convex_hull(tgt_faces))
    ext_rings_t = shapely.get_exterior_ring(tgt_faces)
    raw_rlens_t = shapely.length(ext_rings_t)
    rlens_t = np.maximum(raw_rlens_t, 1e-9)
    bands_t = shapely.buffer(ext_rings_t, GAP + 0.3, quad_segs=4)

    simps_need = shapely.simplify(faces_arr if t0_idx == 0 else faces_arr[need_idx], 0.5)
    simp_verts_need = _bulk_ring_coords(simps_need)
    if t0_idx == 0:
        simp_verts = simp_verts_need
        cents = shapely.get_coordinates(shapely.centroid(faces_arr))
        bufs = shapely.buffer(faces_arr, 0.6, quad_segs=4)
    else:
        simp_verts = [np.empty((0, 2), dtype=np.float64) for _ in range(n_faces)]
        for gi_s, sv in zip(need_idx.tolist(), simp_verts_need):
            simp_verts[gi_s] = sv
        cents = np.zeros((n_faces, 2), dtype=np.float64)
        if len(need_idx):
            cents[need_idx] = shapely.get_coordinates(shapely.centroid(faces_arr[need_idx]))
        bufs = None
        nb_bufs = shapely.buffer(faces_arr[uniq_nb], 0.6, quad_segs=4) if len(uniq_nb) else np.empty(0, dtype=object)

    # 1. Bulk outline stroke coverage, arc share, and unique stroke counts
    fi_r, li_r = ltree.query(ext_rings_t, predicate="dwithin", distance=GAP + 0.3)
    cov_sum = np.zeros(n_tgt, dtype=np.float64)
    arc_num = np.zeros(n_tgt, dtype=np.float64)
    n_strokes = np.zeros(n_tgt, dtype=np.int64)
    if len(fi_r):
        cov_all = _covered_line_inter_len(lines, line_lens, bands_t, li_r, fi_r, seg_xy=m_seg)
        cov_sum = np.bincount(fi_r, weights=cov_all, minlength=n_tgt)
        arc_num = np.bincount(fi_r, weights=cov_all * is_curve[li_r], minlength=n_tgt)
        ord_r = np.argsort(fi_r, kind="quicksort")
        fi_s, own_s = fi_r[ord_r], own[li_r[ord_r]]
        chg = np.flatnonzero(fi_s[1:] != fi_s[:-1]) + 1
        starts = np.r_[0, chg]
        ends = np.r_[chg, len(fi_s)]
        for f_i, a_i, b_i in zip(fi_s[starts].tolist(), starts.tolist(), ends.tolist()):
            n_strokes[f_i] = len(set(own_s[a_i:b_i].tolist()))

    # 2. Bulk inner ink length (faces with area > 4, computing negative buffer ONCE per big face)
    ink_in = np.zeros(n_tgt, dtype=np.float64)
    big_t = np.flatnonzero(tgt_areas > 4.0)
    inners_t = None
    if len(big_t):
        inners_t = shapely.buffer(tgt_faces[big_t], -GAP - 0.3, quad_segs=4)
        bi_in, li_in = ltree.query(inners_t, predicate="intersects")
        if len(bi_in):
            in_lens = _covered_line_inter_len(lines, line_lens, inners_t, li_in, bi_in, seg_xy=m_seg)
            ink_in[big_t] = np.bincount(bi_in, weights=in_lens, minlength=len(big_t))

    # 3. Bulk touching faces & shared boundary intersections (single pass for 30 + 11 v7 CAD topology features)
    touch_cnt = np.bincount(ti_loc, minlength=n_tgt) if len(ti_loc) else np.zeros(n_tgt, dtype=np.int64)

    nb_sh_lens: list[list[float]] = [[] for _ in range(n_tgt)]
    nb_areas_l: list[list[float]] = [[] for _ in range(n_tgt)]
    nb_v7: list[list[tuple[int, float, object, np.ndarray | None]]] = [[] for _ in range(n_tgt)]
    collinear_a = np.zeros(n_tgt, dtype=np.int64)
    ortho_a = np.zeros(n_tgt, dtype=np.int64)
    t_side_a = np.zeros(n_tgt, dtype=np.int64)
    t_side_max_a = np.zeros(n_tgt, dtype=np.float64)
    end_match_a = np.zeros(n_tgt, dtype=np.int64)

    if len(ti_loc):
        if t0_idx == 0:
            tj_bufs = bufs[tj]
        else:
            nb_pos = np.searchsorted(uniq_nb, tj)
            tj_bufs = nb_bufs[nb_pos]
        inters = shapely.intersection(ext_rings_t[ti_loc], tj_bufs)
        slens = shapely.length(inters)
        good_nb = slens >= 1.5
        if good_nb.any():
            ig_good = inters[good_nb]
            sdirs = _bulk_shared_dirs(ig_good)
            for i_loc, j_f, sl, ig, sdir in zip(ti_loc[good_nb].tolist(), tj[good_nb].tolist(), slens[good_nb].tolist(), ig_good, sdirs):
                nb_sh_lens[i_loc].append(sl)
                nb_areas_l[i_loc].append(float(areas[j_f]))
                nb_v7[i_loc].append((j_f, float(sl), ig, sdir))
                ax_i = mrr_info[t0_idx + i_loc][2]
                lj, sj, ax_j = mrr_info[j_f]
                dot_ax = abs(float(ax_i[0] * ax_j[0] + ax_i[1] * ax_j[1]))
                if dot_ax >= 0.85:
                    collinear_a[i_loc] += 1
                elif dot_ax <= 0.35:
                    ortho_a[i_loc] += 1
                if sdir is not None:
                    dot_j = abs(float(sdir[0] * ax_j[0] + sdir[1] * ax_j[1]))
                    if lj >= 1.45 * max(sj, 1e-6) and dot_j >= 0.75 and sl < 0.75 * lj:
                        t_side_a[i_loc] += 1
                        r_val = lj / max(sl, 1.0)
                        if r_val > t_side_max_a[i_loc]:
                            t_side_max_a[i_loc] = r_val
                    elif (lj < 1.45 * max(sj, 1e-6) or dot_j <= 0.45) and 0.55 * max(sj, 1e-6) <= sl <= 1.35 * max(sj, 1e-6):
                        end_match_a[i_loc] += 1

    # 4. F245 (v7): 11 physical CAD topology & all-stroke interior-symbol descriptors (fast pure-NumPy + grid pre-filter)
    extra = np.zeros((n_tgt, 11), dtype=np.float64)
    short_arr = np.array([q[1] for q in mrr_info], dtype=np.float64)
    edge_info: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = [[] for _ in range(n_faces)]
    for gi_e in need_idx.tolist():
        v = simp_verts[gi_e]
        if len(v) >= 3:
            elst = []
            for k in range(len(v)):
                a, b = v[k], v[(k + 1) % len(v)]
                dv = b - a
                dl = float(np.hypot(dv[0], dv[1]))
                if dl > 1e-6:
                    elst.append((a, b, dv / dl, dl))
            edge_info[gi_e] = elst

    def _nb_collinear_edge_len(j_idx: int, seg_a: np.ndarray, seg_b: np.ndarray, seg_u: np.ndarray, tol: float = 0.85) -> float:
        """Pure-NumPy collinear segment-overlap check (~200x faster than Shapely buffer/intersects in Python loops)."""
        ux, uy = float(seg_u[0]), float(seg_u[1])
        ax0, ay0 = float(seg_a[0]), float(seg_a[1])
        s_end = (float(seg_b[0]) - ax0) * ux + (float(seg_b[1]) - ay0) * uy
        s_lo, s_hi = (0.0, s_end) if s_end >= 0.0 else (s_end, 0.0)
        best = 0.0
        for a, b, eu, dl in edge_info[j_idx]:
            if abs(ux * float(eu[0]) + uy * float(eu[1])) < 0.88:
                continue
            dx0, dy0 = float(a[0]) - ax0, float(a[1]) - ay0
            dx1, dy1 = float(b[0]) - ax0, float(b[1]) - ay0
            p0 = abs(-uy * dx0 + ux * dy0)
            p1 = abs(-uy * dx1 + ux * dy1)
            if min(p0, p1) > tol and (p0 > tol or p1 > tol):
                s0_p = -uy * dx0 + ux * dy0
                s1_p = -uy * dx1 + ux * dy1
                if s0_p * s1_p > 0.0:
                    continue
            t0 = dx0 * ux + dy0 * uy
            t1 = dx1 * ux + dy1 * uy
            if max(t0, t1) >= s_lo - tol and min(t0, t1) <= s_hi + tol:
                if dl > best:
                    best = dl
        return best

    def _edge_touch_len(j_idx: int, pa: np.ndarray, pb: np.ndarray, eu: np.ndarray, elen_val: float, tol: float = 0.75) -> float:
        """Pure-NumPy overlap length of neighbour j_idx's collinear boundary edges along edge (pa -> pb)."""
        ux, uy = float(eu[0]), float(eu[1])
        ax0, ay0 = float(pa[0]), float(pa[1])
        tot = 0.0
        for a, b, ju, dl in edge_info[j_idx]:
            if abs(ux * float(ju[0]) + uy * float(ju[1])) < 0.85:
                continue
            dx0, dy0 = float(a[0]) - ax0, float(a[1]) - ay0
            dx1, dy1 = float(b[0]) - ax0, float(b[1]) - ay0
            if min(abs(-uy * dx0 + ux * dy0), abs(-uy * dx1 + ux * dy1)) > tol:
                continue
            t0 = dx0 * ux + dy0 * uy
            t1 = dx1 * ux + dy1 * uy
            ov = min(elen_val, max(t0, t1)) - max(0.0, min(t0, t1))
            if ov > 0.0:
                tot += ov
        return tot

    for i_loc in range(n_tgt):
        gi = t0_idx + i_loc
        nbs = nb_v7[i_loc]
        my_s = max(short_arr[gi], 1.0)
        if nbs:
            s_ratios = [short_arr[j] / my_s for j, _, _, _ in nbs]
            extra[i_loc, 6] = min(max(s_ratios), 10.0)
            extra[i_loc, 7] = min(min(s_ratios), 10.0)
            overhangs = []
            for j, sl, ig, sdir in nbs:
                if sdir is not None:
                    coords = shapely.get_coordinates(ig)
                    if len(coords) >= 2:
                        nb_el = _nb_collinear_edge_len(j, coords[0], coords[-1], sdir)
                        if nb_el > 0.0:
                            overhangs.append(nb_el / max(sl, 1.0))
            if overhangs:
                extra[i_loc, 0] = min(max(overhangs), 20.0)
                extra[i_loc, 1] = min(min(overhangs), 20.0)

        v = simp_verts[gi]
        if len(v) == 4 and nbs:
            ev = np.roll(v, -1, 0) - v
            el = np.hypot(ev[:, 0], ev[:, 1])
            ang = np.degrees(np.arctan2(ev[:, 1], ev[:, 0]))

            def _eg(a_i, b_i):
                d = abs((ang[a_i] - ang[b_i]) % 180.0)
                return min(d, 180.0 - d)

            g02, g13 = _eg(0, 2), _eg(1, 3)

            def _eval_pair(pair_k: tuple[int, int]):
                wk, nk = (pair_k[0], pair_k[1]) if el[pair_k[0]] >= el[pair_k[1]] else (pair_k[1], pair_k[0])
                wl, nl = float(el[wk]), float(el[nk])
                wu, nu = ev[wk] / max(wl, 1e-6), ev[nk] / max(nl, 1e-6)
                wa_, wb_ = v[wk], v[(wk + 1) % 4]
                na_, nb_ = v[nk], v[(nk + 1) % 4]
                wn, nn, wov = [], [], 0.0
                for j, _, _, _ in nbs:
                    wl_hit = _edge_touch_len(j, wa_, wb_, wu, wl)
                    if wl_hit >= 0.45 * wl:
                        nb_el = _nb_collinear_edge_len(j, wa_, wb_, wu)
                        ov = nb_el / max(wl, 1.0) if nb_el > 0.0 else 1.0
                        wn.append((j, ov))
                        if ov > wov:
                            wov = ov
                    nl_hit = _edge_touch_len(j, na_, nb_, nu, nl)
                    if nl_hit >= 0.45 * nl:
                        nb_el = _nb_collinear_edge_len(j, na_, nb_, nu)
                        ov = nb_el / max(nl, 1.0) if nb_el > 0.0 else 1.0
                        nn.append((j, ov))
                return wn, nn, wov

            if g02 <= 8.0 and g13 <= 8.0:
                par = (0, 2) if (el[0] + el[2]) <= (el[1] + el[3]) else (1, 3)
            else:
                par = (0, 2) if g02 <= g13 else (1, 3)
            w_nbs, n_nbs, w_ov = _eval_pair(par)
            extra[i_loc, 2] = float((1 if w_nbs else 0) + (1 if n_nbs else 0))
            extra[i_loc, 3] = min(w_ov, 20.0)
            extra[i_loc, 4] = 1.0 if any(jn != jw for jw, _ in w_nbs for jn, _ in n_nbs) or (n_nbs and not w_nbs) else 0.0
            coax = 0.0
            ci = cents[gi]
            for jw, ov_w in w_nbs:
                if ov_w > 1.38:
                    continue
                vw_c = cents[jw] - ci
                nw_c = float(np.hypot(vw_c[0], vw_c[1]))
                if nw_c < 1e-6:
                    continue
                vw_u = vw_c / nw_c
                for jn, ov_n in n_nbs:
                    if jn == jw or ov_n > 1.38:
                        continue
                    vn_c = cents[jn] - ci
                    nn_c = float(np.hypot(vn_c[0], vn_c[1]))
                    if nn_c < 1e-6:
                        continue
                    if float(vw_u @ (vn_c / nn_c)) < -0.25:
                        coax = 1.0
                        break
                if coax > 0.0:
                    break
            extra[i_loc, 5] = coax

    all_tree = None
    sub_seg = None
    sub_lines = None
    sub_lens = None
    sub_is_unp = None
    if len(segs.seg):
        # Fast 2D occupancy-grid pre-filter in pure NumPy: skips ~95% of background strokes on dense 600k-seg A0 pages!
        all_seg = segs.seg
        fb = shapely.bounds(tgt_faces)
        gx0 = float(fb[:, 0].min()) - 2.0
        gy0 = float(fb[:, 1].min()) - 2.0
        gx1 = float(fb[:, 2].max()) + 2.0
        gy1 = float(fb[:, 3].max()) + 2.0
        sx0 = np.minimum(all_seg[:, 0], all_seg[:, 2])
        sx1 = np.maximum(all_seg[:, 0], all_seg[:, 2])
        sy0 = np.minimum(all_seg[:, 1], all_seg[:, 3])
        sy1 = np.maximum(all_seg[:, 1], all_seg[:, 3])
        near_f = (sx1 >= gx0) & (sx0 <= gx1) & (sy1 >= gy0) & (sy0 <= gy1)
        if near_f.any():
            cell = 8.0
            nx = min(max(int((gx1 - gx0) / cell) + 2, 1), 4096)
            ny = min(max(int((gy1 - gy0) / cell) + 2, 1), 4096)
            inv_cx = nx / max(gx1 - gx0, 1.0)
            inv_cy = ny / max(gy1 - gy0, 1.0)
            occ = np.zeros((ny, nx), dtype=bool)
            fx0_c = np.clip(((fb[:, 0] - 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
            fx1_c = np.clip(((fb[:, 2] + 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
            fy0_c = np.clip(((fb[:, 1] - 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
            fy1_c = np.clip(((fb[:, 3] + 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
            for k_f in range(n_tgt):
                occ[fy0_c[k_f]:fy1_c[k_f] + 1, fx0_c[k_f]:fx1_c[k_f] + 1] = True
            cand_all = np.flatnonzero(near_f)
            cx_a = np.clip(((sx0[cand_all] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
            cx_b = np.clip(((sx1[cand_all] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
            cy_a = np.clip(((sy0[cand_all] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
            cy_b = np.clip(((sy1[cand_all] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
            hit_grid = (
                occ[cy_a, cx_a] | occ[cy_b, cx_b] | occ[cy_a, cx_b] | occ[cy_b, cx_a]
                | ((cx_b - cx_a) > 1) | ((cy_b - cy_a) > 1)
            )
            sub_idx = cand_all[hit_grid]
        else:
            sub_idx = np.zeros(0, dtype=np.int64)

        if len(sub_idx):
            sub_seg = all_seg[sub_idx]
            sub_lens = np.hypot(sub_seg[:, 2] - sub_seg[:, 0], sub_seg[:, 3] - sub_seg[:, 1])
            sub_is_unp = ~m[sub_idx]
            sub_lines = shapely.linestrings(sub_seg.reshape(-1, 2, 2))
            all_tree = shapely.STRtree(sub_lines)

            big_all = np.flatnonzero(tgt_areas > 2.5)
            if len(big_all):
                inners_all = shapely.buffer(tgt_faces[big_all], -0.35, quad_segs=4)
                out_bufs_all = shapely.buffer(tgt_faces[big_all], 0.6, quad_segs=4)
                bi_in, li_in = all_tree.query(inners_all, predicate="intersects")
                if len(bi_in):
                    in_lens = _covered_line_inter_len(sub_lines, sub_lens, inners_all, li_in, bi_in, seg_xy=sub_seg)
                    all_in = np.bincount(bi_in, weights=in_lens, minlength=len(big_all))
                    extra[big_all, 8] = np.minimum(all_in / rlens_t[big_all], 3.0)

                    ord_b = np.argsort(bi_in, kind="quicksort")
                    bi_s, li_s, il_s = bi_in[ord_b], li_in[ord_b], in_lens[ord_b]
                    chg = np.flatnonzero(bi_s[1:] != bi_s[:-1]) + 1
                    starts = np.r_[0, chg]
                    ends = np.r_[chg, len(bi_s)]
                    for b_loc, a_i, e_i in zip(bi_s[starts].tolist(), starts.tolist(), ends.tolist()):
                        fi_loc = int(big_all[b_loc])
                        v = simp_verts[t0_idx + fi_loc]
                        if len(v) != 4:
                            continue
                        hs = li_s[a_i:e_i]
                        if len(hs) < 2 or len(hs) > 24:
                            continue
                        ils = il_s[a_i:e_i]
                        ev = np.roll(v, -1, 0) - v
                        e_ang = np.degrees(np.arctan2(ev[:, 1], ev[:, 0])) % 180.0
                        ob = out_bufs_all[b_loc]
                        diag_angs = []
                        for h_i, in_l in zip(hs.tolist(), ils.tolist()):
                            fl = float(sub_lens[h_i])
                            if fl < 1.0 or in_l < 0.45 * fl:
                                continue
                            p0, p1 = sub_seg[h_i, :2], sub_seg[h_i, 2:]
                            ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0)
                            d = np.abs(e_ang - ang)
                            if float(np.minimum(d, 180.0 - d).min()) < 10.0:
                                continue
                            c0 = float(np.hypot(v[:, 0] - p0[0], v[:, 1] - p0[1]).min())
                            c1 = float(np.hypot(v[:, 0] - p1[0], v[:, 1] - p1[1]).min())
                            if c0 > 1.6 and c1 > 1.6:
                                continue
                            if float(shapely.length(shapely.intersection(sub_lines[h_i], ob))) < 0.88 * fl:
                                continue
                            diag_angs.append(ang)
                        if 2 <= len(diag_angs) <= 8:
                            a0 = diag_angs[0]
                            if any(min(abs(q - a0), 180.0 - abs(q - a0)) >= 15.0 for q in diag_angs[1:]):
                                extra[fi_loc, 9] = 1.0

            # Reuse the single all_tree for #11 (unpicked strokes touching perimeter) — zero second STRtree!
            if sub_is_unp.any():
                ring_bufs = shapely.buffer(ext_rings_t, 1.2, quad_segs=4)
                fi_u, li_u = all_tree.query(ring_bufs, predicate="intersects")
                if len(fi_u):
                    unp_hit = sub_is_unp[li_u]
                    if unp_hit.any():
                        fi_u, li_u = fi_u[unp_hit], li_u[unp_hit]
                        ul = _covered_line_inter_len(sub_lines, sub_lens, ring_bufs, li_u, fi_u, seg_xy=sub_seg)
                        extra[:, 10] = np.log1p(np.bincount(fi_u, weights=ul, minlength=n_tgt))

    out = np.empty((n_tgt, len(FEATURES)), dtype=np.float64)
    for i_loc in range(n_tgt):
        gi = t0_idx + i_loc
        long_, short, _ = mrr_info[gi]
        area_i = float(tgt_areas[i_loc])
        rlen = float(rlens_t[i_loc])
        cs = float(cov_sum[i_loc])
        arc = float(arc_num[i_loc] / max(cs, 1e-9)) if cs > 0.0 else 0.0
        simp_v = simp_verts[gi]
        corners = len(simp_v)
        side_ratio, skew, right = _taper(simp_v)
        par_gap = _par_gap_deg(simp_v)
        n_cusps = _cusps_from_verts(simp_v)
        stroke_cov = min(cs / rlen, 2.0)

        sh_lens = nb_sh_lens[i_loc]
        nb_areas = nb_areas_l[i_loc]
        nb_cnt = len(sh_lens)
        t_cnt_i = int(touch_cnt[i_loc])
        raw_sh = sum(sh_lens) / rlen
        if raw_sh > 0.95 and nb_cnt >= 3:
            # Prevent double/triple-counting the SAME exterior edge when a clean non-overlapping face
            # touches an equipment/silencer outer box AND 10-25 overlapping inner baffle sub-faces along
            # that same exterior edge! Strictly overlapping neighbors (ia >= 8% min area) still sum normally
            # so overlapping bad faces keep shared_frac -> 1.50.
            fi_g = faces_arr[gi]
            ext_igs = []
            ext_js = []
            ov_sh = 0.0
            for j_nb, sl_nb, ig_nb, _ in nb_v7[i_loc]:
                ia_nb = float(fi_g.intersection(faces_arr[j_nb]).area)
                if ia_nb < 0.08 * min(area_i, float(areas[j_nb])):
                    ext_igs.append(ig_nb)
                    ext_js.append(j_nb)
                else:
                    ov_sh += sl_nb
            if len(ext_igs) >= 2:
                ext_union_len = float(shapely.length(shapely.union_all(ext_igs)))
                shared_frac = min((ext_union_len + ov_sh) / rlen, 1.5)
                # Deduplicate external sub-faces strictly contained (>= 85%) inside another external neighbor
                if len(ext_js) >= 4:
                    ext_js_sorted = sorted(ext_js, key=lambda jj: float(areas[jj]), reverse=True)
                    kept_ext: list[int] = []
                    for jj in ext_js_sorted:
                        aj = float(areas[jj])
                        if any(float(areas[kk]) >= 1.25 * aj and float(faces_arr[jj].intersection(faces_arr[kk]).area) >= 0.85 * aj for kk in kept_ext):
                            continue
                        kept_ext.append(jj)
                    red_drop = len(ext_js) - len(kept_ext)
                    if red_drop > 0:
                        nb_cnt = max(nb_cnt - red_drop, 1)
                        t_cnt_i = max(t_cnt_i - red_drop, 1)
            else:
                shared_frac = min(raw_sh, 1.5)
        else:
            shared_frac = min(raw_sh, 1.5)
        if len(sh_lens) >= 2:
            top2 = sorted(sh_lens, reverse=True)[:2]
            w_diff = top2[1] / max(top2[0], 1e-6)
        else:
            w_diff = 1.0
        max_ar = float(np.log1p(max(nb_areas) / max(area_i, 1.0))) if nb_areas else 0.0
        min_ar = float(np.log1p(min(nb_areas) / max(area_i, 1.0))) if nb_areas else 0.0
        max_sh_short = (max(sh_lens) / max(short, 1e-6)) if sh_lens else 0.0

        out[i_loc, :30] = (
            np.log1p(area_i), np.log1p(long_), np.log1p(short), long_ / max(short, 1e-6), area_i / max(long_ * short, 1e-9),
            area_i / max(float(hull_areas_t[i_loc]), 1e-9), min(corners, 20), arc, np.log1p(rlen),
            4 * np.pi * area_i / max(rlen ** 2, 1e-9), int(n_strokes[i_loc]), np.log1p(ink_in[i_loc]), t_cnt_i,
            side_ratio, skew, right,
            nb_cnt, shared_frac, int(collinear_a[i_loc]), int(ortho_a[i_loc]), int(t_side_a[i_loc]), min(float(t_side_max_a[i_loc]), 30.0),
            int(end_match_a[i_loc]), w_diff, max_ar, min_ar, min(max_sh_short, 5.0),
            n_cusps, par_gap, stroke_cov,
        )
    out[:, 30:41] = extra
    out[:, 41] = np.clip((1.0 - out[:, 13]) * out[:, 14], 0.0, 90.0)                      # taper_strength
    out[:, 42] = np.minimum(out[:, 38] / np.maximum(out[:, 29], 0.25), 15.0)              # ink_density_ratio
    out[:, 43] = np.minimum(out[:, 36] / np.maximum(out[:, 37], 0.10), 20.0)              # nb_short_span_ratio
    out[:, 44] = np.clip(out[:, 5] - out[:, 4], -1.0, 1.0)                                # hull_rect_gap
    # F254 (v10): Crossing-safe log_ink_inside — subtract ONLY genuine both-end pass-through crossing strokes
    has_ink = np.flatnonzero(out[:, 11] > 0.05)
    if len(has_ink) and len(m_seg):
        long_m = line_lens > 11.0
        if long_m.any():
            l_seg = m_seg[long_m]
            l_len = line_lens[long_m]
            l_lines = lines[long_m]
            ltree_p = shapely.STRtree(l_lines)
            faces_sub = tgt_faces[has_ink]
            # Reuse inners_t when all has_ink are in big_t, else compute buffer(-GAP-0.3)
            if inners_t is not None and len(big_t):
                big_map = np.full(n_tgt, -1, dtype=np.int64)
                big_map[big_t] = np.arange(len(big_t), dtype=np.int64)
                hm = big_map[has_ink]
                if (hm >= 0).all():
                    inners_p = inners_t[hm]
                else:
                    inners_p = shapely.buffer(faces_sub, -GAP - 0.3, quad_segs=4)
            else:
                inners_p = shapely.buffer(faces_sub, -GAP - 0.3, quad_segs=4)
            bi_p, li_p = ltree_p.query(inners_p, predicate="intersects")
            if len(bi_p):
                d0 = shapely.distance(faces_sub[bi_p], shapely.points(l_seg[li_p, :2]))
                d1 = shapely.distance(faces_sub[bi_p], shapely.points(l_seg[li_p, 2:]))
                is_both_pass = (d0 >= 5.0) & (d1 >= 5.0)
                if is_both_pass.any():
                    bi_k, li_k = bi_p[is_both_pass], li_p[is_both_pass]
                    pass_len = _covered_line_inter_len(l_lines, l_len, inners_p, li_k, bi_k, seg_xy=l_seg)
                    sub_pass = np.bincount(bi_k, weights=pass_len, minlength=len(has_ink))
                    out[has_ink, 11] = np.log1p(np.maximum(np.expm1(out[has_ink, 11]) - sub_pass, 0.0))

    if _ctx is not None:
        _ctx.update({
            "target_start": t0_idx,
            "n_faces": n_faces,
            "n_tgt": n_tgt,
            "faces_arr": faces_arr,
            "tgt_faces": tgt_faces,
            "areas": areas,
            "tgt_areas": tgt_areas,
            "ext_rings_t": ext_rings_t,
            "raw_rlens_t": raw_rlens_t,
            "big_t": big_t,
            "inners_t": inners_t,
            "simp_verts": simp_verts,
            "cents": cents,
            "edge_info": edge_info,
            "ftree": ftree,
            "touch_bufs_t": touch_bufs_t,
            "ti_loc": ti_loc,
            "tj": tj,
            "all_tree": all_tree,
            "sub_seg": sub_seg,
            "sub_lines": sub_lines,
            "sub_lens": sub_lens,
            "sub_is_unp": sub_is_unp,
            "_picked_cache": {
                "m": m,
                "m_seg": m_seg,
                "lines": lines,
                "line_lens": line_lens,
                "own": own,
                "is_curve": is_curve,
                "ltree": ltree,
            },
        })
    return out


# ---- post-processing step (F151): faces named by a classifier, added where the logic left nothing -------------------------------------

PICK_THR = 0.3     # strokes with p >= this draw the faces (chosen on the train pages, F151)
FACE_CONF = 0.5    # a face becomes an object when its class probability >= this (chosen on the train pages, cross-fitted by document)
COVERED = 0.3      # a face more than this share inside the logic's objects belongs to the logic
CLASSES = ("none", "Duct", "Elbow", "Elbow vuông", "Concentric Reducer", "Eccentric Reducer", "Chân rẽ", "Tee")   # Tee: out of the
# 6-class benchmark (scored as nothing) but a real object of the drawings; without it a tee face was called an Elbow (F152)


SCALE_REL_6 = ("rel_short_med", "rel_short_p90", "rel_long_med", "rel_area_med", "page_log_p90", "nb_rel_short_p90")
FEATURES_51 = tuple(FEATURES) + SCALE_REL_6
V19_TOPO_12 = (
    "picked_ink_in_ratio",
    "unpicked_ink_in_ratio",
    "rect_any_end_caps",
    "rect_any_wide_ovh",
    "rect_any_coaxial",
    "is_flush_end_cap",
    "is_side_wall_tap",
    "nb_max_width_match",
    "contained_frac",
    "concave_bays",
    "sharp_cusps_35",
    "geom_ports",
)
FEATURES_63 = FEATURES_51 + V19_TOPO_12


def _add_scale_rel_6(X45: np.ndarray, *, ref_X45: np.ndarray | None = None) -> np.ndarray:
    """Append 6 page-scale-normalized features on top of 45-column X for scale-invariant 51f classifiers.
    When ``ref_X45`` is provided, page scale quantiles (med_s, p90_s, med_l, med_a) are computed on ``ref_X45``."""
    n = len(X45)
    if not n:
        return np.zeros((0, 51), dtype=np.float64)
    X = np.asarray(X45, dtype=np.float64)
    R = np.asarray(ref_X45, dtype=np.float64) if (ref_X45 is not None and len(ref_X45)) else X
    r_area = np.expm1(np.clip(R[:, 0], 0.0, 20.0))
    r_long = np.expm1(np.clip(R[:, 1], 0.0, 12.0))
    r_short = np.expm1(np.clip(R[:, 2], 0.0, 12.0))
    r_asp = R[:, 3]
    r_rcrn = R[:, 15]
    ref = (r_short >= 1.2) & (r_rcrn >= 3) & (r_asp >= 1.5)
    if int(ref.sum()) < 3:
        ref = r_short >= 1.2
    if int(ref.sum()) < 3:
        ref = np.ones(len(R), dtype=bool)
    med_s = max(float(np.median(r_short[ref])), 1.2)
    p90_s = max(float(np.percentile(r_short[ref], 90)), 1.8)
    med_l = max(float(np.median(r_long[ref])), 2.5)
    med_a = max(float(np.median(r_area[ref])), 3.0)

    area = np.expm1(np.clip(X[:, 0], 0.0, 20.0))
    long_ = np.expm1(np.clip(X[:, 1], 0.0, 12.0))
    short = np.expm1(np.clip(X[:, 2], 0.0, 12.0))
    nb_max_sr = X[:, 36]
    ext = np.empty((n, 6), dtype=np.float64)
    ext[:, 0] = np.minimum(short / med_s, 15.0)
    ext[:, 1] = np.minimum(short / p90_s, 10.0)
    ext[:, 2] = np.minimum(long_ / med_l, 30.0)
    ext[:, 3] = np.log1p(np.minimum(area / med_a, 500.0))
    ext[:, 4] = np.log1p(p90_s)
    ext[:, 5] = np.minimum((short * nb_max_sr) / p90_s, 10.0)
    return np.hstack([X, ext])


def _add_v19_topo_12(
    faces: list,
    X45: np.ndarray,
    segs=None,
    picked: np.ndarray | None = None,
    *,
    _ctx: dict | None = None,
    target_start: int = 0,
    base_X45: np.ndarray | None = None,
) -> np.ndarray:
    """F272 (v19): Append 6 scale-relative + 12 pure-CAD geometric-topology descriptors on top of 45-col X (63f total).
    Reuses ``_ctx`` from ``face_features`` when provided (zero duplicate grid/STRtree/buffer/simplify work),
    and supports ``target_start > 0`` + ``base_X45`` for exact fast M6 candidate rescoring."""
    import shapely

    n_tgt = len(X45)
    if not n_tgt:
        return np.zeros((0, len(FEATURES_63)), dtype=np.float64)
    t0_idx = max(0, int(target_start))
    ref_X45 = np.vstack([base_X45, X45]) if (base_X45 is not None and len(base_X45)) else None
    X51 = _add_scale_rel_6(X45, ref_X45=ref_X45)
    ext = np.zeros((n_tgt, len(V19_TOPO_12)), dtype=np.float64)
    if not faces or len(faces) != t0_idx + n_tgt:
        return np.hstack([X51, ext])

    col = {nm: idx for idx, nm in enumerate(FEATURES)}
    use_ctx = (
        _ctx is not None
        and _ctx.get("n_faces") == len(faces)
        and _ctx.get("target_start") == t0_idx
        and _ctx.get("n_tgt") == n_tgt
    )
    if use_ctx:
        faces_arr = _ctx["faces_arr"]
        tgt_faces = _ctx["tgt_faces"]
        areas = _ctx["areas"]
        tgt_areas = _ctx["tgt_areas"]
        rlens_t = np.maximum(_ctx["raw_rlens_t"], 1.0)
    else:
        faces_arr = np.asarray(faces, dtype=object)
        tgt_faces = faces_arr if t0_idx == 0 else faces_arr[t0_idx:]
        areas = shapely.area(faces_arr)
        tgt_areas = areas if t0_idx == 0 else areas[t0_idx:]
        ext_rings_t = shapely.get_exterior_ring(tgt_faces)
        rlens_t = np.maximum(shapely.length(ext_rings_t), 1.0)

    picked_ink = np.minimum(np.expm1(np.clip(X45[:, col["log_ink_inside"]], 0.0, 15.0)) / rlens_t, 3.0)
    ext[:, 0] = picked_ink
    if segs is not None and picked is not None and len(segs.seg):
        if use_ctx:
            big_u = _ctx["big_t"]
            inners_u = _ctx["inners_t"]
            all_tree = _ctx["all_tree"]
            sub_seg = _ctx["sub_seg"]
            sub_lines = _ctx["sub_lines"]
            sub_lens = _ctx["sub_lens"]
            sub_is_unp = _ctx["sub_is_unp"]
            if all_tree is not None and sub_is_unp is not None and sub_is_unp.any() and len(big_u) and inners_u is not None:
                bi_u, li_u = all_tree.query(inners_u, predicate="intersects")
                if len(bi_u):
                    unp_hit = sub_is_unp[li_u]
                    if unp_hit.any():
                        bi_u, li_u = bi_u[unp_hit], li_u[unp_hit]
                        u_lens = _covered_line_inter_len(sub_lines, sub_lens, inners_u, li_u, bi_u, seg_xy=sub_seg)
                        long_hit = sub_lens[li_u] > 11.0
                        if long_hit.any():
                            b_lh, l_lh = bi_u[long_hit], li_u[long_hit]
                            f_lh = tgt_faces[big_u[b_lh]]
                            d0 = shapely.distance(f_lh, shapely.points(sub_seg[l_lh, :2]))
                            d1 = shapely.distance(f_lh, shapely.points(sub_seg[l_lh, 2:]))
                            pass_m = (d0 >= 5.0) & (d1 >= 5.0)
                            if pass_m.any():
                                keep_u = np.ones(len(bi_u), dtype=bool)
                                keep_u[np.flatnonzero(long_hit)[pass_m]] = False
                                bi_u, u_lens = bi_u[keep_u], u_lens[keep_u]
                        if len(bi_u):
                            unp_in = np.bincount(bi_u, weights=u_lens, minlength=len(big_u))
                            ext[big_u, 1] = np.minimum(unp_in / rlens_t[big_u], 3.0)
        else:
            unp_m = ~np.asarray(picked, dtype=bool)[segs.owner]
            big_u = np.flatnonzero(tgt_areas > 4.0)
            if unp_m.any() and len(big_u):
                u_seg_all = segs.seg[unp_m]
                fb = shapely.bounds(tgt_faces[big_u])
                gx0, gy0 = float(fb[:, 0].min()) - 2.0, float(fb[:, 1].min()) - 2.0
                gx1, gy1 = float(fb[:, 2].max()) + 2.0, float(fb[:, 3].max()) + 2.0
                sx0 = np.minimum(u_seg_all[:, 0], u_seg_all[:, 2])
                sx1 = np.maximum(u_seg_all[:, 0], u_seg_all[:, 2])
                sy0 = np.minimum(u_seg_all[:, 1], u_seg_all[:, 3])
                sy1 = np.maximum(u_seg_all[:, 1], u_seg_all[:, 3])
                near_u = (sx1 >= gx0) & (sx0 <= gx1) & (sy1 >= gy0) & (sy0 <= gy1)
                if near_u.any():
                    cell = 8.0
                    nx = min(max(int((gx1 - gx0) / cell) + 2, 1), 4096)
                    ny = min(max(int((gy1 - gy0) / cell) + 2, 1), 4096)
                    inv_cx = nx / max(gx1 - gx0, 1.0)
                    inv_cy = ny / max(gy1 - gy0, 1.0)
                    occ = np.zeros((ny, nx), dtype=bool)
                    fx0_c = np.clip(((fb[:, 0] - 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
                    fx1_c = np.clip(((fb[:, 2] + 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
                    fy0_c = np.clip(((fb[:, 1] - 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
                    fy1_c = np.clip(((fb[:, 3] + 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
                    for k_f in range(len(big_u)):
                        occ[fy0_c[k_f]:fy1_c[k_f] + 1, fx0_c[k_f]:fx1_c[k_f] + 1] = True
                    cand_u = np.flatnonzero(near_u)
                    cx_a = np.clip(((sx0[cand_u] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
                    cx_b = np.clip(((sx1[cand_u] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
                    cy_a = np.clip(((sy0[cand_u] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
                    cy_b = np.clip(((sy1[cand_u] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
                    hit_u = (
                        occ[cy_a, cx_a] | occ[cy_b, cx_b] | occ[cy_a, cx_b] | occ[cy_b, cx_a]
                        | ((cx_b - cx_a) > 1) | ((cy_b - cy_a) > 1)
                    )
                    sub_u = u_seg_all[cand_u[hit_u]]
                    if len(sub_u):
                        sub_ulen = np.hypot(sub_u[:, 2] - sub_u[:, 0], sub_u[:, 3] - sub_u[:, 1])
                        u_lines = shapely.linestrings(sub_u.reshape(-1, 2, 2))
                        utree = shapely.STRtree(u_lines)
                        inners_u = shapely.buffer(tgt_faces[big_u], -GAP - 0.3, quad_segs=4)
                        bi_u, li_u = utree.query(inners_u, predicate="intersects")
                        if len(bi_u):
                            u_lens = _covered_line_inter_len(u_lines, sub_ulen, inners_u, li_u, bi_u, seg_xy=sub_u)
                            long_hit = sub_ulen[li_u] > 11.0
                            if long_hit.any():
                                b_lh, l_lh = bi_u[long_hit], li_u[long_hit]
                                f_lh = tgt_faces[big_u[b_lh]]
                                d0 = shapely.distance(f_lh, shapely.points(sub_u[l_lh, :2]))
                                d1 = shapely.distance(f_lh, shapely.points(sub_u[l_lh, 2:]))
                                pass_m = (d0 >= 5.0) & (d1 >= 5.0)
                                if pass_m.any():
                                    keep_u = np.ones(len(bi_u), dtype=bool)
                                    keep_u[np.flatnonzero(long_hit)[pass_m]] = False
                                    bi_u, u_lens = bi_u[keep_u], u_lens[keep_u]
                            if len(bi_u):
                                unp_in = np.bincount(bi_u, weights=u_lens, minlength=len(big_u))
                                ext[big_u, 1] = np.minimum(unp_in / rlens_t[big_u], 3.0)
    else:
        ext[:, 1] = np.clip(X45[:, col["all_ink_in_ratio"]] - picked_ink, 0.0, 3.0)
    # Default dual-pair contact columns to the 45f values
    ext[:, 2] = X45[:, col["end_caps_touched"]]
    ext[:, 3] = X45[:, col["wide_end_overhang"]]
    ext[:, 4] = X45[:, col["coaxial_ends"]]

    if use_ctx:
        simp_verts = _ctx["simp_verts"]
        cents = _ctx["cents"]
        edge_info = _ctx["edge_info"]
        ti_loc = _ctx["ti_loc"]
        tj = _ctx["tj"]
    else:
        simps = shapely.simplify(faces_arr, 0.5)
        simp_verts = _bulk_ring_coords(simps)
        cents = shapely.get_coordinates(shapely.centroid(faces_arr))
        edge_info = []
        for v in simp_verts:
            elst = []
            if len(v) >= 3:
                for k in range(len(v)):
                    a, b = v[k], v[(k + 1) % len(v)]
                    dv = b - a
                    dl = float(np.hypot(dv[0], dv[1]))
                    if dl > 1e-6:
                        elst.append((a, b, dv / dl, dl))
            edge_info.append(elst)
        ftree = shapely.STRtree(faces_arr)
        touch_bufs_t = shapely.buffer(tgt_faces, GAP * 2, quad_segs=4)
        ti_loc, tj = ftree.query(touch_bufs_t, predicate="intersects")
        keep_t = (ti_loc + t0_idx) != tj
        ti_loc, tj = ti_loc[keep_t], tj[keep_t]

    # Contained fraction inside any strictly larger candidate face (separates internal dampers from real ducts)
    if len(ti_loc):
        c_m = areas[tj] >= 1.2 * np.maximum(tgt_areas[ti_loc], 1e-6)
        if c_m.any():
            ci_l, cj = ti_loc[c_m], tj[c_m]
            ia = _fast_inter_area(tgt_faces, faces_arr, tgt_areas, areas, ci_l, cj)
            frac = ia / np.maximum(tgt_areas[ci_l], 1e-9)
            np.maximum.at(ext[:, 8], ci_l, frac)

    nb_adj: list[list[int]] = [[] for _ in range(n_tgt)]
    for a_loc, b_i in zip(ti_loc.tolist(), tj.tolist()):
        nb_adj[a_loc].append(b_i)

    def _edge_ov_and_nb(j_idx: int, pa: np.ndarray, pb: np.ndarray, eu: np.ndarray, elen_val: float) -> tuple[float, float]:
        ux, uy = float(eu[0]), float(eu[1])
        ax0, ay0 = float(pa[0]), float(pa[1])
        tot_ov = 0.0
        best_nb = 0.0
        for a, b, ju, dl in edge_info[j_idx]:
            if abs(ux * float(ju[0]) + uy * float(ju[1])) < 0.85:
                continue
            dx0, dy0 = float(a[0]) - ax0, float(a[1]) - ay0
            dx1, dy1 = float(b[0]) - ax0, float(b[1]) - ay0
            if min(abs(-uy * dx0 + ux * dy0), abs(-uy * dx1 + ux * dy1)) > 0.80:
                continue
            t0 = dx0 * ux + dy0 * uy
            t1 = dx1 * ux + dy1 * uy
            ov = min(elen_val, max(t0, t1)) - max(0.0, min(t0, t1))
            if ov > 0.0:
                tot_ov += ov
                if dl > best_nb:
                    best_nb = dl
        return tot_ov, best_nb

    # Bulk simplify(0.35) + _bulk_ring_coords for _concave_bays_and_ports across all target faces in ONE C call!
    simps35 = shapely.simplify(tgt_faces, 0.35)
    verts35 = _bulk_ring_coords(simps35)
    shorts = np.expm1(np.clip(X45[:, col["log_short"]], 0.0, 12.0))

    for i_loc in range(n_tgt):
        gi = t0_idx + i_loc
        nbs = nb_adj[i_loc]
        if nbs and edge_info[gi]:
            best_wm = 0.0
            flush_hit = 0.0
            tap_hit = 0.0
            for pa, pb, eu, my_el in edge_info[gi]:
                if my_el < 0.8:
                    continue
                for j in nbs:
                    ov, nb_el = _edge_ov_and_nb(j, pa, pb, eu, my_el)
                    if ov >= 0.45 * my_el and nb_el > 0.0:
                        wm = min(my_el, nb_el) / max(my_el, nb_el)
                        if wm > best_wm:
                            best_wm = wm
                        if 0.72 * my_el <= nb_el <= 1.35 * my_el and ov >= 0.55 * my_el:
                            flush_hit = 1.0
                        elif nb_el >= 1.48 * my_el:
                            tap_hit = 1.0
            ext[i_loc, 5] = flush_hit
            ext[i_loc, 6] = tap_hit
            ext[i_loc, 7] = best_wm

            v = simp_verts[gi]
            if len(v) == 4 and ext[i_loc, 2] == 0.0:
                ev = np.roll(v, -1, 0) - v
                el = np.hypot(ev[:, 0], ev[:, 1])
                ang = np.degrees(np.arctan2(ev[:, 1], ev[:, 0]))
                d02 = abs((ang[0] - ang[2]) % 180.0); g02 = min(d02, 180.0 - d02)
                d13 = abs((ang[1] - ang[3]) % 180.0); g13 = min(d13, 180.0 - d13)
                if g02 <= 8.0 and g13 <= 8.0:
                    alt = (1, 3) if (el[0] + el[2]) <= (el[1] + el[3]) else (0, 2)
                    wk, nk = (alt[0], alt[1]) if el[alt[0]] >= el[alt[1]] else (alt[1], alt[0])
                    wl, nl = float(el[wk]), float(el[nk])
                    wu, nu = ev[wk] / max(wl, 1e-6), ev[nk] / max(nl, 1e-6)
                    wa_, wb_ = v[wk], v[(wk + 1) % 4]
                    na_, nb_ = v[nk], v[(nk + 1) % 4]
                    wn, nn, wov = [], [], 0.0
                    for j in nbs:
                        ov_w, nb_w = _edge_ov_and_nb(j, wa_, wb_, wu, wl)
                        if ov_w >= 0.45 * wl:
                            ov_r = nb_w / max(wl, 1.0) if nb_w > 0.0 else 1.0
                            wn.append((j, ov_r))
                            if ov_r > wov:
                                wov = ov_r
                        ov_n, nb_n = _edge_ov_and_nb(j, na_, nb_, nu, nl)
                        if ov_n >= 0.45 * nl:
                            ov_r = nb_n / max(nl, 1.0) if nb_n > 0.0 else 1.0
                            nn.append((j, ov_r))
                    if wn or nn:
                        ext[i_loc, 2] = float((1 if wn else 0) + (1 if nn else 0))
                        ext[i_loc, 3] = min(wov, 20.0)
                        coax = 0.0
                        ci_p = cents[gi]
                        for jw, ov_w in wn:
                            if ov_w > 1.38:
                                continue
                            vw_c = cents[jw] - ci_p
                            nw_c = float(np.hypot(vw_c[0], vw_c[1]))
                            if nw_c < 1e-6:
                                continue
                            vw_u = vw_c / nw_c
                            for jn, ov_n in nn:
                                if jn == jw or ov_n > 1.38:
                                    continue
                                vn_c = cents[jn] - ci_p
                                nn_c = float(np.hypot(vn_c[0], vn_c[1]))
                                if nn_c >= 1e-6 and float(vw_u @ (vn_c / nn_c)) < -0.25:
                                    coax = 1.0
                                    break
                            if coax > 0.0:
                                break
                        ext[i_loc, 4] = coax

        bays_i, sharp_i, gports_i = _concave_bays_and_ports_from_verts(verts35[i_loc], float(shorts[i_loc]), min_bay_deg=45.0)
        ext[i_loc, 9] = float(bays_i)
        ext[i_loc, 10] = float(sharp_i)
        ext[i_loc, 11] = float(gports_i)

    return np.hstack([X51, ext])


def _predict_proba(
    clf,
    X: np.ndarray,
    faces: list | None = None,
    segs=None,
    picked: np.ndarray | None = None,
    timing_out: list[dict] | None = None,
) -> np.ndarray:
    """Backward/forward-compatible predict_proba: expands 45-col X -> 63-col (v19) or 51-col (v15), or slices for legacy."""
    if timing_out is None:
        if isinstance(clf, _V19Topo63Clf):
            return clf.predict_proba(X, faces=faces, segs=segs, picked=picked)
        n_in = getattr(clf, "n_features_in_", None)
        if n_in is not None:
            n_i = int(n_in)
            if X.shape[1] == 45 and n_i == len(FEATURES_63):
                return clf.predict_proba(_add_v19_topo_12(faces or [], X, segs=segs, picked=picked))
            if X.shape[1] == 45 and n_i == len(FEATURES_51):
                return clf.predict_proba(_add_scale_rel_6(X))
            if X.shape[1] > n_i:
                return clf.predict_proba(X[:, :n_i])
        return clf.predict_proba(X)

    import time as _t

    if isinstance(clf, _V19Topo63Clf):
        X_in = X
        if X.shape[1] == len(FEATURES):
            t0 = _t.perf_counter()
            X_in = _add_v19_topo_12(faces or [], X, segs=segs, picked=picked)
            timing_out.append({"stage": "Trích +18 đặc trưng topo/tỷ lệ", "kind": "logic", "ms": round((_t.perf_counter() - t0) * 1000.0, 2), "detail": f"{len(X)} mặt"})
        t0 = _t.perf_counter()
        out = clf._base.predict_proba(X_in)
        timing_out.append({"stage": "Model hvac_faces (CPU 3-HGB 63f)", "kind": "model", "ms": round((_t.perf_counter() - t0) * 1000.0, 2), "detail": f"{len(X)} mặt"})
        return out
    n_in = getattr(clf, "n_features_in_", None)
    X_in = X
    if n_in is not None:
        n_i = int(n_in)
        if X.shape[1] == 45 and n_i == len(FEATURES_63):
            t0 = _t.perf_counter()
            X_in = _add_v19_topo_12(faces or [], X, segs=segs, picked=picked)
            timing_out.append({"stage": "Trích +18 đặc trưng topo/tỷ lệ", "kind": "logic", "ms": round((_t.perf_counter() - t0) * 1000.0, 2), "detail": f"{len(X)} mặt"})
        elif X.shape[1] == 45 and n_i == len(FEATURES_51):
            t0 = _t.perf_counter()
            X_in = _add_scale_rel_6(X)
            timing_out.append({"stage": "Trích +6 đặc trưng tỷ lệ", "kind": "logic", "ms": round((_t.perf_counter() - t0) * 1000.0, 2), "detail": f"{len(X)} mặt"})
        elif X.shape[1] > n_i:
            X_in = X[:, :n_i]
    t0 = _t.perf_counter()
    out = clf.predict_proba(X_in)
    timing_out.append({"stage": "Model hvac_faces (CPU)", "kind": "model", "ms": round((_t.perf_counter() - t0) * 1000.0, 2), "detail": f"{len(X)} mặt"})
    return out


def fit_classifier(
    npz_paths,
    viewer: bool = True,
    skip_doc: str | None = None,
    gt_share: float | None = 0.35,
    vw_in_w: float = 0.30,
    vw_noisy_w: float = 0.35,
    ensemble: bool = True,
    max_iter: int = 500,
    learning_rate: float = 0.06,
    max_leaf_nodes: int = 47,
    l2_regularization: float = 1.5,
):
    """HistGradientBoosting (or F249 v9 3-HGB diverse soft-voting ensemble) on 45-feature faces
    (tools/build_faces_train_e13.py / faces_train.py).
    When ``viewer=True`` and both GT and Viewer faces are present, ``gt_share`` balances GT vs Viewer sample mass,
    ``vw_in_w`` downweights Viewer inside-GT sub-faces labeled ``none``, and ``vw_noisy_w`` softly downweights
    contradictory Viewer V1 labels (coaxial Chân rẽ, 4-corner zero-arc Elbow, 4-right-corner Concentric Reducer).
    -> (clf, class names)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

    X, y, pgs, in_shs, classes = [], [], [], [], CLASSES
    has_in = True
    for t in npz_paths:
        z = np.load(t)
        pg = z["page"].astype(str)
        keep = np.ones(len(z["y"]), bool) if viewer else ~np.char.startswith(pg, "vw_")
        if skip_doc:
            keep &= ~np.char.startswith(pg, skip_doc)
        X.append(z["X"][keep]); y.append(z["y"][keep]); pgs.append(pg[keep])
        if "in_sh" in z.files:
            in_shs.append(z["in_sh"][keep])
        else:
            has_in = False
        classes = tuple(str(c) for c in z["classes"])
    X_all, y_all, pg_all = np.concatenate(X), np.concatenate(y), np.concatenate(pgs)
    sw = np.ones(len(y_all), dtype=np.float64)
    if viewer and gt_share is not None:
        is_gt = ~np.char.startswith(pg_all, "vw_")
        if is_gt.any() and (~is_gt).any():
            sw = np.where(is_gt, gt_share / is_gt.sum(), (1.0 - gt_share) / (~is_gt).sum()) * len(y_all)
        if has_in and vw_in_w != 1.0:
            in_all = np.concatenate(in_shs)
            sw = np.where((~is_gt) & (y_all == 0) & (in_all >= 0.50), sw * vw_in_w, sw)
        if vw_noisy_w != 1.0 and X_all.shape[1] >= 41:
            col = {n: i for i, n in enumerate(FEATURES)}
            is_vw_noisy = (~is_gt) & (
                ((y_all == 6) & (X_all[:, col["coaxial_ends"]] >= 0.5))
                | ((y_all == 2) & (X_all[:, col["corners"]] == 4) & (X_all[:, col["arc_share"]] < 0.05))
                | ((y_all == 4) & (X_all[:, col["right_corners"]] == 4))
            )
            sw = np.where(is_vw_noisy, sw * vw_noisy_w, sw)
    if ensemble:
        clf = VotingClassifier(
            estimators=[
                ("hgb1", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=2.0, max_features=0.80, random_state=0)),
                ("hgb2", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=47, min_samples_leaf=20, l2_regularization=1.5, max_features=0.90, random_state=1)),
                ("hgb3", HistGradientBoostingClassifier(max_iter=550, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=25, l2_regularization=3.0, max_features=0.75, random_state=2)),
            ],
            voting="soft",
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=20,
            l2_regularization=l2_regularization,
            random_state=0,
        )
    clf.fit(X_all, y_all, sample_weight=sw)
    return clf, classes


def save_classifier(path, clf, classes, features=None) -> None:
    import joblib

    if features is not None:
        feats = list(features)
    elif int(getattr(clf, "n_features_in_", len(FEATURES))) == len(FEATURES_63):
        feats = list(FEATURES_63)
    elif int(getattr(clf, "n_features_in_", len(FEATURES))) == len(FEATURES_51):
        feats = list(FEATURES_51)
    else:
        feats = list(FEATURES[:getattr(clf, "n_features_in_", len(FEATURES))])
    joblib.dump({"clf": clf, "classes": list(classes), "features": feats, "gap": GAP}, path, compress=("zlib", 6))


class _ScaleRel51Clf:
    """Transparent 45f->51f adapter so legacy clf.predict_proba(X45) calls work seamlessly."""

    def __init__(self, base):
        self._base = base

    @property
    def classes_(self):
        return self._base.classes_

    @property
    def n_features_in_(self):
        return len(FEATURES)

    @property
    def estimators_(self):
        return getattr(self._base, "estimators_", [])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] == len(FEATURES):
            return self._base.predict_proba(_add_scale_rel_6(X))
        return self._base.predict_proba(X)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class _V19Topo63Clf:
    """Transparent 45f->63f adapter for v19 geometric-topology classifier (F272)."""

    def __init__(self, base):
        self._base = base

    @property
    def classes_(self):
        return self._base.classes_

    @property
    def n_features_in_(self):
        return len(FEATURES)

    @property
    def estimators_(self):
        return getattr(self._base, "estimators_", [])

    def predict_proba(self, X: np.ndarray, faces: list | None = None, segs=None, picked: np.ndarray | None = None) -> np.ndarray:
        if X.shape[1] == len(FEATURES):
            return self._base.predict_proba(_add_v19_topo_12(faces or [], X, segs=segs, picked=picked))
        return self._base.predict_proba(X)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def load_classifier(path):
    """Load 63-feature v19, 51-feature v15+, 45-feature v9+, 41-feature v7/v8, or legacy 30-feature v6 classifier."""
    import joblib

    m = joblib.load(path)
    feats = list(m["features"])
    if feats not in (list(FEATURES_63), list(FEATURES_51), list(FEATURES), list(FEATURES_41), list(FEATURES_30)):
        raise ValueError(f"{path}: face features {feats} differ from this code's {list(FEATURES)}; refit it")
    if feats == list(FEATURES_63):
        clf = _V19Topo63Clf(m["clf"])
    elif feats == list(FEATURES_51):
        clf = _ScaleRel51Clf(m["clf"])
    else:
        clf = m["clf"]
    return clf, tuple(m["classes"])


RULE_SCORE = 0.9  # a face a shape rule confirms keeps at least this score
SHARED = 2.0      # pt of common outline: two faces are neighbours (a duct and the reducer after it)
TAPER_RATIO, TAPER_SKEW = 0.95, 4.0   # a 4-corner face narrower at one end than the other by > 5 %, flanks > 4 degrees apart
FUSE = 0.5   # F163: weight of the model's per-stroke class vote against the shape classifier (chosen on the GT train pages: 0.766 vs 0.754 / 0.738)
EDGE_KEEP, EDGE_MERGE = 0.0, 1.1   # F169: same-object link probability: a region whose outline links average below EDGE_KEEP is
# dropped; two touching Duct regions whose links across the cut average >= EDGE_MERGE are one duct (off until chosen on the train pages)
DUCT_MIN_W, DUCT_ISO_AREA = 1.0, 0.0   # F164: drop Duct objects narrower than this (pt) / lone ones smaller than this (pt^2); chosen on the GT train pages (0.766 -> 0.796; the lone-box filter added <= 0.001, off)


def neighbours(faces: list, min_shared: float = SHARED) -> list[list[int]]:
    """For each face, the faces it shares >= ``min_shared`` pt of outline with (faces grow back to the same centre line, so neighbours touch)."""
    import shapely

    if not faces:
        return []
    arr = np.asarray(faces, dtype=object)
    bufs = shapely.buffer(arr, 0.5, quad_segs=4)
    exts = shapely.get_exterior_ring(arr)
    tree = shapely.STRtree(arr)
    pi, pj = tree.query(bufs, predicate="intersects")
    keep = pi != pj
    pi, pj = pi[keep], pj[keep]
    out: list[list[int]] = [[] for _ in range(len(faces))]
    if len(pi):
        sl = shapely.length(shapely.intersection(exts[pi], bufs[pj]))
        ok = sl >= min_shared
        for i, j in zip(pi[ok].tolist(), pj[ok].tolist()):
            out[i].append(j)
    return out


CUSP_TURN = 60.0   # degrees of inward turn at one corner of the outline: the point where a Y tee's two inner arcs meet


def cusps(f) -> int:
    """Reflex corners turning >= CUSP_TURN degrees inward on the simplified outline (F154). A Y tee has one (its two inner arcs meet in a
    point), a square tee two; an elbow, a duct or a reducer none."""
    import shapely

    g = shapely.simplify(f, 0.5)
    v = np.asarray(g.exterior.coords)[:-1]
    if len(v) < 4:
        return 0
    if g.exterior.is_ccw is False:
        v = v[::-1]
    e = np.roll(v, -1, 0) - v
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    turn = ((ang - np.roll(ang, 1) + 180) % 360) - 180          # + left (convex for a ccw ring), - right (reflex)
    return int(np.sum(turn <= -CUSP_TURN))


def _concave_bays_and_ports_from_verts(v: np.ndarray, short_w: float, min_bay_deg: float = 45.0) -> tuple[int, int, int]:
    """Pure-NumPy core of ``_concave_bays_and_ports`` operating on pre-simplified exterior vertices."""
    if len(v) < 4:
        return 0, 0, 0
    area2 = float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
    if area2 < 0.0:
        v = v[::-1]
    e = np.roll(v, -1, 0) - v
    el = np.hypot(e[:, 0], e[:, 1])
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
    tc = ((ang - np.roll(ang, 1) + 180) % 360) - 180
    neg = tc < -5.0
    bays, n_tc = 0, len(tc)
    if neg.any() and not neg.all():
        start_b = int(np.argmin(neg))
        k_b = 0
        while k_b < n_tc:
            idx_b = (start_b + k_b) % n_tc
            if neg[idx_b]:
                acc_t = 0.0
                while k_b < n_tc and neg[(start_b + k_b) % n_tc]:
                    acc_t += float(tc[(start_b + k_b) % n_tc])
                    k_b += 1
                if acc_t <= -min_bay_deg:
                    bays += 1
            else:
                k_b += 1
    sharp = int(np.sum(tc <= -CUSP_TURN))
    min_port_l = 0.22 * max(short_w, 1.0)
    gports = int(np.sum((tc >= 50.0) & (np.roll(tc, -1) >= 50.0) & (el >= min_port_l)))
    return bays, sharp, gports


def _concave_bays_and_ports(f, tol: float = 0.35, min_bay_deg: float = 45.0, short_w: float | None = None) -> tuple[int, int, int]:
    """Count (concave_bays, sharp_reflex_cusps, intrinsic_flat_ports) on a simplified outline (F264 / F272 v19).
    - An Elbow has 1 concave bay and <= 2 flat ports;
    - A 3-way Tee / Y-Tee has >= 2 concave bays (2 for T-Tee, 3 for trouser/Y-Tee) and >= 3 flat ports;
    - A 4-way Cross has 4 concave bays and 4 flat ports."""
    import shapely

    g = shapely.simplify(f, tol)
    if g.geom_type != "Polygon":
        return 0, 0, 0
    v = np.asarray(g.exterior.coords)[:-1]
    if len(v) < 4:
        return 0, 0, 0
    if short_w is None:
        short_w = float(_mrr_axes(f)[1])
    return _concave_bays_and_ports_from_verts(v, float(short_w), min_bay_deg=min_bay_deg)


FG_UNION_THR = 0.35  # F225: Bayes F2 foreground-union rescue when split foreground prob sum >= 0.35 beats single-class argmax=none


def _name_faces(faces, X, clf, classes, segs=None, picked: np.ndarray | None = None, timing_out: list[dict] | None = None):
    """Classifier names + Bayes F2 foreground-union rescue + refined shape rules (F152 / F225 / F245 v7):
    inline taper between two distinct end-cap neighbours (with anti-T-branch overhang check) -> reducer;
    L-shaped square elbow (>= 5 right corners, 1 cusp, >= 2 neighbours) -> Elbow vuông;
    Elbow with >= 3 object neighbours & >= 1 cusp -> Tee. -> names, scores, why, object-neighbour lists, class probabilities."""
    import time as _t
    import shapely

    pr = _predict_proba(clf, X, faces=faces, segs=segs, picked=picked, timing_out=timing_out)
    t_rules = _t.perf_counter() if timing_out is not None else 0.0
    names = [classes[int(clf.classes_[k])] for k in pr.argmax(1)]
    score = pr.max(1).astype(np.float64, copy=True)
    fg_cols = [k for k, c in enumerate(clf.classes_) if classes[int(c)] != "none"]
    if fg_cols and len(faces):
        fg_sum = pr[:, fg_cols].sum(axis=1)
        best_fg = np.argmax(pr[:, fg_cols], axis=1)
        for i in range(len(faces)):
            if names[i] == "none" and fg_sum[i] >= FG_UNION_THR:
                k_real = fg_cols[int(best_fg[i])]
                names[i] = classes[int(clf.classes_[k_real])]
                score[i] = float(fg_sum[i])
            elif names[i] != "none" and score[i] < FG_UNION_THR and fg_sum[i] >= 0.60:
                score[i] = float(fg_sum[i])
    col = {n: i for i, n in enumerate(FEATURES)}
    # F249 (v9) / F258 (v13) / F261 (v16): a crisp 4-right-corner non-curved rectangle is never a curved Elbow,
    # while genuine 2D CAD vertical-riser elbows with interior arc symbols (arc >= 0.06 & score >= 0.55) are preserved.
    for i in range(len(faces)):
        if names[i] == "Elbow":
            if (X[i, col["corners"]] == 4 and X[i, col["right_corners"]] == 4 and X[i, col["arc_share"]] < 0.25
                    and (X[i, col["arc_share"]] < 0.04
                         or (X[i, col["arc_share"]] < 0.06 and score[i] < 0.85)
                         or score[i] < 0.55)):
                names[i] = "Duct"
    all_nb_port = [[j for j in js if names[j] != "none"] for js in neighbours(faces, min_shared=0.75)]
    nb = [[j for j in js if names[j] != "none"] for js in neighbours(faces)]   # neighbours the classifier calls an object
    mrr_cache: dict[int, tuple[float, float, np.ndarray]] = {}
    simp_cache: dict[int, np.ndarray] = {}
    why = ["face"] * len(faces)

    def _touched_nb_edge_len(end_line, j_idx: int) -> float:
        """Length of the neighbour edge collinear with end_line (detects side-tap even on short trunk ducts!)."""
        vj = simp_cache.get(j_idx)
        if vj is None:
            vj = simp_cache[j_idx] = np.asarray(shapely.simplify(faces[j_idx], 0.5).exterior.coords)[:-1]
        if len(vj) < 3:
            return 0.0
        ev = np.asarray(end_line.coords[-1]) - np.asarray(end_line.coords[0])
        el = float(np.hypot(ev[0], ev[1]))
        if el < 1e-6:
            return 0.0
        eu = ev / el
        ebuf = end_line.buffer(0.8, quad_segs=4)
        best_len = 0.0
        for k in range(len(vj)):
            a, b = vj[k], vj[(k + 1) % len(vj)]
            dv = b - a
            dl = float(np.hypot(dv[0], dv[1]))
            if dl < 1e-6:
                continue
            if abs(float(eu @ (dv / dl))) >= 0.90 and shapely.LineString([a, b]).intersects(ebuf):
                if dl > best_len:
                    best_len = dl
        return best_len

    def _count_end_ports(i_idx: int, use_all: bool = False) -> int:
        """Count distinct flat flange end-port openings of face ``i_idx`` meeting distinct neighbour end-caps."""
        f_i = faces[i_idx]
        ext_i = f_i.exterior
        short_i = float(np.expm1(X[i_idx, col["log_short"]]))
        min_pl = max(0.75, min(1.8, 0.28 * short_i)) if use_all else 1.8
        nbl = all_nb_port[i_idx] if use_all else nb[i_idx]
        ports: list[tuple[np.ndarray, np.ndarray, float]] = []
        for j_idx in nbl:
            # F262 (v17): Tight 0.20 pt contact buffer first (avoids 0.65 pt corner wrap-around inflating best_l by +1.3 pt
            # and falsely failing chord < 0.85*best_l on real 3..9 pt Tee branch ports!); fallback 0.65 pt only if separated.
            ig = ext_i.intersection(faces[j_idx].buffer(0.20, quad_segs=4))
            if ig.is_empty:
                ig = ext_i.intersection(faces[j_idx].buffer(0.65, quad_segs=4))
                wrap_pad = 1.3
            else:
                wrap_pad = 0.4
            best_part = None
            best_l = 0.0
            for part in shapely.get_parts(ig):
                if part.geom_type in ("LineString", "LinearRing") and part.length > best_l:
                    best_l = float(part.length)
                    best_part = part
            if best_part is None or best_l < min_pl:
                continue
            xy = np.asarray(best_part.coords)
            chord = float(np.hypot(*(xy[-1] - xy[0])))
            if chord < 0.85 * max(best_l - wrap_pad, chord * 0.5):
                continue
            if _touched_nb_edge_len(best_part, j_idx) > 1.48 * chord:
                continue
            if _touched_nb_edge_len(best_part, i_idx) > 1.48 * chord:
                continue
            u_d = (xy[-1] - xy[0]) / max(chord, 1e-9)
            ports.append((0.5 * (xy[0] + xy[-1]), u_d, chord))
        if not ports:
            return 0
        max_ch = max(p[2] for p in ports)
        if max_ch >= 3.0:
            ports = [p for p in ports if p[2] >= 0.25 * max_ch]
        used_p = [False] * len(ports)
        n_p = 0
        for a_k in range(len(ports)):
            if used_p[a_k]:
                continue
            used_p[a_k] = True
            n_p += 1
            ma, ua, la = ports[a_k]
            for b_k in range(a_k + 1, len(ports)):
                if used_p[b_k]:
                    continue
                mb, ub, lb = ports[b_k]
                if abs(float(ua @ ub)) >= 0.90:
                    dv = mb - ma
                    perp = abs(float(-ua[1] * dv[0] + ua[0] * dv[1]))
                    if perp <= 1.5 and float(np.hypot(*dv)) <= 0.60 * (la + lb) + 2.0:
                        used_p[b_k] = True
        return n_p

    for i, f in enumerate(faces):
        x = X[i]
        # F225 / F245 (v7) / F249 (v9) / F257 (v12) / F259 (v14) / F272 (v19): inline taper rule requires 0 T-side contacts
        # (protects shoe-tap Chân rẽ between collinear ducts) + flat-collar guard (`lp_avg <= 4.2 * lo_avg`, bypassed when
        # strictly coaxial `coaxial_ends >= 0.5 & wide_end_overhang <= 1.38` so wide-duct short inline reducers succeed!).
        ts_ok = x[col["nb_t_side_cnt"]] == 0
        is_coax_inline = x[col["coaxial_ends"]] >= 0.5 and x[col["wide_end_overhang"]] <= 1.38
        do_taper = (
            x[col["corners"]] == 4 and 0.15 <= x[col["side_ratio"]] < TAPER_RATIO and x[col["skew_deg"]] >= TAPER_SKEW
            and x[col["arc_share"]] < 0.15
            and x[col["hull_fill"]] >= 0.90 and x[col["rect_fill"]] >= 0.50
            and f.area >= 3.0 and np.expm1(x[col["log_short"]]) >= 1.2
            and len(nb[i]) >= 2 and ts_ok
            and not (names[i] == "Duct" and score[i] >= 0.85 and x[col["skew_deg"]] < 10.0)
            and not (names[i] == "Chân rẽ" and score[i] >= (0.85 if (x[col["right_corners"]] == 0 and x[col["wide_end_overhang"]] <= 1.25) else 0.75))
            and not (names[i] == "Elbow vuông" and score[i] >= 0.50)
        )
        if do_taper:
            v = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
            if len(v) == 4:
                e = np.roll(v, -1, 0) - v
                el_v = np.hypot(e[:, 0], e[:, 1])
                ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
                d = lambda a, b: min(abs((ang[a] - ang[b]) % 180), 180 - abs((ang[a] - ang[b]) % 180))
                par = (0, 2) if d(0, 2) <= d(1, 3) else (1, 3)
                oth = (1, 3) if par == (0, 2) else (0, 2)
                lp_avg = 0.5 * float(el_v[par[0]] + el_v[par[1]])
                lo_avg = 0.5 * float(el_v[oth[0]] + el_v[oth[1]])
                if lp_avg > 4.2 * max(lo_avg, 1e-6) and not (is_coax_inline and names[i] != "Chân rẽ"):
                    do_taper = False
            else:
                do_taper = False
        if do_taper:
            if len(v) == 4:
                ends = [shapely.LineString([v[k], v[(k + 1) % 4]]) for k in par]

                def _meets_end(end, j):
                    if end.buffer(0.6).intersection(faces[j].exterior).length < 0.5 * end.length:
                        return False
                    mj = mrr_cache.get(j)
                    if mj is None:
                        mj = mrr_cache[j] = _mrr_axes(faces[j])
                    lj, sj, ax_j = mj
                    ev = np.asarray(end.coords[-1]) - np.asarray(end.coords[0])
                    el = float(np.hypot(ev[0], ev[1]))
                    if el < 1e-6:
                        return False
                    if _touched_nb_edge_len(end, j) > 1.38 * el:
                        return False   # sitting on a longer side wall = Chân rẽ shoe-tap, NOT inline reducer!
                    if lj < 1.45 * max(sj, 1e-6):
                        return True
                    dot_j = abs(float((ev[0] * ax_j[0] + ev[1] * ax_j[1]) / el))
                    return not (dot_j >= 0.75 and el < 0.75 * lj)

                m0 = [j for j in nb[i] if _meets_end(ends[0], j)]
                m1 = [j for j in nb[i] if _meets_end(ends[1], j)]
                if any(a != b for a in m0 for b in m1):
                    rk = reducer_kind(f)
                    if names[i] == "Eccentric Reducer" and score[i] >= 0.75:
                        rk = "Eccentric Reducer"
                    names[i], why[i] = rk, "taper"
                    score[i] = max(score[i], RULE_SCORE)
        # F240 / F245 / F246 (v8) / F255 (v11) / F262 (v17): 6-corner L-shaped square elbow
        # Strictly straight-sided (arc_share < 0.10) and protects confident Ducts, curved Elbows, and Chân rẽ.
        prot_le = (
            x[col["arc_share"]] >= 0.10
            or (names[i] == "Duct"
                and (score[i] >= 0.85 or (score[i] >= 0.65 and (x[col["rect_fill"]] >= 0.94 or x[col["nb_t_side_cnt"]] >= 1 or len(nb[i]) >= 3))))
            or (names[i] in ("Elbow", "Chân rẽ") and score[i] >= 0.80)
        )
        if x[col["corners"]] == 6 and x[col["cusp_cnt"]] == 1 and not prot_le and (
            (x[col["right_corners"]] >= 5 and len(nb[i]) >= 2)
            or (names[i] in ("Duct", "Elbow") and x[col["right_corners"]] >= 4
                and x[col["aspect"]] <= 1.15 and x[col["rect_fill"]] >= 0.90
                and x[col["hull_fill"]] >= 0.95 and len(nb[i]) >= 1)
        ):
            names[i], why[i] = "Elbow vuông", "l_elbow"
            score[i] = max(score[i], RULE_SCORE)
        # F237 / F245 (v7) / F257 (v12) / F262 (v17): physical 3-way Tee & 4-way Cross BIM junctions.
        # Foreground-only scale-adaptive two-sided flange-to-flange end-port counting (buffer 0.20 pt with wrap_pad
        # compensation) strictly requiring 3 distinct end-ports for Tee and >= 4 distinct end-ports (+ >= 2 cusps)
        # for Cross, while cleanly excluding 2-port Elbows and straight Ducts with side taps!
        if ((len(nb[i]) >= 3 or len(all_nb_port[i]) >= 3)
                and not (x[col["hull_fill"]] >= 0.965 and x[col["rect_fill"]] >= 0.92)
                and (names[i] in ("Elbow", "Elbow vuông", "Chân rẽ", "Tee")
                     or (names[i] == "Duct" and x[col["corners"]] >= 7 and x[col["arc_share"]] >= 0.08)
                     or (x[col["corners"]] >= 8 and x[col["cusp_cnt"]] >= 2 and x[col["hull_fill"]] <= 0.96)
                     or (x[col["arc_share"]] >= 0.12 and x[col["corners"]] >= 8))):
            c_val = cusps(f)
            if c_val == 0 and x[col["corners"]] >= 8 and x[col["hull_fill"]] <= 0.87 and x[col["arc_share"]] >= 0.20:
                g25 = shapely.simplify(f, 0.25)
                v25 = np.asarray(g25.exterior.coords)[:-1]
                if len(v25) >= 4:
                    if g25.exterior.is_ccw is False:
                        v25 = v25[::-1]
                    e25 = np.roll(v25, -1, 0) - v25
                    a25 = np.degrees(np.arctan2(e25[:, 1], e25[:, 0]))
                    t25 = ((a25 - np.roll(a25, 1) + 180) % 360) - 180
                    if int(np.sum(t25 <= -48.0)) >= 1:
                        c_val = -1  # fine cusp only for strict 3-port curved Tees
            smooth_3port_y = (
                names[i] == "Elbow" and x[col["corners"]] >= 9 and x[col["hull_fill"]] <= 0.84 and x[col["arc_share"]] >= 0.22
            )
            smooth_4port_c = (
                c_val == 0 and len(all_nb_port[i]) >= 4 and f.area >= 25.0
                and x[col["corners"]] >= 8 and x[col["arc_share"]] >= 0.12
                and x[col["hull_fill"]] <= 0.95 and x[col["rect_fill"]] <= 0.90
            )
            if c_val != 0 or smooth_3port_y or smooth_4port_c:
                n_ports = _count_end_ports(i, use_all=False)
                n_ports_all = _count_end_ports(i, use_all=True) if n_ports < 4 else n_ports
                hf_t = float(x[col["hull_fill"]])
                rf_t = float(x[col["rect_fill"]])
                arc_t = float(x[col["arc_share"]])
                crn_t = float(x[col["corners"]])
                short_t = float(np.expm1(x[col["log_short"]]))
                bays_60, bays_45, gports_t = 0, 0, 0
                is_cross = False
                if n_ports_all >= 4 and f.area >= 25.0 and crn_t >= 8:
                    if c_val >= 2 and hf_t <= 0.96 and rf_t <= 0.92:
                        is_cross = True
                    elif smooth_4port_c:
                        bays_60, _, _ = _concave_bays_and_ports(f, tol=0.35, min_bay_deg=60.0, short_w=short_t)
                        if bays_60 >= 4:
                            is_cross = True
                if names[i] == "Elbow" and n_ports_all == 3 and c_val > 0 and hf_t > 0.92 and hf_t <= 0.965 and rf_t <= 0.92:
                    bays_45, _, gports_t = _concave_bays_and_ports(f, tol=0.35, min_bay_deg=45.0, short_w=short_t)
                promote_tee = (
                    # T1: Curved 3-port Y-Tee / Trouser-Tee / compact curved-neck Tee misclassified as Elbow
                    # F272 (v19 / A8): Also promote high-fill square-back curved-neck Tees (hf<=0.965, rf<=0.92, e.g. DC4)
                    # strictly on classifier-Elbow faces verified by >= 2 distinct concave bays (0 false Duct/CR->Tee!).
                    (names[i] == "Elbow" and n_ports_all == 3 and (
                        hf_t <= 0.92
                        or (c_val > 0 and hf_t <= 0.945 and rf_t <= 0.87 and crn_t >= 8 and arc_t >= 0.08)
                        or (c_val > 0 and bays_45 >= 2 and gports_t >= 3 and hf_t <= 0.965 and rf_t <= 0.92 and crn_t >= 8 and arc_t >= 0.08)
                    ))
                    # T2: 7+-corner curved/straight-neck 3-port Tee misclassified as Chân rẽ / Elbow vuông / Duct
                    # Two-sided flange-to-flange end-port check (t_i & t_j <= 1.48*chord) cleanly excludes ducts with side taps!
                    or (c_val > 0 and names[i] in ("Chân rẽ", "Elbow vuông", "Duct") and crn_t >= 7
                        and f.area >= 45.0 and hf_t <= 0.945 and rf_t <= 0.92 and arc_t >= 0.08 and n_ports_all == 3)
                    # T3: Lower-confidence 3-port curved Tee fallback (strictly requires n_ports_all == 3!)
                    or (c_val > 0 and len(nb[i]) >= 3 and n_ports_all == 3 and hf_t <= 0.91 and score[i] < 0.65
                        and (names[i] == "Elbow" or (arc_t >= 0.15 and crn_t >= 8)))
                )
                if is_cross:
                    names[i], why[i] = "Cross", "four_ways"
                    score[i] = max(score[i], RULE_SCORE)
                elif names[i] != "Tee" and promote_tee:
                    names[i], why[i] = "Tee", "three_ways"
                    score[i] = max(score[i], RULE_SCORE)
        elif (names[i] == "Elbow" and len(nb[i]) >= 1 and f.area >= 120.0
              and x[col["corners"]] >= 12 and x[col["arc_share"]] >= 0.15 and x[col["hull_fill"]] <= 0.92):
            # T4 (F272 v19): Intrinsic 3-bay trouser/Y-Tee topology even when 1-2 connecting ducts are open/missing
            # (e.g. DC4 bottom-left Tee with nb=1): requires >= 3 concave bays, >= 1 sharp cusp, and >= 3 flat ports.
            bays_t4, sharp_t4, gports_t4 = _concave_bays_and_ports(
                f, tol=0.35, min_bay_deg=45.0, short_w=float(np.expm1(x[col["log_short"]]))
            )
            if bays_t4 >= 3 and sharp_t4 >= 1 and gports_t4 >= 3:
                names[i], why[i] = "Tee", "three_ways"
                score[i] = max(score[i], RULE_SCORE)

    # F260 (v15): Unified BIM geometric consistency + inward Elbow hatch-notch healing
    if len(faces):
        cls_idx_map = {classes[int(k)]: ci for ci, k in enumerate(getattr(clf, "classes_", range(len(classes)))) if int(k) < len(classes)}
        el_ci = cls_idx_map.get("Elbow", -1)
        for i, f in enumerate(faces):
            if names[i] == "none":
                continue
            x = X[i]
            crn = int(round(x[col["corners"]]))
            rcrn = int(round(x[col["right_corners"]]))
            sr = float(x[col["side_ratio"]])
            sk = float(x[col["skew_deg"]])
            arc = float(x[col["arc_share"]])
            ts = int(round(x[col["nb_t_side_cnt"]]))
            coax = int(round(x[col["coaxial_ends"]]))
            ovh = float(x[col["wide_end_overhang"]])
            asp = float(x[col["aspect"]])
            if names[i] in ("Concentric Reducer", "Eccentric Reducer"):
                if crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.94 and arc < 0.05:
                    names[i] = "Chân rẽ" if (ts >= 1 and coax == 0) else "Duct"
                elif crn == 4 and ((ts >= 1 and coax == 0) or (coax == 0 and ovh > 1.38)):
                    names[i] = "Chân rẽ"
                elif names[i] == "Concentric Reducer" and crn == 4 and rcrn == 2 and 0.15 <= sr < TAPER_RATIO and sk >= TAPER_SKEW and arc < 0.15:
                    names[i] = "Eccentric Reducer"
            elif (names[i] == "Duct" and why[i] == "face" and crn == 4 and rcrn <= 2
                  and 0.15 <= sr < 0.945 and 3.5 <= sk < 10.5 and arc < 0.10
                  and ts == 0 and ovh <= 1.38 and len(nb[i]) >= 2):
                simp = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
                if len(simp) == 4 and _par_gap_deg(simp) <= 3.5:
                    dd = np.roll(simp, -1, axis=0) - simp
                    el = np.hypot(dd[:, 0], dd[:, 1])
                    if el.min() >= 1.2:
                        p01 = abs(float(dd[0] @ dd[2])) / (el[0] * el[2])
                        p12 = abs(float(dd[1] @ dd[3])) / (el[1] * el[3])
                        ends = ((simp[0], simp[1]), (simp[2], simp[3])) if p01 >= p12 else ((simp[1], simp[2]), (simp[3], simp[0]))
                        m0_n = [j for j in nb[i] if shapely.distance(shapely.LineString(ends[0]), faces[j]) <= 1.2]
                        m1_n = [j for j in nb[i] if shapely.distance(shapely.LineString(ends[1]), faces[j]) <= 1.2]
                        if any(a != b for a in m0_n for b in m1_n):
                            w0 = float(np.hypot(*(ends[0][1] - ends[0][0])))
                            w1 = float(np.hypot(*(ends[1][1] - ends[1][0])))
                            wn, nn = (m0_n, m1_n) if w0 >= w1 else (m1_n, m0_n)
                            if any(float(X[j, col["wide_end_overhang"]]) <= 1.38 for j in wn):
                                w_w = max(float(np.expm1(X[j, col["log_short"]])) for j in wn)
                                w_n = min(float(np.expm1(X[j, col["log_short"]])) for j in nn)
                                if w_w >= 0.88 * max(w0, w1) and w_n <= 0.96 * w_w:
                                    names[i], why[i] = reducer_kind(f), "taper"
                                    score[i] = max(score[i], RULE_SCORE)
            elif (names[i] == "Chân rẽ" and crn == 4 and rcrn == 4 and sk < 2.0 and sr >= 0.94
                  and arc < 0.05 and ts == 0 and coax == 1 and ovh <= 1.38 and asp >= 1.5 and x[col["has_v_crease"]] < 0.5):
                names[i] = "Duct"
            elif (names[i] == "Duct" and why[i] == "face" and crn >= 7 and x[col["cusp_cnt"]] >= 1
                  and arc >= 0.08 and x[col["rect_fill"]] < 0.82 and el_ci >= 0 and float(pr[i, el_ci]) >= 0.28):
                names[i] = "Elbow"
                score[i] = max(score[i], float(pr[i, el_ci]))
        _heal_elbow_notch_triangles(faces, names, score, nb)
    if timing_out is not None:
        timing_out.append({"stage": "Luật sửa nhãn hình học (taper/elbow/tee)", "kind": "logic", "ms": round((_t.perf_counter() - t_rules) * 1000.0, 2), "detail": f"{sum(1 for n_i in names if n_i != 'none')} FG"})
    return names, score, why, nb, pr


def _heal_elbow_notch_triangles(faces: list, names: list[str], score: list[float], nb: list[list[int]]) -> None:
    """Absorb small inward hatch/spur triangles nested inside the concave inner arc of an Elbow (or falsely cusped Tee)."""
    if len(faces) < 2:
        return
    dropped: set[int] = set()
    for i, f in enumerate(faces):
        if i in dropped or names[i] not in ("Elbow", "Tee") or f.area < 25.0:
            continue
        hf_e = f.area / max(f.convex_hull.area, 1e-9)
        if hf_e >= 0.93:
            continue
        healed = 0
        changed = True
        while changed:
            changed = False
            e_poly = faces[i]
            hf_cur = e_poly.area / max(e_poly.convex_hull.area, 1e-9)
            for j in list(nb[i]):
                if j in dropped or j == i:
                    continue
                wf = faces[j]
                if wf.area > min(35.0, 0.18 * e_poly.area) or _corners(wf) > 4:
                    continue
                if any(k != i and k not in dropped and faces[k].area > max(12.0, 1.2 * wf.area) for k in nb[j]):
                    continue
                u = e_poly.union(wf).buffer(0)
                if u.geom_type == "MultiPolygon":
                    continue
                hf_u = u.area / max(u.convex_hull.area, 1e-9)
                hull_grow = u.convex_hull.area - e_poly.convex_hull.area
                if hf_u > hf_cur + 0.005 and hull_grow <= 0.15 * wf.area + 0.5:
                    faces[i] = u
                    dropped.add(j)
                    names[j] = "none"
                    score[j] = 1.0
                    for k in nb[j]:
                        if k != i and k not in dropped and i not in nb[k]:
                            nb[k].append(i)
                            nb[i].append(k)
                    healed += 1
                    changed = True
                    break
        if healed and names[i] == "Tee" and cusps(faces[i]) == 0:
            names[i] = "Elbow"


#: General classes without suffixes (user 2026-11-16): the Viewer labels every reducer "reducer" (-> Reducer vuông tròn) and every branch
#: "branch", the GT splits concentric / eccentric / square-to-round. The class head's probabilities are summed per general class before
#: the vote; concentric vs eccentric is then decided by the region's shape (an eccentric reducer has one straight flank: 2 right corners).
VOTE_GROUPS = (("Duct", ("Duct",)), ("Elbow", ("Elbow",)), ("Elbow vuông", ("Elbow vuông",)),
               ("Reducer", ("Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn")),
               ("Chân rẽ", ("Chân rẽ", "Chân rẽ vuông tròn")), ("Tee", ("Tee",)))   # the 6 classes of the class head (user 2026-11-16)


def vote_names(faces: list, segs, picked: np.ndarray, stroke_cls: np.ndarray) -> tuple[list, np.ndarray]:
    """OpenStroke29 (F161): each region's class = the length-weighted vote of the model's class probabilities of the picked strokes on its
    outline (stroke_cls: (n shapes, N_CLASSES), column 0 = no object, not voted), summed per general class (VOTE_GROUPS). A reducer is
    named Eccentric when its outline has 2 right corners, else Concentric; a branch keeps its stronger variant. -> (names, share)."""
    import shapely

    from .objects import HVAC_CLASSES

    m = np.flatnonzero(picked[segs.owner])
    if not len(m) or not faces:
        return ["none"] * len(faces), np.zeros(len(faces))
    lines = shapely.linestrings(segs.seg[m].reshape(-1, 2, 2))
    tree = shapely.STRtree(lines)
    pc = np.asarray(stroke_cls, float)[segs.owner[m]]
    cols = [[HVAC_CLASSES.index(c) for c in members] for _, members in VOTE_GROUPS]
    names, share = [], np.zeros(len(faces))
    for i, f in enumerate(faces):
        band = f.exterior.buffer(GAP + 0.3)
        near = tree.query(band, predicate="intersects")
        if not len(near):
            names.append("none"); continue
        on = shapely.length(shapely.intersection(lines[near], band))
        v = (pc[near] * on[:, None]).sum(0)
        g = np.asarray([v[c].sum() for c in cols])
        k = int(np.argmax(g))
        if g[k] <= 0:
            names.append("none"); continue
        share[i] = g[k] / max(g.sum(), 1e-9)
        general = VOTE_GROUPS[k][0]
        if general == "Reducer":
            names.append(reducer_kind(f))
        elif general == "Chân rẽ":
            names.append(HVAC_CLASSES[max(cols[k], key=lambda c: v[c])])
        else:
            names.append(general)
    return names, share


def vote_shares(faces: list, segs, picked: np.ndarray, stroke_cls: np.ndarray) -> np.ndarray:
    """Per region, the model's class vote over VOTE_GROUPS: length-weighted class probabilities of the picked strokes on its outline,
    summed per general class and normalised to 1 (rows of 0 when no stroke lies on the outline). -> (n regions, 6)."""
    import shapely

    from .objects import HVAC_CLASSES

    G = np.zeros((len(faces), len(VOTE_GROUPS)))
    m = np.flatnonzero(picked[segs.owner])
    if not len(m) or not faces:
        return G
    lines = shapely.linestrings(segs.seg[m].reshape(-1, 2, 2))
    tree = shapely.STRtree(lines)
    pc = np.asarray(stroke_cls, float)[segs.owner[m]]
    cols = [[HVAC_CLASSES.index(c) for c in members] for _, members in VOTE_GROUPS]
    faces_arr = np.asarray(faces, dtype=object)
    bands = shapely.buffer(shapely.get_exterior_ring(faces_arr), GAP + 0.3, quad_segs=16)
    fi, li = tree.query(bands, predicate="intersects")
    if not len(fi):
        return G
    on = shapely.length(shapely.intersection(lines[li], bands[fi]))
    # Sum weighted probabilities per group for each face
    n_f = len(faces)
    for gj, col_idx in enumerate(cols):
        w_g = pc[li][:, col_idx].sum(axis=1) * on
        G[:, gj] = np.bincount(fi, weights=w_g, minlength=n_f)
    s = G.sum(axis=1, keepdims=True)
    return np.divide(G, s, out=np.zeros_like(G), where=s > 0)


def classifier_shares(pr: np.ndarray, clf, classes) -> np.ndarray:
    """The shape classifier's probabilities summed over VOTE_GROUPS (no-object column left out), rows normalised. -> (n, 6)."""
    G = np.zeros((len(pr), len(VOTE_GROUPS)))
    for k, c in enumerate(clf.classes_):
        name = classes[int(c)]
        for j, (_, members) in enumerate(VOTE_GROUPS):
            if name in members:
                G[:, j] += pr[:, k]
    s = G.sum(1, keepdims=True)
    return np.divide(G, s, out=np.zeros_like(G), where=s > 0)


def group_name(f, j: int) -> str:
    """A general class -> the name of the object: a reducer is Eccentric with 2 right corners, else Concentric."""
    import shapely

    general = VOTE_GROUPS[j][0]
    if general == "Reducer":
        return reducer_kind(f)
    return general


def reducer_kind(f) -> str:
    """Eccentric for a tapering 4-corner outline with one straight flank (2 right corners, or F249 v9 strongly asymmetric
    flanks where one flank is within 5 deg of perpendicular and the opposite flank is slanted >= max(2.2x, +8 deg));
    else Concentric (a rectangle's 4 right corners must not count, F163)."""
    import shapely

    simp = np.asarray(shapely.simplify(f, 0.5).exterior.coords)[:-1]
    ratio, skew, right = _taper(simp)
    if len(simp) == 4 and ratio < TAPER_RATIO:
        if right == 2:
            return "Eccentric Reducer"
        if right < 4 and skew >= 8.0:
            e = np.roll(simp, -1, 0) - simp
            ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]))
            d = lambda a, b: min(abs((ang[a] - ang[b]) % 180), 180 - abs((ang[a] - ang[b]) % 180))
            par = (0, 2) if d(0, 2) <= d(1, 3) else (1, 3)
            oth = (1, 3) if par == (0, 2) else (0, 2)
            p_ang = ang[par[0]]
            dev0 = abs(90.0 - min(abs((ang[oth[0]] - p_ang) % 180), 180 - abs((ang[oth[0]] - p_ang) % 180)))
            dev1 = abs(90.0 - min(abs((ang[oth[1]] - p_ang) % 180), 180 - abs((ang[oth[1]] - p_ang) % 180)))
            d_lo, d_hi = (dev0, dev1) if dev0 <= dev1 else (dev1, dev0)
            if d_lo <= 5.0 and d_hi >= max(2.2 * d_lo, d_lo + 8.0):
                return "Eccentric Reducer"
    return "Concentric Reducer"


def _obj(f, name, score, why, item=-1):
    import shapely

    g = shapely.simplify(f, 0.3)
    o = {"shape_name": name, "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(), "score": float(score), "refined": why,
         "face": f}
    if item >= 0:
        o["item"] = int(item)                                            # the PDF item that drew it (segment ownership, F157)
    return o


def face_objects(segs, prob: np.ndarray, curved: np.ndarray, clf, classes, thr: float = PICK_THR, conf: float = FACE_CONF) -> list[dict]:
    """Faces of the strokes with p >= thr, named by the classifier and the shape rules (_name_faces); each kept face is one object (its
    polygon, ``score``, ``refined`` = "face" or the rule's name)."""
    picked = prob >= thr
    faces = page_candidates(segs, picked, curved=curved)
    if not faces:
        return []
    names, score, why, _, _ = _name_faces(faces, face_features(faces, segs, picked, curved), clf, classes, segs=segs, picked=picked)
    return [_obj(f, names[i], score[i], why[i]) for i, f in enumerate(faces) if names[i] != "none" and score[i] >= conf]


MUST_BORDER = 0.7    # a face whose outline lies >= 70 % on picked strokes ...
MUST_FREE = 0.5      # ... of which >= 50 % is in no object yet ...
MUST_WIDTH = 60.0    # ... and no wider than this (pt; a duct, not the room between ducts) must become an object (F153)
MUST_SCORE = 0.6     # its score: kept at the usual face threshold (0.5)


def drop_spurious_ducts(objects: list[dict], min_width: float = DUCT_MIN_W, iso_area: float = DUCT_ISO_AREA) -> list[dict]:
    """F164: Duct objects that are not ducts. A Duct whose min-area box is narrower than ``min_width`` pt (slivers the must-cover step closes
    between double or cross lines), or one touching no other object (1 pt) with area < ``iso_area`` (a lone small box: symbol, tag, furniture).
    Other classes are kept."""
    import cv2
    import shapely
    from shapely.geometry import Polygon

    if not objects or (min_width <= 0 and iso_area <= 0):
        return objects
    P = [Polygon(np.asarray(o["vertices"], float)).buffer(0) if len(o.get("vertices") or []) >= 3 else Polygon() for o in objects]
    tree = shapely.STRtree(P)
    # F261 (v16): Scale-adaptive min_width for connected narrow ducts on zoomed-out small-scale CAD pages
    duct_ws = []
    for i, o in enumerate(objects):
        if (o.get("shape_name") or "").startswith("Duct") and len(o.get("vertices") or []) >= 3 and P[i].area > 0:
            w0, h0 = cv2.minAreaRect(np.asarray(o["vertices"], np.float32))[1]
            if min(w0, h0) >= min_width:
                duct_ws.append(float(min(w0, h0)))
    med_dw = float(np.median(duct_ws)) if len(duct_ws) >= 10 else 6.0
    conn_min_w = min(min_width, max(0.60, 0.35 * med_dw)) if med_dw < 4.0 else min_width
    keep = []
    for i, o in enumerate(objects):
        if (o.get("shape_name") or "").startswith("Duct") and len(o.get("vertices") or []) >= 3 and P[i].area > 0:
            w, h = cv2.minAreaRect(np.asarray(o["vertices"], np.float32))[1]
            min_wh, max_wh = min(w, h), max(w, h)
            nbs_i = [j for j in tree.query(P[i].buffer(1.0), predicate="intersects") if j != i]
            has_nb1 = len(nbs_i) >= 1
            has_nb2 = len(nbs_i) >= 2
            hf_i = P[i].area / max(float(P[i].convex_hull.area), 1e-9)
            if min_wh < min_width:
                # F260/F261: Keep genuine high-conf short axial bridging spools (0.55..1.0 pt x >=2.0 pt, nb>=2)
                # AND scale-adaptive connected ducts on zoomed-out small-scale drawings (med_dw < 4.0 pt).
                ok_spool = min_wh >= 0.55 and max_wh >= 2.0 and hf_i >= 0.85 and float(o.get("score", 0.0)) >= 0.70 and has_nb2
                ok_small = min_wh >= conn_min_w and hf_i >= 0.85 and float(o.get("score", 0.0)) >= 0.55 and has_nb1
                if not (ok_spool or ok_small):
                    continue
            if iso_area > 0 and P[i].area < iso_area and not has_nb1:
                continue
        keep.append(o)
    return keep


def outline_shapes(polys: list, segs, picked: np.ndarray, band: float = GAP + 0.5, share: float = 0.5) -> list[np.ndarray]:
    """Per polygon, the picked shapes drawing its outline: >= ``share`` of the shape's length within ``band`` pt of the polygon's boundary."""
    import shapely

    m = np.flatnonzero(picked[segs.owner])
    out = [np.zeros(0, np.int64) for _ in polys]
    if not len(m) or not polys:
        return out
    lines = shapely.linestrings(segs.seg[m].reshape(-1, 2, 2))
    own = segs.owner[m]
    tot = np.bincount(own, weights=shapely.length(lines), minlength=len(picked))
    tree = shapely.STRtree(lines)
    for k, g in enumerate(polys):
        if g is None or g.is_empty:
            continue
        b = g.boundary.buffer(band)
        near = tree.query(b, predicate="intersects")
        if not len(near):
            continue
        on = np.bincount(own[near], weights=shapely.length(shapely.intersection(lines[near], b)), minlength=len(picked))
        out[k] = np.flatnonzero((on > 0) & (on >= share * np.maximum(tot, 1e-9)))
    return out


class _Links:
    """Lookup of the same-object probability of a pair of shapes (payload shape ids)."""

    def __init__(self, eij: np.ndarray, eprob: np.ndarray, n: int):
        e = np.sort(np.asarray(eij, np.int64).reshape(-1, 2), 1)
        self.n = int(max(n, int(e.max()) + 1 if len(e) else 1))
        key = e[:, 0] * self.n + e[:, 1]
        o = np.argsort(key)
        self.key, self.p = key[o], np.asarray(eprob, float)[o]

    def among(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """Probabilities of the links inside set a (b None) or between sets a and b."""
        a = np.asarray(a, np.int64)
        b = a if b is None else np.asarray(b, np.int64)
        if not len(a) or not len(b) or not len(self.key):
            return np.zeros(0)
        x, y = np.meshgrid(a, b, indexing="ij")
        lo, hi = np.minimum(x, y).ravel(), np.maximum(x, y).ravel()
        keep = lo < hi
        q = np.unique(lo[keep] * self.n + hi[keep])
        i = np.searchsorted(self.key, q)
        i = np.clip(i, 0, len(self.key) - 1)
        hit = self.key[i] == q
        return self.p[i[hit]]


def edge_refine(objects: list[dict], segs, picked: np.ndarray, eij: np.ndarray, eprob: np.ndarray, keep: float = EDGE_KEEP,
                merge: float = EDGE_MERGE) -> list[dict]:
    """F169 (OpenStroke30 link head): on the post-processing's own regions (objects with ``refined``; the logic's objects stay as they are)
    - drop a region whose outline strokes' links (>= 2) average a same-object probability < ``keep`` (a closed shape of background strokes:
      parking bays, cabinets, whose outlines the head was trained to call different objects);
    - merge two touching Duct regions when the links between the strokes only on one and only on the other (the duct's sides across the cut)
      average >= ``merge`` and the union stays a rectangle (min-area box filled >= 0.85)."""
    import cv2
    import shapely
    from shapely.geometry import Polygon

    if not objects or eij is None or not len(eij) or (keep <= 0 and merge > 1):
        return objects
    links = _Links(eij, eprob, len(picked))
    own = [i for i, o in enumerate(objects) if o.get("refined") and len(o.get("vertices") or []) >= 3]
    polys = {i: Polygon(np.asarray(objects[i]["vertices"], float)).buffer(0) for i in own}
    outl = dict(zip(own, outline_shapes([polys[i] for i in own], segs, picked)))
    drop = set()
    if keep > 0:
        for i in own:
            p = links.among(outl[i])
            if len(p) >= 2 and p.mean() < keep:
                drop.add(i)
    groups = {i: [i] for i in own if i not in drop}
    if merge <= 1:
        ducts = [i for i in own if i not in drop and (objects[i].get("shape_name") or "").startswith("Duct")]
        tree = shapely.STRtree([polys[i] for i in ducts]) if ducts else None
        pairs = []
        for a_i, i in enumerate(ducts):
            for b_i in (tree.query(polys[i].buffer(0.6), predicate="intersects") if tree is not None else []):
                j = ducts[int(b_i)]
                if j <= i:
                    continue
                if polys[i].buffer(0.6).intersection(polys[j].buffer(0.6)).area < 1.0:
                    continue
                only_i = np.setdiff1d(outl[i], outl[j])
                only_j = np.setdiff1d(outl[j], outl[i])
                p = links.among(only_i, only_j)
                if len(p) and p.mean() >= merge:
                    pairs.append((-float(p.mean()), i, j))
        parent = {i: i for i in groups}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        shape = {i: polys[i] for i in groups}
        for _, i, j in sorted(pairs):
            ri, rj = root(i), root(j)
            if ri == rj:
                continue
            u = shapely.union_all([shape[ri].buffer(0.4), shape[rj].buffer(0.4)]).buffer(-0.4)
            if u.geom_type != "Polygon":
                continue
            (cx, cy), (w, h), _ = cv2.minAreaRect(np.asarray(u.exterior.coords, np.float32))
            if w * h <= 0 or u.area / (w * h) < 0.85:
                continue
            parent[rj] = ri
            shape[ri] = u
            groups[ri] += groups.pop(rj)
    out = [o for i, o in enumerate(objects) if i not in polys]                       # the logic's objects
    for r, members in groups.items():
        if len(members) == 1:
            out.append(objects[r])
            continue
        g = shapely.simplify(shape[r], 0.3)
        out.append({**objects[r], "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                    "score": max(float(objects[m].get("score", 1.0)) for m in members), "refined": "merged"})
    return out


EDGE_LINK = 0.5    # OpenStroke31 (F178): two picked strokes are one object when their same-object probability >= this (balanced loss: 0.5 is
                   # its natural cut; fixed before scoring, to be re-chosen on the GT train pages)
EDGE_SHARE = 0.6   # a face belongs to the link group drawing >= this share of its outline length; a face split between groups stays alone


def link_groups(n: int, picked: np.ndarray, eij: np.ndarray, eprob: np.ndarray, link: float = EDGE_LINK) -> np.ndarray:
    """Connected components of the picked strokes over the links with same-object probability >= ``link`` (-1 for strokes not picked)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.asarray(eij, np.int64).reshape(-1, 2)
    ok = picked[e[:, 0]] & picked[e[:, 1]] & (np.asarray(eprob, float) >= link) if len(e) else np.zeros(0, bool)
    e = e[ok]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return np.where(picked, lab, -1)


def edge_objects(segs, prob: np.ndarray, curved: np.ndarray, clf, classes, eij: np.ndarray, eprob: np.ndarray, thr: float = PICK_THR,
                 link: float = EDGE_LINK, share: float = EDGE_SHARE, conf: float = FACE_CONF, same_name: bool = True) -> list[dict]:
    """OpenStroke31 (F178): objects from the model's same-object links instead of one object per closed face.
    1. Faces of the picked strokes (page_candidates), as in face_objects, named (_name_faces).
    2. Link groups: picked strokes joined by links with probability >= ``link`` (link_groups).
    3. Each face goes to the group drawing >= ``share`` of its outline length (a face whose outline mixes groups stays its own object);
       the faces of one group (and, with ``same_name``, of one name: the link head also joins a branch to its duct, F178) are merged: a duct
       cut in two by a crossing line becomes one region again.
    4. Each merged region is named again like a face (shape classifier + taper / three-way rules); refined = "edge"."""
    import shapely

    picked = prob >= thr
    faces = page_candidates(segs, picked, curved=curved)
    if not faces:
        return []
    fname = _name_faces(faces, face_features(faces, segs, picked, curved), clf, classes, segs=segs, picked=picked)[0] if same_name else [""] * len(faces)
    lab = link_groups(len(prob), picked, eij, eprob, link)
    L = np.bincount(segs.owner, weights=np.hypot(segs.seg[:, 2] - segs.seg[:, 0], segs.seg[:, 3] - segs.seg[:, 1]), minlength=len(prob))
    key = []
    for k, ids in enumerate(outline_shapes(faces, segs, picked)):
        g = lab[ids]
        ok = g >= 0
        if not ok.any():
            key.append(("face", k))
            continue
        w = np.bincount(g[ok], weights=L[ids][ok])
        best = int(np.argmax(w))
        key.append(("group", best, fname[k]) if w[best] >= share * w.sum() and fname[k] != "none" else ("face", k))
    members = {}
    for k, kk in enumerate(key):
        members.setdefault(kk, []).append(k)
    regions = []
    for ks in members.values():
        if len(ks) == 1:
            regions.append(faces[ks[0]])
            continue
        u = shapely.union_all([faces[k].buffer(0.4, join_style="mitre") for k in ks]).buffer(-0.4, join_style="mitre")
        regions += [p for p in shapely.get_parts(u) if p.geom_type == "Polygon" and p.area > MIN_AREA]
    names, score, why, _, _ = _name_faces(regions, face_features(regions, segs, picked, curved), clf, classes, segs=segs, picked=picked)
    return [_obj(f, names[i], score[i], "edge" if why[i] == "face" else why[i]) for i, f in enumerate(regions)
            if names[i] != "none" and score[i] >= conf]


def post_objects(*args, duct_min_width: float = DUCT_MIN_W, duct_iso_area: float = DUCT_ISO_AREA, edges=None,
                 edge_keep: float = EDGE_KEEP, edge_merge: float = EDGE_MERGE, **kw) -> list[dict]:
    """``_post_objects`` (below), then ``edge_refine`` with the model's same-object links (``edges`` = (shape-id pairs, probabilities),
    OpenStroke30 checkpoints; F169), then ``drop_spurious_ducts`` (F164)."""
    out = _post_objects(*args, **kw)
    if edges is not None and edges[0] is not None and len(edges[0]):
        segs, prob = args[1], args[2]
        out = edge_refine(out, segs, np.asarray(prob) >= kw.get("thr", PICK_THR), edges[0], edges[1], edge_keep, edge_merge)
    return drop_spurious_ducts(out, duct_min_width, duct_iso_area)


def _post_objects(objects: list[dict], segs, prob: np.ndarray, curved: np.ndarray, clf, classes, thr: float = PICK_THR,
                 conf: float = FACE_CONF, covered: float = COVERED, must: bool = True, order: str = "logic",
                 graph: bool = True, stroke_cls: np.ndarray | None = None, fuse: float = FUSE) -> list[dict]:
    """The post-processing after AI_Takeoff's logic (F153). order="logic": the logic's objects stay as they are; faces of the picked strokes (p >= thr,
    open elbow ends closed) are added where the logic left nothing:
    - a face the classifier / shape rules name with score >= conf (F151 / F152);
    - with ``must``, every other face the picked strokes enclose that nothing covers yet (MUST_*): the model picked those strokes, so they
      are an object. Its class comes from its shape: curved outline -> Elbow (Tee with >= 3 object neighbours), taper -> reducer, else the
      classifier's best object class (refined = "picked", score = MUST_SCORE).
    order="faces" (F154, user 2026-11-16): the faces come first (named, or must-cover by outline and width alone), then the logic's objects
    lying mostly outside them."""
    import shapely
    from shapely.geometry import Polygon

    picked = prob >= thr
    src = inner = None
    if order == "items":
        faces, src, inner = priority_candidates(segs, picked, curved=curved)
    else:
        faces = page_candidates(segs, picked, curved=curved, graph=graph)
    if not faces:
        return list(objects)
    X = face_features(faces, segs, picked, curved)
    names, score, why, nb, pr = _name_faces(faces, X, clf, classes, segs=segs, picked=picked)
    fused = None
    if stroke_cls is not None:   # OpenStroke29 / F163: (1 - fuse) x shape classifier + fuse x the model's per-stroke class vote
        F = (1.0 - fuse) * classifier_shares(pr, clf, classes) + fuse * vote_shares(faces, segs, picked, stroke_cls)
        fused = [group_name(f, int(np.argmax(F[i]))) if F[i].max() > 0 else "none" for i, f in enumerate(faces)]
        for i in range(len(faces)):
            if fused[i] != "none" and names[i] != "none" and why[i] not in ("taper", "three_ways", "four_ways"):   # the shape rules keep their say
                names[i], why[i] = fused[i], "model"
                score[i] = max(score[i], conf) if fuse >= 1.0 else score[i]
    if inner is not None:   # F158: a 4-corner symbol item with inner lines on one duct's side = square-to-round branch, not a reducer
        for i, f in enumerate(faces):
            if inner[i] >= 2 and _corners(f) == 4 and len(nb[i]) <= 1:
                names[i], score[i], why[i] = "Chân rẽ vuông tròn", max(score[i], RULE_SCORE), "symbol"
    polys = [Polygon(np.asarray(o["vertices"], float)).buffer(0) for o in objects if len(o.get("vertices") or []) >= 3]
    cover = shapely.union_all(polys) if polys else None
    m = picked[segs.owner]
    lines = shapely.linestrings(segs.seg[m].reshape(-1, 2, 2))
    mid = (segs.seg[m, :2] + segs.seg[m, 2:]) / 2
    free = ~shapely.contains_xy(cover.buffer(1.5), mid[:, 0], mid[:, 1]) if cover is not None else np.ones(len(mid), bool)
    tree = shapely.STRtree(lines)
    col = {n: i for i, n in enumerate(FEATURES)}
    obj_k = [k for k, c in enumerate(clf.classes_) if classes[int(c)] != "none"]
    faces_first = order in ("faces", "items")   # F154 / F156 (user): closed regions first, the logic fills the rest
    if faces_first:
        cover, free = None, np.ones(len(mid), bool)
        # a symbol the logic recognised (VCD, damper...: not one of the duct classes) keeps its area (F157)
        from .objects import class_of
        sym = [Polygon(np.asarray(o["vertices"], float)).buffer(0) for o in objects
               if len(o.get("vertices") or []) >= 3 and not class_of(o.get("shape_name") or "") and not str(o.get("shape_name", "")).startswith("Tee")]
        sym_u = shapely.union_all(sym) if sym else None
    out = [] if faces_first else list(objects)
    for i, f in enumerate(faces):
        if cover is not None and f.intersection(cover).area > covered * f.area:
            continue                                                       # the logic's object
        if faces_first and sym_u is not None and f.intersection(sym_u).area > 0.5 * f.area:
            continue                                                       # the logic's symbol
        if names[i] != "none" and score[i] >= conf:
            out.append(_obj(f, names[i], score[i], why[i], src[i] if src else -1))
            continue
        if not must or np.expm1(X[i, col["log_short"]]) > MUST_WIDTH:
            continue
        band = f.exterior.buffer(GAP + 0.3)
        near = tree.query(band, predicate="intersects")
        if not len(near):
            continue
        on = shapely.length(shapely.intersection(lines[near], band))
        if on.sum() < MUST_BORDER * f.exterior.length or on[free[near]].sum() < MUST_FREE * on.sum():
            continue
        x = X[i]
        if x[col["arc_share"]] >= 0.2:
            name = "Tee" if len(nb[i]) >= 3 or cusps(f) >= 1 else "Elbow"
        elif why[i] == "taper":
            name = names[i]                                                # a reducer between two objects (_name_faces)
        elif fused is not None and fused[i] != "none":
            name = fused[i]                                                # F163: classifier + model vote
        else:
            name = classes[int(clf.classes_[obj_k[int(np.argmax(pr[i, obj_k]))]])]
            if name in ("Concentric Reducer", "Eccentric Reducer"):        # a reducer needs a duct at both ends (F156: lone symbols)
                bo = [k for k in obj_k if classes[int(clf.classes_[k])] not in ("Concentric Reducer", "Eccentric Reducer")]
                name = classes[int(clf.classes_[bo[int(np.argmax(pr[i, bo]))]])]
        out.append(_obj(f, name, MUST_SCORE, "picked", src[i] if src else -1))
    if faces_first and out:   # the logic's objects where no face object is
        fu = shapely.union_all([o["face"] for o in out])
        out += [o for o, g in ((o, Polygon(np.asarray(o["vertices"], float)).buffer(0)) for o in objects if len(o.get("vertices") or []) >= 3)
                if g.area > 0 and g.intersection(fu).area <= covered * g.area]
    elif faces_first:
        out = list(objects)
    return [{k: v for k, v in o.items() if k != "face"} for o in out]


def add_faces(objects: list[dict], faces: list[dict], covered: float = COVERED) -> list[dict]:
    """The logic's objects, plus every face object lying mostly outside them (area share inside <= covered)."""
    import shapely
    from shapely.geometry import Polygon

    polys = [Polygon(np.asarray(o["vertices"], float)).buffer(0) for o in objects if len(o.get("vertices") or []) >= 3]
    cover = shapely.union_all(polys) if polys else None
    extra = [{k: v for k, v in f.items() if k != "face"} for f in faces
             if cover is None or f["face"].intersection(cover).area <= covered * f["face"].area]
    return list(objects) + extra


def hybrid_group_objects(
    segs,
    prob: np.ndarray,
    length: np.ndarray,
    group_objects: dict,
    face_objects: list[dict] | None = None,
    *,
    thr: float = 0.50,
    face_thr: float = 0.65,
    fg_thr: float = 0.40,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """F230 Reverse Hybrid (M1): OpenStroke41 GroupClsHead clusters + hvac_faces v2 Reducer/Split refinement (0 AI_Takeoff logic).

    Measured on E144 val (13 pages, 6-class F2):
      - Pure OpenStroke41 (face_objects=None): GT5 0.723 / VW8 0.754 (mean 0.738)
      - Reverse Hybrid M1 (with hvac_faces v2): GT5 0.835 / VW8 0.763 (mean 0.799; beats hvac_faces v2 Oracle on VW8!)

    -> (objects list[dict], cls_per_shape (N,) int8 in HVAC_CLASSES, inst_per_shape (N,) int32).
    """
    from .objects import HVAC_TO_OBJ8, OBJ8_CLASSES
    from .objects import HVAC_CLASSES, assign_objects, class_of, object_polygon

    n = len(prob)
    L = np.asarray(length, dtype=np.float64)
    ginst = np.asarray(group_objects["instance_id"], dtype=np.int64)
    gcids = np.asarray(group_objects["cluster_ids"], dtype=np.int64)
    gcprobs = np.asarray(group_objects["cluster_probs"], dtype=np.float32)

    pick = (np.asarray(prob, dtype=np.float64) >= thr) & (ginst >= 0)
    pred = np.full(n, -1, dtype=np.int64)
    pcls: dict[int, int] = {}
    pconf: dict[int, float] = {}
    ppoly: dict[int, list] = {}
    pref: dict[int, str] = {}

    for i, cid in enumerate(gcids):
        pr = gcprobs[i]
        if 1.0 - float(pr[0]) < fg_thr:
            continue
        k = int(pr[1:].argmax()) + 1
        if 1 <= k <= 6:
            m = pick & (ginst == cid)
            if m.any():
                pred[m] = int(cid)
                pcls[int(cid)] = k
                pconf[int(cid)] = float(pr[k])
                pref[int(cid)] = "group_head"

    if face_objects:
        objs6 = [o for o in face_objects if 1 <= class_of(o.get("shape_name")) <= 8]
        if objs6:
            _, finst, _ = assign_objects(segs, objs6, np.asarray(prob, dtype=np.float64) >= face_thr)
            pred_f = np.full(n, -1, dtype=np.int64)
            pcls_f: dict[int, int] = {}
            pscore_f: dict[int, float] = {}
            for oid in np.unique(finst[finst >= 0]):
                o = objs6[int(oid)]
                c8 = int(HVAC_TO_OBJ8[class_of(o.get("shape_name"))])
                if 1 <= c8 <= 6:
                    pred_f[finst == oid] = int(oid)
                    pcls_f[int(oid)] = c8
                    pscore_f[int(oid)] = float(o.get("score") or 0.7)

            lf = {oid: float(L[pred_f == oid].sum()) for oid in pcls_f}
            next_id = (max(pcls) + 1) if pcls else 0
            for cid in list(pcls.keys()):
                cm = pred == cid
                lc = float(L[cm].sum())
                ov = pred_f[cm & (pred_f >= 0)]
                if not len(ov):
                    continue
                uf, inv = np.unique(ov, return_inverse=True)
                inter = np.bincount(inv, weights=L[cm & (pred_f >= 0)])
                # 1) Split over-merged cluster when >= 2 closed faces lie >= 70% inside it
                sub_f = [int(fid) for fid, a in zip(uf, inter) if lf[int(fid)] > 0 and a >= 0.70 * lf[int(fid)]]
                if len(sub_f) >= 2:
                    pred[pred == cid] = -1
                    pcls.pop(cid, None)
                    pconf.pop(cid, None)
                    pref.pop(cid, None)
                    for fid in sub_f:
                        fm = pred_f == fid
                        pred[fm] = next_id
                        pcls[next_id] = pcls_f[fid]
                        pconf[next_id] = pscore_f[fid]
                        ppoly[next_id] = objs6[fid].get("vertices") or []
                        pref[next_id] = "face_split"
                        next_id += 1
                    continue
                # 2) 1-to-1 matched closed face (IoU >= 0.50): adopt clean polygon, override to Reducer if face sees taper/reducer
                best_i = int(np.argmax(inter))
                fid = int(uf[best_i])
                iou = inter[best_i] / max(lc + lf[fid] - inter[best_i], 1e-9)
                if iou >= 0.50:
                    ppoly[cid] = objs6[fid].get("vertices") or []
                    if pcls_f[fid] in (4, 5):
                        pcls[cid] = pcls_f[fid]
                        pconf[cid] = pscore_f[fid]
                        pref[cid] = "face_reducer"

    # Build canonical object dicts + compact inst/cls arrays (HVAC_CLASSES indices)
    obj8_to_hvac = {k: HVAC_CLASSES.index(OBJ8_CLASSES[k]) for k in range(1, 7)}
    out_objs: list[dict] = []
    cls_out = np.zeros(n, dtype=np.int8)
    inst_out = np.full(n, -1, dtype=np.int32)
    for cid in sorted(pcls.keys()):
        members = np.flatnonzero(pred == cid)
        if not len(members):
            continue
        new_oid = len(out_objs)
        k8 = pcls[cid]
        hcls = obj8_to_hvac[k8]
        verts = ppoly.get(cid)
        if not verts or len(verts) < 3:
            verts = object_polygon(segs.seg, segs.owner, members, hcls)
        out_objs.append({
            "shape_name": OBJ8_CLASSES[k8],
            "vertices": verts,
            "score": round(pconf.get(cid, 0.7), 3),
            "refined": pref.get(cid, "group_head"),
        })
        inst_out[members] = new_oid
        cls_out[members] = hcls
    return out_objs, cls_out, inst_out


def faces_first_hybrid(
    segs,
    prob: np.ndarray,
    curved: np.ndarray,
    length: np.ndarray,
    clf,
    classes,
    group_objects: dict | None = None,
    *,
    thr: float = PICK_THR,
    conf: float = 0.35,
    fp_veto_thr: float = 0.55,
    fp_veto_fscore_max: float = 0.80,
    none_rescue_thr: float = 0.55,
    cr_override_thr: float = 0.50,
    ev_override_thr: float = 0.60,
    merge_subfaces: bool = True,
    drop_isolated_fittings: bool = True,
    attrs: dict | None = None,
    include_mieng_gio: bool = True,
    size_labels=(),
    timing_out: list[dict] | None = None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """F234 (A5 + C7a): Stroke-Matched Faces-First Hybrid HVAC decoder (0 PDF layers, 0 AI_Takeoff logic).

    Builds crisp planar CAD faces from picked strokes (including A5 dashed-duct closure: collinear/curved dash bridging,
    angled corners, and forward T-ray extension), classifies them with ``hvac_faces`` + geometric taper/three-way rules,
    and—when ``OpenStroke41`` ``group_objects`` are present—applies 4 precision-safe refinements via exact stroke-level
    ``assign_objects`` face↔cluster alignment (0% courtyard or trunk bleed):
      1. Same-cluster subface merge (rejoins shattered multi-item Chân rẽ / split Duct subfaces inside 1 FG cluster);
      2. Confidence-gated FP veto (drops low-conf face FPs when 1-to-1 matched cluster predicts none);
      3. Non-overlapping ``none``-face rescue (recovers faces face_clf missed when 1-to-1 cluster strongly predicts FG);
      4. Surgical ``Duct -> Chân rẽ / Elbow vuông`` override (fixes unseen Viewer branch styles without touching reducers).

    Measured on E145 val (strict 6-class ``score_pack_v2_val/gt``):
      - GT5 0.8414 (0.8534 rule_nl) / VW8 0.7756 (0.7696 rule_nl) / Mean 0.8085 (0.8115 rule_nl),
        polyIoU 0.972 / 0.919, overlap 4.8% / 6.9%, MB TH4 dashed CDC-ACMV-B.EA 0.983 (45/46, P=1.000).
    -> (objects list[dict], cls_per_shape (N,) int8 in HVAC_CLASSES, inst_per_shape (N,) int32).
    """
    import time as _t
    import shapely

    from .objects import OBJ8_CLASSES
    from .objects import assign_objects

    t_cand = _t.perf_counter() if timing_out is not None else 0.0
    prob = np.asarray(prob, dtype=np.float64)
    L = np.asarray(length, dtype=np.float64)
    n = len(prob)
    picked = prob >= thr
    if not picked.any():
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)

    # F261 (v16): Dangling-degree-1-endpoint hysteresis bridge promotion (LIVE inference only; 0 effect on binary Oracle).
    # Promotes short strokes (0.35 <= prob < thr, 0.5..25 pt) whose BOTH endpoints snap to dangling degree-1 picked
    # endpoints within 1.2 pt, closing open 3-sided duct/collar ports with zero wall-hatch shattering or background FP.
    cand_bridge = np.flatnonzero((prob >= 0.35) & (~picked) & (L >= 0.5) & (L <= 25.0))
    if len(cand_bridge):
        from scipy.spatial import cKDTree

        pk_seg = segs.seg[picked[segs.owner]]
        if len(pk_seg):
            ep_pts = np.vstack([pk_seg[:, :2], pk_seg[:, 2:]])
            tr_ep = cKDTree(ep_pts)
            ep_deg = np.array([len(q) for q in tr_ep.query_ball_point(ep_pts, r=0.6)], dtype=np.int32)
            dang_pts = ep_pts[ep_deg == 1]
            if len(dang_pts) >= 2:
                tr_dg = cKDTree(dang_pts)
                off_b = segs.shape_offsets
                picked = picked.copy()
                for s_b in cand_bridge.tolist():
                    a_b, e_b = int(off_b[s_b]), int(off_b[s_b + 1])
                    if a_b >= e_b:
                        continue
                    p0_b = segs.seg[a_b, :2]
                    p1_b = segs.seg[e_b - 1, 2:]
                    # F264 (v18): Closed shapes (start == end) are symbols/dampers, never open-end bridges!
                    if float(np.hypot(p1_b[0] - p0_b[0], p1_b[1] - p0_b[1])) < 0.5:
                        continue
                    d0, i0 = tr_dg.query(p0_b, distance_upper_bound=1.2)
                    if not np.isfinite(d0):
                        continue
                    d1, i1 = tr_dg.query(p1_b, distance_upper_bound=1.2)
                    if np.isfinite(d1) and i0 != i1 and float(np.hypot(*(dang_pts[i1] - dang_pts[i0]))) >= 0.5:
                        picked[s_b] = True

    faces, src, inner, t1_parents = priority_candidates(segs, picked, curved=curved, return_t1_parents=True)
    faces, src, inner = _split_tangent_seams(faces, src, inner, segs, picked, curved)
    if timing_out is not None:
        timing_out.append({"stage": "Dựng mặt phẳng CAD + nối đứt (_caps)", "kind": "logic", "ms": round((_t.perf_counter() - t_cand) * 1000.0, 2), "detail": f"{len(faces)} mặt"})
    if not faces:
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)

    t_feat = _t.perf_counter() if timing_out is not None else 0.0
    X = face_features(faces, segs, picked, curved)
    if timing_out is not None:
        timing_out.append({"stage": "Trích 45 đặc trưng hình học", "kind": "logic", "ms": round((_t.perf_counter() - t_feat) * 1000.0, 2), "detail": f"{len(faces)} mặt"})
    fnames, fscore, fwhy, fnb, pr_f = _name_faces(faces, X, clf, classes, segs=segs, picked=picked, timing_out=timing_out)
    t_post_rules = _t.perf_counter() if timing_out is not None else 0.0
    col_s = {name: idx for idx, name in enumerate(FEATURES)}
    for i, f in enumerate(faces):
        # F264 (v18): Restrict symbol tag to faces already classified as Chân rẽ (never hijack BG 'none'
        # concentric grille frames or Duct/Reducer faces — 0 new TPs vs 16 FPs on 2D.pdf & 5 FPs on Train60!).
        if (fnames[i] in ("Chân rẽ", "Chân rẽ vuông tròn")
                and inner[i] >= 2 and _corners(f) == 4 and len(fnb[i]) <= 1
                and float(X[i, col_s["aspect"]]) < 2.2):
            fnames[i], fscore[i], fwhy[i] = "Chân rẽ vuông tròn", max(fscore[i], RULE_SCORE), "symbol"

    n_f = len(faces)
    cid_pr: dict[int, np.ndarray] = {}
    cid_len: dict[int, float] = {}
    f_best_cid = np.full(n_f, -1, dtype=np.int64)
    f_best_iou = np.zeros(n_f, dtype=np.float64)
    f_best_sh = np.zeros(n_f, dtype=np.float64)
    f_pnone_num = np.zeros(n_f, dtype=np.float64)
    f_pnone_den = np.zeros(n_f, dtype=np.float64)
    lf = np.zeros(n_f, dtype=np.float64)
    cid_subfaces: dict[int, list[tuple[int, float, float]]] = {}

    if group_objects is not None:
        ginst_m = np.asarray(group_objects["instance_id"], dtype=np.int64)
        gcids = np.asarray(group_objects["cluster_ids"], dtype=np.int64)
        gcprobs = np.asarray(group_objects["cluster_probs"], dtype=np.float64)
        cid_pr = {int(c): gcprobs[i] for i, c in enumerate(gcids)}
        if len(gcids):
            ok_g = picked & (ginst_m >= 0)
            if ok_g.any():
                ug, inv_g = np.unique(ginst_m[ok_g], return_inverse=True)
                ul = np.bincount(inv_g, weights=L[ok_g])
                cid_len = {int(c): float(l_v) for c, l_v in zip(ug.tolist(), ul.tolist())}

        cand_objs = [
            {"shape_name": "Duct", "vertices": np.asarray(shapely.simplify(f, 0.3).exterior.coords)[:-1].tolist()}
            for f in faces
        ]
        _, finst_all, _ = assign_objects(segs, cand_objs, picked)
        lf = np.bincount(finst_all[finst_all >= 0], weights=L[finst_all >= 0], minlength=n_f)
        both = (finst_all >= 0) & (ginst_m >= 0)
        if both.any():
            max_c = int(ginst_m[both].max()) + 1
            key = finst_all[both].astype(np.int64) * max_c + ginst_m[both].astype(np.int64)
            u_k, inv_k = np.unique(key, return_inverse=True)
            inter = np.bincount(inv_k, weights=L[both])
            for k_val, a in zip(u_k.tolist(), inter.tolist()):
                fi, cid = int(k_val // max_c), int(k_val % max_c)
                cl = cid_len.get(cid, 0.0)
                if cl <= 0.0 or lf[fi] <= 0.0:
                    continue
                if cid in cid_pr:
                    f_pnone_num[fi] += a * float(cid_pr[cid][0])
                    f_pnone_den[fi] += a
                iou = a / max(lf[fi] + cl - a, 1e-9)
                sh = a / max(lf[fi], 1e-9)
                if iou > f_best_iou[fi]:
                    f_best_iou[fi] = iou
                    f_best_cid[fi] = cid
                    f_best_sh[fi] = sh
                if sh >= 0.65:
                    cid_subfaces.setdefault(cid, []).append((fi, sh, float(a)))

    merged_drop: set[int] = set()
    primary_objs: list[dict] = []
    primary_polys: list = []
    rescued_cands: list[tuple] = []
    ftree_all = shapely.STRtree(np.asarray(faces, dtype=object)) if ((merge_subfaces and cid_subfaces) or t1_parents) else None

    # F264 (v18): Classifier-aware intact-T1 Duct anti-shatter resolver.
    # When a crisp 4-corner unbroken-wall T1 rectangle was split in T2 solely into >= 2 Duct fragments
    # (zero fittings, not two separate closed PDF item ducts), restore the single intact continuous T1 Duct
    # and drop all shattered sub-duct & interior damper/symbol fragments inside it!
    if t1_parents and ftree_all is not None:
        f_areas_t1 = shapely.area(np.asarray(faces, dtype=object))
        for pf in sorted(t1_parents, key=lambda q: -float(q.area)):
            pa = float(pf.area)
            if pa <= MIN_AREA:
                continue
            sub_j: list[int] = []
            for h in ftree_all.query(pf, predicate="intersects"):
                h = int(h)
                if h in merged_drop:
                    continue
                ha = float(f_areas_t1[h])
                if ha <= 0.0 or ha >= 0.85 * pa:
                    continue
                if pf.intersection(faces[h]).area >= 0.80 * ha:
                    sub_j.append(h)
            if len(sub_j) < 2:
                continue
            fg_ch = [h for h in sub_j if fnames[h] != "none" and float(fscore[h]) >= conf]
            if len(fg_ch) < 2:
                continue
            if any(fnames[h] != "Duct" for h in fg_ch):
                continue
            if len(fg_ch) == 2 and all(src[h] >= 0 for h in fg_ch) and sum(float(f_areas_t1[h]) for h in fg_ch) >= 0.85 * pa:
                continue
            fg_area = sum(float(f_areas_t1[h]) for h in fg_ch)
            if fg_area < 0.55 * pa:
                continue
            mean_sc = float(np.mean([float(fscore[h]) for h in fg_ch]))
            if mean_sc < 0.55:
                continue
            max_sc = max(float(fscore[h]) for h in fg_ch)
            merged_drop.update(sub_j)
            g_t1 = shapely.simplify(pf, 0.3)
            primary_objs.append({
                "shape_name": "Duct",
                "vertices": np.asarray(g_t1.exterior.coords)[:-1].round(3).tolist(),
                "score": round(max(mean_sc, 0.95 * max_sc), 3),
                "refined": "t1_intact",
            })
            primary_polys.append(pf)

    # F245 / F246 (v8): Face-level mitered Elbow vuông merge (BEFORE merged_cid & BEFORE dropping 'none' halves!) —
    # recovers diagonal turning-vane square elbows whose 2 symmetric halves (3..8 corners, area 35..2500) either touch
    # directly along the 45° diagonal (+ optional tiny inner-corner notch) OR flank 1 thin diagonal turning-vane strip.
    # Runs BEFORE merged_cid so merged_cid can never steal one triangular half before both halves merge cleanly!
    if n_f >= 3:
        f_arr = np.asarray(faces, dtype=object)
        f_areas = shapely.area(f_arr)
        f_simps = _bulk_ring_coords(shapely.simplify(f_arr, 0.5))
        f_crns = np.array([len(v) for v in f_simps], dtype=np.int64)
        is_fg_f = np.array([(i not in merged_drop) and fnames[i] != "none" and float(fscore[i]) >= conf for i in range(n_f)], dtype=bool)
        is_wfg_f = np.array([(i not in merged_drop) and fnames[i] != "none" and float(fscore[i]) >= 0.35 for i in range(n_f)], dtype=bool)
        col_el = {n: idx_c for idx_c, n in enumerate(FEATURES)}
        el_ok_f = np.array([
            (i not in merged_drop)
            and (
                fnames[i] in ("none", "Eccentric Reducer", "Concentric Reducer", "Chân rẽ", "Duct", "Elbow vuông")
                or (fnames[i] == "Elbow" and float(X[i, col_el["arc_share"]]) < 0.15)
            )
            and (35.0 <= float(f_areas[i]) <= 2500.0)
            and (3 <= f_crns[i] <= 8)
            for i in range(n_f)
        ], dtype=bool)
        vane_ok_f = np.array([
            (i not in merged_drop)
            and (fnames[i] == "none")
            and (1.0 <= float(f_areas[i]) <= 22.0)
            and (f_crns[i] in (3, 4))
            for i in range(n_f)
        ], dtype=bool)
        if int(el_ok_f.sum()) >= 2:
            tr_m = shapely.STRtree(f_arr)
            mi, mj = tr_m.query(shapely.buffer(f_arr, 1.8, quad_segs=4), predicate="intersects")
            mmk = mi != mj
            mi, mj = mi[mmk], mj[mmk]
            nb_all_f: list[set[int]] = [set() for _ in range(n_f)]
            nb_fg_f: list[set[int]] = [set() for _ in range(n_f)]
            nb_wfg_f: list[set[int]] = [set() for _ in range(n_f)]
            for a_i, b_i in zip(mi.tolist(), mj.tolist()):
                nb_all_f[a_i].add(b_i)
                if is_fg_f[b_i]:
                    nb_fg_f[a_i].add(b_i)
                if is_wfg_f[b_i]:
                    nb_wfg_f[a_i].add(b_i)
            # Build candidate pairs: direct neighbours + pairs linked through 1 thin diagonal turning-vane strip
            pair_strip: dict[tuple[int, int], int] = {}
            for a_i in np.flatnonzero(el_ok_f).tolist():
                for b_i in nb_all_f[a_i]:
                    if b_i > a_i and el_ok_f[b_i]:
                        pair_strip[(a_i, b_i)] = -1
            for s_i in np.flatnonzero(vane_ok_f).tolist():
                ls_s, ss_s, _ = _mrr_axes(faces[s_i])
                if ls_s / max(ss_s, 1e-6) < 2.2:
                    continue
                adj_h = sorted(h for h in nb_all_f[s_i] if el_ok_f[h])
                for ia in range(len(adj_h)):
                    for ib in range(ia + 1, len(adj_h)):
                        pair_strip.setdefault((adj_h[ia], adj_h[ib]), s_i)
            ev_cands = []
            for (a_i, b_i), s_i in pair_strip.items():
                ra = float(f_areas[a_i]) / max(float(f_areas[b_i]), 1e-6)
                if not (0.72 <= ra <= 1.38):
                    continue
                va, vb = f_simps[a_i], f_simps[b_i]
                if len(va) == 4 and _taper(va)[2] >= 4 and len(vb) == 4 and _taper(vb)[2] >= 4:
                    continue
                if faces[a_i].intersection(faces[b_i]).area >= 0.15 * min(float(f_areas[a_i]), float(f_areas[b_i])):
                    continue
                min_per = min(float(faces[a_i].length), float(faces[b_i].length))
                if s_i < 0:
                    seam_geom = faces[a_i].boundary.intersection(faces[b_i].buffer(0.45))
                    seam = float(seam_geom.length)
                    if seam < 0.22 * min_per:
                        continue
                    seam_dir = _shared_dir(seam_geom)
                    parts_u = [faces[a_i], faces[b_i]]
                    excl = {a_i, b_i}
                else:
                    sb = faces[s_i].buffer(0.45)
                    sg_a = faces[a_i].boundary.intersection(sb)
                    sa = float(sg_a.length)
                    sb_l = float(faces[b_i].boundary.intersection(sb).length)
                    if min(sa, sb_l) < 0.20 * min_per:
                        continue
                    seam_dir = _shared_dir(sg_a)
                    parts_u = [faces[a_i], faces[s_i], faces[b_i]]
                    excl = {a_i, b_i, s_i}
                # Include any tiny inner-corner notch face touching BOTH halves (e.g. flange offset corner square)
                min_ab_area = min(float(f_areas[a_i]), float(f_areas[b_i]))
                notches = [
                    ni for ni in (nb_all_f[a_i] & nb_all_f[b_i])
                    if ni not in excl and ni not in merged_drop and fnames[ni] == "none"
                    and 0.5 <= float(f_areas[ni]) <= 0.15 * min_ab_area
                ]
                for ni in notches:
                    parts_u.append(faces[ni])
                    excl.add(ni)
                ext_fg = (nb_fg_f[a_i] | nb_fg_f[b_i]) - excl
                ext_wfg = (nb_wfg_f[a_i] | nb_wfg_f[b_i]) - excl
                if len(ext_fg) < 1:
                    continue
                one_nb_mode = len(ext_wfg) < 2
                both_fg = bool(nb_wfg_f[a_i] - excl) and bool(nb_wfg_f[b_i] - excl)
                if not both_fg:
                    # Turning vane cutting across airflow or terminal square elbow facing AHU/fan:
                    # strictly require twin ~45 deg diagonal miter halves (35..55 deg skew or right triangles).
                    sa_sk = _taper(va)[1] if len(va) == 4 else (45.0 if len(va) == 3 else 0.0)
                    sb_sk = _taper(vb)[1] if len(vb) == 4 else (45.0 if len(vb) == 3 else 0.0)
                    if not (35.0 <= sa_sk <= 55.0 and 35.0 <= sb_sk <= 55.0):
                        continue
                u = shapely.union_all([p.buffer(0.15, join_style="mitre") for p in parts_u]).buffer(-0.15, join_style="mitre")
                if u.geom_type != "Polygon" or not (75.0 <= float(u.area) <= 5000.0):
                    continue
                if _corners(u) not in (4, 5, 6):
                    continue
                rfill = float(u.area) / max(float(u.minimum_rotated_rectangle.area), 1e-9)
                ls_u, ss_u, ax_u = _mrr_axes(u)
                # F255 (v11): Require genuine ~45 deg diagonal miter seam (25..65 deg to square axes),
                # preventing false merges of a Concentric Reducer + adjacent Duct sharing a 0/90 deg flange seam!
                if seam_dir is not None:
                    d_diag = abs(float(seam_dir @ ax_u))
                    if one_nb_mode:
                        if not (0.53 <= d_diag <= 0.85 and 0.78 <= ra <= 1.28 and seam >= 0.25 * min_per):
                            continue
                    elif not (0.42 <= d_diag <= 0.91):
                        continue
                elif one_nb_mode:
                    continue
                min_rf = 0.92 if (not both_fg or one_nb_mode) else 0.88
                max_asp = 1.15 if (not both_fg or one_nb_mode) else 1.25
                if rfill >= min_rf and ls_u / max(ss_u, 1e-6) <= max_asp:
                    # F273: Never accept a mitered_ev merge that swallows an existing confident external Duct/object
                    # (e.g. merging a Chân rẽ + Eccentric Reducer on doc000214_p10 or 2 none-halves inside a Duct).
                    swallows_ev = False
                    for h_e in tr_m.query(u, predicate="intersects"):
                        h_e = int(h_e)
                        if h_e in excl or h_e in merged_drop:
                            continue
                        if is_fg_f[h_e] and float(f_areas[h_e]) >= 0.35 * float(u.area):
                            if u.intersection(faces[h_e]).area >= 0.50 * float(f_areas[h_e]):
                                swallows_ev = True
                                break
                    if not swallows_ev:
                        ev_cands.append((rfill, a_i, b_i, s_i, notches, u))
            for _, a_i, b_i, s_i, notches, u in sorted(ev_cands, key=lambda t: -t[0]):
                if a_i in merged_drop or b_i in merged_drop or (s_i >= 0 and s_i in merged_drop):
                    continue
                merged_drop.add(a_i)
                merged_drop.add(b_i)
                if s_i >= 0:
                    merged_drop.add(s_i)
                for ni in notches:
                    merged_drop.add(ni)
                g = shapely.simplify(u, 0.3)
                sc_ev = max(float(fscore[a_i]), float(fscore[b_i]), RULE_SCORE)
                primary_objs.append({
                    "shape_name": "Elbow vuông",
                    "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                    "score": round(sc_ev, 3),
                    "refined": "mitered_ev",
                })
                primary_polys.append(u)

    if merge_subfaces and cid_subfaces:
        for cid, subs in cid_subfaces.items():
            if len(subs) < 2 or cid not in cid_pr:
                continue
            pr_c = cid_pr[cid]
            if 1.0 - float(pr_c[0]) < 0.50:
                continue
            k_c = int(pr_c[1:].argmax()) + 1
            if not (1 <= k_c <= 7):
                continue
            idxs = [q[0] for q in subs if q[0] not in merged_drop]
            if len(idxs) < 2:
                continue
            if sum(q[2] for q in subs if q[0] not in merged_drop) < 0.55 * cid_len.get(cid, 1e9):
                continue
            if sum(1 for i in idxs if fnames[i] not in ("none", "Duct") and float(fscore[i]) >= 0.65) >= 2:
                continue
            u = shapely.union_all([faces[i].buffer(0.4, join_style="mitre") for i in idxs]).buffer(-0.4, join_style="mitre")
            if u.geom_type != "Polygon" or u.area <= MIN_AREA:
                continue
            if k_c == 1:
                if any(fwhy[i] in ("taper", "three_ways", "four_ways", "l_elbow", "end_taper")
                       or fnames[i] in ("Elbow", "Elbow vuông", "Concentric Reducer", "Eccentric Reducer", "Chân rẽ")
                       for i in idxs):
                    continue
                # F264 (v18): Never merge 2+ already-clean confident separate Ducts (e.g. 2D.pdf #111+#112)
                if all(fnames[i] == "Duct" and float(fscore[i]) >= 0.55 for i in idxs):
                    continue
                if u.area / max(u.minimum_rotated_rectangle.area, 1e-9) < 0.85 or _corners(u) != 4:
                    continue
            elif k_c == 3:
                # Never emit a half-triangle split Elbow vuông (rf ~ 0.50) from merged_cid
                if u.area > 400.0 or all(fnames[i] != "none" for i in idxs):
                    continue
                if u.area / max(u.minimum_rotated_rectangle.area, 1e-9) < 0.72:
                    continue
            elif k_c == 6:
                if u.area > 300.0 or all(fnames[i] != "none" and float(fscore[i]) >= 0.65 for i in idxs):
                    continue
                if u.area / max(u.convex_hull.area, 1e-9) < 0.85:
                    continue
            else:
                if u.area > 400.0 or all(fnames[i] != "none" for i in idxs):
                    continue
            # F237: never accept a merged union that swallows an external confident face outside idxs
            if ftree_all is not None:
                idx_set = set(idxs)
                swallows_ext = False
                for h in ftree_all.query(u, predicate="intersects"):
                    h = int(h)
                    if h in idx_set or fnames[h] == "none" or float(fscore[h]) < conf:
                        continue
                    ia_uh = u.intersection(faces[h]).area
                    if (ia_uh >= 0.50 * faces[h].area
                            or (fnames[h] == OBJ8_CLASSES[k_c] and float(fscore[h]) >= 0.80
                                and ia_uh >= 0.70 * u.area)):
                        swallows_ext = True
                        break
                if swallows_ext:
                    continue
            merged_drop.update(idxs)
            nm = reducer_kind(u) if k_c in (4, 5) else OBJ8_CLASSES[k_c]
            g = shapely.simplify(u, 0.3)
            primary_objs.append({
                "shape_name": nm,
                "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                "score": round(float(1.0 - pr_c[0]), 3),
                "refined": "merged_cid",
            })
            primary_polys.append(u)

    col_f = {name: idx for idx, name in enumerate(FEATURES)}
    # Align classifier columns to OBJ8_CLASSES (0..7) for safe Bayesian class fusion
    pr_obj8 = np.zeros((n_f, 8), dtype=np.float64)
    if len(pr_f):
        obj8_idx = {name: k for k, name in enumerate(OBJ8_CLASSES)}
        for col_k, cls_id in enumerate(clf.classes_):
            k8 = obj8_idx.get(classes[int(cls_id)])
            if k8 is not None:
                pr_obj8[:, k8] += pr_f[:, col_k]

    for i in range(n_f):
        if i in merged_drop:
            continue
        f = faces[i]
        nm, sc_val, why = fnames[i], float(fscore[i]), fwhy[i]
        cid, ciou, csh = int(f_best_cid[i]), float(f_best_iou[i]), float(f_best_sh[i])
        has_match = (cid >= 0 and cid in cid_pr and ciou >= 0.50)
        pr_c = cid_pr[cid] if has_match else None

        if has_match and why not in ("taper", "three_ways", "four_ways", "symbol", "l_elbow", "end_taper"):
            # F237 / F255 (v11): Whole-face cluster-consensus GroupClsHead FP veto.
            # Uses length-weighted consensus across ALL clusters overlapping the face so a single fragmented
            # sub-cluster on a long dashed duct (e.g. MB TH4 gt#15) never vetoes a confident connected trunk.
            p_none_c = float(pr_c[0])
            if f_pnone_den[i] >= 0.50 * max(float(lf[i]), 1e-9):
                p_none_eff = min(p_none_c, float(f_pnone_num[i] / max(f_pnone_den[i], 1e-9)))
            else:
                p_none_eff = p_none_c
            if not (len(fnb[i]) >= 2 and sc_val >= 0.75):
                if (p_none_eff >= fp_veto_thr and sc_val < fp_veto_fscore_max) or (
                    p_none_eff >= 0.85 and (sc_val < 0.85 or len(fnb[i]) == 0)
                ):
                    continue
        hf_i = float(X[i, col_f["hull_fill"]])
        rf_i = float(X[i, col_f["rect_fill"]])
        crn_i = int(round(X[i, col_f["corners"]]))
        arc_i = float(X[i, col_f["arc_share"]])
        if nm == "none" or sc_val < conf:
            # F245 (v7) / F255 (v11): Gate cid_rescue to physically valid connected faces (len(fnb) >= 1, width >= 1.5 pt)
            if (has_match and (1.0 - float(pr_c[0])) >= none_rescue_thr
                    and len(fnb[i]) >= 1 and float(np.expm1(X[i, col_f["log_short"]])) >= 1.5
                    and not (hf_i < 0.30 and f.area < 15.0)):
                k_c = int(pr_c[1:].argmax()) + 1
                if 1 <= k_c <= 7:
                    r_nm = reducer_kind(f) if k_c in (4, 5) else OBJ8_CLASSES[k_c]
                    if r_nm == "Duct" and (hf_i < 0.72 or (crn_i == 3 and f.area < 25.0)):
                        continue
                    if r_nm in ("Concentric Reducer", "Eccentric Reducer") and (hf_i < 0.78 or rf_i < 0.45 or (crn_i == 3 and f.area < 25.0)):
                        continue
                    if r_nm == "Elbow" and crn_i == 3 and arc_i < 0.15 and f.area < 15.0:
                        continue
                    rescued_cands.append((f, r_nm, float(1.0 - pr_c[0]), "cid_rescue", src[i]))
            continue
        # F249 (v9) / F257 (v12) / F261 (v16): Reject low-confidence tiny terminal/isolated square Duct noise boxes
        # (protects clean 2-neighbour inline duct segments on zoomed-out small-scale pages!)
        if nm == "Duct" and why == "face" and f.area < 22.0 and X[i, col_f["aspect"]] < 1.35:
            if (len(fnb[i]) <= 1 and sc_val < 0.72) or (sc_val < 0.50 and float(X[i, col_f["all_ink_in_ratio"]]) >= 0.80):
                continue
        if group_objects is not None and why not in ("taper", "three_ways", "four_ways", "symbol", "l_elbow", "end_taper"):
            # F249 (v9) / F257 (v12): Gentle Bayesian class fusion (0.75 face_clf + 0.25 GroupClsHead) when matched
            if cid >= 0 and cid in cid_pr and (ciou >= 0.50 or csh >= 0.70):
                p_mix = 0.75 * pr_obj8[i] + 0.25 * cid_pr[cid]
                k_fg = int(np.argmax(p_mix[1:])) + 1
                new_nm = OBJ8_CLASSES[k_fg]
                if new_nm != nm and float(p_mix[k_fg]) >= 0.50:
                    allow_tee = (new_nm != "Tee") or (
                        len(fnb[i]) >= 3 and (cusps(f) >= 1 or (crn_i >= 8 and arc_i >= 0.08 and hf_i <= 0.95))
                    )
                    block_rect_elbow = (
                        nm == "Duct" and new_nm == "Elbow"
                        and crn_i == 4 and int(round(X[i, col_f["right_corners"]])) == 4 and arc_i < 0.05
                    )
                    block_side_tap_red = (
                        nm in ("Chân rẽ", "Chân rẽ vuông tròn")
                        and new_nm in ("Concentric Reducer", "Eccentric Reducer")
                        and (int(round(X[i, col_f["nb_t_side_cnt"]])) >= 1 or float(X[i, col_f["wide_end_overhang"]]) > 1.38)
                    )
                    if (not (nm in ("Concentric Reducer", "Eccentric Reducer") and new_nm == "Duct")
                            and allow_tee and not block_rect_elbow and not block_side_tap_red):
                        nm = reducer_kind(f) if k_fg in (4, 5) else new_nm
                        sc_val = max(sc_val, float(p_mix[k_fg]))
                        why = "bayes"
            if has_match and why != "bayes":
                p_fg_c = 1.0 - float(pr_c[0])
                p_cr = float(pr_c[6]) / max(p_fg_c, 1e-9)
                p_ev = float(pr_c[3]) / max(p_fg_c, 1e-9)
                p_rd = float(pr_c[4] + pr_c[5]) / max(p_fg_c, 1e-9)
                rcrn_i = int(round(X[i, col_f["right_corners"]]))
                sk_i = float(X[i, col_f["skew_deg"]])
                ts_i = int(round(X[i, col_f["nb_t_side_cnt"]]))
                coax_i = int(round(X[i, col_f["coaxial_ends"]]))
                ovh_i = float(X[i, col_f["wide_end_overhang"]])
                asp_i = float(X[i, col_f["aspect"]])
                vc_i = float(X[i, col_f["has_v_crease"]])
                is_rect_no_v = (crn_i == 4 and rcrn_i == 4 and sk_i < 2.0 and vc_i < 0.5)
                is_clean_trunk = (
                    (sc_val >= 0.65 and (f.area >= 30.0 or asp_i >= 2.2) and ts_i == 0 and ovh_i <= 1.25 and vc_i < 0.5)
                    # F273: Protect crisp 4-right-corner zero-V-crease straight ducts from noisy Viewer cid_cr overrides:
                    # (a) coaxial straight inline ducts, (b) huge confident trunk ducts, (c) clean non-side-tap ducts.
                    or (is_rect_no_v and ts_i == 0 and coax_i == 1 and ovh_i <= 1.38)
                    or (is_rect_no_v and sc_val >= 0.80 and f.area >= 80.0 and ovh_i <= 1.38)
                    or (is_rect_no_v and ts_i == 0 and sc_val >= 0.55 and (f.area >= 20.0 or asp_i >= 2.2) and ovh_i <= 1.38)
                )
                if nm == "Duct" and p_cr >= cr_override_thr and not is_clean_trunk:
                    nm, why = "Chân rẽ", "cid_cr"
                elif nm == "Duct" and p_ev >= ev_override_thr and asp_i <= 1.55 and coax_i == 0:
                    nm, why = "Elbow vuông", "cid_ev"
                elif (nm == "Chân rẽ" and p_rd >= 0.65 and sc_val < 0.75
                      and X[i, col_f["corners"]] == 4 and X[i, col_f["nb_t_side_cnt"]] == 0
                      and float(X[i, col_f["side_ratio"]]) < TAPER_RATIO
                      and float(X[i, col_f["skew_deg"]]) >= TAPER_SKEW
                      and float(X[i, col_f["wide_end_overhang"]]) <= 1.38
                      and float(X[i, col_f["has_v_crease"]]) < 0.5):
                    nm, why = reducer_kind(f), "cid_rd"
        # F255 (v11): Physical convexity & non-triangle validity guard (67,658 GT objects: 0/34,792 Ducts & 1/987 Reducers have hf < 0.80)
        if nm == "Duct" and ((hf_i < 0.72 and (f.area < 150.0 or crn_i <= 5)) or (crn_i == 3 and f.area < 25.0 and sc_val < 0.65)):
            continue
        if nm in ("Concentric Reducer", "Eccentric Reducer") and (hf_i < 0.78 or rf_i < 0.45 or (crn_i == 3 and f.area < 25.0)):
            continue
        if nm == "Elbow" and crn_i == 3 and arc_i < 0.15 and f.area < 15.0:
            continue
        if hf_i < 0.30 and f.area < 15.0:
            continue
        if nm != "none" and sc_val >= conf:
            g = shapely.simplify(f, 0.3)
            obj = {
                "shape_name": nm,
                "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                "score": round(sc_val, 3),
                "refined": why,
                "_ai": float(X[i, col_f["all_ink_in_ratio"]]),
            }
            if src[i] >= 0:
                obj["item"] = int(src[i])
            primary_objs.append(obj)
            primary_polys.append(f)

    # F237 / F254 (v10) / F255 (v11): Unified Overlap & Containment Resolver on primary_objs.
    #   Case 1 (X-crossing: ia < 0.70 * min_area & iou < 0.65): ALWAYS KEEP BOTH!
    #   Case 2 (same-region dup: iou >= 0.65, with boundary share >= 0.35 for iou < 0.85): keep higher-priority/score.
    #   Case 3 (parent partitioned by >= 2 valid children covering >= 65% of parent): drop parent.
    #   Case 4 (single strictly contained sub-object S inside surviving L, ia >= 0.80 * area_S, area_L >= 1.25 * area_S):
    #     drop S if (a) 3-corner inner V-triangle, (b) low-conf carved sub-face (sc_S < 0.65 & sc_L >= sc_S + 0.05),
    #     (c) floating isolated interior damper/collar box (zero other neighbours anywhere, sc_S < 0.80, not riser/Elbow),
    #     or (d) high-boundary near-duplicate (iou >= 0.45, bsh >= 0.55, ext_nb == 0, sc_S < sc_L).
    if len(primary_objs) >= 2:
        p_arr = np.asarray(primary_polys, dtype=object)
        p_areas = shapely.area(p_arr)
        tr_p = shapely.STRtree(p_arr)
        oi, oj = tr_p.query(p_arr, predicate="intersects")
        mo = oi < oj
        oi, oj = oi[mo], oj[mo]
        drop_ov: set[int] = set()
        children_of: dict[int, list[tuple[int, float]]] = {}
        contained_pairs: list[tuple[int, int, float, float, float]] = []
        if len(oi):
            ia_v = shapely.area(shapely.intersection(p_arr[oi], p_arr[oj]))
            pos_m = ia_v > 0.0
            oi, oj, ia_v = oi[pos_m], oj[pos_m], ia_v[pos_m]
            if len(oi):
                sa_v, sb_v = p_areas[oi], p_areas[oj]
                iou_v = ia_v / np.maximum(sa_v + sb_v - ia_v, 1e-9)
                need_ch = (iou_v < 0.65) & (ia_v >= 0.75 * np.minimum(sa_v, sb_v)) & (np.maximum(sa_v, sb_v) >= 1.35 * np.minimum(sa_v, sb_v))
                need_nest = (iou_v < 0.65) & (ia_v >= 0.80 * np.minimum(sa_v, sb_v)) & (np.maximum(sa_v, sb_v) >= 1.25 * np.minimum(sa_v, sb_v))
                ext_cache: dict[int, object] = {}
                ebuf_cache: dict[int, object] = {}
                per_cache: dict[int, float] = {}

                def _get_ext(idx_p: int):
                    if idx_p not in ext_cache:
                        ex = shapely.get_exterior_ring(p_arr[idx_p])
                        ext_cache[idx_p] = ex
                        per_cache[idx_p] = max(float(shapely.length(ex)), 1e-9)
                        ebuf_cache[idx_p] = shapely.buffer(ex, 0.8, quad_segs=4)
                    return ext_cache[idx_p], per_cache[idx_p], ebuf_cache[idx_p]

                _FIT_OV_NAMES = {"Chân rẽ", "Chân rẽ vuông tròn", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn"}
                for k_i, (a, b, ia, sa, sb, iou) in enumerate(zip(oi.tolist(), oj.tolist(), ia_v.tolist(), sa_v.tolist(), sb_v.tolist(), iou_v.tolist())):
                    both_fit_ov = (
                        str(primary_objs[a].get("shape_name") or "") in _FIT_OV_NAMES
                        and str(primary_objs[b].get("shape_name") or "") in _FIT_OV_NAMES
                        and ia >= 0.60 * min(sa, sb)
                    )
                    if iou >= 0.65 or both_fit_ov:
                        # F264 (v18): Strictly contained concentric double-frame boxes (ia >= 0.95 * min_area, e.g.
                        # inner grille/duct frame inside outer duct) are NEVER X-crossings -> deduplicate even at bsh==0!
                        if (not both_fit_ov) and iou < 0.85 and ia < 0.95 * min(sa, sb):
                            ea, pa, eba = _get_ext(a)
                            eb, pb, ebb = _get_ext(b)
                            if max(float(ea.intersection(ebb).length) / pa, float(eb.intersection(eba).length) / pb) < 0.35:
                                continue
                        if both_fit_ov and max(sa, sb) >= 1.15 * min(sa, sb) and ia >= 0.78 * min(sa, sb):
                            # Prefer the complete enclosing fitting over a partial sub-piece (e.g. 2/3-triangle slice)
                            drop_ov.add(a if sa < sb else b)
                            continue
                        ra = (primary_objs[a].get("refined") in ("taper", "three_ways", "four_ways", "symbol", "l_elbow", "end_taper"), float(primary_objs[a].get("score", 0.0)))
                        rb = (primary_objs[b].get("refined") in ("taper", "three_ways", "four_ways", "symbol", "l_elbow", "end_taper"), float(primary_objs[b].get("score", 0.0)))
                        drop_ov.add(b if ra >= rb else a)
                    else:
                        if need_ch[k_i] or need_nest[k_i]:
                            s_i, l_i = (a, b) if sa <= sb else (b, a)
                            es, ps_l, _ = _get_ext(s_i)
                            _, _, ebl = _get_ext(l_i)
                            bsh = float(es.intersection(ebl).length) / ps_l
                            if need_ch[k_i] and bsh >= 0.30:
                                children_of.setdefault(l_i, []).append((s_i, ia))
                            if need_nest[k_i]:
                                contained_pairs.append((s_i, l_i, ia, iou, bsh))
        for l_i, ch in children_of.items():
            if l_i in drop_ov:
                continue
            ch_valid = [(c, ia) for c, ia in ch if c not in drop_ov]
            if len(ch_valid) >= 2 and sum(ia for _, ia in ch_valid) >= 0.65 * float(p_areas[l_i]):
                drop_ov.add(l_i)
        # Case 4: Resolve remaining single-child strictly contained duplicates (never touching surviving X-crossings!)
        rem_nested = [(s_i, l_i, ia, iou, bsh) for s_i, l_i, ia, iou, bsh in contained_pairs if s_i not in drop_ov and l_i not in drop_ov]
        if rem_nested:
            n_p = len(primary_objs)
            ni, nj = tr_p.query(shapely.buffer(p_arr, 1.5, quad_segs=4), predicate="intersects")
            nb_p: list[set[int]] = [set() for _ in range(n_p)]
            for a_n, b_n in zip(ni.tolist(), nj.tolist()):
                if a_n != b_n and a_n not in drop_ov and b_n not in drop_ov:
                    nb_p[a_n].add(b_n)
            crn_cache: dict[int, int] = {}
            for s_i, l_i, _ia, iou, bsh in rem_nested:
                if s_i in drop_ov or l_i in drop_ov:
                    continue
                if s_i not in crn_cache:
                    crn_cache[s_i] = _corners(primary_polys[s_i])
                crn_s = crn_cache[s_i]
                os_d, ol_d = primary_objs[s_i], primary_objs[l_i]
                sc_s, sc_l = float(os_d.get("score", 0.0)), float(ol_d.get("score", 0.0))
                sn_s = str(os_d.get("shape_name") or "")
                ref_s = str(os_d.get("refined") or "")
                is_rule_s = ref_s in ("taper", "three_ways", "four_ways", "symbol", "l_elbow", "end_taper")
                if crn_s <= 3:
                    drop_ov.add(s_i)
                    continue
                # Split half-elbow / notched sub-piece strictly contained inside a surviving Elbow vuông / Elbow / Tee
                # (e.g. 45-deg diagonal turning-vane half with inner corner notch, crn=4..5, touching adjacent duct -> ext_nb>0):
                # ALWAYS drop S even when ext_nb > 0!
                ol_nm = str(ol_d.get("shape_name") or "")
                if (ol_nm in ("Elbow vuông", "Elbow", "Tee")
                        and sn_s in ("Elbow vuông", "Elbow", "Concentric Reducer", "Eccentric Reducer", "Chân rẽ")
                        and _ia >= 0.85 * float(p_areas[s_i])
                        and float(p_areas[s_i]) <= 0.72 * float(p_areas[l_i])
                        and bsh >= 0.45):
                    drop_ov.add(s_i)
                    continue
                # F264 (v18) / F274: Coaxial same-width nested sub-Duct duplicate inside a larger straight rectangular Duct
                # (covers both cross-item AND single-item CAD hatch/fire-rated sub-boxes like C3-CH01 & doc000191).
                # Projects S onto L's cross-sectional normal perp_l so stubby/near-square half-ducts whose MRR long axis
                # flips 90 deg are handled identically, while strictly preserving perpendicular crossing ducts (bsh <= 0.26),
                # interior square risers (bsh <= 0.50), different-width stacked ducts, and closed-item ducts inside
                # cross-item merged faces (item_s >= 0 and item_l < 0).
                if (sn_s == "Duct" and ol_nm == "Duct"
                        and crn_s == 4 and _ia >= 0.85 * float(p_areas[s_i]) and bsh >= 0.72
                        and (int(os_d.get("item", -1)) < 0 or int(ol_d.get("item", -1)) >= 0)
                        and (sc_s < sc_l or (sc_l >= 0.85 and int(ol_d.get("item", -1)) >= 0))):
                    if l_i not in crn_cache:
                        crn_cache[l_i] = _corners(primary_polys[l_i])
                    if crn_cache[l_i] == 4:
                        ll_s, ss_s, ax_s = _mrr_axes(primary_polys[s_i])
                        ll_l, ss_l, ax_l = _mrr_axes(primary_polys[l_i])
                        rf_s = float(p_areas[s_i]) / max(ll_s * ss_s, 1e-9)
                        rf_l = float(p_areas[l_i]) / max(ll_l * ss_l, 1e-9)
                        if rf_s >= 0.90 and rf_l >= 0.92:
                            perp_l = np.array([-ax_l[1], ax_l[0]])
                            w_perp_s = float(np.ptp(np.asarray(primary_polys[s_i].exterior.coords) @ perp_l))
                            ax_align = max(abs(float(ax_s @ ax_l)), abs(float(ax_s @ perp_l)))
                            if 0.90 <= w_perp_s / max(ss_l, 1e-6) <= 1.10 and ax_align >= 0.96:
                                drop_ov.add(s_i)
                                continue
                other_nbs = [k for k in nb_p[s_i] if k != l_i and k not in drop_ov]
                # Count neighbours strictly OUTSIDE L (a real stacked/crossing route exits L; interior dampers/sub-boxes do not!)
                ext_nb = sum(
                    1 for k in other_nbs
                    if primary_polys[k].intersection(primary_polys[l_i]).area < 0.50 * max(float(p_areas[k]), 1e-9)
                )
                if ext_nb > 0:
                    continue
                ar_sl = float(p_areas[s_i]) / max(float(p_areas[l_i]), 1e-9)
                # Interior damper/slat/collar boxes sitting strictly inside L with ZERO external route connections (ext_nb == 0)
                # (keeps crossing routes with ext_nb >= 1 and large half-ducts with ar_sl >= 0.40 like doc000199 514/1149 pt²)
                if not other_nbs and ar_sl < 0.40 and sn_s not in ("Chân rẽ vuông tròn", "Elbow") and sc_s < 0.72:
                    drop_ov.add(s_i)
                    continue
                # F274: Strictly contained isolated interior Duct/grille sub-box inside a clean rectangular Duct
                # (zero other neighbours anywhere -> cannot belong to a crossing route).
                if (not other_nbs and sn_s == "Duct" and ol_nm == "Duct"
                        and _ia >= 0.95 * float(p_areas[s_i]) and sc_s < sc_l):
                    if l_i not in crn_cache:
                        crn_cache[l_i] = _corners(primary_polys[l_i])
                    if crn_cache[l_i] == 4 and (sc_s < 0.65 or (iou >= 0.50 and bsh >= 0.50)):
                        drop_ov.add(s_i)
                        continue
                if (not is_rule_s) and ar_sl < 0.35 and sn_s != "Chân rẽ vuông tròn" and sc_s < 0.58 and sc_l >= sc_s + 0.08:
                    drop_ov.add(s_i)
                    continue
                # High-overlap wall-sharing near-duplicate covering the same sub-region
                if iou >= 0.50 and bsh >= 0.60 and sc_s < sc_l:
                    drop_ov.add(s_i)
        if drop_ov:
            primary_objs = [o for i, o in enumerate(primary_objs) if i not in drop_ov]
            primary_polys = [p for i, p in enumerate(primary_polys) if i not in drop_ov]

    if rescued_cands:
        ptree = shapely.STRtree(np.asarray(primary_polys, dtype=object)) if primary_polys else None
        accepted_r: list = []
        for f, nm, sc_val, why, item_s in sorted(rescued_cands, key=lambda q: -q[2]):
            bad = False
            if ptree is not None:
                for h in ptree.query(f, predicate="intersects"):
                    hp = primary_polys[int(h)]
                    if hp.intersection(f).area > 0.30 * min(f.area, hp.area):
                        bad = True
                        break
            if not bad and accepted_r:
                for hp in accepted_r:
                    if hp.intersects(f) and hp.intersection(f).area > 0.30 * min(f.area, hp.area):
                        bad = True
                        break
            if bad:
                continue
            g = shapely.simplify(f, 0.3)
            obj = {
                "shape_name": nm,
                "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                "score": round(sc_val, 3),
                "refined": why,
            }
            if item_s >= 0:
                obj["item"] = int(item_s)
            primary_objs.append(obj)
            primary_polys.append(f)
            accepted_r.append(f)

    # Recover crisp stubby inline rectangular Duct spools (L < W, e.g. 6x14 pt transition sections between Reducer and Duct)
    # whose flipped MRR long axis previously gave coaxial_ends=0 / end_caps_touched=0 under dense insulation hatch:
    # strictly require 4 right corners, both opposite port edges of width W matching 2 distinct coaxial HVAC neighbours,
    # and real picked CAD stroke coverage (>= 45%) on BOTH perpendicular side walls (never bridges empty air).
    if primary_polys and n_f and len(segs.seg):
        from shapely.geometry import LineString

        _COAX_NB = {"Duct", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn", "Elbow", "Elbow vuông", "Tee"}
        spool_idx = []
        for i in range(n_f):
            if i in merged_drop:
                continue
            if fnames[i] != "none" and float(fscore[i]) >= conf:
                continue
            f = faces[i]
            if f.area < 20.0:
                continue
            if int(round(X[i, col_f["corners"]])) != 4 or int(round(X[i, col_f["right_corners"]])) != 4:
                continue
            if float(X[i, col_f["rect_fill"]]) < 0.95 or float(X[i, col_f["hull_fill"]]) < 0.97:
                continue
            ls_sp, ss_sp, _ = _mrr_axes(f)
            if ss_sp < 3.0 or ss_sp / max(ls_sp, 1e-6) < 0.25:
                continue
            spool_idx.append(i)
        if spool_idx:
            pk_m_sp = picked[segs.owner]
            pk_lines_sp = shapely.linestrings(segs.seg[pk_m_sp].reshape(-1, 2, 2)) if pk_m_sp.any() else None
            pk_tree_sp = shapely.STRtree(pk_lines_sp) if pk_lines_sp is not None else None
            p_arr_sp = np.asarray(primary_polys, dtype=object)
            ptree_sp = shapely.STRtree(p_arr_sp)
            p_axes_sp = [_mrr_axes(p) if p.area > 0 else (0.0, 0.0, np.array([1.0, 0.0])) for p in primary_polys]
            for i in spool_idx:
                f = faces[i]
                hits_sp = [int(h) for h in ptree_sp.query(f.buffer(1.0, quad_segs=2), predicate="intersects")]
                if any(primary_polys[h].intersection(f).area > 0.20 * min(f.area, primary_polys[h].area) for h in hits_sp):
                    continue
                v_sp = np.asarray(shapely.simplify(f, 0.3).exterior.coords)[:-1]
                if len(v_sp) != 4:
                    continue
                edges_sp = [LineString([v_sp[k], v_sp[(k + 1) % 4]]) for k in range(4)]
                elens_sp = [float(e.length) for e in edges_sp]
                matched_spool = False
                spool_nbs = (-1, -1)
                for p0, p1, w0, w1 in ((0, 2, 1, 3), (1, 3, 0, 2)):
                    wa, wb = elens_sp[p0], elens_sp[p1]
                    lw_a, lw_b = elens_sp[w0], elens_sp[w1]
                    if min(wa, wb) < 3.0 or min(lw_a, lw_b) < 3.0:
                        continue
                    # Strictly target stubby L < W spools (0.25 <= L/W <= 0.85) where MRR flipped 90 deg;
                    # excludes thin flange strips (< 0.25), square VAV/riser boxes (~1.0), and long equipment bays (> 1.0).
                    if abs(wa - wb) > 0.15 * max(wa, wb) or not (0.25 <= min(lw_a, lw_b) / max(wa, wb) <= 0.85):
                        continue
                    # Both opposite port edges must touch two DISTINCT coaxial HVAC objects matching port width
                    def _port_nb(edge_g, w_port):
                        eb = edge_g.buffer(0.85, quad_segs=2)
                        ev = np.asarray(edge_g.coords[1]) - np.asarray(edge_g.coords[0])
                        eu = ev / max(float(np.hypot(ev[0], ev[1])), 1e-9)
                        for h in hits_sp:
                            nm_h = str(primary_objs[h].get("shape_name") or "")
                            if nm_h not in _COAX_NB:
                                continue
                            sh = float(primary_polys[h].boundary.intersection(eb).length)
                            if sh < 0.80 * w_port:
                                continue
                            if nm_h == "Duct":
                                # Port edge must align with the Duct's cross-sectional width (end cap), NOT its long wall!
                                _, ss_h, ax_h = p_axes_sp[h]
                                if abs(float(eu @ ax_h)) > 0.25:
                                    continue
                                if not (0.85 * ss_h <= w_port <= 1.15 * ss_h):
                                    continue
                            return h
                        return -1
                    nb_a = _port_nb(edges_sp[p0], wa)
                    nb_b = _port_nb(edges_sp[p1], wb)
                    if nb_a < 0 or nb_b < 0 or nb_a == nb_b:
                        continue
                    # Both perpendicular side walls must have real picked CAD stroke coverage (>= 45%, dashed-safe)
                    if pk_tree_sp is None:
                        continue
                    walls_ok = True
                    for wi, lw_i in ((w0, lw_a), (w1, lw_b)):
                        wb_g = edges_sp[wi].buffer(1.2, quad_segs=2)
                        hs_w = pk_tree_sp.query(wb_g, predicate="intersects")
                        cov_w = float(shapely.length(shapely.intersection(pk_lines_sp[hs_w], wb_g)).sum()) if len(hs_w) else 0.0
                        if cov_w < 0.45 * lw_i:
                            walls_ok = False
                            break
                    if not walls_ok:
                        continue
                    matched_spool = True
                    spool_nbs = (nb_a, nb_b)
                    break
                if matched_spool:
                    # Prefer absorbing the stubby spool seamlessly into an adjacent coaxial same-width Duct
                    # (avoiding split-duct fragments on continuous runs like MB TH4) when union stays a crisp rectangle.
                    merged_into_duct = False
                    duct_nbs = [h for h in spool_nbs if str(primary_objs[h].get("shape_name") or "") == "Duct"]
                    if duct_nbs:
                        dh = max(duct_nbs, key=lambda h: float(primary_polys[h].area))
                        u_sp = shapely.union_all([primary_polys[dh].buffer(0.15, join_style="mitre"), f.buffer(0.15, join_style="mitre")]).buffer(-0.15, join_style="mitre")
                        if u_sp.geom_type == "Polygon" and _corners(u_sp) == 4:
                            if float(u_sp.area) / max(float(u_sp.minimum_rotated_rectangle.area), 1e-9) >= 0.94:
                                g_u = shapely.simplify(u_sp, 0.3)
                                primary_objs[dh]["vertices"] = np.asarray(g_u.exterior.coords)[:-1].round(3).tolist()
                                primary_polys[dh] = u_sp
                                p_axes_sp[dh] = _mrr_axes(u_sp)
                                merged_into_duct = True
                    if not merged_into_duct:
                        g = shapely.simplify(f, 0.3)
                        obj = {
                            "shape_name": "Duct",
                            "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
                            "score": round(max(0.75, float(pr_obj8[i, 1])), 3),
                            "refined": "inline_spool",
                            "_ai": float(X[i, col_f["all_ink_in_ratio"]]),
                        }
                        if src[i] >= 0:
                            obj["item"] = int(src[i])
                        primary_objs.append(obj)
                        primary_polys.append(f)
                        p_axes_sp.append(_mrr_axes(f))

    out_objs = drop_spurious_ducts(primary_objs, DUCT_MIN_W, DUCT_ISO_AREA)
    # Reject thin dead-end sidewall grille/diffuser/collar pads misclassified as Duct:
    # a 4-corner rectangle plastered flush along a wider Duct's long sidewall (ss <= 0.45*ss_host, ls <= 0.65*ls_host,
    # >= 70% of its long edge shared with host's sidewall) with ZERO connections on both short ends and either
    # interior grille/louver hatching (_ai >= 0.55) or ultra-thin pad size (ss <= 2.0 pt, area <= 25 pt²).
    if len(out_objs) >= 2:
        from shapely.geometry import LineString, Polygon

        sw_polys = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
                    for o in out_objs]
        sw_arr = np.asarray(sw_polys, dtype=object)
        sw_axes = [_mrr_axes(p) if p.area > 0 else (0.0, 0.0, np.array([1.0, 0.0])) for p in sw_polys]
        sw_tree = shapely.STRtree(sw_arr)
        drop_sw: set[int] = set()
        for i, o in enumerate(out_objs):
            if o.get("shape_name") != "Duct":
                continue
            pi = sw_polys[i]
            if pi.area <= 0.0 or pi.area > 120.0:
                continue
            ls_i, ss_i, ax_i = sw_axes[i]
            if ss_i <= 0.0 or ls_i / max(ss_i, 1e-6) < 1.5:
                continue
            if pi.area / max(ls_i * ss_i, 1e-9) < 0.88 or _corners(pi) != 4:
                continue
            ai_i = float(o.get("_ai", 0.0))
            if not (ai_i >= 0.55 or (ss_i <= 2.0 and pi.area <= 25.0)):
                continue
            hits_sw = [int(h) for h in sw_tree.query(pi.buffer(1.0, quad_segs=2), predicate="intersects") if int(h) != i]
            if not hits_sw:
                continue
            host_j = -1
            for h in hits_sw:
                if out_objs[h].get("shape_name") != "Duct":
                    continue
                ph = sw_polys[h]
                ls_h, ss_h, ax_h = sw_axes[h]
                if ss_i > 0.45 * ss_h or ls_i > 0.65 * ls_h:
                    continue
                if abs(float(ax_i @ ax_h)) < 0.96:
                    continue
                if pi.intersection(ph).area >= 0.25 * pi.area:
                    continue
                sh_l = float(pi.exterior.intersection(ph.exterior.buffer(0.85, quad_segs=2)).length)
                if sh_l >= 0.70 * ls_i:
                    host_j = h
                    break
            if host_j < 0:
                continue
            # Ensure BOTH short end-caps of S have ZERO connections to any other object (real parallel ducts connect at an end!)
            v_i = np.asarray(shapely.simplify(pi, 0.3).exterior.coords)[:-1]
            if len(v_i) != 4:
                continue
            end_connected = False
            for k_e in range(4):
                p_a, p_b = v_i[k_e], v_i[(k_e + 1) % 4]
                ev = p_b - p_a
                el = float(np.hypot(ev[0], ev[1]))
                if el <= 1e-6 or abs(float((ev / el) @ ax_i)) > 0.35:
                    continue   # long edge, not a short end cap
                eb = LineString([p_a, p_b]).buffer(1.0, quad_segs=2)
                for h in hits_sw:
                    if h == host_j:
                        continue
                    if sw_polys[h].intersects(eb):
                        end_connected = True
                        break
                if end_connected:
                    break
            if not end_connected:
                drop_sw.add(i)
        if drop_sw:
            out_objs = [o for i, o in enumerate(out_objs) if i not in drop_sw]
    # Reject phantom cross-item Ducts formed by virtual _caps bridging unrelated flex stubs across empty air:
    # a real Duct never has an entire long side wall (len >= max(12 pt, 1.45 * short_w)) with < 15% real picked ink!
    if out_objs and len(segs.seg):
        from shapely.geometry import LineString, Polygon

        pk_m_ph = picked[segs.owner]
        if pk_m_ph.any():
            pk_lines_ph = shapely.linestrings(segs.seg[pk_m_ph].reshape(-1, 2, 2))
            ph_tree = shapely.STRtree(pk_lines_ph)
            kept_ph = []
            for o in out_objs:
                if o.get("shape_name") == "Duct" and int(o.get("item", -1)) < 0:
                    verts = o.get("vertices") or []
                    if len(verts) >= 3:
                        pg = _as_poly(Polygon(np.asarray(verts, float)).buffer(0))
                        if pg.area >= 20.0:
                            ll_ph, ss_ph, _ = _mrr_axes(pg)
                            rf_ph = pg.area / max(ll_ph * ss_ph, 1e-9)
                            v_ph = np.asarray(shapely.simplify(pg, 0.5).exterior.coords)[:-1]
                            if len(v_ph) >= 3:
                                ev_ph = np.roll(v_ph, -1, 0) - v_ph
                                el_ph = np.hypot(ev_ph[:, 0], ev_ph[:, 1])
                                min_long = max(12.0, 1.45 * ss_ph)
                                n_phantom_edges = 0
                                for k_e in range(len(v_ph)):
                                    if el_ph[k_e] < min_long:
                                        continue
                                    eb_ph = LineString([v_ph[k_e], v_ph[(k_e + 1) % len(v_ph)]]).buffer(1.2, quad_segs=2)
                                    hs_ph = ph_tree.query(eb_ph, predicate="intersects")
                                    cov_ph = float(shapely.length(shapely.intersection(pk_lines_ph[hs_ph], eb_ph)).sum()) if len(hs_ph) else 0.0
                                    if cov_ph < 0.15 * float(el_ph[k_e]):
                                        n_phantom_edges += 1
                                # Clean rectangular (rf >= 0.90) open-ended page-border ducts can have 1 uncapped wide edge;
                                # phantom flex-stub roofs are slanted (rf < 0.90) or missing ink on 2+ long edges.
                                if n_phantom_edges >= 2 or (n_phantom_edges >= 1 and rf_ph < 0.90):
                                    continue
                kept_ph.append(o)
            out_objs = kept_ph
    # F240 (v5): Remove tiny low-confidence micro-sliver Reducer FPs (e.g. 1.9 x 3.7 pt CAD flange slivers, score < 0.50)
    if out_objs:
        from shapely.geometry import Polygon

        kept_r = []
        for o in out_objs:
            if o.get("shape_name") in ("Concentric Reducer", "Eccentric Reducer") and float(o.get("score", 1.0)) < 0.50:
                verts = o.get("vertices") or []
                if len(verts) >= 3:
                    pg = _as_poly(Polygon(np.asarray(verts, float)).buffer(0))
                    if pg.area > 0 and _mrr_axes(pg)[1] < 2.2:
                        continue
            kept_r.append(o)
        out_objs = kept_r
    if len(out_objs) >= 2:
        out_objs = _merge_mitered_square_elbows(out_objs)
    if out_objs:
        _fix_lateral_reducers_to_chan_re(out_objs)
        _tag_square_to_round(out_objs, segs, curved)
    if drop_isolated_fittings and len(out_objs) >= 1:
        # F241 (v6b, confirmed by user 2026-11-25): Physical MEP route connectivity ("duct ko bao giờ nằm 1 mình,
        # nó phải có fitting hoặc chân rẽ gắn vào, nếu nằm đơn lẻ thì hầu hết là noise").
        # Uses pad=3.5 pt to bridge real flange/damper gaps (2.4-3.6 pt on GT25) and NEVER drops valid (Duct + Chân rẽ) pairs.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from shapely.geometry import Polygon

        ps = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
              for o in out_objs]
        p_arr = np.asarray(ps, dtype=object)
        tr = shapely.STRtree(p_arr)
        ti, tj = tr.query(shapely.buffer(p_arr, 3.5, quad_segs=4), predicate="intersects")
        mk = ti != tj
        ti, tj = ti[mk], tj[mk]
        n_o = len(out_objs)
        has_nb = np.zeros(n_o, dtype=bool)
        if len(ti):
            has_nb[ti] = True
        _, lab = connected_components(coo_matrix((np.ones(len(ti)), (ti, tj)), shape=(n_o, n_o)), directed=False)
        n_cc = int(lab.max()) + 1
        cc_cnt = np.bincount(lab, minlength=n_cc)
        cc_has_duct = np.zeros(n_cc, dtype=bool)
        cc_has_fit = np.zeros(n_cc, dtype=bool)
        cc_has_big_curve = np.zeros(n_cc, dtype=bool)
        cc_max_asp = np.zeros(n_cc, dtype=np.float64)
        o_axes = [_mrr_axes(p) if p.area > 0 else (0.0, 0.0, np.array([1.0, 0.0])) for p in ps]
        o_bounds = np.array([p.bounds if p.area > 0 else (0.0, 0.0, 0.0, 0.0) for p in ps], dtype=np.float64)
        for k, o in enumerate(out_objs):
            c = int(lab[k])
            ls_k, ss_k, _ = o_axes[k]
            asp_k = ls_k / max(ss_k, 1e-6)
            nm_o = o.get("shape_name")
            if nm_o == "Duct":
                cc_has_duct[c] = True
                if asp_k > cc_max_asp[c]:
                    cc_max_asp[c] = asp_k
            else:
                cc_has_fit[c] = True
                if nm_o in ("Elbow", "Tee", "Cross") and ps[k].area >= 120.0 and float(o.get("score", 0.0)) >= 0.90:
                    cc_has_big_curve[c] = True
        cc_span = np.zeros(n_cc, dtype=np.float64)
        for c in range(n_cc):
            cm = lab == c
            cc_span[c] = float(max(o_bounds[cm, 2].max() - o_bounds[cm, 0].min(), o_bounds[cm, 3].max() - o_bounds[cm, 1].min()))
        # F245 (v7) / F249 (v9) / F258 (v13): Scale-adaptive standalone thresholds on zoomed-out small-scale pages
        # (identically 2.8 / 18.0 / 60.0 on all normal pages with median duct width >= 5.0 pt; preserves real ducts on
        # zoomed-out drawings like med_w = 2.3 pt where absolute 2.8 pt previously dropped real runs).
        duct_ws = [o_axes[k][1] for k, o in enumerate(out_objs) if o.get("shape_name") == "Duct" and o_axes[k][1] > 0.0]
        if len(duct_ws) >= 10:
            med_dw = float(np.median(duct_ws))
            min_iso_w = min(2.8, max(1.4, 0.75 * med_dw))
            min_iso_l = min(18.0, max(8.0, 4.5 * med_dw))
            min_cc_span = min(60.0, max(25.0, 12.0 * med_dw))
        else:
            min_iso_w, min_iso_l, min_cc_span = 2.8, 18.0, 60.0
        stroke_cc_ok = np.zeros(n_o, dtype=bool)
        suspects = [
            k for k, o in enumerate(out_objs)
            if (not has_nb[k] and (
                o.get("shape_name") != "Duct"
                or o_axes[k][1] < min_iso_w
                or not (
                    (o_axes[k][0] >= min_iso_l and o_axes[k][0] / max(o_axes[k][1], 1e-6) >= 2.2)
                    or (ps[k].area >= 300.0 and o_axes[k][0] / max(o_axes[k][1], 1e-6) >= 1.8 and float(o.get("score", 0.0)) >= 0.85)
                )
            ))
            or (has_nb[k] and not cc_has_duct[int(lab[k])] and cc_cnt[int(lab[k])] <= 2)
            or (has_nb[k] and not cc_has_fit[int(lab[k])] and cc_span[int(lab[k])] < min_cc_span and cc_max_asp[int(lab[k])] < 2.5)
        ]
        if suspects:
            spans = _picked_cc_spans(segs, picked, pad=2.5)
            m_big = picked[segs.owner] & (spans[segs.owner] >= 50.0)
            if m_big.any():
                big_lines = shapely.linestrings(segs.seg[m_big].reshape(-1, 2, 2))
                bt = shapely.STRtree(big_lines)
                for k in suspects:
                    pk_poly = ps[k]
                    if pk_poly.area <= 0:
                        continue
                    outer_b = pk_poly.buffer(3.5, quad_segs=4)
                    inner_b = pk_poly.buffer(1.0, quad_segs=4)
                    hits = bt.query(outer_b, predicate="intersects")
                    if len(hits):
                        ext_len = float(shapely.length(shapely.difference(shapely.intersection(big_lines[hits], outer_b), inner_b)).sum())
                        if ext_len >= 6.0:
                            stroke_cc_ok[k] = True
        kept_conn = []
        for k, o in enumerate(out_objs):
            nm_k = str(o.get("shape_name") or "")
            ls_k, ss_k, _ = o_axes[k]
            asp_k = ls_k / max(ss_k, 1e-6)
            c = int(lab[k])
            if not stroke_cc_ok[k]:
                if not has_nb[k]:
                    # F257 (v12): Standalone square-to-round plenum take-off (inscribed V/circle symbol, sc >= 0.92)
                    # attaches to unpicked flex/round duct rather than rectangular duct (11/11 TP, 0 FP across GT25/Val13/OOD).
                    if nm_k == "Chân rẽ vuông tròn" and float(o.get("score", 0.0)) >= 0.92:
                        kept_conn.append(o)
                        continue
                    # Standalone fitting/Chân rẽ is always dropped; standalone Duct must have width >= min_iso_w
                    # and be an elongated run (>= min_iso_l, asp >= 2.2), large high-conf trunk (>= 300 pt², asp >= 1.8, sc >= 0.85),
                    # or very clean high-conf elongated branch (asp >= 1.35, area >= 12, sc >= 0.90, hull >= 0.92, _ai < 1.0).
                    if nm_k != "Duct" or ss_k < min_iso_w:
                        continue
                    ok_iso_d = (
                        (ls_k >= min_iso_l and asp_k >= 2.2)
                        or (ps[k].area >= 300.0 and asp_k >= 1.8 and float(o.get("score", 0.0)) >= 0.85)
                        or (ps[k].area >= 300.0 and asp_k >= 1.5 and float(o.get("score", 0.0)) >= 0.90)
                        or (
                            float(o.get("score", 0.0)) >= 0.90
                            and ps[k].area >= 12.0
                            and asp_k >= 1.35
                            and ps[k].area / max(float(ps[k].convex_hull.area), 1e-9) >= 0.92
                            and float(o.get("_ai", 0.0)) < 1.0
                        )
                    )
                    if not ok_iso_d:
                        continue
                elif (not cc_has_duct[c]) and cc_cnt[c] <= 2 and not cc_has_big_curve[c]:
                    # 2 touching FCU collars with 0 Ducts (never drops large high-confidence Elbow/Tee components!)
                    continue
                elif (not cc_has_fit[c]) and cc_span[c] < min_cc_span and cc_max_asp[c] < 2.5:
                    # Small detached stubby Duct-only cluster with ZERO fittings/Chân rẽ (e.g. touching office desk boxes)
                    continue
            kept_conn.append(o)
        out_objs = kept_conn
    if len(out_objs) >= 2:
        out_objs = _drop_curved_elbow_voids(out_objs, segs, picked, curved)
    # F258 (v13): Drop terminal ink-packed VAV/equipment boxes (Duct, face, final nb <= 1, area < 50, asp < 1.45,
    # score < 0.75, all_ink_in_ratio >= 1.50) AFTER overlap/connectivity resolution (verified 26 FP killed vs 0 TP lost
    # on GT5-Val LIVE, 0 TP lost on VW8-Val LIVE, and 0 TP lost across ALL-GT25 5,177 polygons).
    if out_objs:
        from shapely.geometry import Polygon

        vav_cands = [
            k for k, o in enumerate(out_objs)
            if o.get("shape_name") == "Duct" and o.get("refined") == "face"
            and float(o.get("score", 1.0)) < 0.75 and float(o.get("_ai", 0.0)) >= 1.50
        ]
        if vav_cands:
            ps_v = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
                    for o in out_objs]
            parr_v = np.asarray(ps_v, dtype=object)
            tr_v = shapely.STRtree(parr_v)
            drop_vav: set[int] = set()
            for k in vav_cands:
                pg_v = ps_v[k]
                if pg_v.area <= 0.0 or pg_v.area >= 50.0:
                    continue
                ls_v, ss_v, _ = _mrr_axes(pg_v)
                if ls_v / max(ss_v, 1e-6) >= 1.45:
                    continue
                hits_v = tr_v.query(pg_v.buffer(1.5, quad_segs=4), predicate="intersects")
                nb_v = sum(1 for j in hits_v if int(j) != k)
                if nb_v <= 1:
                    drop_vav.add(k)
            if drop_vav:
                out_objs = [o for k, o in enumerate(out_objs) if k not in drop_vav]
        for o in out_objs:
            o.pop("_ai", None)
    cached_assign = None
    if out_objs and attrs is not None:
        n_before_g = len(out_objs)
        out_objs, g_cls, g_inst = _apply_cad_noise_guardrails(
            out_objs, segs, prob, L, attrs, group_objects, thr, return_assign=True
        )
        if len(out_objs) == n_before_g:
            cached_assign = (g_cls, g_inst)
    if len(out_objs) >= 5:
        n_before_p = len(out_objs)
        out_objs = _drop_giant_room_boxes(out_objs)
        if len(out_objs) != n_before_p:
            cached_assign = None
    if timing_out is not None:
        timing_out.append({"stage": "Logic hậu kỳ (gộp mảnh/NMS/lọc nhiễu)", "kind": "logic", "ms": round((_t.perf_counter() - t_post_rules) * 1000.0, 2), "detail": f"{len(out_objs)} object"})
    if not out_objs:
        return [], np.zeros(n, dtype=np.int8), np.full(n, -1, dtype=np.int32)
    t_fin = _t.perf_counter() if timing_out is not None else 0.0
    if cached_assign is not None:
        cls_out, inst_out = cached_assign
    else:
        cls_out, inst_out, _ = assign_objects(segs, out_objs, picked, by_edge=True)
    n_mg = 0
    if include_mieng_gio:
        dampers = detect_inner_mieng_gio(out_objs, segs, attrs=attrs, size_labels=size_labels)
        if dampers:
            n_mg = len(dampers)
            out_objs.extend(dampers)
    if timing_out is not None:
        timing_out.append({"stage": "Gán nét gốc & dò Miệng gió", "kind": "logic", "ms": round((_t.perf_counter() - t_fin) * 1000.0, 2), "detail": f"{n_mg} miệng gió"})
    return out_objs, cls_out.astype(np.int8), inst_out.astype(np.int32)


def _drop_giant_room_boxes(objects: list[dict]) -> list[dict]:
    """F249 (v9): Scale-invariant giant room / smoke-plenum-box filter (0 PDF layers).

    Drops an oversized boxy rectangle (``short >= 55 pt``, ``aspect < 2.2``) that is vastly wider than the page's
    normal duct scale (``short >= max(2.5 * page_p90_short, 55.0)`` or ``short >= 110.0``) AND is not connected
    to any comparable-width duct (``max_nb_short < 0.45 * short`` within 2.5 pt). Prevents tree-classifier constant
    extrapolation from calling giant mechanical rooms / smoke plenum boxes (e.g. 198 x 142 pt) a ``Duct`` while
    preserving zoomed detail ducts (``aspect >= 2.2``) and genuine wide trunk runs with matching-width neighbours."""
    import shapely
    from shapely.geometry import Polygon

    if len(objects) < 5:
        return objects
    ps = [
        _as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
        for o in objects
    ]
    axes = [_mrr_axes(p) if p.area > 0 else (0.0, 0.0, None) for p in ps]
    shorts = np.array([a[1] for a in axes], dtype=np.float64)
    longs = np.array([a[0] for a in axes], dtype=np.float64)
    asps = longs / np.maximum(shorts, 1e-6)
    valid_s = shorts[shorts > 0]
    if len(valid_s) < 5:
        return objects
    p90_s = float(np.percentile(valid_s, 90))
    tr = shapely.STRtree(np.asarray(ps, dtype=object))
    drop: set[int] = set()
    for i in range(len(objects)):
        ss, asp = float(shorts[i]), float(asps[i])
        if ss < 55.0 or asp >= 2.2:
            continue
        if not (ss >= max(2.5 * p90_s, 55.0) or ss >= 110.0):
            continue
        hits = tr.query(ps[i].buffer(2.5, quad_segs=4), predicate="intersects")
        max_nb_s = max((float(shorts[int(j)]) for j in hits if int(j) != i), default=0.0)
        if max_nb_s < 0.45 * ss:
            drop.add(i)
    return [o for i, o in enumerate(objects) if i not in drop] if drop else objects


def _merge_mitered_square_elbows(objects: list[dict]) -> list[dict]:
    """F241 (v6b): Recover mitered / turning-vane ``Elbow vuông`` split along their 45° diagonal into two symmetric
    3- or 4-corner halves (commonly misclassified as a pair of ``Eccentric Reducer`` halves on C3-CH01 / Y1_10-20).
    Merges a touching pair of equal-area halves sharing a long diagonal seam whose union forms a crisp square
    (``aspect <= 1.25``, ``rect_fill >= 0.88``, ``_corners in (4, 5)``) connected to ``>= 2`` other objects."""
    import shapely
    from shapely.geometry import Polygon

    n = len(objects)
    if n < 3:
        return objects
    ps = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
          for o in objects]
    p_arr = np.asarray(ps, dtype=object)
    areas = shapely.area(p_arr)
    el_ok = np.array([
        (o.get("shape_name") in ("Eccentric Reducer", "Concentric Reducer", "Chân rẽ", "Duct"))
        and (90.0 <= float(areas[i]) <= 2500.0)
        and (_corners(ps[i]) in (3, 4))
        for i, o in enumerate(objects)
    ], dtype=bool)
    if int(el_ok.sum()) < 2:
        return objects

    tr = shapely.STRtree(p_arr)
    ti, tj = tr.query(shapely.buffer(p_arr, 1.5, quad_segs=4), predicate="intersects")
    mk = ti != tj
    ti, tj = ti[mk], tj[mk]
    nb_map: list[set[int]] = [set() for _ in range(n)]
    for a, b in zip(ti.tolist(), tj.tolist()):
        nb_map[a].add(b)

    # Candidate touching pairs among eligible halves
    cand_pairs = []
    for a in np.flatnonzero(el_ok).tolist():
        for b in nb_map[a]:
            if b <= a or not el_ok[b]:
                continue
            ra = float(areas[a]) / max(float(areas[b]), 1e-6)
            if not (0.72 <= ra <= 1.38):
                continue
            # Require at least one half to look tapered/triangular (avoid merging two rectangular ducts side-by-side)
            if objects[a].get("shape_name") == "Duct" and objects[b].get("shape_name") == "Duct":
                if _corners(ps[a]) == 4 and _corners(ps[b]) == 4:
                    continue
            inter = ps[a].buffer(0.15).intersection(ps[b].buffer(0.15))
            ia = ps[a].intersection(ps[b]).area
            if ia >= 0.15 * min(float(areas[a]), float(areas[b])):
                continue
            # Shared diagonal seam length
            seam_g = ps[a].boundary.intersection(ps[b].buffer(0.35))
            seam = float(seam_g.length)
            if seam < 0.22 * min(float(ps[a].length), float(ps[b].length)):
                continue
            seam_dir = _shared_dir(seam_g)
            # Must connect to >= 2 external objects (duct corner!)
            ext_nbs = (nb_map[a] | nb_map[b]) - {a, b}
            if len(ext_nbs) < 2:
                continue
            u = shapely.union_all([ps[a].buffer(0.15, join_style="mitre"), ps[b].buffer(0.15, join_style="mitre")]).buffer(-0.15, join_style="mitre")
            if u.geom_type != "Polygon" or not (190.0 <= float(u.area) <= 5000.0):
                continue
            if _corners(u) not in (4, 5, 6):
                continue
            mrr_a = max(float(u.minimum_rotated_rectangle.area), 1e-9)
            rfill = float(u.area) / mrr_a
            ls_u, ss_u, ax_u = _mrr_axes(u)
            if seam_dir is not None and not (0.42 <= abs(float(seam_dir @ ax_u)) <= 0.91):
                continue
            if rfill >= 0.88 and ls_u / max(ss_u, 1e-6) <= 1.25:
                cand_pairs.append((rfill, a, b, u))

    if not cand_pairs:
        return objects
    cand_pairs.sort(key=lambda t: -t[0])
    used: set[int] = set()
    merged: list[dict] = []
    for _, a, b, u in cand_pairs:
        if a in used or b in used:
            continue
        used.add(a)
        used.add(b)
        g = _as_poly(shapely.simplify(u, 0.3))
        if g.is_empty:
            continue
        sc = max(float(objects[a].get("score", 0.0)), float(objects[b].get("score", 0.0)), RULE_SCORE)
        merged.append({
            "shape_name": "Elbow vuông",
            "vertices": np.asarray(g.exterior.coords)[:-1].round(3).tolist(),
            "score": round(sc, 3),
            "refined": "mitered_ev",
        })
    if not merged:
        return objects
    return [o for i, o in enumerate(objects) if i not in used] + merged


def _picked_cc_spans(segs, picked: np.ndarray, pad: float = 2.0) -> np.ndarray:
    """Fast per-shape bbox span of the picked connected component (via bbox dwithin pad)."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(picked)
    spans = np.zeros(n, dtype=np.float64)
    pk = np.flatnonzero(picked)
    if not len(pk):
        return spans
    off = segs.shape_offsets
    seg = segs.seg
    boxes = []
    valid_pk = []
    for s in pk.tolist():
        a, b = int(off[s]), int(off[s + 1])
        if a >= b:
            continue
        sub = seg[a:b]
        boxes.append((
            float(min(sub[:, 0].min(), sub[:, 2].min())),
            float(min(sub[:, 1].min(), sub[:, 3].min())),
            float(max(sub[:, 0].max(), sub[:, 2].max())),
            float(max(sub[:, 1].max(), sub[:, 3].max())),
        ))
        valid_pk.append(s)
    if not boxes:
        return spans
    b_arr = np.asarray(boxes, dtype=np.float64)
    geoms = shapely.box(b_arr[:, 0] - pad, b_arr[:, 1] - pad, b_arr[:, 2] + pad, b_arr[:, 3] + pad)
    ii, jj = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    m = ii < jj
    ii, jj = ii[m], jj[m]
    m_n = len(valid_pk)
    _, lab = connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(m_n, m_n)), directed=False)
    for c_id in range(int(lab.max()) + 1):
        cm = lab == c_id
        sp = float(max(b_arr[cm, 2].max() - b_arr[cm, 0].min(), b_arr[cm, 3].max() - b_arr[cm, 1].min()))
        for idx_l in np.flatnonzero(cm).tolist():
            spans[valid_pk[idx_l]] = sp
    return spans


def _apply_cad_noise_guardrails(
    objects: list[dict],
    segs,
    prob: np.ndarray,
    length: np.ndarray,
    attrs: dict,
    group_objects: dict | None,
    thr: float,
    *,
    return_assign: bool = False,
):
    """F241 (v6): Layer-free CAD OOD noise guardrails using stroke widths & unpicked airflow-arrow geometry:
      1. Page-level dominant trunk-width gate: when >= 75% of high-confidence (p >= 0.95) large-CC (>= 120 pt)
         duct length shares a dominant stroke width w_dom >= 0.35 pt (e.g. 0.48 pt on VNG-2 [12]), suppress
         strictly thinner (0.01 < w <= 0.65 * w_dom, e.g. 0.24 pt furniture) non-trunk clusters (cc_span < 150 pt)
         that lack real duct fittings (no Elbow/Reducer/Tee in their object component) or have p_none >= 0.10.
      2. Sidewall grille collar filter: drop small side-attached Chân rẽ (area < 20, ss < 2.2, nb <= 1) sitting
         within 6 pt of BOTH an unpicked 5-segment zigzag airflow arrow AND an unpicked filled triangle arrowhead
         (removes 66-76% of JRP-MVAC-EAG sidewall grilles on 0875 with 0 loss across GT25 & VW8).
    """
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from shapely.geometry import Polygon

    from .objects import assign_objects

    if not objects:
        return (objects, None, None) if return_assign else objects
    picked = prob >= thr
    ocls, oinst, _ = assign_objects(segs, objects, picked, by_edge=True)
    ps = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
          for o in objects]
    p_arr = np.asarray(ps, dtype=object)
    n_o = len(objects)
    nb = np.zeros(n_o, dtype=np.int64)
    ti, tj = (shapely.STRtree(p_arr).query(shapely.buffer(p_arr, 1.8, quad_segs=4), predicate="intersects")
              if n_o >= 2 else (np.zeros(0, np.int64), np.zeros(0, np.int64)))
    mk = ti != tj
    ti, tj = ti[mk], tj[mk]
    if len(ti):
        nb = np.bincount(ti, minlength=n_o)
    _, obj_lab = connected_components(coo_matrix((np.ones(len(ti)), (ti, tj)), shape=(n_o, n_o)), directed=False)
    cc_has_fitting = np.zeros(int(obj_lab.max()) + 1, dtype=bool)
    for k, o in enumerate(objects):
        if o.get("shape_name") in ("Elbow", "Elbow vuông", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn", "Tee"):
            cc_has_fitting[int(obj_lab[k])] = True

    # Group assigned shapes by object id ONCE in O(N_fg log N_fg) instead of 2 x O(n_o * N_shapes) scans!
    valid_oi = np.flatnonzero(oinst >= 0)
    oi_order = valid_oi[np.argsort(oinst[valid_oi], kind="quicksort")] if len(valid_oi) else np.zeros(0, dtype=np.int64)
    oi_vals = oinst[oi_order] if len(oi_order) else np.zeros(0, dtype=np.int64)
    oi_ranges: dict[int, tuple[int, int]] = {}
    if len(oi_vals):
        oi_chg = np.flatnonzero(oi_vals[1:] != oi_vals[:-1]) + 1
        oi_st = np.r_[0, oi_chg]
        oi_en = np.r_[oi_chg, len(oi_vals)]
        for obj_i, a_i, b_i in zip(oi_vals[oi_st].tolist(), oi_st.tolist(), oi_en.tolist()):
            oi_ranges[obj_i] = (a_i, b_i)

    p_none = np.full(n_o, -1.0, dtype=np.float64)
    if group_objects is not None:
        ginst = np.asarray(group_objects["instance_id"], dtype=np.int64)
        c2p = {int(c): pr for c, pr in zip(group_objects["cluster_ids"].tolist(), group_objects["cluster_probs"])}
        for i, (a_i, b_i) in oi_ranges.items():
            idx_i = oi_order[a_i:b_i]
            gi_i = ginst[idx_i]
            ok_g = gi_i >= 0
            if ok_g.any():
                uc, inv = np.unique(gi_i[ok_g], return_inverse=True)
                dc = int(uc[int(np.argmax(np.bincount(inv, weights=length[idx_i[ok_g]])))])
                if dc in c2p:
                    p_none[i] = float(c2p[dc][0])

    drop: set[int] = set()

    # 1. Page-level dominant stroke-width outlier gate (v6c / F243: same-width thin-object CCs so an overhead
    #    0.48pt duct crossing over 0.24pt furniture NEVER lends its 1200pt span or Elbow to the furniture below;
    #    protects 0.00pt hairlines, real thin branch routes with Elbow/Tee or asp>=2.8, and thin collars on thick trunks)
    width_raw = attrs.get("width")
    if width_raw is not None:
        w = np.asarray(width_raw, dtype=np.float64)
        cc_spans = _picked_cc_spans(segs, picked, pad=2.0)
        hi_big = (prob >= 0.95) & (cc_spans >= 120.0) & (w > 0.01)
        if hi_big.any() and float(length[hi_big].sum()) >= 500.0:
            wb = np.round(w[hi_big] / 0.04) * 0.04
            uw, inv = np.unique(wb, return_inverse=True)
            wl = np.bincount(inv, weights=length[hi_big])
            best_k = int(np.argmax(wl))
            w_dom = float(uw[best_k])
            dom_sh = float(wl[best_k] / max(wl.sum(), 1e-9))
            if w_dom >= 0.35 and dom_sh >= 0.75:
                obj_w = np.full(n_o, -1.0, dtype=np.float64)
                for i, (a_i, b_i) in oi_ranges.items():
                    obj_w[i] = float(np.median(w[oi_order[a_i:b_i]]))
                is_thin = (obj_w > 0.01) & (obj_w <= 0.65 * w_dom)
                if is_thin.any():
                    thin_idx = np.flatnonzero(is_thin)
                    p_thin = np.asarray([ps[i] for i in thin_idx], dtype=object)
                    m_t = len(thin_idx)
                    if m_t >= 2:
                        tti, ttj = shapely.STRtree(p_thin).query(shapely.buffer(p_thin, 2.0, quad_segs=4), predicate="intersects")
                        tmk = tti != ttj
                        tti, ttj = tti[tmk], ttj[tmk]
                        _, tlab = connected_components(coo_matrix((np.ones(len(tti)), (tti, ttj)), shape=(m_t, m_t)), directed=False)
                    else:
                        tlab = np.zeros(m_t, dtype=np.int64)
                    n_tcc = int(tlab.max()) + 1
                    tcc_cnt = np.bincount(tlab, minlength=n_tcc)
                    tcc_has_elbow = np.zeros(n_tcc, dtype=bool)
                    tcc_max_asp = np.zeros(n_tcc, dtype=np.float64)
                    for loc_k, gi in enumerate(thin_idx.tolist()):
                        c_id = int(tlab[loc_k])
                        if objects[gi].get("shape_name") in ("Elbow", "Elbow vuông", "Tee", "Concentric Reducer", "Eccentric Reducer", "Reducer vuông tròn"):
                            tcc_has_elbow[c_id] = True
                        if ps[gi].area > 0:
                            ls_g, ss_g, _ = _mrr_axes(ps[gi])
                            asp_g = ls_g / max(ss_g, 1e-6)
                            if asp_g > tcc_max_asp[c_id]:
                                tcc_max_asp[c_id] = asp_g
                    thick_idx = np.flatnonzero(obj_w > 0.65 * w_dom)
                    thick_tree = shapely.STRtree(np.asarray([ps[i] for i in thick_idx], dtype=object)) if len(thick_idx) else None
                    for loc_k, gi in enumerate(thin_idx.tolist()):
                        if objects[gi].get("shape_name") not in ("Duct", "Chân rẽ", "Chân rẽ vuông tròn", "Concentric Reducer", "Eccentric Reducer"):
                            continue
                        c_id = int(tlab[loc_k])
                        if tcc_has_elbow[c_id] or tcc_max_asp[c_id] >= 2.8:
                            continue
                        if tcc_cnt[c_id] <= 2 and thick_tree is not None and ps[gi].area > 0:
                            if len(thick_tree.query(ps[gi].buffer(2.0), predicate="intersects")):
                                continue
                        drop.add(gi)

    if not drop:
        return (objects, ocls, oinst) if return_assign else objects
    kept = [o for i, o in enumerate(objects) if i not in drop]
    return (kept, None, None) if return_assign else kept


def _fix_lateral_reducers_to_chan_re(objects: list[dict]) -> None:
    """Reclassify any trapezoidal Reducer sitting laterally on the side wall of a disjoint Duct to ``Chân rẽ``.

    Verified across all 201 HVAC GT pages (29,752 objects): matches 94.3% of real GT ``Chân rẽ`` while touching
    only 0.34% of GT Reducers. Catches lateral trapezoids regardless of whether they came from ``face``, ``taper``,
    ``bayes``, ``cid_rescue``, or ``merged_cid`` — while 100% preserving terminal Reducers sitting flush on a Duct
    end flange (e.g. AHU/FCU/silencer transitions) and Reducers crossing over another Duct at a different elevation.
    """
    import shapely
    from shapely.geometry import LineString, Polygon

    if len(objects) < 2:
        return
    red_idx = [
        i for i, o in enumerate(objects)
        if o.get("shape_name") in ("Concentric Reducer", "Eccentric Reducer") and len(o.get("vertices") or []) >= 3
    ]
    if not red_idx:
        return
    ps = [
        _as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
        for o in objects
    ]
    nms = [str(o.get("shape_name") or "") for o in objects]
    arr = np.asarray(ps, dtype=object)
    tr = shapely.STRtree(arr)

    def _trapezoid_verts(pg) -> np.ndarray | None:
        v = np.asarray(shapely.simplify(pg, 0.5).exterior.coords)[:-1]
        if len(v) == 4:
            return v
        if len(v) == 5:
            # Collapse a near-collinear vertex on a split base (e.g. flex-duct touchpoint on narrow base)
            ev = np.roll(v, -1, 0) - v
            el = np.hypot(ev[:, 0], ev[:, 1])
            if np.any(el < 1e-6):
                return None
            u = ev / el[:, None]
            dots = np.sum(np.roll(u, 1, 0) * u, axis=1)
            k_col = int(np.argmax(dots))
            if dots[k_col] >= 0.985:  # <= ~10 deg bend
                return np.delete(v, k_col, axis=0)
        return None

    simp_cache: dict[int, np.ndarray] = {}
    for i in red_idx:
        pg = ps[i]
        if pg.area <= 0.0:
            continue
        v = _trapezoid_verts(pg)
        if v is None or len(v) != 4:
            continue
        ev = np.roll(v, -1, 0) - v
        el = np.hypot(ev[:, 0], ev[:, 1])
        ang = np.degrees(np.arctan2(ev[:, 1], ev[:, 0]))

        def _eg(a: int, b: int) -> float:
            d = abs((ang[a] - ang[b]) % 180.0)
            return min(d, 180.0 - d)

        g02, g13 = _eg(0, 2), _eg(1, 3)
        if min(g02, g13) > 12.0:
            continue
        par = (0, 2) if g02 <= g13 else (1, 3)
        wk = par[0] if el[par[0]] >= el[par[1]] else par[1]
        wl = float(el[wk])
        if wl < 1.0:
            continue
        wa, wb = v[wk], v[(wk + 1) % 4]
        wu = ev[wk] / wl
        w_buf = LineString([wa, wb]).buffer(0.8, quad_segs=2)

        has_side_wall_duct = False
        has_flush_wide = False
        for j in tr.query(w_buf, predicate="intersects"):
            j = int(j)
            if j == i or nms[j] == "Miệng gió" or ps[j].area <= 0.0:
                continue
            if pg.intersection(ps[j]).area >= 0.15 * min(pg.area, ps[j].area):
                continue
            if float(ps[j].exterior.intersection(w_buf).length) < 0.45 * wl:
                continue
            vj = simp_cache.get(j)
            if vj is None:
                vj = simp_cache[j] = np.asarray(shapely.simplify(ps[j], 0.5).exterior.coords)[:-1]
            best_nb_el = 0.0
            for k in range(len(vj)):
                pa, pb = vj[k], vj[(k + 1) % len(vj)]
                dv = pb - pa
                dl = float(np.hypot(dv[0], dv[1]))
                if dl < 1e-6 or abs(float((dv / dl) @ wu)) < 0.85:
                    continue
                d0 = abs(-wu[1] * (pa[0] - wa[0]) + wu[0] * (pa[1] - wa[1]))
                d1 = abs(-wu[1] * (pb[0] - wa[0]) + wu[0] * (pb[1] - wa[1]))
                if min(d0, d1) > 1.0:
                    continue
                t0 = float((pa - wa) @ wu)
                t1 = float((pb - wa) @ wu)
                if min(wl, max(t0, t1)) - max(0.0, min(t0, t1)) > 0.35 * wl:
                    if dl > best_nb_el:
                        best_nb_el = dl
            if best_nb_el > 0.0:
                if best_nb_el <= 1.38 * wl:
                    has_flush_wide = True
                elif best_nb_el >= 1.48 * wl and nms[j] == "Duct":
                    has_side_wall_duct = True
        if has_side_wall_duct and not has_flush_wide:
            objects[i]["shape_name"] = "Chân rẽ"


def _tag_square_to_round(
    objects: list[dict],
    segs,
    curved: np.ndarray,
    *,
    pre_polys: list | None = None,
    seg_cache: dict | None = None,
    changed_out: list[tuple[int, str, str]] | None = None,
) -> None:
    """F240 (v5) / F245 (v7): Identify square-to-round transitions (``Chân rẽ vuông tròn`` & ``Reducer vuông tròn``)
    from strictly-contained interior CAD transition creases — specifically wide-base-anchored inscribed V-triangles
    (triangle sharing a base with the trapezoid, confirmed on 258/258 GT objects), X diagonals, or interior circle arcs
    across ALL page strokes, covering ``Chân rẽ``, ``Concentric Reducer``, and ``Eccentric Reducer``.
    """
    import shapely
    from shapely.geometry import LineString, Point, Polygon

    cand_idx = [
        i for i, o in enumerate(objects)
        if o.get("shape_name") in ("Chân rẽ", "Concentric Reducer", "Eccentric Reducer") and len(o.get("vertices") or []) >= 3
    ]
    if not cand_idx or not len(segs.seg):
        return
    use_pre = pre_polys is not None and len(pre_polys) == len(objects)
    raw_oi: list[int] = []
    raw_g: list = []
    for oi in cand_idx:
        if use_pre and pre_polys[oi] is not None:
            g = pre_polys[oi]
            if g.geom_type != "Polygon" or g.is_empty or g.area <= 2.5:
                continue
        else:
            g = _as_poly(Polygon(np.asarray(objects[oi]["vertices"], float)).buffer(0))
            if g.geom_type != "Polygon" or g.is_empty or g.area <= 2.5:
                continue
        raw_oi.append(oi)
        raw_g.append(g)
    if not raw_g:
        return
    raw_arr = np.asarray(raw_g, dtype=object)
    sverts = _bulk_ring_coords(shapely.simplify(raw_arr, 0.5))
    cand_polys: list[tuple[int, object, np.ndarray]] = []
    for oi, g, v in zip(raw_oi, raw_g, sverts):
        if len(v) == 4:
            cand_polys.append((oi, g, v))
    if not cand_polys:
        return

    if seg_cache is not None and "tree" in seg_cache and "seg" in seg_cache and "curved" in seg_cache:
        seg = seg_cache["seg"]
        seg_lens = seg_cache["lens"]
        seg_cur = seg_cache["curved"]
        lines = seg_cache["lines"]
        tree = seg_cache["tree"]
        if not len(seg):
            return
    else:
        all_seg = segs.seg
        fb = shapely.bounds(np.asarray([g for _, g, _ in cand_polys], dtype=object))
        gx0 = float(fb[:, 0].min()) - 2.0
        gy0 = float(fb[:, 1].min()) - 2.0
        gx1 = float(fb[:, 2].max()) + 2.0
        gy1 = float(fb[:, 3].max()) + 2.0
        sx0 = np.minimum(all_seg[:, 0], all_seg[:, 2])
        sx1 = np.maximum(all_seg[:, 0], all_seg[:, 2])
        sy0 = np.minimum(all_seg[:, 1], all_seg[:, 3])
        sy1 = np.maximum(all_seg[:, 1], all_seg[:, 3])
        near_f = (sx1 >= gx0) & (sx0 <= gx1) & (sy1 >= gy0) & (sy0 <= gy1)
        if not near_f.any():
            return
        cell = 8.0
        nx = min(max(int((gx1 - gx0) / cell) + 2, 1), 4096)
        ny = min(max(int((gy1 - gy0) / cell) + 2, 1), 4096)
        inv_cx = nx / max(gx1 - gx0, 1.0)
        inv_cy = ny / max(gy1 - gy0, 1.0)
        occ = np.zeros((ny, nx), dtype=bool)
        fx0_c = np.clip(((fb[:, 0] - 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
        fx1_c = np.clip(((fb[:, 2] + 2.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
        fy0_c = np.clip(((fb[:, 1] - 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
        fy1_c = np.clip(((fb[:, 3] + 2.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
        for k_f in range(len(cand_polys)):
            occ[fy0_c[k_f]:fy1_c[k_f] + 1, fx0_c[k_f]:fx1_c[k_f] + 1] = True
        cand_all = np.flatnonzero(near_f)
        cx_a = np.clip(((sx0[cand_all] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
        cx_b = np.clip(((sx1[cand_all] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
        cy_a = np.clip(((sy0[cand_all] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
        cy_b = np.clip(((sy1[cand_all] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
        hit_grid = (
            occ[cy_a, cx_a] | occ[cy_b, cx_b] | occ[cy_a, cx_b] | occ[cy_b, cx_a]
            | ((cx_b - cx_a) > 1) | ((cy_b - cy_a) > 1)
        )
        sub_idx = cand_all[hit_grid]
        if not len(sub_idx):
            return
        seg = all_seg[sub_idx]
        seg_lens = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
        seg_cur = np.asarray(curved, dtype=bool)[segs.owner[sub_idx]]
        lines = shapely.linestrings(seg.reshape(-1, 2, 2))
        tree = shapely.STRtree(lines)

    c_arr = np.asarray([g for _, g, _ in cand_polys], dtype=object)
    in_bufs = shapely.buffer(c_arr, -0.35, quad_segs=4)
    out_bufs = shapely.buffer(c_arr, 0.6, quad_segs=4)
    non_emp = ~shapely.is_empty(in_bufs)
    if not non_emp.any():
        return
    ne_idx = np.flatnonzero(non_emp)
    in_ne = in_bufs[ne_idx]
    out_ne = out_bufs[ne_idx]
    ci_q, hi_q = tree.query(in_ne, predicate="intersects")
    if not len(ci_q):
        return
    ok_len = seg_lens[hi_q] >= 1.0
    if not ok_len.any():
        return
    ci_q, hi_q = ci_q[ok_len], hi_q[ok_len]
    out_lens = _covered_line_inter_len(lines, seg_lens, out_ne, hi_q, ci_q, seg_xy=seg)
    ok_out = out_lens >= 0.90 * seg_lens[hi_q]
    if not ok_out.any():
        return
    ci_q, hi_q = ci_q[ok_out], hi_q[ok_out]
    in_lens = _covered_line_inter_len(lines, seg_lens, in_ne, hi_q, ci_q, seg_xy=seg)
    ok_in = in_lens >= 0.45 * seg_lens[hi_q]
    if not ok_in.any():
        return
    ci_q, hi_q = ci_q[ok_in], hi_q[ok_in]

    ord_q = np.argsort(ci_q, kind="quicksort")
    ci_s, hi_s = ci_q[ord_q], hi_q[ord_q]
    chg = np.flatnonzero(ci_s[1:] != ci_s[:-1]) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(ci_s)]

    for a_g, b_g in zip(starts.tolist(), ends.tolist()):
        c_loc = int(ne_idx[int(ci_s[a_g])])
        oi, g, v = cand_polys[c_loc]
        o = objects[oi]
        nm = o["shape_name"]
        hs = hi_s[a_g:b_g]
        ev = np.roll(v, -1, 0) - v
        elen = np.hypot(ev[:, 0], ev[:, 1])
        e_ang = np.degrees(np.arctan2(ev[:, 1], ev[:, 0])) % 180.0

        def _egap(a_i, b_i):
            d = abs((e_ang[a_i] - e_ang[b_i]) % 180.0)
            return min(d, 180.0 - d)

        g02, g13 = _egap(0, 2), _egap(1, 3)
        if g02 <= 8.0 and g13 <= 8.0:
            par_list = [(0, 2), (1, 3)]
            best_par_gap = min(g02, g13)
        else:
            par_list = [(0, 2) if g02 <= g13 else (1, 3)]
            best_par_gap = min(g02, g13)
        ext = g.exterior

        n_any_in = len(hs)
        n_cur_in = int(seg_cur[hs].sum())
        p0_all = seg[hs, :2]
        p1_all = seg[hs, 2:]
        fl_all = seg_lens[hs]
        angs = np.degrees(np.arctan2(p1_all[:, 1] - p0_all[:, 1], p1_all[:, 0] - p0_all[:, 0])) % 180.0
        d_ang = np.abs(e_ang[None, :] - angs[:, None])
        ok_ang = np.minimum(d_ang, 180.0 - d_ang).min(axis=1) >= 10.0

        diags: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        corner_hits = 0
        if ok_ang.any():
            ka = np.flatnonzero(ok_ang)
            p0_a, p1_a = p0_all[ka], p1_all[ka]
            c0_a = np.hypot(v[None, :, 0] - p0_a[:, 0:1], v[None, :, 1] - p0_a[:, 1:2]).min(axis=1)
            c1_a = np.hypot(v[None, :, 0] - p1_a[:, 0:1], v[None, :, 1] - p1_a[:, 1:2]).min(axis=1)
            near_c = (c0_a <= 1.6) | (c1_a <= 1.6)
            if near_c.any():
                kc = ka[near_c]
                de0 = shapely.distance(ext, shapely.points(p0_all[kc]))
                de1 = shapely.distance(ext, shapely.points(p1_all[kc]))
                ok_e = (de0 <= 1.5) & (de1 <= 1.5)
                for idx_h in kc[ok_e].tolist():
                    corner_hits += 1
                    diags.append((p0_all[idx_h], p1_all[idx_h], float(fl_all[idx_h]), float(angs[idx_h])))

        def _has_inscribed_v_triangle(strict_meet: bool = False, min_len_ratio: float = 0.80) -> bool:
            if len(diags) < 2:
                return False
            for par in par_list:
                e_a, e_b = (par[0], par[1]) if elen[par[0]] >= elen[par[1]] else (par[1], par[0])
                orientations = [(e_a, e_b), (e_b, e_a)] if elen[e_b] >= 0.90 * elen[e_a] else [(e_a, e_b)]
                for wide_e, nar_e in orientations:
                    w0, w1 = v[wide_e], v[(wide_e + 1) % 4]
                    n0, n1 = v[nar_e], v[(nar_e + 1) % 4]
                    nar_line = LineString([n0, n1])
                    wide_len = float(elen[wide_e])
                    wide_v0, wide_v1 = [], []
                    for p0, p1, fl, ang in diags:
                        for pa, pb in ((p0, p1), (p1, p0)):
                            if float(np.hypot(pa[0] - w0[0], pa[1] - w0[1])) <= 1.6 and float(nar_line.distance(Point(pb[0], pb[1]))) <= 1.8:
                                wide_v0.append((pa, pb, fl, ang))
                            elif float(np.hypot(pa[0] - w1[0], pa[1] - w1[1])) <= 1.6 and float(nar_line.distance(Point(pb[0], pb[1]))) <= 1.8:
                                wide_v1.append((pa, pb, fl, ang))
                    for _, nb0, l0, ang0 in wide_v0:
                        for _, nb1, l1, ang1 in wide_v1:
                            da = min(abs(ang0 - ang1), 180.0 - abs(ang0 - ang1))
                            if da < 15.0:
                                continue
                            d_nar = float(np.hypot(nb0[0] - nb1[0], nb0[1] - nb1[1]))
                            if strict_meet:
                                if d_nar <= 2.0 and min(l0, l1) / max(l0, l1, 1e-6) >= min_len_ratio:
                                    return True
                            else:
                                if d_nar <= 2.0 or d_nar <= 0.68 * max(wide_len, 1e-6):
                                    return True
            return False

        new_nm = None
        if nm == "Chân rẽ":
            if n_cur_in >= 2 or (_has_inscribed_v_triangle(strict_meet=False) and n_any_in <= 8):
                new_nm = "Chân rẽ vuông tròn"
            elif 2 <= len(diags) <= 8 and corner_hits >= 2 and n_any_in <= 8:
                a0 = diags[0][3]
                if any(min(abs(q[3] - a0), 180.0 - abs(q[3] - a0)) >= 15.0 for q in diags[1:]):
                    new_nm = "Chân rẽ vuông tròn"
        else:
            min_lr = 0.55 if nm == "Eccentric Reducer" else 0.80
            if n_cur_in >= 2 and n_any_in <= 5:
                new_nm = "Reducer vuông tròn"
            elif _has_inscribed_v_triangle(strict_meet=True, min_len_ratio=min_lr) and n_any_in <= 3 and best_par_gap <= 10.0:
                new_nm = "Reducer vuông tròn"
        if new_nm is not None and new_nm != nm:
            o["shape_name"] = new_nm
            if changed_out is not None:
                changed_out.append((oi, nm, new_nm))


def _has_curved_shared_part(geom, min_len: float = 2.0, ratio: float = 1.03) -> bool:
    """True when a shared-boundary intersection contains a genuinely curved arc (length > ratio * chord),
    distinguishing curved flank contact (void pocket between elbows) from straight flange contact (S-bend)."""
    import shapely

    for part in shapely.get_parts(geom):
        if part.geom_type in ("LineString", "LinearRing") and part.length >= min_len:
            coords = np.asarray(part.coords, dtype=np.float64)
            if len(coords) >= 3:
                chord = float(np.hypot(coords[-1, 0] - coords[0, 0], coords[-1, 1] - coords[0, 1]))
                if float(part.length) > ratio * max(chord, 1e-6):
                    return True
    return False


def _drop_curved_elbow_voids(objects: list[dict], segs, picked: np.ndarray, curved: np.ndarray) -> list[dict]:
    """F239: Remove empty air pockets trapped between curved Elbows (cross-item ``graph_faces`` only, ``item < 0``).

    A real HVAC Elbow has curved inner/outer walls facing free air (meeting neighbours at straight flanges);
    an enclosed air pocket between two Elbows is misclassified as ``Elbow`` because its boundary borrows the
    curved arcs of neighbouring disjoint Elbows. Drops a cross-item ``Elbow`` ONLY when it shares a genuinely
    curved arc with disjoint ``Elbow`` neighbour(s) AND at least one strict void criterion holds:
      - curved wall contact with >= 2 disjoint Elbows (pocket squeezed between 2 opposing Elbows), OR
      - >= 75% of its total perimeter is shared with surrounding objects (enclosed pocket), OR
      - >= 60% of its Bezier curved stroke length is shared with disjoint Elbow neighbour(s).
    Preserves 100% of single-item Elbows, S-bends (straight shared flange), concentric parallel Elbows (1 curved
    wall shared, <75% total perimeter, <=50% curved boundary), and crossing-duct Elbows (overlapping).
    """
    import shapely
    from shapely.geometry import Polygon

    el_idx = [i for i, o in enumerate(objects) if o.get("shape_name") == "Elbow" and len(o.get("vertices") or []) >= 3]
    if len(el_idx) < 2:
        return objects
    ps = [_as_poly(Polygon(np.asarray(o["vertices"], float)).buffer(0)) if len(o.get("vertices") or []) >= 3 else Polygon()
          for o in objects]
    arr = np.asarray(ps, dtype=object)
    areas = shapely.area(arr)
    exts = shapely.get_exterior_ring(arr)
    perim = np.maximum(shapely.length(exts), 1e-9)
    bufs = shapely.buffer(arr, 0.5, quad_segs=4)

    # All-object neighbours (for total enclosed-perimeter share)
    tr = shapely.STRtree(arr)
    pi, pj = tr.query(bufs, predicate="intersects")
    mk = pi != pj
    pi, pj = pi[mk], pj[mk]
    if not len(pi):
        return objects
    ia_all = shapely.area(shapely.intersection(arr[pi], arr[pj]))
    sh_geom = shapely.intersection(exts[pi], bufs[pj])
    sh_len = shapely.length(sh_geom)
    ok = sh_len >= 1.5
    pi, pj, ia_all, sh_geom, sh_len = pi[ok], pj[ok], ia_all[ok], sh_geom[ok], sh_len[ok]

    el_set = set(el_idx)
    all_nbs: dict[int, list[int]] = {}
    disjoint_el_nbs: dict[int, list[int]] = {}
    curved_el_nbs: dict[int, set[int]] = {}
    for a, b, ia_v, sg in zip(pi.tolist(), pj.tolist(), ia_all.tolist(), sh_geom.tolist()):
        if a not in el_set or objects[a].get("item", -1) >= 0:
            continue
        all_nbs.setdefault(a, []).append(b)
        if b in el_set and ia_v < 0.15 * min(float(areas[a]), float(areas[b])):
            disjoint_el_nbs.setdefault(a, []).append(b)
            if _has_curved_shared_part(sg):
                curved_el_nbs.setdefault(a, set()).add(b)

    if not disjoint_el_nbs:
        return objects

    m_cur = (picked & curved)[segs.owner]
    cur_lines = shapely.linestrings(segs.seg[m_cur].reshape(-1, 2, 2)) if m_cur.any() else np.empty(0, dtype=object)
    ctree = shapely.STRtree(cur_lines) if len(cur_lines) else None

    # F264 (v18): Process void-pocket candidates in ascending area order, counting only SURVIVING
    # curved-contact Elbow neighbours so split concentric Elbow pieces can never mutually annihilate each other!
    drop: set[int] = set()
    for a in sorted(disjoint_el_nbs, key=lambda idx_e: float(areas[idx_e])):
        if areas[a] <= 0.0:
            continue
        el_nb = [b for b in disjoint_el_nbs[a] if b not in drop]
        if not el_nb:
            continue
        c_nbs = {b for b in curved_el_nbs.get(a, set()) if b not in drop}
        if len(c_nbs) >= 2:
            drop.add(a)
            continue
        if c_nbs:
            surv_all = [b for b in all_nbs[a] if b not in drop]
            if surv_all:
                nb_u_all = shapely.union_all(bufs[surv_all])
                sh_frac = float(shapely.length(shapely.intersection(exts[a], nb_u_all)) / perim[a])
                if sh_frac >= 0.75:
                    drop.add(a)
                    continue
        if ctree is not None:
            eb = exts[a].buffer(0.8, quad_segs=4)
            hc = ctree.query(eb, predicate="intersects")
            if len(hc):
                c_on = shapely.intersection(cur_lines[hc], eb)
                c_tot = float(shapely.length(c_on).sum())
                if c_tot > 2.0:
                    nb_u_el = shapely.union_all(bufs[el_nb])
                    if float(shapely.length(shapely.intersection(c_on, nb_u_el)).sum()) / c_tot >= 0.60:
                        drop.add(a)

    if not drop:
        return objects
    return [o for i, o in enumerate(objects) if i not in drop]


def segment_objects(objects: list[dict], segs, picked: np.ndarray, tol: float = 0.8) -> np.ndarray:
    """Per segment, the object it draws (-1 none), F156 / F237: an item drawing a duct and its reducer gives its segments to two objects.

    F237: Uses actual segment-to-outline overlap length (bulk C ``shapely.intersection``) instead of midpoint-only proximity so
    segments extending past a polygon corner into dropped strips or running across two objects never stick out as jagged colour stubs.
    A picked segment belongs to an object when >= 55% of its length runs along the object's ``tol``-buffered outline (ranking higher
    overlap share first, then ``item`` ownership, then smaller area), or else >= 70% lies inside the ``tol``-buffered polygon
    (interior symbol strokes).
    """
    import shapely
    from shapely.geometry import Polygon

    out = np.full(len(segs.seg), -1, np.int64)
    polys, idx = [], []
    for i, o in enumerate(objects):
        v = o.get("vertices") or []
        if len(v) >= 3:
            g = _as_poly(Polygon(np.asarray(v, float)).buffer(0))
            if not g.is_empty and g.area > 0:
                polys.append(g)
                idx.append(i)
    if not polys:
        return out
    polys_arr = np.asarray(polys, dtype=object)
    idx_arr = np.asarray(idx, dtype=np.int64)
    area = shapely.area(polys_arr)
    m = np.flatnonzero(picked[segs.owner])
    if not len(m):
        return out
    s_m = segs.seg[m]
    seg_lines = shapely.linestrings(s_m.reshape(-1, 2, 2))
    slen_raw = np.hypot(s_m[:, 2] - s_m[:, 0], s_m[:, 3] - s_m[:, 1])
    slen = np.maximum(slen_raw, 1e-9)
    poly_bufs = shapely.buffer(polys_arr, tol, quad_segs=4)
    tree = shapely.STRtree(poly_bufs)
    pi, gi = tree.query(seg_lines, predicate="intersects")
    if not len(pi):
        return out

    bound_bufs = shapely.buffer(shapely.get_exterior_ring(polys_arr), tol, quad_segs=4)
    on_len = _covered_line_inter_len(seg_lines, slen_raw, bound_bufs, pi, gi)
    on_frac = on_len / slen[pi]

    on_ok = on_frac >= 0.55
    # F239b: Only symbol-bearing classes (Chân rẽ / Reducer vuông tròn) have genuine interior X/V/circle strokes;
    # Duct / Elbow / Reducer / Tee are strictly outline-only, so interior cross-hatch or crossing lines must never attach!
    _interior_cls = frozenset(("Chân rẽ", "Chân rẽ vuông tròn", "Reducer vuông tròn"))
    allow_in = np.asarray([objects[i].get("shape_name") in _interior_cls for i in idx], dtype=bool)
    need_in = (~on_ok) & allow_in[gi]
    in_frac = np.zeros(len(pi), dtype=np.float64)
    if need_in.any():
        in_len = _covered_line_inter_len(seg_lines, slen_raw, poly_bufs, pi[need_in], gi[need_in])
        in_frac[need_in] = in_len / slen[pi[need_in]]
    in_ok = need_in & (in_frac >= 0.70)
    keep = on_ok | in_ok
    if not keep.any():
        return out
    pi, gi = pi[keep], gi[keep]
    on_ok, on_frac, in_frac = on_ok[keep], on_frac[keep], in_frac[keep]

    item = np.asarray([objects[i].get("item", -1) for i in idx], dtype=np.int64)
    own = segs.owner[m]
    # Primary rank: boundary match beats interior-only; higher overlap bucket (5% bins) beats partial corner touch;
    # item ownership breaks near-ties; smaller area breaks exact ties on shared walls.
    frac_bin = np.floor(np.where(on_ok, on_frac, in_frac) * 20.0)
    score = (
        np.where(on_ok, 0.0, 1e15)
        - frac_bin * 1e12
        - np.where(item[gi] == own[pi], 1e11, 0.0)
        + area[gi]
    )
    order = np.lexsort((score, pi))
    pi_s = pi[order]
    first = np.empty(len(pi_s), dtype=bool)
    first[0] = True
    if len(pi_s) > 1:
        first[1:] = pi_s[1:] != pi_s[:-1]
    win = order[first]
    out[m[pi[win]]] = idx_arr[gi[win]]
    return out


def postprocess_hvac(
    payload: dict | str | Path,
    raw,
    clf=None,
    classes=None,
    *,
    thr: float | None = None,
    classifier_path: str | Path | None = None,
    **kw,
) -> dict:
    """Decoupled caller-side HVAC post-processing from a raw model response (``Results``, HTTP JSON dict/str, or ``.npz``).

    Designed for two-service deployment (AI_Takeoff):
      - Service A hosts ``OpenStroke("best_deploy.pt")`` and returns ``r.to_dict(compact=True)`` (raw only);
      - Service B (caller that owns ``payload``) calls ``postprocess_hvac(payload, raw_resp, clf=..., classes=...)``.
    """
    from pathlib import Path

    from .build import shape_attributes
    from .geometry import canonicalize_shapes, page_segments
    from .hicasvec import hvc_to_segments_and_attrs, is_hicasvec_page
    from .results import Results
    from .sources import load_source

    pay = load_source(payload) if isinstance(payload, (str, Path, bytes, bytearray, memoryview)) else payload
    if isinstance(raw, Results):
        res = raw
    elif isinstance(raw, (str, Path)) and not str(raw).lstrip().startswith("{"):
        res = Results.from_npz(raw)
    else:
        res = Results.from_dict(raw)

    if clf is None:
        cp = Path(classifier_path) if classifier_path is not None else Path(__file__).resolve().parents[1] / "models" / "hvac_faces.joblib"
        if not cp.exists():
            raise FileNotFoundError(f"HVAC face classifier not found at {cp}; pass clf/classes or classifier_path=")
        clf, classes = load_classifier(cp)

    if is_hicasvec_page(pay):
        use_canon = int(pay.n_shapes) != len(res.prob)
        segs, attrs, _, _ = hvc_to_segments_and_attrs(pay, canonicalize=use_canon)
        if use_canon and (len(segs.shape_offsets) - 1) != len(res.prob):
            segs, attrs, _, _ = hvc_to_segments_and_attrs(pay, canonicalize=False)
        length = segs.shape_length().astype(np.float32)
    else:
        shapes = pay.get("shapes") or []
        if len(shapes) != len(res.prob):
            canon_shapes = canonicalize_shapes(shapes)
            if len(canon_shapes) == len(res.prob):
                shapes = canon_shapes
        segs = page_segments(shapes)
        length = segs.shape_length().astype(np.float32)
        attrs = shape_attributes(shapes, segs)
    curved = np.asarray(attrs["op_counts"][:, 1] > 0, dtype=bool)
    eff_thr = float(res.threshold if thr is None else thr)
    objs, cls_out, inst_out = faces_first_hybrid(
        segs, res.prob, curved, length, clf, classes, res.groups, thr=eff_thr, attrs=attrs, **kw
    )
    return {"objects": objs, "cls": cls_out, "inst": inst_out, "threshold": eff_thr}


# ---------------------------------------------------------------------------
# Inner rectangular air dampers / grilles ("Miệng gió", zero PDF layers)
# ---------------------------------------------------------------------------
_MG_MIN_LONG_SIDE = 3.0
_MG_MIN_ACROSS_SHARE = 0.15
_MG_MAX_ACROSS_SHARE = 0.96
_MG_MAX_ACROSS_SHARE_EMPTY = 0.85
_MG_MAX_CENTRE_OFFSET_SHARE = 0.12
_MG_MAX_CENTRE_OFFSET_SHARE_EMPTY = 0.10
_MG_MIN_ALONG_RATIO_PAT = 0.85
_MG_MIN_ALONG_RATIO_FILL = 0.90
_MG_MIN_ALONG_RATIO = 1.2
_MG_MAX_ALONG_WIDTHS = 2.5
_MG_MAX_LENGTH_SHARE_PAT = 0.85
_MG_MAX_LENGTH_SHARE_FILL = 0.75
_MG_MAX_LENGTH_SHARE = 0.60
_MG_RIGHT_TOL_DEG = 5.0
_MG_MIN_ACROSS_WIDE_PT = 1.8
_MG_MIN_ACROSS_WIDE_SHARE = 0.08
_MG_MAX_ASPECT_WIDE = 5.5
_MG_MAX_CENTRE_OFFSET_WIDE = 0.38
_MG_MAX_EDGE_OFFSET_WIDE = 0.46


def _mg_rect_sides(corners) -> tuple[float, float, tuple[float, float]]:
    f = (corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
    s = (corners[2][0] - corners[1][0], corners[2][1] - corners[1][1])
    a = float(np.hypot(f[0], f[1]))
    b = float(np.hypot(s[0], s[1]))
    lg, vec = (a, f) if a >= b else (b, s)
    return lg, min(a, b), (vec[0] / lg, vec[1] / lg) if lg > 0.0 else (1.0, 0.0)


def _mg_is_right_rect(poly) -> bool:
    import shapely

    simp = _as_poly(shapely.simplify(poly, 0.15, preserve_topology=True))
    if simp.is_empty:
        return False
    coords = np.asarray(simp.exterior.coords, dtype=np.float64)
    if len(coords) >= 2 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    if len(coords) != 4:
        return False
    for k in range(4):
        p0 = coords[k - 1]
        p1 = coords[k]
        p2 = coords[(k + 1) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        den = float(np.hypot(v1[0], v1[1]) * np.hypot(v2[0], v2[1]))
        if den <= 1e-9:
            return False
        cos_a = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / den, -1.0, 1.0))
        if abs(float(np.degrees(np.arccos(cos_a))) - 90.0) > _MG_RIGHT_TOL_DEG:
            return False
    return True


def _mg_has_louver_grid(
    in_segs: np.ndarray,
    fp,
    d_ax: tuple[float, float],
    d_norm: tuple[float, float],
    along: float,
    across: float,
) -> bool:
    """True when the interior core of ``fp`` contains a genuine axis-aligned louver / egg-crate grid.

    Excludes concentric double-border rims (keeping only strokes strictly inside the middle 72% across / 84%
    along the box) so double-bordered duct riser/drop symbols with diagonal folds, damper blade circles,
    and passing pipes are rejected while real longitudinal/egg-crate grilles on wide ducts pass cleanly.
    """
    import shapely

    gi = fp.buffer(-0.15, quad_segs=2)
    if gi.is_empty or not len(in_segs):
        return False
    lines = shapely.linestrings(in_segs.reshape(-1, 2, 2))
    hits = shapely.intersects(lines, gi)
    if not hits.any():
        return False
    inters = shapely.intersection(lines[hits], gi)
    perim = max(float(fp.exterior.length), 1e-6)
    cen = fp.centroid
    ax_x, ax_y = d_ax
    nm_x, nm_y = d_norm
    c_ax = float(cen.x * ax_x + cen.y * ax_y)
    c_nm = float(cen.x * nm_x + cen.y * nm_y)

    tot_len = 0.0
    all_axis_len = 0.0
    core_axis_len = 0.0
    ax_tracks: dict[int, float] = {}
    nm_tracks: dict[int, float] = {}

    for g in inters:
        if g.is_empty:
            continue
        for part in shapely.get_parts(g):
            if part.geom_type != "LineString":
                continue
            coords = np.asarray(part.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            dv = coords[1:] - coords[:-1]
            dl = np.hypot(dv[:, 0], dv[:, 1])
            ok = dl > 0.05
            if not ok.any():
                continue
            dv, dl = dv[ok], dl[ok]
            mid = 0.5 * (coords[:-1][ok] + coords[1:][ok])
            ux, uy = dv[:, 0] / dl, dv[:, 1] / dl
            tot_len += float(dl.sum())

            par_ax = np.abs(ux * ax_x + uy * ax_y) >= 0.98
            par_nm = np.abs(ux * nm_x + uy * nm_y) >= 0.98
            if par_ax.any():
                all_axis_len += float(dl[par_ax].sum())
                core_ax = par_ax & (np.abs((mid[:, 0] * nm_x + mid[:, 1] * nm_y) - c_nm) <= 0.36 * across)
                if core_ax.any():
                    core_axis_len += float(dl[core_ax].sum())
                    offs = np.round((mid[core_ax, 0] * nm_x + mid[core_ax, 1] * nm_y) / 0.15).astype(np.int64)
                    for bk, lv in zip(offs.tolist(), dl[core_ax].tolist()):
                        ax_tracks[bk] = ax_tracks.get(bk, 0.0) + lv
            if par_nm.any():
                all_axis_len += float(dl[par_nm].sum())
                core_nm = par_nm & (np.abs((mid[:, 0] * ax_x + mid[:, 1] * ax_y) - c_ax) <= 0.42 * along)
                if core_nm.any():
                    core_axis_len += float(dl[core_nm].sum())
                    offs = np.round((mid[core_nm, 0] * ax_x + mid[core_nm, 1] * ax_y) / 0.15).astype(np.int64)
                    for bk, lv in zip(offs.tolist(), dl[core_nm].tolist()):
                        nm_tracks[bk] = nm_tracks.get(bk, 0.0) + lv

    if tot_len <= 1e-6 or core_axis_len < 0.85 * perim or all_axis_len < 0.65 * tot_len:
        return False

    def _count_bars(tracks: dict[int, float], span: float) -> int:
        if not tracks or span <= 1e-6:
            return 0
        keys = sorted(tracks)
        bars: list[float] = []
        ck, cl = keys[0], tracks[keys[0]]
        for k in keys[1:]:
            if k <= ck + 1:
                cl += tracks[k]
                ck = k
            else:
                bars.append(cl)
                ck, cl = k, tracks[k]
        bars.append(cl)
        return sum(1 for lv in bars if lv >= 0.55 * span)

    return _count_bars(ax_tracks, along) >= 2 or _count_bars(nm_tracks, across) >= 4


def detect_inner_mieng_gio(
    objects: list[dict],
    segs,
    *,
    attrs: dict | None = None,
    size_labels=(),
    pre_polys: list | None = None,
) -> list[dict]:
    """Detect longitudinal rectangular air dampers/grilles (``Miệng gió``) inside ``Duct`` polygons.

    Runs on raw CAD vector segments without requiring PDF layer names:
      - Polygonizes segments strictly inside each valid ``Duct`` (both raw faces and dissolved multi-face
        unions so louver-divided grilles remain whole), recovering flow axis on short-wide trunk sections
        from connected inline neighbors.
      - Applies exact dimensional containment tolerances inside the host ``Duct`` (standard centered window
        plus a strict interior-core louver-grid branch for fixed-size grilles inside wider/eccentric-reducer
        trunks).
      - Anti-FP guards: (1) >= 75% of candidate perimeter must come from segments contained inside the
        box's 0.6 pt buffer (rejects pass-through EI60 hatch/pipe cells), (2) requires >= 1 interior stroke,
        filled style, or single-item 4-segment closed box (and axis-aligned core louver bars in the wide-duct
        branch), and (3) skips any box covering a dimension label.
    """
    import shapely
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    if not objects or not len(segs.seg):
        return []

    use_pre = pre_polys is not None and len(pre_polys) == len(objects)
    non_mg: list[tuple[int, str, Polygon]] = []
    for oi, o in enumerate(objects):
        nm_o = str(o.get("shape_name") or "").strip()
        if nm_o == "Miệng gió" or len(o.get("vertices") or []) < 3:
            continue
        if use_pre and pre_polys[oi] is not None and pre_polys[oi].geom_type == "Polygon" and not pre_polys[oi].is_empty and pre_polys[oi].area > 0.0:
            pg = pre_polys[oi]
        else:
            pg = _as_poly(Polygon(np.asarray(o["vertices"], dtype=np.float64)).buffer(0))
        if not pg.is_empty and pg.area > 0.0:
            non_mg.append((oi, nm_o, pg))
    nm_arr = np.asarray([x[2] for x in non_mg], dtype=object) if non_mg else np.empty(0, dtype=object)
    nm_tr = shapely.STRtree(nm_arr) if len(nm_arr) else None

    ducts = []
    for di, o in enumerate(objects):
        if str(o.get("shape_name") or "").strip() != "Duct" or len(o.get("vertices") or []) < 3:
            continue
        if use_pre and pre_polys[di] is not None and pre_polys[di].geom_type == "Polygon" and not pre_polys[di].is_empty and pre_polys[di].area > 0.0:
            p = pre_polys[di]
        else:
            p = Polygon(np.asarray(o["vertices"], dtype=np.float64))
            if not p.is_valid:
                p = shapely.make_valid(p)
            if p.geom_type in ("MultiPolygon", "GeometryCollection"):
                ps_m = [q for q in shapely.get_parts(p) if q.geom_type == "Polygon" and q.area > 0]
                p = max(ps_m, key=lambda q: q.area) if ps_m else Polygon()
            if p.geom_type != "Polygon" or p.is_empty or p.area <= 0.0:
                continue
        mrr_geom = p.minimum_rotated_rectangle
        mrr = list(mrr_geom.exterior.coords)[:4]
        d_len, d_wid, d_ax = _mg_rect_sides(mrr)
        if d_wid <= 0.0 or d_len <= 0.0:
            continue
        d_norm = (-d_ax[1], d_ax[0])
        if nm_tr is not None and d_len <= 1.5 * d_wid:
            nb_norm_end = 0
            nb_ax_end = 0
            d_buf = p.buffer(0.8, quad_segs=2)
            for h in nm_tr.query(d_buf, predicate="intersects"):
                oi, onm, op = non_mg[int(h)]
                if oi == di or "Chân rẽ" in onm:
                    continue
                if p.intersection(op).area >= 0.15 * min(p.area, op.area):
                    continue
                inter_b = p.exterior.intersection(op.buffer(0.6, quad_segs=2))
                if inter_b.is_empty or inter_b.length < 0.45 * d_wid:
                    continue
                pts_i = shapely.get_coordinates(inter_b)
                if len(pts_i) >= 2:
                    span_ax = float(np.ptp(pts_i[:, 0] * d_ax[0] + pts_i[:, 1] * d_ax[1]))
                    span_nm = float(np.ptp(pts_i[:, 0] * d_norm[0] + pts_i[:, 1] * d_norm[1]))
                    if span_nm >= 0.55 * d_wid and span_nm > 1.5 * span_ax:
                        nb_norm_end += 1
                    elif span_ax >= 0.55 * d_len and span_ax > 1.5 * span_nm:
                        nb_ax_end += 1
            if nb_ax_end >= 2 and nb_norm_end == 0:
                d_len, d_wid = d_wid, d_len
                d_ax, d_norm = d_norm, (-d_ax[0], -d_ax[1])
        ctr = mrr_geom.centroid
        ducts.append((di, o, p, p.bounds, d_len, d_wid, d_ax, d_norm, float(ctr.x * d_norm[0] + ctr.y * d_norm[1])))

    if not ducts:
        return []

    seg = np.asarray(segs.seg, dtype=np.float64)
    off = np.asarray(segs.shape_offsets, dtype=np.int64)
    n_shapes = max(len(off) - 1, 0)
    n_seg_per = np.diff(off) if len(off) >= 2 else np.zeros(0, dtype=np.int64)
    owner = np.asarray(segs.owner, dtype=np.int64)

    keep_shape = np.ones(n_shapes, dtype=bool)
    has_fill = np.zeros(n_shapes, dtype=bool)
    if isinstance(attrs, dict):
        if "layer_names" in attrs and "layer_id" in attrs:
            lnames = [str(x) for x in attrs["layer_names"]]
            lid = np.asarray(attrs["layer_id"], dtype=np.int64)
            is_xref = np.array([("|" in nm or "$0$" in nm) for nm in lnames], dtype=bool)
            if len(lid) == n_shapes and len(is_xref):
                valid_l = (lid >= 0) & (lid < len(is_xref))
                keep_shape[valid_l] &= ~is_xref[lid[valid_l]]
        if "type_code" in attrs and len(attrs["type_code"]) == n_shapes:
            has_fill |= np.asarray(attrs["type_code"]) >= 1
        if "fill_opacity" in attrs and len(attrs["fill_opacity"]) == n_shapes:
            has_fill |= np.asarray(attrs["fill_opacity"]) > 0
        invisible = _invisible_shapes(attrs, n_shapes)
        if invisible is not None:
            keep_shape &= ~invisible
            has_fill &= ~invisible

    db = np.asarray([d[3] for d in ducts], dtype=np.float64)
    gx0, gy0 = float(db[:, 0].min()) - 1.0, float(db[:, 1].min()) - 1.0
    gx1, gy1 = float(db[:, 2].max()) + 1.0, float(db[:, 3].max()) + 1.0
    sx0 = np.minimum(seg[:, 0], seg[:, 2])
    sx1 = np.maximum(seg[:, 0], seg[:, 2])
    sy0 = np.minimum(seg[:, 1], seg[:, 3])
    sy1 = np.maximum(seg[:, 1], seg[:, 3])
    keep = keep_shape[owner] & (sx1 >= gx0) & (sx0 <= gx1) & (sy1 >= gy0) & (sy0 <= gy1)
    if not keep.any():
        return []

    # 2D occupancy-grid prefilter over duct bboxes (skips background segments outside ducts!)
    cand_k = np.flatnonzero(keep)
    cell = 8.0
    nx = min(max(int((gx1 - gx0) / cell) + 2, 1), 4096)
    ny = min(max(int((gy1 - gy0) / cell) + 2, 1), 4096)
    inv_cx = nx / max(gx1 - gx0, 1.0)
    inv_cy = ny / max(gy1 - gy0, 1.0)
    occ = np.zeros((ny, nx), dtype=bool)
    dx0_c = np.clip(((db[:, 0] - 1.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
    dx1_c = np.clip(((db[:, 2] + 1.0 - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
    dy0_c = np.clip(((db[:, 1] - 1.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
    dy1_c = np.clip(((db[:, 3] + 1.0 - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
    for k_d in range(len(ducts)):
        occ[dy0_c[k_d]:dy1_c[k_d] + 1, dx0_c[k_d]:dx1_c[k_d] + 1] = True
    cxa = np.clip(((sx0[cand_k] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
    cxb = np.clip(((sx1[cand_k] - gx0) * inv_cx).astype(np.int64), 0, nx - 1)
    cya = np.clip(((sy0[cand_k] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
    cyb = np.clip(((sy1[cand_k] - gy0) * inv_cy).astype(np.int64), 0, ny - 1)
    hit_g = occ[cya, cxa] | occ[cyb, cxb] | occ[cya, cxb] | occ[cyb, cxa] | ((cxb - cxa) > 1) | ((cyb - cya) > 1)
    sub_k = cand_k[hit_g]
    if not len(sub_k):
        return []

    seg_k = seg[sub_k]
    own_k = owner[sub_k]
    seg_lines = shapely.linestrings(seg_k.reshape(-1, 2, 2))
    stree = shapely.STRtree(seg_lines)
    duct_polys = np.asarray([d[2] for d in ducts], dtype=object)
    ibs = shapely.buffer(duct_polys, -0.15, quad_segs=2)
    cov_bufs = shapely.buffer(duct_polys, 0.20, quad_segs=2)
    shapely.prepare(cov_bufs)

    lbl_pts = [Point(float(pt[0]), float(pt[1])) for pt in (size_labels or ())]

    std_dampers: list[tuple[Polygon, dict]] = []
    wide_dampers: list[tuple[Polygon, dict]] = []
    for idx_d, (orig_di, o_rec, d_poly, d_b, d_len, d_wid, d_ax, d_norm, d_coff) in enumerate(ducts):
        ib = ibs[idx_d]
        if ib.is_empty:
            continue
        s_idx = stree.query(ib, predicate="intersects")
        if len(s_idx) < 4:
            continue
        cand_l = seg_lines[s_idx]
        cov = shapely.covers(cov_bufs[idx_d], cand_l)
        in_idx = s_idx[cov]
        if len(in_idx) < 4:
            continue
        in_lines = seg_lines[in_idx]
        in_segs = seg_k[in_idx]
        in_owners = own_k[in_idx]

        # Fast Shapely 2.x C polygonize + shapely.node for dense ducts + coverage_union_all on planar u_faces
        raw_faces = shapely.get_parts(shapely.polygonize(in_lines))
        if len(in_lines) >= 200:
            noded = shapely.node(shapely.multilinestrings(in_lines))
            u_faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
        else:
            u_faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.unary_union(in_lines))))

        merged_parts = []
        if len(u_faces):
            try:
                u_merged = shapely.coverage_union_all(u_faces)
            except Exception:
                u_merged = unary_union(list(u_faces))
            for part in shapely.get_parts(u_merged):
                if part.geom_type == "Polygon" and part.area > 0.5:
                    merged_parts.append(Polygon(part.exterior))

        parts_list = [arr_p for arr_p in (raw_faces, u_faces, np.asarray(merged_parts, dtype=object) if merged_parts else np.empty(0, dtype=object)) if len(arr_p)]
        if not parts_list:
            continue
        all_cands = np.concatenate(parts_list)
        # Bulk vectorized prefilter: area > 0.5, <= 0.88 * duct area, inside duct bbox, diagonal >= 3.0, MRR rect >= 0.95!
        ca = shapely.area(all_cands)
        ok_a = (ca > 0.5) & (ca <= 0.88 * float(d_poly.area))
        if not ok_a.any():
            continue
        sub_c = all_cands[ok_a]
        ca_s = ca[ok_a]
        cb = shapely.bounds(sub_c)
        ok_b = (
            (cb[:, 0] >= d_b[0] - 0.15) & (cb[:, 1] >= d_b[1] - 0.15)
            & (cb[:, 2] <= d_b[2] + 0.15) & (cb[:, 3] <= d_b[3] + 0.15)
            & (np.hypot(cb[:, 2] - cb[:, 0], cb[:, 3] - cb[:, 1]) >= _MG_MIN_LONG_SIDE)
        )
        if not ok_b.any():
            continue
        sub_c2 = sub_c[ok_b]
        ca_s2 = ca_s[ok_b]
        mrrs_c = shapely.minimum_rotated_rectangle(sub_c2)
        ok_m = (ca_s2 / np.maximum(shapely.area(mrrs_c), 1e-6)) >= 0.95
        if not ok_m.any():
            continue
        sub_c3 = sub_c2[ok_m]
        mrrs_c3 = mrrs_c[ok_m]
        ok_v = shapely.is_valid(sub_c3)
        if not ok_v.any():
            continue
        surv_c = sub_c3[ok_v]
        surv_mrr = mrrs_c3[ok_v]

        # Build u_faces_tr lazily ONLY if a surviving candidate actually triggers the non-baseline hatch guard!
        u_faces_valid = None
        u_faces_tr = None

        accepted_local: list[tuple[Polygon, list[tuple[float, float]], bool]] = []
        seen_boxes: list[Polygon] = []
        for fp, mrr_p in zip(surv_c.tolist(), surv_mrr.tolist()):
            mrr = [(float(x), float(y)) for x, y in list(mrr_p.exterior.coords)[:4]]
            longer, _, _ = _mg_rect_sides(mrr)
            if longer < _MG_MIN_LONG_SIDE:
                continue
            across_vals = [pt[0] * d_norm[0] + pt[1] * d_norm[1] for pt in mrr]
            along_vals = [pt[0] * d_ax[0] + pt[1] * d_ax[1] for pt in mrr]
            across = max(across_vals) - min(across_vals)
            along = max(along_vals) - min(along_vals)
            cen = fp.centroid
            coff = abs(float(cen.x * d_norm[0] + cen.y * d_norm[1]) - d_coff)

            in_std_window = (
                _MG_MIN_ACROSS_SHARE * d_wid <= across <= _MG_MAX_ACROSS_SHARE * d_wid
                and _MG_MIN_ALONG_RATIO_PAT * across <= along <= min(_MG_MAX_ALONG_WIDTHS * d_wid, _MG_MAX_LENGTH_SHARE_PAT * d_len)
                and coff <= _MG_MAX_CENTRE_OFFSET_SHARE * d_wid
            )
            in_wide_louver = (
                not in_std_window
                and across >= _MG_MIN_ACROSS_WIDE_PT
                and _MG_MIN_ACROSS_WIDE_SHARE * d_wid <= across <= 0.80 * d_wid
                and _MG_MIN_ALONG_RATIO * across <= along <= min(_MG_MAX_ASPECT_WIDE * across, _MG_MAX_ALONG_WIDTHS * d_wid, _MG_MAX_LENGTH_SHARE_PAT * d_len)
                and coff <= _MG_MAX_CENTRE_OFFSET_WIDE * d_wid
                and coff + 0.5 * across <= _MG_MAX_EDGE_OFFSET_WIDE * d_wid
            )
            if not (in_std_window or in_wide_louver):
                continue
            if not d_cov_check(d_poly, fp):
                continue
            if not _mg_is_right_rect(fp):
                continue
            if lbl_pts and any(fp.covers(pt) for pt in lbl_pts):
                continue
            own_box_buf = fp.buffer(0.60, quad_segs=2)
            ext_buf = fp.exterior.buffer(0.25, quad_segs=2)
            on_ext = shapely.intersects(in_lines, ext_buf)
            if not on_ext.any():
                continue
            sub_ext = in_lines[on_ext]
            sub_own = in_owners[on_ext]
            in_own_box = shapely.covers(own_box_buf, sub_ext)
            own_cov_len = float(shapely.length(shapely.intersection(sub_ext[in_own_box], ext_buf)).sum()) if in_own_box.any() else 0.0
            perim = max(float(fp.exterior.length), 1e-6)
            if own_cov_len < 0.75 * perim:
                continue
            is_baseline_mg = (
                in_std_window
                and across <= 0.80 * d_wid
                and _MG_MIN_ALONG_RATIO * across <= along <= min(_MG_MAX_ALONG_WIDTHS * d_wid, _MG_MAX_LENGTH_SHARE * d_len)
                and coff <= _MG_MAX_CENTRE_OFFSET_SHARE_EMPTY * d_wid
            )
            is_centered_wide = in_wide_louver and coff <= _MG_MAX_CENTRE_OFFSET_SHARE_EMPTY * d_wid
            if not (is_baseline_mg or is_centered_wide):
                if u_faces_valid is None:
                    if len(u_faces):
                        ua_m = (shapely.area(u_faces) > 0.5) & shapely.is_valid(u_faces)
                        u_faces_valid = u_faces[ua_m].tolist() if ua_m.any() else []
                    else:
                        u_faces_valid = []
                    u_faces_tr = shapely.STRtree(np.asarray(u_faces_valid, dtype=object)) if u_faces_valid else None
                if u_faces_tr is not None:
                    ext_sh = 0.0
                    for h_u in u_faces_tr.query(ext_buf, predicate="intersects"):
                        uf_o = u_faces_valid[int(h_u)]
                        if uf_o.area >= 0.25 * fp.area and uf_o.intersection(fp).area < 0.10 * uf_o.area:
                            ext_sh += float(uf_o.exterior.intersection(ext_buf).length)
                    if ext_sh >= 0.35 * perim:
                        continue
            if not is_baseline_mg:
                all_on_ext = shapely.intersects(cand_l, ext_buf)
                if all_on_ext.any():
                    sub_all = cand_l[all_on_ext]
                    not_in_box = ~shapely.covers(own_box_buf, sub_all)
                    if int(not_in_box.sum()) >= 6:
                        out_lens = shapely.length(shapely.difference(sub_all[not_in_box], own_box_buf))
                        if int((out_lens >= 2.0).sum()) >= 6:
                            continue
            gi = fp.buffer(-0.15, quad_segs=2)
            has_pattern = False
            if not gi.is_empty:
                in_hits = shapely.intersects(in_lines, gi)
                if in_hits.any():
                    inter_l = shapely.length(shapely.intersection(in_lines[in_hits], gi))
                    if float(inter_l.max()) > 0.15:
                        has_pattern = True
            if in_wide_louver:
                if not has_pattern or fp.area > 0.85 * d_poly.area:
                    continue
                if not _mg_has_louver_grid(in_segs, fp, d_ax, d_norm, along, across):
                    continue
            elif has_pattern:
                if fp.area > 0.85 * d_poly.area:
                    continue
            else:
                is_f = bool(has_fill[sub_own[in_own_box]].any()) if in_own_box.any() else False
                if is_f:
                    if (across > 0.94 * d_wid
                            or along < _MG_MIN_ALONG_RATIO_FILL * across
                            or along > _MG_MAX_LENGTH_SHARE_FILL * d_len
                            or fp.area > 0.85 * d_poly.area):
                        continue
                else:
                    b_own_set = set(sub_own[in_own_box].tolist()) if in_own_box.any() else set()
                    is_single4 = len(b_own_set) == 1 and int(n_seg_per[next(iter(b_own_set))]) == 4
                    if (not is_single4
                            or across > _MG_MAX_ACROSS_SHARE_EMPTY * d_wid
                            or along < _MG_MIN_ALONG_RATIO * across
                            or along > _MG_MAX_LENGTH_SHARE * d_len
                            or coff > _MG_MAX_CENTRE_OFFSET_SHARE_EMPTY * d_wid):
                        continue
            if any(sb.buffer(0.05).covers(fp) and fp.area / max(sb.area, 1e-6) >= 0.98 for sb in seen_boxes):
                continue
            seen_boxes.append(fp)
            accepted_local.append((fp, mrr, in_wide_louver))

        if not accepted_local:
            continue
        accepted_local.sort(key=lambda item: -item[0].area)
        kept_local: list[tuple[Polygon, list[tuple[float, float]], bool]] = []
        for item in accepted_local:
            if any(k[0].buffer(0.05).covers(item[0]) for k in kept_local):
                continue
            kept_local.append(item)

        for fp, mrr, is_wide in kept_local:
            rec = {
                "shape_name": "Miệng gió",
                "vertices": [[round(x, 2), round(y, 2)] for x, y in mrr],
                "refined": "inner_mieng_gio",
            }
            if is_wide:
                wide_dampers.append((fp, rec))
            else:
                std_dampers.append((fp, rec))

    out_dampers = [rec for _, rec in std_dampers]
    # Suppress wide-louver duplicates already covered by a crossing narrower duct (or another wide-louver grille)
    if wide_dampers:
        kept_p = [fp for fp, _ in std_dampers]
        for fp, rec in sorted(wide_dampers, key=lambda item: -item[0].area):
            if any(kp.buffer(0.05).covers(fp) or (kp.intersects(fp) and kp.intersection(fp).area >= 0.50 * min(kp.area, fp.area)) for kp in kept_p):
                continue
            kept_p.append(fp)
            out_dampers.append(rec)

    return out_dampers


def _invisible_shapes(attrs: dict, n_shapes: int, white: float = 0.92) -> np.ndarray | None:
    """Shapes that draw nothing visible on white paper: filled near-white with no stroke or a near-white stroke (wipeouts,
    text background masks). ``None`` when the colours are unknown."""
    if "fill_rgb" not in attrs or len(attrs["fill_rgb"]) != n_shapes:
        return None
    fill = np.asarray(attrs["fill_rgb"], dtype=np.float64)
    f_ok = ~np.isnan(fill).any(axis=1)
    f_white = f_ok & (np.nan_to_num(fill, nan=0.0).mean(axis=1) >= white)
    if "stroke_rgb" in attrs and len(attrs["stroke_rgb"]) == n_shapes:
        st = np.asarray(attrs["stroke_rgb"], dtype=np.float64)
        s_none = np.isnan(st).any(axis=1)
        s_white = ~s_none & (np.nan_to_num(st, nan=0.0).mean(axis=1) >= white)
        return f_white & (s_none | s_white)   # (width 0 is a PDF hairline: still visible, so it does not count as no outline)
    return f_white


def d_cov_check(duct_poly, cand_poly) -> bool:
    return bool(duct_poly.buffer(0.15, quad_segs=2).covers(cand_poly))
