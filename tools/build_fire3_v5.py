"""Build `datasets/fire_3cls_v5` and `datasets/openstroke_fire3_v5_data.zip` from frozen `datasets/fire_3cls_v4`.

Applies strictly deterministic, geometry/CAD-only visually-verified FIRE label fixes (ZERO neural predictions,
ZERO leakage, read-only on `datasets/fire_3cls_v4` and AI_Takeoff SQLite):

  - Fix F1 (Closed Curved Non-Pipe Loops, `y > 0 -> 0`):
      Strips closed curved symbols (sprinkler head circles on lan_y45, revision clouds on lan_v11 & lan_monbay_p046,
      callout/riser circles on lan_monbay/vinh/solarpark/uoa_q7) while preserving 100% of open curved pipes
      (lan_sheraton_dn_543a22fb_p031) and pipe-crossing hop-over arcs (lan_v11, lan_monbay_p047).
  - Fix F2 (Omitted Connected `0-JRP-SPK_BR` Branch Pipes, `y == 0 -> 2`):
      On positive pages with an active `0-JRP-SPK_BR` branch layer (>=50% positive length, >1000 pt), recovers
      straight, open, matching-style (red) pipe strokes (L >= 2.0 pt, excluding `]` sidewall sprinkler head
      bracket bars & tiny ticks) connected by iterative 1.5 pt flood-fill to the existing `y > 0` sprinkler network.
  - Fix F3 (`Main <-> Branch` Hydraulic Topology on `uoa_q7` Equal-Width Single-Layer Mixed Pages):
      Enforces unambiguous hydraulic topology on equal-width mixed layers of `lan_uoa_q7_*`:
        * F3c (Branch -> Main): colinear Main gap-fillers, parallel Main riser/header bundle pipes (par_frac >= 0.60,
          L >= 80 pt, non-branch endpoints), and long Main-to-Main 2-core trunk connectors (L >= 100 pt, span >= 100 pt).
        * F3a/F3b (Main -> Branch): isolated Main islands on Branch and non-parallel single dead-end Main stubs.
  - Fix F4 (Object/Line Field Consistency & Negative Page Invariants):
      Syncs `fcls = (label > 0).astype(int8)` across all 153 pages (also fixing 21 stale v4 drift pages),
      updates `oinst`/`octr` cleanly on modified `doc*` pages (`doc000149_p0001_gt100`), and verifies 31/31
      negative pages have 0 positive strokes / 0 decoded lines & fittings.

Usage:
    python tools/build_fire3_v5.py [--src datasets/fire_3cls_v4] [--dst datasets/fire_3cls_v5]
                                   [--zip datasets/openstroke_fire3_v5_data.zip]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.line_decoder import decode_lines
from openstroke.relabel import page_segments_of


# ---------------------------------------------------------------------------
# Geometric helpers (pure CAD vector geometry)
# ---------------------------------------------------------------------------

def _sample_shape_points(seg_arr: np.ndarray, off: np.ndarray, sids: np.ndarray | list[int], step: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    pl, ol = [], []
    for si in sids:
        si = int(si)
        for sg in seg_arr[int(off[si]):int(off[si + 1])]:
            sl = float(np.hypot(sg[2] - sg[0], sg[3] - sg[1]))
            k = max(min(int(sl / step) + 1, 300), 2)
            t = np.linspace(0.0, 1.0, k)[:, None]
            pl.append(sg[:2] * (1.0 - t) + sg[2:] * t)
            ol.append(np.full(k, si, dtype=np.int64))
    if not pl:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64)
    return np.vstack(pl), np.concatenate(ol)


def _shape_turn_and_coh4(ss: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    if not len(ss):
        return 0.0, 1.0, np.zeros(0), np.zeros(0)
    v = ss[:, 2:4] - ss[:, 0:2]
    sl = np.hypot(v[:, 0], v[:, 1])
    ok = sl > 1e-6
    sl, v = sl[ok], v[ok]
    if not len(sl):
        return 0.0, 1.0, np.zeros(0), np.zeros(0)
    ang = np.arctan2(v[:, 1], v[:, 0])
    turn = 0.0
    if len(ang) >= 2:
        da = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
        turn = float(np.degrees(np.abs(da).sum()))
    coh4 = float(np.abs((sl * np.exp(4j * ang)).sum()) / max(float(sl.sum()), 1e-9))
    return turn, coh4, sl, ang


# ---------------------------------------------------------------------------
# Fix F1: Strip closed curved non-pipe loops (y > 0 -> 0)
# ---------------------------------------------------------------------------

def apply_fix_f1(z: dict[str, np.ndarray], y: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Strip closed curved loops / sprinkler circles / revision clouds / callout circles from y > 0."""
    cur = z["op_counts"][:, 1] > 0
    if not ((y > 0) & cur).any():
        return y, []

    cl = z["close_path"]
    segs = z["segments"]
    off = z["shape_offsets"]
    lid = z["layer_id"]

    c_idx = np.flatnonzero(cur)
    m = len(c_idx)
    ep_a = np.zeros((m, 2), dtype=np.float64)
    ep_b = np.zeros((m, 2), dtype=np.float64)
    turns = np.zeros(m, dtype=np.float64)
    coh4s = np.ones(m, dtype=np.float64)
    epds = np.full(m, 999.0, dtype=np.float64)
    sl_list: list[np.ndarray] = []
    ang_list: list[np.ndarray] = []

    for k, si in enumerate(c_idx):
        ss = segs[int(off[si]):int(off[si + 1])]
        if not len(ss):
            sl_list.append(np.zeros(0))
            ang_list.append(np.zeros(0))
            continue
        ep_a[k] = ss[0, :2]
        ep_b[k] = ss[-1, 2:]
        epds[k] = float(np.hypot(*(ep_b[k] - ep_a[k])))
        turn, coh4, sl, ang = _shape_turn_and_coh4(ss)
        turns[k] = turn
        coh4s[k] = coh4
        sl_list.append(sl)
        ang_list.append(ang)

    strip_k = np.zeros(m, dtype=bool)
    # (a) explicit close_path == 1, or (b) single closed curved loop (epd <= 1.0, turn >= 270 deg, coh4 < 0.35)
    for k, si in enumerate(c_idx):
        if cl[si] == 1:
            strip_k[k] = True
        elif epds[k] <= 1.0 and turns[k] >= 270.0 and coh4s[k] < 0.35:
            strip_k[k] = True

    # (c) multi-arc closed curved cycle (2-core in same-layer curved endpoint graph, tol=1.5pt)
    if m >= 2:
        pts = np.vstack([ep_a, ep_b])
        tr = cKDTree(pts)
        pairs = tr.query_pairs(1.5, output_type="ndarray")
        nbr_a: dict[int, set[int]] = defaultdict(set)
        nbr_b: dict[int, set[int]] = defaultdict(set)
        for u, v in pairs:
            ku, kv = int(u % m), int(v % m)
            if ku == kv:
                continue
            if int(lid[c_idx[ku]]) != int(lid[c_idx[kv]]):
                continue
            if u < m:
                nbr_a[ku].add(kv)
            else:
                nbr_b[ku].add(kv)
            if v < m:
                nbr_a[kv].add(ku)
            else:
                nbr_b[kv].add(ku)
        alive = set(range(m))
        changed = True
        while changed:
            changed = False
            dead = [k for k in alive if not (nbr_a[k] & alive) or not (nbr_b[k] & alive)]
            if dead:
                changed = True
                for k in dead:
                    alive.remove(k)
        vis: set[int] = set()
        for k in list(alive):
            if k in vis:
                continue
            q = [k]
            vis.add(k)
            comp = []
            while q:
                u = q.pop()
                comp.append(u)
                for nb in (nbr_a[u] | nbr_b[u]) & alive:
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            tot_turn = sum(turns[x] for x in comp)
            sl_c = np.concatenate([sl_list[x] for x in comp])
            ang_c = np.concatenate([ang_list[x] for x in comp])
            c_coh4 = float(np.abs((sl_c * np.exp(4j * ang_c)).sum()) / max(float(sl_c.sum()), 1e-9)) if len(sl_c) else 1.0
            if tot_turn >= 270.0 and c_coh4 < 0.35:
                for x in comp:
                    strip_k[x] = True

    changed_ids = [int(si) for si in c_idx[strip_k & (y[c_idx] > 0)].tolist()]
    if changed_ids:
        y = y.copy()
        y[changed_ids] = 0
    return y, changed_ids


# ---------------------------------------------------------------------------
# Fix F2: Restore omitted connected `0-JRP-SPK_BR` branch pipes (y == 0 -> 2)
# ---------------------------------------------------------------------------

def apply_fix_f2(z: dict[str, np.ndarray], y: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Recover omitted straight branch pipes on active `0-JRP-SPK_BR` layers touching the y > 0 network."""
    if not (y > 0).any():
        return y, []
    lnm = [str(x) for x in z["layer_names"].tolist()]
    if "0-JRP-SPK_BR" not in lnm:
        return y, []
    bi = lnm.index("0-JRP-SPK_BR")
    lid = z["layer_id"]
    L = z["length"].astype(np.float64)
    pos_br = (lid == bi) & (y > 0)
    all_br = lid == bi
    pos_len = float(L[pos_br].sum())
    tot_len = float(L[all_br].sum())
    if pos_len < 1000.0 or pos_len / max(tot_len, 1e-9) < 0.50:
        return y, []

    rgb = z["stroke_rgb"].astype(np.float64)
    w = z["width"].astype(np.float64)
    cur = z["op_counts"][:, 1] > 0
    cl = z["close_path"]
    segs = z["segments"]
    off = z["shape_offsets"]

    # Reference style of positive `0-JRP-SPK_BR` pipes
    ref_rgb = np.median(rgb[pos_br], axis=0)
    ref_w = float(np.median(w[pos_br]))

    style_ok = (
        (lid == bi)
        & (y == 0)
        & (~cur)
        & (cl == 0)
        & (np.linalg.norm(rgb - ref_rgb[None, :], axis=1) <= 0.15)
        & (np.abs(w - ref_w) <= 0.05)
    )
    if not style_ok.any():
        return y, []

    # Exclude `]` sidewall sprinkler head bracket bars (both endpoints touching <= 1.5 pt tiny ticks on 0-JRP-SPK_BR)
    tiny_idx = np.flatnonzero(style_ok & (L <= 1.5))
    tiny_tree = None
    if len(tiny_idx):
        t_pts = []
        for si in tiny_idx:
            ss = segs[int(off[si]):int(off[si + 1])]
            if len(ss):
                t_pts.append(ss[:, :2])
                t_pts.append(ss[:, 2:])
        if t_pts:
            tiny_tree = cKDTree(np.vstack(t_pts))

    cand_ids = []
    for si in np.flatnonzero(style_ok & (L >= 2.0)).tolist():
        ss = segs[int(off[si]):int(off[si + 1])]
        if not len(ss):
            continue
        if tiny_tree is not None and 2.0 <= L[si] <= 9.0:
            ep = np.vstack([ss[0:1, :2], ss[-1:, 2:]])
            if float(tiny_tree.query(ep)[0].max()) <= 0.6:
                continue  # sidewall sprinkler head `]` bracket bar
        cand_ids.append(int(si))

    if not cand_ids:
        return y, []

    # Iterative connected flood-fill from existing y > 0 sprinkler network (tol = 1.5 pt)
    pos_pts, _ = _sample_shape_points(segs, off, np.flatnonzero(y > 0), step=1.0)
    pos_tree = cKDTree(pos_pts)

    cand_pts_map: dict[int, np.ndarray] = {}
    cand_ep_map: dict[int, np.ndarray] = {}
    for si in cand_ids:
        ss = segs[int(off[si]):int(off[si + 1])]
        cand_ep_map[si] = np.vstack([ss[0:1, :2], ss[-1:, 2:]])
        p_si, _ = _sample_shape_points(segs, off, [si], step=1.0)
        cand_pts_map[si] = p_si

    restored: list[int] = []
    remaining = set(cand_ids)
    # Seed: candidates whose endpoints touch existing y > 0 within 1.5 pt
    newly = [si for si in sorted(remaining) if float(pos_tree.query(cand_ep_map[si])[0].min()) <= 1.5]
    while newly:
        for si in newly:
            remaining.remove(si)
            restored.append(si)
        if not remaining:
            break
        front_pts = np.vstack([cand_pts_map[si] for si in newly])
        front_tree = cKDTree(front_pts)
        # Propagate through remaining valid straight branch candidates touching front within 1.5 pt
        newly = [
            si for si in sorted(remaining)
            if float(front_tree.query(cand_ep_map[si])[0].min()) <= 1.5
            or float(front_tree.query(cand_pts_map[si])[0].min()) <= 1.5
        ]

    restored.sort()
    if restored:
        y = y.copy()
        y[restored] = 2
    return y, restored


# ---------------------------------------------------------------------------
# Fix F3: Hydraulic Main <-> Branch consistency on `uoa_q7` equal-width mixed layers
# ---------------------------------------------------------------------------

def _parallel_main_fraction(
    si: int,
    seg_arr: np.ndarray,
    off: np.ndarray,
    L_si: float,
    main_segs_info: list[tuple[int, np.ndarray, np.ndarray, float]],
    max_perp: float = 7.0,
) -> tuple[float, bool]:
    ss = seg_arr[int(off[si]):int(off[si + 1])]
    par_len = 0.0
    any_par = False
    for sg in ss:
        v = sg[2:4] - sg[0:2]
        sl = float(np.hypot(v[0], v[1]))
        if sl < 10.0:
            continue
        u = v / sl
        n = np.array([-u[1], u[0]])
        best_ovl = 0.0
        for o_si, osg, ou, osl in main_segs_info:
            if o_si == si:
                continue
            if abs(float(u @ ou)) < 0.985:
                continue
            d0 = osg[:2] - sg[:2]
            d1 = osg[2:4] - sg[:2]
            if max(abs(float(d0 @ n)), abs(float(d1 @ n))) > max_perp:
                continue
            t0, t1 = float(d0 @ u), float(d1 @ u)
            ovl = min(sl, max(t0, t1)) - max(0.0, min(t0, t1))
            if ovl >= min(15.0, 0.5 * min(sl, osl)):
                any_par = True
            if ovl > best_ovl:
                best_ovl = ovl
        par_len += best_ovl
    return par_len / max(L_si, 1e-6), any_par


def _has_colinear_main_at_both_ends(
    si: int,
    seg_arr: np.ndarray,
    off: np.ndarray,
    main_segs_info: list[tuple[int, np.ndarray, np.ndarray, float]],
    gap_tol: float = 4.0,
    perp_tol: float = 1.0,
) -> bool:
    ss = seg_arr[int(off[si]):int(off[si + 1])]
    if len(ss) != 1:
        return False
    sg = ss[0]
    v = sg[2:4] - sg[0:2]
    sl = float(np.hypot(v[0], v[1]))
    if sl < 10.0:
        return False
    u = v / sl
    n = np.array([-u[1], u[0]])
    hit0, hit1 = False, False
    for o_si, osg, ou, _ in main_segs_info:
        if o_si == si:
            continue
        if abs(float(u @ ou)) < 0.995:
            continue
        for pt_o in (osg[:2], osg[2:4]):
            d = pt_o - sg[:2]
            if abs(float(d @ n)) > perp_tol:
                continue
            t = float(d @ u)
            if -gap_tol <= t <= gap_tol:
                hit0 = True
            if sl - gap_tol <= t <= sl + gap_tol:
                hit1 = True
    return hit0 and hit1


def apply_fix_f3(stem: str, z: dict[str, np.ndarray], y: np.ndarray) -> tuple[np.ndarray, list[tuple[int, str]], list[tuple[int, str]]]:
    """Enforce unambiguous Main <-> Branch hydraulic topology on `lan_uoa_q7_*` equal-width mixed layers."""
    if "uoa_q7" not in stem:
        return y, [], []
    if not ((y == 1).any() and (y == 2).any()):
        return y, [], []

    L = z["length"].astype(np.float64)
    lid = z["layer_id"].astype(np.int64)
    lnm = [str(x) for x in z["layer_names"].tolist()]
    w = z["width"].astype(np.float64)
    seg_arr = z["segments"]
    off = z["shape_offsets"]

    mixed_lids = set()
    for li in range(len(lnm)):
        m1 = (lid == li) & (y == 1)
        m2 = (lid == li) & (y == 2)
        if L[m1].sum() >= 30.0 and L[m2].sum() >= 30.0:
            if abs(float(np.median(w[m1])) - float(np.median(w[m2]))) <= 0.05:
                mixed_lids.add(li)
    if not mixed_lids:
        return y, [], []

    # 2-core of y > 0 decoded line network
    segs = page_segments_of({"segments": seg_arr, "shape_offsets": off})
    dec = decode_lines(segs, (y > 0).astype(float), thr=0.5, mode="fire", return_graph=True)
    lines = dec["lines"]
    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ei, ln in enumerate(lines):
        u, v = ln["_uv"]
        adj[u].append((v, ei))
        adj[v].append((u, ei))
    deg = {u: len(es) for u, es in adj.items()}
    an, ae = set(deg), set(range(len(lines)))
    q = [u for u, dg in deg.items() if dg == 1]
    while q:
        nxt = []
        for u in q:
            if u not in an:
                continue
            an.remove(u)
            for v, ei in adj[u]:
                if ei in ae:
                    ae.remove(ei)
                    deg[v] -= 1
                    if deg[v] == 1:
                        nxt.append(v)
        q = nxt
    sh_in_core: dict[int, bool] = defaultdict(bool)
    for ei in ae:
        for m_id in lines[ei]["members"]:
            sh_in_core[int(m_id)] = True

    pos_idx = np.flatnonzero(y > 0)
    all_p, all_o = _sample_shape_points(seg_arr, off, pos_idx, step=1.5)
    tree = cKDTree(all_p)

    def _build_main_segs(y_cur: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
        out = []
        for si in np.flatnonzero(y_cur == 1):
            for sg in seg_arr[int(off[si]):int(off[si + 1])]:
                v = sg[2:4] - sg[0:2]
                sl = float(np.hypot(v[0], v[1]))
                if sl >= 10.0:
                    out.append((int(si), sg, v / sl, sl))
        return out

    main_segs_info = _build_main_segs(y)

    # Step 1: F3c (Branch -> Main)
    b2m: list[tuple[int, str]] = []
    for si in np.flatnonzero(y == 2).tolist():
        si = int(si)
        if int(lid[si]) not in mixed_lids or L[si] < 20.0:
            continue
        ss = seg_arr[int(off[si]):int(off[si + 1])]
        if not len(ss):
            continue
        ep0, ep1 = ss[0, :2], ss[-1, 2:]
        pts_si, _ = _sample_shape_points(seg_arr, off, [si], step=1.5)
        m_hits = [p for p in pts_si if any(all_o[k] != si and y[all_o[k]] == 1 for k in tree.query_ball_point(p, 2.5))]
        span_m = 0.0
        if len(m_hits) >= 2:
            mh = np.asarray(m_hits)
            span_m = float(np.hypot(mh[:, 0].max() - mh[:, 0].min(), mh[:, 1].max() - mh[:, 1].min()))

        # Distance from endpoints to nearest Branch shape (to distinguish pure Main bundle pipes from branch drops)
        def _ep_d_cls(ep: np.ndarray, cls_v: int, rad: float = 20.0) -> float:
            ds = [float(np.hypot(*(ep - all_p[k]))) for k in tree.query_ball_point(ep, rad) if all_o[k] != si and y[all_o[k]] == cls_v]
            return min(ds) if ds else 999.0

        db0, db1 = _ep_d_cls(ep0, 2), _ep_d_cls(ep1, 2)
        dm0, dm1 = _ep_d_cls(ep0, 1), _ep_d_cls(ep1, 1)
        par_frac, _ = _parallel_main_fraction(si, seg_arr, off, float(L[si]), main_segs_info, max_perp=7.0)
        colin_m = _has_colinear_main_at_both_ends(si, seg_arr, off, main_segs_info, gap_tol=4.0, perp_tol=1.0)

        reason = None
        if colin_m:
            reason = "F3c_colinear_main_gap"
        elif par_frac >= 0.60 and L[si] >= 80.0 and (min(dm0, dm1) <= 4.0 or len(m_hits) >= 1) and min(db0, db1) > 5.0:
            reason = "F3c_parallel_main_bundle"
        elif span_m >= 100.0 and sh_in_core[si] and L[si] >= 100.0:
            reason = "F3c_core_main_connector"
        if reason:
            b2m.append((si, reason))

    y_out = y.copy()
    for si, _ in b2m:
        y_out[si] = 1
    main_segs_info2 = _build_main_segs(y_out)

    # Step 2: F3a + F3b (Main -> Branch)
    m2b: list[tuple[int, str]] = []
    for si in np.flatnonzero(y_out == 1).tolist():
        si = int(si)
        if int(lid[si]) not in mixed_lids or L[si] < 20.0:
            continue
        _, any_par = _parallel_main_fraction(si, seg_arr, off, float(L[si]), main_segs_info2, max_perp=7.0)
        if any_par:
            continue  # NEVER demote parallel Main riser/header bundles
        ss = seg_arr[int(off[si]):int(off[si + 1])]
        if not len(ss):
            continue
        ep0, ep1 = ss[0, :2], ss[-1, 2:]
        pts_si, _ = _sample_shape_points(seg_arr, off, [si], step=1.5)
        m_hits = [p for p in pts_si if any(all_o[k] != si and y_out[all_o[k]] == 1 for k in tree.query_ball_point(p, 4.5))]
        nbr_b = {int(all_o[k]) for p in pts_si for k in tree.query_ball_point(p, 2.5) if all_o[k] != si and y_out[all_o[k]] == 2}
        span_m = 0.0
        if len(m_hits) >= 2:
            mh = np.asarray(m_hits)
            span_m = float(np.hypot(mh[:, 0].max() - mh[:, 0].min(), mh[:, 1].max() - mh[:, 1].min()))

        def _ep_d_m2(ep: np.ndarray) -> float:
            ds = [float(np.hypot(*(ep - all_p[k]))) for k in tree.query_ball_point(ep, 20.0) if all_o[k] != si and y_out[all_o[k]] == 1]
            return min(ds) if ds else 999.0

        dm0, dm1 = _ep_d_m2(ep0), _ep_d_m2(ep1)
        reason = None
        if len(m_hits) == 0 and len(nbr_b) >= 1:
            reason = "F3a_isolated_main_on_branch"
        elif len(m_hits) >= 1 and span_m <= 10.0 and max(dm0, dm1) >= 15.0 and len(nbr_b) <= 2:
            reason = "F3b_deadend_main_stub"
        if reason:
            m2b.append((si, reason))

    for si, _ in m2b:
        y_out[si] = 2
    return y_out, b2m, m2b


# ---------------------------------------------------------------------------
# Fix F4: Sync fcls / oinst / octr consistently
# ---------------------------------------------------------------------------

def sync_object_fields(
    z: dict[str, np.ndarray],
    y_old: np.ndarray,
    y_new: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Sync fcls, oinst, octr with updated stroke labels y_new."""
    fcls_old = z["fcls"]
    fcls_new = (y_new > 0).astype(np.int8)
    oinst_new = z["oinst"].copy()
    octr_new = z["octr"].copy()

    fcls_synced = int((fcls_new != fcls_old).sum())
    has_inst = bool((oinst_new >= 0).any())
    inst_removed = 0
    inst_added = 0

    if has_inst:
        # Clear instance fields for any shape demoted to y_new == 0
        demoted = (y_new == 0) & (oinst_new >= 0)
        if demoted.any():
            inst_removed = int(demoted.sum())
            oinst_new[demoted] = -1
            octr_new[demoted] = np.nan

        # Assign new instance IDs & centers for newly added y_new > 0 shapes on pages with oinst
        added = np.flatnonzero((y_new > 0) & (oinst_new < 0))
        if len(added):
            segs = page_segments_of({"segments": z["segments"], "shape_offsets": z["shape_offsets"]})
            next_id = int(oinst_new.max()) + 1
            # Group newly added strokes into clean decoded Line objects so each restored line has a consistent oinst/octr
            mask_add = np.zeros(len(y_new), dtype=np.float64)
            mask_add[added] = 1.0
            dec_add = decode_lines(segs, mask_add, thr=0.5, mode="fire")
            assigned: set[int] = set()
            for ln in dec_add["lines"]:
                v = ln["vertices"]
                ctr = np.array([0.5 * (v[0][0] + v[1][0]), 0.5 * (v[0][1] + v[1][1])], dtype=np.float32)
                mems = [int(m) for m in ln["members"] if m not in assigned and oinst_new[m] < 0 and y_new[m] > 0]
                if not mems:
                    continue
                for m in mems:
                    oinst_new[m] = next_id
                    octr_new[m] = ctr
                    assigned.add(m)
                next_id += 1
            # Any remaining added short stub pruned by decode_lines gets its own instance ID + bbox center
            bb = z["bbox"]
            for m in added.tolist():
                if oinst_new[m] < 0:
                    oinst_new[m] = next_id
                    octr_new[m] = np.array([0.5 * (bb[m, 0] + bb[m, 2]), 0.5 * (bb[m, 1] + bb[m, 3])], dtype=np.float32)
                    next_id += 1
            inst_added = len(added)

    return fcls_new, oinst_new, octr_new, {
        "fcls_synced": fcls_synced,
        "inst_removed": inst_removed,
        "inst_added": inst_added,
    }


def _count_decoded_objects(z: dict[str, np.ndarray], y: np.ndarray) -> dict[str, int]:
    if not (y > 0).any():
        return {"lines": 0, "lines_main": 0, "lines_branch": 0, "fittings": 0, "elbows": 0, "tees": 0, "crosses": 0}
    segs = page_segments_of({"segments": z["segments"], "shape_offsets": z["shape_offsets"]})
    da = decode_lines(segs, (y > 0).astype(float), thr=0.5, mode="fire")
    dm = decode_lines(segs, (y == 1).astype(float), thr=0.5, mode="fire")
    db = decode_lines(segs, (y == 2).astype(float), thr=0.5, mode="fire")
    fits = da["fittings"]
    return {
        "lines": len(da["lines"]),
        "lines_main": len(dm["lines"]),
        "lines_branch": len(db["lines"]),
        "fittings": len(fits),
        "elbows": sum(1 for f in fits if f["shape_name"] == "Elbow"),
        "tees": sum(1 for f in fits if f["shape_name"] == "Tee"),
        "crosses": sum(1 for f in fits if f["shape_name"] == "Cross"),
    }


def build(src_dir: Path, dst_dir: Path, zip_out: Path | None = None, log_json: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    man_in = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))

    # Preserve folds.json and folds_gt12.json byte-identically for 100% split identity
    for fn in ("folds.json", "folds_gt12.json"):
        shutil.copy2(src_dir / fn, dst_dir / fn)

    summary: dict[str, Any] = {
        "train": {
            "f1_pages": 0, "f1_shapes": 0, "f1_len_pt": 0.0,
            "f2_pages": 0, "f2_shapes": 0, "f2_len_pt": 0.0,
            "f3_b2m_pages": 0, "f3_b2m_shapes": 0, "f3_b2m_len_pt": 0.0,
            "f3_m2b_pages": 0, "f3_m2b_shapes": 0, "f3_m2b_len_pt": 0.0,
            "f4_fcls_sync_pages": 0, "f4_fcls_sync_shapes": 0, "f4_inst_added": 0, "f4_inst_removed": 0,
            "delta_lines": 0, "delta_fittings": 0,
        },
        "val": {
            "f1_pages": 0, "f1_shapes": 0, "f1_len_pt": 0.0,
            "f2_pages": 0, "f2_shapes": 0, "f2_len_pt": 0.0,
            "f3_b2m_pages": 0, "f3_b2m_shapes": 0, "f3_b2m_len_pt": 0.0,
            "f3_m2b_pages": 0, "f3_m2b_shapes": 0, "f3_m2b_len_pt": 0.0,
            "f4_fcls_sync_pages": 0, "f4_fcls_sync_shapes": 0, "f4_inst_added": 0, "f4_inst_removed": 0,
            "delta_lines": 0, "delta_fittings": 0,
        },
    }
    page_logs: list[dict[str, Any]] = []
    new_records: list[dict[str, Any]] = []

    neg_checked = 0
    for rec in man_in["records"]:
        st = rec["stem"]
        sp = rec["split"]
        is_neg = rec.get("kind") == "neg" or st.startswith("neg_")
        src_npz = src_dir / f"{st}.npz"
        dst_npz = dst_dir / f"{st}.npz"

        with np.load(src_npz, allow_pickle=True) as zf:
            z = {k: zf[k] for k in zf.files}

        y_old = z["label"].astype(np.uint8)
        L = z["length"].astype(np.float64)
        y_cur = y_old.copy()

        # Apply F1 -> F2 -> F3 -> F4 strictly deterministically
        y_cur, f1_ids = apply_fix_f1(z, y_cur)
        y_cur, f2_ids = apply_fix_f2(z, y_cur)
        y_cur, f3_b2m, f3_m2b = apply_fix_f3(st, z, y_cur)
        fcls_new, oinst_new, octr_new, f4_info = sync_object_fields(z, y_old, y_cur)

        # Negative-page guardrail
        if is_neg:
            assert int((y_cur > 0).sum()) == 0, f"Negative page {st} got positive strokes!"
            assert int((fcls_new > 0).sum()) == 0, f"Negative page {st} got fcls > 0!"
            assert int((oinst_new >= 0).sum()) == 0, f"Negative page {st} got oinst >= 0!"
            neg_checked += 1

        # Guardrail: lan_sheraton_dn_543a22fb_p031 open curved pipe must be 100% preserved
        if st == "lan_sheraton_dn_543a22fb_p031":
            assert len(f1_ids) == 0, f"GUARDRAIL FAILED: F1 stripped {len(f1_ids)} shapes on lan_sheraton_dn_543a22fb_p031!"

        label_changed = bool(f1_ids or f2_ids or f3_b2m or f3_m2b)
        any_changed = label_changed or f4_info["fcls_synced"] > 0 or f4_info["inst_added"] > 0 or f4_info["inst_removed"] > 0

        obj_before = obj_after = None
        if label_changed:
            obj_before = _count_decoded_objects(z, y_old)
            obj_after = _count_decoded_objects(z, y_cur)
            summary[sp]["delta_lines"] += obj_after["lines"] - obj_before["lines"]
            summary[sp]["delta_fittings"] += obj_after["fittings"] - obj_before["fittings"]

        # Track stats
        f1_len = float(L[f1_ids].sum()) if f1_ids else 0.0
        f2_len = float(L[f2_ids].sum()) if f2_ids else 0.0
        b2m_ids = [si for si, _ in f3_b2m]
        m2b_ids = [si for si, _ in f3_m2b]
        b2m_len = float(L[b2m_ids].sum()) if b2m_ids else 0.0
        m2b_len = float(L[m2b_ids].sum()) if m2b_ids else 0.0

        if f1_ids:
            summary[sp]["f1_pages"] += 1
            summary[sp]["f1_shapes"] += len(f1_ids)
            summary[sp]["f1_len_pt"] += f1_len
        if f2_ids:
            summary[sp]["f2_pages"] += 1
            summary[sp]["f2_shapes"] += len(f2_ids)
            summary[sp]["f2_len_pt"] += f2_len
        if b2m_ids:
            summary[sp]["f3_b2m_pages"] += 1
            summary[sp]["f3_b2m_shapes"] += len(b2m_ids)
            summary[sp]["f3_b2m_len_pt"] += b2m_len
        if m2b_ids:
            summary[sp]["f3_m2b_pages"] += 1
            summary[sp]["f3_m2b_shapes"] += len(m2b_ids)
            summary[sp]["f3_m2b_len_pt"] += m2b_len
        if f4_info["fcls_synced"] > 0:
            summary[sp]["f4_fcls_sync_pages"] += 1
            summary[sp]["f4_fcls_sync_shapes"] += f4_info["fcls_synced"]
        summary[sp]["f4_inst_added"] += f4_info["inst_added"]
        summary[sp]["f4_inst_removed"] += f4_info["inst_removed"]

        # Write NPZ (fast copy if 100% unchanged, otherwise rewrite compressed with updated meta)
        if not any_changed:
            shutil.copy2(src_npz, dst_npz)
        else:
            meta_obj = json.loads(str(z["meta"]))
            notes = []
            if f1_ids:
                notes.append(f"F1:-{len(f1_ids)}sh({f1_len:.1f}pt)")
            if f2_ids:
                notes.append(f"F2:+{len(f2_ids)}sh({f2_len:.1f}pt)")
            if b2m_ids:
                notes.append(f"F3_B2M:{len(b2m_ids)}sh({b2m_len:.1f}pt)")
            if m2b_ids:
                notes.append(f"F3_M2B:{len(m2b_ids)}sh({m2b_len:.1f}pt)")
            if f4_info["fcls_synced"]:
                notes.append(f"F4_fcls:{f4_info['fcls_synced']}sh")
            if f4_info["inst_added"]:
                notes.append(f"F4_inst:+{f4_info['inst_added']}sh")
            meta_obj["v5_fixes"] = "; ".join(notes)
            z["label"] = y_cur.astype(np.uint8)
            z["fcls"] = fcls_new
            z["oinst"] = oinst_new
            z["octr"] = octr_new
            z["meta"] = np.array(json.dumps(meta_obj, ensure_ascii=False))
            tmp = dst_dir / f"{st}.tmp.npz"
            np.savez_compressed(tmp, **z)
            tmp.replace(dst_npz)

            plog = {
                "stem": st, "split": sp,
                "f1_ids": f1_ids, "f1_len_pt": round(f1_len, 1),
                "f2_ids": f2_ids, "f2_len_pt": round(f2_len, 1),
                "f3_b2m": [(si, r, round(float(L[si]), 1)) for si, r in f3_b2m],
                "f3_m2b": [(si, r, round(float(L[si]), 1)) for si, r in f3_m2b],
                "f4": f4_info,
                "obj_before": obj_before, "obj_after": obj_after,
            }
            page_logs.append(plog)
            if label_changed:
                print(
                    f"  CLEANED [{sp:5s}] {st:34s} | "
                    f"F1:-{len(f1_ids):3d}({f1_len:6.1f}pt) F2:+{len(f2_ids):2d}({f2_len:5.1f}pt) "
                    f"F3:B2M={len(b2m_ids)}({b2m_len:5.1f}pt),M2B={len(m2b_ids)}({m2b_len:5.1f}pt) | "
                    f"Lines:{obj_before['lines']}->{obj_after['lines']} Fits:{obj_before['fittings']}->{obj_after['fittings']}",
                    flush=True,
                )

        # Update manifest record stats from y_cur
        len_m = round(float(L[y_cur == 1].sum()), 1)
        len_b = round(float(L[y_cur == 2].sum()), 1)
        len_o = round(float(L[y_cur == 0].sum()), 1)
        rec_new = dict(rec)
        rec_new["len_main"] = len_m
        rec_new["len_branch"] = len_b
        rec_new["len_other"] = len_o
        rec_new["stats"] = {
            "n_shapes": int(len(y_cur)),
            "n_main": int((y_cur == 1).sum()),
            "n_branch": int((y_cur == 2).sum()),
            "true_length_pt": round(len_m + len_b, 1),
            "main_length_pt": len_m,
            "branch_length_pt": len_b,
            "other_length_pt": len_o,
        }
        if any_changed:
            rec_new["v5_fixes"] = page_logs[-1]
        new_records.append(rec_new)

    assert neg_checked == 31, f"Expected 31 negative pages, checked {neg_checked}"

    # Round floats in summary
    for sp in ("train", "val"):
        for k in list(summary[sp].keys()):
            if k.endswith("_pt"):
                summary[sp][k] = round(float(summary[sp][k]), 1)

    man_out = dict(man_in)
    man_out["dataset"] = dst_dir.name
    man_out["created_at"] = "2026-11-29"
    man_out["base_dataset"] = src_dir.name
    man_out["v5_cleaning_summary"] = summary
    man_out["records"] = new_records
    (dst_dir / "manifest.json").write_text(json.dumps(man_out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n=== BUILD SUMMARY ({dst_dir.name}, {len(new_records)} pages, 31/31 neg verified clean, {time.time()-t0:.1f}s) ===")
    for sp in ("train", "val"):
        s = summary[sp]
        print(
            f"  {sp.upper():5s}: "
            f"F1={s['f1_pages']}p/{s['f1_shapes']}sh/{s['f1_len_pt']}pt | "
            f"F2={s['f2_pages']}p/{s['f2_shapes']}sh/{s['f2_len_pt']}pt | "
            f"F3_B2M={s['f3_b2m_pages']}p/{s['f3_b2m_shapes']}sh/{s['f3_b2m_len_pt']}pt | "
            f"F3_M2B={s['f3_m2b_pages']}p/{s['f3_m2b_shapes']}sh/{s['f3_m2b_len_pt']}pt | "
            f"F4_fcls={s['f4_fcls_sync_pages']}p/{s['f4_fcls_sync_shapes']}sh, inst=+{s['f4_inst_added']}/-{s['f4_inst_removed']} | "
            f"dLines={s['delta_lines']:+d}, dFits={s['delta_fittings']:+d}"
        )

    if log_json is not None:
        log_json.parent.mkdir(parents=True, exist_ok=True)
        log_json.write_text(json.dumps({"summary": summary, "pages": page_logs}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed change log to {log_json}")

    if zip_out is not None:
        t_z = time.time()
        zip_tmp = zip_out.with_suffix(".tmp.zip")
        with zipfile.ZipFile(zip_tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # Put JSON files first, then sorted NPZs (matches openstroke_fire3_v4_data.zip layout!)
            for fn in ("folds.json", "folds_gt12.json", "manifest.json"):
                zf.write(dst_dir / fn, f"{dst_dir.name}/{fn}")
            for f in sorted(dst_dir.glob("*.npz")):
                if ".tmp." not in f.name:
                    zf.write(f, f"{dst_dir.name}/{f.name}")
        zip_tmp.replace(zip_out)
        print(f"Packaged {zip_out} ({zip_out.stat().st_size / 1e6:.1f} MB, root='{dst_dir.name}/') in {time.time()-t_z:.1f}s")

    return {"summary": summary, "pages": page_logs}


def main():
    ap = argparse.ArgumentParser(description="Build cleaned FIRE 3-class dataset v5 from frozen v4.")
    ap.add_argument("--src", type=Path, default=ROOT / "datasets/fire_3cls_v4")
    ap.add_argument("--dst", type=Path, default=ROOT / "datasets/fire_3cls_v5")
    ap.add_argument("--zip", dest="zip_out", type=Path, default=ROOT / "datasets/openstroke_fire3_v5_data.zip")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    build(args.src, args.dst, None if args.no_zip else args.zip_out, args.log)


if __name__ == "__main__":
    main()
