"""Bit-exact parity tests for v0.60.7 CPU DataLoader optimizations (zero accuracy loss)."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

import openstroke.data as od
from openstroke.models.openstroke2 import (
    _near_pts_exp,
    compute_graph_topo,
)


def _make_page(n: int = 300, seed: int = 0) -> od.Page:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, od.N_FEATURES), dtype=np.float32)
    xy = rng.uniform(0.0, 800.0, size=(n, 2)).astype(np.float64)
    # Mix of straight and curved stroked shapes + fills
    ang = rng.uniform(0, np.pi, size=n)
    L = rng.uniform(5.0, 40.0, size=n)
    t = (np.arange(16, dtype=np.float64) + 0.5) / 16.0 - 0.5
    pts = np.zeros((n, 16, 2), dtype=np.float32)
    for i in range(n):
        dx, dy = L[i] * np.cos(ang[i]), L[i] * np.sin(ang[i])
        pts[i, :, 0] = (t * dx).astype(np.float32)
        pts[i, :, 1] = (t * dy).astype(np.float32)
        if i % 3 == 0:  # bent L-shape polyline
            pts[i, 8:, 0] += float(rng.uniform(2.0, 8.0))
            pts[i, 8:, 1] -= float(rng.uniform(2.0, 8.0))
    x[:, od._I["log_len"]] = np.log1p(L).astype(np.float32)
    x[:, od._I["log_bbox_w"]] = np.log1p(np.abs(L * np.cos(ang))).astype(np.float32)
    x[:, od._I["log_bbox_h"]] = np.log1p(np.abs(L * np.sin(ang))).astype(np.float32)
    x[:, od._I["log_bbox_diag"]] = np.log1p(L).astype(np.float32)
    x[:, od._I["frac_l"]] = 1.0
    x[:, od.TYPE_COLS[0]] = 1.0
    x[:, od.HAS_STROKE] = 1.0
    x[n // 2 :, od.HAS_FILL] = 1.0
    x[:, od.LOG_WIDTH] = rng.choice([0.5, 1.2, 2.0], size=n).astype(np.float32)
    pal = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 1.0]], dtype=np.float32)
    x[:, od.STROKE] = pal[rng.integers(0, len(pal), size=n)]
    # Random unsorted edges with trunk + contact bits
    e_u = rng.integers(0, n, size=n * 4, dtype=np.int64)
    e_v = rng.integers(0, n, size=n * 4, dtype=np.int64)
    keep = e_u != e_v
    edges = np.stack([e_u[keep], e_v[keep]], axis=1)
    ekind = rng.choice([1, 2, 4, 8, 16, 17, 48, 50], size=len(edges)).astype(np.int64)
    return od.Page(
        stem=f"synth_{seed}",
        mode="hvac",
        x=x,
        xy=xy,
        pts=pts,
        layer=np.zeros(n, dtype=np.int64),
        label=(rng.random(n) < 0.25).astype(np.uint8),
        length=L.astype(np.float32),
        index=np.arange(n, dtype=np.int64),
        ylayer=np.zeros(n, dtype=np.float32),
        lw=np.ones(n, dtype=np.float32),
        style=od.style_ids(x),
        edges=edges,
        ekind=ekind,
    )


def test_window_edges_sorted_cache_parity_and_invalidation():
    p = _make_page(400, seed=1)
    e_orig = p.edges.copy()
    k_orig = p.ekind.copy()
    for start, stop in [(0, 400), (50, 220), (200, 399), (390, 400)]:
        got = od.window_edges(p, start, stop)
        m = (e_orig[:, 0] >= start) & (e_orig[:, 0] < stop) & (e_orig[:, 1] >= start) & (e_orig[:, 1] < stop)
        ref_e, ref_k = e_orig[m], k_orig[m]
        assert len(got["edges"]) == len(ref_e)
        if len(ref_e):
            gk = (got["edges"][:, 0].astype(np.int64) * 10000 + got["edges"][:, 1].astype(np.int64)) * 1000 + got["ekind"].astype(np.int64)
            rk = (ref_e[:, 0].astype(np.int64) * 10000 + ref_e[:, 1].astype(np.int64)) * 1000 + ref_k.astype(np.int64)
            go, ro = np.argsort(gk, kind="stable"), np.argsort(rk, kind="stable")
            assert np.array_equal(got["edges"][go], ref_e[ro])
            assert np.array_equal(got["ekind"][go], ref_k[ro])
    # Mutating p.edges in-place via reassignment must invalidate the lazy sorted cache
    p.edges = np.array([[5, 10], [10, 15]], dtype=np.int64)
    p.ekind = np.array([1, 2], dtype=np.int64)
    got2 = od.window_edges(p, 0, 20)
    assert np.array_equal(got2["edges"], np.array([[5, 10], [10, 15]], dtype=np.int32))
    assert np.array_equal(got2["ekind"], np.array([1, 2], dtype=np.uint8))


def test_style_ids_int64_lexicographic_parity():
    p = _make_page(500, seed=2)
    x = p.x.copy()
    # Reference using exact float tuple unique
    sf = np.round(x[:, od.STROKE + od.FILL], 3)
    lw = np.round(x[:, od.LOG_WIDTH], 3)
    hsf = x[:, [od.HAS_STROKE, od.HAS_FILL]]
    tc = x[:, od.TYPE_COLS]
    key = np.concatenate([sf, hsf, lw[:, None], tc], axis=1)
    _, ref = np.unique(key, axis=0, return_inverse=True)
    got = od.style_ids(x)
    assert np.array_equal(got, ref.reshape(-1))


def test_fill_nb_features_fast_exact_including_gt50_fallback():
    rng = np.random.default_rng(3)
    n_base = 6000
    base_xy = rng.uniform(0.0, 500.0, size=(n_base, 2))
    # Include both dense queries and one far outlier (>50 pt from everything!)
    q_xy = np.vstack([rng.uniform(50.0, 450.0, size=(80, 2)), np.array([[900.0, 900.0]])])
    all_xy = np.vstack([base_xy, q_xy])
    all_layer = rng.integers(0, 4, size=len(all_xy), dtype=np.int64)
    all_style = rng.integers(0, 6, size=len(all_xy), dtype=np.int64)
    all_len = rng.uniform(1.0, 50.0, size=len(all_xy)).astype(np.float32)
    out = {"xy": all_xy, "layer": all_layer, "style": all_style, "length": all_len}

    new_x = np.zeros((len(q_xy), od.N_FEATURES), dtype=np.float32)
    od._fill_nb_features_fast(new_x, out, q_xy, all_layer[-len(q_xy) :], all_style[-len(q_xy) :])

    # Reference brute-force full cKDTree
    tree = cKDTree(all_xy)
    nb10 = np.maximum(np.asarray(tree.query_ball_point(q_xy, r=10.0, return_length=True), dtype=np.float64) - 1.0, 0.0)
    dq, jq = tree.query(q_xy, k=17)
    nn = dq[:, 1]
    jj = jq[:, 1:]
    within = dq[:, 1:] <= 50.0
    cnt = within.sum(axis=1)
    safe = np.maximum(cnt, 1)
    same_l = ((all_layer[jj] == all_layer[-len(q_xy) :][:, None]) & within).sum(axis=1) / safe
    same_s = ((all_style[jj] == all_style[-len(q_xy) :][:, None]) & within).sum(axis=1) / safe
    nb_len = (np.log1p(all_len.astype(np.float64)[jj]) * within).sum(axis=1) / safe

    np.testing.assert_allclose(new_x[:, od._I["nb10_log"]], np.log1p(nb10), atol=1e-6)
    np.testing.assert_allclose(new_x[:, od._I["nb50_log"]], np.log1p(cnt), atol=1e-6)
    np.testing.assert_allclose(new_x[:, od._I["nb50_same_layer"]], same_l, atol=1e-6)
    np.testing.assert_allclose(new_x[:, od._I["nb50_same_style"]], same_s, atol=1e-6)
    np.testing.assert_allclose(new_x[:, od._I["nb50_mean_log_len"]], nb_len, atol=1e-6)
    np.testing.assert_allclose(new_x[:, od._I["nn_dist_log"]], np.log1p(nn), atol=1e-6)


def test_near_pts_exp_exact_small_and_large():
    rng = np.random.default_rng(4)
    xy_m = rng.uniform(0.0, 1200.0, size=(8000, 2))
    for n_src in (1, 5, 8, 500):
        pts_src = np.vstack([rng.uniform(0.0, 1200.0, size=(n_src, 2)), rng.uniform(0.0, 1200.0, size=(1, 2))])[:n_src]
        got = _near_pts_exp(pts_src, xy_m, radius=40.0, tau=8.0)
        tree = cKDTree(np.unique(pts_src, axis=0), balanced_tree=False)
        d_ref, _ = tree.query(xy_m, distance_upper_bound=40.0, workers=1)
        ref = np.where(np.isfinite(d_ref), np.exp(-d_ref / 8.0), 0.0).astype(np.float32)
        np.testing.assert_allclose(got, ref, atol=1e-6)


def test_collate_active_edges_topo_parity():
    pages = [_make_page(260, seed=10 + i) for i in range(4)]
    wins = [od.window(p, 0, 260) for p in pages]
    for mode in ("v1", "v2", "v3", "fire", "uni"):
        b_pad = od.collate(wins, topo_mode=None)
        ref = compute_graph_topo(b_pad, mode)
        b_act = od.collate(wins, topo_mode=mode)
        torch.testing.assert_close(b_act["topo_feat"], ref, atol=0.0, rtol=0.0)


def test_ribbonize_and_dashize_smoke_and_finiteness():
    p = _make_page(400, seed=20)
    w = od.window(p, 0, 400)
    wr = od.ribbonize_window(w, np.random.default_rng(5))
    assert np.isfinite(wr["x"]).all() and np.isfinite(wr["pts"]).all()
    wd = od.dashize_window(w, np.random.default_rng(6))
    assert np.isfinite(wd["x"]).all() and np.isfinite(wd["pts"]).all()
    assert len(wd["x"]) == len(wd["xy"]) == len(wd["pts"]) == len(wd["pos"])
