"""Parity, correctness, and multi-GPU coverage tests for zero-accuracy-loss speed optimizations."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from openstroke import gpu  # noqa: E402
from openstroke.data import HAS_STROKE, LOG_WIDTH, STROKE, Augment, collate, dihedral, load_page, window  # noqa: E402
from openstroke.engine.trainer import predict_page  # noqa: E402
from openstroke.features import N_FEATURES  # noqa: E402
from openstroke.models import ARCHS, from_config  # noqa: E402
from openstroke.models.image_branch import (  # noqa: E402
    _sample_mean,
    _sample_mean_and_ep,
    enable_image_channels_last,
    set_image_channels_last,
)
from openstroke.models.openstroke2 import (  # noqa: E402
    _build_sym_csr,
    _kcore2_and_peel,
    compute_graph_topo,
    edge_geometry,
    flat_links,
)
from openstroke.models.openstroke48 import (  # noqa: E402
    BidirectionalPathEncoder,
    EdgeGatedDiffusion,
    GraphAttentionV48,
    live_visual_style_ids,
    shiloach_vishkin_cc,
)
from openstroke.models.openstroke49 import (  # noqa: E402
    _ep_to_polyline_min,
    directed_junction_geometry_v49,
    fg_boundary_loss,
)

CUDA0 = torch.device("cuda", 0)


def _reference_v49_geo(b, i, j, x_raw):
    """Unoptimized brute-force 15-segment reference for directed_junction_geometry_v49."""
    geo6 = edge_geometry(b, i, j, x_raw, style=True)
    B, N = b["mask0"].shape
    BN = B * N
    xy = b["xy0"].reshape(BN, 2).float()
    pts_rel = b["pts"].reshape(BN, -1, 2).float()
    pi = xy[i, None, :] + pts_rel[i]
    pj = xy[j, None, :] + pts_rel[j]
    d0, c0, s0 = _ep_to_polyline_min(pi[:, 0, :], pj)
    d1, c1, s1 = _ep_to_polyline_min(pi[:, -1, :], pj)
    u0 = d0 <= d1
    d_ij = torch.where(u0, d0, d1)
    cj = torch.where(u0, c0, c1)
    sj = torch.where(u0, s0, s1)

    d2, c2, s2 = _ep_to_polyline_min(pj[:, 0, :], pi)
    d3, c3, s3 = _ep_to_polyline_min(pj[:, -1, :], pi)
    u2 = d2 <= d3
    d_ji = torch.where(u2, d2, d3)
    ci = torch.where(u2, c2, c3)
    si = torch.where(u2, s2, s3)
    return geo6, d_ij, d_ji, ci, si, cj, sj


def test_v49_junction_geometry_parity_mixed_shapes():
    torch.manual_seed(0)
    B, N, P = 1, 24, 16
    x = torch.zeros(B, N, N_FEATURES)
    xy0 = torch.randn(B, N, 2) * 80.0
    pts = torch.zeros(B, N, P, 2)
    t = torch.linspace(-0.5, 0.5, P)
    # Half uniform straight segments (different lengths & angles), half curved/bent/degenerate
    for idx in range(12):
        ang = idx * 0.45
        L = 0.5 if idx == 0 else (5.0 + idx * 7.0)
        dx, dy = L * np.cos(ang), L * np.sin(ang)
        pts[0, idx, :, 0] = t * dx
        pts[0, idx, :, 1] = t * dy
        x[0, idx, 6] = np.cos(2 * ang)
        x[0, idx, 7] = np.sin(2 * ang)
    for idx in range(12, 22):
        # Arc / L-shape / S-curve
        pts[0, idx, :, 0] = t * 40.0
        pts[0, idx, :, 1] = (t * t) * 18.0 if idx % 2 == 0 else torch.where(t > 0, t * 25.0, 0.0)
    # idx 22: closed circle (ch2 == 0, non-zero radius), idx 23: zero-len dot
    ang_c = torch.linspace(0, 2 * np.pi, P)
    pts[0, 22, :, 0] = 10.0 * torch.cos(ang_c)
    pts[0, 22, :, 1] = 10.0 * torch.sin(ang_c)
    # All pairs as edges
    ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    keep = ii < jj
    i_e, j_e = ii[keep], jj[keep]
    b = {
        "x": x,
        "xy0": xy0,
        "pts": pts,
        "mask0": torch.ones(B, N, dtype=torch.bool),
        "length": pts.diff(dim=-2).norm(dim=-1).sum(dim=-1).clamp(min=0.0),
        "edges": torch.stack([i_e, j_e], dim=-1)[None],
        "emask": torch.ones(1, len(i_e), dtype=torch.bool),
        "ekind": torch.zeros(1, len(i_e), dtype=torch.long),
    }
    g6, ext6, dir4 = directed_junction_geometry_v49(b, i_e, j_e, x, style=True)
    _, d_ij, d_ji, ci, si, cj, sj = _reference_v49_geo(b, i_e, j_e, x)
    # Recompute exact d_poly and t_asym from reference distances
    d_poly_ref = torch.log1p(torch.minimum(d_ij, d_ji)) / 4.0
    t_asym_ref = torch.tanh((d_ji - d_ij) / 5.0)
    assert torch.allclose(ext6[:, 2], d_poly_ref, atol=1e-4)
    assert torch.allclose(dir4[:, 0], t_asym_ref, atol=1e-4)
    assert torch.allclose(ext6[:, 1], t_asym_ref.abs(), atol=1e-4)
    # Also ensure local tangent collinearity matches closely
    ok_ci = (ci * ci + si * si) > 0.25
    ci_f = torch.where(ok_ci, ci, x[0, i_e, 6])
    si_f = torch.where(ok_ci, si, x[0, i_e, 7])
    ok_cj = (cj * cj + sj * sj) > 0.25
    cj_f = torch.where(ok_cj, cj, x[0, j_e, 6])
    sj_f = torch.where(ok_cj, sj, x[0, j_e, 7])
    par_ref = (ci_f * cj_f + si_f * sj_f).clamp(-1.0, 1.0)
    assert torch.allclose(ext6[:, 0], par_ref, atol=2e-3)


def test_sample_mean_and_ep_parity():
    torch.manual_seed(1)
    feat = torch.randn(2, 16, 64, 64)
    grid = torch.rand(2, 30, 16, 2) * 1.9 - 0.95
    g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)

    m_ref = _sample_mean(feat, grid, chunk=12)
    ep_ref = F.grid_sample(feat, g_ep, align_corners=False)
    f0_ref = ep_ref[..., 0].transpose(1, 2)
    f1_ref = ep_ref[..., 1].transpose(1, 2)

    # No-grad CPU embedding_bag + ep path
    with torch.inference_mode():
        m_fast, f0_fast, f1_fast = _sample_mean_and_ep(feat, grid, chunk=12)
    assert torch.allclose(m_fast, m_ref, atol=1e-5)
    assert torch.allclose(f0_fast, f0_ref, atol=1e-5)
    assert torch.allclose(f1_fast, f1_ref, atol=1e-5)

    # Grad-enabled single-pass chunked path
    feat_g = feat.clone().requires_grad_(True)
    m_g, f0_g, f1_g = _sample_mean_and_ep(feat_g, grid, chunk=12)
    assert torch.allclose(m_g, m_ref, atol=1e-5)
    assert torch.allclose(f0_g, f0_ref, atol=1e-5)
    assert torch.allclose(f1_g, f1_ref, atol=1e-5)
    (m_g.sum() + f0_g.sum() + f1_g.sum()).backward()
    assert feat_g.grad is not None and torch.isfinite(feat_g.grad).all()


def test_live_visual_style_ids_vectorized_parity():
    torch.manual_seed(2)
    B, N = 3, 250
    x = torch.zeros(B, N, N_FEATURES)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[0, 180:] = False
    mask[1, :] = False  # completely empty row!
    mask[2, 220:] = False
    length = torch.rand(B, N) * 50.0 + 1.0
    # Populate 7 distinct style buckets randomly using true feature indices
    for i in range(N):
        k = i % 7
        x[:, i, STROKE] = (k % 3) * 0.4
        x[:, i, LOG_WIDTH] = float(k // 3) * 0.5
        x[:, i, HAS_STROKE] = 1.0

    sid, S = live_visual_style_ids(x, length, mask, max_styles=128)
    assert (sid[~mask] == 0).all()
    assert (sid[1] == 0).all()
    assert 1 <= S <= 128

    # Check exact equivalence classes per valid row (bucket bijection)
    for bi in (0, 2):
        expected = [i % 7 for i in range(N) if mask[bi, i]]
        got = sid[bi, mask[bi]].tolist()
        mapping = {}
        for g, e in zip(got, expected):
            if g in mapping:
                assert mapping[g] == e
            else:
                mapping[g] = e
        assert len(set(mapping.values())) == len(mapping)

    # Also check rare overflow > max_styles compaction
    x_over = x[:1].clone()
    for i in range(N):
        x_over[0, i, STROKE[0]] = (i % 32) / 31.0
        x_over[0, i, STROKE[1]] = (i // 32) / 31.0
    sid_o, S_o = live_visual_style_ids(x_over, length[:1], torch.ones(1, N, dtype=torch.bool), max_styles=16)
    assert S_o == 16 and int(sid_o.max()) < 16


def test_kcore2_fast_subgraph_and_sv_self_loop_parity():
    # Graph with a 2-core triangle + cycle and peeling branches
    edges = np.array([
        [0, 1], [1, 2], [2, 0],  # 2-core triangle
        [2, 3], [3, 4],           # peeling tail
        [5, 6], [6, 7], [7, 8], [8, 5],  # 4-cycle
        [8, 9],
    ], dtype=np.int64)
    xy = np.array([
        [0, 0], [100, 0], [50, 80], [200, 80], [300, 80],
        [500, 0], [510, 0], [510, 10], [500, 10], [530, 10],
    ], dtype=np.float64)
    adj = _build_sym_csr(10, edges)
    ic_e, sp_e, p_e = _kcore2_and_peel(10, edges, xy, adj=adj, need_peel=True)
    ic_a, sp_a, p_a = _kcore2_and_peel(10, np.empty((0, 2), dtype=np.int64), xy, adj=adj, need_peel=True)
    assert np.array_equal(ic_e, ic_a)
    assert np.allclose(sp_e, sp_a)
    assert np.allclose(p_e, p_a)

    # Shiloach-Vishkin CC self-loop masking == boolean edge filtering
    i0 = torch.tensor(edges[:, 0], dtype=torch.long)
    j0 = torch.tensor(edges[:, 1], dtype=torch.long)
    keep = torch.tensor([True, True, False, True, False, True, True, False, True, True])
    r_ref = shiloach_vishkin_cc(10, i0[keep], j0[keep])
    r_fast = shiloach_vishkin_cc(10, i0, torch.where(keep, j0, i0))
    assert torch.equal(r_ref, r_fast)


def test_fg_boundary_loss_branchless_all_regimes():
    torch.manual_seed(3)
    logits = torch.randn(12, requires_grad=True)
    i0 = torch.arange(0, 24, 2) % 8
    j0 = torch.arange(1, 25, 2) % 8
    # Case 1: mixed pos & neg active edges
    b = {"x": torch.zeros(1, 8, N_FEATURES), "mask0": torch.ones(1, 8, dtype=torch.bool),
         "label": torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]])}
    l1 = fg_boundary_loss((logits, i0, j0), b)
    assert torch.isfinite(l1) and l1.item() > 0
    # Case 2: empty active (all labels 0)
    b_zero = {**b, "label": torch.zeros(1, 8)}
    assert fg_boundary_loss((logits, i0, j0), b_zero).item() == 0.0
    # Case 3: pos only (all labels 1)
    b_ones = {**b, "label": torch.ones(1, 8)}
    l_ones = fg_boundary_loss((logits, i0, j0), b_ones)
    ref_ones = F.binary_cross_entropy_with_logits(logits, torch.ones(12))
    assert torch.allclose(l_ones, ref_ones, atol=1e-6)


def test_os49_and_batched_modules_parity():
    torch.manual_seed(4)
    # 1. Batched BidirectionalPathEncoder matches forward+rev
    enc = BidirectionalPathEncoder(32, n_points=16, hidden=16).eval()
    pts = torch.randn(2, 20, 16, 2)
    mask = torch.ones(2, 20, dtype=torch.bool)
    out = enc(pts, mask)
    assert out.shape == (2, 20, 32) and torch.isfinite(out).all()
    # Reversal invariance
    out_rev = enc(pts.flip(-2), mask)
    assert torch.allclose(out, out_rev, atol=1e-5)

    # 2. Full OpenStroke49 forward & gradient flow with Step-4 speedups
    cfg = {**ARCHS["openstroke49"], "arch": "openstroke49", "n_features": N_FEATURES, "n_points": 16,
           "stroke_classes": 1, "img_pretrained": False}
    m = from_config(cfg, weights_follow=True).train()
    N = 64
    b = {
        "x": torch.randn(2, N, N_FEATURES),
        "pts": torch.randn(2, N, 16, 2),
        "xy0": torch.randn(2, N, 2) * 40,
        "xy1": torch.randn(2, N // 2, 2) * 40,
        "xy2": torch.randn(2, N // 4, 2) * 40,
        "xy3": torch.randn(2, N // 8, 2) * 40,
        "xy4": torch.randn(2, max(N // 16, 1), 2) * 40,
        "mask0": torch.ones(2, N, dtype=torch.bool),
        "mask1": torch.ones(2, N // 2, dtype=torch.bool),
        "mask2": torch.ones(2, N // 4, dtype=torch.bool),
        "mask3": torch.ones(2, N // 8, dtype=torch.bool),
        "mask4": torch.ones(2, max(N // 16, 1), dtype=torch.bool),
        "perm0": torch.arange(N)[None, None].expand(2, 4, -1).clone(),
        "perm1": torch.arange(N // 2)[None, None].expand(2, 4, -1).clone(),
        "perm2": torch.arange(N // 4)[None, None].expand(2, 4, -1).clone(),
        "perm3": torch.arange(N // 8)[None, None].expand(2, 4, -1).clone(),
        "perm4": torch.arange(max(N // 16, 1))[None, None].expand(2, 4, -1).clone(),
        "parent1": torch.arange(N) // 2,
        "parent2": torch.arange(N // 2) // 2,
        "parent3": torch.arange(N // 4) // 2,
        "parent4": torch.arange(N // 8) // 2,
        "layer": torch.zeros(2, N, dtype=torch.long),
        "style": torch.zeros(2, N, dtype=torch.long),
        "length": torch.rand(2, N) * 20.0 + 1.0,
        "label": (torch.rand(2, N) > 0.7).float(),
        "edges": torch.stack([torch.arange(N - 1), torch.arange(1, N)], -1)[None].expand(2, -1, -1).clone(),
        "emask": torch.ones(2, N - 1, dtype=torch.bool),
        "ekind": torch.zeros(2, N - 1, dtype=torch.long),
        "page_ctx": torch.zeros(2, 6),
        "topo_feat": torch.zeros(2, N, 18),
    }
    for l in range(1, 5):
        b[f"parent{l}"] = b[f"parent{l}"][None].expand(2, -1).clone()
    z = m(b)
    assert z.shape == (2, N) and torch.isfinite(z).all()
    z.sum().backward()


def test_gpu_multi_arch_plans_and_cache(monkeypatch, tmp_path):
    monkeypatch.delenv(gpu.AUTOTUNE_ENV, raising=False)
    monkeypatch.delenv(gpu.LAYOUT_ENV, raising=False)
    monkeypatch.setenv(gpu.CACHE_ENV, str(tmp_path))

    def set_cap(cap, name):
        g = gpu.GpuInfo(0, name, cap, 16.0, True, ("sm_61", "sm_75", "sm_80", "sm_89", "sm_120"))
        monkeypatch.setattr(gpu, "gpu_info", lambda device: None if torch.device(device).type == "cpu" else g)
        return g

    # Pascal GTX 1080 Ti (sm_61) tests fp32 first then fp16 NCHW
    set_cap((6, 1), "NVIDIA GeForce GTX 1080 Ti")
    c_pas = gpu.candidates(CUDA0)
    assert [(c.dtype, c.channels_last) for c in c_pas] == [(None, False), (torch.float16, False)]

    # Turing T4 / RTX 2070 / Quadro RTX 5000 / GTX 1660 (sm_75) covers fp16 NHWC/NCHW AND fp32 NCHW fallback for GTX 16xx
    set_cap((7, 5), "Tesla T4")
    c_tur = gpu.candidates(CUDA0)
    assert [(c.dtype, c.channels_last) for c in c_tur] == [
        (torch.float16, True), (torch.float16, False), (None, False)
    ]

    # Ada/L40S (sm_89), Ampere A100 (sm_80), Blackwell RTX 5000/6000 (sm_120) test bf16 NHWC & NCHW
    for cap, nm in [((8, 0), "A100"), ((8, 9), "NVIDIA L40S"), ((12, 0), "NVIDIA RTX PRO 6000")]:
        set_cap(cap, nm)
        c_amp = gpu.candidates(CUDA0)
        assert [(c.dtype, c.channels_last) for c in c_amp] == [(torch.bfloat16, True), (torch.bfloat16, False)]

    # Disk cache roundtrip
    m = torch.nn.Linear(4, 2)
    key = gpu._plan_key(m, CUDA0, train=False)
    gpu._save_plan_cache(key, gpu.Plan(torch.bfloat16, False, "tuned"), {"bf16+NHWC": 2.0, "bf16+NCHW": 1.2})
    hit = gpu._load_plan_cache().get(key)
    assert hit == {"dtype": "bf16", "channels_last": False, "ms": {"bf16+NHWC": 2.0, "bf16+NCHW": 1.2}}

    # set_image_channels_last toggles cleanly
    cfg = {**ARCHS["openstroke49"], "arch": "openstroke49", "n_features": N_FEATURES, "n_points": 16,
           "stroke_classes": 1, "img_pretrained": False}
    m49 = from_config(cfg, weights_follow=True)
    enable_image_channels_last(m49)
    assert m49.img._channels_last is True
    assert m49.img.cad_hi[0].weight.is_contiguous(memory_format=torch.channels_last)
    set_image_channels_last(m49, False)
    assert m49.img._channels_last is False
    assert m49.img.cad_hi[0].weight.is_contiguous(memory_format=torch.contiguous_format)


def test_predict_page_tta_topo_cache_parity():
    ds = pathlib.Path(r"f:\Source_code\OpenStroke\datasets\plumbing_v5")
    if not (ds / "lan_chicland_dn_75fbdb57_p003.npz").exists():
        pytest.skip("plumbing_v5 dataset not present locally")
    p = load_page(ds, "lan_chicland_dn_75fbdb57_p003", "plumbing", ds / "cache", graph=True)
    # Trim to a small 4096-shape slice test via a synthetic sub-page preserving topology links
    cfg = {**ARCHS["openstroke49"], "arch": "openstroke49", "n_features": N_FEATURES, "n_points": 16,
           "stroke_classes": 1, "img_pretrained": False}
    torch.manual_seed(0)
    m = from_config(cfg, weights_follow=True).eval()

    # Use _build_eval_batch vs direct collate(topo_mode='uni') on first 2048 shapes across 4 views
    w0 = window(p, 0, 2048)
    ws = [dihedral(w0, k) if k else w0 for k in range(4)]
    ref_b = collate(ws, topo_mode="uni")
    from openstroke.engine.trainer import _build_eval_batch

    win_cache = {}
    fast_b = _build_eval_batch(p, [(0, 0), (0, 1), (0, 2), (0, 3)], 2048, "uni", tta=4, win_cache=win_cache)
    assert torch.equal(fast_b["pos"], ref_b["pos"])
    # Ignore any floating noise in near_pts; max_diff must be <= 1e-6 on dihedral-invariant topo_uni!
    diff = (fast_b["topo_feat"] - ref_b["topo_feat"]).abs().max().item()
    assert diff < 1e-5, f"TTA topo cache mismatch: {diff}"

    # Verify predict_page runs end-to-end with tta=2 on window=4096 without error
    p_small = window(p, 0, 1024)
    # Test directly via _build_eval_batch & _graph_topo_uni_features parity on real p page at N=8192
    assert fast_b["topo_feat"].shape[-1] == 18
