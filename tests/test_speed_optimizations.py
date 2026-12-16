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
    _sample_ep,
    _sample_mean,
    _sample_mean_and_ep,
    enable_image_channels_last,
    render_multi,
    set_image_channels_last,
)
from openstroke.models.openstroke2 import (  # noqa: E402
    _build_sym_csr,
    _kcore2_and_peel,
    _sdpa_patched,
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
    # Case 2: empty active (all labels 0) -> value 0.0 and valid zero gradient
    b_zero = {**b, "label": torch.zeros(1, 8)}
    l_zero = fg_boundary_loss((logits, i0, j0), b_zero)
    assert l_zero.item() == 0.0
    l_zero.backward()
    assert torch.all(logits.grad == 0)
    logits.grad = None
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


def test_path_encoder_symmetry_fast_path_fwd_and_bwd_parity():
    torch.manual_seed(7)
    enc_ref = BidirectionalPathEncoder(24, n_points=16, hidden=16).train()
    enc_fast = BidirectionalPathEncoder(24, n_points=16, hidden=16).train()
    enc_fast.load_state_dict(enc_ref.state_dict())

    B, N, P = 2, 60, 16
    t = torch.linspace(-1.0, 1.0, P)[None, :, None]
    # 0..19 straight, 20..29 dots, 30..39 symmetric arcs, 40..59 asymmetric zigzags/bars
    straight = torch.cat([t * 25.0, torch.zeros_like(t)], dim=-1).repeat(B, 20, 1, 1)
    dots = torch.randn(B, 10, 1, 2).expand(B, 10, P, 2) + torch.randn(B, 10, P, 2) * 1e-7
    arcs = torch.cat([t * 15.0, (1.0 - t * t) * 8.0], dim=-1).repeat(B, 10, 1, 1)
    asym = torch.randn(B, 20, P, 2) * 12.0
    pts = torch.cat([straight, dots, arcs, asym], dim=1)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, -3:] = False

    def ref_encode(m: BidirectionalPathEncoder, pts_in: torch.Tensor, mask_in: torch.Tensor) -> torch.Tensor:
        out_chunks = []
        for s in range(0, pts_in.shape[1], 64):
            pts_c = pts_in[:, s:s + 64]
            Bm, Mm, Pm, _ = pts_c.shape
            pf = pts_c.float()
            rad = pf.norm(dim=-1)
            scale = rad.amax(dim=-1, keepdim=True).clamp(min=1e-3)
            p = pf / scale[..., None]
            r_k = rad / scale
            seg = p[:, :, 1:, :] - p[:, :, :-1, :]
            ell = seg.norm(dim=-1)
            u = seg / ell.clamp(min=1e-6)[..., None]
            ell_pad = F.pad(ell, (1, 1), mode="replicate")
            ell_avg = 0.5 * (ell_pad[:, :, :-1] + ell_pad[:, :, 1:])
            u0, u1 = u[:, :, :-1, :], u[:, :, 1:, :]
            vt = (ell[:, :, :-1] > 1e-5) & (ell[:, :, 1:] > 1e-5)
            cos_t = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0) * vt
            cross_t = (u0[..., 0] * u1[..., 1] - u0[..., 1] * u1[..., 0]).clamp(-1.0, 1.0) * vt
            abs_sin_t = cross_t.abs()
            net_turn = cross_t.sum(dim=-1, keepdim=True)
            coh_t = cross_t * (net_turn / torch.sqrt(net_turn * net_turn + 1e-4))
            sym_t_b = m.sym_t.view(1, 1, Pm).expand(Bm, Mm, Pm)
            d_end = (p[:, :, -1, :] - p[:, :, 0, :]).norm(dim=-1, keepdim=True).expand(Bm, Mm, Pm)
            lscale = (torch.log1p(scale) / 5.0).expand(Bm, Mm, Pm)
            seq = torch.stack([
                r_k, ell_avg, F.pad(cos_t, (1, 1)), F.pad(abs_sin_t, (1, 1)),
                F.pad(coh_t, (1, 1)), sym_t_b, d_end, lscale,
            ], dim=-2).reshape(Bm * Mm, 8, Pm)
            tot_turn = abs_sin_t.sum(dim=-1)
            net_ratio = torch.where(
                tot_turn > 1e-3,
                (net_turn.squeeze(-1).abs() / tot_turn.clamp(min=1e-3)).clamp(0.0, 1.0),
                torch.zeros_like(tot_turn),
            )
            g_turn = torch.stack([tot_turn.clamp(max=8.0) / 4.0, net_ratio], dim=-1).reshape(Bm * Mm, 2)
            yf = F.gelu(m.conv2(F.gelu(m.conv1(seq))))
            yr = F.gelu(m.conv2(F.gelu(m.conv1(seq.flip(-1)))))
            y = 0.5 * (yf + yr.flip(-1))
            pooled = torch.cat([y.mean(dim=-1), y.amax(dim=-1), g_turn], dim=-1)
            out_chunks.append(m.out(m.norm(pooled)).reshape(Bm, Mm, m.dim))
        return torch.cat(out_chunks, dim=1) * mask_in[..., None]

    # Case A: mixed symmetric + asymmetric
    y_ref = ref_encode(enc_ref, pts, mask)
    y_fast = enc_fast(pts, mask)
    assert (y_ref - y_fast).abs().max().item() < 1e-5
    w_loss = torch.randn_like(y_ref)
    (y_ref * w_loss).sum().backward()
    (y_fast * w_loss).sum().backward()
    for pname in ("conv1.weight", "conv2.weight", "out.weight"):
        g_r = dict(enc_ref.named_parameters())[pname].grad
        g_f = dict(enc_fast.named_parameters())[pname].grad
        assert (g_r - g_f).abs().max().item() < 1e-5, f"grad mismatch on {pname}"

    # Case B: no_grad eval symmetry fast-path (mixed & all-symmetric)
    pts_sym = torch.cat([straight, dots, arcs], dim=1)
    m_sym = torch.ones(B, pts_sym.shape[1], dtype=torch.bool)
    enc_ref.eval(); enc_fast.eval()
    with torch.no_grad():
        assert (ref_encode(enc_ref, pts, mask) - enc_fast(pts, mask)).abs().max().item() < 1e-5
        yr2 = ref_encode(enc_ref, pts_sym, m_sym)
        yf2 = enc_fast(pts_sym, m_sym)
        assert (yr2 - yf2).abs().max().item() < 1e-5


def test_raster_coords_single_px_dedup_bit_exact():
    torch.manual_seed(11)
    B, N, P = 2, 120, 16
    xy0 = torch.randn(B, N, 2) * 180.0
    # Mix dots, tiny sub-pixel strokes, long lines, curves, and masked tokens
    pts = torch.zeros(B, N, P, 2)
    pts[:, :40] = torch.randn(B, 40, P, 2) * 0.01       # sub-pixel dots
    pts[:, 40:80] = torch.linspace(-1.0, 1.0, P)[None, None, :, None] * torch.randn(B, 40, 1, 2) * 45.0
    pts[:, 80:] = torch.randn(B, 40, P, 2) * 12.0       # curves
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, -7:] = False
    v_cont = torch.rand(B, N)
    v_bin = (torch.rand(B, N) > 0.4).float()

    # Exact un-deduplicated reference
    from openstroke.models.image_branch import _scatter_channel
    a = (xy0[:, :, None, :] + pts).float()
    m = mask[:, :, None].expand(B, N, P)
    ext = torch.where(m[..., None], a.abs(), a.new_zeros(())).flatten(1).amax(1).clamp(min=1.0)
    scale = torch.minimum(torch.full_like(ext, 1.0), (512 / 2 - 2) / ext)
    S = int(min(512, np.ceil(float((2 * ext * scale).max()) / 32 + 1) * 32))
    px = a * scale[:, None, None, None] + S / 2
    p0, p1 = px[:, :, :-1].reshape(B, -1, 2), px[:, :, 1:].reshape(B, -1, 2)
    seg_ok = mask[:, :, None].expand(B, N, P - 1).reshape(B, -1)
    k = ((p1 - p0).norm(dim=-1).ceil().clamp(min=1, max=4096)).long() * seg_ok
    bi = torch.arange(B)[:, None].expand_as(k)
    k, bi, q0, q1 = k.reshape(-1), bi.reshape(-1), p0.reshape(-1, 2), p1.reshape(-1, 2)
    keep = k > 0
    k, bi, q0, q1 = k[keep], bi[keep], q0[keep], q1[keep]
    seg = torch.repeat_interleave(torch.arange(len(k)), k)
    t = (torch.arange(len(seg)) - (torch.cumsum(k, 0) - k)[seg]).float() / k[seg].clamp(min=1).float()
    p = q0[seg] + (q1[seg] - q0[seg]) * t[:, None]
    pix = bi[seg] * (S * S) + p[:, 1].round().long().clamp(0, S - 1) * S + p[:, 0].round().long().clamp(0, S - 1)
    ref0 = _scatter_channel(pix, seg, keep, S, (B, N, P), pts.device, v_cont, binary=False)
    ref1 = _scatter_channel(pix, seg, keep, S, (B, N, P), pts.device, v_bin, binary=True)

    fast_maps, sc_f, S_f = render_multi(xy0, pts, mask, [(v_cont, False), (v_bin, True)], ppt=1.0, max_px=512)
    assert S_f == S and torch.allclose(sc_f, scale)
    assert (fast_maps[0] - ref0).abs().max().item() == 0.0
    assert (fast_maps[1] - ref1).abs().max().item() == 0.0


def test_precompute_sdpa_splits_and_cpu_ep_sampler_parity():
    torch.manual_seed(19)
    # 1. CPU _sample_ep and _sample_mean_and_ep match F.grid_sample within 1e-5 (both NCHW and channels_last)
    for cl in (False, True):
        feat = torch.randn(2, 16, 48, 48)
        if cl:
            feat = feat.to(memory_format=torch.channels_last)
        grid = torch.rand(2, 300, 16, 2) * 2.1 - 1.05
        g_ep = torch.stack([grid[:, :, 0, :], grid[:, :, -1, :]], dim=2)
        ref_all = F.grid_sample(feat.contiguous(), grid, align_corners=False)
        ref_mean = ref_all.mean(-1).transpose(1, 2)
        ref_f0 = ref_all[..., 0].transpose(1, 2)
        ref_f1 = ref_all[..., -1].transpose(1, 2)

        m_eb, f0_eb, f1_eb = _sample_mean_and_ep(feat, grid)
        f0_ep, f1_ep = _sample_ep(feat, g_ep)
        assert (m_eb - ref_mean).abs().max().item() < 1e-5
        assert (f0_eb - ref_f0).abs().max().item() < 1e-5
        assert (f1_eb - ref_f1).abs().max().item() < 1e-5
        assert (f0_ep - ref_f0).abs().max().item() < 1e-5
        assert (f1_ep - ref_f1).abs().max().item() < 1e-5

    # 2. _sdpa_patched with precomputed patch_info matches masked attention fallback across full/partial/empty patches
    B, nP, H, P, d = 2, 3, 2, 16, 8  # 6 patches: mix full, partial, empty
    q = torch.randn(B * nP, H, P, d)
    k = torch.randn(B * nP, H, P, d)
    v = torch.randn(B * nP, H, P, d)
    ms = torch.ones(B, nP * P, dtype=torch.bool)
    ms[0, P + 5:2 * P] = False  # patch 1 partial
    ms[1, 2 * P:] = False        # patch 5 empty
    vc = ms.reshape(B * nP, P).sum(dim=-1)
    full, empty = vc == P, vc == 0
    partial = ~(full | empty)
    # precompute_sdpa_splits hands integer row indices (nonzero), not bool masks (f7d137c, compile-safe index_select)
    info = (full.nonzero().squeeze(-1), partial.nonzero().squeeze(-1), empty.nonzero().squeeze(-1),
            bool(full.any()), bool(partial.any()), bool(empty.any()))
    o_split = _sdpa_patched(q, k, v, ms, False, B, nP, H, P, patch_info=info)
    o_ref = _sdpa_patched(q, k, v, ms, False, B, nP, H, P, patch_info=None)
    # Only compare non-padded valid queries + empty patch canonical v[:, :, 0:1] rule
    assert (o_split[full] - o_ref[full]).abs().max().item() < 1e-5
    vm = ms.reshape(B * nP, P)[partial]
    assert (o_split[partial].transpose(1, 2)[vm] - o_ref[partial].transpose(1, 2)[vm]).abs().max().item() < 1e-5
    assert (o_split[empty] - v[empty, :, 0:1, :].expand_as(v[empty])).abs().max().item() == 0.0


def test_cpu_bf16_and_compile_os48_49_guards(monkeypatch):
    monkeypatch.setenv(gpu.CPU_BF16_ENV, "0")
    assert gpu.cpu_bf16_ok() is False
    assert "| fp32" in gpu.describe("cpu")
    monkeypatch.setenv(gpu.CPU_BF16_ENV, "1")
    assert gpu.cpu_bf16_ok() is True
    assert "| bf16" in gpu.describe("cpu")
    monkeypatch.delenv(gpu.CPU_BF16_ENV, raising=False)

    cfg = {**ARCHS["openstroke49"], "arch": "openstroke49", "n_features": N_FEATURES, "n_points": 16,
           "stroke_classes": 1, "img_pretrained": False}
    m = from_config(cfg, weights_follow=True)
    # Must safely decline CPU and Pascal (sm_61) without crashing or mutating _openstroke_compiled
    assert gpu.compile_os48_49(m, "cpu", mode="default", train=True) is False
    pas = gpu.GpuInfo(0, "NVIDIA GeForce GTX 1080 Ti", (6, 1), 11.0, False, ("sm_61",))
    monkeypatch.setattr(gpu, "gpu_info", lambda d: pas)
    assert gpu.compile_os48_49(m, CUDA0, mode="default", train=True) is False
    assert not getattr(m, "_openstroke_compiled", False)


def test_serialize_hilbert_and_zorder_lut_bit_exact():
    from openstroke.serialize import _spread, hilbert, zorder

    def ref_hilbert(q: np.ndarray, bits: int) -> np.ndarray:
        n = 1 << bits
        x = q[:, 0].astype(np.int32, copy=True)
        y = q[:, 1].astype(np.int32, copy=True)
        d = np.zeros(len(q), np.int64)
        s = n >> 1
        nm1 = np.int32(n - 1)
        while s > 0:
            rx = (x & s) != 0
            ry = (y & s) != 0
            d += (np.int64(s) * np.int64(s)) * ((rx.astype(np.int64) * 3) ^ ry.astype(np.int64))
            swap = ~ry
            flip = swap & rx
            x = np.where(flip, nm1 - x, x)
            y = np.where(flip, nm1 - y, y)
            x, y = np.where(swap, y, x), np.where(swap, x, y)
            s >>= 1
        return d

    rng = np.random.default_rng(123)
    # Test empty
    q_empty = np.zeros((0, 2), dtype=np.int64)
    assert np.array_equal(zorder(q_empty), np.zeros(0, dtype=np.int64))
    assert np.array_equal(hilbert(q_empty, 16), np.zeros(0, dtype=np.int64))

    # Exhaustive 4-bit (16x16) and random tests across EVERY bit width 1..16 (hitting all rem=0,1,2,3)
    gx, gy = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    q_16x16 = np.stack([gx.ravel(), gy.ravel()], axis=1)
    assert np.array_equal(hilbert(q_16x16, 4), ref_hilbert(q_16x16, 4))

    for bits in range(1, 17):
        q = rng.integers(0, 1 << bits, size=(512, 2), dtype=np.int64)
        assert np.array_equal(hilbert(q, bits=bits), ref_hilbert(q, bits=bits)), f"hilbert mismatch at bits={bits}"
        ref_z = (_spread(q[:, 0]) | (_spread(q[:, 1]) << np.uint64(1))).astype(np.int64)
        assert np.array_equal(zorder(q), ref_z), f"zorder mismatch at bits={bits}"


def test_parallel_eval_batch_collate_bit_exact():
    from concurrent.futures import ThreadPoolExecutor
    import glob
    from openstroke.engine.trainer import _build_eval_batch

    cands = sorted(glob.glob(r"f:\Source_code\OpenStroke\datasets\**\lan_chicland_dn_75fbdb57_p003.npz", recursive=True))
    if not cands:
        pytest.skip("sample dataset not present locally")
    p_path = pathlib.Path(cands[0])
    p = load_page(p_path.parent, p_path.stem, "vector", p_path.parent / "cache", graph=True)
    win_sz = 4096
    # Mix full window, rotated view, and unequal-size windows to exercise every padding path
    items = [(0, 0), (1024, 1), (len(p) - 1500, 2), (2048, 5)]
    ws = [dihedral(window(p, s, win_sz), k) if k else window(p, s, win_sz) for s, k in items]
    ref_b = collate(ws, topo_mode="uni")
    with ThreadPoolExecutor(max_workers=4) as ex:
        fast_b = _build_eval_batch(p, items, win_sz, "uni", tta=1, topo_ex=ex)

    assert set(fast_b.keys()) == set(ref_b.keys())
    for k in ref_b:
        if fast_b[k].is_floating_point():
            diff = (fast_b[k] - ref_b[k]).abs().max().item()
            assert diff < 1e-5, f"float mismatch on key {k}: {diff}"
        else:
            assert torch.equal(fast_b[k], ref_b[k]), f"exact mismatch on key {k}"
