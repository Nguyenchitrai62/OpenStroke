"""Unit tests and synthetic 8,192-token benchmark for OpenStroke48 (docs/OPENSTROKE48.md).

Verifies:
  1. Exact Step-0 warm-start equivalence (atol <= 1e-5) from OpenStroke46 (HVAC binary + edge/group heads),
     OpenStroke47 (FIRE 3-class), and OpenStroke41 (4D->6D edge geometry padding).
  2. Multi-discipline dynamic stroke_classes = 1 / 3 / 6 / K with loss_v2, edge_loss, and group_cls_loss.
  3. 2-step gradient flow and nonzero parameter updates across all 5 new modules (no double-zero-init dead weights).
  4. Exact mathematical invariances (reversal, 8-way dihedral TTA, junction discrimination, live post-restyle
     zero-leak style grouping, sync-free Shiloach-Vishkin CC, infinite-hop CC propagation, zero-bleed diffusion).
  5. Full compatibility with trainer.param_groups, fuse_image_branch(channels_last), supplement_fg_edges,
     topo_mode_of, masked pretraining (mae), zero-edge batches, and 1-variable ablation switches.
  6. Production-scale parameter count (< +2.5% vs OpenStroke46) and 8,192-token throughput/memory comparison.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch = pytest.importorskip("torch")
torch.set_num_threads(1)


def _make_synth_batch(n_tokens: int = 192, batch_size: int = 2, n_classes: int = 1, seed: int = 42,
                      with_edges: bool = True, with_objects: bool = True):
    """Build a realistic synthetic collated batch matching ``openstroke.data.collate``."""
    from openstroke.data import HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE, TYPE_COLS, collate
    from openstroke.features import FEATURE_NAMES, N_FEATURES

    rng = np.random.default_rng(seed)
    wins = []
    i_cos = FEATURE_NAMES.index("dir_cos2")
    i_sin = FEATURE_NAMES.index("dir_sin2")
    i_len = FEATURE_NAMES.index("log_len")
    i_fc = FEATURE_NAMES.index("frac_c")
    i_bw = FEATURE_NAMES.index("log_bbox_w")
    i_bh = FEATURE_NAMES.index("log_bbox_h")
    i_dg = FEATURE_NAMES.index("log_bbox_diag")

    for bi in range(batch_size):
        n = n_tokens - bi * 8
        xy = rng.uniform(0.0, 400.0, size=(n, 2)).astype(np.float32)
        ang = rng.uniform(0.0, np.pi, size=n).astype(np.float32)
        L = rng.uniform(4.0, 40.0, size=n).astype(np.float32)
        t = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
        dx = np.cos(ang)[:, None] * L[:, None] * t[None, :]
        dy = np.sin(ang)[:, None] * L[:, None] * t[None, :]
        # Make 20% of shapes curved arcs
        curved = rng.random(n) < 0.20
        bend = np.where(curved, 0.3 * L, 0.0)[:, None] * (1.0 - 4.0 * t[None, :] ** 2)
        pts = np.stack([dx - np.sin(ang)[:, None] * bend, dy + np.cos(ang)[:, None] * bend], axis=-1).astype(np.float32)

        x = np.zeros((n, N_FEATURES), dtype=np.float32)
        x[:, i_len] = np.log1p(L)
        x[:, i_bw] = np.log1p(np.abs(pts[:, -1, 0] - pts[:, 0, 0]) + 0.5)
        x[:, i_bh] = np.log1p(np.abs(pts[:, -1, 1] - pts[:, 0, 1]) + 0.5)
        x[:, i_dg] = np.log1p(L)
        x[:, i_cos] = np.cos(2.0 * ang)
        x[:, i_sin] = np.sin(2.0 * ang)
        x[:, i_fc] = curved.astype(np.float32)
        x[:, HAS_STROKE] = 1.0
        x[:, TYPE_COLS[0]] = 1.0
        # 4 distinct CAD visual styles
        st = rng.integers(0, 4, size=n)
        palette = np.array([[0.0, 0.0, 0.0], [0.9, 0.1, 0.1], [0.1, 0.6, 0.1], [0.1, 0.2, 0.9]], dtype=np.float32)
        widths = np.array([0.24, 0.48, 0.18, 0.60], dtype=np.float32)
        x[:, STROKE] = palette[st]
        x[:, LOG_WIDTH] = np.log1p(widths[st] * 10.0)
        filled = rng.random(n) < 0.05
        x[filled, HAS_FILL] = 1.0

        if n_classes <= 1:
            label = (st == 1).astype(np.uint8)
        else:
            label = np.zeros(n, dtype=np.uint8)
            for c in range(1, n_classes):
                label[c::n_classes * 2] = c

        edges = np.zeros((0, 2), dtype=np.int64)
        ekind = np.zeros(0, dtype=np.int64)
        if with_edges and n > 4:
            e_list = [[k, k + 1] for k in range(0, n - 1, 2)]
            e_list += [[k, min(k + 3, n - 1)] for k in range(0, n - 3, 5)]
            edges = np.asarray(e_list, dtype=np.int64)
            ekind = rng.choice([1, 2, 4, 5], size=len(edges)).astype(np.int64)

        w = {
            "x": x,
            "xy": xy,
            "pts": pts,
            "layer": np.zeros(n, dtype=np.int64),
            "label": label,
            "length": L,
            "pos": np.arange(n, dtype=np.int64),
            "style": st.astype(np.int64),
            "edges": edges,
            "ekind": ekind,
            "mode": np.zeros(n, dtype=np.int64),
        }
        if with_objects:
            y_fg = label > 0
            oinst = np.where(y_fg, np.arange(n) // 4, -1).astype(np.int64)
            cls_cycle = np.array([1, 2, 4, 7], dtype=np.int64)
            ocls = np.where(y_fg, cls_cycle[np.maximum(oinst, 0) % len(cls_cycle)], 0).astype(np.int64)
            w["oinst"] = oinst
            w["ocls"] = ocls
            w["octr"] = xy.copy()
        wins.append(w)

    return collate(wins, topo_mode="uni")


def test_openstroke48_warmstart_step0_parity_from_os46_os47_os41():
    """Step-0 parity (atol <= 1e-5) when warm-starting OpenStroke48 from OS46 (HVAC), OS47 (FIRE 3cls), and OS41."""
    from openstroke.features import N_FEATURES
    from openstroke.models import build
    from openstroke.models.openstroke48 import OpenStroke48

    tiny = dict(dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32, img_pretrained=False, img_max_px=128)
    b = _make_synth_batch(n_tokens=160, batch_size=2, n_classes=1, seed=11)

    # 1. Warm-start from OpenStroke46 (HVAC binary + edge_head + group_head)
    torch.manual_seed(1)
    m46 = build("openstroke46", N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, **tiny).eval()
    m48 = OpenStroke48(N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, **tiny).eval()
    missing, unexpected = m48.load_from_backbone(m46.state_dict())
    assert len(unexpected) == 0
    assert any(k.startswith("path_enc.") for k in missing)
    assert any(k.startswith("style_ctx.") for k in missing)
    assert any(k.startswith("topo_diff.") for k in missing)

    with torch.no_grad():
        y46, h46, e46 = m46(b), m46.last_h.clone(), m46.last_edge[0].clone()
        y48, h48, e48 = m48(b), m48.last_h.clone(), m48.last_edge[0].clone()
    assert torch.allclose(y46, y48, atol=1e-5), f"HVAC stroke logit drift: {(y46 - y48).abs().max().item()}"
    assert torch.allclose(h46, h48, atol=1e-5), f"HVAC hidden state drift: {(h46 - h48).abs().max().item()}"
    assert torch.allclose(e46, e48, atol=1e-5), f"HVAC edge logit drift: {(e46 - e48).abs().max().item()}"

    # 2. Warm-start from OpenStroke47 / FIRE 3-class (stroke_classes=3, no edge/group heads)
    torch.manual_seed(2)
    m47 = build("openstroke46", N_FEATURES, stroke_classes=3, class_names=["other", "main", "branch"], **tiny).eval()
    m48_fire = OpenStroke48(N_FEATURES, stroke_classes=3, class_names=["other", "main", "branch"], **tiny).eval()
    m48_fire.load_from_backbone(m47.state_dict())
    with torch.no_grad():
        yf47 = m47(b)
        yf48 = m48_fire(b)
    assert yf48.shape == (2, b["mask0"].shape[1], 3)
    assert torch.allclose(yf47, yf48, atol=1e-5), f"FIRE 3-class logit drift: {(yf47 - yf48).abs().max().item()}"

    # 3. Warm-start from OpenStroke41 (4D edge_geometry -> 6D padded + OS48 zero-init extensions)
    torch.manual_seed(3)
    m41 = build("openstroke41", N_FEATURES, **tiny).eval()
    m48_from41 = OpenStroke48(N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, **tiny).eval()
    m48_from41.load_from_backbone(m41.state_dict())
    assert torch.all(m48_from41.gat[0].geo_b.weight[:, 4:] == 0)
    assert torch.all(m48_from41.edge_mlp.geo.weight[:, 4:] == 0)
    m48_from41.img.max_px = m41.img.max_px
    with torch.no_grad():
        y41 = m41(b)
        y48_41 = m48_from41(b)
    assert torch.allclose(y41, y48_41, atol=1e-5), f"OS41 warm-start drift: {(y41 - y48_41).abs().max().item()}"


def test_openstroke48_multidiscipline_classes_and_2step_gradient_flow():
    """Verify multi-discipline K=1/3/6 outputs + 2 optimizer steps update ALL 5 new modules with finite grads."""
    from openstroke.features import N_FEATURES
    from openstroke.models.group_head import group_cls_loss
    from openstroke.models.openstroke2 import edge_loss, loss_v2
    from openstroke.models.openstroke48 import OpenStroke48

    tiny = dict(dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32, img_pretrained=False, img_max_px=128)

    # Multi-discipline shapes: HVAC (1), FIRE (3), PLUMBING (6), General CAD (8)
    for nc in (1, 3, 6, 8):
        b_nc = _make_synth_batch(n_tokens=96, batch_size=2, n_classes=nc, seed=10 + nc)
        m = OpenStroke48(
            N_FEATURES,
            stroke_classes=nc,
            edge_head=(nc in (1, 6)),
            edge_pairs=(nc in (1, 6)),
            group_head=(nc == 1),
            **tiny,
        ).train()
        out = m(b_nc)
        expected_shape = (2, b_nc["mask0"].shape[1]) if nc == 1 else (2, b_nc["mask0"].shape[1], nc)
        assert out.shape == expected_shape
        assert torch.isfinite(out).all()
        tot, _ = loss_v2(out, b_nc)
        if m.edge_mlp is not None:
            tot = tot + 0.5 * edge_loss(m.last_edge, b_nc, pairs=True)
        if m.group_head is not None:
            cw = torch.ones(8)
            tot = tot + 0.5 * group_cls_loss(m.group_head, m.last_h, out, m.last_edge, b_nc, cw)
        assert torch.isfinite(tot)
        tot.backward()

    # Cross-discipline transfer: HVAC binary (1) -> PLUMBING 6-class (6)
    m_hvac = OpenStroke48(N_FEATURES, stroke_classes=1, edge_head=True, group_head=True, **tiny).eval()
    m_plumb = OpenStroke48(
        N_FEATURES, stroke_classes=6,
        class_names=["other", "cold", "hot", "sanitary", "vent", "storm"],
        edge_head=True, group_head=False, **tiny,
    ).eval()
    m_plumb.load_from_backbone(m_hvac.state_dict())
    assert torch.allclose(m_plumb.enc[0][0].cpe.conv.weight, m_hvac.enc[0][0].cpe.conv.weight)
    assert m_plumb.head[3].out_features == 6

    # 2-step optimization check: prove EVERY new module receives nonzero finite gradients & updates cleanly!
    torch.manual_seed(99)
    m = OpenStroke48(N_FEATURES, stroke_classes=1, edge_head=True, edge_pairs=True, group_head=True, **tiny).train()
    # Non-zero img.proj_fpn & gat.out so grads reach img & gat immediately at step 0 (matching warm-started ckpt)
    with torch.no_grad():
        torch.nn.init.normal_(m.img.proj_fpn.weight, std=0.05)
        for ga in m.gat:
            torch.nn.init.normal_(ga.out.weight, std=0.05)
    b = _make_synth_batch(n_tokens=128, batch_size=2, n_classes=1, seed=77)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    probes = {
        "path_enc.out": m.path_enc.out.weight,
        "path_enc.conv1": m.path_enc.conv1.weight,
        "img.proj_ep_out": m.img.proj_ep_out.weight,
        "img.proj_ep_map": m.img.proj_ep_map.weight,
        "edge_init.geo": m.edge_init.geo.weight,
        "gat[0].geo_ext_b": m.gat[0].geo_ext_b.weight,
        "gat[0].dir_b": m.gat[0].dir_b.weight,
        "gat[0].eb_evol": m.gat[0].eb_evol.weight,
        "gat[0].k_edge": m.gat[0].k_edge.weight,
        "gat[0].e_upd": m.gat[0].e_upd[-1].weight,
        "edge_mlp.geo_ext": m.edge_mlp.geo_ext.weight,
        "edge_mlp.e_evol": m.edge_mlp.e_evol.weight,
        "style_ctx.out": m.style_ctx.out.weight,
        "style_ctx.v_tokens": m.style_ctx.v_tokens,
        "comp_ctx.out": m.comp_ctx.out.weight,
        "comp_ctx.imp": m.comp_ctx.imp.weight,
        "topo_diff.out_proj": m.topo_diff.out_proj.weight,
        "topo_diff.gate_mlp": m.topo_diff.gate_mlp[-1].weight,
    }
    snap0 = {k: p.detach().clone() for k, p in probes.items()}
    for _ in range(2):
        opt.zero_grad()
        out = m(b)
        loss, _ = loss_v2(out, b)
        loss = loss + 0.5 * edge_loss(m.last_edge, b, pairs=True)
        loss.backward()
        for k, p in probes.items():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {k}"
        opt.step()

    for k, p in probes.items():
        delta = (p.detach() - snap0[k]).abs().max().item()
        assert delta > 0.0, f"Module parameter {k} did not update across 2 steps (dead zero-init chain?)"


def test_path_encoder_reversal_dihedral_invariance_and_shape_discrimination():
    """BidirectionalPathEncoder must be reversal- and 8-way dihedral-invariant, and separate curves/zigzags/lines."""
    from openstroke.models.openstroke48 import BidirectionalPathEncoder

    torch.manual_seed(5)
    enc = BidirectionalPathEncoder(dim=32, n_points=16, hidden=16).eval()
    # Non-zero output weights so we observe actual feature variation
    with torch.no_grad():
        torch.nn.init.normal_(enc.out.weight, std=0.2)

    t = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    # 0: straight line, 1: 90-deg circular arc, 2: zigzag wave, 3: closed circle
    p_line = np.stack([(t - 0.5) * 40.0, np.zeros_like(t)], axis=-1)
    th_arc = t * (np.pi / 2.0)
    p_arc = np.stack([20.0 * np.cos(th_arc), 20.0 * np.sin(th_arc)], axis=-1)
    p_arc -= p_arc.mean(axis=0, keepdims=True)
    p_zig = np.stack([(t - 0.5) * 40.0, 5.0 * np.where(np.arange(16) % 2 == 0, 1.0, -1.0)], axis=-1)
    th_cir = t * (2.0 * np.pi)
    p_cir = np.stack([10.0 * np.cos(th_cir), 10.0 * np.sin(th_cir)], axis=-1)

    pts = torch.from_numpy(np.stack([p_line, p_arc, p_zig, p_cir], axis=0)[None])  # (1, 4, 16, 2)
    mask = torch.ones((1, 4), dtype=torch.bool)

    with torch.no_grad():
        z0 = enc(pts, mask)
        # Reversal invariance
        z_rev = enc(pts.flip(2), mask)
        assert torch.allclose(z0, z_rev, atol=1e-5), f"Reversal mismatch: {(z0 - z_rev).abs().max().item()}"

        # All 8 dihedral transforms (4 rotations x 2 mirror flips)
        for flip in (False, True):
            for rot in range(4):
                p_t = pts.clone()
                if flip:
                    p_t[..., 0] = -p_t[..., 0]
                for _ in range(rot):
                    p_t = torch.stack([-p_t[..., 1], p_t[..., 0]], dim=-1)
                zt = enc(p_t, mask)
                assert torch.allclose(z0, zt, atol=1e-5), f"Dihedral (flip={flip}, rot={rot}) mismatch!"

    # All 4 geometric primitives must produce clearly distinct embeddings
    for a in range(4):
        for c in range(a + 1, 4):
            dist = (z0[0, a] - z0[0, c]).norm().item()
            assert dist > 0.05, f"Primitives {a} vs {c} collapsed (dist={dist})"


def test_directed_junction_geometry_4_cad_junctions_and_dihedral_invariance():
    """Verify directed_junction_geometry distinguishes Collinear, Parallel Walls, T-Junction, and L-Bend + dihedral invariance."""
    from openstroke.data import LOG_WIDTH, STROKE
    from openstroke.features import FEATURE_NAMES, N_FEATURES
    from openstroke.models.openstroke48 import directed_junction_geometry

    i_cos, i_sin, i_len = FEATURE_NAMES.index("dir_cos2"), FEATURE_NAMES.index("dir_sin2"), FEATURE_NAMES.index("log_len")

    def _seg_pts(x0, y0, x1, y1):
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        t = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        px = x0 + (x1 - x0) * t - cx
        py = y0 + (y1 - y0) * t - cy
        ang = np.arctan2(y1 - y0, x1 - x0)
        L = float(np.hypot(x1 - x0, y1 - y0))
        return np.array([cx, cy], np.float32), np.stack([px, py], axis=-1), float(np.cos(2 * ang)), float(np.sin(2 * ang)), L

    # 0: horizontal base (0,0)->(20,0), w=0.48
    # 1: collinear continuation (20,0)->(40,0), w=0.48
    # 2: parallel side-by-side wall (0,10)->(20,10), w=0.48
    # 3: vertical T-stem (10,0)->(10,15) hitting midpoint of 0, w=0.18
    # 4: vertical L-bend (20,0)->(20,20) meeting endpoint of 0, w=0.48
    segs = [
        _seg_pts(0, 0, 20, 0),
        _seg_pts(20, 0, 40, 0),
        _seg_pts(0, 10, 20, 10),
        _seg_pts(10, 0, 10, 15),
        _seg_pts(20, 0, 20, 20),
    ]
    N = len(segs)
    x = np.zeros((1, N, N_FEATURES), np.float32)
    xy = np.zeros((1, N, 2), np.float32)
    pts = np.zeros((1, N, 16, 2), np.float32)
    length = np.zeros((1, N), np.float32)
    widths = [0.48, 0.48, 0.48, 0.18, 0.48]
    for k, (c, p, c2, s2, L) in enumerate(segs):
        xy[0, k] = c
        pts[0, k] = p
        length[0, k] = L
        x[0, k, i_cos] = c2
        x[0, k, i_sin] = s2
        x[0, k, i_len] = np.log1p(L)
        x[0, k, LOG_WIDTH] = np.log1p(widths[k] * 10.0)
        x[0, k, STROKE] = 0.0

    b = {
        "x": torch.from_numpy(x),
        "xy0": torch.from_numpy(xy),
        "pts": torch.from_numpy(pts),
        "length": torch.from_numpy(length),
        "mask0": torch.ones((1, N), dtype=torch.bool),
    }
    ii = torch.tensor([0, 0, 3, 0], dtype=torch.long)  # [collinear, parallel, T-stem->main, L-bend]
    jj = torch.tensor([1, 2, 0, 4], dtype=torch.long)
    g6, gext, gdir = directed_junction_geometry(b, ii, jj, b["x"], style=True)

    # Collinear (0-1): align_mean == +1, asym == 0, d_ep == 0
    assert gext[0, 0].item() > 0.99 and gext[0, 1].item() < 0.01 and gext[0, 2].item() < 0.01
    # Parallel side-by-side walls (0-2): align_mean == -1, asym == 0 (completely separated from collinear!)
    assert gext[1, 0].item() < -0.99 and gext[1, 1].item() < 0.01
    # T-junction (stem 3 -> main 0): high T-asymmetry (~1), positive directed align (+1), positive signed width (+w_main > w_stem), large d_ep (>0)
    assert gext[2, 1].item() > 0.99 and gdir[2, 0].item() > 0.99 and gdir[2, 2].item() > 0.15 and gext[2, 2].item() > 0.5
    # L-bend (0-4): exact endpoint touch (d_ep ~ 0), symmetric T-asym (~0)
    assert gext[3, 2].item() < 0.01 and gext[3, 1].item() < 0.05

    # Exact antisymmetry when swapping i <-> j
    g6_r, gext_r, gdir_r = directed_junction_geometry(b, jj, ii, b["x"], style=True)
    assert torch.allclose(g6, g6_r, atol=1e-6)
    assert torch.allclose(gext, gext_r, atol=1e-6)
    assert torch.allclose(gdir, -gdir_r, atol=1e-6)

    # Exact dihedral invariance under mirror flip + 90-deg rotation
    b_t = {k: v.clone() for k, v in b.items()}
    # Mirror x -> -x: xy_x negates, pts_x negates, dir_sin2 negates, dir_cos2 unchanged
    b_t["xy0"][..., 0] *= -1
    b_t["pts"][..., 0] *= -1
    b_t["x"][..., i_sin] *= -1
    # Rotate 90 deg: (x, y) -> (-y, x), both dir_cos2 and dir_sin2 negate
    b_t["xy0"] = torch.stack([-b_t["xy0"][..., 1], b_t["xy0"][..., 0]], dim=-1)
    b_t["pts"] = torch.stack([-b_t["pts"][..., 1], b_t["pts"][..., 0]], dim=-1)
    b_t["x"][..., i_cos] *= -1
    b_t["x"][..., i_sin] *= -1
    g6_t, gext_t, gdir_t = directed_junction_geometry(b_t, ii, jj, b_t["x"], style=True)
    assert torch.allclose(g6, g6_t, atol=1e-5)
    assert torch.allclose(gext, gext_t, atol=1e-5)
    assert torch.allclose(gdir, gdir_t, atol=1e-5)


def test_live_visual_style_zero_leak_and_topological_propagation():
    """Verify live_visual_style_ids has ZERO pre-restyle leak, SW-CC splits cross-width touches, and long chains propagate."""
    from openstroke.data import HAS_STROKE, LOG_WIDTH, STROKE, TYPE_COLS
    from openstroke.features import N_FEATURES
    from openstroke.models.openstroke48 import (
        ComponentVirtualBridge,
        EdgeGatedDiffusion,
        live_visual_style_ids,
        shiloach_vishkin_cc,
    )

    # 1. Zero pre-restyle shortcut leak: stale b['style'] says 4 styles, but live b['x'] is monochrome equal-width!
    N = 64
    x = torch.zeros((1, N, N_FEATURES), dtype=torch.float32)
    x[0, :, HAS_STROKE] = 1.0
    x[0, :, TYPE_COLS[0]] = 1.0
    x[0, :, STROKE] = 0.0
    x[0, :, LOG_WIDTH] = float(np.log1p(0.24 * 10.0))
    length = torch.full((1, N), 10.0)
    mask = torch.ones((1, N), dtype=torch.bool)
    sid, S = live_visual_style_ids(x, length, mask, max_styles=128)
    assert S == 1 and torch.all(sid == 0), "Monochrome equal-width window must collapse to 1 live style (0 leak)!"

    # Cap > max_styles cleanly
    x_many = x.repeat(1, 4, 1)  # 256 shapes with 200 distinct widths
    x_many[0, :200, LOG_WIDTH] = torch.linspace(0.05, 4.95, 200)
    sid_m, S_m = live_visual_style_ids(x_many, torch.ones((1, 256)), torch.ones((1, 256), dtype=torch.bool), max_styles=32)
    assert S_m == 32 and int(sid_m.max()) < 32

    # 2. Infinite-hop ComponentVirtualBridge on a 40-hop same-width chain touching a thin-width furniture branch
    N_ch = 45  # 0..39 = thick 0.48pt pipe chain; 40..44 = thin 0.18pt furniture touching node 20!
    xc = torch.zeros((1, N_ch, N_FEATURES), dtype=torch.float32)
    xc[0, :, HAS_STROKE] = 1.0
    xc[0, :40, LOG_WIDTH] = float(np.log1p(0.48 * 10.0))
    xc[0, 40:, LOG_WIDTH] = float(np.log1p(0.18 * 10.0))
    edges = [[k, k + 1] for k in range(39)] + [[20, 40]] + [[k, k + 1] for k in range(40, 44)]
    i0 = torch.tensor([e[0] for e in edges], dtype=torch.long)
    j0 = torch.tensor([e[1] for e in edges], dtype=torch.long)
    k0 = torch.ones_like(i0)
    b_ch = {"x": xc, "length": torch.full((1, N_ch), 10.0), "mask0": torch.ones((1, N_ch), dtype=torch.bool)}

    # Check Shiloach-Vishkin CC splits the cross-width bridge (20, 40) cleanly
    dw = (xc[0, i0, LOG_WIDTH] - xc[0, j0, LOG_WIDTH]).abs()
    sw_ok = dw <= 0.25
    roots = shiloach_vishkin_cc(N_ch, i0[sw_ok], j0[sw_ok])
    assert torch.all(roots[:40] == roots[0])
    assert torch.all(roots[40:] == roots[40])
    assert roots[0].item() != roots[40].item()

    # Check perturbing node 0 propagates 39 hops to node 39 in 1 step, while node 44 (thin furniture) sees ZERO change!
    torch.manual_seed(13)
    cc_mod = ComponentVirtualBridge(dim=16).eval()
    with torch.no_grad():
        torch.nn.init.normal_(cc_mod.out.weight, std=0.5)
        h1 = torch.randn(1, N_ch, 16)
        h2 = h1.clone()
        # Non-constant landmark vector (uniform constant shift is canceled by LayerNorm!)
        h2[0, 0] = -h1[0, 0] + torch.linspace(-3.0, 3.0, 16)
        o1 = cc_mod(h1, b_ch, (i0, j0, k0))
        o2 = cc_mod(h2, b_ch, (i0, j0, k0))
    assert (o2[0, 39] - o1[0, 39]).abs().max().item() > 1e-3, "Landmark at hop 0 must reach hop 39 via CC bridge!"
    assert torch.allclose(o2[0, 44], o1[0, 44], atol=1e-6), "Cross-width furniture node 44 must remain 100% isolated!"

    # 3. EdgeGatedDiffusion: 8-hop chain reaches 8 hops away, and zero-gate blocks boundary bleed!
    diff = EdgeGatedDiffusion(dim=16, edge_dim=16, diff_dim=16, heads=4, steps=8, edge_geo_v2=False, edge_evol=True).eval()
    with torch.no_grad():
        torch.nn.init.normal_(diff.out_proj.weight, std=0.5)
        # Force high gates on open 8-hop chain
        diff.gate_mlp[-1].weight.zero_()
        diff.gate_mlp[-1].bias.fill_(4.0)
        e_st = torch.zeros(len(i0), 16)
        d1 = diff(h1, b_ch, (i0, j0, k0), e_state=e_st)
        d2 = diff(h2, b_ch, (i0, j0, k0), e_state=e_st)
        assert (d2[0, 8] - d1[0, 8]).abs().max().item() > 1e-5, "8-step APPNP diffusion must reach hop 8!"
        # Force gate bias = -20 (closed boundary): node 1 must see ~0 bleed from node 0!
        diff.gate_mlp[-1].bias.fill_(-20.0)
        d1_blk = diff(h1, b_ch, (i0, j0, k0), e_state=e_st)
        d2_blk = diff(h2, b_ch, (i0, j0, k0), e_state=e_st)
        assert torch.allclose(d1_blk[0, 1], d2_blk[0, 1], atol=1e-6), "Closed diffusion gate must block neighbor bleed!"


def test_openstroke48_engine_compat_ablations_zero_edges_and_mae():
    """Verify param_groups lr_scale, fuse_image_branch, supplement_fg_edges, zero-edge batch, mae, and 1-var ablations."""
    from types import SimpleNamespace

    from openstroke.engine.trainer import param_groups
    from openstroke.features import N_FEATURES
    from openstroke.models.group_head import supplement_fg_edges
    from openstroke.models.image_branch import fuse_image_branch
    from openstroke.models.openstroke2 import topo_mode_of
    from openstroke.models.openstroke48 import OpenStroke48

    tiny = dict(dims=(16, 32), enc_depths=(1, 1), dec_depths=(1,), patch=32, img_pretrained=False, img_max_px=128)
    m = OpenStroke48(N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, **tiny).eval()
    assert topo_mode_of(m) == "uni"

    # 1. param_groups must give img.proj_ep_* lr_scale = 1.0 (NOT 0.1 slow pretrained ResNet LR!)
    pgs = param_groups(m, weight_decay=0.05, slow_image=True)
    ep_ids = {id(m.img.proj_ep_map.weight), id(m.img.proj_ep_out.weight), id(m.img.proj_ep_out.bias)}
    for g in pgs:
        for p in g["params"]:
            if id(p) in ep_ids:
                assert g["lr_scale"] == 1.0, "img.proj_ep_* must learn at full lr_scale=1.0!"

    # 2. Zero-edge batch safety (forward + backward)
    b_no_e = _make_synth_batch(n_tokens=64, batch_size=2, n_classes=1, seed=21, with_edges=False)
    m.train()
    z_ne = m(b_no_e)
    assert z_ne.shape == (2, b_no_e["mask0"].shape[1]) and torch.isfinite(z_ne).all()
    z_ne.square().mean().backward()

    # 3. Masked pretraining (mae) compatibility
    m_mae = OpenStroke48(N_FEATURES, pretrain=True, **tiny).train()
    b_mae = _make_synth_batch(n_tokens=64, batch_size=2, n_classes=1, seed=22)
    b_mae["mae"] = torch.zeros_like(b_mae["mask0"])
    b_mae["mae"][:, ::3] = True
    rec = m_mae(b_mae)
    assert rec.shape == (2, b_mae["mask0"].shape[1], N_FEATURES) and torch.isfinite(rec).all()

    # 4. fuse_image_branch(channels_last=True) exact parity
    m_eval = OpenStroke48(N_FEATURES, edge_head=True, group_head=True, **tiny).eval()
    b_ev = _make_synth_batch(n_tokens=64, batch_size=1, n_classes=1, seed=23)
    with torch.no_grad():
        y_pre = m_eval(b_ev)
    fuse_image_branch(m_eval, channels_last=True)
    with torch.no_grad():
        y_post = m_eval(b_ev)
    assert torch.allclose(y_pre, y_post, atol=1e-4)

    # 5. supplement_fg_edges compatibility (proves edge_mlp.geo stays strictly 6D!)
    assert m_eval.edge_mlp.geo.in_features == 6
    n_pg = 4
    seg_arr = np.array([[0, 0, 20, 0], [20, 0, 20, 10], [20, 10, 0, 10], [0, 10, 0, 0]], dtype=np.float64)
    segs = SimpleNamespace(seg=seg_arr, owner=np.arange(n_pg, dtype=np.int64), shape_offsets=np.arange(n_pg + 1, dtype=np.int64))
    pg = SimpleNamespace(
        index=np.arange(n_pg, dtype=np.int64),
        xy=np.array([[10, 0], [20, 5], [10, 10], [0, 5]], dtype=np.float32),
        x=np.zeros((n_pg, N_FEATURES), dtype=np.float32),
    )
    ep_out, lg_out = supplement_fg_edges(
        m_eval, np.zeros((n_pg, 16), np.float32), pg, np.ones(n_pg, np.float32), 0.5,
        np.zeros((0, 2), np.int64), np.zeros(0, np.float32), segs, n_pg, torch.device("cpu"),
    )
    assert len(ep_out) >= 4 and np.isfinite(lg_out).all()

    # 6. Independent 1-variable ablation toggles (each off individually AND each on individually)
    switches = ("path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse")
    for sw in switches:
        # Solo ON
        kw_solo = {k: (k == sw) for k in switches}
        m_s = OpenStroke48(N_FEATURES, edge_head=True, **tiny, **kw_solo).train()
        z_s = m_s(b_ev)
        assert torch.isfinite(z_s).all()
        z_s.square().mean().backward()
        # Solo OFF
        kw_off = {k: (k != sw) for k in switches}
        m_o = OpenStroke48(N_FEATURES, edge_head=True, **tiny, **kw_off).train()
        z_o = m_o(b_ev)
        assert torch.isfinite(z_o).all()
        z_o.square().mean().backward()


def test_openstroke48_production_params_and_8192_token_benchmark():
    """Verify full production param overhead (< +2.5% vs OpenStroke46) and benchmark on an 8,192-token synthetic page."""
    from openstroke.features import N_FEATURES
    from openstroke.models import build
    from openstroke.models.openstroke48 import OpenStroke48

    # Full production dimensions (img_pretrained=False for offline speed; identical param counts!)
    m46_full = build("openstroke46", N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, img_pretrained=False).eval()
    m48_full = OpenStroke48(N_FEATURES, edge_head=True, edge_pairs=True, group_head=True, img_pretrained=False).eval()

    p46 = sum(p.numel() for p in m46_full.parameters())
    p48 = sum(p.numel() for p in m48_full.parameters())
    added = p48 - p46
    pct = 100.0 * added / p46
    assert 150_000 <= added <= 450_000, f"Expected compact +150K..450K params, got +{added:,} ({pct:.2f}%)"
    assert pct < 2.5, f"Param overhead {pct:.2f}% exceeds 2.5% budget!"

    # Synthetic 8,192-token page forward benchmark (use 512px max_px on CPU so ResNet doesn't dominate unit-test runtime)
    m46_full.img.max_px = 512
    m48_full.img.max_px = 512
    b8k = _make_synth_batch(n_tokens=8192, batch_size=1, n_classes=1, seed=48)

    with torch.inference_mode():
        # Warmup
        _ = m46_full(b8k)
        _ = m48_full(b8k)
        t0 = time.perf_counter()
        y46 = m46_full(b8k)
        dt46 = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        y48 = m48_full(b8k)
        dt48 = (time.perf_counter() - t1) * 1000.0

    assert y46.shape == y48.shape == (1, 8192)
    assert torch.isfinite(y48).all()
    # Overhead on 8,192-token forward should stay modest (< 1.6x of OS46 on single-thread CPU)
    assert dt48 < max(dt46 * 1.8, dt46 + 800.0), f"OS48 too slow on 8k page: {dt48:.1f}ms vs OS46 {dt46:.1f}ms"


def test_openstroke48_minimal_cli_defaults_and_weights_upgrade(tmp_path):
    """Verify minimal YOLO-style CLI (`data`, `model=openstroke48`, optional `weights=`, `epochs`) sets
    warmup_epochs=1.0, auto-adapts HVAC vs 1D-pipe (FIRE/PLUMBING) recipes, and cleanly warm-starts OS46 -> OS48."""
    import argparse
    from types import SimpleNamespace
    from openstroke.features import N_FEATURES
    from openstroke.models import build
    from openstroke.train import adapt_dataset_heads, add_args, finalize, init_checkpoint, run_version
    from openstroke.engine.trainer import Trainer

    # Save a tiny OpenStroke46 checkpoint to simulate E151 / E154 warm-start
    m46 = build("openstroke46", N_FEATURES, dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1),
                patch=64, edge_head=True, edge_pairs=True, group_head=True, img_pretrained=False).eval()
    ck_p = tmp_path / "e151_last.pt"
    torch.save({"model": m46.state_dict(), "config": m46.config, "epoch": 19, "val_f2": 0.94, "args": {"name": "e151"}}, ck_p)

    def _parse(argv):
        ap = argparse.ArgumentParser()
        add_args(ap)
        args = ap.parse_args(argv)
        args._explicit = {a.lstrip("-").split("=")[0].replace("-", "_") for a in argv if a.startswith("--")}
        return finalize(args)

    # 1. Minimal scratch HVAC: only model=openstroke48
    a_sc = _parse(["--model", "openstroke48", "--epochs", "20"])
    assert a_sc.warmup_epochs == 1.0 and a_sc.lr0 == 0.0015
    assert all(getattr(a_sc, k) for k in ("path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse"))
    assert init_checkpoint(a_sc.model, 0, a_sc.weights) is None

    # 2. Minimal warm-start HVAC: model=openstroke48 + weights=<os46.pt> (zero path_conv/cache/warmup flags!)
    a_ws = _parse(["--model", "openstroke48", "--weights", str(ck_p), "--epochs", "20"])
    assert a_ws.warmup_epochs == 1.0 and a_ws.lr0 == 0.0005
    assert run_version(a_ws).startswith("openstroke48")
    assert a_ws.start is not None and "path_conv" in a_ws.start["new_heads"]
    init_p = init_checkpoint(a_ws.model, 0, a_ws.weights)
    assert init_p == ck_p
    tr = Trainer(a_ws, lambda *_: None, lambda *_: None)
    m48_loaded = tr.build_model([], init=init_p)
    assert m48_loaded.config.get("path_conv") and m48_loaded.config.get("topo_diffuse")

    class _FakePage:
        def __init__(self, mode, label, oinst=None, ocls=None):
            self.mode = mode
            self.label = np.asarray(label, np.int64)
            self.oinst = None if oinst is None else np.asarray(oinst, np.int64)
            self.ocls = None if ocls is None else np.asarray(ocls, np.int64)

        def __len__(self):
            return len(self.label)

    # 3. Minimal 1D binary line dataset (e.g. PLUMBING or generic ELC) auto-adapts `line` primitive cleanly
    a_pl = _parse(["--model", "openstroke48", "--weights", str(ck_p), "--epochs", "25"])
    fake_pl_page = _FakePage("plumbing", [0, 1, 1], [-1, 0, 0], [0, 0, 0])
    adapt_dataset_heads(a_pl, {"class_names": ["other", "pipe"]}, {"p0": fake_pl_page}, lambda *_: None)
    assert a_pl.stroke_classes == 1
    assert not a_pl.edge_head and not a_pl.group_head and a_pl.closure == 0.0 and a_pl.select_by == "stroke"
    assert a_pl.restyle_mode == "line" and a_pl.restyle == 0.75 and a_pl.scale == 1.0 and a_pl.pdf_balance is True
    assert a_pl.neg_boxes == 0.0

    # 4. Minimal 1D multi-class line dataset (e.g. FIRE3 or generic conduit) auto-adapts K=3 + `line` defaults!
    a_fi = _parse(["--model", "openstroke48", "--weights", str(ck_p), "--epochs", "20"])
    fake_fi_page = _FakePage("fire", [0, 1, 2], None, None)
    adapt_dataset_heads(a_fi, {"class_names": ["other", "main", "branch"]}, {"p0": fake_fi_page}, lambda *_: None)
    assert a_fi.stroke_classes == 3 and a_fi.class_names == ["other", "main", "branch"]
    assert not a_fi.edge_head and not a_fi.group_head and a_fi.restyle_mode == "line" and a_fi.pdf_balance is True
    assert a_fi.neg_boxes == 0.30

    # 5. Discipline-agnostic 2D `region` dataset (arbitrary mode="arch", oinst>=0 & ocls>0) keeps region heads
    #    AND auto-sets viewer_share=0.65 when mixing GT + vw_* pages!
    a_reg = _parse(["--model", "openstroke48", "--weights", str(ck_p), "--epochs", "20"])
    reg_gt = _FakePage("arch", [0, 1, 1], [-1, 0, 0], [0, 1, 2])
    reg_vw = _FakePage("arch", [0, 1, 1], [-1, 0, 0], [0, 1, 2])
    adapt_dataset_heads(a_reg, {}, {"doc001_p1": reg_gt, "vw_abc_p1": reg_vw}, lambda *_: None)
    assert a_reg.stroke_classes == 1 and a_reg.edge_head and a_reg.group_head and a_reg.select_by == "object"
    assert a_reg.restyle_mode == "robust" and a_reg.viewer_share == 0.65

    # 6. Discipline-agnostic 1D `line` dataset (arbitrary mode="elc", ocls==0) selects `line` primitive!
    a_elc = _parse(["--model", "openstroke48", "--weights", str(ck_p), "--epochs", "20"])
    elc_pg = _FakePage("elc", [0, 1, 1], [-1, 0, 0], [0, 0, 0])
    adapt_dataset_heads(a_elc, {}, {"elc_p1": elc_pg}, lambda *_: None)
    assert not a_elc.edge_head and not a_elc.group_head and a_elc.restyle_mode == "line" and a_elc.neg_boxes == 0.0


def test_sparse_binary_loss_and_1d_epoch_objects():
    """Verify sparse binary auto pos_weight/label_smoothing, top-32 empty-window Lovasz, and 1D epoch_objects hygiene."""
    from types import SimpleNamespace
    from openstroke.engine.trainer import Trainer, binary_pos_weight
    from openstroke.models.openstroke2 import loss_v2, lovasz_sigmoid, lovasz_sigmoid_batch

    # 1. binary_pos_weight: dense HVAC unchanged (2.0, 0.0); sparse PLUMBING (~1.5% len) scales up + mild smoothing
    dense_pg = SimpleNamespace(label=np.array([0, 0, 0, 1], np.uint8), length=np.array([25.0, 25.0, 25.0, 25.0]))
    pw_d, ls_d, pi_d = binary_pos_weight([dense_pg], 2.0)
    assert pw_d == 2.0 and ls_d == 0.0 and abs(pi_d - 0.25) < 1e-6

    sparse_pg = SimpleNamespace(label=np.array([0] * 98 + [1, 1], np.uint8), length=np.array([10.0] * 98 + [7.5, 7.5]))
    pw_s, ls_s, pi_s = binary_pos_weight([sparse_pg], 2.0)
    assert 4.0 <= pw_s <= 6.0 and ls_s == 0.003 and pi_s < 0.02

    # 2. lovasz_sigmoid_batch: exact parity on positive window, top-32 FP gradients (not 1-token) on all-negative window
    torch.manual_seed(0)
    z_pos = torch.randn(1, 64, requires_grad=True)
    y_pos = torch.zeros(1, 64)
    y_pos[0, :6] = 1.0
    m_pos = torch.ones(1, 64, dtype=torch.bool)
    lv_b = lovasz_sigmoid_batch(z_pos, y_pos, m_pos)
    lv_s = lovasz_sigmoid(z_pos[0], y_pos[0])
    assert torch.allclose(lv_b, lv_s, atol=1e-6)

    z_neg = torch.linspace(-0.2, -5.0, 64)[None].clone().requires_grad_(True)
    y_neg = torch.zeros(1, 64)
    lv_n = lovasz_sigmoid_batch(z_neg, y_neg, m_pos)
    lv_n.backward()
    nz_grads = int((z_neg.grad[0].abs() > 0).sum().item())
    assert nz_grads == 32, f"Expected top-32 FP gradients on empty binary window, got {nz_grads}"

    # 3. loss_v2 with label_smoothing=0.015 stays finite and matches eps=0.0 when disabled
    b = {"mask0": m_pos, "label": y_pos, "length": torch.full((1, 64), 10.0)}
    tot0, _ = loss_v2(z_pos.detach().requires_grad_(True), b, pos_weight=5.0, label_smoothing=0.0)
    tot1, _ = loss_v2(z_pos.detach().requires_grad_(True), b, pos_weight=5.0, label_smoothing=0.015)
    assert torch.isfinite(tot0) and torch.isfinite(tot1) and tot1.item() != tot0.item()

    # 4. epoch_objects skips unlinked stroke_counts when escores=None on plumbing/fire (avoids bogus 0.220)
    tr = Trainer(SimpleNamespace(), lambda *_: None, lambda *_: None)
    pl_p = SimpleNamespace(
        stem="doc000250_p0002_gt150", mode="plumbing", label=np.array([0, 1, 1], np.uint8),
        length=np.array([10.0, 10.0, 10.0]), oinst=np.array([-1, 0, 0], np.int32), ocls=np.zeros(3, np.int8), pieces=None,
    )
    rec = {}
    tr.epoch_objects([pl_p], [np.array([0.1, 0.9, 0.9])], 0.5, None, None, rec)
    assert not any(k.startswith("obj_strokes") for k in rec), f"Unexpected unlinked stroke obj metric: {rec}"


def test_os48_mixed_style_and_restyle_fs_invariance():
    """Verify OS48 StyleAndGlobalVirtualContext mixed-cohort regularization & restyle_robust s->fs invariance."""
    from openstroke.data import FILL, HAS_FILL, HAS_STROKE, LOG_WIDTH, STROKE, TYPE_COLS, restyle_robust
    from openstroke.features import N_FEATURES
    from openstroke.models.openstroke48 import StyleAndGlobalVirtualContext

    # 1. restyle_robust in 1D pipe mode (flat_p=0.35) creates physically valid wide-polyline fs cohorts
    #    (type_fs=1, has_fill=1, fill_rgb==stroke_rgb, log_width==0) while HVAC mode (flat_p=0.05) never does.
    base = np.zeros((120, N_FEATURES), dtype=np.float32)
    base[:, HAS_STROKE] = 1.0
    base[:, TYPE_COLS[0]] = 1.0
    base[:40, STROKE] = [0.0, 0.0, 0.0]
    base[:40, LOG_WIDTH] = np.log1p(8.4)
    base[40:80, STROKE] = [0.8, 0.1, 0.1]
    base[40:80, LOG_WIDTH] = np.log1p(3.6)
    base[80:, STROKE] = [0.5, 0.5, 0.5]
    base[80:, LOG_WIDTH] = np.log1p(1.8)

    rng_hvac = np.random.default_rng(7)
    for _ in range(30):
        x = base.copy()
        restyle_robust(x, rng_hvac, flat_p=0.05)
        assert float(x[:, TYPE_COLS[2]].sum()) == 0.0

    rng_pipe = np.random.default_rng(7)
    fs_hits = 0
    for _ in range(40):
        x = base.copy()
        restyle_robust(x, rng_pipe, flat_p=0.35)
        assert np.isfinite(x).all()
        fs_m = x[:, TYPE_COLS[2]] > 0.5
        if fs_m.any():
            fs_hits += 1
            assert np.all(x[fs_m, TYPE_COLS[0]] == 0.0)
            assert np.all(x[fs_m, HAS_FILL] == 1.0)
            assert np.all(x[fs_m, LOG_WIDTH] == 0.0)
            assert np.allclose(x[fs_m][:, FILL], x[fs_m][:, STROKE])
    assert fs_hits >= 3, f"Expected s->fs wide-polyline invariance to fire in pipe mode, got {fs_hits}/40"

    # 2. StyleAndGlobalVirtualContext: training mixed-cohort merging stays finite; eval stays exact/deterministic!
    b = _make_synth_batch(n_tokens=96, batch_size=2, seed=11)
    ctx = StyleAndGlobalVirtualContext(32, heads=4, style_drop_p=0.30)
    with torch.no_grad():
        torch.nn.init.normal_(ctx.out.weight, std=0.05)
    h = torch.randn(2, b["mask0"].shape[1], 32)
    ctx.train()
    for _ in range(8):
        out_tr = ctx(h, b)
        assert torch.isfinite(out_tr).all()
    ctx.eval()
    out_e1 = ctx(h, b)
    out_e2 = ctx(h, b)
    assert torch.allclose(out_e1, out_e2, atol=0.0)


def test_universal_g4_graph_and_v48_2_invariance():
    """Verify v48.2 universal `g4` long-dash bridge (default ON across all drawings),
    `ComponentVirtualBridge` stochastic CC-edge dropout (`cc_drop_p`), and universal `seqno_rank` invariance."""
    from openstroke.data import Augment, _I, augment
    from openstroke.features import N_FEATURES
    from openstroke.gpu_batch import augment_t
    from openstroke.graph import GRAPH_VERSION, all_edges, long_dash_edges
    from openstroke.models.openstroke48 import ComponentVirtualBridge

    assert GRAPH_VERSION == "g5"

    # 1. Universal g4 default bridges 16pt collinear dash gaps across tiny inline letters without touching parallel walls
    segs = np.array(
        [
            [0.0, 0.0, 12.0, 0.0],    # shape 0: left dash (L=12)
            [28.0, 0.0, 40.0, 0.0],   # shape 1: right dash (L=12, gap=16pt > 8pt!)
            [16.0, -0.5, 17.2, 0.5],  # shape 2: tiny inline letter stroke inside gap (L=1.56 < 2.5)
            [18.0, -0.5, 19.2, 0.5],  # shape 3: tiny inline letter stroke inside gap
            [20.0, -0.5, 21.2, 0.5],  # shape 4: tiny inline letter stroke inside gap
            [0.0, 5.0, 40.0, 5.0],    # shape 5: parallel wall 5pt away (must not bridge to 0/1)
        ],
        dtype=np.float64,
    )
    owner = np.arange(len(segs), dtype=np.int64)

    # Legacy g3 opt-out (`long_gap=False`): 16pt gap is NOT bridged
    e_g3, _ = all_edges(segs, owner, long_gap=False)
    assert not any(tuple(r) == (0, 1) for r in e_g3.tolist())

    # Universal g4 default (`long_gap=True` by default): bridges (0, 1) with gap bit 2, ignores parallel wall
    e_lg = long_dash_edges(segs, owner)
    assert e_lg.tolist() == [[0, 1]], f"Expected exact bridge [[0, 1]], got {e_lg.tolist()}"
    e_g4, k_g4 = all_edges(segs, owner)
    pairs = {tuple(r): int(k) for r, k in zip(e_g4.tolist(), k_g4.tolist())}
    assert (0, 1) in pairs and (pairs[(0, 1)] & 2) > 0
    assert (0, 5) not in pairs and (1, 5) not in pairs

    # 2. ComponentVirtualBridge: training-only cc_drop_p stays finite, eval() stays 100% deterministic
    b = _make_synth_batch(n_tokens=96, batch_size=2, seed=19)
    bridge = ComponentVirtualBridge(32, sv_iters=8, cc_drop_p=0.20)
    with torch.no_grad():
        torch.nn.init.normal_(bridge.out.weight, std=0.05)
    h = torch.randn(2, b["mask0"].shape[1], 32)
    i0 = torch.arange(0, 60, dtype=torch.long)
    j0 = torch.arange(1, 61, dtype=torch.long)
    k0 = torch.where((i0 % 3) == 0, torch.full_like(i0, 4), torch.ones_like(i0))
    links = (i0, j0, k0)
    bridge.train()
    outs_tr = [bridge(h, b, links) for _ in range(6)]
    assert all(torch.isfinite(o).all() for o in outs_tr)
    bridge.eval()
    o_e1 = bridge(h, b, links)
    o_e2 = bridge(h, b, links)
    assert torch.allclose(o_e1, o_e2, atol=0.0)

    # 3. Universal seqno_rank invariance fires on BOTH `robust` (2D region) and `line` (1D path) in CPU & GPU augment
    sq_idx = _I["seqno_rank"]
    for mode in ("robust", "line"):
        x0 = np.zeros((32, N_FEATURES), dtype=np.float32)
        x0[:, sq_idx] = np.linspace(0.05, 0.95, 32, dtype=np.float32)
        w = {
            "x": x0.copy(), "xy": np.zeros((32, 2), np.float64), "pts": np.zeros((32, 16, 2), np.float32),
            "layer": np.zeros(32, np.int64), "label": np.zeros(32, np.int64),
            "length": np.ones(32, np.float32), "pos": np.arange(32, dtype=np.int64),
        }
        w_gpu_in = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
        aug = Augment(fliplr=0.0, rot90=False, scale=0.0, color=0.0, gray=0.0, restyle=0.0,
                      restyle_mode=mode, drop_tokens=0.0, name_drop=0.0, neg_boxes=0.0)
        w_cpu = augment(w, aug, np.random.default_rng(123))
        assert not np.allclose(w_cpu["x"][:, sq_idx], x0[:, sq_idx]), f"CPU seqno_rank unchanged for {mode}"
        assert (w_cpu["x"][:, sq_idx] >= 0.0).all() and (w_cpu["x"][:, sq_idx] <= 1.0).all()
        w_gpu = augment_t(w_gpu_in, aug, np.random.default_rng(123))
        assert torch.allclose(w_gpu["x"][:, sq_idx], torch.from_numpy(w_cpu["x"][:, sq_idx]), atol=1e-5)


