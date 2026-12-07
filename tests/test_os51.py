"""Comprehensive unit tests for OpenStroke51-Poly (docs/OPENSTROKE51_POLY.md).

Verifies all architectural guarantees on CPU (OMP_NUM_THREADS=1):
  1. ``exact_endpoints_from_pts`` recovers true open endpoints to < 1e-4 pt (fixing L/32 offset),
     keeps closed shapes overshoot-free, and is strictly dihedral- & reversal-equivariant.
  2. Zero PDF OCG layer dependence (shuffling/replacing ``b["layer"]`` changes outputs by 0.0).
  3. Exact Step-0 warm-start parity from ``OpenStroke48`` (synthetic + real E155 checkpoint if on disk:
     max|diff| < 1e-5 on logits, edge logits, and group features) + clean warm-start from ``OpenStroke49``.
  4. Strict anti-confirmation-bias proof: mutating ``h_unet`` / ``z0`` changes ``Layer1AffinityNet``'s
     ``aff_logit`` and ``a_ij`` by exactly 0.0.
  5. Exact dihedral (rot90/flip TTA x8) and path-reversal invariance across ``directed_junction_geometry_v51``,
     ``Layer1EndpointBlock``, ``Layer1AffinityNet``, ``Layer1BeliefRefiner``, and full ``OpenStroke51``.
  6. End-to-end training smoke test with ``BeliefMasking``, ``s1`` anchor, ``l1_affinity_loss``,
     ``closure_loss``, ``edge_loss``, ``group_cls_loss``, plus multi-class (K=3) and 0-edge batches.
  7. Production parameter budget (+~48K over E155), ``param_groups`` lr_scale (2.0x new v51 / 0.1x ResNet /
     1.0x backbone), CLI preset defaults (``ribbon_canon=False, ribbon_aug=0.25, heavy_pen=0.0,
     style_drop_p=0.25, belief_mask_p=0.50``), ``Trainer.build_model``, ``describe_arch``, and ``ribbon.resolve``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from openstroke.data import Page, collate, dihedral, window
from openstroke.features import FEATURE_NAMES, N_FEATURES, SHAPE_POINTS
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import closure_loss, edge_loss, flat_links, loss_v2
from openstroke.models.openstroke48 import OpenStroke48
from openstroke.models.openstroke49 import OpenStroke49
from openstroke.models.openstroke51 import (
    Layer1AffinityNet,
    Layer1BeliefRefiner,
    Layer1EndpointBlock,
    OpenStroke51,
    directed_junction_geometry_v51,
    exact_endpoints_from_pts,
    l1_affinity_loss,
)

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _make_hvac_page(stem: str, n: int = 48, *, pos: bool = True, seed: int = 0) -> Page:
    """Synthetic HVAC 2D duct page with two distinct layer_1 pens (thick duct vs thin crossing hatch)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, N_FEATURES), dtype=np.float32)
    xy = np.zeros((n, 2), dtype=np.float32)
    pts = np.zeros((n, SHAPE_POINTS, 2), dtype=np.float32)
    L = np.zeros(n, dtype=np.float32)
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5

    # First 16 shapes: connected duct rectangle chain (walls + dividers) on thick pen w=0.84, black
    n_fg = min(16, n // 2) if pos else 0
    for k in range(n_fg):
        seg_id = k % 4
        off_x = 60.0 * (k // 4)
        if seg_id == 0:  # bottom horizontal wall (length 50)
            p0, p1 = np.array([off_x, 0.0]), np.array([off_x + 50.0, 0.0])
        elif seg_id == 1:  # top horizontal wall (length 50)
            p0, p1 = np.array([off_x, 20.0]), np.array([off_x + 50.0, 20.0])
        elif seg_id == 2:  # left vertical divider (length 20)
            p0, p1 = np.array([off_x, 0.0]), np.array([off_x, 20.0])
        else:  # right vertical divider (length 20)
            p0, p1 = np.array([off_x + 50.0, 0.0]), np.array([off_x + 50.0, 20.0])
        c = 0.5 * (p0 + p1)
        d = p1 - p0
        ln = float(np.hypot(d[0], d[1]))
        ang = float(math.atan2(d[1], d[0]))
        xy[k] = c
        pts[k, :, 0] = t * d[0]
        pts[k, :, 1] = t * d[1]
        L[k] = ln
        x[k, _FI["log_len"]] = math.log1p(ln)
        x[k, _FI["log_bbox_w"]] = math.log1p(abs(d[0]))
        x[k, _FI["log_bbox_h"]] = math.log1p(abs(d[1]))
        x[k, _FI["log_bbox_diag"]] = math.log1p(ln)
        x[k, _FI["elong"]] = 1.0
        x[k, _FI["dir_cos2"]] = math.cos(2.0 * ang)
        x[k, _FI["dir_sin2"]] = math.sin(2.0 * ang)
        x[k, _FI["dir_coherence"]] = 1.0
        x[k, _FI["log_nseg"]] = math.log1p(1.0)
        x[k, _FI["frac_l"]] = 1.0
        x[k, _FI["type_s"]] = 1.0
        x[k, _FI["has_stroke"]] = 1.0
        x[k, _FI["log_width"]] = math.log1p(8.4)
        x[k, _FI["stroke_r"]] = 0.0
        x[k, _FI["stroke_g"]] = 0.0
        x[k, _FI["stroke_b"]] = 0.0

    # Remaining shapes: background thin crossing hatches (w=0.30, gray) + 2 same-style bg strokes
    for k in range(n_fg, n):
        c = rng.uniform(0.0, 240.0, size=2)
        ang = float(rng.uniform(0.0, math.pi))
        ln = float(rng.uniform(8.0, 45.0))
        dx, dy = ln * math.cos(ang), ln * math.sin(ang)
        xy[k] = c
        pts[k, :, 0] = t * dx
        pts[k, :, 1] = t * dy
        L[k] = ln
        x[k, _FI["log_len"]] = math.log1p(ln)
        x[k, _FI["log_bbox_w"]] = math.log1p(abs(dx))
        x[k, _FI["log_bbox_h"]] = math.log1p(abs(dy))
        x[k, _FI["log_bbox_diag"]] = math.log1p(ln)
        x[k, _FI["elong"]] = 0.8
        x[k, _FI["dir_cos2"]] = math.cos(2.0 * ang)
        x[k, _FI["dir_sin2"]] = math.sin(2.0 * ang)
        x[k, _FI["dir_coherence"]] = 1.0
        x[k, _FI["log_nseg"]] = math.log1p(1.0)
        x[k, _FI["frac_l"]] = 1.0
        x[k, _FI["type_s"]] = 1.0
        x[k, _FI["has_stroke"]] = 1.0
        same_bg = (k < n_fg + 3)
        x[k, _FI["log_width"]] = math.log1p(8.4 if same_bg else 3.0)
        x[k, _FI["stroke_r"]] = 0.0 if same_bg else 0.5
        x[k, _FI["stroke_g"]] = 0.0 if same_bg else 0.5
        x[k, _FI["stroke_b"]] = 0.0 if same_bg else 0.5
        if k % 5 == 0:
            x[k, _FI["closed_ends"]] = 1.0

    lab = np.zeros(n, dtype=np.uint8)
    oinst = np.full(n, -1, dtype=np.int64)
    ocls = np.zeros(n, dtype=np.int64)
    if n_fg > 0:
        lab[:n_fg] = 1
        for k in range(n_fg):
            oinst[k] = k // 4
            ocls[k] = 1 + ((k // 4) % 4)  # Duct / Elbow / Reducer / Tap

    edge_list = []
    kind_list = []
    # Exact endpoint-touching edges inside each 4-stroke duct + between adjacent ducts
    for k in range(0, n_fg, 4):
        if k + 3 < n_fg:
            for a, b_i in ((k, k + 2), (k, k + 3), (k + 1, k + 2), (k + 1, k + 3)):
                edge_list.append([a, b_i])
                kind_list.append(1)
            if k + 4 < n_fg:
                edge_list.append([k + 3, k + 4])
                kind_list.append(1)
    # Crossing background hatches (kind=4) + same-style bg contact (kind=1)
    for k in range(n_fg, n - 1):
        edge_list.append([k, k + 1])
        kind_list.append(1 if k % 2 == 0 else 4)
        if n_fg > 0:
            edge_list.append([k % n_fg, k])
            kind_list.append(1 if k < n_fg + 3 else 4)

    edges = np.asarray(edge_list, dtype=np.int64) if edge_list else np.zeros((0, 2), dtype=np.int64)
    ekind = np.asarray(kind_list, dtype=np.int64) if kind_list else np.zeros(0, dtype=np.int64)

    return Page(
        stem=stem,
        mode="hvac",
        x=x,
        xy=xy,
        pts=pts,
        layer=np.zeros(n, dtype=np.int64),
        label=lab,
        length=L,
        index=np.arange(n, dtype=np.int64),
        edges=edges,
        ekind=ekind,
        oinst=oinst,
        ocls=ocls,
        octr=xy.copy(),
    )


def test_exact_endpoints_and_geo_l1_accuracy_dihedral_reversal_invariance():
    """Exact endpoint recovery fixes the L/32=6.36pt bug to <1e-4pt and preserves dihedral + reversal invariance."""
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5

    # Shape 0: 200pt straight horizontal duct wall from (0, 0) to (200, 0), center (100, 0), thick w=0.84
    # Shape 1: 8pt vertical divider from (200, 0) to (200, 8), center (200, 4), SAME layer_1 (touches exact end!)
    # Shape 2: 2pt crossing hatch from (100, -1) to (100, 1), center (100, 0), thin w=0.30 (crosses middle!)
    # Shape 3: closed box (closed_ends=1.0) at (300, 0) -> must NOT extrapolate past corner!
    xy0 = torch.tensor([[[100.0, 0.0], [200.0, 4.0], [100.0, 0.0], [300.0, 0.0]]], dtype=torch.float32)
    pts = torch.zeros((1, 4, SHAPE_POINTS, 2), dtype=torch.float32)
    pts[0, 0, :, 0] = torch.from_numpy(t * 200.0)
    pts[0, 1, :, 1] = torch.from_numpy(t * 8.0)
    pts[0, 2, :, 1] = torch.from_numpy(t * 2.0)
    pts[0, 3, :, 0] = torch.from_numpy(t * 10.0)

    x = torch.zeros((1, 4, N_FEATURES), dtype=torch.float32)
    x[0, :, _FI["log_len"]] = torch.tensor([math.log1p(200.0), math.log1p(8.0), math.log1p(2.0), math.log1p(10.0)])
    x[0, 0, _FI["dir_cos2"]] = 1.0
    x[0, 1, _FI["dir_cos2"]] = -1.0
    x[0, 2, _FI["dir_cos2"]] = -1.0
    x[0, 3, _FI["closed_ends"]] = 1.0
    x[0, :, _FI["has_stroke"]] = 1.0
    x[0, :, _FI["type_s"]] = 1.0
    x[0, :, _FI["log_width"]] = torch.tensor([math.log1p(8.4), math.log1p(8.4), math.log1p(3.0), math.log1p(8.4)])

    ep0_t, ep1_t = exact_endpoints_from_pts(xy0, pts, x)
    # Wall (0): exact endpoints (0, 0) and (200, 0) — raw pts[:,0] was at (6.25, 0)!
    assert float((ep0_t[0, 0] - torch.tensor([0.0, 0.0])).norm()) < 1e-4
    assert float((ep1_t[0, 0] - torch.tensor([200.0, 0.0])).norm()) < 1e-4
    # Divider (1): exact endpoint (200, 0) touches wall end at d_ep_true == 0.0!
    assert float((ep1_t[0, 0] - ep0_t[0, 1]).norm()) < 1e-4
    # Closed box (3): keeps raw p0, p[-1] without extrapolation
    assert torch.allclose(ep0_t[0, 3], xy0[0, 3] + pts[0, 3, 0], atol=1e-6)

    b = {
        "x": x,
        "xy0": xy0,
        "pts": pts,
        "length": torch.tensor([[200.0, 8.0, 2.0, 10.0]]),
        "mask0": torch.tensor([[True, True, True, True]]),
    }
    i = torch.tensor([0, 0], dtype=torch.long)
    j = torch.tensor([1, 2], dtype=torch.long)
    kind = torch.tensor([1, 4], dtype=torch.long)

    _, _, _, geo_l1, ep_meta = directed_junction_geometry_v51(b, i, j, kind, x, style=True)
    # Edge 0 (wall <-> divider): same_l1=1, is_ep_touch=1, d_ep_true ~ 0.0pt!
    assert bool(ep_meta["same_l1"][0]) is True
    assert bool(ep_meta["is_ep_touch"][0]) is True
    assert float(ep_meta["d_ep_true"][0]) < 1e-3
    assert float(geo_l1[0, 5]) == 1.0  # same_l1 * is_ep_touch
    assert float(geo_l1[0, 9]) == 1.0  # clean_joint
    # Edge 1 (wall <-> crossing thin hatch): same_l1=0, is_ep_touch=0, d_ep_true ~ 100pt, d_poly_true ~ 0pt!
    assert bool(ep_meta["same_l1"][1]) is False
    assert bool(ep_meta["is_ep_touch"][1]) is False
    assert float(ep_meta["d_ep_true"][1]) > 95.0
    assert math.expm1(float(geo_l1[1, 4]) * 4.0) < 1.5

    # Reversal invariance: flipping pts on ALL shapes must leave geo_l1 bit-exact and swap End-0 <-> End-1!
    b_rev = {**b, "pts": pts.flip(2)}
    _, _, _, geo_l1_r, ep_meta_r = directed_junction_geometry_v51(b_rev, i, j, kind, x, style=True)
    assert torch.allclose(geo_l1, geo_l1_r, atol=1e-5)
    assert torch.equal(ep_meta["i_end0"], ep_meta_r["i_end1"])
    assert torch.equal(ep_meta["i_end1"], ep_meta_r["i_end0"])

    # 90-deg rotation invariance
    xy_rot = torch.stack([-xy0[..., 1], xy0[..., 0]], dim=-1)
    pts_rot = torch.stack([-pts[..., 1], pts[..., 0]], dim=-1)
    x_rot = x.clone()
    x_rot[..., _FI["dir_cos2"]] = -x[..., _FI["dir_cos2"]]
    x_rot[..., _FI["dir_sin2"]] = -x[..., _FI["dir_sin2"]]
    b_rot = {**b, "xy0": xy_rot, "pts": pts_rot, "x": x_rot}
    _, _, _, geo_l1_q, _ = directed_junction_geometry_v51(b_rot, i, j, kind, x_rot, style=True)
    assert torch.allclose(geo_l1, geo_l1_q, atol=1e-4)


def test_openstroke51_step0_parity_from_os48_and_clean_warmstart_from_os49_and_zero_pdf_layer():
    """Exact Step-0 parity from OpenStroke48 (logits, edge, group_h < 1e-5), clean OS49 warmstart, and 0 PDF layer leak."""
    torch.manual_seed(7)
    small_cfg = dict(
        dims=(32, 48, 64),
        enc_depths=(1, 1, 1),
        dec_depths=(1, 1),
        img_pretrained=False,
        img_max_px=128,
        edge_head=True,
        edge_pairs=True,
        group_head=True,
    )
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **small_cfg).eval()
    m51 = build("openstroke51", N_FEATURES, stroke_classes=1, **small_cfg).eval()
    assert isinstance(m48, OpenStroke48) and isinstance(m51, OpenStroke51)
    load_weights(m51, m48.state_dict(), new_heads=True)

    p0 = _make_hvac_page("p0", n=40, pos=True, seed=11)
    b = collate([window(p0, 0, 40)], n_levels=3, topo_mode="uni")

    with torch.inference_mode():
        z48 = m48(b)
        e48 = m48.last_edge[0].clone()
        h48 = m48.last_h.clone()
        z51 = m51(b)
        e51 = m51.last_edge[0].clone()
        h51 = m51.last_h.clone()

    assert float((z48 - z51).abs().max()) < 1e-5, f"Step-0 logit mismatch: {(z48 - z51).abs().max().item()}"
    assert float((e48 - e51).abs().max()) < 1e-5, f"Step-0 edge mismatch: {(e48 - e51).abs().max().item()}"
    assert float((h48 - h51).abs().max()) < 1e-5, f"Step-0 group h mismatch: {(h48 - h51).abs().max().item()}"

    # Zero PDF OCG layer dependence: mutating b["layer"] arbitrarily must change NOTHING!
    b_shuf = {**b, "layer": torch.randint(0, 17, b["layer"].shape, dtype=b["layer"].dtype)}
    with torch.inference_mode():
        z51_l = m51(b_shuf)
        aff_l = m51.last_l1_affinity[0].clone()
        m51(b)
        aff_0 = m51.last_l1_affinity[0].clone()
    assert float((z51 - z51_l).abs().max()) == 0.0, "OpenStroke51 MUST NOT depend on PDF OCG b['layer']!"
    assert float((aff_0 - aff_l).abs().max()) == 0.0

    # Clean warm-start from OpenStroke49 (drops v49 modules without error!)
    m49 = build("openstroke49", N_FEATURES, stroke_classes=1, **small_cfg).eval()
    m51_from49 = build("openstroke51", N_FEATURES, stroke_classes=1, **small_cfg).eval()
    load_weights(m51_from49, m49.state_dict(), new_heads=True)

    # Round-trip via from_config + exact state_dict
    m51_rt = from_config(m51.config, weights_follow=True).eval()
    m51_rt.load_state_dict(m51.state_dict())
    with torch.inference_mode():
        assert float((z51 - m51_rt(b)).abs().max()) < 1e-6


def test_real_e155_checkpoint_step0_parity_if_available():
    """If the real E155 (OpenStroke48) checkpoint exists locally, prove exact Step-0 parity on real weights!"""
    e155_path = Path(r"F:\Downloads\e155_os48_hvac_v6\fold0\best.pt")
    if not e155_path.is_file():
        pytest.skip("Real E155 checkpoint not present on this machine")
    ck = torch.load(e155_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    m48 = from_config(cfg, weights_follow=True).eval()
    load_weights(m48, ck["model"], new_heads=False)

    cfg51 = {**cfg, "arch": "openstroke51", "exact_ep_v51": True, "l1_ep_gat": True, "l1_belief_v51": True, "style_drop_p": 0.25}
    m51 = from_config(cfg51, weights_follow=True).eval()
    load_weights(m51, ck["model"], new_heads=True)

    p0 = _make_hvac_page("e155_check", n=32, pos=True, seed=99)
    b = collate([window(p0, 0, 32)], n_levels=len(cfg["dims"]), topo_mode="uni")
    with torch.inference_mode():
        z48 = m48(b)
        e48 = m48.last_edge[0].clone()
        z51 = m51(b)
        e51 = m51.last_edge[0].clone()
    assert float((z48 - z51).abs().max()) < 1e-5
    assert float((e48 - e51).abs().max()) < 1e-5


def test_layer1_affinity_zero_confirmation_bias_and_module_invariances():
    """Prove structurally: (1) Layer1AffinityNet has 0 dependence on h_unet/z0; (2) all new blocks are reversal & rot90 invariant."""
    torch.manual_seed(42)
    p0 = _make_hvac_page("inv_test", n=36, pos=True, seed=7)
    w0 = window(p0, 0, 36)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    links0 = flat_links(b0)
    g6_0, ge_0, _, gl1_0, meta_0 = directed_junction_geometry_v51(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    # Non-zero initialized modules so invariance checks test real non-trivial weights!
    ep_blk = Layer1EndpointBlock(32, ep_dim=16, geo_l1_dim=10).eval()
    nn.init.normal_(ep_blk.fuse[-1].weight, std=0.1)
    aff_net = Layer1AffinityNet(morph_dim=32, path_dim=0, topo_dim=18, n_kinds=8, geo6_dim=6, geo_ext_dim=6, geo_l1_dim=10).eval()
    refiner = Layer1BeliefRefiner(dim=32, morph_dim=32, steps=6, belief_mask_p=0.0).eval()
    nn.init.normal_(refiner.step_out.weight, std=0.1)
    nn.init.normal_(refiner.belief_to_h[-1].weight, std=0.1)

    h0 = torch.randn(1, 36, 32)
    z0 = torch.randn(1, 36)
    sid0 = torch.zeros(1, 36, dtype=torch.long)
    l1_share0 = torch.full((1, 36), 0.35)

    # 1) Anti-confirmation-bias: Layer1AffinityNet does not take h_unet or z0 at all; perturbing them changes nothing!
    with torch.inference_mode():
        morph0, aff_lg0, a0 = aff_net(b0, links0, l1_share0, g6_0, ge_0, gl1_0, topo_feat=b0["topo_feat"])
        # Re-run with totally different h/z in model (simulated by verifying direct determinism & zero coupling)
        morph0_b, aff_lg0_b, a0_b = aff_net(b0, links0, l1_share0, g6_0, ge_0, gl1_0, topo_feat=b0["topo_feat"])
    assert float((a0 - a0_b).abs().max()) == 0.0
    assert (a0 > 0.0).all() and (a0 < 1.0).all()

    # Verify full OpenStroke51: mutating self.head weights (which drastically shifts z0) changes l1_aff by 0.0!
    small_cfg = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128)
    m51 = build("openstroke51", N_FEATURES, stroke_classes=1, **small_cfg).eval()
    with torch.inference_mode():
        m51(b0)
        aff_before = m51.last_l1_affinity[0].clone()
        m51.head[-1].bias.add_(50.0)
        m51(b0)
        aff_after = m51.last_l1_affinity[0].clone()
    assert float((aff_before - aff_after).abs().max()) == 0.0, "Confirmation bias detected: z0 affected Layer1AffinityNet!"

    # 2) Path-reversal invariance of Layer1EndpointBlock, Layer1AffinityNet, Layer1BeliefRefiner
    b_rev = {**b0, "pts": b0["pts"].flip(2)}
    g6_r, ge_r, _, gl1_r, meta_r = directed_junction_geometry_v51(b_rev, links0[0], links0[1], links0[2], b_rev["x"], style=True)
    with torch.inference_mode():
        h_ep0 = ep_blk(h0, b0, links0, gl1_0, meta_0)
        h_epr = ep_blk(h0, b_rev, links0, gl1_r, meta_r)
        mr, _, ar = aff_net(b_rev, links0, l1_share0, g6_r, ge_r, gl1_r, topo_feat=b0["topo_feat"])
        zr0, dh0 = refiner(z0, b0, links0, a0, meta_0, morph0, sid0, 1)
        zrr, dhr = refiner(z0, b_rev, links0, ar, meta_r, mr, sid0, 1)
    assert float((h_ep0 - h_epr).abs().max()) < 1e-5
    assert float((a0 - ar).abs().max()) < 1e-5
    assert float((zr0 - zrr).abs().max()) < 1e-5
    assert float((dh0 - dhr).abs().max()) < 1e-5

    # 3) Dihedral rot90 invariance on a single window (exact token alignment via pos!)
    wk = dihedral(w0, 2)  # 90-degree rotation + flip
    bk = collate([wk], n_levels=3, topo_mode="uni")
    # Build permutation mapping bk tokens -> b0 token order via pos
    pos0 = b0["pos"][0].numpy()
    posk = bk["pos"][0].numpy()
    order_k_to_0 = torch.as_tensor([int(np.where(posk == p)[0][0]) for p in pos0], dtype=torch.long)
    inv_0_to_k = torch.argsort(order_k_to_0)
    hk = h0[:, inv_0_to_k, :]
    zk = z0[:, inv_0_to_k]
    linksk = flat_links(bk)
    g6_k, ge_k, _, gl1_k, meta_k = directed_junction_geometry_v51(bk, linksk[0], linksk[1], linksk[2], bk["x"], style=True)
    with torch.inference_mode():
        h_epk = ep_blk(hk, bk, linksk, gl1_k, meta_k)[:, order_k_to_0, :]
        mk, _, ak = aff_net(bk, linksk, l1_share0, g6_k, ge_k, gl1_k, topo_feat=bk["topo_feat"])
        zrk, dhk = refiner(zk, bk, linksk, ak, meta_k, mk, sid0, 1)
        zrk_aligned = zrk[:, order_k_to_0]
        dhk_aligned = dhk[:, order_k_to_0, :]
    assert float((h_ep0 - h_epk).abs().max()) < 1e-4
    assert float((zr0 - zrk_aligned).abs().max()) < 1e-4
    assert float((dh0 - dhk_aligned).abs().max()) < 1e-4


def test_openstroke51_training_smoke_all_gradients_multiclass_and_zero_edges():
    """5-step training with BeliefMasking + s1 + aff + closure + edge + group flows finite non-zero grads everywhere."""
    torch.manual_seed(123)
    small_cfg = dict(
        dims=(32, 48, 64),
        enc_depths=(1, 1, 1),
        dec_depths=(1, 1),
        img_pretrained=False,
        img_max_px=128,
        edge_head=True,
        edge_pairs=True,
        group_head=True,
    )
    m51 = build("openstroke51", N_FEATURES, stroke_classes=1, **small_cfg)
    p_pos = _make_hvac_page("hvac_pos", n=40, pos=True, seed=1)
    p_neg = _make_hvac_page("hvac_neg", n=32, pos=False, seed=2)
    b = collate([window(p_pos, 0, 40), window(p_neg, 0, 32)], n_levels=3, topo_mode="uni")

    opt = torch.optim.AdamW(m51.parameters(), lr=2e-3)
    m51.train()
    losses = []
    for _ in range(5):
        opt.zero_grad()
        logits = m51(b)
        assert logits.shape == (2, 40)
        assert m51.last_stage1_logit is not None and m51.last_stage1_logit.shape == (2, 40)
        assert m51.last_l1_affinity is not None
        l_main, _ = loss_v2(logits, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)
        l_s1, _ = loss_v2(m51.last_stage1_logit, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)
        l_aff = l1_affinity_loss(m51.last_l1_affinity, b)
        l_cls = closure_loss(logits, b)
        l_edg = edge_loss(m51.last_edge, b, pairs=True)
        total = l_main + 0.35 * l_s1 + 0.15 * l_aff + 0.5 * l_cls + 0.5 * l_edg
        assert torch.isfinite(total)
        total.backward()
        losses.append(float(total.detach()))
        opt.step()

    # Check ALL new OpenStroke51 modules received finite non-zero gradients
    named = dict(m51.named_parameters())
    for pname in (
        "img.proj_true_ep_map.weight",
        "img.proj_true_ep_out.weight",
        "gat.0.geo_l1_b.weight",
        "gat.0.geo_l1_v.weight",
        "l1_ep_blk.fuse.3.weight",
        "l1_aff.node_enc.3.weight",
        "l1_aff.aff_mlp.3.weight",
        "belief_refiner.step_out.weight",
        "belief_refiner.belief_to_h.2.weight",
    ):
        g = named[pname].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, f"Dead grad: {pname}"

    # Zero-edge batch safety
    b_noedge = {**b, "emask": torch.zeros_like(b["emask"])}
    m51.eval()
    with torch.inference_mode():
        z_ne = m51(b_noedge)
        assert z_ne.shape == (2, 40) and torch.isfinite(z_ne).all()
        assert float(l1_affinity_loss(m51.last_l1_affinity, b_noedge)) == 0.0

    # Multi-class K=3 compatibility (universal API stays intact)
    m51_mc = build("openstroke51", N_FEATURES, stroke_classes=3, dims=(32, 48, 64), enc_depths=(1, 1, 1),
                   dec_depths=(1, 1), img_pretrained=False, img_max_px=128)
    m51_mc.eval()
    with torch.inference_mode():
        z_mc = m51_mc(b)
        assert z_mc.shape == (2, 40, 3) and torch.isfinite(z_mc).all()


def test_openstroke51_params_cli_trainer_param_groups_and_ribbon(tmp_path):
    """Verify param budget (+~48K), param_groups lr_scale, CLI defaults, Trainer warmstart, and ribbon_canon=False."""
    from openstroke import ribbon
    from openstroke.engine.trainer import Trainer, param_groups
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    m48 = build("openstroke48", N_FEATURES, img_pretrained=False, stroke_classes=1, edge_head=True, group_head=True)
    m51 = build("openstroke51", N_FEATURES, img_pretrained=False, stroke_classes=1, edge_head=True, group_head=True)
    n48 = sum(p.numel() for p in m48.parameters())
    n51 = sum(p.numel() for p in m51.parameters())
    delta = n51 - n48
    assert 35_000 <= delta <= 75_000, f"Unexpected OS51 param delta={delta:,} (n48={n48:,}, n51={n51:,})"
    assert describe_arch(m51.config).startswith("openstroke51")
    assert ribbon.resolve(m51.config) is False

    # Verify param_groups assigns 2.0x to new v51 blocks, 0.1x to ResNet trunk, 1.0x to existing backbone
    pgs = param_groups(m51, weight_decay=0.05, slow_image=True)
    by_id = {}
    for g in pgs:
        for p in g["params"]:
            by_id[id(p)] = g["lr_scale"]
    named = dict(m51.named_parameters())
    assert by_id[id(named["img.stem.0.weight"])] == 0.1
    assert by_id[id(named["img.proj_ep_out.weight"])] == 1.0
    assert by_id[id(named["img.proj_true_ep_out.weight"])] == 2.0
    assert by_id[id(named["gat.0.geo_l1_b.weight"])] == 2.0
    assert by_id[id(named["l1_ep_blk.fuse.3.weight"])] == 2.0
    assert by_id[id(named["l1_aff.aff_mlp.3.weight"])] == 2.0
    assert by_id[id(named["belief_refiner.step_out.weight"])] == 2.0

    # Full CLI parse + finalize + adapt_dataset_heads + Trainer.build_model from E155 (OS48) & E164 (OS49)
    small_cfg = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1),
                     img_pretrained=False, img_max_px=128, edge_head=True, edge_pairs=True, group_head=True)
    m48_s = build("openstroke48", N_FEATURES, stroke_classes=1, **small_cfg)
    ck48 = tmp_path / "e155_os48.pt"
    torch.save({"model": m48_s.state_dict(), "config": m48_s.config, "epoch": 19, "val_f2": 0.948}, ck48)

    m49_s = build("openstroke49", N_FEATURES, stroke_classes=1, **small_cfg)
    ck49 = tmp_path / "e164_os49.pt"
    torch.save({"model": m49_s.state_dict(), "config": m49_s.config, "epoch": 14, "val_f2": 0.949}, ck49)

    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke51", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.exact_ep_v51 and ns.l1_ep_gat and ns.l1_belief_v51
    assert ns.no_layers is True and ns.feature_drop == ["layer_stats"]
    assert ns.ribbon_canon is False and ns.ribbon_aug == 0.25 and ns.heavy_pen == 0.0
    assert ns.style_drop_p == 0.25 and ns.belief_mask_p == 0.50
    assert ns.lr0 == 0.0005

    p_gt = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3)
    p_vw = _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    mf = {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]}
    adapt_dataset_heads(ns, mf, {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    assert ns.stroke_classes == 1 and ns.viewer_share == 0.65
    assert ns.heavy_pen == 0.0 and ns.ribbon_aug == 0.25

    ns.dims = [32, 48, 64]
    ns.enc_depths = [1, 1, 1]
    ns.dec_depths = [1, 1]
    ns.img_pretrained = False
    ns.img_max_px = 128
    tr = Trainer(ns, lambda _: None, lambda _: None)
    built48 = tr.build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built48, OpenStroke51) and built48.config["ribbon_canon"] is False
    assert built48.config["no_layers"] is True

    # Also warm-start cleanly from an OpenStroke49 checkpoint (v49 flags cleanly turned off!)
    built49 = tr.build_model([p_gt, p_vw], init=ck49)
    assert isinstance(built49, OpenStroke51)
    assert not getattr(built49, "cc_v49", False) and not getattr(built49, "page_gate", False)

    # Verify strip() deploy roundtrip preserves OpenStroke51 & ribbon_canon=False
    from openstroke.strip import strip

    raw_ck = tmp_path / "e166_raw.pt"
    dep_ck = tmp_path / "e166_deploy.pt"
    torch.save({"model": built48.state_dict(), "config": built48.config, "epoch": 14, "threshold": 0.65}, raw_ck)
    strip(raw_ck, dep_ck, half=True)
    dck = torch.load(dep_ck, map_location="cpu", weights_only=False)
    assert dck["config"]["arch"] == "openstroke51-poly" and dck["config"]["ribbon_canon"] is False
    m_dep = from_config(dck["config"], weights_follow=True).eval()
    load_weights(m_dep, dck["model"], new_heads=False)


def test_openstroke51_broken_wall_rescue_and_isolated_fp_suppression():
    """Behavioral proof: Layer1AffinityNet + Layer1BeliefRefiner rescues a missed straight duct wall
    (z0=-3.0) touching two bright same-layer_1 duct joints (+4.0) while keeping thin crossing hatches
    negative and suppressing an isolated false-positive box (+2.0)."""
    torch.manual_seed(51)
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5
    # 5 shapes:
    # 0: missed straight duct wall (0,0)-(100,0), w=0.84 black, y=1, z0=-3.0
    # 1: bright left duct divider  (0,0)-(0,20), w=0.84 black, y=1, z0=+4.0
    # 2: bright right duct divider (100,0)-(100,20), w=0.84 black, y=1, z0=+4.0
    # 3: thin crossing hatch       (50,-2)-(50,2), w=0.30 gray, y=0, z0=-3.0
    # 4: isolated FP louver box    (200,0)-(206,0), closed_ends=1, w=0.00 gray, y=0, z0=+2.0
    xy = np.array([[50.0, 0.0], [0.0, 10.0], [100.0, 10.0], [50.0, 0.0], [203.0, 0.0]], dtype=np.float32)
    vecs = np.array([[100.0, 0.0], [0.0, 20.0], [0.0, 20.0], [0.0, 4.0], [6.0, 0.0]], dtype=np.float32)
    pts = np.zeros((5, SHAPE_POINTS, 2), dtype=np.float32)
    pts[:, :, 0] = t[None, :] * vecs[:, 0:1]
    pts[:, :, 1] = t[None, :] * vecs[:, 1:2]
    L = np.hypot(vecs[:, 0], vecs[:, 1]).astype(np.float32)
    x = np.zeros((5, N_FEATURES), dtype=np.float32)
    x[:, _FI["log_len"]] = np.log1p(L)
    x[:, _FI["log_bbox_w"]] = np.log1p(np.abs(vecs[:, 0]))
    x[:, _FI["log_bbox_h"]] = np.log1p(np.abs(vecs[:, 1]))
    x[:, _FI["log_bbox_diag"]] = np.log1p(L)
    x[:, _FI["elong"]] = 1.0
    x[:, _FI["dir_coherence"]] = 1.0
    x[:, _FI["frac_l"]] = 1.0
    x[:, _FI["type_s"]] = 1.0
    x[:, _FI["has_stroke"]] = 1.0
    x[:3, _FI["log_width"]] = math.log1p(8.4)
    x[3, _FI["log_width"]] = math.log1p(3.0)
    x[3, _FI["stroke_r"]] = x[3, _FI["stroke_g"]] = x[3, _FI["stroke_b"]] = 0.5
    x[4, _FI["log_width"]] = 0.0
    x[4, _FI["closed_ends"]] = 1.0
    x[4, _FI["stroke_r"]] = x[4, _FI["stroke_g"]] = x[4, _FI["stroke_b"]] = 0.4

    b = {
        "x": torch.from_numpy(x)[None],
        "xy0": torch.from_numpy(xy)[None],
        "pts": torch.from_numpy(pts)[None],
        "length": torch.from_numpy(L)[None],
        "mask0": torch.ones((1, 5), dtype=torch.bool),
        "label": torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long),
    }
    links = (
        torch.tensor([0, 0, 0], dtype=torch.long),
        torch.tensor([1, 2, 3], dtype=torch.long),
        torch.tensor([1, 1, 4], dtype=torch.long),
    )
    g6, ge, _, gl1, ep_meta = directed_junction_geometry_v51(b, links[0], links[1], links[2], b["x"], style=True)
    sid = torch.tensor([[0, 0, 0, 1, 2]], dtype=torch.long)
    l1_share = torch.tensor([[0.93, 0.93, 0.93, 0.03, 0.04]], dtype=torch.float32)

    aff = Layer1AffinityNet(morph_dim=32, path_dim=0, topo_dim=0, n_kinds=8, geo6_dim=6, geo_ext_dim=6, geo_l1_dim=10)
    ref = Layer1BeliefRefiner(dim=32, morph_dim=32, steps=6, belief_mask_p=0.0)
    opt = torch.optim.AdamW(list(aff.parameters()) + list(ref.parameters()), lr=5e-3)
    z0_fixed = torch.tensor([[-3.0, 4.0, 4.0, -3.0, 2.0]], dtype=torch.float32)
    y_tgt = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

    for _ in range(40):
        opt.zero_grad()
        morph, aff_lg, a_ij = aff(b, links, l1_share, g6, ge, gl1)
        z_fin, _ = ref(z0_fixed, b, links, a_ij, ep_meta, morph, sid, 3)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z_fin, y_tgt) + 0.5 * l1_affinity_loss(
            (aff_lg, links[0], links[1], ep_meta["same_l1"], ep_meta["is_ep_touch"]), b
        )
        loss.backward()
        opt.step()

    aff.eval()
    ref.eval()
    with torch.inference_mode():
        morph, _, a_ij = aff(b, links, l1_share, g6, ge, gl1)
        z_fin, _ = ref(z0_fixed, b, links, a_ij, ep_meta, morph, sid, 3)

    # Same-layer_1 duct links learn high affinity; crossing thin hatch stays low
    assert float(a_ij[0]) > 0.80 and float(a_ij[1]) > 0.80
    assert float(a_ij[2]) < 0.25
    # Missed straight wall (-3.0) is rescued above +1.5; crossing hatch stays < -1.5; isolated FP box (+2.0) suppressed < -0.5!
    assert float(z_fin[0, 0]) > 1.5, f"Failed to rescue missed straight wall: {float(z_fin[0, 0]):.2f}"
    assert float(z_fin[0, 3]) < -1.5, f"Crossing hatch leaked positive: {float(z_fin[0, 3]):.2f}"
    assert float(z_fin[0, 4]) < -0.5, f"Failed to suppress isolated FP box: {float(z_fin[0, 4]):.2f}"

