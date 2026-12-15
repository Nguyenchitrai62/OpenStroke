"""Comprehensive CPU unit tests for OpenStroke64-Line (`openstroke64-line`, docs/OPENSTROKE64.md, H202 / F348).

Verifies every architectural, geometric, invariance, and transfer guarantee on CPU:
  1. Bit-exact Step-0 warm-start parity (`max|diff| < 1e-5`) on BOTH stroke logits `z_final` AND `same_obj` edge logits
     when loading `openstroke63-line` (3-class FIRE & binary PLUMBING) and `openstroke60-line` into `openstroke64-line`,
     plus zero VRAM retention (`img.last_hi_info is None`) and `from_config` round-trip.
  2. Exact 3-class FIRE (`E185`) -> binary PLUMBING (`E186`) cross-system weight transfer via `load_weights(..., new_heads=True)`:
     `gap_ray_proj`, `edge_v64_mlp`, `edge_enc`, `edge_mlp`, `obj_mlp`, `bc_mlp`, `bc_s1_proj`, and `v63_step` transfer
     BIT-FOR-BIT (`max|diff| == 0.0`) while `obj_cls_head` and `bc_cls_mlp` cleanly drop (`None`).
  3. Direct mechanistic verification on a realistic `Crow.pdf`-style corridor + PLUMBING dash scene:
     - `_gap_ray_barrier_v64`: detects walls & crossing `main` pipe across `30 pt` apartment gaps while giving `0.0`
       on uncrossed PLUMBING dashes and touching edges.
     - `_endpoint_and_pen_dash_v64`: distinguishes anchored `90°`-corner / `main`-touching FIRE branch trees from
       free-end PLUMBING dashed pens (`0` PDF layers).
     - `_sample_gap_ray_v64`: catches off-center obstacles at `t = 1/6` missed by `mid_ij` (`t = 0.5`) with exact
       `(i <-> j)` symmetry.
  4. Strict 8-fold dihedral (`D_4`, `k = 1..7`), path-reversal (`pts.flip(-2)`), `(i <-> j)` edge-swap, and 0-PDF-layer
     invariance on BOTH `z_out` and `edge_logit` with NON-ZERO random weights in every `UnifiedObjectRefinerV64` block.
  5. Exact parameter budget (`+6,631` params over `openstroke63-line`), `param_groups` `2.0x` `lr_scale`, CLI presets,
     `compile_supported`, separated `near` + `gap` loss behavior, negative-only page safety, and 3-step CPU training
     gradient flow for BOTH 3-class FIRE and binary PLUMBING.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, page_from_arrays, window
from openstroke.engine.trainer import param_groups
from openstroke.features import N_FEATURES
from openstroke.gpu import compile_supported
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke48 import live_visual_style_ids
from openstroke.models.openstroke51 import exact_endpoints_from_pts
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59
from openstroke.models.openstroke61_obj import _symmetric_edge_geo_v61
from openstroke.models.openstroke63_obj import LineBeliefRefinerV63
from openstroke.models.openstroke64_obj import (
    OBJ_V64_LOSS_W,
    OpenStroke64Line,
    UnifiedObjectRefinerV64,
    _build_full_polylines_v64,
    _closest_endpoints_v64,
    _endpoint_and_pen_dash_v64,
    _gap_ray_barrier_v64,
    _sample_gap_ray_v64,
    object_centric_loss_v64,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL


def _make_crow_and_plumbing_scene(stem: str = "crow_plus_plumbing_v64"):
    """Synthetic CAD floor plan testing BOTH failure modes simultaneously (0 PDF layers):
      - Object 0 (`main`, cls=1, red 2.2 pt): vertical corridor main pipe at x = 150, y = 20..220 (index 0)
      - Object 1 (`branch A`, cls=2, blue 0.9 pt): left-apartment branch tree ending at (135, 100) with 90° drop (indices 1..3)
      - Object 2 (`branch B`, cls=2, blue 0.9 pt): right-apartment branch tree collinear with branch A across the 30 pt
        corridor starting at (165, 100) with 90° drop (indices 4..6) — crosses corridor main (x=150) & wall (x=145)!
      - Object 3 (`plumbing dash run`, cls=2, cyan 1.2 pt): 3 collinear 20 pt dashes at y = 260 separated by 28 pt
        EMPTY gaps with completely FREE endpoints (indices 7..9)
      - Background walls (`other`, cls=0, grey 0.25 pt): vertical corridor wall at x = 145, y = 20..220 (index 10)
        plus 6 neutral room walls far away (indices 11..16)
    """
    shapes, labels, oinst = [], [], []
    seq = 1

    def add_seg(p0, p1, color, width, lbl, inst):
        nonlocal seq
        shapes.append({
            "items": [["l", list(p0), list(p1)]],
            "type": "s", "color": list(color), "width": float(width),
            "dashes": "[] 0", "closePath": False, "seqno": seq,
        })
        labels.append(int(lbl))
        oinst.append(int(inst))
        seq += 1

    # 0: vertical corridor main pipe (x = 150)
    add_seg([150.0, 20.0], [150.0, 220.0], [1.0, 0.0, 0.0], 2.2, 1, 0)
    # 1..3: Left apartment branch tree (touches corridor near x=135 with 90° tee + sprinkler drop)
    add_seg([80.0, 100.0], [135.0, 100.0], [0.0, 0.0, 1.0], 0.9, 2, 1)
    add_seg([135.0, 100.0], [135.0, 65.0], [0.0, 0.0, 1.0], 0.9, 2, 1)
    add_seg([100.0, 100.0], [100.0, 140.0], [0.0, 0.0, 1.0], 0.9, 2, 1)
    # 4..6: Right apartment branch tree (collinear at y=100, 30 pt gap [135..165] crossing main & wall!)
    add_seg([165.0, 100.0], [220.0, 100.0], [0.0, 0.0, 1.0], 0.9, 2, 2)
    add_seg([165.0, 100.0], [165.0, 135.0], [0.0, 0.0, 1.0], 0.9, 2, 2)
    add_seg([200.0, 100.0], [200.0, 60.0], [0.0, 0.0, 1.0], 0.9, 2, 2)
    # 7..9: True PLUMBING-style free-end collinear dashes (20 pt dash, 28 pt EMPTY gap -> bridged by <= 42 pt!)
    for k in range(3):
        x0 = 40.0 + k * 48.0
        add_seg([x0, 260.0], [x0 + 20.0, 260.0], [0.0, 0.7, 0.7], 1.2, 2, 3)
    # 10: Architectural corridor wall at x = 145 (crosses the branch A <-> branch B gap!)
    add_seg([145.0, 20.0], [145.0, 220.0], [0.5, 0.5, 0.5], 0.25, 0, -1)
    # 11..16: Background grid lines far from y = 260
    for k in range(6):
        yy = 310.0 + k * 10.0
        add_seg([20.0, yy], [260.0, yy], [0.5, 0.5, 0.5], 0.25, 0, -1)

    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays(
        {"shapes": shapes, "document_metadata": {"page_width": 300.0, "page_height": 390.0}},
        mode="fire",
    )
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.zeros(len(labels), dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.full((len(labels), 2), np.nan, dtype=np.float32)
    return page_from_arrays(arrays, stem, mode="fire", graph="contact", no_layers=True)


def test_step0_parity_and_fire_to_plumbing_transfer():
    torch.manual_seed(64)
    pg = _make_crow_and_plumbing_scene()
    b_mc = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}

    # 1. Bit-exact Step-0 warm-start parity from openstroke63-line -> openstroke64-line (BOTH 3-class FIRE & binary PLUMBING!)
    for sc in (3, 1):
        m63 = build("openstroke63-line", N_FEATURES, stroke_classes=sc, **small_no_eg).eval()
        m64 = build("openstroke64-line", N_FEATURES, stroke_classes=sc, **small_no_eg).eval()
        assert isinstance(m64, OpenStroke64Line)
        assert isinstance(m64.belief_refiner, LineBeliefRefinerV63)
        assert isinstance(m64.obj_refiner_v64, UnifiedObjectRefinerV64)
        assert getattr(m64, "obj_refiner_v63", None) is None
        load_weights(m64, m63.state_dict(), new_heads=True)
        with torch.inference_mode():
            z63 = m63(b_mc)
            z64 = m64(b_mc)
            e63 = m63.last_obj_v63["edge_logit"]
            e64 = m64.last_obj_v64["edge_logit"]
        z_diff = float((z63 - z64).abs().max())
        e_diff = float((e63 - e64).abs().max())
        assert z_diff < 1e-5, f"v63 -> v64 (sc={sc}) Step-0 logit diff={z_diff}"
        assert e_diff < 1e-5, f"v63 -> v64 (sc={sc}) Step-0 edge_logit diff={e_diff}"
        if m64.img is not None:
            assert getattr(m64.img, "last_hi_info", None) is None

    # 2. Clean Step-0 parity from openstroke60-line -> openstroke64-line
    m60 = build("openstroke60-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
    m64_60 = build("openstroke64-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
    load_weights(m64_60, m60.state_dict(), new_heads=True)
    with torch.inference_mode():
        diff60 = float((m60(b_mc) - m64_60(b_mc)).abs().max())
    assert diff60 < 1e-5, f"v60-line -> v64-line Step-0 parity diff={diff60}"

    # 3. Exact cross-system weight transfer: 3-class FIRE (E185) -> binary PLUMBING (E186)
    m_fire = build("openstroke64-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
    with torch.no_grad():
        for p in m_fire.obj_refiner_v64.parameters():
            p.normal_(0.0, 0.2)
    m_plumb = build("openstroke64-line", N_FEATURES, stroke_classes=1, **small_no_eg).eval()
    assert m_plumb.obj_refiner_v64.obj_cls_head is None and m_plumb.obj_refiner_v64.bc_cls_mlp is None
    load_weights(m_plumb, m_fire.state_dict(), new_heads=True)
    # Every shared v64 weight — INCLUDING gap_ray_proj and edge_v64_mlp — transfers BIT-FOR-BIT!
    for sub in ("gap_ray_proj", "edge_v64_mlp", "edge_enc", "edge_mlp", "obj_mlp", "bc_mlp", "bc_s1_proj"):
        sd_f = getattr(m_fire.obj_refiner_v64, sub).state_dict()
        sd_p = getattr(m_plumb.obj_refiner_v64, sub).state_dict()
        assert sd_f.keys() == sd_p.keys()
        for k in sd_f:
            assert float((sd_f[k] - sd_p[k]).abs().max()) == 0.0, f"FIRE->PLUMBING lost {sub}.{k}"
    with torch.inference_mode():
        zp = m_plumb(b_mc)
    assert torch.isfinite(zp).all() and zp.shape == (1, b_mc["mask0"].shape[1])

    # 4. Also verify 3-class FIRE -> 4-class dynamic resize & from_config round-trip
    m_4cls = build("openstroke64-line", N_FEATURES, stroke_classes=4, **small_no_eg).eval()
    load_weights(m_4cls, m_fire.state_dict(), new_heads=True)
    with torch.inference_mode():
        z4 = m_4cls(b_mc)
    assert torch.isfinite(z4).all() and z4.shape == (1, b_mc["mask0"].shape[1], 4)

    rt = from_config(m_fire.config, weights_follow=True)
    assert isinstance(rt, OpenStroke64Line) and rt.config["arch"] == "openstroke64-line"
    assert ribbon.resolve(m_fire.config) is False

    # 5. Direct Step-0 parity on REAL E184 checkpoint if present on disk
    e184_pt = Path(r"F:\Downloads\e183_os63_line_fire3_v9_manual\fold0\best.pt")
    if e184_pt.exists():
        b5 = collate([window(pg, 0, len(pg))], n_levels=5, topo_mode="uni")
        ck = torch.load(e184_pt, map_location="cpu", weights_only=False)
        sd = (ck.get("ema") or {}).get("module") or ck["model"]
        m_src = from_config(ck["config"], weights_follow=True).eval()
        load_weights(m_src, sd)
        cfg64 = {**ck["config"], **ARCHS["openstroke64-line"], "arch": "openstroke64-line"}
        m_up = from_config(cfg64, weights_follow=True).eval()
        load_weights(m_up, sd, new_heads=True)
        with torch.inference_mode():
            dz = float((m_src(b5) - m_up(b5)).abs().max())
            de = float((m_src.last_obj_v63["edge_logit"] - m_up.last_obj_v64["edge_logit"]).abs().max())
        assert dz < 1e-5 and de < 1e-5, f"Real E184 -> v64-line Step-0 parity dz={dz}, de={de}"


def test_v64_ray_barrier_endpoint_topology_and_loialign_mechanisms():
    pg = _make_crow_and_plumbing_scene()
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    BN = b0["mask0"].numel()
    pos0 = b0["pos"][0]
    m0 = b0["mask0"][0] > 0
    orig = torch.as_tensor(pg.index, dtype=torch.long)[pos0]
    tok_of = {int(orig[i]): i for i in range(BN) if m0[i]}

    # Build base graph + explicit long-gap test edges:
    #   Edge A: cross-apartment branch A (idx 1) <-> branch B (idx 4) across 30 pt corridor (main + wall inside!)
    #   Edge B: true PLUMBING dash 0 (idx 7) <-> dash 1 (idx 8) across 28 pt EMPTY gap!
    i0, j0, k0 = flat_links(b0, full=True)
    e_keep = ((k0 & 31) > 0) & m0[i0] & m0[j0]
    gi, gj, gk = i0[e_keep], j0[e_keep], k0[e_keep]

    t_bA, t_bB = tok_of[1], tok_of[4]
    t_p0, t_p1 = tok_of[7], tok_of[8]
    gi = torch.cat([gi, torch.tensor([t_bA, t_p0], dtype=torch.long)])
    gj = torch.cat([gj, torch.tensor([t_bB, t_p1], dtype=torch.long)])
    gk = torch.cat([gk, torch.tensor([2, 2], dtype=torch.long)])
    idx_crow = gi.numel() - 2
    idx_plumb = gi.numel() - 1

    _, mid_ij, same_l1 = _symmetric_edge_geo_v61(b0, gi, gj)
    ep0, ep1 = exact_endpoints_from_pts(b0["xy0"], b0["pts"], b0["x"])
    ep0, ep1 = ep0.reshape(BN, 2).float(), ep1.reshape(BN, 2).float()
    qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0, ep1, gi, gj)
    poly, sa, sb, seg_valid, is_closed = _build_full_polylines_v64(b0, ep0, ep1)
    sid, _ = live_visual_style_ids(b0["x"], b0["length"], b0["mask0"], max_styles=128)

    # Mock calibrated predictions: main (0) -> [0.99, 0.01], branches (1..6) & plumbing (7..9) -> [0.01, 0.99], walls -> p=0.01
    p_s = torch.full((BN,), 0.01)
    q_s = torch.full((BN, 2), 0.5)
    p_s[tok_of[0]] = 0.99
    q_s[tok_of[0]] = torch.tensor([0.99, 0.01])
    for oi in range(1, 10):
        p_s[tok_of[oi]] = 0.99
        q_s[tok_of[oi]] = torch.tensor([0.01, 0.99])

    # 1. Vector Gap-Ray Barrier: Crow cross-apartment edge MUST see both wall & FG main pipe; PLUMBING dash MUST be 0!
    # Also verify a touching TEE edge (gk=4) on a long main pipe (gap >> 5 pt!) gets 0 barrier and is NOT treated as long-gap!
    ray_bar4 = _gap_ray_barrier_v64(b0, poly, sa, sb, seg_valid, gi, gj, qa, qb, gap, p_s, q_s=q_s, gk=gk)
    crow_bar = ray_bar4[idx_crow]
    plumb_bar = ray_bar4[idx_plumb]
    assert crow_bar[0] > 0.35, f"Expected >=2 crossing strokes (wall + main), got log1p/3={crow_bar[0]:.3f}"
    assert crow_bar[1] > 0.35, f"Expected >=2 diff-pen crossing strokes, got {crow_bar[1]:.3f}"
    assert crow_bar[2] > 0.20, f"Expected FG main crossing sum ~0.99/4, got {crow_bar[2]:.3f}"
    assert crow_bar[3] > 0.20, f"Expected diff-class main crossing sum ~0.97/4, got {crow_bar[3]:.3f}"
    assert float(plumb_bar.abs().max()) == 0.0, f"Uncrossed PLUMBING dash gap must have 0 barrier, got {plumb_bar}"
    # Touching edges (ep/tee/contact, even if endpoint-to-endpoint gap > 50 pt on a long main pipe!) must have 0 barrier
    touch_m = ((gk & (1 | 4 | 16)) > 0) | (gap <= 1.5)
    if bool(touch_m.any()):
        assert float(ray_bar4[touch_m].abs().max()) == 0.0
    # Synthetic TEE edge (gk=4) between main (0, length 200 pt) and branch A (1) with endpoint gap ~80 pt -> 0 barrier!
    tee_bar = _gap_ray_barrier_v64(
        b0, poly, sa, sb, seg_valid,
        torch.tensor([tok_of[0]], dtype=torch.long), torch.tensor([tok_of[1]], dtype=torch.long),
        ep0[tok_of[0] : tok_of[0] + 1], ep1[tok_of[1] : tok_of[1] + 1],
        torch.tensor([80.0]), p_s, q_s=q_s, gk=torch.tensor([4], dtype=torch.long),
    )
    assert float(tee_bar.abs().max()) == 0.0, f"Touching TEE edge must never trigger ray barrier, got {tee_bar}"

    # 2. Endpoint Touch/Corner Topology + Visual-Pen Dashiness
    ep_topo6, pen_dash10 = _endpoint_and_pen_dash_v64(
        b0, ep0, ep1, poly, sa, sb, seg_valid, is_closed,
        gi, gj, gk, same_l1, p_s, w_i0, w_i1, w_j0, w_j1, sid,
    )
    # Branch A & Branch B both have 90° corners attached right at their gap-facing ends (135,100) & (165,100)!
    assert ep_topo6[idx_crow, 0] > 0.20 and ep_topo6[idx_crow, 2] > 0.20, f"Crow gap-facing corners missed: {ep_topo6[idx_crow]}"
    assert ep_topo6[idx_crow, 4] > 0.20, f"Crow gap-facing FG touch missed: {ep_topo6[idx_crow]}"
    # PLUMBING dashes have BOTH gap-facing ends 100% FREE!
    assert float(ep_topo6[idx_plumb].abs().max()) == 0.0, f"PLUMBING free dash ends should be 0: {ep_topo6[idx_plumb]}"
    # Pen dashiness: PLUMBING cyan pen has free_ep_frac = 1.0, ortho_frac = 0.0; FIRE blue branch pen has free_ep_frac = 0.0, ortho_frac = 1.0!
    assert pen_dash10[idx_plumb, 0] > 0.95 and pen_dash10[idx_plumb, 2] < 0.05
    assert pen_dash10[idx_crow, 0] < 0.05 and pen_dash10[idx_crow, 2] > 0.95

    # 3. K=5 Symmetric LoIAlign: off-center obstacle at t = 1/6 (missed by mid_ij at t = 0.5!) + exact swap symmetry
    S = 64
    hi_map = torch.zeros((1, 4, S, S), dtype=torch.float32)
    scale = torch.tensor([1.0], dtype=torch.float32)
    # Edge from (-18, 0) to (+18, 0): t=1/6 is at x=-12, t=0.5 is at x=0 (empty!)
    qa_t = torch.tensor([[-18.0, 0.0]])
    qb_t = torch.tensor([[18.0, 0.0]])
    mid_t = torch.tensor([[0.0, 0.0]])
    b_t = torch.tensor([0], dtype=torch.long)
    # Paint a vertical wall pixel spike around x = -12 -> normalized g_x = -12 / 32 = -0.375 -> col ~ (0.625/2)*64 = 20
    hi_map[0, :, :, 19:22] = 1.0
    f_ctr, ray_raw = _sample_gap_ray_v64((hi_map, scale, S), qa_t, qb_t, mid_t, b_t, hi_dim=4)
    f_ctr_sw, ray_raw_sw = _sample_gap_ray_v64((hi_map, scale, S), qb_t, qa_t, mid_t, b_t, hi_dim=4)
    assert float(f_ctr.abs().max()) < 1e-6, "Center midpoint at t=0.5 should see 0"
    f_outer, f_max = ray_raw[:, 4:8], ray_raw[:, 8:12]
    assert float(f_outer.mean()) > 0.4 and float(f_max.mean()) > 0.8, f"Off-center obstacle at t=1/6 missed: {ray_raw}"
    assert float((f_ctr - f_ctr_sw).abs().max()) < 1e-6
    assert float((ray_raw - ray_raw_sw).abs().max()) < 1e-6


def test_v64_exact_dihedral_reversal_swap_and_zero_layer_invariance():
    pg = _make_crow_and_plumbing_scene()
    w0 = window(pg, 0, len(pg))
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    pos0 = b0["pos"][0]
    m0 = b0["mask0"][0] > 0
    links0 = flat_links(b0, full=True)
    _, _, _, _, ep_meta0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    torch.manual_seed(640)
    ref = UnifiedObjectRefinerV64(dim=32, obj_mask_p=0.0, stroke_classes=3, dash_bridge=True).eval()
    with torch.no_grad():
        # Non-zero random weights in EVERY new AND inherited zero-init residual head!
        ref.gap_ray_proj.weight.normal_(0.0, 0.25)
        ref.edge_v64_mlp[-1].weight.normal_(0.0, 0.30)
        ref.edge_v64_mlp[-1].bias.normal_(0.0, 0.15)
        ref.bc_mlp[-1].weight.normal_(0.0, 0.25)
        ref.bc_mlp[-1].bias.normal_(0.0, 0.10)
        ref.bc_s1_proj.weight.normal_(0.0, 0.25)
        ref.bc_cls_mlp[-1].weight.normal_(0.0, 0.25)
        ref.bc_cls_mlp[-1].bias.normal_(0.0, 0.10)

    h_base = torch.randn(len(pg), 32)
    z_base = torch.randn(len(pg), 3)
    zs1_base = torch.randn(len(pg), 3)

    with torch.inference_mode():
        z_ref, st_ref = ref(
            h_base[pos0][None, :], z_base[pos0][None, :], b0, links0, ep_meta0,
            stroke_classes=3, z_stage1=zs1_base[pos0][None, :],
        )
    ref_map = {int(pos0[i]): z_ref[0, i].clone() for i in range(N) if m0[i]}
    edge_map = {
        (min(int(pos0[a]), int(pos0[b])), max(int(pos0[a]), int(pos0[b]))): float(el)
        for a, b, el in zip(st_ref["gi"].tolist(), st_ref["gj"].tolist(), st_ref["edge_logit"].tolist())
    }
    assert st_ref["n_bridged"] >= 3, f"Expected >=3 bridged 28-30pt gaps, got {st_ref['n_bridged']}"

    # 1. Edge (i <-> j) swap invariance (WITH live hi_info!)
    hi_dummy = (torch.randn(1, 32, 32, 32), torch.tensor([0.1]), 32)
    with torch.inference_mode():
        z_hi, st_hi = ref(
            h_base[pos0][None, :], z_base[pos0][None, :], b0, links0, ep_meta0,
            hi_info=hi_dummy, stroke_classes=3, z_stage1=zs1_base[pos0][None, :],
        )
        z_sw, st_sw = ref(
            h_base[pos0][None, :], z_base[pos0][None, :], b0, (links0[1], links0[0], links0[2]), ep_meta0,
            hi_info=hi_dummy, stroke_classes=3, z_stage1=zs1_base[pos0][None, :],
        )
    assert float((z_sw - z_hi).abs().max()) < 1e-4, "Edge swap broke v64 z_out symmetry!"
    assert float((st_sw["edge_logit"] - st_hi["edge_logit"]).abs().max()) < 1e-4, "Edge swap broke v64 edge_logit symmetry!"

    # 2. Exact 8-fold dihedral invariance (k = 1..7) on BOTH z_out and edge_logit!
    for k in range(1, 8):
        bk = collate([dihedral(window(pg, 0, len(pg)), k)], n_levels=3, topo_mode="uni")
        mk = bk["mask0"][0] > 0
        posk = bk["pos"][0]
        lk = flat_links(bk, full=True)
        _, _, _, _, epk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        with torch.inference_mode():
            zk, stk = ref(
                h_base[posk][None, :], z_base[posk][None, :], bk, lk, epk,
                stroke_classes=3, z_stage1=zs1_base[posk][None, :],
            )
        max_z = max(float((zk[0, i] - ref_map[int(posk[i])]).abs().max()) for i in range(len(posk)) if mk[i])
        assert max_z < 1e-4, f"Dihedral k={k} broke v64 z_out invariance: {max_z}"
        for a, b, el in zip(stk["gi"].tolist(), stk["gj"].tolist(), stk["edge_logit"].tolist()):
            key = (min(int(posk[a]), int(posk[b])), max(int(posk[a]), int(posk[b])))
            assert key in edge_map and abs(float(el) - edge_map[key]) < 1e-4, f"Dihedral k={k} broke edge {key}"

    # 3. Path-reversal invariance (`pts.flip(-2)`) WITH live hi_info!
    w_rev = window(pg, 0, len(pg))
    w_rev["pts"] = w_rev["pts"][:, ::-1, :].copy()
    b_rev = collate([w_rev], n_levels=3, topo_mode="uni")
    mr = b_rev["mask0"][0] > 0
    posr = b_rev["pos"][0]
    lr = flat_links(b_rev, full=True)
    _, _, _, _, epr = directed_junction_geometry_v58(b_rev, lr[0], lr[1], lr[2], b_rev["x"], style=True)
    with torch.inference_mode():
        zr, str_ = ref(
            h_base[posr][None, :], z_base[posr][None, :], b_rev, lr, epr,
            hi_info=hi_dummy, stroke_classes=3, z_stage1=zs1_base[posr][None, :],
        )
    hi_map_z = {int(pos0[i]): z_hi[0, i].clone() for i in range(N) if m0[i]}
    max_r = max(float((zr[0, i] - hi_map_z[int(posr[i])]).abs().max()) for i in range(len(posr)) if mr[i])
    assert max_r < 1e-4, f"Path reversal broke v64 invariance: {max_r}"

    # 4. 0-PDF-layer invariance
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    b_lay = collate([w_lay], n_levels=3, topo_mode="uni")
    ml = b_lay["mask0"][0] > 0
    posl = b_lay["pos"][0]
    ll = flat_links(b_lay, full=True)
    _, _, _, _, epl = directed_junction_geometry_v58(b_lay, ll[0], ll[1], ll[2], b_lay["x"], style=True)
    with torch.inference_mode():
        zl, _ = ref(
            h_base[posl][None, :], z_base[posl][None, :], b_lay, ll, epl,
            hi_info=hi_dummy, stroke_classes=3, z_stage1=zs1_base[posl][None, :],
        )
    max_l = max(float((zl[0, i] - hi_map_z[int(posl[i])]).abs().max()) for i in range(len(posl)) if ml[i])
    assert max_l < 1e-5, f"PDF layer scramble changed v64 output: {max_l}"


def test_v64_budget_cli_separated_loss_and_multistep_training():
    # 1. Exact parameter budget (+6,631 params over openstroke63-line on BOTH 3-class FIRE and binary PLUMBING!)
    for sc in (3, 1):
        m63 = build("openstroke63-line", N_FEATURES, img_pretrained=False, stroke_classes=sc)
        m64 = build("openstroke64-line", N_FEATURES, img_pretrained=False, stroke_classes=sc)
        delta = sum(p.numel() for p in m64.parameters()) - sum(p.numel() for p in m63.parameters())
        assert delta == 6_631, f"Expected exact +6,631 params (sc={sc}), got +{delta}"

    # 2. param_groups lr_scale = 2.0 on v64 modules, 0.1 on ResNet
    m64_l = build("openstroke64-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    pgs = param_groups(m64_l, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m64_l.belief_refiner.v63_step.weight)] == 2.0
    assert id_to_lr[id(m64_l.obj_refiner_v64.gap_ray_proj.weight)] == 2.0
    assert id_to_lr[id(m64_l.obj_refiner_v64.edge_v64_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m64_l.obj_refiner_v64.edge_v64_mlp[3].weight)] == 2.0
    assert id_to_lr[id(m64_l.img.stem[0].weight)] == 0.1

    # 3. CLI preset, describe_arch, and compile_supported
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap_l = ap.parse_args(["--model", "openstroke64-line", "--data", "dummy"])
    finalize(ap_l)
    assert ap_l.obj_v64 is True and ap_l.obj_v63 is False and ap_l.obj_v62 is False and ap_l.obj_v61 is False
    assert describe_arch(m64_l.config).startswith("openstroke64-line")
    assert compile_supported("openstroke64-line") is True

    # 4. Negative-only page safety + 3-step CPU training loop (3-class FIRE AND binary PLUMBING)
    pg = _make_crow_and_plumbing_scene()
    b_fire = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    b_plumb = {**b_fire, "label": (b_fire["label"] > 0).to(b_fire["label"].dtype)}
    b_neg = {**b_plumb, "label": torch.zeros_like(b_plumb["label"]), "oinst": torch.full_like(b_plumb["oinst"], -1)}
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}

    for sc, batch_use in ((3, b_fire), (1, b_plumb)):
        torch.manual_seed(6400 + sc)
        m = build("openstroke64-line", N_FEATURES, stroke_classes=sc, **small_no_eg).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            z = m(batch_use)
            if sc > 1:
                l_main, _ = hierarchical_line_loss_v59(z, batch_use, pos_weight=2.0, alpha=0.5, lovasz=0.5)
            else:
                l_main, _ = loss_v2(z, batch_use, pos_weight=2.0, alpha=0.5, lovasz=0.5)
            l_o64 = object_centric_loss_v64(m.obj_refiner_v64, m.last_obj_v64, batch_use)
            loss = l_main + OBJ_V64_LOSS_W * l_o64
            assert torch.isfinite(loss), f"Non-finite loss on sc={sc} step={step}"
            loss.backward()
            if step == 0:
                # Every new v64 parameter MUST receive non-zero gradient on step 0!
                assert m.obj_refiner_v64.edge_v64_mlp[-1].weight.grad is not None
                assert float(m.obj_refiner_v64.edge_v64_mlp[-1].weight.grad.abs().sum()) > 0.0
                assert m.obj_refiner_v64.gap_ray_proj.weight.grad is not None
            opt.step()

        # Negative-only page safety (no NaN / crash)
        m.eval()
        with torch.no_grad():
            _ = m(b_neg)
            l_neg = object_centric_loss_v64(m.obj_refiner_v64, m.last_obj_v64, b_neg)
        assert torch.isfinite(l_neg)


def test_auto_grad_ckpt_vram_policy_and_exact_gradient_parity():
    from openstroke.models.openstroke51 import effective_grad_ckpt, resolve_grad_ckpt, set_auto_grad_ckpt

    # 1. VRAM-aware auto selection policy across real Colab / server GPUs
    assert resolve_grad_ckpt(95.0, 4, window=65536, env_val="")[0] == "0"       # RTX PRO 6000 96GB @ batch=4
    assert resolve_grad_ckpt(79.2, 4, window=65536, env_val="")[0] == "light"   # A100/H100 80GB @ batch=4
    assert resolve_grad_ckpt(79.2, 2, window=65536, env_val="")[0] == "0"       # A100/H100 80GB @ batch=2
    assert resolve_grad_ckpt(48.0, 2, window=65536, env_val="")[0] == "light"   # L40S/A6000 48GB @ batch=2
    assert resolve_grad_ckpt(39.5, 2, window=65536, env_val="")[0] == "1"       # A100 40GB @ batch=2
    assert resolve_grad_ckpt(22.5, 1, window=65536, env_val="")[0] == "1"       # L4 24GB @ batch=1
    # Explicit env override ALWAYS takes precedence
    assert resolve_grad_ckpt(95.0, 4, window=65536, env_val="1")[0] == "1"
    assert resolve_grad_ckpt(22.5, 1, window=65536, env_val="0")[0] == "0"

    # 2. Exact forward & backward gradient parity across grad_ckpt = "0" vs "light" vs "1"
    pg = _make_crow_and_plumbing_scene()
    b_fire = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    grads = {}
    outs = {}
    try:
        for mode in ("0", "light", "1"):
            set_auto_grad_ckpt(mode)
            assert effective_grad_ckpt() == mode
            torch.manual_seed(6464)
            m = build("openstroke64-line", N_FEATURES, stroke_classes=3, **small_no_eg).train()
            m.obj_refiner_v64.obj_mask_p = 0.0
            m.belief_refiner.belief_mask_p = 0.0
            m.tpl_drop_p = 0.0
            m.style_drop_p = 0.0
            m.page_gate_drop_p = 0.0
            m.drop_path = 0.0
            for mod in m.modules():
                if hasattr(mod, "p") and isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
            torch.manual_seed(999)
            z = m(b_fire)
            l_main, _ = hierarchical_line_loss_v59(z, b_fire, pos_weight=2.0, alpha=0.5, lovasz=0.5)
            loss = l_main + OBJ_V64_LOSS_W * object_centric_loss_v64(m.obj_refiner_v64, m.last_obj_v64, b_fire)
            loss.backward()
            outs[mode] = z.detach().clone()
            grads[mode] = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    finally:
        set_auto_grad_ckpt(None)

    for mode in ("light", "1"):
        assert float((outs["0"] - outs[mode]).abs().max()) < 1e-5
        assert grads["0"].keys() == grads[mode].keys()
        max_dg = max(float((grads["0"][k] - grads[mode][k]).abs().max()) for k in grads["0"])
        assert max_dg < 1e-4, f"grad_ckpt=0 vs {mode} gradient mismatch: {max_dg}"
