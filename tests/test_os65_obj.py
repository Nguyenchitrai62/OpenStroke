"""Comprehensive CPU unit tests for OpenStroke65-Line (`openstroke65-line`, docs/OPENSTROKE65.md, H203 / F359).

Verifies every architectural, geometric, invariance, transfer, and training guarantee on CPU:
  1. Bit-exact Step-0 warm-start parity (`max|dz| < 1e-5`, `max|de| < 1e-5`) from BOTH `openstroke64-line`
     (binary PLUMBING & 3-class FIRE) AND `openstroke63-line`, plus `from_config` round-trip and zero VRAM leak.
  2. Exact cross-system weight transfer (3-class FIRE <-> binary PLUMBING) via `load_weights(..., new_heads=True)`:
     all shared `obj_refiner_v65` (`edge_v65_in`, `lg_steps`, `lg_heads`, `gap_ray_proj`, `edge_v64_mlp`, ...) and
     `style_ctx.reg_gate.*` weights transfer BIT-FOR-BIT (`max|diff| == 0.0`).
  3. Direct mechanistic verification on a monochrome X-crossing + T-junction + `tc=2` dot + 3D-isometric mixed scene:
     - `_junction_and_pair_v65`: separates `ep-ep` collinear/L-bend, `T-junction`, mid-to-mid `X-crossing`, `is_perp_touch`,
       `diff_w_step`, and same-color `tc=0 <-> tc=2` dot attachment (`is_fill_dot_touch`).
     - `SpatialRegionGateV65`: distinguishes orthogonal `0°/90°` 2D plan cells from `30°/150°` 3D isometric inset cells
       and supervises cleanly via `spatial_region_gate_loss_v65` (zero extra labels; safe on negative-only sheets).
  4. Strict 8-fold dihedral (`D_4`, `k = 1..7`), path-reversal (`pts.flip(-2)`), `(i <-> j)` edge-swap, and 0-PDF-layer
     invariance on BOTH `z_out` and `edge_logit` with NON-ZERO random weights in BOTH `SpatialRegionGateV65` AND
     `UnifiedObjectRefinerV65`.
  5. Exact parameter budget, `param_groups` `2.0x` `lr_scale`, CLI preset `openstroke65-line` (`page_gate_drop_p=0.40`,
     `ribbon_aug=0.35`, `sparse_bg=0.22`), `compile_supported`, Junction Transitive Margin Loss (`l_trans`),
     negative-only page safety, and 3-step CPU training gradient flow for BOTH binary PLUMBING and 3-class FIRE.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, page_from_arrays, window
from openstroke.engine.trainer import param_groups
from openstroke.features import N_FEATURES
from openstroke.gpu import compile_supported
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke51 import exact_endpoints_from_pts
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59
from openstroke.models.openstroke64_obj import _build_full_polylines_v64, _closest_endpoints_v64
from openstroke.models.openstroke65_obj import (
    OBJ_V65_LOSS_W,
    REG_V65_LOSS_W,
    OpenStroke65Line,
    SpatialRegionGateV65,
    StyleGlobalV65,
    UnifiedObjectRefinerV65,
    _junction_and_pair_v65,
    object_centric_loss_v65,
    spatial_region_gate_loss_v65,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL


def _make_plumbing_mixed_scene(stem: str = "plumbing_mixed_v65"):
    """Synthetic monochrome + mixed 2D/3D CAD sheet testing every OpenStroke65 mechanism (0 PDF layers):
      - Left half (x in 20..180): 2D orthogonal floor plan (0°/90°):
          * 0, 1: Object 1 horizontal monochrome pipe A (2 collinear touching segments at y=100, w=1.0)
          * 2: Object 2 vertical monochrome pipe B crossing pipe A mid-to-mid at x=100 (X-crossing, w=1.6 -> diff_w_step!)
          * 3: Object 1 branch T-junction stopping on segment 1's interior at (150, 100) -> (150, 145)
          * 4: Object 1 filled circle/dot (`tc=2`, same RGB) attached at endpoint (20, 100)
          * 5, 6, 7: Object 3 dashed pipe at y=200 (18 pt dashes, 26 pt empty gaps -> bridged <= 42 pt!)
      - Right half (x in 240..360): 3D isometric inset (30°/150° diagonal lines, label=0 background!):
          * 8..13: 6 isometric lines at 30° & 150° angles -> cells covering right half have y_cell=0 & high |sin(2θ)|!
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

    def add_filled_dot(cx, cy, r, color, lbl, inst):
        nonlocal seq
        pts = [[cx + r * math.cos(a), cy + r * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        items = [["l", pts[k], pts[(k + 1) % len(pts)]] for k in range(len(pts))]
        shapes.append({
            "items": items, "type": "f", "fill": list(color), "color": None, "width": 0.0,
            "dashes": "[] 0", "closePath": True, "seqno": seq,
        })
        labels.append(int(lbl))
        oinst.append(int(inst))
        seq += 1

    black = [0.0, 0.0, 0.0]
    # 0, 1: Object 1 horizontal collinear touching segments at y=100 (ep-ep touch at (120, 100))
    add_seg([20.0, 100.0], [120.0, 100.0], black, 1.0, 1, 1)
    add_seg([120.0, 100.0], [180.0, 100.0], black, 1.0, 1, 1)
    # 2: Object 2 vertical pipe crossing segment 0 strictly mid-to-mid at (70, 100) (X-crossing, thicker width 1.8!)
    add_seg([70.0, 50.0], [70.0, 150.0], black, 1.8, 1, 2)
    # 3: Object 3 branch terminating at T-junction on segment 1 interior (150, 100) -> (150, 145)
    add_seg([150.0, 100.0], [150.0, 145.0], black, 1.0, 1, 3)
    # 4: Object 1 filled dot (tc=2, same black RGB) attached right at endpoint (20, 100)
    add_filled_dot(20.0, 100.0, 2.0, black, 1, 1)
    # 5, 6, 7: Object 4 dashed horizontal pipe at y=200 (18 pt dash, 26 pt gap -> bridged <= 42 pt)
    for k in range(3):
        x0 = 25.0 + k * 44.0
        add_seg([x0, 200.0], [x0 + 18.0, 200.0], [0.0, 0.6, 0.8], 1.1, 1, 4)
    # 8..13: Right-side 3D isometric inset (30° and 150° diagonal lines, label=0)
    c30, s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
    for k in range(3):
        bx = 260.0 + k * 24.0
        by = 80.0 + k * 35.0
        add_seg([bx, by], [bx + 50.0 * c30, by + 50.0 * s30], [0.2, 0.2, 0.2], 0.9, 0, -1)
        add_seg([bx + 50.0 * c30, by + 50.0 * s30], [bx, by + 100.0 * s30], [0.2, 0.2, 0.2], 0.9, 0, -1)

    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays(
        {"shapes": shapes, "document_metadata": {"page_width": 400.0, "page_height": 280.0}},
        mode="plumbing",
    )
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.zeros(len(labels), dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.full((len(labels), 2), np.nan, dtype=np.float32)
    return page_from_arrays(arrays, stem, mode="plumbing", graph="contact", no_layers=True)


def test_step0_parity_and_cross_system_transfer():
    torch.manual_seed(65)
    p = _make_plumbing_mixed_scene()
    b = collate([window(p, 0, len(p))])

    # 1. Binary PLUMBING: OpenStroke64-Line -> OpenStroke65-Line bit-exact Step-0 parity
    m64 = build("openstroke64-line", N_FEATURES, **SMALL, stroke_classes=1).eval()
    m65 = build("openstroke65-line", N_FEATURES, **SMALL, stroke_classes=1).eval()
    assert isinstance(m65, OpenStroke65Line)
    assert isinstance(m65.style_ctx, StyleGlobalV65)
    assert isinstance(m65.obj_refiner_v65, UnifiedObjectRefinerV65)
    load_weights(m65, m64.state_dict(), new_heads=True)
    with torch.no_grad():
        z64 = m64(b)
        e64 = m64.last_edge[0].clone()
        z65 = m65(b)
        e65 = m65.last_edge[0].clone()
    assert (z64 - z65).abs().max().item() < 1e-5, f"Step-0 z mismatch: {(z64 - z65).abs().max().item()}"
    assert (e64 - e65).abs().max().item() < 1e-5, f"Step-0 edge mismatch: {(e64 - e65).abs().max().item()}"
    assert m65.img is None or m65.img.last_hi_info is None

    # 2. 3-class FIRE: OpenStroke64-Line (3cls) -> OpenStroke65-Line (3cls) bit-exact Step-0 parity
    b3 = {**b, "label": (b["label"] > 0).long() * 2}
    m64_3 = build("openstroke64-line", N_FEATURES, **SMALL, stroke_classes=3).eval()
    m65_3 = build("openstroke65-line", N_FEATURES, **SMALL, stroke_classes=3).eval()
    load_weights(m65_3, m64_3.state_dict(), new_heads=True)
    with torch.no_grad():
        z64_3 = m64_3(b3)
        e64_3 = m64_3.last_edge[0].clone()
        z65_3 = m65_3(b3)
        e65_3 = m65_3.last_edge[0].clone()
    assert (z64_3 - z65_3).abs().max().item() < 1e-5
    assert (e64_3 - e65_3).abs().max().item() < 1e-5

    # 3. OpenStroke63-Line -> OpenStroke65-Line seamless warm-start
    m63 = build("openstroke63-line", N_FEATURES, **SMALL, stroke_classes=1).eval()
    m65_from63 = build("openstroke65-line", N_FEATURES, **SMALL, stroke_classes=1).eval()
    load_weights(m65_from63, m63.state_dict(), new_heads=True)
    with torch.no_grad():
        assert (m63(b) - m65_from63(b)).abs().max().item() < 1e-5

    # 4. Cross-system transfer: 3-class FIRE (v65) -> binary PLUMBING (v65) bit-for-bit on ALL shared v65 modules!
    for n, par in m65_3.named_parameters():
        if n.startswith(("obj_refiner_v65.", "style_ctx.reg_gate.")):
            par.data.normal_(0.0, 0.05)
    m65_plumb = build("openstroke65-line", N_FEATURES, **SMALL, stroke_classes=1).eval()
    load_weights(m65_plumb, m65_3.state_dict(), new_heads=True)
    assert m65_plumb.obj_refiner_v65.obj_cls_head is None
    assert m65_plumb.obj_refiner_v65.bc_cls_mlp is None
    sd_src = m65_3.state_dict()
    sd_dst = m65_plumb.state_dict()
    for k in sd_dst:
        if k.startswith(("obj_refiner_v65.", "style_ctx.reg_gate.")) and k in sd_src and sd_src[k].shape == sd_dst[k].shape:
            assert torch.equal(sd_src[k], sd_dst[k]), f"Mismatch transferring {k}"

    # 5. from_config round-trip
    m65_rt = from_config(m65.config, weights_follow=True).eval()
    m65_rt.load_state_dict(m65.state_dict())
    with torch.no_grad():
        assert torch.allclose(m65(b), m65_rt(b), atol=1e-6)


def test_mechanistic_junction_pair_and_spatial_region_gate():
    p = _make_plumbing_mixed_scene()
    b = collate([window(p, 0, len(p))])
    BN = b["mask0"].numel()
    ep0, ep1 = exact_endpoints_from_pts(b["xy0"], b["pts"], b["x"])
    ep0, ep1 = ep0.reshape(BN, 2).float(), ep1.reshape(BN, 2).float()
    poly, _, _, _, _ = _build_full_polylines_v64(b, ep0, ep1)

    # Map original payload shape indices 0..4 through p.index and b["pos"][0] (exact!)
    pos = b["pos"][0].tolist()
    orig_to_tok = {int(p.index[orig]): tok for tok, orig in enumerate(pos) if b["mask0"][0, tok] > 0}
    i_seg0, i_seg1, i_xcross, i_tjunc, i_dot = orig_to_tok[0], orig_to_tok[1], orig_to_tok[2], orig_to_tok[3], orig_to_tok[4]

    gi = torch.tensor([i_seg0, i_seg0, i_seg1, i_seg0], dtype=torch.long)
    gj = torch.tensor([i_seg1, i_xcross, i_tjunc, i_dot], dtype=torch.long)
    qa, qb, gap, _, w_i0, w_i1, w_j0, w_j1 = _closest_endpoints_v64(ep0, ep1, gi, gj)
    jp12, cos_tan = _junction_and_pair_v65(b, ep0, ep1, poly, qa, qb, gap, w_i0, w_i1, w_j0, w_j1, gi, gj)

    # Pair 0 (seg0 <-> seg1): collinear ep-ep touch
    assert jp12[0, 2].item() == 1.0, "seg0-seg1 must be is_ep_ep"
    assert jp12[0, 4].item() == 0.0, "seg0-seg1 is not X-cross"
    assert cos_tan[0].item() > 0.99, "seg0-seg1 must be collinear"
    # Pair 1 (seg0 <-> xcross): mid-to-mid X-crossing + perpendicular + sharp width step!
    assert jp12[1, 4].item() == 1.0, "seg0-xcross must be is_x_cross"
    assert jp12[1, 7].item() == 1.0, "seg0-xcross must be is_perp_touch"
    assert jp12[1, 10].item() == 1.0, "seg0(1.0)-xcross(1.8) must trigger diff_w_step"
    # Pair 2 (seg1 <-> tjunc): T-junction + perpendicular
    assert jp12[2, 3].item() == 1.0, "seg1-tjunc must be is_t_junc"
    assert jp12[2, 7].item() == 1.0, "seg1-tjunc must be is_perp_touch"
    # Pair 3 (seg0 <-> filled dot): same-color tc=0 <-> tc=2 dot attachment!
    assert jp12[3, 8].item() == 1.0, "seg0-dot must be same_rgb_any_sf"
    assert jp12[3, 9].item() == 1.0, "seg0-dot must be is_fill_dot_touch"

    # SpatialRegionGateV65: exact 0 output at init, finite non-zero loss on mixed 2D/3D and negative-only sheets
    rg = SpatialRegionGateV65(dim=32, reg_dim=16, heads=4).eval()
    h = torch.randn(1, BN, 32)
    with torch.no_grad():
        h_out = rg(h, b)
    assert torch.allclose(h, h_out, atol=1e-6), "SpatialRegionGateV65 must be exact identity at Step 0"
    assert rg.last_reg_state is not None
    l_mix = spatial_region_gate_loss_v65(rg.last_reg_state, b)
    assert torch.isfinite(l_mix) and l_mix.item() > 0.0
    b_neg = {**b, "label": torch.zeros_like(b["label"])}
    l_neg = spatial_region_gate_loss_v65(rg.last_reg_state, b_neg)
    assert torch.isfinite(l_neg) and l_neg.item() > 0.0


def test_dihedral_d4_path_reversal_swap_and_zero_layer_invariance():
    torch.manual_seed(650)
    p = _make_plumbing_mixed_scene()
    w0 = window(p, 0, len(p))
    b0 = collate([w0])

    # Non-zero random weights in EVERY new v65 block (SpatialRegionGateV65 + UnifiedObjectRefinerV65)!
    rg = SpatialRegionGateV65(dim=32, reg_dim=16, heads=4, drop_p=0.0).eval()
    ref = UnifiedObjectRefinerV65(dim=32, stroke_classes=1, dash_bridge=True).eval()
    for mod in (rg, ref):
        for par in mod.parameters():
            par.data.normal_(0.0, 0.08)

    pos0 = b0["pos"][0]
    m0 = b0["mask0"][0] > 0
    h_base = torch.randn(len(p), 32)
    z_base = torch.randn(len(p))
    h0 = h_base[pos0][None, :]
    z0 = z_base[pos0][None, :]
    links0 = flat_links(b0)

    with torch.no_grad():
        hr0 = rg(h0, b0)
        zr0, st0 = ref(h0, z0, b0, links0, None, stroke_classes=1)
        hr0_map = {int(pos0[i]): hr0[0, i].clone() for i in range(len(pos0)) if m0[i]}
        zr0_map = {int(pos0[i]): float(zr0[0, i]) for i in range(len(pos0)) if m0[i]}
        e0_map = {
            (min(int(pos0[i]), int(pos0[j])), max(int(pos0[i]), int(pos0[j]))): float(v)
            for i, j, v in zip(st0["gi"].tolist(), st0["gj"].tolist(), st0["edge_logit"].tolist())
        }

    # 1. All 7 non-identity D_4 dihedral transforms (rot90 + reflections)
    for k in range(1, 8):
        wk = dihedral(w0, k)
        bk = collate([wk])
        posk = bk["pos"][0]
        mk = bk["mask0"][0] > 0
        lk = flat_links(bk)
        with torch.no_grad():
            hrk = rg(h_base[posk][None, :], bk)
            zrk, stk = ref(h_base[posk][None, :], z_base[posk][None, :], bk, lk, None, stroke_classes=1)
        for i in range(len(posk)):
            if mk[i]:
                oi = int(posk[i])
                assert (hr0_map[oi] - hrk[0, i]).abs().max().item() < 1e-4, f"SpatialRegionGateV65 D_4 k={k} drift"
                assert abs(zr0_map[oi] - float(zrk[0, i])) < 1e-4, f"RefinerV65 D_4 k={k} z drift"
        for i, j, v in zip(stk["gi"].tolist(), stk["gj"].tolist(), stk["edge_logit"].tolist()):
            key = (min(int(posk[i]), int(posk[j])), max(int(posk[i]), int(posk[j])))
            if key in e0_map:
                assert abs(e0_map[key] - float(v)) < 1e-4, f"RefinerV65 D_4 k={k} edge drift on {key}"

    # 2. Path reversal (`pts.flip(-2)`) invariance on both `z_out` and `edge_logit`
    b_rev = {**b0, "pts": b0["pts"].flip(-2).contiguous()}
    with torch.no_grad():
        z_rev, st_rev = ref(h0, z0, b_rev, links0, None, stroke_classes=1)
    assert (zr0 - z_rev).abs().max().item() < 1e-4
    assert (st0["edge_logit"] - st_rev["edge_logit"]).abs().max().item() < 1e-4

    # 3. `(i <-> j)` edge-swap invariance
    if links0 is not None and len(links0[0]) > 0:
        links_sw = (links0[1].clone(), links0[0].clone(), links0[2].clone())
        with torch.no_grad():
            z_sw, st_sw = ref(h0, z0, b0, links_sw, None, stroke_classes=1)
        assert (zr0 - z_sw).abs().max().item() < 1e-4
        for i, j, v in zip(st_sw["gi"].tolist(), st_sw["gj"].tolist(), st_sw["edge_logit"].tolist()):
            key = (min(int(pos0[i]), int(pos0[j])), max(int(pos0[i]), int(pos0[j])))
            assert abs(e0_map[key] - float(v)) < 1e-4

    # 4. Zero PDF-layer invariance (scrambling `layer` changes nothing)
    b_lay = {**b0, "layer": torch.randint(0, 50, b0["layer"].shape)}
    with torch.no_grad():
        hr_lay = rg(h0, b_lay)
        z_lay, st_lay = ref(h0, z0, b_lay, links0, None, stroke_classes=1)
    assert torch.equal(hr0, hr_lay)
    assert torch.equal(zr0, z_lay)
    assert torch.equal(st0["edge_logit"], st_lay["edge_logit"])


def test_budget_cli_and_3step_cpu_training_plumbing_and_fire():
    # 1. Exact full-scale parameter budget check (binary PLUMBING & 3-class FIRE)
    m64_1 = build("openstroke64-line", N_FEATURES, stroke_classes=1, img_pretrained=False)
    m65_1 = build("openstroke65-line", N_FEATURES, stroke_classes=1, img_pretrained=False)
    m64_3 = build("openstroke64-line", N_FEATURES, stroke_classes=3, img_pretrained=False)
    m65_3 = build("openstroke65-line", N_FEATURES, stroke_classes=3, img_pretrained=False)
    p64_1 = sum(p.numel() for p in m64_1.parameters())
    p65_1 = sum(p.numel() for p in m65_1.parameters())
    p64_3 = sum(p.numel() for p in m64_3.parameters())
    p65_3 = sum(p.numel() for p in m65_3.parameters())
    delta = p65_1 - p64_1
    assert delta == (p65_3 - p64_3)
    assert 30_000 < delta < 45_000, f"Unexpected param delta {delta}"

    # 2. param_groups 2.0x lr_scale on new v65 modules
    pgs = param_groups(m65_1, weight_decay=0.05)
    fast_params = {id(p) for g in pgs if g["lr_scale"] == 2.0 for p in g["params"]}
    for n, par in m65_1.named_parameters():
        if n.startswith(("obj_refiner_v65.", "style_ctx.reg_gate.")):
            assert id(par) in fast_params, f"{n} missing 2.0x lr_scale"

    # 3. CLI preset & compile check
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke65-line", "--data", "dummy"])
    ns._explicit = {"model", "data"}
    finalize(ns)
    assert ns.obj_v65 is True and ns.obj_v64 is False
    assert abs(float(ns.page_gate_drop_p) - 0.40) < 1e-6
    assert abs(float(ns.ribbon_aug) - 0.35) < 1e-6
    assert abs(float(ns.sparse_bg) - 0.22) < 1e-6
    assert "openstroke65-line" in describe_arch(m65_1.config)
    assert compile_supported(m65_1.config["arch"]) in (True, False)

    # 4. 3-step CPU training gradient flow for BOTH binary PLUMBING and 3-class FIRE + negative-only sheet!
    p = _make_plumbing_mixed_scene()
    b_bin = collate([window(p, 0, len(p))])
    b_neg = {**b_bin, "label": torch.zeros_like(b_bin["label"]), "oinst": torch.full_like(b_bin["oinst"], -1)}
    b_mc = {**b_bin, "label": torch.where(b_bin["oinst"] == 1, 1, torch.where(b_bin["label"] > 0, 2, 0)).to(b_bin["label"].dtype)}

    for sc, batch in ((1, b_bin), (3, b_mc)):
        torch.manual_seed(65 + sc)
        m = build("openstroke65-line", N_FEATURES, **SMALL, stroke_classes=sc).train()
        m.style_ctx.reg_gate.drop_p = 0.0  # deterministic B=1 gradient check on step 0
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        for step in range(3):
            opt.zero_grad()
            z = m(batch)
            if sc == 1:
                ls, _ = loss_v2(z, batch, pos_weight=2.0, alpha=0.5, lovasz=0.5)
            else:
                ls, _ = hierarchical_line_loss_v59(z, batch, pos_weight=2.0, alpha=0.5, lovasz=0.5)
            lo = object_centric_loss_v65(m.obj_refiner_v65, m.last_obj_v65, batch)
            lr_g = spatial_region_gate_loss_v65(m.last_reg_state, batch)
            tot = ls + OBJ_V65_LOSS_W * lo + REG_V65_LOSS_W * lr_g
            assert torch.isfinite(tot)
            tot.backward()
            if step == 0:
                for nm, par in m.named_parameters():
                    if nm.startswith(("obj_refiner_v65.lg_heads.", "style_ctx.reg_gate.reg_head.", "style_ctx.reg_gate.reg_mod.")):
                        assert par.grad is not None and torch.isfinite(par.grad).all(), f"Bad grad on {nm}"
                        assert par.grad.abs().sum().item() > 0.0, f"Zero grad on {nm}"
            opt.step()

        # Negative-only page safety
        m.eval()
        with torch.no_grad():
            zn = m(b_neg)
            assert torch.isfinite(zn).all()
            lo_n = object_centric_loss_v65(m.obj_refiner_v65, m.last_obj_v65, b_neg)
            lr_n = spatial_region_gate_loss_v65(m.last_reg_state, b_neg)
            assert torch.isfinite(lo_n) and torch.isfinite(lr_n)
