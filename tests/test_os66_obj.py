"""Comprehensive CPU unit tests for OpenStroke66-Poly (`openstroke66-poly`, docs/OPENSTROKE66.md, H204 / F361).

Verifies every architectural, geometric, representation-invariance, lossless-preprocessing, augmentation, and training
guarantee on CPU:
  1. Bit-exact Step-0 warm-start parity (`max|dz| < 1e-5`, `max|de| < 1e-5`) from `openstroke63-poly` and exact
     100%-weight/edge transfer (`max|de| < 1e-5`) from `openstroke62-poly`, plus `from_config` round-trip.
  2. Exact mathematical `0.0` invariance to `log_nseg` and `close_path` scrambling when `drop_cad_packing=True`
     (both with online and precomputed `topo_feat`), closing the P12 `-99.6%` CAD-packing shortcut completely.
  3. `CorridorContextV66`: strict 8-fold dihedral (`D_4`) & path-reversal invariance with non-zero weights, PLUS direct
     mechanistic verification that an un-flanged `nseg=1` duct wall sees its opposite parallel wall `36 pt` away.
  4. `StyleGlobalPolyV66` & `UnifiedObjectRefinerV66`: strict `D_4`, path-reversal, `(i<->j)` edge-swap, and
     `0`-PDF-layer invariance with non-zero random weights.
  5. Lossless stipple/white split guard in `canonicalize_shapes` AND lossless `dedup_coincident` Revit 2x duplicate
     round-trip in `OpenStroke.predict` (`len(prob) == len(canon)`, identical twin probs/instances, identical vs clean).
  6. `explode_polylines_window` (including un-flanged rectangular duct sub-mode & token-budget pre-crop),
     `_spatial_crop_before_zoom`, and `dup_stroke_window` via `data.augment`.
  7. Exact full-size parameter budget, `param_groups` `2.0x` `lr_scale`, CLI preset `openstroke66-poly`, negative-page
     safety, and 3-step CPU training loop with finite non-zero gradients on every new module.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from openstroke.data import (
    Augment,
    attach_multi_segments,
    augment,
    collate,
    dihedral,
    dup_stroke_window,
    explode_polylines_window,
    page_from_arrays,
    window,
)
from openstroke.engine.trainer import param_groups
from openstroke.features import FEATURE_NAMES, N_FEATURES
from openstroke.geometry import canonicalize_shapes, coincident_duplicate_map, slice_e0_arrays
from openstroke.infer import OpenStroke, payload_arrays
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke66_obj import (
    OBJ_V66_LOSS_W,
    REG_V66_LOSS_W,
    CorridorContextV66,
    ImageBranchV66,
    OpenStroke66Poly,
    StyleGlobalPolyV66,
    UnifiedObjectRefinerV66,
    object_centric_loss_v63,
    spatial_region_gate_loss_v65,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL

SMALL66 = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
_LOG_NSEG_I = FEATURE_NAMES.index("log_nseg")
_CLOSE_PATH_I = FEATURE_NAMES.index("close_path")


def _make_hvac_mixed_scene(stem: str = "hvac_mixed_v66", *, dup_ducts: bool = False):
    """Synthetic monochrome + multi-object HVAC scene with multi-segment closed ducts, un-flanged long duct walls,
    curved elbow, and background architecture (0 PDF layers)."""
    shapes, labels, ocls, oinst = [], [], [], []
    seq = 1

    def add_poly(segs, color, width, lbl, cls_id, inst, *, closed=False):
        nonlocal seq
        items = [["l", list(a), list(b)] for a, b in segs]
        shapes.append({
            "items": items,
            "type": "s",
            "color": list(color),
            "width": float(width),
            "dashes": "[] 0",
            "closePath": bool(closed),
            "seqno": seq,
        })
        labels.append(int(lbl))
        ocls.append(int(cls_id))
        oinst.append(int(inst))
        seq += 1

    duct_col = [0.0, 0.0, 0.0]
    bg_col = [0.4, 0.4, 0.4]

    # Object 1: 4-segment rectangular duct (ocls=1, multi-segment polyline -> testable by explode_aug!)
    r1 = [([20.0, 60.0], [160.0, 60.0]), ([160.0, 60.0], [160.0, 96.0]),
          ([160.0, 96.0], [20.0, 96.0]), ([20.0, 96.0], [20.0, 60.0])]
    add_poly(r1, duct_col, 1.0, 1, 1, 1, closed=True)

    # Object 2: Un-flanged Revit-style nseg=1 parallel duct walls (36 pt apart, 180 pt long)
    add_poly([([20.0, 150.0], [200.0, 150.0])], duct_col, 1.0, 1, 1, 2)
    add_poly([([20.0, 186.0], [200.0, 186.0])], duct_col, 1.0, 1, 1, 2)
    if dup_ducts:
        # Exact coincident Revit 3D->2D duplicate (reversed endpoint order on one wall!)
        add_poly([([200.0, 150.0], [20.0, 150.0])], duct_col, 1.0, 1, 1, 2)
        add_poly([([20.0, 186.0], [200.0, 186.0])], duct_col, 1.0, 1, 1, 2)

    # Object 3: Touching collar + perpendicular branch wall (T/L junction cues)
    add_poly([([160.0, 60.0], [210.0, 60.0])], duct_col, 1.0, 1, 1, 3)
    add_poly([([210.0, 60.0], [210.0, 96.0])], duct_col, 1.0, 1, 1, 3)
    add_poly([([160.0, 96.0], [210.0, 96.0])], duct_col, 1.0, 1, 1, 3)

    # Background: architectural walls, cross-hatching, and an isolated diagonal inset on the right
    add_poly([([10.0, 10.0], [380.0, 10.0]), ([380.0, 10.0], [380.0, 260.0]),
              ([380.0, 260.0], [10.0, 260.0]), ([10.0, 260.0], [10.0, 10.0])], bg_col, 0.5, 0, 0, -1, closed=True)
    for k in range(4):
        bx = 260.0 + k * 22.0
        add_poly([([bx, 40.0], [bx + 35.0, 75.0])], bg_col, 0.5, 0, 0, -1)
        add_poly([([bx, 140.0], [bx + 35.0, 200.0])], bg_col, 0.6, 0, 0, -1)

    payload = {"shapes": shapes, "document_metadata": {"page_width": 400.0, "page_height": 280.0}}
    arrays, info = payload_arrays(payload, mode="hvac")
    n = len(labels)
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.asarray(ocls, dtype=np.int8)
    arrays["oinst"] = np.asarray(oinst, dtype=np.int32)
    arrays["octr"] = np.full((n, 2), np.nan, dtype=np.float32)
    page = page_from_arrays(arrays, stem, mode="hvac", graph="contact", no_layers=True)
    attach_multi_segments(page, arrays)
    return page, arrays, payload, info


def test_step0_parity_from_v63_and_v62_warmstart():
    torch.manual_seed(66)
    p, _, _, _ = _make_hvac_mixed_scene()
    b = collate([window(p, 0, len(p))])

    # 1. OpenStroke63-Poly -> OpenStroke66-Poly (drop_cad_packing=False): bit-exact Step-0 parity on BOTH z & edge!
    m63 = build("openstroke63-poly", N_FEATURES, **SMALL66).eval()
    m66 = build("openstroke66-poly", N_FEATURES, **SMALL66, drop_cad_packing=False).eval()
    assert isinstance(m66, OpenStroke66Poly)
    assert isinstance(m66.img, ImageBranchV66)
    assert isinstance(m66.style_ctx, StyleGlobalPolyV66)
    assert isinstance(m66.obj_refiner_v66, UnifiedObjectRefinerV66)
    load_weights(m66, m63.state_dict(), new_heads=True)
    with torch.no_grad():
        z63 = m63(b)
        e63 = m63.last_edge[0].clone()
        z66 = m66(b)
        e66 = m66.last_edge[0].clone()
    assert (z63 - z66).abs().max().item() < 1e-5, f"v63->v66 Step-0 z diff: {(z63 - z66).abs().max().item()}"
    assert (e63 - e66).abs().max().item() < 1e-5, f"v63->v66 Step-0 e diff: {(e63 - e66).abs().max().item()}"
    assert m66.img.last_hi_info is None

    # 2. OpenStroke62-Poly -> OpenStroke66-Poly: 100% weight remap & exact edge parity!
    m62 = build("openstroke62-poly", N_FEATURES, **SMALL66).eval()
    m66_from62 = build("openstroke66-poly", N_FEATURES, **SMALL66, drop_cad_packing=False).eval()
    load_weights(m66_from62, m62.state_dict(), new_heads=True)
    sd62, sd66 = m62.state_dict(), m66_from62.state_dict()
    for k, v in sd62.items():
        if k.startswith("obj_refiner_v62."):
            nk = "obj_refiner_v66." + k[len("obj_refiner_v62."):]
            assert (sd66[nk] - v).abs().max().item() == 0.0, f"mismatch on {nk}"
    with torch.no_grad():
        _ = m62(b)
        e62 = m62.last_edge[0].clone()
        _ = m66_from62(b)
        e66_2 = m66_from62.last_edge[0].clone()
    assert (e62 - e66_2).abs().max().item() < 1e-5

    # 3. from_config round-trip preserves every OpenStroke66-Poly switch
    m66_def = build("openstroke66-poly", N_FEATURES, **SMALL66).eval()
    m66_rt = from_config(m66_def.config, weights_follow=True).eval()
    load_weights(m66_rt, m66_def.state_dict())
    assert m66_rt.config["arch"] == "openstroke66-poly"
    assert m66_rt.drop_cad_packing is True
    assert m66_rt.dedup_coincident is True
    assert m66_rt.corridor_v66 is True
    assert describe_arch(m66_rt.config) == "openstroke66-poly"


def test_exact_zero_cad_packing_invariance():
    torch.manual_seed(661)
    p, _, _, _ = _make_hvac_mixed_scene()
    b = collate([window(p, 0, len(p))])

    m = build("openstroke66-poly", N_FEATURES, **SMALL66, drop_cad_packing=True).eval()
    # Set realistic non-zero normalization & randomize all new zero-init heads so invariance is strictly tested!
    m.set_normalization(np.linspace(-0.5, 1.5, N_FEATURES, dtype=np.float32), np.full(N_FEATURES, 0.8, dtype=np.float32))
    with torch.no_grad():
        for p_new in (
            *m.img.corridor_v66.parameters(),
            *m.style_ctx.reg_gate.parameters(),
            *m.obj_refiner_v66.junc_enc.parameters(),
            *m.obj_refiner_v66.bc_s1_proj.parameters(),
        ):
            p_new.normal_(0.0, 0.15)

    # Test 1: Online compute_graph_topo path
    b_a = {**b, "x": b["x"].clone()}
    b_b = {**b, "x": b["x"].clone()}
    b_a["x"][..., _LOG_NSEG_I] = math.log1p(1.0)
    b_a["x"][..., _CLOSE_PATH_I] = 0.0
    b_b["x"][..., _LOG_NSEG_I] = math.log1p(25.0)
    b_b["x"][..., _CLOSE_PATH_I] = 1.0

    with torch.no_grad():
        za = m(b_a)
        ea = m.last_edge[0].clone()
        zb = m(b_b)
        eb = m.last_edge[0].clone()
    assert (za - zb).abs().max().item() == 0.0, f"log_nseg/close_path leaked into z: {(za - zb).abs().max().item()}"
    assert (ea - eb).abs().max().item() == 0.0, f"log_nseg/close_path leaked into edge: {(ea - eb).abs().max().item()}"

    # Test 2: Precomputed DataLoader topo_feat with poisoned col 11 matches online path bit-for-bit
    b_pre = {**b_b, "topo_feat": torch.zeros((1, b["x"].shape[1], 18), dtype=torch.float32)}
    from openstroke.models.openstroke2 import compute_graph_topo, topo_mode_of

    tf = compute_graph_topo(b_a, topo_mode_of(m))
    tf[..., 11] = 1.0  # poisoned louver flag from raw nseg=4
    b_pre["topo_feat"] = tf
    with torch.no_grad():
        zp = m(b_pre)
    assert (za - zp).abs().max().item() == 0.0


def test_corridor_v66_d4_reversal_and_opposite_wall_signal():
    torch.manual_seed(662)
    corr = CorridorContextV66(dim=32, map_ch=12, hidden=32, chunk=4).eval()
    with torch.no_grad():
        torch.nn.init.normal_(corr.out.weight, std=0.25)
        torch.nn.init.zeros_(corr.out.bias)

    # Synthetic 128x128 FPN /4 map (S=512, scale=1.0 -> 1 px/pt, 1 FPN cell = 4 pt)
    S = 512
    H4 = S // 4
    scale = torch.tensor([1.0], dtype=torch.float32)

    # 2 straight nseg=1 strokes:
    #   Stroke 0: duct wall at y = -40, x in [-100, +100] with parallel opposite wall drawn at y = -4 (36 pt away!)
    #   Stroke 1: isolated wall at y = +120, x in [-100, +100] with empty surroundings
    t = torch.linspace(-100.0, 100.0, 16)
    xy0 = torch.tensor([[[0.0, -40.0], [0.0, 120.0]]], dtype=torch.float32)
    pts = torch.stack([
        torch.stack([t, torch.zeros_like(t)], dim=-1),
        torch.stack([t, torch.zeros_like(t)], dim=-1),
    ], dim=0).unsqueeze(0)  # (1, 2, 16, 2)
    mask = torch.ones((1, 2), dtype=torch.bool)

    ink = torch.zeros((1, 1, S, S), dtype=torch.float32)
    w_map = torch.zeros((1, 1, S, S), dtype=torch.float32)
    # Draw stroke 0 (y=-40 -> py=216), its opposite parallel wall (y=-4 -> py=252), and isolated stroke 1 (y=+120 -> py=376)
    for py in (216, 252, 376):
        ink[:, :, py - 1:py + 2, 156:356] = 1.0
        w_map[:, :, py - 1:py + 2, 156:356] = 0.6
    # Deterministic isotropic feature map constructed from ink & w_map (exact D_4 equivariant!)
    p = torch.cat([
        torch.nn.functional.max_pool2d(ink, 4).expand(-1, 64, -1, -1),
        torch.nn.functional.max_pool2d(w_map, 4).expand(-1, 64, -1, -1),
    ], dim=1)

    with torch.no_grad():
        y0 = corr(p, ink, w_map, xy0, pts, mask, scale, S)

    # 1. Mechanistic check: duct wall with opposite parallel wall at 36 pt MUST differ strongly from isolated line!
    wall_diff = (y0[0, 0] - y0[0, 1]).abs().max().item()
    assert wall_diff > 0.05, f"CorridorContextV66 failed to distinguish parallel duct wall from isolated line: {wall_diff}"

    # 2. Exact path-reversal invariance
    with torch.no_grad():
        y_rev = corr(p, ink, w_map, xy0, pts.flip(dims=(2,)), mask, scale, S)
    assert (y0 - y_rev).abs().max().item() < 1e-5, f"CorridorContextV66 reversal diff: {(y0 - y_rev).abs().max().item()}"

    # 3. Exact 8-fold dihedral D_4 invariance (all 8 flips / quarter turns applied simultaneously to rasters & vectors)
    def d4_vec(v, k):
        x, y = v[..., 0], v[..., 1]
        if k >= 4:
            x = -x
        r = k % 4
        for _ in range(r):
            x, y = -y, x
        return torch.stack([x, y], dim=-1)

    def d4_img(img, k):
        out = img.flip(-1) if k >= 4 else img
        r = k % 4
        # (x, y) -> (-y, x) maps row y -> x (new col), col x -> -y (flipped row): rot90(k=-1, dims=(-2, -1))
        if r:
            out = torch.rot90(out, k=-r, dims=(-2, -1))
        return out.contiguous()

    for k in range(1, 8):
        with torch.no_grad():
            yk = corr(d4_img(p, k), d4_img(ink, k), d4_img(w_map, k), d4_vec(xy0, k), d4_vec(pts, k), mask, scale, S)
        diff_k = (y0 - yk).abs().max().item()
        assert diff_k < 1e-4, f"CorridorContextV66 D_4 k={k} diff: {diff_k}"


def test_refiner_and_reg_gate_d4_reversal_swap_and_zero_layer_invariance():
    torch.manual_seed(663)
    p, _, _, _ = _make_hvac_mixed_scene()
    w0 = window(p, 0, len(p))
    b0 = collate([w0])
    B, N = b0["mask0"].shape
    C = 32

    sc = StyleGlobalPolyV66(dim=C, heads=4, style_drop_p=0.0, reg_drop_p=0.0).eval()
    ref = UnifiedObjectRefinerV66(dim=C, e_state_dim=32, max_pull_cc=2048, stroke_classes=1, dash_bridge=False).eval()
    with torch.no_grad():
        for mod in (sc.out, sc.reg_gate.reg_mod, ref.junc_enc[-1], ref.bc_s1_proj, ref.bc_mlp[-1]):
            torch.nn.init.normal_(mod.weight, std=0.15)
            if mod.bias is not None:
                torch.nn.init.normal_(mod.bias, std=0.05)

    # Build deterministic token features keyed by page token pos so z-order changes under D_4 map 1-to-1!
    h_by_pos = torch.randn(len(p), C)
    z_by_pos = torch.randn(len(p))
    z1_by_pos = torch.randn(len(p))

    def run_on_batch(b_in, *, swap_edges: bool = False):
        pos = b_in["pos"][0]
        h = h_by_pos[pos].unsqueeze(0)
        z = z_by_pos[pos].unsqueeze(0)
        z1 = z1_by_pos[pos].unsqueeze(0)
        links = flat_links(b_in)
        if swap_edges and links is not None and len(links[0]):
            links = (links[1], links[0], links[2])
        with torch.no_grad():
            h_sc = sc(h, b_in)
            z_out, st = ref(h_sc, z, b_in, links, None, hi_info=None, stroke_classes=1, v62_ctx=None, z_stage1=z1)
        # Re-index outputs back to canonical page token order `pos`
        inv = torch.argsort(pos)
        e_map = {}
        gi, gj, el = st["gi"].tolist(), st["gj"].tolist(), st["edge_logit"].tolist()
        pos_l = pos.tolist()
        for u, v, val in zip(gi, gj, el):
            a, bb = pos_l[u], pos_l[v]
            e_map[(min(a, bb), max(a, bb))] = val
        return h_sc[0, inv], z_out[0, inv], e_map

    h_ref, z_ref, e_ref = run_on_batch(b0)

    # 1. All 7 non-identity D_4 dihedral transforms
    for k in range(1, 8):
        bk = collate([dihedral(w0, k)])
        hk, zk, ek = run_on_batch(bk)
        assert (h_ref - hk).abs().max().item() < 1e-4, f"StyleGlobalPolyV66 D_4 k={k} diff"
        assert (z_ref - zk).abs().max().item() < 1e-4, f"RefinerV66 D_4 k={k} z diff"
        assert set(e_ref.keys()) == set(ek.keys())
        max_ed = max(abs(e_ref[pair] - ek[pair]) for pair in e_ref) if e_ref else 0.0
        assert max_ed < 1e-4, f"RefinerV66 D_4 k={k} edge diff: {max_ed}"

    # 2. Path reversal (`pts.flip(dims=(2,))`)
    b_rev = {**b0, "pts": b0["pts"].flip(dims=(2,))}
    hr, zr, er = run_on_batch(b_rev)
    assert (h_ref - hr).abs().max().item() < 1e-5
    assert (z_ref - zr).abs().max().item() < 1e-5
    assert max(abs(e_ref[pair] - er[pair]) for pair in e_ref) < 1e-5

    # 3. Edge endpoint swap `(i <-> j)`
    _, zs, es = run_on_batch(b0, swap_edges=True)
    assert (z_ref - zs).abs().max().item() < 1e-5
    assert max(abs(e_ref[pair] - es[pair]) for pair in e_ref) < 1e-5

    # 4. 0-PDF-layer invariance
    b_lay = {**b0, "layer": torch.randint(0, 17, b0["layer"].shape)}
    hl, zl, el = run_on_batch(b_lay)
    assert (h_ref - hl).abs().max().item() == 0.0
    assert (z_ref - zl).abs().max().item() == 0.0
    assert max(abs(e_ref[pair] - el[pair]) for pair in e_ref) == 0.0


def test_stipple_white_guard_and_lossless_dedup_roundtrip(tmp_path):
    # 1. Stipple / invisible-white compound-path split guard in canonicalize_shapes
    white_items = [["l", [float(i), 0.0], [float(i) + 1.0, 0.0]] for i in range(100)]
    stipple_items = [["l", [float(i) * 2.0, 10.0], [float(i) * 2.0 + 0.12, 10.0]] for i in range(300)]
    micro_dash_items = [["l", [float(i) * 2.0, 20.0], [float(i) * 2.0 + 0.36, 20.0]] for i in range(300)]
    collar_items = [
        ["l", [0.0, 0.0], [10.0, 0.0]], ["l", [10.0, 0.0], [10.0, 5.0]],
        ["l", [10.0, 5.0], [0.0, 5.0]], ["l", [0.0, 5.0], [0.0, 0.0]],
        ["l", [2.0, 1.0], [8.0, 4.0]], ["l", [8.0, 4.0], [2.0, 4.0]],
    ]
    raw_shapes = [
        {"items": white_items, "type": "s", "color": [1.0, 1.0, 1.0], "width": 0.5, "closePath": False},
        {"items": stipple_items, "type": "s", "color": [0.1, 0.1, 0.1], "width": 0.2, "closePath": False},
        {"items": micro_dash_items, "type": "s", "color": [0.1, 0.1, 0.1], "width": 0.5, "closePath": False},
        {"items": collar_items, "type": "s", "color": [0.0, 0.0, 0.0], "width": 0.8, "closePath": False},
    ]
    canon = canonicalize_shapes(raw_shapes)
    # 1 (white kept) + 1 (stipple kept) + 300 (0.36 pt micro-dashes split!) + 2 (collar + crease split!) = 304
    assert len(canon) == 304, f"Unexpected canonicalized count: {len(canon)}"
    assert sum(len(s["items"]) for s in canon) == sum(len(s["items"]) for s in raw_shapes)
    assert len(canonicalize_shapes(canon)) == len(canon)  # strictly idempotent

    # 2. Coincident duplicate map + lossless OpenStroke.predict round-trip (Revit 2x duplicate invariance)
    _, arr_clean, pay_clean, _ = _make_hvac_mixed_scene(dup_ducts=False)
    _, arr_dup, pay_dup, info_dup = _make_hvac_mixed_scene(dup_ducts=True)
    keep_idx, orig_to_compact = coincident_duplicate_map(arr_dup)
    assert len(keep_idx) == len(arr_clean["length"])
    assert len(orig_to_compact) == len(arr_dup["length"])
    sliced = slice_e0_arrays(arr_dup, keep_idx)
    assert len(sliced["length"]) == len(keep_idx)

    torch.manual_seed(664)
    m = build("openstroke66-poly", N_FEATURES, **SMALL66).eval()
    ckpt = tmp_path / "os66_test.pt"
    torch.save({
        "model": m.state_dict(),
        "config": m.config,
        "threshold": 0.5,
        "feature_names": list(FEATURE_NAMES),
        "args": {"window": 4096},
    }, ckpt)

    runner = OpenStroke(ckpt, device="cpu", compile=False)
    res_clean = runner.predict(pay_clean, include_edges=True)[0]
    res_dup = runner.predict(pay_dup, include_edges=True)[0]
    res_dup_grp = runner._predict_one(pay_dup, "dup", include_edges=True, group_strokes=True)

    assert len(res_dup.strokes.prob) == info_dup["shapes"]
    assert res_dup.strokes.valid.all()
    # Clean shapes & unique representatives in Revit-2x payload get IDENTICAL predictions!
    np.testing.assert_allclose(res_dup.strokes.prob[keep_idx], res_clean.strokes.prob, atol=1e-5)
    # Every duplicate twin has bit-exact identical prob & same object instance as its representative!
    for orig_i, c_i in enumerate(orig_to_compact):
        rep_i = int(keep_idx[c_i])
        assert res_dup.strokes.prob[orig_i] == res_dup.strokes.prob[rep_i]
        assert res_dup_grp.extra["instance_id"][orig_i] == res_dup_grp.extra["instance_id"][rep_i]


def test_explode_spatial_zoom_and_dup_augmentations():
    p, _, _, _ = _make_hvac_mixed_scene()
    w = window(p, 0, len(p))
    assert "ms_seg" in w and len(w["ms_seg"]) > 0

    # 1. Exact polyline explosion into nseg=1 + un-flanged rectangular duct sub-mode (test across seeds covering Mode A & B)
    saw_unflanged = False
    for sd in range(12):
        w_exp = explode_polylines_window(w, np.random.default_rng(sd), max_tokens=2048, unflange_p=1.0)
        assert np.isfinite(w_exp["x"]).all()
        assert len(w_exp["x"]) >= len(w["x"])
        obj1_cnt = int((w_exp["oinst"] == 1).sum())
        if 2 <= obj1_cnt <= 3:
            saw_unflanged = True
            assert (w_exp["x"][:, _LOG_NSEG_I] <= math.log1p(1.01) + 1e-4).mean() > 0.80
    assert saw_unflanged, "Mode A + unflange sub-mode never dropped short end-caps on 4-edge rectangular duct"

    # 2. Token-budget cap safety (never exceeds max_tokens)
    w_cap = explode_polylines_window(w, np.random.default_rng(456), max_tokens=16, unflange_p=0.0)
    assert len(w_cap["x"]) <= 16
    assert np.isfinite(w_cap["x"]).all()

    # 3. Near-coincident duplicate augmentation
    w_dup = dup_stroke_window(w, np.random.default_rng(789), max_tokens=2048)
    assert len(w_dup["x"]) > len(w["x"])
    assert np.isfinite(w_dup["x"]).all()

    # 4. Full OpenStroke66-Poly augmentation pipeline (explode + spatial_zoom + dup + restyle + heavy_pen)
    aug = Augment(
        fliplr=0.5, rot90=True, rot_free=0.5, scale=1.35, spatial_zoom=1.0,
        color=0.5, gray=0.3, restyle=1.0, restyle_mode="robust",
        drop_tokens=0.05, explode_aug=1.0, dup_aug=1.0, heavy_pen=1.0,
    )
    for seed in range(6):
        wa = augment(window(p, 0, len(p)), aug, np.random.default_rng(seed))
        assert "ms_seg" not in wa and "ms_pos" not in wa and "ms_off" not in wa
        assert len(wa["x"]) > 0
        assert np.isfinite(wa["x"]).all() and np.isfinite(wa["pts"]).all() and np.isfinite(wa["xy"]).all()
        b = collate([wa])
        assert torch.isfinite(b["x"]).all()
        if "edges" in b and "emask" in b and bool(b["emask"].any()):
            eb = b["edges"][b["emask"]]
            assert int(eb.min().item()) >= 0 and int(eb.max().item()) < int(b["x"].shape[1])


def test_param_budget_preset_cli_and_3step_cpu_training():
    # 1. Exact full-size parameter budget & param_groups 2.0x lr_scale
    m62_full = build("openstroke62-poly", N_FEATURES, img_pretrained=False)
    m66_full = build("openstroke66-poly", N_FEATURES, img_pretrained=False)
    p62 = sum(x.numel() for x in m62_full.parameters())
    p66 = sum(x.numel() for x in m66_full.parameters())
    assert p66 - p62 == 28573, f"Expected exact +28,573 params over v62-poly, got {p66 - p62}"
    assert ARCHS["openstroke66-poly"]["obj_v66"] is True

    pgs = param_groups(m66_full, weight_decay=0.01, slow_image=True)
    fast_ids = {id(x) for g in pgs if g["lr_scale"] == 2.0 for x in g["params"]}
    slow_ids = {id(x) for g in pgs if g["lr_scale"] == 0.1 for x in g["params"]}
    assert all(id(x) in fast_ids for x in m66_full.img.corridor_v66.parameters())
    assert all(id(x) in fast_ids for x in m66_full.style_ctx.reg_gate.parameters())
    assert all(id(x) in fast_ids for x in m66_full.obj_refiner_v66.parameters())
    assert all(id(x) in slow_ids for x in m66_full.img.layer2.parameters())

    # 2. CLI preset finalize verification
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(["--model", "openstroke66-poly", "--data", "dummy"])
    args._explicit = {"model", "data"}
    args = finalize(args)
    assert args.feature_drop == ["layer_stats", "cad_packing"]
    assert args.obj_v66 is True and args.corridor_v66 is True
    assert args.drop_cad_packing is True and args.dedup_coincident is True
    assert args.scale == 1.35 and args.spatial_zoom == 0.75
    assert args.explode_aug == 0.55 and args.dup_aug == 0.15 and args.heavy_pen == 0.25

    # 3. 3-step CPU training loop verifying finite loss & non-zero gradients on EVERY new module (+ negative-only safety)
    torch.manual_seed(665)
    p, _, _, _ = _make_hvac_mixed_scene()
    b_pos = collate([window(p, 0, len(p))])
    b_neg = {**b_pos, "label": torch.zeros_like(b_pos["label"]), "oinst": torch.full_like(b_pos["oinst"], -1)}

    m = build("openstroke66-poly", N_FEATURES, **SMALL66).train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)

    grad_seen = {"corridor": False, "reg_gate": False, "junc_enc": False, "bc_s1": False}
    for step, batch in enumerate((b_pos, b_neg, b_pos)):
        opt.zero_grad()
        logits = m(batch)
        loss_main, _ = loss_v2(logits, batch, pos_weight=2.0, alpha=0.5, lovasz=0.0)
        loss_obj = object_centric_loss_v63(m.obj_refiner_v66, m.last_obj_v66, batch)
        loss_reg = spatial_region_gate_loss_v65(m.last_reg_state, batch)
        total = loss_main + OBJ_V66_LOSS_W * loss_obj + REG_V66_LOSS_W * loss_reg
        assert torch.isfinite(total), f"Non-finite loss at step {step}: {total}"
        total.backward()
        for name, mod in (
            ("corridor", m.img.corridor_v66),
            ("reg_gate", m.style_ctx.reg_gate),
            ("junc_enc", m.obj_refiner_v66.junc_enc),
            ("bc_s1", m.obj_refiner_v66.bc_s1_proj),
        ):
            for prm in mod.parameters():
                if prm.grad is not None:
                    assert torch.isfinite(prm.grad).all(), f"Non-finite grad in {name}"
                    if prm.grad.abs().max().item() > 0.0:
                        grad_seen[name] = True
        opt.step()

    assert all(grad_seen.values()), f"Zero gradient on new module(s): {grad_seen}"


def test_score_fold_auto_viewer_and_corrupt_graph_cache_recovery(tmp_path, monkeypatch):
    from openstroke.graph import GRAPH_VERSION, load_or_build
    from openstroke.train import score_fold

    # 1. score_fold automatically sets viewer=True when gt_only=False and viewer=False when gt_only=True
    fold_dir = tmp_path / "fold0"
    fold_dir.mkdir()
    (fold_dir / "best.pt").write_bytes(b"stub")
    seen_calls = []

    def fake_score_all(*args, **kwargs):
        seen_calls.append(kwargs)
        return fold_dir / "all_scores.npz"

    monkeypatch.setattr("openstroke.score_all.score_all", fake_score_all)
    score_fold(argparse.Namespace(gt_only=False, device="cpu"), fold_dir, tmp_path, tmp_path / "c", lambda s: None)
    score_fold(argparse.Namespace(gt_only=True, device="cpu"), fold_dir, tmp_path, tmp_path / "c", lambda s: None)
    assert [c["viewer"] for c in seen_calls] == [True, False]

    # 2. load_or_build recovers cleanly from a truncated/corrupt cached graph file and writes atomically
    _, arrays, _, _ = _make_hvac_mixed_scene()
    npz_path = tmp_path / "page_corrupt.npz"
    np.savez(npz_path, **arrays)
    cache_dir = tmp_path / "gcache"
    cache_dir.mkdir()
    bad_graph = cache_dir / f"page_corrupt.graph.{GRAPH_VERSION}.npz"
    bad_graph.write_bytes(b"")  # 0-byte truncated file (simulates interrupted Colab cell!)

    e, k = load_or_build(npz_path, cache_dir)
    assert e.ndim == 2 and e.shape[1] == 2 and len(e) == len(k)
    assert bad_graph.stat().st_size > 0
    # Second call reads the freshly rebuilt valid cache cleanly
    e2, k2 = load_or_build(npz_path, cache_dir)
    np.testing.assert_array_equal(e, e2)
    np.testing.assert_array_equal(k, k2)

