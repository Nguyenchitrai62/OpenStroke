"""Unit & integration tests for OpenStroke67-Poly (end-to-end 2D CAD object grouping + dynamic multi-class)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from openstroke.data import (
    Augment,
    Page,
    collate,
    dihedral,
    explode_polylines_window,
    heavy_pen_window,
    pale_fg_window,
    window,
)
from openstroke.engine.trainer import predict_page
from openstroke.features import FEATURE_NAMES, N_FEATURES
from openstroke.hvac_e2e_poly import build_object_polygon, decode_e2e_polygons
from openstroke.infer import OpenStroke
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke67_obj import (
    FACING_EDGE_BIT,
    OS67_NEW_PARAM_PREFIXES,
    OpenStroke67Poly,
    _facing_edge_features_v67,
    gpu_facing_parallel_links,
    object_centric_loss_v67,
)
from openstroke.object_eval import object_counts_multiclass
from openstroke.train import PRESETS


_FI = {nm: i for i, nm in enumerate(FEATURE_NAMES)}
_OBJ8_NAMES = [
    "other",
    "Duct",
    "Elbow",
    "Elbow vuông",
    "Concentric Reducer",
    "Eccentric Reducer",
    "Chân rẽ",
    "Tee",
]


def _make_line_pts(p0: np.ndarray, p1: np.ndarray, n_pts: int = 16) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[:, None]
    return (1.0 - t) * p0[None, :] + t * p1[None, :]


def _make_arc_pts(cx: float, cy: float, r: float, a0: float, a1: float, n_pts: int = 16) -> np.ndarray:
    ang = np.linspace(a0, a1, n_pts, dtype=np.float32)
    return np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=-1)


def _synthetic_page(n_extra_bg: int = 12, seed: int = 7) -> Page:
    """Build a synthetic 2D CAD page containing:
    - Object 0 (Duct, ocls=1): un-flanged 2-wall straight duct (2 parallel walls, no end caps)
    - Object 1 (Duct, ocls=1): flanged closed 4-wall rectangle
    - Object 2 (Elbow, ocls=2): un-flanged concentric 90-deg curved elbow (2 arcs)
    - Object 3 (Concentric Reducer, ocls=4): un-flanged tapered 2-wall reducer
    - Background strokes (ocls=0, oinst=-1): distant walls & distractors
    """
    rng = np.random.default_rng(seed)
    pts_list: list[np.ndarray] = []
    labels: list[int] = []
    oinsts: list[int] = []
    oclss: list[int] = []
    widths: list[float] = []
    rgbs: list[tuple[float, float, float]] = []
    curved: list[float] = []

    def add_line(x0, y0, x1, y1, lab, oi, oc, w=0.6, rgb=(0.0, 0.2, 0.8)):
        pts_list.append(_make_line_pts(np.array([x0, y0], np.float32), np.array([x1, y1], np.float32)))
        labels.append(lab)
        oinsts.append(oi)
        oclss.append(oc)
        widths.append(w)
        rgbs.append(rgb)
        curved.append(0.0)

    def add_arc(cx, cy, r, a0, a1, lab, oi, oc, w=0.6, rgb=(0.0, 0.2, 0.8)):
        pts_list.append(_make_arc_pts(cx, cy, r, a0, a1))
        labels.append(lab)
        oinsts.append(oi)
        oclss.append(oc)
        widths.append(w)
        rgbs.append(rgb)
        curved.append(1.0)

    # Obj 0: un-flanged 2-wall duct (length 120, width 24)
    add_line(40, 60, 160, 60, 1, 0, 1)
    add_line(40, 84, 160, 84, 1, 0, 1)

    # Obj 1: flanged closed duct (length 100, width 24)
    add_line(180, 60, 280, 60, 1, 1, 1)
    add_line(180, 84, 280, 84, 1, 1, 1)
    add_line(180, 60, 180, 84, 1, 1, 1)
    add_line(280, 60, 280, 84, 1, 1, 1)

    # Obj 2: un-flanged concentric 90-deg curved Elbow
    add_arc(340, 120, 60.0, 0.0, 0.5 * math.pi, 1, 2, 2)
    add_arc(340, 120, 36.0, 0.0, 0.5 * math.pi, 1, 2, 2)

    # Obj 3: un-flanged tapered Concentric Reducer
    add_line(60, 200, 140, 206, 1, 3, 4)
    add_line(60, 232, 140, 226, 1, 3, 4)

    # Background strokes well separated
    for k in range(n_extra_bg):
        bx = float(rng.uniform(420, 740))
        by = float(rng.uniform(40, 440))
        dx = float(rng.uniform(-50, 50))
        dy = float(rng.uniform(-50, 50))
        if math.hypot(dx, dy) < 8.0:
            dx = 25.0
        add_line(bx, by, bx + dx, by + dy, 0, -1, 0, w=0.35, rgb=(0.2, 0.2, 0.2))

    pts = np.stack(pts_list, axis=0).astype(np.float32)  # (N, 16, 2) absolute
    N = len(pts)
    p0 = pts[:, 0]
    p1 = pts[:, -1]
    xy = pts.mean(axis=1).astype(np.float32)
    pts_rel = (pts - xy[:, None, :]).astype(np.float16)
    seg_d = pts[:, 1:] - pts[:, :-1]
    length = np.hypot(seg_d[..., 0], seg_d[..., 1]).sum(axis=1).astype(np.float32)
    vec = p1 - p0
    ang = np.arctan2(vec[:, 1], vec[:, 0])

    x = np.zeros((N, N_FEATURES), dtype=np.float32)
    x[:, _FI["log_len"]] = np.log1p(length)
    x[:, _FI["dir_cos2"]] = np.cos(2.0 * ang)
    x[:, _FI["dir_sin2"]] = np.sin(2.0 * ang)
    x[:, _FI["log_width"]] = np.log1p(10.0 * np.array(widths, np.float32))
    x[:, _FI["frac_c"]] = np.array(curved, np.float32)
    x[:, _FI["stroke_r"]] = np.array([c[0] for c in rgbs], np.float32)
    x[:, _FI["stroke_g"]] = np.array([c[1] for c in rgbs], np.float32)
    x[:, _FI["stroke_b"]] = np.array([c[2] for c in rgbs], np.float32)
    x[:, _FI["has_stroke"]] = 1.0
    x[:, _FI["type_s"]] = 1.0
    x[:, _FI["log_nseg"]] = np.log1p(1.0)

    # Simple endpoint-touch links for Obj 1 (flanged closed rectangle: indices 2,3,4,5)
    edges = np.array([[2, 4], [2, 5], [3, 4], [3, 5]], dtype=np.int64)
    ekind = np.array([1, 1, 1, 1], dtype=np.int64)

    style = np.array([1 if lb > 0 else 2 for lb in labels], dtype=np.int64)
    return Page(
        stem="synth_v67",
        mode="hvac",
        x=x,
        xy=xy,
        pts=pts_rel,
        layer=np.zeros(N, dtype=np.int64),
        label=np.array(labels, dtype=np.uint8),
        length=length,
        index=np.arange(N, dtype=np.int64),
        style=style,
        edges=edges,
        ekind=ekind,
        oinst=np.array(oinsts, dtype=np.int64),
        ocls=np.array(oclss, dtype=np.int64),
        octr=xy.astype(np.float64),
    )


def _tiny_v67(obj_classes: int = 8, facing_links: bool = True, obj_class_names=None) -> OpenStroke67Poly:
    return build(
        "openstroke67-poly",
        N_FEATURES,
        dims=(32, 48, 64, 96, 128),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        head_dim=8,
        patch=64,
        img_pretrained=False,
        img_max_px=128,
        obj_classes=obj_classes,
        obj_class_names=obj_class_names or (_OBJ8_NAMES[:obj_classes] if obj_classes >= 2 else None),
        facing_links=facing_links,
    )


def test_build_openstroke67_poly_and_dynamic_classes():
    assert "openstroke67-poly" in ARCHS
    assert "openstroke67-poly" in PRESETS

    m8 = _tiny_v67(obj_classes=8, obj_class_names=_OBJ8_NAMES)
    assert isinstance(m8, OpenStroke67Poly)
    assert m8.config["arch"] == "openstroke67-poly"
    assert m8.config["obj_v67"] is True
    assert m8.config["obj_v66"] is False
    assert m8.config["facing_links"] is True
    assert m8.config["obj_classes"] == 8
    assert m8.config["obj_class_names"] == _OBJ8_NAMES
    assert getattr(m8, "obj_refiner_v66", None) is None
    assert m8.obj_refiner_v67 is not None
    assert m8.obj_refiner_v67.obj_cls_head_v67 is not None

    # Class-agnostic mode (obj_classes=0) and arbitrary dataset K=5 (zero hardcoded names!)
    m0 = _tiny_v67(obj_classes=0)
    assert m0.obj_refiner_v67.obj_cls_head_v67 is None
    m5 = _tiny_v67(obj_classes=5, obj_class_names=["other", "Wall", "Door", "Window", "Column"])
    assert m5.obj_refiner_v67.obj_cls_head_v67[-1].out_features == 5
    assert m5.config["obj_class_names"] == ["other", "Wall", "Door", "Window", "Column"]


def test_gpu_facing_parallel_links_straight_taper_arc_and_no_room_leak():
    page = _synthetic_page(n_extra_bg=8)
    w = window(page, 0, 64)
    b = collate([w], topo_mode="uni")
    BN = b["mask0"].numel()
    mask_f = b["mask0"].reshape(BN).bool()
    p_seed = torch.zeros(BN)
    p_seed[:10] = 0.9  # Activate all 4 foreground objects (indices 0..9)
    # Also activate two distant background lines (>120 pt apart) to confirm distance cap
    p_seed[10:12] = 0.9

    fi, fj = gpu_facing_parallel_links(b, p_seed, mask_f)
    pairs = {tuple(sorted((int(a), int(c)))) for a, c in zip(fi.tolist(), fj.tolist())}
    # Obj 0 un-flanged straight 2-wall duct (0 <-> 1)
    assert (0, 1) in pairs, f"Missing facing link for un-flanged straight duct; got {pairs}"
    # Obj 2 un-flanged concentric curved Elbow (6 <-> 7)
    assert (6, 7) in pairs, f"Missing facing link for un-flanged concentric curved elbow; got {pairs}"
    # Obj 3 un-flanged tapered Concentric Reducer (8 <-> 9)
    assert (8, 9) in pairs, f"Missing facing link for un-flanged tapered reducer; got {pairs}"

    # Verify (i <-> j) symmetry of _facing_edge_features_v67
    abs_pts = (b["xy0"][:, :, None, :] + b["pts"]).float().reshape(BN, -1, 2)
    ep0, ep1 = abs_pts[:, 0], abs_pts[:, -1]
    is_f = torch.ones(len(fi), dtype=torch.bool)
    f_ij, m_ij = _facing_edge_features_v67(b, ep0, ep1, abs_pts, fi, fj, is_f)
    f_ji, m_ji = _facing_edge_features_v67(b, ep0, ep1, abs_pts, fj, fi, is_f)
    assert float((f_ij - f_ji).abs().max()) < 1e-6
    assert float((m_ij - m_ji).abs().max()) < 1e-5

    # Verify 45-deg rotated un-flanged straight duct ALSO gets a facing link
    pts_rot = []
    c45, s45 = math.cos(math.pi / 4.0), math.sin(math.pi / 4.0)
    R = np.array([[c45, -s45], [s45, c45]], dtype=np.float32)
    for y0 in (0.0, 24.0):
        lp = _make_line_pts(np.array([0.0, y0], np.float32), np.array([120.0, y0], np.float32))
        pts_rot.append((lp @ R.T) + np.array([200.0, 200.0], np.float32))
    # Plus one distant wall 160 pt away (must NOT link)
    lp_far = _make_line_pts(np.array([0.0, 184.0], np.float32), np.array([120.0, 184.0], np.float32))
    pts_rot.append((lp_far @ R.T) + np.array([200.0, 200.0], np.float32))
    pr_abs = torch.from_numpy(np.stack(pts_rot, axis=0))[None]  # (1, 3, 16, 2)
    xy_rot = pr_abs.mean(dim=2)
    pr_rel = pr_abs - xy_rot[:, :, None, :]
    xr = torch.zeros((1, 3, N_FEATURES))
    xr[:, :, _FI["has_stroke"]] = 1.0
    b_rot = {
        "xy0": xy_rot,
        "pts": pr_rel,
        "length": torch.full((1, 3), 120.0),
        "x": xr,
        "mask0": torch.ones((1, 3), dtype=torch.bool),
    }
    r_i, r_j = gpu_facing_parallel_links(b_rot, torch.ones(3), torch.ones(3, dtype=torch.bool))
    rpairs = {tuple(sorted((int(a), int(c)))) for a, c in zip(r_i.tolist(), r_j.tolist())}
    assert (0, 1) in rpairs
    assert (0, 2) not in rpairs and (1, 2) not in rpairs


def test_invariances_d4_reversal_layer_and_cad_packing():
    torch.manual_seed(11)
    m = _tiny_v67(obj_classes=8, facing_links=True).eval()
    # Give non-zero random weights to zero-init heads so invariance is tested non-trivially!
    with torch.no_grad():
        for nm, p in m.named_parameters():
            if any(k in nm for k in ("facing_enc", "obj_img_proj", "obj_cls_head_v67", "bc_other_proj", "junc_enc", "corridor_v66", "reg_gate")):
                p.normal_(0.0, 0.05)

    page = _synthetic_page(n_extra_bg=8, seed=13)
    w0 = window(page, 0, 64)
    b0 = collate([w0], topo_mode="uni")
    with torch.inference_mode():
        z0 = m(b0).clone()
        oc0 = m.last_obj_cls.clone()
        e0 = m.last_edge[0].clone() if m.last_edge is not None else None

    # 1. Exact 0 PDF layer invariance
    b_lay = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    b_lay["layer"] = (b_lay["layer"] + 5) % 13
    with torch.inference_mode():
        z_lay = m(b_lay)
        oc_lay = m.last_obj_cls.clone()
    assert float((z_lay - z0).abs().max()) == 0.0
    assert float((oc_lay - oc0).abs().max()) == 0.0

    # 2. Exact 0 log_nseg & close_path (CAD packing) invariance
    b_pack = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    b_pack["x"][:, :, _FI["log_nseg"]] += 4.5
    b_pack["x"][:, :, _FI["close_path"]] = 1.0 - b_pack["x"][:, :, _FI["close_path"]]
    with torch.inference_mode():
        z_pack = m(b_pack)
        oc_pack = m.last_obj_cls.clone()
    assert float((z_pack - z0).abs().max()) == 0.0
    assert float((oc_pack - oc0).abs().max()) == 0.0

    # 3. Direct UnifiedObjectRefinerV67 invariance: D_4 (all 8 views), path reversal, and (i<->j) edge swap
    ref = m.obj_refiner_v67
    ref.eval()
    B, N = b0["mask0"].shape
    dim0 = int(m.config["dims"][0])
    torch.manual_seed(77)
    h_tok = torch.randn(B, N, dim0)
    z_tok = torch.randn(B, N) * 1.5
    e_links = (
        torch.tensor([2, 2, 3, 3], dtype=torch.long),
        torch.tensor([4, 5, 4, 5], dtype=torch.long),
        torch.tensor([1, 1, 1, 1], dtype=torch.long),
    )

    def _run_ref(bk, hi, zi, links):
        with torch.inference_mode():
            zo, st = ref(hi, zi, bk, links, None, hi_info=None, stroke_classes=1, v62_ctx=None, z_stage1=zi)
            return zo, st["obj_cls_tok"], st["edge_logit"]

    zr0, ocr0, er0 = _run_ref(b0, h_tok, z_tok, e_links)

    # 3a. Path reversal (`pts.flip(dims=(2,))`) on UnifiedObjectRefinerV67 -> exact < 1e-5!
    b_rev = {**b0, "pts": b0["pts"].flip(dims=(2,))}
    zr_rev, ocr_rev, er_rev = _run_ref(b_rev, h_tok, z_tok, e_links)
    assert float((zr_rev - zr0).abs().max()) < 1e-5
    assert float((ocr_rev - ocr0).abs().max()) < 1e-5
    assert float((er_rev - er0).abs().max()) < 1e-5

    # 3b. Edge (i <-> j) swap on UnifiedObjectRefinerV67 -> exact < 1e-5!
    e_swapped = (e_links[1], e_links[0], e_links[2])
    zr_sw, ocr_sw, er_sw = _run_ref(b0, h_tok, z_tok, e_swapped)
    assert float((zr_sw - zr0).abs().max()) < 1e-5
    assert float((ocr_sw - ocr0).abs().max()) < 1e-5
    assert float((er_sw - er0).abs().max()) < 1e-5

    # 3c. All 7 non-identity D_4 dihedral transforms on UnifiedObjectRefinerV67 -> exact < 1e-4!
    pos0 = b0["pos"][0].numpy()
    order0 = np.argsort(pos0)
    for k_d4 in range(1, 8):
        wk = dihedral(w0, k_d4)
        bk = collate([wk], topo_mode="uni")
        posk = bk["pos"][0].numpy()
        inv_map = {int(p): idx for idx, p in enumerate(posk)}
        perm_0_to_k = torch.tensor([inv_map[int(p)] for p in pos0], dtype=torch.long)
        hk = torch.zeros_like(h_tok)
        zk = torch.zeros_like(z_tok)
        hk[0, perm_0_to_k] = h_tok[0]
        zk[0, perm_0_to_k] = z_tok[0]
        ek_links = (perm_0_to_k[e_links[0]], perm_0_to_k[e_links[1]], e_links[2])
        zr_k, ocr_k, _ = _run_ref(bk, hk, zk, ek_links)
        orderk = np.argsort(posk)
        dz = float((zr_k[0, orderk] - zr0[0, order0]).abs().max())
        doc = float((ocr_k[0, orderk] - ocr0[0, order0]).abs().max())
        assert dz < 1e-4, f"RefinerV67 D4 view {k_d4}: dz={dz}"
        assert doc < 1e-4, f"RefinerV67 D4 view {k_d4}: doc={doc}"


def test_warm_start_from_v66_step0_parity_and_dynamic_resize():
    torch.manual_seed(3)
    m66 = build(
        "openstroke66-poly",
        N_FEATURES,
        dims=(32, 48, 64, 96, 128),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        head_dim=8,
        patch=64,
        img_pretrained=False,
        img_max_px=128,
    ).eval()

    # Warm-start v67 from v66 with facing_links=False -> bit-exact Step-0 parity on stroke logits!
    m67 = _tiny_v67(obj_classes=8, facing_links=False).eval()
    load_weights(m67, m66.state_dict(), new_heads=True)

    page = _synthetic_page(n_extra_bg=8, seed=19)
    b = collate([window(page, 0, 64)], topo_mode="uni")
    with torch.inference_mode():
        z66 = m66(b)
        z67 = m67(b)
    assert float((z67 - z66).abs().max()) < 1e-5

    # Dynamic class resizing (obj_classes=8 -> obj_classes=11) with new_heads=True
    m67_11 = _tiny_v67(obj_classes=11, facing_links=True).eval()
    load_weights(m67_11, m67.state_dict(), new_heads=True)
    assert m67_11.obj_refiner_v67.obj_cls_head_v67[-1].out_features == 11


def test_v67_augmentations():
    page = _synthetic_page(n_extra_bg=10, seed=5)
    w = window(page, 0, 64)
    rng = np.random.default_rng(42)

    # 1. pale_fg_window alters style widths/colors in-place without touching labels
    x_pale = w["x"].copy()
    pale_fg_window(x_pale, rng)
    widths_p = np.expm1(x_pale[:, _FI["log_width"]]) / 10.0
    assert float(widths_p.max()) <= 0.40
    assert float(x_pale[:, _FI["stroke_r"]].min()) >= 0.44

    # 2. Bidirectional heavy_pen_window produces dark thick BG distractors
    hit_dark_bg = False
    for s in range(10):
        x_hp = w["x"].copy()
        heavy_pen_window(x_hp, np.random.default_rng(s), label=w["label"], bidir=True)
        bg = w["label"] == 0
        bg_w = np.expm1(x_hp[bg, _FI["log_width"]]) / 10.0
        bg_r = x_hp[bg, _FI["stroke_r"]]
        if (bg_w >= 0.94).any() and (bg_r <= 0.13).any():
            hit_dark_bg = True
            break
    assert hit_dark_bg, "Bidirectional heavy_pen_window did not produce dark thick BG distractors"

    # 3. explode_polylines_window un-flanged mode drops short ticks on closed foreground objects
    w_ex = explode_polylines_window(w, np.random.default_rng(0), unflange_p=1.0)
    # Obj 1 originally had 4 strokes (2 long 100pt walls + 2 short 24pt flanges)
    n_obj1_before = int((w["oinst"] == 1).sum())
    n_obj1_after = int((w_ex["oinst"] == 1).sum())
    assert n_obj1_before == 4 and n_obj1_after < 4


def test_train_steps_gradients_and_eval():
    torch.manual_seed(9)
    m = _tiny_v67(obj_classes=8, facing_links=True).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    page = _synthetic_page(n_extra_bg=10, seed=21)
    b = collate([window(page, 0, 64)], topo_mode="uni")

    grad_seen: set[str] = set()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        z = m(b)
        l_bce = torch.nn.functional.binary_cross_entropy_with_logits(z[b["mask0"]], b["label"][b["mask0"]].float())
        l_obj = object_centric_loss_v67(m.obj_refiner_v67, m.last_obj_v67, b)
        loss = l_bce + l_obj
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        for nm, p in m.named_parameters():
            if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0:
                grad_seen.add(nm)
        opt.step()

    # Verify non-zero finite gradients reached all key new OpenStroke67-Poly modules
    for key in ("corridor_v66", "reg_gate", "junc_enc", "facing_enc", "obj_img_proj", "obj_cls_head_v67", "bc_other_proj"):
        assert any(key in nm for nm in grad_seen), f"Zero/missing gradient on {key}; seen={sorted(grad_seen)[:20]}"

    # Verify dynamic predict_page (TTA x2) + dynamic object_counts_multiclass
    m.eval()
    oval, ev = [], []
    sc = predict_page(m, page, 64, torch.device("cpu"), batch=2, tta=2, obj_out=oval, edge_out=ev)
    assert sc.shape == (len(page),)
    assert len(oval) == 1 and oval[0].shape == (len(page), 8)
    assert np.allclose(oval[0].sum(axis=1), 1.0, atol=1e-4)
    assert len(ev) == 1

    # With oracle probs/oprob/edges, object_counts_multiclass must achieve 100% match across all 4 objects!
    oracle_prob = page.label.astype(np.float32)
    oracle_oprob = np.zeros((len(page), 8), dtype=np.float32)
    for i, c in enumerate(page.ocls):
        oracle_oprob[i, int(c)] = 1.0
    # Link same-oinst strokes with strong positive logit (+6.0)
    oe_pairs, oe_logits = [], []
    for oi in np.unique(page.oinst[page.oinst >= 0]):
        idx = np.flatnonzero(page.oinst == oi)
        for k in range(len(idx) - 1):
            oe_pairs.append([int(idx[k]), int(idx[k + 1])])
            oe_logits.append(6.0)
    by_cls = {}
    cnt = object_counts_multiclass(
        page, oracle_prob, 0.5, (np.array(oe_pairs, np.int64), np.array(oe_logits, np.float32)),
        oracle_oprob, class_names=_OBJ8_NAMES, by_class=by_cls, signed=True,
    )
    assert cnt.tolist() == [4.0, 4.0, 4.0]
    assert by_cls["Duct"].tolist() == [2.0, 2.0, 2.0]
    assert by_cls["Elbow"].tolist() == [1.0, 1.0, 1.0]
    assert by_cls["Concentric Reducer"].tolist() == [1.0, 1.0, 1.0]


def test_e2e_poly_decoder_flanged_unflanged_elbow_and_other_rejection():
    # 1. Flanged closed 200x30 rectangle
    flanged = np.array([
        [[0, 0], [200, 0]],
        [[200, 0], [200, 30]],
        [[200, 30], [0, 30]],
        [[0, 30], [0, 0]],
    ], dtype=np.float64)
    p_fl = build_object_polygon(flanged, shape_name="Duct")
    assert p_fl is not None and abs(p_fl.area - 6000.0) < 5.0

    # 2. Un-flanged 2-wall open duct WITH dashed interior centerline (zero end caps!)
    unflanged = np.array([
        [[0, 0], [200, 0]],
        [[0, 30], [200, 30]],
        [[20, 15], [60, 15]],
        [[90, 15], [130, 15]],
    ], dtype=np.float64)
    p_uf = build_object_polygon(unflanged, shape_name="Duct")
    assert p_uf is not None and abs(p_uf.area - 6000.0) < 5.0

    # 3. Un-flanged concentric 90-deg curved Elbow (outer R=60, inner R=30, zero end caps!)
    th = np.linspace(0.0, 0.5 * math.pi, 17)
    outer_segs = np.stack([
        np.stack([60.0 * np.cos(th[:-1]), 60.0 * np.sin(th[:-1])], axis=-1),
        np.stack([60.0 * np.cos(th[1:]), 60.0 * np.sin(th[1:])], axis=-1),
    ], axis=1)
    inner_segs = np.stack([
        np.stack([30.0 * np.cos(th[:-1]), 30.0 * np.sin(th[:-1])], axis=-1),
        np.stack([30.0 * np.cos(th[1:]), 30.0 * np.sin(th[1:])], axis=-1),
    ], axis=1)
    elbow_segs = np.concatenate([outer_segs, inner_segs], axis=0)
    p_el = build_object_polygon(elbow_segs, shape_name="Elbow", is_curved=True)
    exact_elbow_area = 0.25 * math.pi * (60.0**2 - 30.0**2)
    assert p_el is not None and abs(p_el.area - exact_elbow_area) / exact_elbow_area < 0.05

    # 4. Full decode_e2e_polygons with class 0 (other) rejection
    all_segs = np.array([
        [[0, 0], [200, 0]],     # Duct wall A
        [[0, 30], [200, 30]],   # Duct wall B
        [[400, 0], [450, 0]],   # Architectural wall A (model votes other=0!)
        [[400, 20], [450, 20]], # Architectural wall B (model votes other=0!)
    ], dtype=np.float64)
    prob = np.array([0.95, 0.92, 0.70, 0.70], dtype=np.float32)
    edges = (np.array([[0, 1], [2, 3]], dtype=np.int64), np.array([5.0, 5.0], dtype=np.float32))
    oprob = np.zeros((4, 8), dtype=np.float32)
    oprob[0:2, 1] = 0.95  # Duct
    oprob[2:4, 0] = 0.90  # other -> must be rejected!
    objs, cls_out, inst_out = decode_e2e_polygons(
        all_segs, prob, edges, oprob, obj_class_names=_OBJ8_NAMES,
        thr=0.5, include_mieng_gio=False, apply_suffixes=False,
    )
    assert len(objs) == 1
    assert objs[0]["shape_name"] == "Duct"
    assert cls_out[:2].tolist() == [1, 1] and cls_out[2:].tolist() == [0, 0]
    assert inst_out[:2].tolist() == [0, 0] and inst_out[2:].tolist() == [-1, -1]


def test_openstroke_infer_api_end_to_end(tmp_path):
    m = _tiny_v67(obj_classes=8, facing_links=True, obj_class_names=_OBJ8_NAMES).eval()
    ckpt = tmp_path / "os67_tiny.pt"
    torch.save(
        {
            "model": m.state_dict(),
            "config": m.config,
            "threshold": 0.0,  # force all strokes above threshold so groups populate deterministically
            "window": 64,
            "feature_names": FEATURE_NAMES,
            "deploy": True,
        },
        ckpt,
    )
    # Include an exact coincident duplicate stroke to verify dedup_coincident lossless scatter-back
    payload = {
        "shapes": [
            {"items": [["l", [40.0, 60.0], [160.0, 60.0]]], "type": "s", "color": [0.0, 0.2, 0.8], "width": 0.6, "layer": "A"},
            {"items": [["l", [40.0, 60.0], [160.0, 60.0]]], "type": "s", "color": [0.0, 0.2, 0.8], "width": 0.6, "layer": "B"},
            {"items": [["l", [40.0, 84.0], [160.0, 84.0]]], "type": "s", "color": [0.0, 0.2, 0.8], "width": 0.6, "layer": "A"},
            {"items": [["l", [300.0, 300.0], [360.0, 300.0]]], "type": "s", "color": [0.1, 0.1, 0.1], "width": 0.3, "layer": "C"},
        ],
        "document_metadata": {"page_width": 500.0, "page_height": 400.0},
    }
    runner = OpenStroke(ckpt, device="cpu", fuse=False)
    desc = runner.describe()
    assert desc["obj_classes"] == 8
    assert desc["obj_class_names"] == _OBJ8_NAMES
    res = runner.predict(payload, tta=1, verbose=False)[0]
    assert res.strokes.prob.shape == (4,)
    assert res.strokes.oprob is not None and res.strokes.oprob.shape == (4, 8)
    assert res.strokes.groups is not None
    assert res.strokes.groups["source"] == "obj_v67"
    assert res.strokes.groups["names"] == _OBJ8_NAMES
    assert res.strokes.groups["instance_id"].shape == (4,)
    # Coincident twins (0 and 1) must receive identical probs and identical oprob
    assert np.allclose(res.strokes.prob[0], res.strokes.prob[1], atol=1e-6)
    assert np.allclose(res.strokes.oprob[0], res.strokes.oprob[1], atol=1e-6)
