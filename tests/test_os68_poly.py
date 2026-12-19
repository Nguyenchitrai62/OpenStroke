"""Unit & integration tests for OpenStroke68-Poly (End-to-End Neural Closed-Polygon B-Rep Network)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import Polygon

from openstroke.data import (
    Augment,
    Page,
    augment,
    collate,
    dashize_window,
    dihedral,
    explode_polylines_window,
    window,
)
from openstroke.features import FEATURE_NAMES, N_FEATURES
from openstroke.infer import OpenStroke
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke68_poly import (
    OS68_NEW_PARAM_PREFIXES,
    POLY_V68_LOSS_W,
    OpenStroke68Poly,
    PolyBRepHeadV68,
    SymRoI5x5,
    object_centric_loss_v68,
    poly_brep_loss_v68,
)
from openstroke.poly_brep import (
    POLY_GEO_DIM,
    POLY_OV_SYM_DIM,
    build_poly_brep_graph,
    decode_v68_objects,
    eval_poly_v68_counts,
    match_proposals_to_gt,
    propose_closed_polygons,
)
from openstroke.results import Results
from openstroke.geometry import PageSegments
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


def _segs_from_lines(lines: list[tuple[float, float, float, float]]) -> PageSegments:
    """Build a minimal ``PageSegments`` where each shape is a single straight segment."""
    n = len(lines)
    seg = np.array(lines, dtype=np.float64).reshape(n, 4)
    return PageSegments(
        seg=seg,
        owner=np.arange(n, dtype=np.int64),
        shape_offsets=np.arange(n + 1, dtype=np.int64),
    )


def _apply_d4(xy: np.ndarray, k: int) -> np.ndarray:
    """Apply dihedral symmetry ``k in 0..7`` (4 rotations × optional horizontal mirror)."""
    x, y = xy[..., 0].copy(), xy[..., 1].copy()
    if k >= 4:
        x = -x
    rot = k % 4
    for _ in range(rot):
        x, y = -y, x
    return np.stack([x, y], axis=-1)


def _synthetic_shared_flange_scene():
    """Exact reproduction of the user's UAT defect:
    - Vertical Duct (40..64, 100..220) and Tee body (20..84, 50..100) sharing ONE single
      horizontal flange stroke at y=100, x in [40, 64] (stroke index 0)!
    - Plus a crossing horizontal Duct overlapping the vertical Duct (testing KEEP_BOTH),
      and an exact square (200..240, 200..240) to test D_4 u <-> v transpose invariance.
    """
    lines = [
        # Stroke 0: SHARED horizontal flange between vertical Duct (top) and Tee (bottom)!
        (40.0, 100.0, 64.0, 100.0),
        # Vertical Duct remaining 3 sides (x in [40, 64], y in [100, 220])
        (40.0, 100.0, 40.0, 220.0),  # 1: left wall
        (64.0, 100.0, 64.0, 220.0),  # 2: right wall
        (40.0, 220.0, 64.0, 220.0),  # 3: top cap
        # Tee body remaining sides (x in [20, 84], y in [50, 100], closed with shared stroke 0!)
        (20.0, 100.0, 40.0, 100.0),  # 4: top-left shoulder
        (64.0, 100.0, 84.0, 100.0),  # 5: top-right shoulder
        (20.0, 50.0, 20.0, 100.0),   # 6: left cap
        (84.0, 50.0, 84.0, 100.0),   # 7: right cap
        (20.0, 50.0, 84.0, 50.0),    # 8: bottom wall
        # Exact square (200..240, 200..240) for u<->v symmetry test
        (200.0, 200.0, 240.0, 200.0),  # 9
        (240.0, 200.0, 240.0, 240.0),  # 10
        (240.0, 240.0, 200.0, 240.0),  # 11
        (200.0, 240.0, 200.0, 200.0),  # 12
        # Background distractor well away
        (400.0, 40.0, 460.0, 40.0),    # 13
        (460.0, 40.0, 460.0, 70.0),    # 14
    ]
    segs = _segs_from_lines(lines)
    prob = np.ones(len(lines), dtype=np.float32) * 0.95
    prob[13:] = 0.02
    gt_polys = [
        Polygon([(40, 100), (64, 100), (64, 220), (40, 220)]),  # Duct (cls=1)
        Polygon([(20, 50), (84, 50), (84, 100), (64, 100), (40, 100), (20, 100)]),  # Tee (cls=7)
        Polygon([(200, 200), (240, 200), (240, 240), (200, 240)]),  # Elbow vuông (cls=3)
    ]
    gt_cls = np.array([1, 7, 3], dtype=np.int64)
    return lines, segs, prob, gt_polys, gt_cls


def _synthetic_page_v68(seed: int = 11) -> tuple[Page, PageSegments, list[Polygon], np.ndarray]:
    """Build a synthetic ``Page`` with attached ``poly68`` B-Rep cache & ``gt_poly68``."""
    lines, segs, prob, gt_polys, gt_cls = _synthetic_shared_flange_scene()
    N = len(lines)
    pts = np.stack(
        [_make_line_pts(np.array([x0, y0], np.float32), np.array([x1, y1], np.float32)) for x0, y0, x1, y1 in lines],
        axis=0,
    )
    xy = pts.mean(axis=1).astype(np.float32)
    pts_rel = (pts - xy[:, None, :]).astype(np.float16)
    seg_d = pts[:, 1:] - pts[:, :-1]
    length = np.hypot(seg_d[..., 0], seg_d[..., 1]).sum(axis=1).astype(np.float32)
    vec = pts[:, -1] - pts[:, 0]
    ang = np.arctan2(vec[:, 1], vec[:, 0])

    x = np.zeros((N, N_FEATURES), dtype=np.float32)
    x[:, _FI["log_len"]] = np.log1p(length)
    x[:, _FI["dir_cos2"]] = np.cos(2.0 * ang)
    x[:, _FI["dir_sin2"]] = np.sin(2.0 * ang)
    x[:, _FI["log_width"]] = np.log1p(6.0)
    x[:, _FI["stroke_r"]] = 0.0
    x[:, _FI["stroke_g"]] = 0.3
    x[:, _FI["stroke_b"]] = 0.8
    x[:, _FI["has_stroke"]] = 1.0
    x[:, _FI["type_s"]] = 1.0
    x[:, _FI["log_nseg"]] = np.log1p(1.0)

    labels = (prob >= 0.5).astype(np.uint8)
    oinst = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, -1, -1], dtype=np.int32)
    ocls = np.array([1, 1, 1, 1, 7, 7, 7, 7, 7, 3, 3, 3, 3, 0, 0], dtype=np.int32)
    edges = np.array([[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [0, 5], [4, 6], [5, 7], [6, 8], [7, 8]], dtype=np.int64)
    ekind = np.ones(len(edges), dtype=np.int8)

    polys, is_open = propose_closed_polygons(segs, prob, thr=0.25)
    curved = np.zeros(N, dtype=bool)
    graph = build_poly_brep_graph(polys, is_open, segs, curved, center_xy=None, n_shapes=N)
    targets = match_proposals_to_gt(polys, gt_polys, gt_cls, graph["ov_ij"])
    poly68 = {
        "poly_geo": graph["poly_geo"],
        "poly_roi_xy": graph["poly_roi_xy"],
        "poly_center": graph["poly_center"],
        "bdry_p": graph["bdry_p"],
        "bdry_pos": graph["bdry_s"],
        "bdry_w": graph["bdry_w"],
        "int_p": graph["int_p"],
        "int_pos": graph["int_s"],
        "int_w": graph["int_w"],
        "adj_ij": graph["adj_ij"],
        "adj_feat": graph["adj_feat"],
        "ov_ij": graph["ov_ij"],
        "ov_feat": graph["ov_feat"],
        "y_cls": targets["y_cls"],
        "y_iou": targets["y_iou"],
        "y_ov": targets["y_ov"],
    }

    page = Page(
        stem="synth_v68",
        mode="hvac",
        x=x,
        xy=xy,
        pts=pts_rel,
        layer=np.zeros(N, dtype=np.int64),
        label=labels,
        length=length,
        index=np.arange(N, dtype=np.int64),
        style=np.where(labels > 0, 1, 2).astype(np.int64),
        edges=edges,
        ekind=ekind.astype(np.int64),
        oinst=oinst,
        ocls=ocls,
        octr=xy.copy(),
        poly68=poly68,
        gt_poly68=(gt_polys, gt_cls, np.zeros(len(gt_cls), dtype=bool)),
    )
    return page, segs, gt_polys, gt_cls


# ---------------------------------------------------------------------------
# 1. Registry & Preset tests
# ---------------------------------------------------------------------------


def test_registry_and_preset():
    assert "openstroke68-poly" in ARCHS
    assert "openstroke68-poly" in PRESETS
    cfg = ARCHS["openstroke68-poly"]
    assert cfg["poly_v68"] is True
    assert cfg["obj_v67"] is True
    assert cfg["facing_links"] is True
    m = build("openstroke68-poly", N_FEATURES, obj_classes=8, obj_class_names=_OBJ8_NAMES)
    assert isinstance(m, OpenStroke68Poly)
    assert m.config["poly_v68"] is True
    assert m.config["obj_classes"] == 8
    assert m.config["obj_class_names"] == _OBJ8_NAMES


# ---------------------------------------------------------------------------
# 2. Shared-flange closed-polygon B-Rep test (exact UAT defect fix!)
# ---------------------------------------------------------------------------


def test_shared_flange_closed_objects_and_multi_membership():
    _, segs, prob, gt_polys, gt_cls = _synthetic_shared_flange_scene()
    polys, is_open = propose_closed_polygons(segs, prob, thr=0.25)
    assert len(polys) >= 3, f"Expected >= 3 closed polygons, got {len(polys)}"

    graph = build_poly_brep_graph(polys, is_open, segs, np.zeros(len(prob), bool), center_xy=None, n_shapes=len(prob))
    targets = match_proposals_to_gt(polys, gt_polys, gt_cls, graph["ov_ij"])

    # Identify the two proposals matching the vertical Duct (gt 0) and Tee (gt 1)
    m_duct = [i for i, gi in enumerate(targets["y_gt_id"]) if gi == 0]
    m_tee = [i for i, gi in enumerate(targets["y_gt_id"]) if gi == 1]
    assert len(m_duct) >= 1 and len(m_tee) >= 1, "Both Duct and Tee must be proposed as closed polygons"
    assert targets["y_iou"][m_duct[0]] >= 0.95
    assert targets["y_iou"][m_tee[0]] >= 0.95

    # Crucial check: stroke 0 (shared flange) MUST appear in BOTH Duct and Tee boundary incidence!
    bp, bs = graph["bdry_p"], graph["bdry_s"]
    duct_strokes = set(bs[bp == m_duct[0]].tolist())
    tee_strokes = set(bs[bp == m_tee[0]].tolist())
    assert 0 in duct_strokes, "Shared flange stroke 0 missing from vertical Duct"
    assert 0 in tee_strokes, "Shared flange stroke 0 missing from adjacent Tee"

    # Decode with perfect scores -> both objects survive, both are closed, and BOTH list stroke 0 in shared_strokes!
    M = len(polys)
    K = len(_OBJ8_NAMES)
    cls_probs = np.zeros((M, K), dtype=np.float32)
    for i in range(M):
        c = int(targets["y_cls"][i])
        cls_probs[i, c] = 0.95
        cls_probs[i, 0 if c > 0 else 1] = 0.05
    iou_pred = targets["y_iou"].astype(np.float32)
    ov_probs = np.zeros((len(graph["ov_ij"]), 3), dtype=np.float32)
    if len(ov_probs):
        ov_probs[:, 0] = 0.90  # KEEP_BOTH for non-duplicate crossings

    objs = decode_v68_objects(
        polys,
        cls_probs,
        iou_pred,
        graph["ov_ij"],
        ov_probs,
        _OBJ8_NAMES,
        bdry_p=bp,
        bdry_s=bs,
        fg_thr=0.45,
        is_open=is_open,
    )
    by_name = {o["shape_name"]: o for o in objs}
    assert "Duct" in by_name and "Tee" in by_name
    assert 0 in by_name["Duct"]["strokes"] and 0 in by_name["Duct"]["shared_strokes"]
    assert 0 in by_name["Tee"]["strokes"] and 0 in by_name["Tee"]["shared_strokes"]
    assert by_name["Duct"]["is_open"] is False and by_name["Tee"]["is_open"] is False

    # Eval metrics must be exact 1.000 at both IoU@0.50 and IoU@0.75!
    c50, c75, c_nc50 = eval_poly_v68_counts(objs, gt_polys, gt_cls, None, _OBJ8_NAMES)
    assert c50.tolist() == [3.0, 3.0, 3.0]
    assert c75.tolist() == [3.0, 3.0, 3.0]
    assert c_nc50.tolist() == [3.0, 3.0, 3.0]


# ---------------------------------------------------------------------------
# 3. Strict D_4 8-orientation invariance (including square u <-> v swap!)
# ---------------------------------------------------------------------------


def test_d4_invariance_geo_symroi_and_head():
    torch.manual_seed(42)
    lines, segs0, prob, _, _ = _synthetic_shared_flange_scene()
    polys0, is_open0 = propose_closed_polygons(segs0, prob, thr=0.25)
    # Use a deterministic order of polygons matching centroids after D_4 transform
    curved = np.zeros(len(lines), dtype=bool)
    g0 = build_poly_brep_graph(polys0, is_open0, segs0, curved, center_xy=(120.0, 120.0), n_shapes=len(lines))
    M = len(polys0)
    assert M >= 3

    # Check SymRoI5x5 + PolyBRepHeadV68 under all 8 D_4 transforms with synthetic symmetric feature maps
    head = PolyBRepHeadV68(stroke_dim=32, obj_classes=8, poly_dim=64, depth=2, heads=4).eval()

    # Build a synthetic image field f(x, y) = g(x^2 + y^2) rotated identically under D_4
    S = 64
    scale = torch.tensor([0.08], dtype=torch.float32)
    coords = torch.linspace(-1.0, 1.0, S)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    hi_base = torch.stack([torch.sin(3.0 * (xx * xx + yy * yy) + 0.2 * c) for c in range(32)], dim=0)[None]  # (1,32,S,S)
    fpn_base = torch.stack([torch.cos(2.0 * (xx * xx + yy * yy) + 0.1 * c) for c in range(128)], dim=0)[None]  # (1,128,S,S)

    h_s = torch.randn(len(lines), 32)
    p_s = torch.from_numpy(prob)
    op_s = torch.softmax(torch.randn(len(lines), 8), dim=-1)

    def _run_graph(g, hi_m, fpn_m):
        pd = {
            "p68_bidx": torch.zeros(len(g["poly_geo"]), dtype=torch.long),
            "p68_geo": torch.from_numpy(g["poly_geo"]),
            "p68_roi": torch.from_numpy(g["poly_roi_xy"]),
            "p68_bdry_p": torch.from_numpy(g["bdry_p"]),
            "p68_bdry_s": torch.from_numpy(g["bdry_s"]),
            "p68_bdry_w": torch.from_numpy(g["bdry_w"]),
            "p68_int_p": torch.from_numpy(g["int_p"]),
            "p68_int_s": torch.from_numpy(g["int_s"]),
            "p68_int_w": torch.from_numpy(g["int_w"]),
            "p68_adj_ij": torch.from_numpy(g["adj_ij"]),
            "p68_adj_f": torch.from_numpy(g["adj_feat"]),
            "p68_ov_ij": torch.from_numpy(g["ov_ij"]),
            "p68_ov_f": torch.from_numpy(g["ov_feat"]),
        }
        with torch.no_grad():
            return head(h_s, p_s, op_s, (hi_m, scale, S), (fpn_m, scale, S), pd, n_batch=1)

    out0 = _run_graph(g0, hi_base, fpn_base)

    for k in range(1, 8):
        # Transform both segments AND polygons by exact D_4 around origin (center = (120, 120) -> transformed center)
        c0 = np.array([120.0, 120.0], dtype=np.float64)
        c_k = _apply_d4(c0, k)
        lines_k = []
        for x0, y0, x1, y1 in lines:
            p0 = _apply_d4(np.array([x0, y0]), k)
            p1 = _apply_d4(np.array([x1, y1]), k)
            lines_k.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
        segs_k = _segs_from_lines(lines_k)
        polys_k = [
            Polygon(_apply_d4(np.asarray(p.exterior.coords, dtype=np.float64), k))
            for p in polys0
        ]
        gk = build_poly_brep_graph(polys_k, is_open0, segs_k, curved, center_xy=c_k, n_shapes=len(lines))

        # 1. Exact D_4 invariance of 28D poly_geo (including exact square!)
        geo_diff = float(np.max(np.abs(gk["poly_geo"] - g0["poly_geo"])))
        assert geo_diff < 1e-4, f"poly_geo not D_4 invariant for k={k}: max diff {geo_diff}"

        # 2. Exact D_4 invariance of SymRoI5x5 + PolyBRepHeadV68 outputs
        outk = _run_graph(gk, hi_base, fpn_base)
        cls_diff = float((outk["cls_logits"] - out0["cls_logits"]).abs().max().item())
        iou_diff = float((outk["iou_pred"] - out0["iou_pred"]).abs().max().item())
        assert cls_diff < 1e-3, f"cls_logits not D_4 invariant for k={k}: max diff {cls_diff}"
        assert iou_diff < 1e-3, f"iou_pred not D_4 invariant for k={k}: max diff {iou_diff}"


# ---------------------------------------------------------------------------
# 4. Exact antisymmetry of ov_head under a <-> b swap
# ---------------------------------------------------------------------------


def test_ov_head_exact_antisymmetry():
    torch.manual_seed(123)
    head = PolyBRepHeadV68(stroke_dim=32, obj_classes=8, poly_dim=64, depth=2, heads=4).eval()
    M, N = 4, 12
    h_s = torch.randn(N, 32)
    p_s = torch.rand(N)
    op_s = torch.softmax(torch.randn(N, 8), dim=-1)

    geo = torch.randn(M, POLY_GEO_DIM)
    roi = torch.zeros(M, 25, 2)
    bp = torch.tensor([0, 0, 1, 1, 2, 3], dtype=torch.long)
    bs = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
    bw = torch.ones(6)

    ov_ij_ab = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    ov_f_ab = torch.randn(2, 14)

    # Swap A <-> B and negate antisymmetric channels [POLY_OV_SYM_DIM:]
    ov_ij_ba = ov_ij_ab[:, [1, 0]]
    ov_f_ba = torch.cat([ov_f_ab[:, :POLY_OV_SYM_DIM], -ov_f_ab[:, POLY_OV_SYM_DIM:]], dim=-1)

    def _pd(ov_ij, ov_f):
        return {
            "p68_bidx": torch.zeros(M, dtype=torch.long),
            "p68_geo": geo,
            "p68_roi": roi,
            "p68_bdry_p": bp,
            "p68_bdry_s": bs,
            "p68_bdry_w": bw,
            "p68_int_p": torch.zeros(0, dtype=torch.long),
            "p68_int_s": torch.zeros(0, dtype=torch.long),
            "p68_int_w": torch.zeros(0),
            "p68_adj_ij": torch.zeros((0, 2), dtype=torch.long),
            "p68_adj_f": torch.zeros((0, 12)),
            "p68_ov_ij": ov_ij,
            "p68_ov_f": ov_f,
        }

    with torch.no_grad():
        o_ab = head(h_s, p_s, op_s, None, None, _pd(ov_ij_ab, ov_f_ab), n_batch=1)["ov_logits"]
        o_ba = head(h_s, p_s, op_s, None, None, _pd(ov_ij_ba, ov_f_ba), n_batch=1)["ov_logits"]

    # [KEEP_BOTH(a,b), A_WINS(a,b), B_WINS(a,b)] == [KEEP_BOTH(b,a), B_WINS(b,a), A_WINS(b,a)]
    assert float((o_ab[:, 0] - o_ba[:, 0]).abs().max()) < 1e-5
    assert float((o_ab[:, 1] - o_ba[:, 2]).abs().max()) < 1e-5
    assert float((o_ab[:, 2] - o_ba[:, 1]).abs().max()) < 1e-5


# ---------------------------------------------------------------------------
# 5. Real warm-start Stage-1 Step-0 bit-exact parity from E189 (openstroke67-poly)
# ---------------------------------------------------------------------------


def test_warmstart_from_e189_stage1_parity():
    ckpt = Path("runs/e189_os67_poly_hvac_v12/fold0/best_deploy.pt")
    if not ckpt.exists():
        pytest.skip("Local E189 best_deploy.pt not present")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("state_dict"))
    m67 = from_config(ck["config"], weights_follow=True).eval()
    load_weights(m67, sd)

    cfg68 = {**ck["config"], "arch": "openstroke68-poly", "poly_v68": True}
    m68 = from_config(cfg68, weights_follow=True).eval()
    load_weights(m68, sd, new_heads=True)

    page, _, _, _ = _synthetic_page_v68()
    w = window(page, 0, 64)
    b = collate([w], topo_mode="uni")
    # Strip poly68 for Stage-1 parity check (matching eval mode)
    b_s1 = {k: v for k, v in b.items() if not k.startswith("p68_")}
    with torch.no_grad():
        z67 = m67(b_s1)
        z68 = m68(b_s1)
    assert isinstance(z67, torch.Tensor) and isinstance(z68, torch.Tensor)
    max_dz = float((z68 - z67).abs().max().item())
    assert max_dz < 1e-5, f"Stage-1 Step-0 parity broken: max|dz| = {max_dz}"

    # Verify parameter counts
    p67 = sum(p.numel() for p in m67.parameters())
    p68 = sum(p.numel() for p in m68.parameters())
    p_new = sum(p.numel() for n, p in m68.named_parameters() if n.startswith(OS68_NEW_PARAM_PREFIXES))
    assert p68 == p67 + p_new
    assert 900_000 < p_new < 1_300_000


# ---------------------------------------------------------------------------
# 6. Augmentation + collate round-trip & 0.0 px RoI alignment
# ---------------------------------------------------------------------------


def test_data_augment_and_collate_roi_alignment():
    page, _, _, _ = _synthetic_page_v68()
    rng = np.random.default_rng(19)
    aug = Augment(
        fliplr=1.0,
        rot90=True,
        rot_free=0.5,
        scale=0.2,
        explode_aug=0.5,
        dash_aug=0.5,
        restyle=0.5,
        dup_aug=0.0,
    )
    w0 = window(page, 0, 64)
    assert w0.get("poly68") is not None
    w1 = augment(w0, aug, rng)
    p68 = w1.get("poly68")
    assert p68 is not None and len(p68["poly_geo"]) >= 3

    # Verify explode_polylines_window and dashize_window preserve valid bdry_pos references
    w_ex = explode_polylines_window(w0, np.random.default_rng(3))
    if len(w_ex["poly68"]["bdry_pos"]):
        pos_set = set(w_ex["pos"].tolist())
        assert all(int(p) in pos_set for p in w_ex["poly68"]["bdry_pos"].tolist())
    w_da = dashize_window(w0, np.random.default_rng(4))
    if len(w_da["poly68"]["bdry_pos"]):
        pos_set = set(w_da["pos"].tolist())
        assert all(int(p) in pos_set for p in w_da["poly68"]["bdry_pos"].tolist())

    # Collate subtracts exact window centre so p68_roi lies in the exact b["xy0"] metric frame!
    b = collate([w1], topo_mode="uni")
    assert "p68_roi" in b and b["p68_roi"].shape[1:] == (25, 2)
    xy0_min = b["xy0"][0, b["mask0"][0]].min(dim=0).values
    xy0_max = b["xy0"][0, b["mask0"][0]].max(dim=0).values
    roi_ctr = b["p68_roi"].mean(dim=1)  # (M, 2)
    # Polygon centers must lie inside the stroke bounding box in centered metric coords!
    assert bool(((roi_ctr >= xy0_min - 5.0) & (roi_ctr <= xy0_max + 5.0)).all())


# ---------------------------------------------------------------------------
# 7. 3 CPU training steps: finite loss & non-zero grads in Stage-1 + Stage-2
# ---------------------------------------------------------------------------


def test_three_cpu_train_steps_finite_loss_and_grads():
    torch.manual_seed(0)
    m = build(
        "openstroke68-poly",
        N_FEATURES,
        dims=(32, 48, 64, 96, 128),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        patch=32,
        obj_classes=8,
        obj_class_names=_OBJ8_NAMES,
        img_max_px=128,
    ).train()

    page, _, _, _ = _synthetic_page_v68()
    w = window(page, 0, 64)
    b = collate([w], topo_mode="uni")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    losses = []
    for _ in range(3):
        opt.zero_grad()
        z = m(b)
        l_s1 = torch.nn.functional.binary_cross_entropy_with_logits(z[b["mask0"]], b["label"][b["mask0"]].float())
        l_obj = object_centric_loss_v68(m.obj_refiner_v67, m.last_obj_v67, b)
        l_p68 = poly_brep_loss_v68(m.last_poly_v68, b)
        tot = l_s1 + 0.5 * l_obj + POLY_V68_LOSS_W * l_p68
        assert torch.isfinite(tot), f"Non-finite loss: {tot}"
        tot.backward()
        losses.append(float(tot.item()))
        # Both Stage-2 poly_head_v68 AND Stage-1 trunk must receive gradients
        g_p68 = [p.grad.abs().max().item() for n, p in m.named_parameters() if n.startswith("poly_head_v68.") and p.grad is not None]
        g_s1 = [p.grad.abs().max().item() for n, p in m.named_parameters() if not n.startswith("poly_head_v68.") and p.grad is not None]
        assert g_p68 and max(g_p68) > 0.0, "No gradients in poly_head_v68"
        assert g_s1 and max(g_s1) > 0.0, "No gradients in Stage-1 backbone"
        opt.step()

    assert all(math.isfinite(v) for v in losses)


# ---------------------------------------------------------------------------
# 8. End-to-end inference (OpenStroke.predict) + Results.to_dict + Dark Viewer pack
# ---------------------------------------------------------------------------


def test_end_to_end_infer_results_and_viewer_pack(tmp_path: Path):
    torch.manual_seed(7)
    m = build(
        "openstroke68-poly",
        N_FEATURES,
        dims=(32, 48, 64, 96, 128),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        patch=32,
        obj_classes=8,
        obj_class_names=_OBJ8_NAMES,
        img_max_px=128,
    ).eval()

    ckpt = tmp_path / "os68_tiny.pt"
    torch.save(
        {
            "arch": "openstroke68-poly",
            "config": m.config,
            "model": m.state_dict(),
            "threshold": 0.35,
            "epoch": 1,
            "val_f2": 0.90,
        },
        ckpt,
    )

    lines, segs, _, _, _ = _synthetic_shared_flange_scene()
    payload = {
        "shapes": [
            {"items": [("l", (x0, y0), (x1, y1))], "layer": "L0", "color": [0.0, 0.2, 0.8], "width": 0.6}
            for x0, y0, x1, y1 in lines
        ],
        "document_metadata": {"page_width": 600.0, "page_height": 400.0},
    }

    model = OpenStroke(ckpt, device="cpu")
    res = model.predict(payload, tta=1)[0]
    assert isinstance(res, Results)
    assert res.objects is not None and isinstance(res.objects, list)
    assert "poly_v68_raw" in res.extra

    # Verify Results.to_dict / from_dict round-trip preserves closed objects
    rd = res.to_dict(compact=True)
    assert "objects" in rd
    res2 = Results.from_dict(rd)
    assert res2.objects == res.objects

    # Verify Dark Viewer _pack_v68_objects works cleanly on raw output
    from app.hvac_app import _pack_v68_objects

    packed = _pack_v68_objects(res.extra["poly_v68_raw"], segs, None, fg_thr=0.05, with_suffix=True)
    assert packed["v68_poly"] is True
    assert packed["v68_names"] == _OBJ8_NAMES
    assert isinstance(packed["v68_objs"], list)


def test_open_corridor_and_edges_are_probs():
    """Wide un-flanged 2-wall duct (48 pt) closes via facing edges when edges_are_probs=True and rejects p=0.05 links."""
    lines = [
        (50.0, 100.0, 220.0, 100.0),  # 0: top wall of un-flanged wide Revit duct
        (50.0, 148.0, 220.0, 148.0),  # 1: bottom wall of un-flanged wide Revit duct (48 pt wide)
        (50.0, 260.0, 220.0, 260.0),  # 2: unrelated parallel wall with p_edge=0.05
    ]
    segs = _segs_from_lines(lines)
    prob = np.array([0.95, 0.95, 0.95], dtype=np.float32)
    edges = (np.array([[0, 1], [1, 2]], dtype=np.int64), np.array([0.92, 0.05], dtype=np.float32))
    polys, is_open = propose_closed_polygons(
        segs, prob, np.zeros(3, bool), thr=0.25, edges=edges, edges_are_probs=True, allow_open_corridors=True, use_f261=False
    )
    gt_duct = Polygon([(50, 100), (220, 100), (220, 148), (50, 148)])
    best_iou = max(
        (gt_duct.intersection(p).area / max(gt_duct.area + p.area - gt_duct.intersection(p).area, 1e-9) for p in polys),
        default=0.0,
    )
    assert best_iou >= 0.95, f"Expected un-flanged 2-wall duct IoU >= 0.95, got {best_iou:.3f}"
    # Must NOT have merged with stroke 2 (p_edge=0.05 -> logit -2.94 < 0): max polygon area must stay ~8160, not >20000!
    assert max(p.area for p in polys) < 12000.0
    assert bool(is_open.any()), "Wide un-flanged corridor should be closed by open-corridor branch"


def test_extract_feature_maps_and_val_eval_pipeline():
    """Directly exercises ImageBranchV66.extract_feature_maps (multi-window path) + run_poly_v68_page + epoch_objects."""
    from types import SimpleNamespace
    from openstroke.engine.trainer import Trainer, predict_page, run_poly_v68_page
    from openstroke.poly_brep import load_gt_polygons

    torch.manual_seed(9)
    m = build(
        "openstroke68-poly",
        N_FEATURES,
        dims=(32, 48, 64, 96, 128),
        enc_depths=(1, 1, 1, 1, 1),
        dec_depths=(1, 1, 1, 1),
        patch=32,
        obj_classes=8,
        obj_class_names=_OBJ8_NAMES,
        img_max_px=128,
    ).eval()

    page, segs, gt_polys, gt_cls = _synthetic_page_v68()
    # Convert gt_poly68 into the exact CSR dict format that load_page attaches on real datasets
    xy_l = [np.asarray(p.exterior.coords, dtype=np.float32)[:-1] for p in gt_polys]
    offs = np.array([0] + np.cumsum([len(a) for a in xy_l]).tolist(), dtype=np.int32)
    page.gt_poly68 = {
        "gt_poly_xy": np.concatenate(xy_l, axis=0),
        "gt_poly_off": offs,
        "gt_poly_cls": gt_cls.astype(np.int16),
        "gt_poly_any_red": np.zeros(len(gt_cls), dtype=np.uint8),
    }
    page._v68_segs_cache = (segs, np.zeros(len(page), dtype=bool), len(page))

    dev = torch.device("cpu")
    o_out, e_out, h_out = [], [], []
    sc = predict_page(m, page, 64, dev, 1, 1, None, obj_out=o_out, edge_out=e_out, h_out=h_out)
    assert len(h_out) == 1 and h_out[0]["h"].shape == (len(page), 32)

    # Force multi-window path (`maps = None`) so extract_feature_maps() MUST run!
    h_forced = {"h": h_out[0]["h"], "maps": None}
    res_p = run_poly_v68_page(m, page, sc, o_out[0], h_forced, e_out[0], dev)
    assert isinstance(res_p.get("objects"), list)

    # Exercise Trainer.epoch_objects + compute_object_fitness + object_report end-to-end
    tr = Trainer.__new__(Trainer)
    tr.cfg = SimpleNamespace(data="", select_by="object", window=64, val_batch=1)
    tr.say = lambda *a, **kw: None
    rec = {}
    tr.epoch_objects(
        [page], [sc], 0.30, [e_out[0]], None, rec,
        gmodel=m, device=dev, oscores_v67=[o_out[0]],
        obj_class_names=_OBJ8_NAMES, hscores_v68=[h_forced],
    )
    assert "obj_poly50_all" in rec and "obj_poly75_all" in rec
    rep = tr.object_report(
        [page], [sc], 0.30, [e_out[0]], None,
        oscores_v67=[o_out[0]], obj_class_names=_OBJ8_NAMES,
        hscores_v68=[h_forced], gmodel=m, device=dev,
    )
    assert "poly50" in rep and "poly75" in rep


def test_decode_filters_bg_strokes_and_exact_shared_seams():
    """Verify decode_v68_objects excludes background strokes (prob < 0.25) and _extract_v68_shared_seams has zero corner bleed."""
    import sys
    from pathlib import Path

    _, segs, prob, gt_polys, gt_cls = _synthetic_shared_flange_scene()
    polys, is_open = propose_closed_polygons(segs, prob, thr=0.25)
    graph = build_poly_brep_graph(polys, is_open, segs, np.zeros(len(prob), bool), center_xy=None, n_shapes=len(prob))
    targets = match_proposals_to_gt(polys, gt_polys, gt_cls, graph["ov_ij"])

    M = len(polys)
    K = len(_OBJ8_NAMES)
    cls_probs = np.zeros((M, K), dtype=np.float32)
    for i in range(M):
        c = int(targets["y_cls"][i])
        cls_probs[i, c] = 0.95
        cls_probs[i, 0 if c > 0 else 1] = 0.05
    iou_pred = targets["y_iou"].astype(np.float32)
    ov_probs = np.zeros((len(graph["ov_ij"]), 3), dtype=np.float32)
    if len(ov_probs):
        ov_probs[:, 0] = 0.90

    # Inject a synthetic background stroke (id = len(prob)) touching polygon 0 in bdry_p/bdry_s with prob = 0.0
    bg_sid = len(prob)
    prob_ext = np.append(prob, np.float32(0.0))
    bp = np.append(graph["bdry_p"], np.int32(0))
    bs = np.append(graph["bdry_s"], np.int32(bg_sid))
    bw = np.append(graph["bdry_w"], np.float32(0.5))

    objs = decode_v68_objects(
        polys, cls_probs, iou_pred, graph["ov_ij"], ov_probs, _OBJ8_NAMES,
        bdry_p=bp, bdry_s=bs, bdry_w=bw, prob=prob_ext, fg_thr=0.45, is_open=is_open,
    )
    assert len(objs) == 3
    for o in objs:
        assert bg_sid not in o["strokes"], "Background stroke (prob=0) must be filtered out of decoded object strokes"
        assert all(prob_ext[s] >= 0.25 for s in o["strokes"])

    # Verify _extract_v68_shared_seams finds exact shared flange seams between touching objects with zero corner stubs
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import hvac_app as ha

    per_seams, all_seams = ha._extract_v68_shared_seams(objs)
    assert len(all_seams) == 1, f"Expected exact 1 shared flange seam, got {all_seams}"
    s0 = all_seams[0]
    pts = sorted([(s0[0], s0[1]), (s0[2], s0[3])])
    assert pts == [(40.0, 100.0), (64.0, 100.0)], f"Unexpected seam endpoints: {s0}"
    seam_counts = sorted(len(ps) for ps in per_seams)
    assert seam_counts == [0, 1, 1], f"Expected [0, 1, 1] per-object shared seams, got {seam_counts}"
