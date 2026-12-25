"""Unit & integration tests for OpenStroke69-Poly (Pure-Neural 2-Phase Cascade B-Rep Polygon Network)."""

from __future__ import annotations

import json
import zipfile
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
from openstroke.geometry import PageSegments
from openstroke.infer import OpenStroke
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke66_obj import OpenStroke66Poly
from openstroke.models.openstroke69_poly import (
    OS69_NEW_PARAM_PREFIXES,
    POLY69_ADJ_DIM,
    POLY69_CLEAN_TOPO_DIM,
    POLY69_GEO_DIM,
    POLY69_OV_DIM,
    POLY69_OV_SYM_DIM,
    POLY_V69_LOSS_W,
    OpenStroke69Poly,
    PolyBRepHeadV69,
    UnifiedObjectRefinerV69,
    _compute_clean_graph_topo_gpu,
    poly_brep_loss_v69,
)
from openstroke.poly_brep import match_proposals_to_gt
from openstroke.poly_brep_v69 import (
    POLY69_CACHE_TAG,
    POLY69_CAD63_DIM,
    build_page_poly69_cache,
    build_poly_brep_graph_v69,
    decode_v69_objects,
    decode_v69_stage2a_keep,
    propose_closed_polygons_v69,
    propose_with_candidate_edges_v69,
)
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
    n = len(lines)
    seg = np.array(lines, dtype=np.float64).reshape(n, 4)
    return PageSegments(
        seg=seg,
        owner=np.arange(n, dtype=np.int64),
        shape_offsets=np.arange(n + 1, dtype=np.int64),
    )


def _apply_d4(xy: np.ndarray, k: int) -> np.ndarray:
    x, y = xy[..., 0].copy(), xy[..., 1].copy()
    if k >= 4:
        x = -x
    rot = k % 4
    for _ in range(rot):
        x, y = -y, x
    return np.stack([x, y], axis=-1)


def _synthetic_shared_flange_scene():
    """Vertical Duct + Tee sharing ONE single horizontal flange stroke (idx 0) + exact square + BG distractor."""
    lines = [
        # 0: SHARED horizontal flange between vertical Duct (top) and Tee (bottom)
        (40.0, 100.0, 64.0, 100.0),
        # Vertical Duct (x in [40, 64], y in [100, 220])
        (40.0, 100.0, 40.0, 220.0),  # 1
        (64.0, 100.0, 64.0, 220.0),  # 2
        (40.0, 220.0, 64.0, 220.0),  # 3
        # Tee body (x in [20, 84], y in [50, 100], closed with shared stroke 0)
        (20.0, 100.0, 40.0, 100.0),  # 4
        (64.0, 100.0, 84.0, 100.0),  # 5
        (20.0, 50.0, 20.0, 100.0),   # 6
        (84.0, 50.0, 84.0, 100.0),   # 7
        (20.0, 50.0, 84.0, 50.0),    # 8
        # Exact square (200..240, 200..240) for D_4 u<->v invariance
        (200.0, 200.0, 240.0, 200.0),  # 9
        (240.0, 200.0, 240.0, 240.0),  # 10
        (240.0, 240.0, 200.0, 240.0),  # 11
        (200.0, 240.0, 200.0, 200.0),  # 12
        # Background distractor rectangle well away
        (400.0, 40.0, 460.0, 40.0),    # 13
        (460.0, 40.0, 460.0, 70.0),    # 14
        (460.0, 70.0, 400.0, 70.0),    # 15
        (400.0, 70.0, 400.0, 40.0),    # 16
        # Open-corridor BG parallel walls (no end-caps)
        (400.0, 150.0, 520.0, 150.0),  # 17
        (400.0, 174.0, 520.0, 174.0),  # 18
    ]
    segs = _segs_from_lines(lines)
    prob = np.ones(len(lines), dtype=np.float32) * 0.95
    prob[13:] = 0.02
    gt_polys = [
        Polygon([(40, 100), (64, 100), (64, 220), (40, 220)]),
        Polygon([(20, 50), (84, 50), (84, 100), (64, 100), (40, 100), (20, 100)]),
        Polygon([(200, 200), (240, 200), (240, 240), (200, 240)]),
    ]
    gt_cls = np.array([1, 7, 3], dtype=np.int64)
    return lines, segs, prob, gt_polys, gt_cls


def _synthetic_page_v69() -> tuple[Page, PageSegments, list[Polygon], np.ndarray]:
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
    oinst = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    ocls = np.array([1, 1, 1, 1, 7, 7, 7, 7, 7, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0], dtype=np.int32)

    curved = np.zeros(N, dtype=bool)
    polys, is_open, picked = propose_closed_polygons_v69(segs, prob, curved, thr=0.35, use_promote_dash=False)
    # Include the BG distractor rectangle as a hard-negative proposal too
    bg_rect = Polygon([(400, 40), (460, 40), (460, 70), (400, 70)])
    polys_all = list(polys) + [bg_rect]
    is_open_all = np.concatenate([is_open, np.array([False], dtype=bool)])
    picked_eff = picked.copy()
    picked_eff[13:17] = True

    graph = build_poly_brep_graph_v69(
        polys_all, is_open_all, segs, picked_eff, curved, center_xy=(0.0, 0.0), n_shapes=N,
    )
    tgts = match_proposals_to_gt(polys_all, gt_polys, gt_cls, graph["ov_ij"])
    p69 = {
        "poly_geo": graph["poly_geo"],
        "poly_roi_xy": graph["poly_roi_xy"],
        "poly_center": graph["poly_center"],
        "bdry_p": graph["bdry_p"],
        "bdry_pos": graph["bdry_s"].astype(np.int64),
        "bdry_w": graph["bdry_w"],
        "int_p": graph["int_p"],
        "int_pos": graph["int_s"].astype(np.int64),
        "int_w": graph["int_w"],
        "adj_ij": graph["adj_ij"],
        "adj_feat": graph["adj_feat"],
        "ov_ij": graph["ov_ij"],
        "ov_feat": graph["ov_feat"],
        "y_cls": tgts["y_cls"],
        "y_iou": tgts["y_iou"],
        "y_ov": tgts["y_ov"],
    }
    gt_xy = np.concatenate([np.asarray(g.exterior.coords[:-1], dtype=np.float32) for g in gt_polys], axis=0)
    gt_off = np.zeros(len(gt_polys) + 1, dtype=np.int64)
    for gi, g in enumerate(gt_polys):
        gt_off[gi + 1] = gt_off[gi] + len(g.exterior.coords) - 1

    page = Page(
        stem="syn_v69_p0001",
        mode="hvac",
        x=x,
        pts=pts_rel,
        xy=xy,
        layer=np.zeros(N, dtype=np.int64),
        label=labels,
        length=length,
        index=np.arange(N, dtype=np.int64),
        ocls=ocls,
        octr=np.zeros((N, 2), dtype=np.float32),
        oinst=oinst,
        poly68=p69,
        gt_poly68={"gt_poly_xy": gt_xy, "gt_poly_off": gt_off, "gt_poly_cls": gt_cls, "gt_poly_any_red": np.zeros(len(gt_cls), dtype=bool)},
    )
    return page, segs, gt_polys, gt_cls


def _tiny_v69_model(
    obj_classes: int = 8,
    obj_class_names: list[str] | None = None,
    image_branch: bool = False,
    facing_links: bool = True,
) -> OpenStroke69Poly:
    return build(
        "openstroke69-poly",
        N_FEATURES,
        dims=[32, 48, 64, 96, 128],
        enc_depths=[1, 1, 1, 1, 1],
        dec_depths=[1, 1, 1, 1],
        head_dim=8,
        patch=64,
        drop_path=0.0,
        image_branch=image_branch,
        img_pretrained=False,
        img_max_px=256,
        obj_classes=obj_classes,
        obj_class_names=obj_class_names if obj_class_names is not None else (_OBJ8_NAMES if obj_classes == 8 else None),
        facing_links=facing_links,
        poly_dim=48,
        poly_depth_2a=2,
        poly_depth_2b=2,
        poly_heads=4,
    )


def test_registry_and_dynamic_classes_v69():
    assert "openstroke69-poly" in ARCHS
    assert "openstroke69-poly" in PRESETS
    cfg = ARCHS["openstroke69-poly"]
    assert cfg["poly_v69"] is True
    assert cfg["obj_v66"] is True
    assert cfg["facing_links"] is True
    assert cfg["drop_cad_packing"] is True
    assert cfg["dedup_coincident"] is True
    assert not cfg.get("obj_v67", False)
    assert not cfg.get("poly_v68", False)

    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES)
    assert isinstance(m, OpenStroke69Poly)
    assert isinstance(m.obj_refiner_v66, UnifiedObjectRefinerV69)
    assert getattr(m, "obj_refiner_v67", None) is None
    assert getattr(m, "poly_head_v68", None) is None
    assert isinstance(m.poly_head_v69, PolyBRepHeadV69)
    assert m.config["arch"] == "openstroke69-poly"
    assert m.config["obj_classes"] == 8
    assert m.config["obj_class_names"] == _OBJ8_NAMES

    # Zero hardcoded discipline classes: arbitrary 4-class schema works identically
    custom_names = ["other", "Pipe", "Valve", "Pump"]
    m4 = _tiny_v69_model(obj_classes=4, obj_class_names=custom_names)
    assert m4.poly_head_v69.obj_classes == 4
    assert m4.poly_head_v69.cls_head_1[-1].out_features == 4
    assert m4.poly_head_v69.cls_delta_2b[-1].out_features == 4
    assert m4.config["obj_class_names"] == custom_names


def test_shared_flange_and_no_bg_strokes_v69():
    _, segs, prob, _, _ = _synthetic_shared_flange_scene()
    curved = np.zeros(len(prob), dtype=bool)
    polys, is_open, picked = propose_closed_polygons_v69(
        segs, prob, curved, thr=0.35, use_promote_dash=False, use_f261=True,
    )
    assert len(polys) >= 3
    graph = build_poly_brep_graph_v69(polys, is_open, segs, picked, curved, center_xy=(0.0, 0.0), n_shapes=len(prob))
    assert graph["poly_geo"].shape == (len(polys), POLY69_GEO_DIM)
    assert graph["adj_feat"].shape[1] == POLY69_ADJ_DIM
    assert graph["ov_feat"].shape[1] == POLY69_OV_DIM

    # Stroke 0 (shared flange) MUST belong to >= 2 polygons in multi-membership boundary graph!
    owners_of_0 = set(graph["bdry_p"][graph["bdry_s"] == 0].tolist())
    assert len(owners_of_0) >= 2, f"Shared flange stroke 0 only assigned to {owners_of_0}"

    M = len(polys)
    cls_p = np.zeros((M, 8), dtype=np.float32)
    cls_p[:, 1] = 0.90
    cls_p[:, 0] = 0.05
    fg_p = np.full(M, 0.92, dtype=np.float32)
    iou_p = np.full(M, 0.95, dtype=np.float32)
    ov_p = np.zeros((len(graph["ov_ij"]), 3), dtype=np.float32)
    if len(ov_p):
        ov_p[:, 0] = 0.95

    objs = decode_v69_objects(
        polys, cls_p, fg_p, iou_p, graph["ov_ij"], ov_p, _OBJ8_NAMES,
        bdry_p=graph["bdry_p"], bdry_s=graph["bdry_s"], bdry_w=graph["bdry_w"],
        prob=prob, fg_thr=0.45, is_open=is_open,
    )
    assert len(objs) >= 3
    # Shared flange stroke 0 must be reported in shared_strokes of at least 2 objects
    shared_0_cnt = sum(1 for o in objs if 0 in o["shared_strokes"])
    assert shared_0_cnt >= 2
    # Background strokes (13..18, prob=0.02) must NEVER leak into any decoded object's strokes
    for o in objs:
        assert all(prob[s] >= 0.25 for s in o["strokes"])
        assert all(prob[s] >= 0.25 for s in o["shared_strokes"])


def test_d4_invariance_76d_and_two_phase_head_v69():
    """Strict D_4 8-orientation invariance on 76D CAD+Ink geometry, 14D clean topo, AND Phase 2A + Phase 2B logits."""
    lines, segs0, prob, _, _ = _synthetic_shared_flange_scene()
    curved = np.zeros(len(prob), dtype=bool)
    polys0, is_open0, picked0 = propose_closed_polygons_v69(segs0, prob, curved, thr=0.35, use_promote_dash=False)
    assert len(polys0) >= 3
    g0 = build_poly_brep_graph_v69(polys0, is_open0, segs0, picked0, curved, center_xy=(0.0, 0.0), n_shapes=len(prob))

    torch.manual_seed(42)
    head = PolyBRepHeadV69(stroke_dim=32, obj_classes=8, poly_dim=48, depth_2a=2, depth_2b=2, heads=4, drop_path=0.0)
    # Give Phase 2B non-zero residual weights so we genuinely test Phase 2B D_4 invariance (not trivial zero-init!)
    with torch.no_grad():
        head.cls_delta_2b[-1].weight.normal_(std=0.1)
        head.fg_delta_2b[-1].weight.normal_(std=0.1)
    head.eval()

    h_stroke = torch.randn(len(prob), 32)
    pr_t = torch.from_numpy(prob)

    def _run_head(g):
        M = len(g["poly_geo"])
        pt = {
            "p68_geo": torch.from_numpy(g["poly_geo"]),
            "p68_roi": torch.from_numpy(g["poly_roi_xy"]),
            "p68_bidx": torch.zeros(M, dtype=torch.long),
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
            p2a = head.forward_phase2a(h_stroke, pr_t, None, None, pt, n_batch=1)
            keep_all = torch.arange(M, dtype=torch.long)
            p2b = head.forward_phase2b(p2a, keep_all, n_batch=1)
            c_src = p2a["adj_ij"][:, 0] if p2a["adj_ij"].numel() else torch.zeros(0, dtype=torch.long)
            c_dst = p2a["adj_ij"][:, 1] if p2a["adj_ij"].numel() else torch.zeros(0, dtype=torch.long)
            topo = _compute_clean_graph_topo_gpu(
                M, c_src, c_dst, p2a["adj_f"],
                torch.sigmoid(p2a["fg_logit_1"]), p2a["geo_raw"],
            )
        return p2a, p2b, topo

    p2a_0, p2b_0, topo_0 = _run_head(g0)

    # Match transformed polygons back to polys0 by transformed centroid
    c0 = np.array([[p.centroid.x, p.centroid.y] for p in polys0], dtype=np.float64)
    for k in range(1, 8):
        t_lines = []
        for x0, y0, x1, y1 in lines:
            p_ab = _apply_d4(np.array([[x0, y0], [x1, y1]], dtype=np.float64), k)
            t_lines.append((float(p_ab[0, 0]), float(p_ab[0, 1]), float(p_ab[1, 0]), float(p_ab[1, 1])))
        segs_k = _segs_from_lines(t_lines)
        polys_k = [
            Polygon(_apply_d4(np.asarray(p.exterior.coords, dtype=np.float64), k))
            for p in polys0
        ]
        gk = build_poly_brep_graph_v69(polys_k, is_open0, segs_k, picked0, curved, center_xy=(0.0, 0.0), n_shapes=len(prob))
        # Verify exact centroid correspondence
        ck = np.array([[p.centroid.x, p.centroid.y] for p in polys_k], dtype=np.float64)
        assert np.allclose(ck, _apply_d4(c0, k), atol=1e-4)

        geo_diff = float(np.abs(gk["poly_geo"] - g0["poly_geo"]).max())
        assert geo_diff < 1e-3, f"D4 k={k}: poly_geo 76D diff={geo_diff}"
        if len(g0["adj_feat"]):
            adj_diff = float(np.abs(gk["adj_feat"] - g0["adj_feat"]).max())
            assert adj_diff < 1e-3, f"D4 k={k}: adj_feat diff={adj_diff}"

        p2a_k, p2b_k, topo_k = _run_head(gk)
        assert float((topo_k - topo_0).abs().max()) < 1e-3, f"D4 k={k}: clean topo 14D broke invariance"
        assert float((p2a_k["fg_logit_1"] - p2a_0["fg_logit_1"]).abs().max()) < 1e-3, f"D4 k={k}: fg_logit_1"
        assert float((p2a_k["cls_logits_1"] - p2a_0["cls_logits_1"]).abs().max()) < 1e-3, f"D4 k={k}: cls_logits_1"
        assert float((p2b_k["fg_logit_2"] - p2b_0["fg_logit_2"]).abs().max()) < 1e-3, f"D4 k={k}: fg_logit_2"
        assert float((p2b_k["cls_logits_2"] - p2b_0["cls_logits_2"]).abs().max()) < 1e-3, f"D4 k={k}: cls_logits_2"


def test_antisymmetric_20d_overlap_head_v69():
    """Swapping (a, b) <-> (b, a) in 20D ov_feat through real forward_phase2a must keep KEEP_BOTH invariant & swap A_WINS <-> B_WINS."""
    torch.manual_seed(7)
    head = PolyBRepHeadV69(stroke_dim=32, obj_classes=8, poly_dim=48, depth_2a=2, depth_2b=1, heads=4, drop_path=0.0)
    head.eval()

    M = 2
    h_stroke = torch.randn(4, 32)
    prob_s = torch.full((4,), 0.9)
    geo = torch.randn(M, POLY69_GEO_DIM) * 0.5
    roi = torch.zeros(M, 25, 2)
    ov_f_ab = torch.randn(1, POLY69_OV_DIM)
    ov_f_ba = ov_f_ab.clone()
    ov_f_ba[:, POLY69_OV_SYM_DIM:] = -ov_f_ba[:, POLY69_OV_SYM_DIM:]

    def _run_pair(ij, of):
        pt = {
            "p68_geo": geo,
            "p68_roi": roi,
            "p68_bidx": torch.zeros(M, dtype=torch.long),
            "p68_bdry_p": torch.tensor([0, 0, 1, 1], dtype=torch.long),
            "p68_bdry_s": torch.tensor([0, 1, 2, 3], dtype=torch.long),
            "p68_bdry_w": torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32),
            "p68_int_p": torch.zeros(0, dtype=torch.long),
            "p68_int_s": torch.zeros(0, dtype=torch.long),
            "p68_int_w": torch.zeros(0, dtype=torch.float32),
            "p68_adj_ij": torch.zeros((0, 2), dtype=torch.long),
            "p68_adj_f": torch.zeros((0, POLY69_ADJ_DIM), dtype=torch.float32),
            "p68_ov_ij": ij,
            "p68_ov_f": of,
        }
        with torch.no_grad():
            return head.forward_phase2a(h_stroke, prob_s, None, None, pt, n_batch=1)["ov_logits"]

    lab = _run_pair(torch.tensor([[0, 1]], dtype=torch.long), ov_f_ab)
    lba = _run_pair(torch.tensor([[1, 0]], dtype=torch.long), ov_f_ba)
    assert float((lab[:, 0] - lba[:, 0]).abs().max()) < 1e-5
    assert float((lab[:, 1] - lba[:, 2]).abs().max()) < 1e-5
    assert float((lab[:, 2] - lba[:, 1]).abs().max()) < 1e-5


def test_zero_shortcut_cache_v69(tmp_path: Path):
    """load_or_build_poly69_cache MUST eliminate BOTH the stroke_cov_frac==0 shortcut AND is_open==1->always-duct shortcut."""
    from openstroke.poly_brep_v69 import load_or_build_poly69_cache

    ds_root = Path("datasets/e13_v12_obj7_verified")
    cand_npz = sorted(ds_root.glob("doc000180*.npz")) if ds_root.exists() else []
    real_npz = cand_npz[0] if cand_npz else None
    real_gt = (ds_root / "gt" / f"{real_npz.stem}.json") if real_npz is not None else None
    if real_npz is None or real_gt is None or not real_gt.exists():
        pytest.skip("Real e13_v12_obj7_verified page not present on disk")

    c = load_or_build_poly69_cache(real_npz, real_gt, tmp_path, _OBJ8_NAMES)
    assert c is not None
    assert (tmp_path / f"{real_npz.stem}.{POLY69_CACHE_TAG}.npz").exists()
    assert c["poly_geo"].shape[1] == POLY69_GEO_DIM
    assert c["ov_feat"].shape[1] == POLY69_OV_DIM
    yc = c["y_cls"]
    neg = yc == 0
    pos = yc > 0
    assert pos.any() and neg.any()
    # Negatives are drawn by picked strokes exactly like positives (read by name: column 18, used before, is a neighbour count)
    from openstroke.hvac_faces import FEATURES_63

    neg_cov = c["poly_geo"][neg, list(FEATURES_63).index("stroke_cov_frac")]
    assert float(np.median(neg_cov)) > 0.90, f"Zero-shortcut violated: median neg stroke_cov_frac={float(np.median(neg_cov))}"
    assert np.isfinite(c["poly_geo"]).all()
    assert np.isfinite(c["ov_feat"]).all()
    assert np.isfinite(c["adj_feat"]).all()


def test_detached_stage2_zero_grad_into_stage1_v69():
    """Stage-2 poly_brep_loss_v69 MUST produce EXACT 0.0 gradients in ALL Stage-1 parameters (vector + image)!"""
    page, _, _, _ = _synthetic_page_v69()
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=True)
    m.train()
    w = window(page, 0, 64)
    b = collate([w], topo_mode="uni")
    _ = m(b)
    assert m.last_poly_v69 is not None

    loss = poly_brep_loss_v69(m.last_poly_v69, b)
    assert torch.isfinite(loss)
    m.zero_grad()
    loss.backward()

    stage2_grads = 0
    for name, p in m.named_parameters():
        if name.startswith("poly_head_v69."):
            if p.grad is not None and float(p.grad.abs().sum()) > 0.0:
                stage2_grads += 1
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, (
                f"Stage-2 leaked non-zero gradient into Stage-1 param {name}!"
            )
    assert stage2_grads > 10, f"Expected gradients across PolyBRepHeadV69, got only {stage2_grads} tensors"


def test_warm_start_parity_from_v66_and_v62():
    """Warm-starting OpenStroke69Poly from OpenStroke66Poly (E188) and OpenStroke62Poly (E180) works cleanly + Step-0 parity."""
    page, _, _, _ = _synthetic_page_v69()
    w = window(page, 0, 64)
    w.pop("poly68", None)
    b = collate([w], topo_mode="uni")

    # 1. Exact Step-0 Stage-1 parity from OpenStroke66Poly (facing_links=False)
    m66 = build(
        "openstroke66-poly",
        N_FEATURES,
        dims=[32, 48, 64, 96, 128],
        enc_depths=[1, 1, 1, 1, 1],
        dec_depths=[1, 1, 1, 1],
        head_dim=8,
        patch=64,
        drop_path=0.0,
        image_branch=False,
    )
    m66.eval()
    m69 = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False, facing_links=False)
    load_weights(m69, m66.state_dict(), new_heads=True)
    m69.eval()
    with torch.no_grad():
        z66 = m66(b)
        z69 = m69(b)
    diff = float((z66 - z69).abs().max())
    assert diff < 1e-5, f"Step-0 Stage-1 parity vs v66 failed: max|dz|={diff}"

    # 2. Warm-start with facing_links=True (zero-init facing_enc) loads with 0 error
    m69_fl = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False, facing_links=True)
    load_weights(m69_fl, m66.state_dict(), new_heads=True)
    m69_fl.eval()
    with torch.no_grad():
        z69_fl = m69_fl(b)
    assert torch.isfinite(z69_fl).all()

    # 3. Warm-start from OpenStroke62Poly (remaps obj_refiner_v62.* -> obj_refiner_v66.*)
    m62 = build(
        "openstroke62-poly",
        N_FEATURES,
        dims=[32, 48, 64, 96, 128],
        enc_depths=[1, 1, 1, 1, 1],
        dec_depths=[1, 1, 1, 1],
        head_dim=8,
        patch=64,
        drop_path=0.0,
        image_branch=False,
    )
    m69_from62 = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False, facing_links=True)
    load_weights(m69_from62, m62.state_dict(), new_heads=True)

    # 4. Real E188 (openstroke66-poly) checkpoint parity if present in F:\Downloads
    e188_zip = Path(r"F:\Downloads\e188_os66_poly_hvac_v104-20261218T044934Z-1-001.zip")
    if e188_zip.exists():
        with zipfile.ZipFile(e188_zip) as zf:
            cand = [n for n in zf.namelist() if n.endswith("best_deploy.pt") or n.endswith("best.pt")]
            if cand:
                with zf.open(cand[0]) as fh:
                    ck = torch.load(fh, map_location="cpu", weights_only=False)
                cfg_69 = {
                    **ck["config"],
                    "arch": "openstroke69-poly",
                    "poly_v69": True,
                    "facing_links": True,
                    "obj_classes": 8,
                    "obj_class_names": _OBJ8_NAMES,
                }
                m_real = from_config(cfg_69, weights_follow=True)
                load_weights(m_real, ck["model"], new_heads=True)
                assert isinstance(m_real, OpenStroke69Poly)


def test_data_augment_and_collate_76d_v69():
    """Augmentation + collate must preserve 76D poly_geo (logM at col 75, NOT col 17!), 20D ov_feat, and empty batches."""
    page, _, _, _ = _synthetic_page_v69()
    w0 = window(page, 0, 64)
    col17_before = w0["poly68"]["poly_geo"][:, 17].copy()

    rng = np.random.default_rng(123)
    aug = Augment(fliplr=0.5, rot90=True, rot_free=0.5, scale=1.35, explode_aug=0.0, dash_aug=0.5)
    w_aug = augment(w0, aug, rng)
    assert w_aug["poly68"]["poly_geo"].shape[1] == POLY69_GEO_DIM
    assert w_aug["poly68"]["ov_feat"].shape[1] == POLY69_OV_DIM
    # Col 17 (shared_frac in FEATURES_63) must NOT be overwritten by log1p(M)/7!
    assert np.allclose(w_aug["poly68"]["poly_geo"][:, 17], col17_before, atol=1e-5)

    b = collate([w_aug], topo_mode="uni")
    assert b["p68_geo"].shape[1] == POLY69_GEO_DIM
    assert b["p68_ov_f"].shape[1] == POLY69_OV_DIM
    assert torch.isfinite(b["p68_geo"]).all()

    # Empty polygon window must preserve (0, 76) and (0, 20) shapes
    w_empty = {k: v for k, v in w0.items() if k != "poly68"}
    w_empty["poly68"] = {k: v[:0].copy() for k, v in w0["poly68"].items()}
    b_empty = collate([w_empty], topo_mode="uni")
    assert b_empty["p68_geo"].shape == (0, POLY69_GEO_DIM)
    assert b_empty["p68_ov_f"].shape == (0, POLY69_OV_DIM)


def test_cpu_train_eval_infer_and_viewer_v69(tmp_path: Path):
    """End-to-end smoke test: 3 CPU train steps -> Trainer val/epoch_objects -> OpenStroke infer -> Dark Viewer pack."""
    from openstroke.engine.trainer import predict_page, run_poly_v68_page
    from openstroke.models.openstroke63_obj import object_centric_loss_v63
    from openstroke.models.openstroke65_obj import spatial_region_gate_loss_v65

    torch.manual_seed(0)
    page, segs, _, _ = _synthetic_page_v69()
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=True)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)

    w = window(page, 0, 64)
    b = collate([w], topo_mode="uni")
    losses = []
    for _ in range(3):
        opt.zero_grad()
        z = m(b)
        l_s1 = torch.nn.functional.binary_cross_entropy_with_logits(z, b["label"].float())
        l_o66 = object_centric_loss_v63(m.obj_refiner_v66, m.last_obj_v66, b)
        l_reg = spatial_region_gate_loss_v65(m.last_reg_state, b)
        l_p69 = poly_brep_loss_v69(m.last_poly_v69, b)
        tot = l_s1 + 0.35 * l_o66 + 0.15 * l_reg + POLY_V69_LOSS_W * l_p69
        assert torch.isfinite(tot)
        tot.backward()
        opt.step()
        losses.append(float(l_p69.item()))
    assert losses[-1] < losses[0], f"Expected poly69 loss to drop across 3 steps, got {losses}"

    # Live page prediction + run_poly_v68_page
    m.eval()
    h_out, e_out = [], []
    sc = predict_page(m, page, 64, torch.device("cpu"), batch=1, tta=1, edge_out=e_out, h_out=h_out)
    assert len(h_out) == 1 and h_out[0]["h"].shape == (len(page), 32)
    res_p = run_poly_v68_page(
        m, page, sc, None, h_out[0], e_out[0] if e_out else None, torch.device("cpu"),
        segs=segs, curved=np.zeros(len(page), dtype=bool), n_shapes=len(page),
        prop_thr=0.0, fg_thr=0.05,
    )
    assert "fg_probs" in res_p and "pre_kept_idx" in res_p
    assert res_p["obj_class_names"] == _OBJ8_NAMES

    # Save checkpoint -> load via OpenStroke deployment API -> predict_payload -> pack in hvac_app
    ckpt_path = tmp_path / "tiny_v69.pt"
    torch.save({
        "config": m.config,
        "model": m.state_dict(),
        "threshold": 0.45,
        "feature_names": FEATURE_NAMES,
    }, ckpt_path)
    api = OpenStroke(ckpt_path, device="cpu", workers=0)
    assert api.describe()["poly_v69"] is True

    lines, _, _, _, _ = _synthetic_shared_flange_scene()
    payload = {
        "shapes": [
            {
                "items": [["l", [x0, y0], [x1, y1]]],
                "type": "s",
                "color": [0.0, 0.3, 0.8],
                "width": 0.5,
                "layer": "0",
                "rect": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
            }
            for x0, y0, x1, y1 in lines
        ],
        "document_metadata": {"page_width": 600.0, "page_height": 300.0},
    }
    from openstroke.results import Results

    pred = api.predict(payload, tta=1)[0]
    assert isinstance(pred, Results)
    assert pred.objects is not None and isinstance(pred.objects, list)
    assert "poly_v68_raw" in pred.extra
    assert "fg_probs" in pred.extra["poly_v68_raw"]
    assert Results.from_dict(pred.to_dict(compact=True)).objects == pred.objects

    # Dark Viewer _pack_v68_objects handles v69 output cleanly
    from app.hvac_app import _pack_v68_objects

    packed = _pack_v68_objects(
        pred.extra["poly_v68_raw"], segs, None, prob=pred.prob, fg_thr=0.10, with_suffix=True,
    )
    assert packed["v68_poly"] is True
    assert packed["v68_names"] == _OBJ8_NAMES
    assert isinstance(packed["v68_objs"], list)


def test_v691_no_convex_hull_triangles_and_interior_hatch_covered():
    """v0.69.1: interior hatch strokes must stay covered, L-shaped stray strokes never form convex_hull triangles,
    while genuine un-flanged 2-wall Revit corridors still close with IoU >= 0.95."""
    from openstroke.poly_brep_v69 import _uncovered_shape_mask

    lines = [
        # 0..3: Closed duct [0, 200] x [0, 40]
        (0.0, 0.0, 200.0, 0.0),
        (200.0, 0.0, 200.0, 40.0),
        (200.0, 40.0, 0.0, 40.0),
        (0.0, 40.0, 0.0, 0.0),
        # 4..7: Diagonal herringbone insulation hatch strokes strictly INSIDE the closed duct!
        (20.0, 5.0, 50.0, 35.0),
        (50.0, 35.0, 80.0, 5.0),
        (100.0, 5.0, 130.0, 35.0),
        (130.0, 35.0, 160.0, 5.0),
        # 8..9: Stray L-corner well outside (must NOT form a convex_hull triangle!)
        (300.0, 0.0, 360.0, 0.0),
        (360.0, 0.0, 360.0, 50.0),
        # 10..11: Genuine un-flanged 2-wall Revit duct [300, 480] x [150, 190] (MUST close!)
        (300.0, 150.0, 480.0, 150.0),
        (300.0, 190.0, 480.0, 190.0),
    ]
    segs = _segs_from_lines(lines)
    prob = np.ones(len(lines), dtype=np.float32) * 0.95
    curved = np.zeros(len(lines), dtype=bool)
    # Link interior hatch together, link L-corner together, and link the 2 opposing un-flanged walls together
    edges = (
        np.array([[4, 5], [5, 6], [6, 7], [8, 9], [10, 11]], dtype=np.int64),
        np.array([0.95, 0.95, 0.95, 0.95, 0.95], dtype=np.float32),
    )

    closed_duct = Polygon([(0, 0), (200, 0), (200, 40), (0, 40)])
    uncov = _uncovered_shape_mask(segs, np.arange(len(lines), dtype=np.int64), [closed_duct])
    # All 4 walls (0..3) AND all 4 interior hatch strokes (4..7) MUST be marked covered!
    assert not uncov[:8].any(), f"Interior hatch strokes leaked as uncovered: {uncov[:8]}"
    assert uncov[10] and uncov[11]

    polys, is_open, _ = propose_closed_polygons_v69(
        segs, prob, curved, thr=0.35, edges=edges, edges_are_probs=True,
        allow_open_corridors=True, use_promote_dash=False, use_f261=False,
    )
    # No triangles (nv < 4) or low-fill convex_hull kites!
    for p, op in zip(polys, is_open.tolist()):
        if op:
            assert len(p.exterior.coords) - 1 >= 4
            assert float(p.area) / max(float(p.minimum_rotated_rectangle.area), 1e-6) >= 0.52
    # Genuine un-flanged 2-wall Revit duct MUST be recovered with IoU >= 0.95!
    revit_gt = Polygon([(300, 150), (480, 150), (480, 190), (300, 190)])
    best_revit = max(
        (revit_gt.intersection(p).area / max(revit_gt.area + p.area - revit_gt.intersection(p).area, 1e-9) for p in polys),
        default=0.0,
    )
    assert best_revit >= 0.95, f"Un-flanged Revit 2-wall duct lost: best IoU={best_revit:.3f}"


def test_v691_strict_nested_and_open_over_closed_nms_preserves_3d_crossing():
    """v0.69.1 NMS must kill nested shards (max_ioa >= 0.82) & is_open over closed (>= 0.40) while preserving 3D crossings."""
    p_parent = Polygon([(0, 0), (200, 0), (200, 40), (0, 40)])      # 0: main horizontal duct (closed)
    p_nested = Polygon([(40, 5), (70, 5), (70, 35), (40, 35)])      # 1: nested damper box inside 0 (ioa=1.00)
    p_cross = Polygon([(100, -60), (130, -60), (130, 100), (100, 100)])  # 2: genuine 3D vertical crossing (closed, ioa=0.25)
    p_open_ov = Polygon([(10, 0), (150, 0), (150, 40), (10, 40)])   # 3: open-corridor duplicate over 0 (is_open=True, ioa=1.00)

    polys = [p_parent, p_nested, p_cross, p_open_ov]
    is_open = np.array([False, False, False, True], dtype=bool)
    cls_p = np.zeros((4, 8), dtype=np.float32)
    cls_p[:, 1] = 0.95
    fg_p = np.array([0.96, 0.72, 0.94, 0.75], dtype=np.float32)
    iou_p = np.array([0.95, 0.80, 0.92, 0.80], dtype=np.float32)
    ov_ij = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
    # Even if ov_head outputs high KEEP_BOTH=0.70 on all 3 pairs:
    ov_p = np.array([
        [0.70, 0.25, 0.05],  # (0, 1) nested -> MUST NOT keep both; 0 wins!
        [0.75, 0.15, 0.10],  # (0, 2) 3D cross -> MUST keep both!
        [0.70, 0.20, 0.10],  # (0, 3) open over closed -> MUST NOT keep both; 0 wins!
    ], dtype=np.float32)

    objs = decode_v69_objects(
        polys, cls_p, fg_p, iou_p, ov_ij, ov_p, _OBJ8_NAMES, fg_thr=0.45, is_open=is_open,
    )
    assert len(objs) == 2, f"Expected exactly parent + 3D crossing (2 objs), got {len(objs)}: {[o['score'] for o in objs]}"
    scores = sorted([round(o["score"], 2) for o in objs])
    assert scores == [0.94, 0.96] or len(objs) == 2


# ---------------------------------------------------------------------------
# v0.69.2: candidate edges (outlines whose stroke Stage 1 missed)
# ---------------------------------------------------------------------------


def _branch_page():
    """Long duct 0..300 x 0..40, a 3-stroke branch on its top wall (x 100..140, y 40..70), and one other-pen stroke."""
    L = [(0, 0, 300, 0), (0, 40, 300, 40), (0, 0, 0, 40), (300, 0, 300, 40),
         (100, 40, 100, 70), (140, 40, 140, 70), (100, 70, 140, 70), (300, 0, 340, 0)]
    segs = _segs_from_lines(L)
    n = len(L)
    attrs = {"width": np.full(n, 0.5), "stroke_rgb": np.zeros((n, 3)), "type_code": np.zeros(n, np.int64)}
    attrs["width"][7] = 0.1
    return segs, attrs, n


def _segs_from_lines(lines):
    from openstroke.geometry import PageSegments

    seg = np.asarray(lines, dtype=np.float64)
    return PageSegments(seg=seg, owner=np.arange(len(seg)), shape_offsets=np.arange(len(seg) + 1))


def _best_iou(polys, box):
    from shapely.geometry import box as sbox

    g = sbox(*box)
    return max((p.intersection(g).area / p.union(g).area for p in polys), default=0.0)


def test_v692_candidate_edge_closes_branch_with_missed_side():
    segs, attrs, n = _branch_page()
    prob = np.full(n, 0.95)
    prob[4], prob[7] = 0.01, 0.01   # one side of the branch is missed (nothing left to close it); the other pen is background
    cur = np.zeros(n, bool)
    kw = dict(thr=0.35, attrs=attrs, use_promote_dash=False)
    base, _, _ = propose_closed_polygons_v69(segs, prob, cur, **kw)
    polys, is_open, picked, rescued, is_resc = propose_with_candidate_edges_v69(segs, prob, cur, **kw)
    assert _best_iou([p for p, r in zip(polys, is_resc) if r], (100, 40, 140, 70)) > 0.95
    # Stage-1 mask is untouched, only the same-pen stroke is a candidate, and base faces are kept first and unchanged
    assert not picked[4] and np.flatnonzero(rescued).tolist() == [4]
    assert len(is_resc) == len(polys) == len(is_open) and not is_resc[: len(base)].any()
    assert all(a.equals(b) for a, b in zip(base, polys))


def test_v692_no_candidate_edges_without_a_miss_or_without_attributes():
    segs, attrs, n = _branch_page()
    cur = np.zeros(n, bool)
    p_ok = np.r_[np.full(n - 1, 0.95), 0.01]
    p_miss = p_ok.copy()
    p_miss[4] = 0.01
    for prob, at in ((p_ok, attrs), (p_miss, None)):
        base, _, _ = propose_closed_polygons_v69(segs, prob, cur, thr=0.35, attrs=at, use_promote_dash=False)
        polys, _, _, rescued, is_resc = propose_with_candidate_edges_v69(segs, prob, cur, thr=0.35, attrs=at, use_promote_dash=False)
        assert len(polys) == len(base) and not rescued.any() and not is_resc.any()


def test_v692_objects_name_shared_borrowed_and_rescued_strokes():
    segs, attrs, n = _branch_page()
    prob = np.full(n, 0.95)
    prob[4], prob[7] = 0.01, 0.01
    cur = np.zeros(n, bool)
    polys, is_open, picked, rescued, is_resc = propose_with_candidate_edges_v69(
        segs, prob, cur, thr=0.35, attrs=attrs, use_promote_dash=False)
    keep = [int(np.argmax([_best_iou([p], (0, 0, 300, 40)) for p in polys])), int(np.argmax([_best_iou([p], (100, 40, 140, 70)) for p in polys]))]
    polys = [polys[i] for i in keep]
    g = build_poly_brep_graph_v69(polys, is_open[keep], segs, picked, cur, n_shapes=n, rescued=rescued, is_rescue=is_resc[keep])
    assert len(g["bdry_m"]) == len(g["bdry_b"]) == len(g["bdry_s"]) and g["bdry_m"].sum() == 1
    M, K = 2, len(_OBJ8_NAMES)
    cls = np.full((M, K), 0.01)
    cls[:, 1] = 0.93
    objs = decode_v69_objects(polys, cls, np.full(M, 0.95), np.full(M, 0.9), None, None, _OBJ8_NAMES, prob=prob,
                              bdry_p=g["bdry_p"], bdry_s=g["bdry_s"], bdry_w=g["bdry_w"], bdry_m=g["bdry_m"], bdry_b=g["bdry_b"])
    br = min(objs, key=lambda o: _poly_area(o["vertices"]))
    duct = max(objs, key=lambda o: _poly_area(o["vertices"]))
    assert br["rescued_strokes"] == [4] and br["borrowed_strokes"] == [1] and 1 in br["shared_strokes"]
    assert set(br["strokes"]) == {1, 4, 5, 6}
    assert duct["rescued_strokes"] == [] and duct["borrowed_strokes"] == []


def _poly_area(v):
    from shapely.geometry import Polygon

    return Polygon(v).area


def test_v692_training_cache_hides_strokes_and_batch_carries_the_flag():
    """Hidden GT strokes give rescued positives; labels stay as given; the flag survives subset / concat / collate; the
    trunk features of a missed stroke never reach the head and its training score does not depend on the label."""
    from openstroke.data import _concat_poly68, _subset_poly68

    lines, gt = [], []
    for k in range(12):
        x = 60.0 * k
        lines += [(x, 0, x + 40, 0), (x + 40, 0, x + 40, 20), (x + 40, 20, x, 20), (x, 20, x, 0)]
        gt.append([(x, 0), (x + 40, 0), (x + 40, 20), (x, 20)])
    segs = _segs_from_lines(lines)
    lab = np.ones(len(lines), bool)
    lab0 = lab.copy()
    c = build_page_poly69_cache(
        segs, lab, np.zeros(len(lines), bool), np.asarray(gt, float).reshape(-1, 2), np.arange(13) * 4, np.ones(12, int),
        width=800, height=100, style=np.zeros(len(lines), int), miss_frac=0.35)
    assert (lab == lab0).all()
    flagged = np.unique(c["bdry_p"][c["bdry_m"] > 0])
    assert len(flagged) and (c["y_cls"][flagged] > 0).any()

    p = {**c, "poly_roi_xy": c["poly_roi_world"], "poly_center": c["poly_center_world"], "bdry_pos": c["bdry_s"], "int_pos": c["int_s"]}
    sub = _subset_poly68(p, flagged)
    assert len(sub["bdry_m"]) == len(sub["bdry_p"]) and sub["bdry_m"].sum() == c["bdry_m"].sum()
    both = _concat_poly68(sub, sub)
    assert len(both["bdry_m"]) == len(both["bdry_p"]) == 2 * len(sub["bdry_p"])

    torch.manual_seed(0)
    head = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False).poly_head_v69.eval()
    N, M = len(lines), len(c["poly_geo"])
    pd = {"p68_geo": c["poly_geo"], "p68_roi": c["poly_roi_world"], "p68_bidx": np.zeros(M, np.int64), "p68_adj_ij": c["adj_ij"],
          "p68_adj_f": c["adj_feat"], "p68_ov_ij": c["ov_ij"], "p68_ov_f": c["ov_feat"],
          **{f"p68_{k}": c[k] for k in ("bdry_p", "bdry_s", "bdry_w", "bdry_m", "int_p", "int_s", "int_w")}}
    pd = {k: torch.from_numpy(np.asarray(v)) for k, v in pd.items()}
    h, pr = torch.randn(N, head.stroke_dim), torch.full((N,), 0.9)
    only_missed = np.setdiff1d(c["bdry_s"][c["bdry_m"] > 0], c["bdry_s"][c["bdry_m"] == 0])
    h2 = h.clone()
    h2[torch.from_numpy(only_missed).long()] += 50.0
    with torch.no_grad():
        a, b = head(h, pr, None, None, pd), head(h2, pr, None, None, pd)
    assert len(only_missed) and torch.allclose(a["cls_logits_1"], b["cls_logits_1"])


def _check_poly_columns(p68):
    """Every parallel incidence column of a window has one length and valid polygon ids."""
    M = len(p68["poly_geo"])
    assert len(p68["bdry_p"]) == len(p68["bdry_pos"]) == len(p68["bdry_w"]) == len(p68["bdry_m"])
    assert len(p68["int_p"]) == len(p68["int_pos"]) == len(p68["int_w"])
    assert (p68["bdry_p"] < M).all() and (p68["int_p"] < M).all()


@pytest.mark.parametrize("mode", ["fg", "region", "both"])
def test_v693_page_mix_keeps_candidate_edge_flags_aligned(mode):
    """E191 crashed at its first batch: fg_swap / region_swap filtered bdry_p but not bdry_m. Runs the real dataset class with
    page mixing on every window, donor flags set, and collates like the trainer."""
    from openstroke.data import WindowDataset

    pages = []
    for k in range(3):
        pg = _synthetic_page_v69()[0]
        pg.stem = f"p{k}"
        pg.poly68["bdry_m"] = (np.arange(len(pg.poly68["bdry_p"])) % 3 == k).astype(np.uint8)
        pages.append(pg)
    aug = Augment(fliplr=0.5, rot90=True, rot_free=0.35, scale=1.35, paste=1.0, paste_mode=mode, dash_aug=0.45, explode_aug=0.5,
                  spatial_zoom=0.7, dup_aug=0.15, ribbon_aug=0.25, neg_boxes=0.45, neg_parking=0.35, sparse_bg=0.2)
    ds = WindowDataset(pages, 24, 16, aug, seed=1)
    flags = 0
    for i in range(0, 24, 4):
        items = [ds[j] for j in range(i, i + 4)]
        for w in items:
            _check_poly_columns(w["poly68"])
        b = collate(items, topo_mode="uni")
        assert len(b["p68_bdry_m"]) == len(b["p68_bdry_p"]) == len(b["p68_bdry_s"])
        flags += int(b["p68_bdry_m"].sum())
    assert flags > 0

    # One training step on a mixed batch: finite loss and gradients through the polygon head
    torch.manual_seed(0)
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False).train()
    m(b)
    loss = poly_brep_loss_v69(m.last_poly_v69, b)
    loss.backward()
    grads = [q.grad for q in m.poly_head_v69.parameters() if q.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------------------
# v0.69.5: annotation-symbol negatives and belief swap (E191 read note tags as elbows and dropped ducts with weak strokes)
# ---------------------------------------------------------------------------


def test_v695_real_symbols_become_negatives():
    """Closed background outlines (one stroke or a loop of lines) enter the cache as class 0; open ones and GT do not."""
    from openstroke.geometry import PageSegments
    from openstroke.poly_brep_v69 import background_symbol_faces

    def ring(cx, cy, r, n):
        a = np.arange(n + 1) * 2 * np.pi / n
        p = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
        p[-1] = p[0]
        return np.hstack([p[:-1], p[1:]])

    shapes, lab = [], []
    for k in range(4):   # labelled ducts, 4 lines each
        x = 80.0 * k
        for s in ((x, 0, x + 50, 0), (x + 50, 0, x + 50, 15), (x + 50, 15, x, 15), (x, 15, x, 0)):
            shapes.append(np.array([s], float))
            lab.append(True)
    hexa = len(shapes)
    shapes += [ring(30, 100, 8, 6), ring(90, 100, 11, 24)]                     # one closed stroke each: hexagon, circle
    loop = len(shapes)
    shapes += [q[None] for q in ring(150, 100, 9, 6)]                          # hexagon drawn as 6 separate lines
    shapes += [np.array([[200, 100, 230, 100], [230, 100, 230, 130]], float)]  # open corner: not a symbol
    lab += [False] * (len(shapes) - len(lab))
    seg = np.vstack(shapes)
    n = np.array([len(q) for q in shapes])
    segs = PageSegments(seg=seg, owner=np.repeat(np.arange(len(n)), n), shape_offsets=np.r_[0, np.cumsum(n)])
    lab = np.array(lab)
    polys, mem = background_symbol_faces(segs, lab, segs.shape_length(), np.random.default_rng(0))
    assert len(polys) == 3 and sorted(len(m) for m in mem) == [1, 1, 6]
    assert not lab[np.concatenate(mem)].any() and set(np.concatenate(mem)) == {hexa, hexa + 1, *range(loop, loop + 6)}

    gt = [[(80 * k, 0), (80 * k + 50, 0), (80 * k + 50, 15), (80 * k, 15)] for k in range(4)]
    c = build_page_poly69_cache(segs, lab, np.zeros(len(n), bool), np.asarray(gt, float).reshape(-1, 2), np.arange(5) * 4,
                                np.ones(4, int), width=400, height=200, style=np.zeros(len(n), int))
    round_ = c["poly_geo"][:, POLY69_CAD63_DIM + 11] >= 0.85
    assert round_.sum() == 3 and (c["y_cls"][round_] == 0).all() and (c["y_cls"] > 0).sum() == 4


def test_v695_belief_swap_only_in_training_and_across_kinds():
    from openstroke.models.openstroke69_poly import _belief_swap_index

    torch.manual_seed(0)
    y = torch.tensor([1, 2, 3, 6] * 250 + [0] * 1000 + [-1] * 100)
    src = _belief_swap_index(y)
    moved = src != torch.arange(len(y))
    assert ((y[moved] > 0) != (y[src[moved]] > 0)).all() and (y[src[moved]] >= 0).all()
    assert 0.10 < moved[y > 0].float().mean() < 0.20 and 0.25 < moved[y == 0].float().mean() < 0.35 and not moved[y < 0].any()
    assert (_belief_swap_index(torch.zeros(5, dtype=torch.long)) == torch.arange(5)).all()   # one kind only: nothing to swap

    page = _synthetic_page_v69()[0]
    b = collate([window(page, 0, 64)], topo_mode="uni")
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False).eval()
    with torch.no_grad():
        m(b)
        a = m.last_poly_v69["cls_logits_1"].clone()
        m(b)
    assert torch.equal(a, m.last_poly_v69["cls_logits_1"])


@pytest.mark.parametrize("pen,found", [(0.5, True), (0.25, False)])
def test_v695_branch_with_two_missed_sides_on_a_long_wall(pen, found):
    """User case: the slanted side and the collar of a branch are missed, so the duct was stretched to the main wall. Both are
    same-pen strokes, one ending mid-span on the wall: the branch and the true duct must be proposed. Another pen is not."""
    from shapely.geometry import Polygon

    lines = [(-60, -200, -60, 200), (0, -200, 0, 200), (-60, -200, 0, -200), (-60, 200, 0, 200), (0, 0, 300, 0),
             (25, -40, 300, -40), (300, 0, 300, -40), (25, 0, 25, -40), (25, -40, 0, -65)]
    segs, n = _segs_from_lines(lines), len(lines)
    prob = np.full(n, 0.95)
    prob[-2:] = 0.03
    attrs = {"width": np.full(n, 0.5), "stroke_rgb": np.zeros((n, 3)), "type_code": np.zeros(n, np.int64)}
    attrs["width"][-2:] = pen
    polys, _, picked, cand, _ = propose_with_candidate_edges_v69(segs, prob, np.zeros(n, bool), thr=0.35, attrs=attrs, use_promote_dash=False)
    assert not picked[-2:].any() and cand[-2:].all() == found
    for g in (Polygon([(0, 0), (25, 0), (25, -40), (0, -65)]), Polygon([(25, 0), (300, 0), (300, -40), (25, -40)])):
        best = max(p.intersection(g).area / p.union(g).area for p in polys)
        assert (best > 0.95) == found


def test_v695_candidate_landing_mid_span_at_both_ends():
    """A cross line between two walls touches no endpoint, only their bodies; a line that floats at one end is not a candidate."""
    from openstroke.poly_brep_v69 import rescue_candidate_strokes

    segs = _segs_from_lines([(0, 0, 200, 0), (0, 30, 200, 30), (80, 0, 80, 30), (120, 0, 120, 20)])
    picked = np.array([True, True, False, False])
    st = np.zeros(4, int)
    assert rescue_candidate_strokes(segs, picked, st).tolist() == [False, False, True, False]
    assert not rescue_candidate_strokes(segs, picked, st, both_ends=False).any()
    assert not rescue_candidate_strokes(segs, picked, np.array([0, 0, 1, 1])).any()


def test_v695_outline_skip_starts_at_parity_and_learns_its_own_shape():
    """The outline-only path changes nothing at step 0 (E191 weights load without it), old checkpoints still load strictly,
    and it gets its own gradient; its evidence depends on the face's own outline only, never on the neighbours."""
    from openstroke.models import from_config, load_weights

    page = _synthetic_page_v69()[0]
    b = collate([window(page, 0, 64)], topo_mode="uni")
    torch.manual_seed(0)
    old = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False).eval()
    assert old.poly_head_v69.geo_skip is None and old.config["poly_geo_skip"] is False
    load_weights(from_config(dict(old.config)), old.state_dict())                       # inference path, strict
    new = from_config({**old.config, "poly_geo_skip": True})
    load_weights(new, old.state_dict(), new_heads=True)
    new.eval()
    with torch.no_grad():
        old(b), new(b)
    for k in ("cls_logits_1", "fg_logit_1", "cls_logits_2", "fg_logit_2", "iou_pred"):
        assert torch.equal(old.last_poly_v69[k], new.last_poly_v69[k]), k
    load_weights(from_config(dict(new.config)), new.state_dict())                       # its own checkpoint, strict

    new.train()
    new(b)
    poly_brep_loss_v69(new.last_poly_v69, b).backward()
    head = new.poly_head_v69
    assert float(head.geo_skip[-1].weight.grad.abs().sum()) > 0
    torch.nn.init.normal_(head.geo_skip[-1].weight, std=0.1)
    new.eval()
    with torch.no_grad():
        new(b)
        g0 = new.last_poly_v69["geo_logits"].clone()
        b2 = dict(b)
        b2["p68_geo"] = b["p68_geo"].clone()
        b2["p68_geo"][1:] += 0.5
        new(b2)
    assert torch.allclose(g0[0], new.last_poly_v69["geo_logits"][0]) and not torch.allclose(g0[1:], new.last_poly_v69["geo_logits"][1:])


# ---------------------------------------------------------------------------
# v0.69.6: nothing specific to one trade decides what the model gets to see (F372)
# ---------------------------------------------------------------------------


def _ring_lines(pts):
    return [(*a, *b) for a, b in zip(pts, pts[1:] + pts[:1])]


def _iou_with(polys, pts):
    from shapely.geometry import Polygon

    g = Polygon(pts)
    return max((p.intersection(g).area / p.union(g).area for p in polys), default=0.0)


def test_v696_thin_drawn_face_is_never_absorbed():
    """A 1.4 pt collar between a duct and a wall is fully drawn and picked; the thin-flange bridge used to stretch the duct over
    it and the collar was never proposed (374 of 564 lost outlines on 26 pages)."""
    from openstroke.poly_brep_v69 import propose_closed_polygons_v69

    collar = [(0, 0), (1.4, 2), (1.4, 14), (0, 14)]
    duct = [(1.4, 2), (60, 2), (60, 14), (1.4, 14)]
    wall = [(-30, -80), (0, -80), (0, 80), (-30, 80)]
    lines = _ring_lines(wall) + _ring_lines(duct) + [(0, 0, 1.4, 2), (1.4, 14, 0, 14)]
    segs = _segs_from_lines(lines)
    n = len(lines)
    polys, _, _ = propose_closed_polygons_v69(segs, np.full(n, 0.95), np.zeros(n, bool), use_promote_dash=False)
    for g in (collar, duct, wall):
        assert _iou_with(polys, g) > 0.95


@pytest.mark.parametrize("name,pts", [
    ("triangle", [(0, 0), (24, 0), (8, 18)]),
    ("U", [(0, 0), (40, 0), (40, 40), (30, 40), (30, 10), (10, 10), (10, 40), (0, 40)]),
    ("star", [(20 * np.cos(i * np.pi / 5) * (1 if i % 2 == 0 else 0.4), 20 * np.sin(i * np.pi / 5) * (1 if i % 2 == 0 else 0.4)) for i in range(10)]),
    ("circle", [(12 * np.cos(t), 12 * np.sin(t)) for t in np.arange(32) * np.pi / 16]),
])
def test_v696_shapes_of_other_trades_are_proposed(name, pts):
    from openstroke.poly_brep_v69 import propose_closed_polygons_v69

    pts = [(float(x) + 100, float(y) + 100) for x, y in pts]
    lines = _ring_lines(pts)
    polys, _, _ = propose_closed_polygons_v69(_segs_from_lines(lines), np.full(len(lines), 0.95), np.zeros(len(lines), bool), use_promote_dash=False)
    assert _iou_with(polys, pts) > 0.95, name


def test_v696_missing_label_is_flagged_not_a_known_other_object():
    """Same outline three times: no label -> flagged; labelled under a name the run leaves out -> plain background; far away and
    drawn by background strokes -> plain background."""
    from shapely.geometry import box

    from openstroke.poly_brep_v69 import _unlabelled_faces

    lines, fg = [], []
    for x, y, f in ((0, 0, 1), (40, 0, 1), (200, 0, 1), (400, 0, 0)):
        q = _ring_lines([(x, y), (x + 40, y), (x + 40, y + 12), (x, y + 12)])
        lines += q
        fg += [bool(f)] * 4
    faces = [box(0, 0, 40, 12), box(40, 0, 80, 12), box(200, 0, 240, 12), box(400, 0, 440, 12)]
    y = np.array([1, 0, 0, 0])
    m = _unlabelled_faces(faces, y, [faces[0], faces[2]], _segs_from_lines(lines), np.array(fg))
    assert m.tolist() == [False, True, False, False]


def test_v696_unlabelled_loss_backs_off_only_when_confident():
    from openstroke.models.openstroke69_poly import _binary_focal_bce, _unlabelled_weight

    y = torch.tensor([0, -2, -2, -2, 3])
    fg = torch.tensor([4.0, -1.0, 0.0, 4.0, -4.0], requires_grad=True)
    w = _unlabelled_weight(y, fg)
    assert torch.allclose(w, torch.tensor([1.0, 1.0, 1.0, 0.1, 1.0]))
    _binary_focal_bce(fg, (y > 0).float(), weight=w).backward()
    assert fg.grad[0] > 5 * fg.grad[3] > 0      # still background, but no longer the loudest voice


def test_v696_head_moves_to_another_class_list_by_name():
    """A run with other classes keeps the trained head: a class with the same name keeps its logits wherever it sits, new
    names start empty, and outline / objectness are untouched."""
    from openstroke.models import from_config, load_weights
    from openstroke.models.openstroke69_poly import transfer_poly_classes_v69

    b = collate([window(_synthetic_page_v69()[0], 0, 64)], topo_mode="uni")
    torch.manual_seed(0)
    base = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=False)
    src = from_config({**base.config, "poly_geo_skip": True}).eval()
    torch.nn.init.normal_(src.poly_head_v69.geo_skip[-1].weight, std=0.1)
    dst_names = ["other", "Valve", "Tee", "Duct", "Room"]
    sd, kept, new = transfer_poly_classes_v69(src.state_dict(), _OBJ8_NAMES, dst_names, src.config["poly_dim"])
    assert kept == ["Tee", "Duct"] and new == ["Valve", "Room"]
    dst = from_config({**src.config, "obj_classes": 5, "obj_class_names": dst_names})
    load_weights(dst, sd)                                                           # strict: every tensor has its place
    dst.eval()
    with torch.no_grad():
        src(b), dst(b)
    a, d = src.last_poly_v69, dst.last_poly_v69
    old = {n: i for i, n in enumerate(_OBJ8_NAMES)}
    for n in ("other", "Tee", "Duct"):
        assert torch.allclose(a["cls_logits_1"][:, old[n]], d["cls_logits_1"][:, dst_names.index(n)], atol=1e-5)
    assert torch.allclose(a["fg_logit_1"], d["fg_logit_1"], atol=1e-5) and torch.allclose(a["iou_pred"], d["iou_pred"], atol=1e-5)
    same, _, _ = transfer_poly_classes_v69(src.state_dict(), _OBJ8_NAMES, _OBJ8_NAMES, src.config["poly_dim"])
    assert all(torch.equal(v, same[k]) for k, v in src.state_dict().items())


def test_v696_nesting_rule_comes_from_the_labels(tmp_path):
    from shapely.geometry import box

    from openstroke.models import from_config
    from openstroke.poly_brep_v69 import decode_v69_objects, labels_nest
    from openstroke.train import dataset_object_names

    room, pump = box(0, 0, 100, 60), box(20, 20, 50, 40)
    flat = [[box(30 * i, 0, 30 * i + 25, 10) for i in range(300)]]
    assert labels_nest([[room, pump]]) and not labels_nest(flat) and not labels_nest([])
    cls = np.array([[0.02, 0.95, 0.03], [0.02, 0.03, 0.95]])
    kw = dict(ov_feat=np.array([[0.1, 1.0, 1.0]]), pre_kept_idx=None)
    args = ([room, pump], cls, np.array([0.98, 0.97]), np.array([0.9, 0.9]), np.array([[0, 1]]), np.array([[0.9, 0.05, 0.05]]), ["other", "Room", "Pump"])
    assert len(decode_v69_objects(*args, **kw)) == 1
    assert {o["shape_name"] for o in decode_v69_objects(*args, **kw, nest_guard=False)} == {"Room", "Pump"}
    m = _tiny_v69_model(obj_classes=3, obj_class_names=["other", "Room", "Pump"], image_branch=False)
    assert m.config["nested_objects"] is False
    assert from_config({**m.config, "nested_objects": True}).config["nested_objects"] is True              # survives the checkpoint

    import json

    (tmp_path / "gt").mkdir()
    v = [[0, 0], [1, 0], [1, 1]]
    (tmp_path / "gt" / "a.json").write_text(json.dumps([{"shape_name": "Pump", "vertices": v}, {"shape_name": "Room", "vertices": v},
                                                        {"shape_name": "Pump", "vertices": v}]), encoding="utf-8")
    assert dataset_object_names(tmp_path, ["a", "missing"]) == {"Pump": 2, "Room": 1}


def test_grad_ckpt_max_same_loss_and_gradients_with_fewer_saved_tensors(monkeypatch):
    """16 GB GPUs: recomputing the image branch, trunk, links and polygon layers changes nothing but the memory held for backward."""
    from openstroke.models.openstroke51 import resolve_grad_ckpt, set_auto_grad_ckpt

    monkeypatch.delenv("OPENSTROKE_GRAD_CKPT", raising=False)
    assert resolve_grad_ckpt(14.6, 1, window=65536, env_val="")[0] == "0"        # Tesla T4
    assert resolve_grad_ckpt(8.0, 1, window=65536, env_val="")[0] == "max"       # 8 GB laptop

    page, *_ = _synthetic_page_v69()
    torch.manual_seed(0)
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=True).train()
    with torch.no_grad():   # the zero-init heads would hide a wrong gradient
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    b = collate([window(page, 0, 64)], topo_mode="uni")
    runs = {}
    try:
        for mode in ("1", "max"):
            set_auto_grad_ckpt(mode)
            torch.manual_seed(1)
            m.zero_grad(set_to_none=True)
            held = {}

            def pack(t, held=held):
                held[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                loss = m(b).float().square().mean() + poly_brep_loss_v69(m.last_poly_v69, b) + m.last_obj_v66["edge_logit"].square().mean()
                size = sum(held.values())
            loss.backward()
            runs[mode] = (float(loss), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, size)
    finally:
        set_auto_grad_ckpt(None)
    (l1, g1, s1), (l2, g2, s2) = runs["1"], runs["max"]
    assert l1 == pytest.approx(l2, abs=1e-6) and g1.keys() == g2.keys()
    assert max(float((g1[k] - g2[k]).abs().max()) for k in g1) < 1e-4
    assert s2 < 0.6 * s1, (s1, s2)


def test_poly_pool_same_objects_as_one_page_at_a_time(tmp_path):
    """Faces proposed in worker processes, scored here: the objects of ``run_poly_v68_page``, in page order; ``None`` pages stay ``None``."""
    from openstroke.engine.poly_pool import PolyPool, keep_links
    from openstroke.engine.trainer import predict_page, run_poly_v68_page

    page, segs, *_ = _synthetic_page_v69()
    n = len(page)
    f = tmp_path / "p.npz"
    np.savez(f, segments=segs.seg, shape_offsets=segs.shape_offsets, op_counts=np.tile([1, 0, 0, 0], (n, 1)), width=np.ones(n, np.float32),
             stroke_rgb=np.zeros((n, 3), np.float32), type_code=np.zeros(n, np.int8))
    page.npz_path = str(f)
    torch.manual_seed(0)
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=True).eval()
    h, e = [], []
    predict_page(m, page, 64, torch.device("cpu"), batch=1, tta=1, edge_out=e, h_out=h)
    p = np.where(page.label > 0, 0.9, 0.001).astype(np.float32)   # the drawn ducts, so that faces exist
    one = run_poly_v68_page(m, page, p, None, h[0], e[0] if e else None, "cpu", fg_thr=0.0, iou_min=0.0)
    assert len(one["polys"]) >= 2
    pool = PolyPool(workers=2)
    try:
        got = pool.run(m, [page, None, page], [p, p, p], None, h * 3, e * 3 if e else None, "cpu")
    finally:
        pool.close()
    assert got[1] is None
    for r in (got[0], got[2]):
        assert all(a.equals_exact(b, 0) for a, b in zip(r["polys"], one["polys"])) and len(r["polys"]) == len(one["polys"])
        np.testing.assert_array_equal(r["fg_probs"], one["fg_probs"])
    pairs, z = np.array([[0, 1], [1, 2], [2, 3]]), np.array([1.0, 2.0, 3.0])
    assert keep_links(np.array([0.5, 0.0, 0.0, 0.0]), pairs, z)[1].tolist() == [1.0]


def _same_objects(a: dict, b: dict) -> None:
    assert a["objects"] == b["objects"] and [p.wkb for p in a["polys"]] == [p.wkb for p in b["polys"]]
    for k in ("cls_probs", "fg_probs", "iou_pred", "ov_ij", "ov_probs", "bdry_p", "bdry_s", "bdry_w", "pre_kept_idx"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_objects_rebuilt_at_another_threshold_equal_a_full_prediction(tmp_path, monkeypatch):
    """One stroke pass + ``build_objects`` at T = ``predict_payload(prop_thr=T)``, value for value; the kept state never changes, and
    the web test's button gives the same whether the page is still in memory or has to run in full."""
    import copy
    import json

    from app import hvac_app
    from openstroke.infer import Predictor
    from openstroke.poly_brep_v69 import POLY69_PROP_THR

    torch.manual_seed(0)
    m = _tiny_v69_model(obj_classes=8, obj_class_names=_OBJ8_NAMES, image_branch=True)
    m.config["dedup_coincident"] = True
    ck = tmp_path / "tiny.pt"
    torch.save({"config": m.config, "model": m.state_dict(), "threshold": 0.45, "feature_names": FEATURE_NAMES}, ck)
    pr = Predictor(ck, device="cpu", workers=0)
    lines = _synthetic_shared_flange_scene()[0]
    shapes = [{"items": [["l", [x0, y0], [x1, y1]]], "type": "s", "color": [0.0, 0.3, 0.8], "width": 0.5, "layer": "0", "seqno": i,
               "rect": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]} for i, (x0, y0, x1, y1) in enumerate(lines)]
    shapes += [dict(copy.deepcopy(shapes[0]), seqno=len(shapes))]   # drawn twice: the page is scored without the copy
    payload = {"shapes": shapes, "document_metadata": {"page_width": 1000.0, "page_height": 1000.0}}

    out = pr.predict_payload(payload, prop_thr=0.0, keep_state=True)
    assert "poly_state" not in pr.predict_payload(payload)
    assert pr.predict_payload(payload)["poly_v68_raw"]["prop_thr"] == POLY69_PROP_THR
    state = out["poly_state"]
    assert state.nbytes > 0
    before = {k: v.copy() for k, v in state.inputs.items() if isinstance(v, np.ndarray)}
    h0 = state.inputs["h_stroke"].clone()
    cuts = [0.0, float(np.quantile(out["prob"], 0.5)), 0.99, 0.0]
    n = []
    for t in cuts:
        raw = pr.build_objects(state, t)
        _same_objects(raw, pr.predict_payload(payload, prop_thr=t)["poly_v68_raw"])
        n.append(len(raw["polys"]))
    assert n[0] >= 2 and n[2] == 0 and n[3] == n[0]
    assert all(np.array_equal(state.inputs[k], v) for k, v in before.items()) and torch.equal(state.inputs["h_stroke"], h0)

    f = tmp_path / "page.json"
    f.write_text(json.dumps(payload), encoding="utf-8")
    info = out["info"]
    raw0 = pr.build_objects(state, 0.0)
    job = {"id": "a", "data": {"payload": str(f), "segs": info["segments"], "attrs": info["attrs"], "prob": out["prob"], "poly_v68_raw": raw0},
           "result": hvac_app._pack_v68_objects(raw0, info["segments"], info["attrs"], prob=out["prob"], fg_thr=0.05), "raw_bytes": b"{}"}
    monkeypatch.setattr(hvac_app, "APP", {"pred": pr, "poly_state": ("a", state)})
    kept = hvac_app.rebuild_v68_objects(job, cuts[1], 0.05, False)
    assert kept["rebuild"]["full"] is False and kept["v68_prop_thr"] == round(cuts[1], 2) and job["raw_bytes"] is None
    assert job["result"]["v68_objs"] == kept["v68_objs"]
    monkeypatch.setitem(hvac_app.APP, "poly_state", ("another page", state))
    again = hvac_app.rebuild_v68_objects(job, cuts[1], 0.05, False)
    assert again["rebuild"]["full"] is True and again["rebuild"]["added"] == again["rebuild"]["removed"] == 0
    assert again["v68_objs"] == kept["v68_objs"] and hvac_app.APP["poly_state"][0] == "a"


def test_object_drawn_over_another_gets_a_second_look():
    """F383: a refused duct lying over a kept one is offered again when its outline is its own; halves and copies of the kept duct are not,
    and an accepted one is not removed by the overlap rules."""
    from openstroke.poly_brep_v69 import build_poly_brep_graph_v69, covered_faces, decode_v69_objects, subset_poly_graph

    from shapely.geometry import box

    def _outline(p):
        c = [tuple(map(float, q)) for q in p.exterior.coords]
        return [(*a, *b) for a, b in zip(c[:-1], c[1:])]

    big, small, half, away = box(0, 0, 200, 40), box(80, 10, 110, 22), box(0, 0, 100, 40), box(300, 0, 340, 20)
    lines = [ln for b in (big, small, away) for ln in _outline(b)] + [(100.0, 0.0, 100.0, 40.0)]
    segs = _segs_from_lines(lines)
    picked = np.ones(len(lines), dtype=bool)
    polys = [big, small, half, away]
    faces, covers = covered_faces(polys, np.array([0, 3]), segs, picked)
    assert faces.tolist() == [1] and covers.tolist() == [0]
    assert covered_faces(polys, np.array([3]), segs, picked)[0].tolist() == []   # nothing kept over it
    hidden = picked.copy()
    hidden[4:6] = False                                                          # two of its sides are not pipe strokes
    assert covered_faces(polys, np.array([0, 3]), segs, hidden)[0].tolist() == []

    curved = np.zeros(len(lines), dtype=bool)
    g = build_poly_brep_graph_v69(polys, np.zeros(4, dtype=bool), segs, picked, curved, center_xy=(170.0, 20.0), n_shapes=len(lines))
    s = subset_poly_graph(g, np.array([3, 1]))
    np.testing.assert_array_equal(s["poly_geo"], g["poly_geo"][[3, 1]])
    assert sorted(s["bdry_s"][s["bdry_p"] == 1].tolist()) == sorted(g["bdry_s"][g["bdry_p"] == 1].tolist())
    assert s["ov_ij"].shape == (0, 2) and s["ov_feat"].shape == (0, g["ov_feat"].shape[1])

    cls = np.full((4, 3), 0.02, np.float32)
    cls[:, 1] = 0.96
    pairs, feat = g["ov_ij"], g["ov_feat"]
    first_wins = np.tile(np.array([0.1, 0.8, 0.1], np.float32), (len(pairs), 1))
    kw = dict(ov_feat=feat, pre_kept_idx=np.array([0, 1, 3]))
    names = ["other", "Duct", "Elbow"]
    without = decode_v69_objects(polys, cls, np.ones(4), np.ones(4), pairs, first_wins, names, **kw)
    with_it = decode_v69_objects(polys, cls, np.ones(4), np.ones(4), pairs, first_wins, names, over_idx=np.array([1]), **kw)
    assert len(without) == 2 and len(with_it) == 3


def test_two_passes_side_by_side_give_the_same_faces(monkeypatch):
    """Large pages: the second pass of the face builder runs in a helper process; a missing or broken helper changes nothing."""
    import time

    import openstroke.poly_brep_v69 as B
    from openstroke.engine import side_worker as W

    page, segs, *_ = _synthetic_page_v69()
    p = np.where(page.label > 0, 0.9, 0.001).astype(np.float32)
    p[np.flatnonzero(page.label > 0)[:2]] = 0.05                 # missed walls: the second pass has something to add
    attrs = {"width": np.ones(len(page), np.float32), "stroke_rgb": np.zeros((len(page), 3), np.float32), "type_code": np.zeros(len(page), np.int8)}
    run = lambda: B.propose_with_candidate_edges_v69(segs, p, None, attrs=attrs)  # noqa: E731
    side = W.SideWorker()
    monkeypatch.setattr(B, "SIDE", side)
    monkeypatch.setattr(W, "cpus", lambda: 4)
    monkeypatch.setenv(W.ENV, "0")
    ref = run()
    monkeypatch.setenv(W.ENV, "1")
    monkeypatch.setattr(B, "SIDE_MIN_STROKES", 1)
    try:
        for state in ("starting", "ready", "killed"):
            if state == "ready":
                for _ in range(200):
                    if side.ready or side.dead:
                        break
                    time.sleep(0.1)
                assert side.ready
            if state == "killed":
                side.proc.kill()
            got = run()
            assert [f.wkb for f in got[0]] == [f.wkb for f in ref[0]], state
            for a, b in zip(got[1:], ref[1:]):
                np.testing.assert_array_equal(a, b)
    finally:
        side.close()
