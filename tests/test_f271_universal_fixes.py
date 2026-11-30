"""Unit tests for F271 universal CAD training fixes & plumbing_v5 dataset integrity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from openstroke.data import (
    Augment,
    DIR_COS,
    DIR_SIN,
    LOG_WIDTH,
    Page,
    WindowDataset,
    _ELONG_I,
    _FILL_R_I,
    _LOG_BD_I,
    _LOG_BH_I,
    _LOG_BW_I,
    _LOG_LEN_I,
    _rot90_arrays,
    _rot_angle_arrays,
    augment,
    restyle_robust,
)
from openstroke.features import N_FEATURES, FEATURE_NAMES, SHAPE_POINTS

_I = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _make_straight_line_window(length: float = 100.0, angle_rad: float = 0.0) -> dict:
    """Create a 1-shape window of a straight line at exact ``angle_rad`` with exact feature geometry."""
    t = (np.arange(SHAPE_POINTS, dtype=np.float64) + 0.5) / SHAPE_POINTS - 0.5
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    pts = np.stack([t * length * c, t * length * s], axis=-1)[None, :, :].astype(np.float32)
    w = abs(length * c)
    h = abs(length * s)
    d = math.hypot(w, h)
    x = np.zeros((1, N_FEATURES), dtype=np.float32)
    x[0, _LOG_LEN_I] = np.log1p(length)
    x[0, _LOG_BW_I] = np.log1p(w)
    x[0, _LOG_BH_I] = np.log1p(h)
    x[0, _LOG_BD_I] = np.log1p(d)
    x[0, _ELONG_I] = min(w, h) / max(max(w, h), 1e-6)
    x[0, _FILL_R_I] = length / max(d, 1e-6) / 10.0
    x[0, DIR_COS] = math.cos(2.0 * angle_rad)
    x[0, DIR_SIN] = math.sin(2.0 * angle_rad)
    x[0, _I["has_stroke"]] = 1.0
    x[0, LOG_WIDTH] = np.log1p(8.4)
    xy = np.array([[50.0, -20.0]], dtype=np.float64)
    return {
        "x": x,
        "xy": xy,
        "pts": pts,
        "layer": np.zeros(1, dtype=np.int64),
        "label": np.ones(1, dtype=np.uint8),
        "length": np.array([length], dtype=np.float32),
        "pos": np.zeros(1, dtype=np.int64),
        "mode": np.array([2], dtype=np.int64),
        "style": np.zeros(1, dtype=np.int64),
    }


def test_rot_angle_exact_45deg_and_90deg_geometry():
    """Continuous rotation by 45 deg and 90 deg must match exact analytical line orientation & rotated bbox."""
    w0 = _make_straight_line_window(length=100.0, angle_rad=0.0)
    xy = w0["xy"].copy()
    pts = w0["pts"].copy()
    x = w0["x"].copy()
    _rot_angle_arrays(math.pi / 4.0, xy, pts, x)

    # Exact 45 deg CCW: horizontal line (100, 0) -> (70.7107, 70.7107)
    exp_wh = 100.0 / math.sqrt(2.0)
    assert np.isclose(np.expm1(x[0, _LOG_BW_I]), exp_wh, rtol=1e-4)
    assert np.isclose(np.expm1(x[0, _LOG_BH_I]), exp_wh, rtol=1e-4)
    assert np.isclose(np.expm1(x[0, _LOG_BD_I]), 100.0, rtol=1e-4)
    assert np.isclose(x[0, _ELONG_I], 1.0, atol=1e-4)
    assert np.isclose(x[0, _FILL_R_I], 0.1, atol=1e-4)
    assert np.isclose(x[0, DIR_COS], 0.0, atol=1e-5)
    assert np.isclose(x[0, DIR_SIN], 1.0, atol=1e-5)

    # Exact 90 deg CCW parity with _rot90_arrays(1) on xy, pts, dir_cos2, dir_sin2
    w1 = _make_straight_line_window(length=80.0, angle_rad=0.35)
    xy_a, pts_a, x_a = w1["xy"].copy(), w1["pts"].copy(), w1["x"].copy()
    xy_b, pts_b, x_b = w1["xy"].copy(), w1["pts"].copy(), w1["x"].copy()
    _rot_angle_arrays(math.pi / 2.0, xy_a, pts_a, x_a)
    _rot90_arrays(1, xy_b, pts_b, x_b)
    assert np.allclose(xy_a, xy_b, atol=1e-5)
    assert np.allclose(pts_a, pts_b, atol=1e-4)
    assert np.allclose(x_a[:, [DIR_COS, DIR_SIN]], x_b[:, [DIR_COS, DIR_SIN]], atol=1e-5)
    # Plus 90 deg properly swaps w and h
    assert np.isclose(x_a[0, _LOG_BW_I], w1["x"][0, _LOG_BH_I], atol=1e-4)
    assert np.isclose(x_a[0, _LOG_BH_I], w1["x"][0, _LOG_BW_I], atol=1e-4)


def test_window_dataset_never_corrupts_pure_negative_host_with_paste():
    """F271: Pure-negative pages (schematics / legends) MUST stay 100% label==0 even with paste=1.0."""
    def _dummy_page(stem: str, pos: bool) -> Page:
        n = 32
        x = np.zeros((n, N_FEATURES), dtype=np.float32)
        x[:, _I["has_stroke"]] = 1.0
        x[:, _LOG_LEN_I] = np.log1p(10.0)
        xy = np.stack([np.arange(n, dtype=np.float32) * 5.0, np.zeros(n, dtype=np.float32)], axis=1)
        pts = np.zeros((n, SHAPE_POINTS, 2), dtype=np.float32)
        lab = np.zeros(n, dtype=np.uint8)
        if pos:
            lab[:8] = 1
        return Page(
            stem=stem, mode="plumbing", x=x, xy=xy, pts=pts,
            layer=np.zeros(n, dtype=np.int64), label=lab,
            length=np.full(n, 10.0, dtype=np.float32), index=np.arange(n, dtype=np.int64),
        )

    pages = [_dummy_page("pos_a", True), _dummy_page("pos_b", True), _dummy_page("neg_schem", False)]
    aug = Augment(paste=1.0, paste_mode="both", restyle=0.0, rot_free=0.35)
    ds = WindowDataset(pages, n_items=80, window_size=32, aug=aug, seed=42)
    neg_seen = 0
    pos_seen = 0
    for i in range(80):
        rng_check = np.random.default_rng((42, 0, i))
        pi = int(rng_check.choice(len(pages), p=ds.prob))
        w = ds[i]
        if pi == 2:
            neg_seen += 1
            assert int((w["label"] > 0).sum()) == 0, "Pure-negative host page was corrupted by paste!"
        else:
            pos_seen += 1
            assert int((w["label"] > 0).sum()) > 0, "Positive host page lost all positives during paste!"
    assert neg_seen >= 10 and pos_seen >= 20


def test_restyle_robust_line_mode_preserves_finiteness_and_merges_styles():
    """F271 restyle_robust in line mode stays finite and generates monochrome + impure merged styles."""
    rng = np.random.default_rng(7)
    n = 200
    x = np.zeros((n, N_FEATURES), dtype=np.float32)
    x[:, _I["has_stroke"]] = 1.0
    x[:, _I["type_s"]] = 1.0
    x[:, _LOG_LEN_I] = np.log1p(20.0)
    x[:160, LOG_WIDTH] = np.log1p(3.6)   # dominant background 0.36pt
    x[160:, LOG_WIDTH] = np.log1p(8.4)   # thicker pipes 0.84pt
    x[:160, _I["stroke_r"]] = 0.5
    x[160:, _I["stroke_b"]] = 1.0

    merged_cw = 0
    for _ in range(80):
        xc = x.copy()
        restyle_robust(xc, rng, flat_p=0.45)
        assert np.isfinite(xc).all()
        if np.allclose(xc[:160, LOG_WIDTH].mean(), xc[160:, LOG_WIDTH].mean(), atol=1e-4) and np.allclose(
            xc[:160, _I["stroke_r"] : _I["stroke_b"] + 1].mean(0),
            xc[160:, _I["stroke_r"] : _I["stroke_b"] + 1].mean(0),
            atol=1e-4,
        ):
            merged_cw += 1
    assert merged_cw >= 15, f"Expected frequent joint width+colour merging in line mode, got {merged_cw}/80"


def test_length_weighted_lovasz_and_binary_calibration():
    """F271: weighted lovasz reduces to unweighted at w=1, prioritizes long pipes, and binary smoothing is 0.003."""
    torch = pytest.importorskip("torch")
    from openstroke.models.openstroke2 import lovasz_sigmoid_batch
    from openstroke.engine.trainer import binary_pos_weight

    logits = torch.tensor([[2.0, -2.0, -1.5, 0.2, -3.0, 1.0]], dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, True, True, False]])

    lv_none = lovasz_sigmoid_batch(logits, labels, mask, weights=None)
    lv_ones = lovasz_sigmoid_batch(logits, labels, mask, weights=torch.ones_like(logits))
    assert torch.allclose(lv_none, lv_ones, atol=1e-6), "weights=1 must be bit-exact to weights=None"

    # When token 1 (missed positive) is a huge 500pt corridor main vs 1pt dash, weighted loss must penalize it much harder
    w_long_miss = torch.tensor([[1.0, 25.0, 1.0, 1.0, 1.0, 1.0]])
    w_long_hit = torch.tensor([[25.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    lv_miss = lovasz_sigmoid_batch(logits, labels, mask, weights=w_long_miss)
    lv_hit = lovasz_sigmoid_batch(logits, labels, mask, weights=w_long_hit)
    assert float(lv_miss.detach().item()) > float(lv_hit.detach().item()) + 0.30
    lv_miss.backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[0, 5].item()) == 0.0, "Masked token must receive zero gradient"

    # Pure-negative window: finite top-k suppression with non-zero gradient on high-prob FP
    neg_logits = torch.tensor([[1.5, -2.0, -3.0, 0.5]], dtype=torch.float32, requires_grad=True)
    neg_labels = torch.zeros_like(neg_logits)
    neg_mask = torch.ones_like(neg_logits, dtype=torch.bool)
    neg_w = torch.tensor([[20.0, 1.0, 1.0, 2.0]])
    lv_neg = lovasz_sigmoid_batch(neg_logits, neg_labels, neg_mask, weights=neg_w)
    lv_neg.backward()
    assert torch.isfinite(lv_neg) and float(lv_neg.detach().item()) > 0.0 and float(neg_logits.grad[0, 0].item()) > 0.0

    # Binary calibration: sparse plumbing -> smoothing 0.003; dense HVAC -> 0.0
    class _P:
        def __init__(self, pos_l, tot_l):
            self.label = np.array([1, 0], dtype=np.uint8)
            self.length = np.array([pos_l, tot_l - pos_l], dtype=np.float32)

    pw_pl, ls_pl, _ = binary_pos_weight([_P(19.0, 1000.0)], 2.0)
    assert 3.0 <= pw_pl <= 6.0 and ls_pl == 0.003
    pw_hv, ls_hv, _ = binary_pos_weight([_P(120.0, 1000.0)], 2.0)
    assert pw_hv == 2.0 and ls_hv == 0.0


def test_plumbing_v5_dataset_integrity_if_present():
    """Verify datasets/plumbing_v5 has 100% frozen 39 Val pages, clean LAN Train glyphs, and preserved Title blocks."""
    v5 = Path("datasets/plumbing_v5")
    v4 = Path("datasets/plumbing_v4")
    if not (v5 / "manifest.json").is_file() or not (v4 / "manifest.json").is_file():
        pytest.skip("datasets/plumbing_v5 or plumbing_v4 not built locally")
    mf5 = json.loads((v5 / "manifest.json").read_text(encoding="utf-8"))
    mf4 = json.loads((v4 / "manifest.json").read_text(encoding="utf-8"))
    assert mf5["counts"]["val_pages"] == 39
    assert mf5["counts"]["train_pages"] == 195
    v4_val_len = sum(r["stats"]["true_length_pt"] for r in mf4["records"] if r["split"] == "val")
    v5_val_len = sum(r["stats"]["true_length_pt"] for r in mf5["records"] if r["split"] == "val")
    assert abs(v5_val_len - v4_val_len) < 0.2
    assert {r["stem"] for r in mf5["records"] if r["split"] == "val"} == {r["stem"] for r in mf4["records"] if r["split"] == "val"}
    assert mf5["v5_upgrades"]["lan200_train_artifact_cleanup"]["cleaned_glyph_pt"] > 100_000
    assert mf5["v5_upgrades"]["sqlite_gt_surgical_outside_pr_strip"]["kept_outside_pr_sheet_titleblock_pt"] > 3_000_000
    # Check Hilbert/hilton_hp page has zero folded SHX glyphs remaining in y=1
    z_h = np.load(v5 / "lan_hilton_hp_e43687b7_p041.npz", allow_pickle=True)
    y = z_h["label"] > 0
    bb = z_h["bbox"].astype(np.float64)
    diag = np.hypot(bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1])
    nseg = np.diff(z_h["shape_offsets"])
    rem_glyph = y & (~np.isnan(diag)) & (diag <= 10.0) & (nseg >= 3) & ((diag / np.maximum(z_h["length"], 1e-6)) < 0.65)
    assert int(rem_glyph.sum()) == 0
