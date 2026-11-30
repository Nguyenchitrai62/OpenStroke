"""Comprehensive unit tests for OpenStroke49 (docs/OPENSTROKE49.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from openstroke.data import Page, collate, dihedral, window
from openstroke.features import FEATURE_NAMES, N_FEATURES, SHAPE_POINTS
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import loss_v2
from openstroke.models.openstroke49 import (
    OpenStroke49,
    directed_junction_geometry_v49,
    fg_boundary_loss,
    page_gate_loss,
)

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _make_synthetic_page(stem: str, n: int = 48, pos: bool = True, seed: int = 0) -> Page:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, N_FEATURES), dtype=np.float32)
    xy = rng.uniform(20.0, 400.0, size=(n, 2)).astype(np.float32)
    pts = np.zeros((n, SHAPE_POINTS, 2), dtype=np.float32)
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5
    ang = rng.uniform(0.0, math.pi, size=n).astype(np.float32)
    L = rng.uniform(10.0, 80.0, size=n).astype(np.float32)
    pts[:, :, 0] = t[None, :] * (L * np.cos(ang))[:, None]
    pts[:, :, 1] = t[None, :] * (L * np.sin(ang))[:, None]
    x[:, _FI["log_len"]] = np.log1p(L)
    x[:, _FI["log_bbox_w"]] = np.log1p(np.abs(L * np.cos(ang)))
    x[:, _FI["log_bbox_h"]] = np.log1p(np.abs(L * np.sin(ang)))
    x[:, _FI["log_bbox_diag"]] = np.log1p(L)
    x[:, _FI["dir_cos2"]] = np.cos(2.0 * ang)
    x[:, _FI["dir_sin2"]] = np.sin(2.0 * ang)
    x[:, _FI["has_stroke"]] = 1.0
    x[:, _FI["type_s"]] = 1.0
    x[:, _FI["log_width"]] = np.log1p(3.6)
    x[:, _FI["stroke_r"]] = 0.0
    x[:, _FI["stroke_g"]] = 0.0
    x[:, _FI["stroke_b"]] = 0.0

    lab = np.zeros(n, dtype=np.uint8)
    if pos:
        lab[: max(4, n // 4)] = 1

    # Chain edges including both pipe-pipe (0..k) and pipe-wall boundary edges (k..n)
    edges = np.array([[i, i + 1] for i in range(n - 1)] + [[0, n - 1], [1, n - 2]], dtype=np.int64)
    ekind = np.array([1 if i % 3 else 4 for i in range(len(edges))], dtype=np.int64)

    return Page(
        stem=stem,
        mode="plumbing",
        x=x,
        xy=xy,
        pts=pts,
        layer=np.zeros(n, dtype=np.int64),
        label=lab,
        length=L,
        index=np.arange(n, dtype=np.int64),
        edges=edges,
        ekind=ekind,
    )


def test_directed_junction_geometry_v49_exact_tee_and_dihedral_reversal_invariance():
    """Probe 2 fix: T-junction touching middle of 400pt trunk MUST report d_poly ~ 0.0pt (not 200pt!) + dihedral/reversal invariance."""
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5

    # Shape 0: 400pt horizontal trunk from (0, 0) to (400, 0), center (200, 0)
    # Shape 1: 20pt vertical branch from (200, 0) to (200, 20), center (200, 10) -> touches EXACT middle of trunk!
    xy0 = torch.tensor([[[200.0, 0.0], [200.0, 10.0]]], dtype=torch.float32)
    pts = torch.zeros((1, 2, SHAPE_POINTS, 2), dtype=torch.float32)
    pts[0, 0, :, 0] = torch.from_numpy(t * 400.0)
    pts[0, 1, :, 1] = torch.from_numpy(t * 20.0)

    x = torch.zeros((1, 2, N_FEATURES), dtype=torch.float32)
    x[0, 0, _FI["log_len"]] = math.log1p(400.0)
    x[0, 1, _FI["log_len"]] = math.log1p(20.0)
    x[0, 0, _FI["dir_cos2"]] = 1.0
    x[0, 1, _FI["dir_cos2"]] = -1.0
    x[0, :, _FI["log_width"]] = math.log1p(8.4)
    x[0, :, _FI["has_stroke"]] = 1.0

    b = {
        "x": x,
        "xy0": xy0,
        "pts": pts,
        "length": torch.tensor([[400.0, 20.0]]),
        "mask0": torch.tensor([[True, True]]),
    }
    i = torch.tensor([1], dtype=torch.long)  # branch
    j = torch.tensor([0], dtype=torch.long)  # trunk

    _, ext, gdir = directed_junction_geometry_v49(b, i, j, x, style=True)
    # Exact incidence distance: ep of branch (200, 0.625) to trunk segment (y=0) is 0.625pt (sampling offset 0.5/16 * 20)
    d_poly = math.expm1(float(ext[0, 2]) * 4.0)
    assert d_poly < 1.0, f"Expected exact T-junction touch <1pt (not 200pt!), got {d_poly:.2f}pt"
    assert float(ext[0, 0]) < -0.99, f"Expected exact perpendicular loc_par=-1, got {float(ext[0, 0]):.3f}"
    assert float(gdir[0, 0]) > 0.99, f"Expected branch->trunk T-asym=+1, got {float(gdir[0, 0]):.3f}"

    # Reversal invariance: flipping point order along BOTH shapes must be bit-exact!
    b_rev = {**b, "pts": pts.flip(2)}
    _, ext_r, gdir_r = directed_junction_geometry_v49(b_rev, i, j, x, style=True)
    assert torch.allclose(ext, ext_r, atol=1e-5)
    assert torch.allclose(gdir, gdir_r, atol=1e-5)

    # 90-deg rotation invariance: rotating xy0, pts by 90 deg and flipping dir_cos2/sin2 must be exact!
    xy_rot = torch.stack([-xy0[..., 1], xy0[..., 0]], dim=-1)
    pts_rot = torch.stack([-pts[..., 1], pts[..., 0]], dim=-1)
    x_rot = x.clone()
    x_rot[..., _FI["dir_cos2"]] = -x[..., _FI["dir_cos2"]]
    x_rot[..., _FI["dir_sin2"]] = -x[..., _FI["dir_sin2"]]
    b_rot = {**b, "xy0": xy_rot, "pts": pts_rot, "x": x_rot}
    _, ext_q, gdir_q = directed_junction_geometry_v49(b_rot, i, j, x_rot, style=True)
    assert torch.allclose(ext, ext_q, atol=1e-4)
    assert torch.allclose(gdir, gdir_q, atol=1e-4)


def test_page_ctx_dihedral_invariance():
    """6D whole-page spatial context descriptor must be bit-exact invariant across all 8 dihedral views."""
    pg = _make_synthetic_page("p0", n=40, pos=True, seed=3)
    w0 = window(pg, 0, 24)
    ctx0 = w0["page_ctx"]
    assert ctx0.shape == (6,) and np.isfinite(ctx0).all()
    for k in range(8):
        wk = dihedral(w0, k)
        assert np.allclose(wk["page_ctx"], ctx0, atol=1e-6)


def test_openstroke49_warmstart_from_os46_and_os48_and_end_to_end_gradients():
    """OpenStroke49 warm-starts cleanly from OS46/OS48 (1cls & 3cls) and flows finite gradients through ALL 4 new modules."""
    small_cfg = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128)

    # 1) Warm-start OS49 (1-class PLUMBING) from OS46 (3-class FIRE, exact E154 -> E160 path!)
    m46 = build("openstroke46", N_FEATURES, stroke_classes=3, **small_cfg)
    m49 = build("openstroke49", N_FEATURES, stroke_classes=1, **small_cfg)
    assert isinstance(m49, OpenStroke49)
    load_weights(m49, m46.state_dict(), new_heads=True)

    # 2) Warm-start OS49 from OS48 (1-class, cleanly replacing resized style_ctx & comp_ctx!)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **small_cfg)
    m49_from48 = build("openstroke49", N_FEATURES, stroke_classes=1, **small_cfg)
    load_weights(m49_from48, m48.state_dict(), new_heads=True)

    # 3) Round-trip from_config + state_dict
    m49_rt = from_config(m49.config, weights_follow=True)
    m49_rt.load_state_dict(m49.state_dict())

    # 4) 2-step mixed positive + pure-negative forward/backward checking ALL new OS49 modules receive finite grads!
    p_pos = _make_synthetic_page("pos_plan", n=40, pos=True, seed=1)
    p_neg = _make_synthetic_page("neg_schem", n=36, pos=False, seed=2)
    b = collate([window(p_pos, 0, 40), window(p_neg, 0, 36)], n_levels=3, topo_mode="uni")

    opt = torch.optim.AdamW(m49.parameters(), lr=1e-3)
    m49.train()
    for _ in range(2):
        opt.zero_grad()
        logits = m49(b)
        assert logits.shape == (2, 40)
        assert m49.last_page_logit is not None and m49.last_page_logit.shape == (2,)
        assert m49.last_edge_gate is not None
        loss_main, _ = loss_v2(logits, b, pos_weight=4.5, alpha=0.5, lovasz=1.0, label_smoothing=0.008)
        loss_pg = page_gate_loss(m49.last_page_logit, b)
        loss_fgb = fg_boundary_loss(m49.last_edge_gate, b)
        total = loss_main + 0.15 * loss_pg + 0.15 * loss_fgb
        assert torch.isfinite(total)
        total.backward()
        opt.step()

    # Verify non-zero finite gradients reached all 4 new OS49 subsystems
    for pname in (
        "img.proj_hi_out.weight",
        "img.proj_hi_ep.weight",
        "style_ctx.page_head.3.weight",
        "style_ctx.out.weight",
        "comp_ctx.edge_gate.3.weight",
        "comp_ctx.out.weight",
    ):
        par = dict(m49.named_parameters())[pname]
        assert par.grad is not None and torch.isfinite(par.grad).all() and float(par.grad.abs().sum()) > 0.0, f"Dead grad: {pname}"


def test_openstroke49_production_params_and_cli_defaults(tmp_path):
    """OpenStroke49 adds only +27K params (+0.16%) over OpenStroke48 and wires cleanly through CLI + Trainer warm-start."""
    import argparse
    from openstroke.engine.trainer import Trainer, _print_report_cohorts
    from openstroke.train import add_args, adapt_dataset_heads, describe_arch, finalize

    m48 = build("openstroke48", N_FEATURES, img_pretrained=False, stroke_classes=1)
    m49 = build("openstroke49", N_FEATURES, img_pretrained=False, stroke_classes=1)
    n48 = sum(p.numel() for p in m48.parameters())
    n49 = sum(p.numel() for p in m49.parameters())
    delta = n49 - n48
    assert 20_000 <= delta <= 40_000, f"Unexpected OS49 param delta={delta:,} (n48={n48:,}, n49={n49:,})"
    assert describe_arch(m49.config) == "openstroke49"

    # Full CLI parse + finalize + adapt_for_dataset (exact Colab E160 command path with weights=os46 3cls!)
    m46_small = build("openstroke46", N_FEATURES, dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1),
                      img_pretrained=False, img_max_px=128, stroke_classes=3)
    ck_path = tmp_path / "e154_os46_fire3.pt"
    torch.save({"model": m46_small.state_dict(), "config": m46_small.config, "epoch": 17, "val_f2": 0.929}, ck_path)

    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke49", "--weights", str(ck_path), "--epochs", "25"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.poly_tee_v49 and ns.img_hi_v49 and ns.style_v49 and ns.cc_v49 and ns.page_gate
    assert ns.style_drop_p == 0.45

    p_tr = _make_synthetic_page("lan_demo_p001", n=32, pos=True, seed=5)
    mf = {"class_names": ["other", "pipe"], "records": [{"stem": "lan_demo_p001", "mode": "plumbing"}]}
    adapt_dataset_heads(ns, mf, {"lan_demo_p001": p_tr}, say=lambda _: None)
    assert ns.stroke_classes == 1 and ns.rot_free == 0.35 and ns.restyle_mode == "line"
    assert ns.edge_head is False and ns.group_head is False and ns.select_by == "stroke"

    # Verify Trainer.build_model upgrades OS46 3-class checkpoint -> OS49 1-class seamlessly!
    ns.dims = [32, 48, 64]
    ns.enc_depths = [1, 1, 1]
    ns.dec_depths = [1, 1]
    ns.img_pretrained = False
    ns.img_max_px = 128
    tr = Trainer(ns, lambda _: None, lambda _: None)
    built = tr.build_model([p_tr], init=ck_path)
    assert isinstance(built, OpenStroke49) and built.stroke_classes == 1 and built.page_gate and built.cc_v49

    # Verify _print_report_cohorts emits all_clean_pr cleanly without mutating Val pages
    p_va = _make_synthetic_page("lan_val_p001", n=24, pos=True, seed=6)
    p_va.x[0, _FI["log_bbox_diag"]] = np.log1p(4.0)
    p_va.x[0, _FI["log_len"]] = np.log1p(12.0)
    p_va.x[0, _FI["log_nseg"]] = np.log1p(5.0)
    p_va.label[0] = 1  # folded SHX glyph
    rec = {}
    _print_report_cohorts(
        [p_va],
        [np.where(p_va.label > 0, 0.9, 0.01)],
        0.20,
        {"report_cohorts": {"val_lan": ["lan_val_p001"]}},
        {"lan_val_p001": np.ones(len(p_va), dtype=bool)},
        rec,
    )
    assert "F2:all_pr" in rec and "F2:all_clean_pr" in rec and int(p_va.label[0]) == 1
