"""Comprehensive unit tests for OpenStroke60-Line (docs/OPENSTROKE60_LINE.md, F307-F308 / H196).

Verifies all architectural, loss, data, EMA warm-start, and parity guarantees on CPU (OMP_NUM_THREADS=1):
  1. Registry, aliases (``openstroke60-line`` / ``openstroke-line`` / ``hicasstroke60-line``), ``+0`` new params
     over ``OpenStroke59-Line``, ``ribbon.resolve == False``, config round-trip.
  2. Exact Step-0 warm-start parity (``max|diff| < 1e-5``) from synthetic ``OpenStroke59Line`` AND from REAL
     ``E175/fold0/last.pt`` (EMA!) and ``E175/fold0/best.pt`` checkpoints when present on disk.
  3. ``Trainer.build_model`` EMA preference when warm-starting from ``last.pt`` (loads ``ck['ema']['module']``
     instead of noisy raw ``ck['model']``).
  4. ``l1_affinity_loss_v60`` stratified balance proof: even under 100:1 ``cross_l1`` negative imbalance,
     cross-style positive T-junctions receive strong gradient (no ``same_l1 == 0 => 0.15`` collapse!).
  5. ``stage1_logit_cal_loss_v60`` exact log-odds ceiling proof: penalizes ``z0 = [+5, -5, -5]`` (``b0 = -9.31``)
     where legacy ``stage1_logit_cal_loss`` returned ``0.0``, while keeping ``|b0| <= 5`` & ``|u| <= 5`` at ``0.0``.
  6. ``inject_neg_dims_and_frames`` Family C structural column-grid generation (220-880 pt orthogonal grids,
     ``label = 0``, ``kind = 4 | 16`` grid crossings, finite features).
  7. Full 3-class FIRE & binary training steps with ``LineBeliefRefinerV60`` partial-seed pure-BG template spikes
     + worst-case foreground invariance (< 1e-6).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.data import collate, inject_neg_dims_and_frames, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, canonical_arch, from_config, load_weights
from openstroke.models.openstroke49 import fg_boundary_loss
from openstroke.models.openstroke58 import stage1_logit_cal_loss
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59, page_gate_loss_v59
from openstroke.models.openstroke60_line import (
    LineBeliefRefinerV60,
    OpenStroke60Line,
    l1_affinity_loss_v60,
    stage1_logit_cal_loss_v60,
)
from openstroke.train import adapt_dataset_heads, add_args, arch_name, describe_arch, finalize

from test_os58_line import SMALL_LINE, _make_fire3_page


def test_registry_zero_param_delta_and_aliases():
    assert "openstroke60-line" in ARCHS
    assert canonical_arch("openstroke-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke60-line") == "openstroke60-line"

    m59 = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE)
    m60 = build("openstroke-line", N_FEATURES, stroke_classes=3, **SMALL_LINE)
    assert isinstance(m60, OpenStroke60Line)
    assert isinstance(m60.belief_refiner, LineBeliefRefinerV60)
    assert m60.config["arch"] == "openstroke60-line"
    assert arch_name(m60.config) == "openstroke60-line"
    assert describe_arch(m60.config) == "openstroke60-line + stroke_classes=3"
    assert ribbon.resolve(m60.config) is False

    # Exact +0 new parameter delta over OpenStroke59-Line!
    n59 = sum(p.numel() for p in m59.parameters())
    n60 = sum(p.numel() for p in m60.parameters())
    assert n60 == n59

    rt = from_config(m60.config, weights_follow=True)
    assert isinstance(rt, OpenStroke60Line) and rt.config["arch"] == "openstroke60-line"


@pytest.mark.parametrize(
    "ck_str",
    [
        r"F:\Downloads\e175_os59_line_fire3_v5\fold0\last.pt",
        r"F:\Downloads\e175_os59_line_fire3_v5\fold0\best.pt",
    ],
)
def test_real_e175_checkpoint_step0_parity_if_present(ck_str):
    ck_path = Path(ck_str)
    if not ck_path.exists():
        pytest.skip(f"checkpoint not on disk: {ck_str}")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = (ck.get("ema") or {}).get("module") or ck["model"]
    cfg = dict(ck["config"])
    m59 = from_config(cfg, weights_follow=True).eval()
    load_weights(m59, sd, new_heads=False)

    cfg60 = {**cfg, **ARCHS["openstroke60-line"], "arch": "openstroke60-line", "stroke_classes": cfg["stroke_classes"]}
    m60 = from_config(cfg60, weights_follow=True).eval()
    load_weights(m60, sd, new_heads=True)

    page = _make_fire3_page("real_s0_v60", seed=29)
    b = collate([window(page, 0, 48)], n_levels=5, topo_mode="uni")
    with torch.inference_mode():
        diff = float((m59(b) - m60(b)).abs().max())
        assert diff < 1e-5, f"Real warm-start Step-0 drift from {ck_path.name}: max|diff|={diff}"


def test_l1_affinity_loss_v60_stratified_cross_style_gradient():
    # Construct 100:1 cross-style imbalance:
    #   same_l1:  10 pos, 10 neg
    #   cross_l1:  1 pos (edge 20!), 100 neg (edges 21..120)
    B, N = 1, 130
    label = torch.zeros((B, N), dtype=torch.long)
    label[0, :15] = 1  # nodes 0..14 are true pipes; 15..129 are background
    mask = torch.ones((B, N), dtype=torch.bool)
    b = {"mask0": mask, "label": label, "x": torch.zeros((B, N, 4))}

    i_list, j_list, sl1_list = [], [], []
    # 10 same_l1 pos + 10 same_l1 neg
    for k in range(10):
        i_list.append(k); j_list.append(k + 1); sl1_list.append(True)
    for k in range(10):
        i_list.append(k); j_list.append(20 + k); sl1_list.append(True)
    # 1 cross_l1 pos (0 <-> 14) + 100 cross_l1 neg (0 <-> 30..129)
    i_list.append(0); j_list.append(14); sl1_list.append(False)
    for k in range(100):
        i_list.append(0); j_list.append(30 + k); sl1_list.append(False)

    i0 = torch.tensor(i_list, dtype=torch.long)
    j0 = torch.tensor(j_list, dtype=torch.long)
    sl1 = torch.tensor(sl1_list, dtype=torch.bool)
    isep = torch.ones_like(sl1)

    # Simulate collapsed affinity: same_l1=+2.0, cross_l1=-2.0 (a_ij = 0.12)
    aff_logit = torch.where(sl1, torch.full((len(i0),), 2.0), torch.full((len(i0),), -2.0)).requires_grad_(True)
    loss = l1_affinity_loss_v60((aff_logit, i0, j0, sl1, isep), b)
    assert torch.isfinite(loss)
    loss.backward()
    # The single cross_l1 positive edge (idx=20) MUST receive strong negative gradient (pushing logit UP!)
    # magnitude ~ 0.45 * 0.5 * (1 - sigmoid(-2)) ~ 0.20 (vs ~0.008 in unstratified v51!)
    g_cross_pos = float(aff_logit.grad[20])
    assert g_cross_pos < -0.15, f"cross_l1 positive edge starved: grad={g_cross_pos}"


def test_stage1_logit_cal_loss_v60_catches_multiclass_leak():
    B, N, C = 1, 8, 3
    b = {"mask0": torch.ones((B, N), dtype=torch.bool), "x": torch.zeros((B, N, 4))}

    # Case 1: z0 = [+5, -5, -5] -> legacy stage1_logit_cal_loss is 0.0, yet b0 = -9.31! v60 MUST penalize strongly!
    z_leak = torch.tensor([[[5.0, -5.0, -5.0]] * N])
    assert float(stage1_logit_cal_loss(z_leak, b, margin=5.0)) == 0.0
    assert float(stage1_logit_cal_loss_v60(z_leak, b, margin=5.0)) > 15.0

    # Case 2: well-calibrated z0 = [+2.0, -2.0, -2.0] -> b0 = -3.31, spread = 0, |mean| = 0.67 -> EXACTLY 0.0 penalty!
    z_ok = torch.tensor([[[2.0, -2.0, -2.0]] * N])
    assert float(stage1_logit_cal_loss_v60(z_ok, b, margin=5.0)) == 0.0

    # Case 3: extreme role spread z0 = [0, +4.0, -4.0] -> u_spread = 8.0 > 5.0 -> penalized!
    z_role = torch.tensor([[[0.0, 4.0, -4.0]] * N])
    assert float(stage1_logit_cal_loss_v60(z_role, b, margin=5.0)) > 4.0


def test_neg_dims_family_c_structural_grid_and_ema_warmstart(tmp_path):
    # 1. Verify Family C structural column-grid is generated in inject_neg_dims_and_frames with long >=200pt lines & label=0
    page = _make_fire3_page("grid_aug", seed=17)
    w = window(page, 0, len(page))
    n0 = len(w["x"])
    saw_long_grid = False
    for seed in range(12):
        w_aug = inject_neg_dims_and_frames(w, np.random.default_rng(seed))
        assert np.isfinite(w_aug["x"]).all()
        assert (w_aug["label"][n0:] == 0).all()
        if (w_aug["length"][n0:] >= 200.0).sum() >= 6:
            saw_long_grid = True
            break
    assert saw_long_grid, "Family C structural column-grid (>=200pt lines) was not triggered across 12 seeds"

    # 2. Verify Trainer.build_model prefers EMA weights when warm-starting from last.pt!
    torch.manual_seed(41)
    m59_raw = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    torch.manual_seed(42)
    m59_ema = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()

    last_pt = tmp_path / "last.pt"
    torch.save({
        "model": m59_raw.state_dict(),
        "ema": {"module": m59_ema.state_dict(), "updates": 3000},
        "config": m59_raw.config,
        "epoch": 14,
        "val_f2": 0.953,
    }, last_pt)

    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(["--model", "openstroke60-line", "--weights", str(last_pt), "--epochs", "20"])
    args._explicit = {"model", "weights", "epochs"}
    args = finalize(args)
    assert args.model == "openstroke60-line" and args.line_v60 is True

    adapt_dataset_heads(args, {"class_names": ["other", "main", "branch"], "primitive": "line"}, {"grid_aug": page}, lambda *_: None)
    tr = Trainer(args, log=lambda *_: None, say=lambda *_: None)
    m60 = tr.build_model([page], init=last_pt).eval()
    assert isinstance(m60, OpenStroke60Line)

    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        # MUST match EMA weights (< 1e-5), NOT noisy raw weights!
        assert float((m59_ema(b) - m60(b)).abs().max()) < 1e-5
        assert float((m59_raw(b) - m60(b)).abs().max()) > 1e-3


def test_v60_train_steps_and_worst_case_invariance():
    torch.manual_seed(61)
    for n_cls in (3, 1):
        m60 = build("openstroke60-line", N_FEATURES, stroke_classes=n_cls, **SMALL_LINE).train()
        page = _make_fire3_page(f"tr60_{n_cls}", seed=50 + n_cls)
        if n_cls == 1:
            page.label = (page.label > 0).astype(np.uint8)
        b = collate([window(page, 0, 48), window(page, 0, 48)], n_levels=3, topo_mode="uni")
        opt = torch.optim.AdamW(param_groups(m60, weight_decay=0.05), lr=1e-3)
        for _ in range(3):
            opt.zero_grad()
            logits = m60(b)
            loss, _ = hierarchical_line_loss_v59(logits, b)
            s1_loss, _ = hierarchical_line_loss_v59(m60.last_stage1_logit, b)
            laff = l1_affinity_loss_v60(m60.last_l1_affinity, b, z0=m60.last_stage1_logit)
            lpg = page_gate_loss_v59(m60.last_page_logit, b)
            lfb = fg_boundary_loss(m60.last_edge_gate, b)
            lcal = stage1_logit_cal_loss_v60(m60.last_stage1_logit, b)
            tot = loss + 0.35 * s1_loss + 0.25 * laff + 0.15 * lpg + 0.15 * lfb + 0.01 * lcal
            assert torch.isfinite(tot)
            tot.backward()
            opt.step()

    # Worst-case foreground recall invariance (< 1e-6)
    m60 = build("openstroke60-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    page = _make_fire3_page("inv60", seed=7)
    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        p0 = 1.0 - torch.softmax(m60(b).float(), dim=-1)[..., 0]
        m60.belief_refiner.role_out.weight.normal_(0.0, 0.7)
        m60.belief_refiner.role_out.bias.copy_(torch.tensor([1.0, -1.0]))
        p1 = 1.0 - torch.softmax(m60(b).float(), dim=-1)[..., 0]
        assert float((p0 - p1).abs().max()) < 1e-6
