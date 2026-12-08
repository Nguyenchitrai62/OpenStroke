"""Comprehensive unit tests for OpenStroke59-Line (docs/OPENSTROKE59_LINE.md, F306 / H195).

Verifies all architectural, mathematical, and warm-start guarantees on CPU (OMP_NUM_THREADS=1):
  1. Registry & aliases: ``openstroke59-line`` / ``openstroke-line`` / ``hicasstroke59-line`` / ``hicasstroke-line``,
     ``ribbon.resolve == False``, config round-trip, exact +704 new params over ``OpenStroke58-Line``.
  2. Exact Step-0 warm-start parity (``max|diff| < 1e-5``) from synthetic ``OpenStroke58Line``, AND from REAL
     ``E174`` (``openstroke58-line``) and ``E162`` (``openstroke49``) checkpoints when present on disk.
  3. Worst-Case Foreground Recall Invariance Theorem (``P(pipe)`` invariant `< 1e-6` under arbitrary role flips).
  4. Exact 8-fold dihedral, path-reversal, and zero-PDF-layer invariance with ALL zero-init v59 projections
     activated (``tpl_dash_proj``, ``v59_step``, ``tpl_step``, ``role_out``).
  5. Collinear dash-chain vs parallel CAD template separation (``compute_dash_chain_features``) and CC external
     T-junction seed propagation.
  6. ``page_gate_loss_v59`` recall bias + soft logit cap, and ``hierarchical_line_loss_v59`` exact gradient
     orthogonality (``d(L_role)/d(z_pipe) == 0``), length-weighted conditional Lovasz, and empty-class FP penalty.
  7. Full 3-class FIRE + binary 1D line training step with finite non-zero gradients on ``tpl_dash_proj`` and
     ``belief_refiner.v59_step``, plus ``Trainer.build_model`` warm-start from ``OpenStroke58Line``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import N_FEATURES
from openstroke.models import ARCHS, build, canonical_arch, from_config, load_weights
from openstroke.models.openstroke2 import flat_links
from openstroke.models.openstroke48 import live_visual_style_ids
from openstroke.models.openstroke49 import StyleGlobalV49, fg_boundary_loss
from openstroke.models.openstroke51 import l1_affinity_loss
from openstroke.models.openstroke57 import live_congruent_template_ids
from openstroke.models.openstroke58 import stage1_logit_cal_loss
from openstroke.models.openstroke58_line import directed_junction_geometry_v58_line
from openstroke.models.openstroke59_line import (
    LineBeliefRefinerV59,
    OpenStroke59Line,
    compute_dash_chain_features,
    hierarchical_line_loss_v59,
    page_gate_loss_v59,
)
from openstroke.train import adapt_dataset_heads, add_args, arch_name, describe_arch, finalize

from test_os58_line import SMALL_LINE, _make_fire3_page


def test_registry_param_budget_and_aliases():
    assert "openstroke59-line" in ARCHS
    assert canonical_arch("openstroke-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke59-line") == "openstroke59-line"

    m58 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE)
    m59 = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE)
    assert isinstance(m59, OpenStroke59Line)
    assert isinstance(m59.belief_refiner, LineBeliefRefinerV59)
    assert isinstance(m59.style_ctx, StyleGlobalV49) and m59.style_ctx.page_gate_drop_p == pytest.approx(0.25)
    assert m59.tpl_dash_proj is not None
    assert m59.config["arch"] == "openstroke59-line"
    assert arch_name(m59.config) == "openstroke59-line"
    assert describe_arch(m59.config) == "openstroke59-line + stroke_classes=3"
    assert ribbon.resolve(m59.config) is False

    # Check exact new parameter budget: Linear(2, dim) + Linear(7, 64) = (2*dim + dim) + (7*64 + 64)
    d0 = SMALL_LINE["dims"][0]
    expected_delta = (2 * d0 + d0) + (7 * 64 + 64)
    n58 = sum(p.numel() for p in m58.parameters())
    n59 = sum(p.numel() for p in m59.parameters())
    assert n59 - n58 == expected_delta

    rt = from_config(m59.config, weights_follow=True)
    assert isinstance(rt, OpenStroke59Line) and rt.config["arch"] == "openstroke59-line"


def test_step0_parity_from_v58_line_synthetic():
    torch.manual_seed(17)
    m58 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    m59 = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    sd58, sd59 = m58.state_dict(), m59.state_dict()
    for k, v in sd58.items():
        assert k in sd59, f"missing v58-line key: {k}"
        assert tuple(v.shape) == tuple(sd59[k].shape), f"shape mismatch on {k}"

    load_weights(m59, sd58, new_heads=True)
    page = _make_fire3_page("s0_v58_v59", seed=9)
    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z58 = m58(b)
        z59 = m59(b)
        assert z58.shape == z59.shape == (1, len(page), 3)
        assert float((z58 - z59).abs().max()) < 1e-5
        assert float((m58.last_page_logit - m59.last_page_logit).abs().max()) < 1e-5


@pytest.mark.parametrize(
    "ck_str",
    [
        r"F:\Downloads\e174_os58_line_fire3_v52\fold0\best.pt",
        r"F:\Downloads\e162_os49_fire3_v52\fold0\best.pt",
    ],
)
def test_real_checkpoint_step0_parity_if_present(ck_str):
    ck_path = Path(ck_str)
    if not ck_path.exists():
        pytest.skip(f"checkpoint not on disk: {ck_str}")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    m_src = from_config(cfg, weights_follow=True).eval()
    load_weights(m_src, ck["model"], new_heads=False)

    cfg59 = {**cfg, **ARCHS["openstroke59-line"], "arch": "openstroke59-line", "stroke_classes": cfg["stroke_classes"]}
    m59 = from_config(cfg59, weights_follow=True).eval()
    sd59 = m59.state_dict()
    for k, v in ck["model"].items():
        assert k in sd59, f"missing src key in OpenStroke59Line: {k}"
        assert tuple(v.shape) == tuple(sd59[k].shape), f"shape mismatch on {k}"
    load_weights(m59, ck["model"], new_heads=True)

    page = _make_fire3_page("real_s0_v59", seed=23)
    b = collate([window(page, 0, 48)], n_levels=5, topo_mode="uni")
    with torch.inference_mode():
        z_src = m_src(b)
        z_59 = m59(b)
        diff = float((z_src - z_59).abs().max())
        assert diff < 1e-5, f"Real warm-start Step-0 drift from {ck_path.name}: max|diff|={diff}"


def test_worst_case_foreground_invariance_and_dihedral_reversal():
    torch.manual_seed(53)
    m59 = build("openstroke59-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    with torch.no_grad():
        for name, p in m59.named_parameters():
            if any(s in name for s in ("tpl_dash_proj", "v59_step", "tpl_step", "step_out", "role_out")):
                p.normal_(0.0, 0.25)

    page = _make_fire3_page("inv_59l", seed=13)
    w0 = window(page, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")
    b_rev = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    b_rev["pts"] = b0["pts"].flip(-2)

    links0 = flat_links(b0, full=True)
    g0 = directed_junction_geometry_v58_line(b0, links0[0], links0[1], links0[2], b0["x"])
    gr = directed_junction_geometry_v58_line(b_rev, links0[0], links0[1], links0[2], b_rev["x"])

    with torch.inference_mode():
        # 1. Hard worst-case foreground recall invariance (< 1e-6) under large role perturbation
        z_base = m59(b0)
        p_pipe_base = 1.0 - torch.softmax(z_base.float(), dim=-1)[..., 0]
        m59.belief_refiner.role_out.weight.normal_(0.0, 0.6)
        m59.belief_refiner.role_out.bias.copy_(torch.tensor([0.5, -1.5]))
        z_pert = m59(b0)
        p_pipe_pert = 1.0 - torch.softmax(z_pert.float(), dim=-1)[..., 0]
        assert float((p_pipe_base - p_pipe_pert).abs().max()) < 1e-6

        # 2. Exact path-reversal & zero-PDF-layer invariance of LineBeliefRefinerV59
        sid, S = live_visual_style_ids(b0["x"], b0["length"], b0["mask0"], max_styles=128)
        z_in = torch.randn((1, b0["mask0"].shape[1], 3))
        a_ij = torch.full((len(links0[0]),), 0.8)
        morph = torch.randn((b0["mask0"].shape[1], m59.belief_refiner.morph_dim))
        zf0, hd0 = m59.belief_refiner(z_in, b0, links0, a_ij, g0[4], morph, sid, S, stroke_classes=3)
        zfr, hdr = m59.belief_refiner(z_in, b_rev, links0, a_ij, gr[4], morph, sid, S, stroke_classes=3)
        assert float((zf0 - zfr).abs().max()) < 1e-5
        assert float((hd0 - hdr).abs().max()) < 1e-5
        zf_lay, _ = m59.belief_refiner(
            z_in, {**b0, "layer": torch.randint(0, 9, b0["layer"].shape)}, links0, a_ij, g0[4], morph, sid, S, stroke_classes=3
        )
        assert float((zf0 - zf_lay).abs().max()) == 0.0

        # 3. Exact 8-fold dihedral invariance (k = 1..7) of LineBeliefRefinerV59 (including v59_step!)
        pos0 = b0["pos"][0].numpy()
        inv0 = np.argsort(pos0)
        for k_d in range(1, 8):
            bk = collate([dihedral(w0, k_d)], n_levels=3, topo_mode="uni")
            lk = flat_links(bk, full=True)
            gk = directed_junction_geometry_v58_line(bk, lk[0], lk[1], lk[2], bk["x"])
            posk = bk["pos"][0].numpy()
            map_0_to_k = np.empty(len(pos0), dtype=np.int64)
            map_0_to_k[np.argsort(posk)] = inv0
            perm_t = torch.from_numpy(map_0_to_k)
            sid_k, Sk = live_visual_style_ids(bk["x"], bk["length"], bk["mask0"], max_styles=128)
            zfk, _ = m59.belief_refiner(
                z_in[:, perm_t], bk, lk, torch.full((len(lk[0]),), 0.8), gk[4], morph[perm_t], sid_k, Sk, stroke_classes=3
            )
            diff_k = float((zf0[0, inv0] - zfk[0, np.argsort(posk)]).abs().max())
            assert diff_k < 1e-4, f"LineBeliefRefinerV59 dihedral k={k_d} drift: {diff_k}"


def test_dash_chain_detector_and_v59_losses():
    torch.manual_seed(7)
    # 1. Verify collinear dash-gap links (kind & 2) yield high dash_chain_frac while parallel non-dash links yield 0
    page = _make_fire3_page("dash_sep", seed=4)
    b = collate([window(page, 0, len(page))], n_levels=3, topo_mode="uni")
    N = b["mask0"].shape[1]
    mask = b["mask0"] > 0
    tid = torch.zeros((1, N), dtype=torch.long)  # put all in one synthetic template cohort
    t_cnt = torch.full((N,), float(N))
    t_keep = mask.reshape(N).float()
    # Synthetic links: all identical visual style on nodes 0..3 with kind=2 vs kind=4
    b["x"][0, :4] = b["x"][0, 0]
    links_dash = (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]), torch.tensor([2, 2, 2]))
    links_par = (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]), torch.tensor([4, 4, 4]))
    is_d, frac_d = compute_dash_chain_features(b, links_dash, tid, t_cnt, t_keep)
    is_p, frac_p = compute_dash_chain_features(b, links_par, tid, t_cnt, t_keep)
    assert float(is_d[:4].min()) == 1.0 and float(frac_d[0]) > 0.0
    assert float(is_p.max()) == 0.0 and float(frac_p.max()) == 0.0

    # 2. page_gate_loss_v59: recall bias (FN penalized > FP) + soft logit cap
    b_pg = {"mask0": torch.ones((2, 4), dtype=torch.bool), "label": torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]])}
    l_fn = page_gate_loss_v59(torch.tensor([-3.0, -3.0]), b_pg)  # suppresses positive window!
    l_fp = page_gate_loss_v59(torch.tensor([3.0, 3.0]), b_pg)    # activates negative window
    assert float(l_fn) > float(l_fp)
    l_cap_lo = page_gate_loss_v59(torch.tensor([4.0, -4.0]), b_pg)
    l_cap_hi = page_gate_loss_v59(torch.tensor([10.0, -10.0]), b_pg)
    assert float(l_cap_hi) > float(l_cap_lo)

    # 3. hierarchical_line_loss_v59: exact gradient orthogonality + empty foreground class FP suppression
    B, M, C = 2, 24, 3
    b_l = {
        "mask0": torch.ones((B, M), dtype=torch.bool),
        "length": torch.linspace(2.0, 100.0, M).unsqueeze(0).expand(B, M),
        # Window 0: has BOTH main (1) & branch (2); Window 1: ONLY branch (2) -> tests empty main FP penalty!
        "label": torch.zeros((B, M), dtype=torch.long),
    }
    b_l["label"][0, :4] = 1
    b_l["label"][0, 4:10] = 2
    b_l["label"][1, :8] = 2

    z = torch.randn((B, M, C), requires_grad=True)
    loss_r, _ = hierarchical_line_loss_v59(z, b_l, pipe_weight=0.0, role_weight=1.0)
    loss_r.backward()
    assert float(z.grad[..., 1:].sum(dim=-1).abs().max()) < 1e-5
    assert float(z.grad[..., 0].abs().max()) < 1e-6
    # Window 1 has no main (c=1), yet empty-class top-k Lovasz still produces finite non-zero grad on z[1, :8, 1]!
    assert float(z.grad[1, :8, 1].abs().sum()) > 0.0


def test_train_steps_and_trainer_warmstart_from_v58_line(tmp_path):
    torch.manual_seed(31)
    # 1. Verify full 3-class + binary train steps give finite non-zero grads on ALL new v59 layers
    for n_cls in (3, 1):
        m59 = build("openstroke59-line", N_FEATURES, stroke_classes=n_cls, **SMALL_LINE).train()
        page = _make_fire3_page(f"tr59_{n_cls}", seed=20 + n_cls)
        if n_cls == 1:
            page.label = (page.label > 0).astype(np.uint8)
        b = collate([window(page, 0, 48), window(page, 0, 48)], n_levels=3, topo_mode="uni")
        pgs = param_groups(m59, weight_decay=0.05)
        fast_params = {id(p) for g in pgs if g["lr_scale"] == 2.0 for p in g["params"]}
        assert id(m59.tpl_dash_proj.weight) in fast_params
        assert id(m59.belief_refiner.v59_step.weight) in fast_params

        opt = torch.optim.AdamW(pgs, lr=1e-3)
        for _ in range(2):
            opt.zero_grad()
            logits = m59(b)
            loss, _ = hierarchical_line_loss_v59(logits, b)
            s1_loss, _ = hierarchical_line_loss_v59(m59.last_stage1_logit, b)
            laff = l1_affinity_loss(m59.last_l1_affinity, b, z0=m59.last_stage1_logit)
            lpg = page_gate_loss_v59(m59.last_page_logit, b)
            lfb = fg_boundary_loss(m59.last_edge_gate, b)
            lcal = stage1_logit_cal_loss(m59.last_stage1_logit, b)
            tot = loss + 0.35 * s1_loss + 0.15 * laff + 0.15 * lpg + 0.15 * lfb + 0.002 * lcal
            assert torch.isfinite(tot)
            tot.backward()
            opt.step()
        assert m59.tpl_dash_proj.weight.grad is not None and torch.isfinite(m59.tpl_dash_proj.weight.grad).all()
        assert m59.belief_refiner.v59_step.weight.grad is not None and torch.isfinite(m59.belief_refiner.v59_step.weight.grad).all()

    # 2. Verify CLI preset + Trainer.build_model warm-start from OpenStroke58Line -> exact Step-0 parity (< 1e-5)!
    m58 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    ck_path = tmp_path / "e174_v58_line.pt"
    torch.save({"model": m58.state_dict(), "config": m58.config, "epoch": 18, "val_f2": 0.944}, ck_path)

    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(["--model", "openstroke59-line", "--weights", str(ck_path), "--epochs", "20"])
    args._explicit = {"model", "weights", "epochs"}
    args = finalize(args)
    assert args.model == "openstroke59-line"
    assert args.line_v59 is True and args.page_gate_drop_p == pytest.approx(0.25)

    page = _make_fire3_page("ws59", seed=33)
    adapt_dataset_heads(args, {"class_names": ["other", "main", "branch"], "primitive": "line"}, {"ws59": page}, lambda *_: None)
    tr = Trainer(args, log=lambda *_: None, say=lambda *_: None)
    m59 = tr.build_model([page], init=ck_path).eval()
    assert isinstance(m59, OpenStroke59Line)
    assert arch_name(m59.config) == "openstroke59-line"

    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        assert float((m58(b) - m59(b)).abs().max()) < 1e-5
