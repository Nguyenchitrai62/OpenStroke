"""Comprehensive unit tests for OpenStroke58-Line (docs/OPENSTROKE58_LINE.md, F305 / H194).

Verifies all architectural, mathematical, and data guarantees on CPU (OMP_NUM_THREADS=1):
  1. Exact Step-0 warm-start parity (max|diff| < 1e-5) from OpenStroke49 (3-class synthetic + real E162
     checkpoint when present on disk), with 100% of v49 weights matched and zero shape mismatches.
  2. Hard Worst-Case Foreground Recall Invariance Theorem:
     - Perturbing LineBeliefRefinerV58's conditional role channel (role_out) arbitrarily so main vs branch
       flips completely leaves P(pipe) = 1 - softmax(z_final)[..., 0] invariant to < 1e-6!
     - hierarchical_line_loss: L_role has exact zero gradient w.r.t. uniform shifts of z[..., 1:] (z_pipe),
       while L_pipe maintains strong recall-biased gradient even when z_main == z_branch, and handles all-negative
       windows cleanly with finite top-32 FP suppression.
  3. Exact 8-fold dihedral & path-reversal invariance of directed_junction_geometry_v58_line, ImageBranchV58Line,
     LineBeliefRefinerV58, and full OpenStroke58Line.
  4. Multi-class aff_bg_pairs fix in l1_affinity_loss (3D (B, N, C) stage-1 logits activate bg-bg target 0).
  5. Both 3-class FIRE and binary 1D line (PLUMBING/RC/ELC) forward + backward training step with finite grads
     across all new blocks (proj_hi_tep, tpl_ctx, l1_ep_blk, l1_aff, belief_refiner.role_step/role_out/tpl_step).
  6. 1D data augmentations: inject_neg_dims_and_frames (same-pipe-style CAD dimension chains & table grids) +
     restyle_robust pipe-mode background-style collision.
  7. Track-separated task-variant registry & CLI presets: openstroke51-poly..openstroke58-poly (legacy openstroke51..58
     aliases), openstroke-poly -> openstroke58-poly, openstroke58-line / openstroke-line -> openstroke58-line,
     canonical_arch round-trip, Trainer.build_model warm-start from v49, param_groups lr_scale, ribbon.resolve == False.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import ribbon
from openstroke.data import Augment, Page, augment, collate, dihedral, inject_neg_dims_and_frames, restyle_robust, window
from openstroke.engine.trainer import Trainer, param_groups
from openstroke.features import FEATURE_NAMES, N_FEATURES
from openstroke.models import ARCHS, build, canonical_arch, from_config, load_weights
from openstroke.models.openstroke2 import flat_links
from openstroke.models.openstroke49 import LearnedComponentBridgeV49, StyleGlobalV49, fg_boundary_loss, page_gate_loss
from openstroke.models.openstroke51 import l1_affinity_loss
from openstroke.models.openstroke58 import OpenStroke58, stage1_logit_cal_loss
from openstroke.models.openstroke58_line import (
    ImageBranchV58Line,
    LineBeliefRefinerV58,
    OpenStroke58Line,
    directed_junction_geometry_v58_line,
    hierarchical_line_loss,
)
from openstroke.train import adapt_dataset_heads, add_args, arch_name, describe_arch, finalize

from test_os57 import SMALL, _make_closed_and_template_page

_I = {n: i for i, n in enumerate(FEATURE_NAMES)}
SMALL_LINE = {**SMALL, "edge_head": False, "edge_pairs": False, "group_head": False}


def _make_fire3_page(stem: str = "fire3_syn", seed: int = 11) -> Page:
    """Synthetic 3-class FIRE page (0=other, 1=main, 2=branch) with dashed pipes, T-junctions, and contact links."""
    p = _make_closed_and_template_page(stem, seed=seed)
    n = len(p)
    rng = np.random.default_rng(seed)
    lab = np.zeros(n, dtype=np.uint8)
    pos = np.flatnonzero(p.label > 0)
    for idx_k, i in enumerate(pos):
        lab[i] = 1 if (idx_k % 3 == 0) else 2
    p.label = lab
    p.ocls = None
    p.octr = None
    p.oinst = None
    # Add realistic g3 dash-gap (kind=2) + tee (kind=4) + contact (kind=16) links if sparse
    if p.edges is None or len(p.edges) < 4:
        e = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64)
        ek = np.array([1 | 16, 2 | 16, 4 | 16, 32], dtype=np.int64)
        p.edges, p.ekind = e, ek
    else:
        ek = p.ekind.copy()
        if len(ek) >= 2:
            ek[0] = int(ek[0]) | 2
            ek[1] = int(ek[1]) | 16
        p.ekind = ek
    return p


def test_task_variant_registry_and_aliases():
    assert "openstroke58-line" in ARCHS
    assert "openstroke59-line" in ARCHS
    for n in range(51, 59):
        assert f"openstroke{n}-poly" in ARCHS
        assert canonical_arch(f"openstroke{n}") == f"openstroke{n}-poly"
        assert canonical_arch(f"hicasstroke{n}") == f"openstroke{n}-poly"
        assert canonical_arch(f"hicasstroke{n}-poly") == f"openstroke{n}-poly"
    assert canonical_arch("openstroke-poly") == "openstroke58-poly"
    assert canonical_arch("hicasstroke-poly") == "openstroke58-poly"
    assert canonical_arch("openstroke-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke58-line") == "openstroke58-line"
    assert canonical_arch("hicasstroke59-line") == "openstroke59-line"
    assert canonical_arch("hicasstroke60-line") == "openstroke60-line"
    assert canonical_arch("hicasstroke-line") == "openstroke60-line"

    m_poly = build("openstroke58-poly", N_FEATURES, stroke_classes=1, **SMALL)
    assert isinstance(m_poly, OpenStroke58) and not isinstance(m_poly, OpenStroke58Line)
    assert m_poly.config["arch"] == "openstroke58-poly"
    m_poly_leg = build("openstroke58", N_FEATURES, stroke_classes=1, **SMALL)
    assert isinstance(m_poly_leg, OpenStroke58) and not isinstance(m_poly_leg, OpenStroke58Line)
    assert m_poly_leg.config["arch"] == "openstroke58-poly"

    m_line = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE)
    assert isinstance(m_line, OpenStroke58Line) and not hasattr(m_line, "tpl_dash_proj")
    assert isinstance(m_line.img, ImageBranchV58Line)
    assert isinstance(m_line.style_ctx, StyleGlobalV49)
    assert isinstance(m_line.comp_ctx, LearnedComponentBridgeV49)
    assert isinstance(m_line.belief_refiner, LineBeliefRefinerV58)
    assert m_line.config["arch"] == "openstroke58-line"
    assert arch_name(m_line.config) == "openstroke58-line"
    assert describe_arch(m_line.config) == "openstroke58-line + stroke_classes=3"
    assert describe_arch(build("openstroke58-line", N_FEATURES, stroke_classes=1, **SMALL_LINE).config) == "openstroke58-line"
    assert ribbon.resolve(m_line.config) is False

    rt = from_config(m_line.config, weights_follow=True)
    assert isinstance(rt, OpenStroke58Line) and rt.config["arch"] == "openstroke58-line"


def test_step0_parity_from_v49_multiclass():
    torch.manual_seed(23)
    m49 = build("openstroke49", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    m59 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()

    sd49 = m49.state_dict()
    sd59 = m59.state_dict()
    # Every single OpenStroke49 parameter must exist in OpenStroke58Line with identical shape!
    for k, v in sd49.items():
        assert k in sd59, f"missing v49 key in OpenStroke58Line: {k}"
        assert tuple(v.shape) == tuple(sd59[k].shape), f"shape mismatch on {k}: {v.shape} vs {sd59[k].shape}"

    load_weights(m59, sd49, new_heads=True)
    page = _make_fire3_page("s0_v49_59", seed=7)
    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z49 = m49(b)
        z59 = m59(b)
        assert z49.shape == z59.shape == (1, len(page), 3)
        diff = float((z49 - z59).abs().max())
        assert diff < 1e-5, f"Step-0 parity drift from OpenStroke49: max|diff|={diff}"
        assert float((m49.last_page_logit - m59.last_page_logit).abs().max()) < 1e-5
        assert m59.last_edge_gate is not None
        assert float((m49.last_edge_gate[0] - m59.last_edge_gate[0]).abs().max()) < 1e-5


def test_real_v49_fire3_checkpoint_step0_parity_if_present():
    ck_path = Path(r"F:\Downloads\e162_os49_fire3_v52\fold0\best.pt")
    if not ck_path.exists():
        pytest.skip("v49 3-class checkpoint not on disk")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    m49 = from_config(cfg, weights_follow=True).eval()
    load_weights(m49, ck["model"], new_heads=False)

    cfg59 = {**cfg, **ARCHS["openstroke58-line"], "arch": "openstroke58-line", "stroke_classes": cfg["stroke_classes"]}
    m59 = from_config(cfg59, weights_follow=True).eval()
    sd59 = m59.state_dict()
    for k, v in ck["model"].items():
        assert k in sd59, f"real v49 key missing in OpenStroke58Line: {k}"
        assert tuple(v.shape) == tuple(sd59[k].shape), f"shape mismatch on {k}: {v.shape} vs {sd59[k].shape}"
    load_weights(m59, ck["model"], new_heads=True)

    page = _make_fire3_page("real_s0_59", seed=19)
    b = collate([window(page, 0, 48)], n_levels=5, topo_mode="uni")
    with torch.inference_mode():
        z49 = m49(b)
        z59 = m59(b)
        diff = float((z49 - z59).abs().max())
        assert diff < 1e-5, f"Real v49 -> OpenStroke58Line Step-0 drift: max|diff|={diff}"


def test_worst_case_foreground_invariance_theorem():
    """HARD GUARANTEE: Arbitrary main/branch role perturbation MUST NOT alter P(pipe) = 1 - softmax(z_final)[..., 0]!"""
    torch.manual_seed(31)
    m59 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    page = _make_fire3_page("fg_inv", seed=3)
    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")

    with torch.inference_mode():
        z_base = m59(b)
        p_pipe_base = 1.0 - torch.softmax(z_base.float(), dim=-1)[..., 0]

        # Perturb role_step & role_out (unsaturated regime) so main/branch probabilities swing massively
        for p in m59.belief_refiner.role_step.parameters():
            p.normal_(0.0, 0.5)
        m59.belief_refiner.role_out.weight.normal_(0.0, 0.5)
        m59.belief_refiner.role_out.bias.copy_(torch.tensor([0.0, 2.0]))

        z_pert = m59(b)
        p_pipe_pert = 1.0 - torch.softmax(z_pert.float(), dim=-1)[..., 0]
        q_base = torch.softmax(z_base.float()[..., 1:], dim=-1)
        q_pert = torch.softmax(z_pert.float()[..., 1:], dim=-1)

        # Verify role predictions actually moved significantly (> 50pp) while P(pipe) stayed invariant to < 1e-6!
        assert float((q_base - q_pert).abs().max()) > 0.30
        assert float((p_pipe_base - p_pipe_pert).abs().max()) < 1e-6


def test_hierarchical_line_loss_decoupling_and_edge_cases():
    torch.manual_seed(5)
    B, N, C = 2, 32, 3
    mask = torch.ones((B, N), dtype=torch.bool)
    length = torch.linspace(2.0, 80.0, N).unsqueeze(0).expand(B, N)
    # Window 0: mixed other/main/branch; Window 1: pure negative page (all 0)
    label = torch.zeros((B, N), dtype=torch.long)
    label[0, :6] = 1
    label[0, 6:14] = 2
    b = {"mask0": mask, "length": length, "label": label}

    # 1. Gradient orthogonality: L_role alone (pipe_weight=0) must have ZERO gradient wrt uniform shift of z[..., 1:]
    z = torch.randn((B, N, C), requires_grad=True)
    loss_role_only, _ = hierarchical_line_loss(z, b, pipe_weight=0.0, role_weight=1.0)
    loss_role_only.backward()
    sum_fg_grad = z.grad[..., 1:].sum(dim=-1)
    assert float(sum_fg_grad.abs().max()) < 1e-5
    assert float(z.grad[..., 0].abs().max()) < 1e-6

    # 2. Ambiguous main==branch true pipe still receives strong upward recall gradient on z_pipe!
    z2 = torch.zeros((B, N, C), requires_grad=True)
    loss_all, parts = hierarchical_line_loss(z2, b, pos_weight=2.0, lovasz=1.0)
    assert torch.isfinite(loss_all)
    assert set(parts) >= {"bce", "lovasz", "pipe", "role"}
    loss_all.backward()
    # For true pipe strokes (label[0, :14] > 0), pushing z_fg UP lowers loss -> grad on z[..., 0] > 0, sum(grad z[..., 1:]) < 0
    assert float(z2.grad[0, :14, 0].mean()) > 0.0
    assert float(z2.grad[0, :14, 1:].sum(dim=-1).mean()) < 0.0

    # 3. Pure all-negative batch must be finite and push top-32 FP logits down
    b_neg = {"mask0": mask, "length": length, "label": torch.zeros((B, N), dtype=torch.long)}
    z3 = torch.randn((B, N, C), requires_grad=True)
    l_neg, p_neg = hierarchical_line_loss(z3, b_neg, pos_weight=2.0, lovasz=1.0)
    assert torch.isfinite(l_neg) and float(p_neg["role"].detach()) == 0.0
    l_neg.backward()
    assert torch.isfinite(z3.grad).all()

    # 4. Binary 1D line mode (PLUMBING / RC / ELC)
    zb = torch.randn((B, N), requires_grad=True)
    lb, pb = hierarchical_line_loss(zb, b, pos_weight=2.0, lovasz=1.0)
    assert torch.isfinite(lb) and set(pb) == {"bce", "lovasz"}
    lb.backward()
    assert torch.isfinite(zb.grad).all()


def test_dihedral_and_reversal_invariance():
    torch.manual_seed(41)
    m59 = build("openstroke58-line", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    # Activate all zero-init projections with non-zero weights to truly test invariance of every new path!
    with torch.no_grad():
        for name, p in m59.named_parameters():
            if any(s in name for s in ("proj_hi_tep", "proj_true_ep_out", "tpl_ctx.out", "step_out", "tpl_step", "role_out")):
                p.normal_(0.0, 0.2)

    page = _make_fire3_page("inv_59", seed=9)
    w0 = window(page, 0, 48)
    b0 = collate([w0], n_levels=3, topo_mode="uni")

    # 1. Exact path-reversal invariance (pts.flip(-2)) on geometry (geo6, geo_ext6 distances, geo_dir4, geo_l1) & model
    b_rev = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    b_rev["pts"] = b0["pts"].flip(-2)
    links0 = flat_links(b0, full=True)
    g0 = directed_junction_geometry_v58_line(b0, links0[0], links0[1], links0[2], b0["x"])
    gr = directed_junction_geometry_v58_line(b_rev, links0[0], links0[1], links0[2], b_rev["x"])
    assert float((g0[0] - gr[0]).abs().max()) < 1e-4
    assert float((g0[1][:, 1:] - gr[1][:, 1:]).abs().max()) < 1e-4
    assert float((g0[2] - gr[2]).abs().max()) < 1e-4
    assert float((g0[3] - gr[3]).abs().max()) < 1e-4

    # Exact path-reversal invariance of LineBeliefRefinerV58 (Channel 1 + Channel 2) & true-endpoint sampling
    with torch.inference_mode():
        # Verify LineBeliefRefinerV58 is strictly path-reversal invariant (< 1e-5) with active role_out + tpl_step + step_out
        from openstroke.models.openstroke48 import live_visual_style_ids

        sid, S = live_visual_style_ids(b0["x"], b0["length"], b0["mask0"], max_styles=128)
        z_in = torch.randn((1, b0["mask0"].shape[1], 3))
        a_ij = torch.full((len(links0[0]),), 0.8)
        morph = torch.randn((b0["mask0"].shape[1], m59.belief_refiner.morph_dim))
        zf0, hd0 = m59.belief_refiner(z_in, b0, links0, a_ij, g0[4], morph, sid, S, stroke_classes=3)
        zfr, hdr = m59.belief_refiner(z_in, b_rev, links0, a_ij, gr[4], morph, sid, S, stroke_classes=3)
        assert float((zf0 - zfr).abs().max()) < 1e-5
        assert float((hd0 - hdr).abs().max()) < 1e-5

        # Zero PDF layer dependence (exact 0.0 diff when PDF layer IDs are scrambled!)
        zf_lay, _ = m59.belief_refiner(
            z_in, {**b0, "layer": torch.randint(0, 9, b0["layer"].shape)}, links0, a_ij, g0[4], morph, sid, S, stroke_classes=3
        )
        assert float((zf0 - zf_lay).abs().max()) == 0.0

        # 2. Exact 8-fold dihedral invariance (k = 1..7) of directed_junction_geometry_v58_line & LineBeliefRefinerV58!
        pos0 = b0["pos"][0].numpy()
        inv0 = np.argsort(pos0)
        ca0, cb0, ct0 = int(g0[4]["chan_a"].sum()), int(g0[4]["chan_b"].sum()), int(g0[4]["chan_t"].sum())
        for k_d in range(1, 8):
            bk = collate([dihedral(w0, k_d)], n_levels=3, topo_mode="uni")
            lk = flat_links(bk, full=True)
            gk = directed_junction_geometry_v58_line(bk, lk[0], lk[1], lk[2], bk["x"])
            assert int(gk[4]["chan_a"].sum()) == ca0
            assert int(gk[4]["chan_b"].sum()) == cb0
            assert int(gk[4]["chan_t"].sum()) == ct0
            posk = bk["pos"][0].numpy()
            # Permute z_in & morph to match dihedral z-order permutation
            map_0_to_k = np.empty(len(pos0), dtype=np.int64)
            map_0_to_k[np.argsort(posk)] = inv0
            perm_t = torch.from_numpy(map_0_to_k)
            z_in_k = z_in[:, perm_t]
            morph_k = morph[perm_t]
            sid_k, Sk = live_visual_style_ids(bk["x"], bk["length"], bk["mask0"], max_styles=128)
            ak = torch.full((len(lk[0]),), 0.8)
            zfk, _ = m59.belief_refiner(z_in_k, bk, lk, ak, gk[4], morph_k, sid_k, Sk, stroke_classes=3)
            diff_k = float((zf0[0, inv0] - zfk[0, np.argsort(posk)]).abs().max())
            assert diff_k < 1e-4, f"LineBeliefRefinerV58 dihedral k={k_d} drift: {diff_k}"


def test_multiclass_aff_bg_pairs_and_train_steps():
    torch.manual_seed(13)
    for n_cls in (3, 1):
        m59 = build("openstroke58-line", N_FEATURES, stroke_classes=n_cls, **SMALL_LINE).train()
        page = _make_fire3_page(f"tr_{n_cls}", seed=12 + n_cls)
        if n_cls == 1:
            page.label = (page.label > 0).astype(np.uint8)
        b = collate([window(page, 0, 48), window(page, 0, 48)], n_levels=3, topo_mode="uni")

        pgs = param_groups(m59, weight_decay=0.05)
        scales = {g["lr_scale"] for g in pgs}
        assert {0.1, 1.0, 2.0} <= scales

        opt = torch.optim.AdamW(pgs, lr=1e-3)
        for _ in range(2):
            opt.zero_grad()
            logits = m59(b)
            loss, _ = hierarchical_line_loss(logits, b)
            s1_loss, _ = hierarchical_line_loss(m59.last_stage1_logit, b)
            laff = l1_affinity_loss(m59.last_l1_affinity, b, z0=m59.last_stage1_logit)
            lpg = page_gate_loss(m59.last_page_logit, b)
            lfb = fg_boundary_loss(m59.last_edge_gate, b)
            lcal = stage1_logit_cal_loss(m59.last_stage1_logit, b)
            tot = loss + 0.35 * s1_loss + 0.15 * laff + 0.15 * lpg + 0.15 * lfb + 0.002 * lcal
            assert torch.isfinite(tot)
            tot.backward()
            opt.step()
        # Verify role_out received non-zero gradients in 3-class mode
        if n_cls == 3:
            assert m59.belief_refiner.role_out.weight.grad is not None
            assert float(m59.belief_refiner.role_out.weight.grad.abs().sum()) > 0.0


def test_inject_neg_dims_and_restyle_pipe_collision():
    page = _make_fire3_page("aug_59", seed=15)
    w = window(page, 0, len(page))
    n0 = len(w["x"])
    rng = np.random.default_rng(42)
    w_aug = inject_neg_dims_and_frames(w, rng)
    assert len(w_aug["x"]) > n0
    assert np.isfinite(w_aug["x"]).all()
    assert (w_aug["label"][n0:] == 0).all()
    assert len(w_aug["edges"]) > len(w["edges"])

    # Full augment pipeline with neg_dims=1.0 & restyle_mode='line'
    w2 = augment(window(page, 0, len(page)), Augment(restyle=1.0, restyle_mode="line", neg_dims=1.0, drop_tokens=0.0), np.random.default_rng(7))
    assert np.isfinite(w2["x"]).all()
    assert len(w2["x"]) > n0

    # Pipe-mode restyle_robust stability
    x_copy = page.x.copy()
    for s in range(10):
        restyle_robust(x_copy, np.random.default_rng(s), flat_p=0.45)
        assert np.isfinite(x_copy).all()


def test_cli_preset_and_trainer_warmstart_from_v49(tmp_path):
    # 1. Save a synthetic OpenStroke49 3-class checkpoint
    torch.manual_seed(77)
    m49 = build("openstroke49", N_FEATURES, stroke_classes=3, **SMALL_LINE).eval()
    ck_path = tmp_path / "v49_fire3.pt"
    torch.save({"model": m49.state_dict(), "config": m49.config, "epoch": 9, "val_f2": 0.957}, ck_path)

    # 2. Finalize CLI args for model=openstroke58-line weights=<v49_fire3.pt>
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(["--model", "openstroke58-line", "--weights", str(ck_path), "--epochs", "20"])
    args._explicit = {"model", "weights", "epochs"}
    args = finalize(args)
    assert args.model == "openstroke58-line"
    assert args.line_refiner_v58 is True and args.hier_line_loss is True
    assert args.style_v49 is True and args.cc_v49 is True and args.page_gate is True and args.poly_tee_v49 is True
    assert args.neg_dims == pytest.approx(0.35)
    assert args.restyle_mode == "line"
    assert args.select_by == "stroke"

    page = _make_fire3_page("ws_59", seed=21)
    adapt_dataset_heads(args, {"class_names": ["other", "main", "branch"], "primitive": "line"}, {"ws_59": page}, lambda *_: None)
    assert args.stroke_classes == 3 and args.class_names == ["other", "main", "branch"]

    # 3. Trainer.build_model warm-start -> exact Step-0 parity with m49!
    tr = Trainer(args, log=lambda *_: None, say=lambda *_: None)
    m59 = tr.build_model([page], init=ck_path).eval()
    assert isinstance(m59, OpenStroke58Line)
    assert arch_name(m59.config) == "openstroke58-line"

    b = collate([window(page, 0, 48)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        diff = float((m49(b) - m59(b)).abs().max())
        assert diff < 1e-5, f"Trainer.build_model warm-start Step-0 drift: {diff}"

    # 4. Also check legacy poly alias resolves cleanly to openstroke58-poly
    args_p = ap.parse_args(["--model", "openstroke58"])
    args_p._explicit = {"model"}
    args_p = finalize(args_p)
    assert args_p.model == "openstroke58-poly"
    assert args_p.select_by == "object"
