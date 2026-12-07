"""OpenStroke52-Poly (docs/OPENSTROKE52_POLY.md, F284 / H187) and the F284 activation recompute of OpenStroke51/52.

1. Activation recompute (``OPENSTROKE_GRAD_CKPT``) gives the same logits and the same gradients as keeping the activations.
2. ``end_contacts``: a cap whose end lies on a wall's body gets an end slot on the cap only (not on the wall); closed shapes get none;
   reversal swaps end 0 / end 1.
3. OpenStroke52 opens the rescue channel to a different-colour cap teed into a wall (OpenStroke51's channel misses it).
4. Short-member belief masking hides only the short members of multi-member GT objects.
5. Step-0 parity from OpenStroke48, OpenStroke51 checkpoints load verbatim, a training step reaches every new block.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from openstroke.data import collate, window
from openstroke.features import FEATURE_NAMES, N_FEATURES, SHAPE_POINTS
from openstroke.models import build, from_config, load_weights
from openstroke.models.openstroke2 import closure_loss, edge_loss, loss_v2
from openstroke.models.openstroke51 import GRAD_CKPT_ENV, OpenStroke51, directed_junction_geometry_v51, l1_affinity_loss
from openstroke.models.openstroke52 import (
    Layer1BeliefRefinerV52,
    OpenStroke52,
    directed_junction_geometry_v52,
    end_contacts,
)

from test_os51 import _make_hvac_page

_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
SMALL = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128,
             edge_head=True, edge_pairs=True, group_head=True)


def _line_batch(segs, rgbs, closed=None):
    """One window of straight strokes ``segs`` [(x0, y0, x1, y1)], colours ``rgbs``; links every pair (kind 4)."""
    n = len(segs)
    t = (np.arange(SHAPE_POINTS, dtype=np.float32) + 0.5) / SHAPE_POINTS - 0.5
    x = np.zeros((1, n, N_FEATURES), np.float32)
    xy = np.zeros((1, n, 2), np.float32)
    pts = np.zeros((1, n, SHAPE_POINTS, 2), np.float32)
    for k, ((x0, y0, x1, y1), rgb) in enumerate(zip(segs, rgbs)):
        d = np.array([x1 - x0, y1 - y0], np.float32)
        xy[0, k] = [(x0 + x1) / 2, (y0 + y1) / 2]
        pts[0, k, :, 0], pts[0, k, :, 1] = t * d[0], t * d[1]
        x[0, k, _FI["has_stroke"]] = 1.0
        x[0, k, _FI["log_width"]] = math.log1p(8.4)
        x[0, k, _FI["stroke_r"]], x[0, k, _FI["stroke_g"]], x[0, k, _FI["stroke_b"]] = rgb
        if closed is not None and closed[k]:
            x[0, k, _FI["closed_ends"]] = 1.0
    ii, jj = np.triu_indices(n, 1)
    lens = [float(np.hypot(x1 - x0, y1 - y0)) for x0, y0, x1, y1 in segs]
    b = {"x": torch.tensor(x), "xy0": torch.tensor(xy), "pts": torch.tensor(pts), "mask0": torch.ones(1, n, dtype=torch.bool),
         "length": torch.tensor([lens], dtype=torch.float32)}
    return b, torch.tensor(ii), torch.tensor(jj), torch.full((len(ii),), 4, dtype=torch.int64)


def test_end_contacts_directed_reversal_and_closed():
    # 0: wall (0,0)-(100,0); 1: cap teed into the wall's body at x=50; 2: same cap reversed; 3: closed shape touching the wall
    segs = [(0, 0, 100, 0), (50, 0.4, 50, 20), (50, 20, 50, 0.4), (70, 1.0, 70, 15)]
    b, i, j, _ = _line_batch(segs, [(0, 0, 0)] * 4, closed=[0, 0, 0, 1])
    ci0, ci1, cj0, cj1 = end_contacts(b, i, j, b["x"])
    pair = {(int(a), int(c)): k for k, (a, c) in enumerate(zip(i, j))}
    k01, k02, k03 = pair[(0, 1)], pair[(0, 2)], pair[(0, 3)]
    # wall (i=0) has no end on the caps; the cap (j) touches with its end 0 (k01) or, reversed, its end 1 (k02)
    assert not ci0[k01] and not ci1[k01] and cj0[k01] and not cj1[k01]
    assert not ci0[k02] and not ci1[k02] and not cj0[k02] and cj1[k02]
    # closed shapes have no free end
    assert not cj0[k03] and not cj1[k03]


def test_v52_channel_opens_to_different_colour_tee_but_v51_does_not():
    segs = [(0, 0, 100, 0), (50, 0.4, 50, 20)]
    b, i, j, kind = _line_batch(segs, [(0, 0, 0), (1.0, 0, 0)])   # red cap on a black wall: different visual layer_1
    _, _, _, _, m51 = directed_junction_geometry_v51(b, i, j, kind, b["x"])
    _, _, _, gl52, m52 = directed_junction_geometry_v52(b, i, j, kind, b["x"])
    assert not bool((m51["same_l1"] & m51["is_ep_touch"]).any())        # v51 rescue channel: closed
    assert bool(m52["chan_a"].all()) and bool(m52["a_j_end0"].all())    # v52: the cap's end 0 hears the wall
    assert not bool(m52["a_i_end0"].any() | m52["a_i_end1"].any())     # the wall does not hear the cap
    assert not bool(m52["chan_t"].any()) and not bool(m52["chan_b"].any())


def test_short_member_masking_only_hides_short_members():
    torch.manual_seed(0)
    ref = Layer1BeliefRefinerV52(dim=32, belief_mask_p=1.0)
    ref.short_window_p, ref.short_drop_p = 1.0, 1.0
    B, N = 1, 6
    b0 = torch.full((B, N), 5.0)
    b = {"mask0": torch.ones(B, N, dtype=torch.bool), "label": torch.tensor([[1, 1, 1, 1, 1, 0]]),
         "oinst": torch.tensor([[0, 0, 0, 1, 2, -1]]), "length": torch.tensor([[100.0, 100.0, 10.0, 5.0, 50.0, 3.0]]),
         "x": torch.zeros(B, N, N_FEATURES)}
    # OpenStroke51's own wall / instance drops off: only the F284 short-member drop acts
    ref.belief_mask_p = 1.0
    orig = Layer1BeliefRefinerV52.__mro__[1]._apply_belief_masking
    try:
        Layer1BeliefRefinerV52.__mro__[1]._apply_belief_masking = lambda self, b0, b, sid, S: (b0, sid, S)
        b_in, _, _ = ref._apply_belief_masking(b0, b, torch.zeros(B, N, dtype=torch.long), 1)
    finally:
        Layer1BeliefRefinerV52.__mro__[1]._apply_belief_masking = orig
    hidden = (b_in < 0).tolist()[0]
    # object 0: member 2 (10 pt < 0.35 x 100) hidden; objects 1 / 2 are single-member; background untouched
    assert hidden == [False, False, True, False, False, False]


@pytest.mark.parametrize("arch", ["openstroke51", "openstroke52"])
def test_grad_checkpoint_same_logits_and_gradients(arch, monkeypatch):
    torch.manual_seed(5)
    m = build(arch, N_FEATURES, stroke_classes=1, **SMALL)
    p = _make_hvac_page("ck", n=40, pos=True, seed=3)
    b = collate([window(p, 0, 40)], n_levels=3, topo_mode="uni")
    m.train()
    out = {}
    for flag in ("1", "light", "0"):
        monkeypatch.setenv(GRAD_CKPT_ENV, flag)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(77)
        z = m(b)
        loss = loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)[0] + 0.15 * l1_affinity_loss(m.last_l1_affinity, b) \
            + 0.5 * edge_loss(m.last_edge, b, pairs=True)
        loss.backward()
        out[flag] = (z.detach().clone(), {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None})
    z0, g0 = out["0"]
    for flag in ("1", "light"):
        z1, g1 = out[flag]
        assert float((z1 - z0).abs().max()) < 1e-5
        assert g1.keys() == g0.keys()
        for n in g1:
            assert torch.allclose(g1[n], g0[n], atol=1e-5, rtol=1e-4), (flag, n)


def test_v52_step0_parity_from_os48_and_loads_v51_verbatim():
    torch.manual_seed(7)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m52 = build("openstroke52", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m52, OpenStroke52) and isinstance(m52.belief_refiner, Layer1BeliefRefinerV52)
    load_weights(m52, m48.state_dict(), new_heads=True)
    p0 = _make_hvac_page("p0", n=40, pos=True, seed=11)
    b = collate([window(p0, 0, 40)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z48, e48, h48 = m48(b), m48.last_edge[0].clone(), m48.last_h.clone()
        z52, e52, h52 = m52(b), m52.last_edge[0].clone(), m52.last_h.clone()
    assert float((z48 - z52).abs().max()) < 1e-5
    assert float((e48 - e52).abs().max()) < 1e-5
    assert float((h48 - h52).abs().max()) < 1e-5
    m51 = build("openstroke51", N_FEATURES, stroke_classes=1, **SMALL)
    assert isinstance(m51, OpenStroke51) and set(m51.state_dict()) == set(m52.state_dict())
    m52.load_state_dict(m51.state_dict())
    rt = from_config(m52.config, weights_follow=True)
    assert isinstance(rt, OpenStroke52) and rt.config["arch"] == "openstroke52-poly" and rt.config["contact_v52"]


def test_v52_training_step_reaches_new_blocks():
    torch.manual_seed(123)
    m = build("openstroke52", N_FEATURES, stroke_classes=1, **SMALL)
    b = collate([window(_make_hvac_page("a", n=40, pos=True, seed=1), 0, 40),
                 window(_make_hvac_page("b", n=32, pos=False, seed=2), 0, 32)], n_levels=3, topo_mode="uni")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    m.train()
    for _ in range(3):
        opt.zero_grad()
        z = m(b)
        total = (loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)[0]
                 + 0.35 * loss_v2(m.last_stage1_logit, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)[0]
                 + 0.15 * l1_affinity_loss(m.last_l1_affinity, b) + 0.5 * closure_loss(z, b) + 0.5 * edge_loss(m.last_edge, b, pairs=True))
        assert torch.isfinite(total)
        total.backward()
        opt.step()
    named = dict(m.named_parameters())
    for pname in ("l1_ep_blk.fuse.3.weight", "l1_aff.aff_mlp.3.weight", "belief_refiner.step_out.weight", "gat.0.geo_l1_v.weight"):
        g = named[pname].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, pname


def test_v52_cli_warmstart_from_os48_and_deploy_roundtrip(tmp_path):
    import argparse

    from openstroke.engine.trainer import Trainer, param_groups
    from openstroke.strip import strip
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155_os48.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke52", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.contact_v52 and ns.exact_ep_v51 and ns.l1_ep_gat and ns.l1_belief_v51
    assert ns.no_layers is True and ns.ribbon_canon is False and ns.ribbon_aug == 0.25 and ns.belief_mask_p == 0.50
    assert ns.lr0 == 0.0005
    p_gt = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3)
    p_vw = _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    mf = {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]}
    adapt_dataset_heads(ns, mf, {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    tr = Trainer(ns, lambda _: None, lambda _: None)
    built = tr.build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke52) and built.config["arch"] == "openstroke52-poly" and built.config["contact_v52"]
    assert describe_arch(built.config).startswith("openstroke52")
    by_id = {id(p): g["lr_scale"] for g in param_groups(built, weight_decay=0.05, slow_image=True) for p in g["params"]}
    named = dict(built.named_parameters())
    assert by_id[id(named["belief_refiner.step_out.weight"])] == 2.0 and by_id[id(named["l1_ep_blk.fuse.3.weight"])] == 2.0
    raw, dep = tmp_path / "e167_raw.pt", tmp_path / "e167_deploy.pt"
    torch.save({"model": built.state_dict(), "config": built.config, "epoch": 14, "threshold": 0.65}, raw)
    strip(raw, dep, half=True)
    dck = torch.load(dep, map_location="cpu", weights_only=False)
    m_dep = from_config(dck["config"], weights_follow=True).eval()
    load_weights(m_dep, dck["model"], new_heads=False)
    assert isinstance(m_dep, OpenStroke52)
