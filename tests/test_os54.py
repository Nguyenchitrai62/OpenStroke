"""OpenStroke54-Poly (docs/OPENSTROKE54_POLY.md, F291 / H189): background-background affinity supervision + synthetic parking-stall negatives."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from openstroke.data import Augment, augment, collate, inject_parking_rows, window
from openstroke.features import FEATURE_NAMES, N_FEATURES
from openstroke.models import build, from_config, load_weights
from openstroke.models.openstroke51 import l1_affinity_loss
from openstroke.models.openstroke54 import OpenStroke54

from test_os51 import _make_hvac_page

SMALL = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128,
             edge_head=True, edge_pairs=True, group_head=True)


def _win(seed=1):
    return window(_make_hvac_page("pk", n=40, pos=True, seed=seed), 0, 40)


def test_parking_rows_are_background_with_links_and_finite_features():
    w = _win()
    n0 = len(w["x"])
    out = inject_parking_rows(w, np.random.default_rng(3))
    n1 = len(out["x"])
    assert n1 > n0 + 4
    assert (out["label"][n0:] == 0).all() and (out["oinst"][n0:] == -1).all()
    assert np.isfinite(out["x"][n0:]).all() and np.isfinite(out["pts"][n0:].astype(np.float32)).all()
    new = out["ekind"][len(w["ekind"]):]
    assert ((new & 32) > 0).any() and (((new & 16) > 0) & ((new & 4) > 0) | ((new & 1) > 0)).any() or ((new & 32) > 0).all()
    e = out["edges"][len(w["edges"]):]
    assert (e >= out["pos"][n0:].min()).all()
    # styles copied from ducts: every new row's colour is a duct colour of the window
    st = [FEATURE_NAMES.index(c) for c in ("stroke_r", "stroke_g", "stroke_b")]
    duct_rgb = {tuple(np.round(r, 4)) for r in w["x"][w["label"] > 0][:, st]}
    assert all(tuple(np.round(r, 4)) in duct_rgb for r in out["x"][n0:, st])


def test_parking_rows_skip_windows_without_ducts_and_go_through_augment_collate():
    w = window(_make_hvac_page("neg", n=30, pos=False, seed=2), 0, 30)
    assert inject_parking_rows(w, np.random.default_rng(0)) is w
    aug = Augment(neg_parking=1.0, drop_tokens=0.0)
    a = augment(_win(4), aug, np.random.default_rng(5))
    b = collate([a], n_levels=3, topo_mode="uni")
    assert b["x"].shape[1] == len(a["x"]) and torch.isfinite(b["topo_feat"]).all()


def test_affinity_loss_background_pairs():
    B, N = 1, 4
    b = {"label": torch.tensor([[1, 0, 0, 0]]), "mask0": torch.ones(B, N, dtype=torch.bool), "x": torch.zeros(B, N, N_FEATURES)}
    i0, j0 = torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3])
    logit = torch.tensor([0.0, 3.0, 3.0], requires_grad=True)
    same = torch.tensor([True, True, True])
    last = (logit, i0, j0, same, same)
    base = l1_affinity_loss(last, b)
    z0 = torch.tensor([[2.0, 2.0, -5.0, -5.0]])   # stroke 1 (background) is already scored high
    with_bg = l1_affinity_loss(last, b, z0=z0)
    assert float(with_bg) > float(base)                 # the background link 1-2 (logit 3, target 0) now costs
    g, = torch.autograd.grad(with_bg, logit)
    assert float(g[1]) > 0 and float(g[2]) == 0.0       # 2-3: both background, both low -> still not supervised


def test_step0_parity_cli_and_v53_weights(tmp_path):
    torch.manual_seed(7)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m54 = build("openstroke54", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m54, OpenStroke54) and m54.aff_bg_pairs and m54.contact_links
    load_weights(m54, m48.state_dict(), new_heads=True)
    b = collate([_win(11)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        assert float((m48(b) - m54(b)).abs().max()) < 1e-5
    m53 = build("openstroke53", N_FEATURES, stroke_classes=1, **SMALL)
    assert set(m53.state_dict()) == set(m54.state_dict())
    m54.load_state_dict(m53.state_dict())
    rt = from_config(m54.config, weights_follow=True)
    assert isinstance(rt, OpenStroke54) and rt.config["arch"] == "openstroke54-poly"

    from openstroke.engine.trainer import Trainer
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke54", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.aff_bg_pairs and ns.contact_links and ns.neg_parking == 0.35 and ns.neg_boxes == 0.45
    p_gt, p_vw = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3), _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    adapt_dataset_heads(ns, {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]},
                        {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    built = Trainer(ns, lambda _: None, lambda _: None).build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke54) and describe_arch(built.config).startswith("openstroke54")
