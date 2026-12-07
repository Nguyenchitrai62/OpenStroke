"""OpenStroke56-Poly (docs/OPENSTROKE56_POLY.md, F296 / H191): object-completeness loss on top of OpenStroke54-Poly."""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from openstroke.data import collate, window
from openstroke.features import N_FEATURES
from openstroke.models import build, from_config, load_weights
from openstroke.models.openstroke56 import OpenStroke56, object_completeness_loss

from test_os51 import _make_hvac_page

SMALL = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128,
             edge_head=True, edge_pairs=True, group_head=True)


def test_loss_targets_the_weakest_member_of_each_object():
    b = {"oinst": torch.tensor([[0, 0, 0, 1, 1, 2, -1]]), "label": torch.tensor([[1, 1, 1, 1, 1, 1, 0]]),
         "mask0": torch.ones(1, 7, dtype=torch.bool)}
    z = torch.tensor([[6.0, 6.0, -2.0, 5.0, 5.0, -9.0, 9.0]], requires_grad=True)
    loss = object_completeness_loss(z, b)
    g, = torch.autograd.grad(loss, z)
    assert float(g[0, 2]) < -0.1                    # the missed side of object 0 is pushed up hardest
    assert abs(float(g[0, 0])) < 0.05 * abs(float(g[0, 2]))
    assert float(g[0, 5]) == 0.0 and float(g[0, 6]) == 0.0   # single-member object and background: untouched
    # objects weigh the same: object 0 (one weak side) dominates object 1 (all found)
    zmin0 = -0.5 * torch.logsumexp(-z[0, :3].detach() / 0.5, 0)
    zmin1 = -0.5 * torch.logsumexp(-z[0, 3:5].detach() / 0.5, 0)
    assert abs(float(loss) - float((F.softplus(-zmin0) + F.softplus(-zmin1)) / 2)) < 1e-5
    # batched windows: the same object id in two windows is two objects
    b2 = {k: torch.cat([v, v]) for k, v in b.items()}
    assert abs(float(object_completeness_loss(torch.cat([z, z]).detach(), b2)) - float(loss)) < 1e-5
    empty = {"oinst": torch.full((1, 3), -1), "label": torch.zeros(1, 3), "mask0": torch.ones(1, 3, dtype=torch.bool)}
    assert float(object_completeness_loss(torch.zeros(1, 3), empty)) == 0.0


def test_same_network_as_v54_and_step0(tmp_path):
    torch.manual_seed(5)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m56 = build("openstroke56", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m56, OpenStroke56) and m56.obj_complete and m56.aff_bg_pairs and m56.contact_links
    m54 = build("openstroke54", N_FEATURES, stroke_classes=1, **SMALL)
    assert set(m54.state_dict()) == set(m56.state_dict())
    load_weights(m56, m48.state_dict(), new_heads=True)
    b = collate([window(_make_hvac_page("oc", n=40, pos=True, seed=9), 0, 40)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        assert float((m48(b) - m56(b)).abs().max()) < 1e-5
    rt = from_config(m56.config, weights_follow=True)
    assert isinstance(rt, OpenStroke56) and rt.config["arch"] == "openstroke56-poly"


def test_cli_preset_and_build_from_e155(tmp_path):
    from openstroke.engine.trainer import Trainer
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    torch.manual_seed(1)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke56", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.obj_complete and ns.aff_bg_pairs and ns.contact_links and ns.neg_parking == 0.35
    p_gt, p_vw = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3), _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    adapt_dataset_heads(ns, {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]},
                        {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    built = Trainer(ns, lambda _: None, lambda _: None).build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke56) and describe_arch(built.config).startswith("openstroke56")
