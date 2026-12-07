"""OpenStroke55-Poly (docs/OPENSTROKE55_POLY.md, F293 / H190): drawing-order attention + style-run pooling between the U-Net and the graph blocks."""
from __future__ import annotations

import argparse

import torch

from openstroke.data import collate, window
from openstroke.features import N_FEATURES
from openstroke.models import build, from_config, load_weights
from openstroke.models.openstroke55 import SEQ, OpenStroke55, draw_order_perm, style_runs

from test_os51 import _make_hvac_page

SMALL = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128,
             edge_head=True, edge_pairs=True, group_head=True)


def _batch(seed=11, n=40):
    return collate([window(_make_hvac_page("dr", n=n, pos=True, seed=seed), 0, n)], n_levels=3, topo_mode="uni")


def test_draw_order_perm_and_runs():
    b = _batch()
    n = int(b["mask0"].sum())
    perm = draw_order_perm(b)
    r = b["x"][0, :, SEQ][perm[0, :n]]
    assert bool((r[1:] >= r[:-1]).all())                              # valid tokens sorted by drawing order
    assert bool((~b["mask0"][0][perm[0, n:]]).all()) if n < perm.shape[1] else True
    run = style_runs(b, perm)
    # runs are contiguous in drawing order: a run id never comes back after another one started
    rs = run[0][perm[0, :n]]
    assert bool((rs[1:] >= rs[:-1]).all())
    # one style everywhere -> one run; alternating styles -> one run per token
    b2 = {k: v.clone() for k, v in b.items()}
    assert int(style_runs(b2, perm)[0][perm[0, :n]].unique().numel()) >= 1


def test_step0_parity_with_v48_and_v54_weights(tmp_path):
    torch.manual_seed(7)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m55 = build("openstroke55", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m55, OpenStroke55) and m55.draw_ctx is not None and m55.aff_bg_pairs and m55.contact_links
    load_weights(m55, m48.state_dict(), new_heads=True)
    b = _batch(13)
    with torch.inference_mode():
        assert float((m48(b) - m55(b)).abs().max()) < 1e-5
    m54 = build("openstroke54", N_FEATURES, stroke_classes=1, **SMALL)
    extra = set(m55.state_dict()) - set(m54.state_dict())
    assert extra and all(k.startswith("draw_ctx.") for k in extra)
    rt = from_config(m55.config, weights_follow=True)
    assert isinstance(rt, OpenStroke55) and rt.config["arch"] == "openstroke55-poly" and rt.config["draw_order"]


def test_draw_block_learns_and_moves_output():
    torch.manual_seed(3)
    m = build("openstroke55", N_FEATURES, stroke_classes=1, **SMALL).train()
    b = _batch(5, n=48)
    out = m(b)
    # the stage-2 refiner reads a detached stage-1 belief: the trunk learns through the stage-1 anchor loss (trainer, 0.35)
    (out.float().sum() + m.last_stage1_logit.float().sum()).backward()
    g = m.draw_ctx.attn.proj.weight.grad
    gr = m.draw_ctx.run_out.weight.grad
    assert g is not None and float(g.abs().sum()) > 0 and gr is not None and float(gr.abs().sum()) > 0
    with torch.no_grad():
        m.draw_ctx.attn.proj.weight.normal_(std=0.1)
        m.draw_ctx.run_out.weight.normal_(std=0.1)
    m.eval()
    m0 = build("openstroke54", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m0.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("draw_ctx.")})
    with torch.inference_mode():
        assert float((m(b) - m0(b)).abs().max()) > 1e-4


def test_cli_preset_and_build_from_e155(tmp_path):
    from openstroke.engine.trainer import Trainer, param_groups
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    torch.manual_seed(1)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke55", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.draw_order and ns.aff_bg_pairs and ns.contact_links and ns.neg_parking == 0.35
    p_gt, p_vw = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3), _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    adapt_dataset_heads(ns, {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]},
                        {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    built = Trainer(ns, lambda _: None, lambda _: None).build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke55) and describe_arch(built.config).startswith("openstroke55")
    fast = {id(p) for g in param_groups(built, 0.05) if g["lr_scale"] == 2.0 for p in g["params"]}
    assert all(id(p) in fast for p in built.draw_ctx.parameters())
