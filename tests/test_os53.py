"""OpenStroke53-Poly (docs/OPENSTROKE53_POLY.md, F289 / H188): contact (2.5 pt) + draw-order links for the rescue blocks only.

1. ``shape_graph_from_arrays(contact=True)`` adds a 1.5 pt tee as contact (bit 16) and draw-order neighbours (bit 32) on top of g3.
2. Every shared-graph reader (``flat_links``, ``link_context``, topology features) sees exactly the old graph.
3. Step 0 equals OpenStroke48 on a batch carrying the extra links; the rescue blocks receive more links than the trunk.
4. Activation recompute gives the same logits / gradients; a training step reaches every new block; CLI warm start from E155.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch

from openstroke.data import collate, window
from openstroke.features import N_FEATURES
from openstroke.graph import CONTACT_BIT, DRAW_BIT, draw_order_edges, merge_link_bits, shape_graph_from_arrays
from openstroke.models import build, from_config, load_weights
from openstroke.models.openstroke2 import compute_graph_topo, flat_links, link_context, loss_v2, edge_loss
from openstroke.models.openstroke51 import GRAD_CKPT_ENV, l1_affinity_loss
from openstroke.models.openstroke53 import RESCUE_KINDS, OpenStroke53

from test_os51 import _make_hvac_page

SMALL = dict(dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1), img_pretrained=False, img_max_px=128,
             edge_head=True, edge_pairs=True, group_head=True)


def _extended_page(seed=11):
    """Synthetic page whose graph also carries contact / draw-order links (bits 16 / 32), some on new pairs."""
    p = _make_hvac_page("ext", n=40, pos=True, seed=seed)
    n = len(p.label)
    extra = [(CONTACT_BIT, np.array([[0, 20], [1, 21], [2, 3]])), (DRAW_BIT, draw_order_edges(np.arange(n), k=2))]
    p.edges, p.ekind = merge_link_bits(p.edges, p.ekind, extra, n)
    return p


def test_contact_graph_variant_on_arrays():
    from openstroke.ribbon import set_enabled

    set_enabled(False)
    seg = np.array([[0, 0, 100, 0], [50, 1.5, 50, 20], [200, 0, 300, 0], [300, 0, 300, 50]], np.float32)
    raw = {"segments": seg, "shape_offsets": np.array([0, 1, 2, 3, 4]), "seqno": np.array([0, 1, 2, 3]),
           "length": np.array([100, 18.5, 100, 50], np.float32), "type_code": np.zeros(4, np.int8), "width": np.ones(4, np.float32),
           "stroke_rgb": np.zeros((4, 3), np.float32), "fill_rgb": np.zeros((4, 3), np.float32)}
    e0, k0 = shape_graph_from_arrays(raw)
    e, k = shape_graph_from_arrays(raw, contact=True)
    got = {tuple(r): int(b) for r, b in zip(e.tolist(), k.tolist())}
    assert {tuple(r): int(b) for r, b in zip(e0.tolist(), k0.tolist())} == {(2, 3): 5}
    assert got[(0, 1)] & CONTACT_BIT and not got[(0, 1)] & 7          # 1.5 pt tee: contact only (g3 misses it)
    assert got[(2, 3)] == 5 | CONTACT_BIT | DRAW_BIT                 # g3 link keeps its bits, gains the new ones
    assert got[(1, 3)] == DRAW_BIT                                    # drawn 2 apart, no contact


def test_shared_graph_readers_see_the_old_graph():
    p_old = _make_hvac_page("ext", n=40, pos=True, seed=11)
    p_new = _extended_page(11)
    b_old = collate([window(p_old, 0, 40)], n_levels=3, topo_mode="uni")
    b_new = collate([window(p_new, 0, 40)], n_levels=3, topo_mode="uni")
    lo, ln = flat_links(b_old), flat_links(b_new)
    key = lambda L: sorted(zip(L[0].tolist(), L[1].tolist(), L[2].tolist()))
    assert key(lo) == key(ln)
    assert len(flat_links(b_new, full=True)[0]) > len(ln[0])
    co, cn = link_context(b_old), link_context(b_new)
    assert sorted(zip(co["i"].tolist(), co["j"].tolist(), co["kind"].tolist())) == sorted(zip(cn["i"].tolist(), cn["j"].tolist(), cn["kind"].tolist()))
    assert torch.allclose(b_old["topo_feat"], b_new["topo_feat"])
    assert torch.allclose(compute_graph_topo(b_old, "uni"), compute_graph_topo(b_new, "uni"))


def test_step0_parity_and_wider_rescue_links():
    torch.manual_seed(7)
    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL).eval()
    m53 = build("openstroke53", N_FEATURES, stroke_classes=1, **SMALL).eval()
    assert isinstance(m53, OpenStroke53) and m53.l1_aff.kind_emb.num_embeddings == RESCUE_KINDS
    load_weights(m53, m48.state_dict(), new_heads=True)
    b_old = collate([window(_make_hvac_page("ext", n=40, pos=True, seed=11), 0, 40)], n_levels=3, topo_mode="uni")
    b_new = collate([window(_extended_page(11), 0, 40)], n_levels=3, topo_mode="uni")
    with torch.inference_mode():
        z48 = m48(b_old)
        z48n = m48(b_new)
        z53 = m53(b_new)
        e48, e53 = m48.last_edge[0].clone(), m53.last_edge[0].clone()
    assert float((z48 - z48n).abs().max()) < 1e-6          # the extra links do not reach an older model
    assert float((z48 - z53).abs().max()) < 1e-5           # Step 0 = E155
    assert float((e48 - e53).abs().max()) < 1e-5
    trunk = flat_links(b_new)
    r = m53._rescue_inputs(b_new, trunk, None, None, None, None)
    assert len(r[0][0]) > len(trunk[0]) and (r[0][2] >= CONTACT_BIT).any()
    rt = from_config(m53.config, weights_follow=True)
    assert isinstance(rt, OpenStroke53) and rt.config["contact_links"] and rt.config["arch"] == "openstroke53-poly"


def test_grad_checkpoint_and_training_step(monkeypatch):
    torch.manual_seed(5)
    m = build("openstroke53", N_FEATURES, stroke_classes=1, **SMALL)
    b = collate([window(_extended_page(3), 0, 40)], n_levels=3, topo_mode="uni")
    m.train()
    out = {}
    for flag in ("1", "0"):
        monkeypatch.setenv(GRAD_CKPT_ENV, flag)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(77)
        z = m(b)
        loss = loss_v2(z, b, pos_weight=2.0, alpha=0.5, lovasz=1.0)[0] + 0.15 * l1_affinity_loss(m.last_l1_affinity, b) \
            + 0.5 * edge_loss(m.last_edge, b, pairs=True)
        loss.backward()
        out[flag] = (z.detach().clone(), {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None})
    (z1, g1), (z0, g0) = out["1"], out["0"]
    assert float((z1 - z0).abs().max()) < 1e-5 and g1.keys() == g0.keys()
    for n in g1:
        assert torch.allclose(g1[n], g0[n], atol=1e-5, rtol=1e-4), n
    for pname in ("l1_aff.kind_emb.weight", "l1_ep_blk.fuse.3.weight", "belief_refiner.step_out.weight"):
        g = g1[pname]
        assert torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, pname


def test_cli_warmstart_from_os48(tmp_path):
    from openstroke.engine.trainer import Trainer
    from openstroke.train import adapt_dataset_heads, add_args, describe_arch, finalize

    m48 = build("openstroke48", N_FEATURES, stroke_classes=1, **SMALL)
    ck48 = tmp_path / "e155.pt"
    torch.save({"model": m48.state_dict(), "config": m48.config, "epoch": 14, "val_f2": 0.948}, ck48)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args(["--model", "openstroke53", "--weights", str(ck48), "--epochs", "15"])
    ns._explicit = {"model", "weights", "epochs"}
    ns = finalize(ns)
    assert ns.contact_links and ns.contact_v52 and ns.l1_belief_v51 and ns.lr0 == 0.0005
    p_gt, p_vw = _make_hvac_page("doc001_p001", n=32, pos=True, seed=3), _make_hvac_page("vw_001_p001", n=32, pos=True, seed=4)
    adapt_dataset_heads(ns, {"records": [{"stem": "doc001_p001", "mode": "hvac"}, {"stem": "vw_001_p001", "mode": "hvac"}]},
                        {"doc001_p001": p_gt, "vw_001_p001": p_vw}, say=lambda _: None)
    ns.dims, ns.enc_depths, ns.dec_depths, ns.img_pretrained, ns.img_max_px = [32, 48, 64], [1, 1, 1], [1, 1], False, 128
    built = Trainer(ns, lambda _: None, lambda _: None).build_model([p_gt, p_vw], init=ck48)
    assert isinstance(built, OpenStroke53) and describe_arch(built.config).startswith("openstroke53")


def test_v52_end_slots_from_v51_distances_match_end_contacts():
    """The end slots read from the v51 per-end distances equal a direct ``end_contacts`` on the same links."""
    from openstroke.models.openstroke51 import directed_junction_geometry_v51
    from openstroke.models.openstroke52 import directed_junction_geometry_v52, end_contacts

    b = collate([window(_extended_page(5), 0, 40)], n_levels=3, topo_mode="uni")
    i, j, k = flat_links(b, full=True)
    _, _, _, _, meta = directed_junction_geometry_v52(b, i, j, k, b["x"])
    ref = end_contacts(b, i, j, b["x"])
    for key, r in zip(("i_end0", "i_end1", "j_end0", "j_end1"), ref):
        got = meta[f"a_{key}"]
        v51 = directed_junction_geometry_v51(b, i, j, k, b["x"])[4]
        base = v51["is_ep_touch"] & v51[key]
        assert torch.equal(got, r | base), key
