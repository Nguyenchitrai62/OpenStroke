"""Comprehensive unit tests for OpenStroke62 (`openstroke62-poly` & `openstroke62-line`, docs/OPENSTROKE62.md, H200 / F321).

Verifies all trunk-aware incident-edge + multi-hop object-centric guarantees on CPU:
  1. Bit-exact Step-0 warm-start parity (max|diff| < 1e-5) for BOTH:
     - ``openstroke62-poly`` from ``openstroke60-poly``, ``openstroke59-poly``, ``openstroke58-poly``,
       ``openstroke61-poly``, AND directly on real checkpoints ``E178/fold0/best_deploy.pt``,
       ``E177/fold0/best_deploy.pt``, & ``E173/fold0/epochs/ep14_deploy.pt``.
     - ``openstroke62-line`` (3-class) from ``openstroke60-line``, ``openstroke59-line``, ``openstroke61-line``,
       AND directly on real checkpoints ``E176/fold0/last.pt`` & ``best.pt``.
     Also verifies zero VRAM retention (``_v62_ctx is None`` and ``img.last_hi_info is None`` after forward).
  2. Multi-hop ``same_l1`` CC pull-in (``hop = 1..10``) with ZERO cross-pen bleed (``0875 EAG`` safety) & ZERO
     isolated-BG dash pull-in (``comp_max_p < 0.35``), PLUS 2-way FP cluster suppression.
  3. Strict 8-fold dihedral invariance (``k=1..7``), path-reversal invariance, edge ``(i<->j)`` swap invariance,
     and 0-PDF-layer invariance with non-zero random weights in EVERY ``UnifiedObjectRefinerV62`` submodule
     (``edge_enc``, ``e_state_proj``, ``edge_mlp``, ``obj_mlp``, ``bc_mlp``) AND non-zero trunk ``v62_ctx``.
  4. 100% clean ``z_final`` guarantee (train-time denoising NEVER corrupts ``z_final``, even at ``obj_mask_p=1.0``),
     hard-boundary ``same_l1`` ``diff_obj_fg`` loss + auxiliary multi-hop denoising loss + negative-only page loss.
  5. Filtered ``decode_objects_v61(..., lengths=...)`` shared-flange membership (short boundary flange shared;
     long side wall NOT falsely added to neighbor's ``shared_strokes``).
  6. Production parameter budget (``openstroke62-poly`` is STILL smaller than ``openstroke60-poly`` despite rich
     trunk-aware incident-edge context!), ``param_groups`` ``2.0x`` ``lr_scale``, CLI presets, ``describe_arch``,
     ``from_config``, ``ribbon.resolve == False``, and 3-step CPU training gradient flow for both ``-poly`` & ``-line``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from openstroke import ribbon
from openstroke.data import collate, dihedral, page_from_arrays, window
from openstroke.engine.trainer import param_groups
from openstroke.features import N_FEATURES
from openstroke.infer import payload_arrays
from openstroke.models import ARCHS, build, from_config, load_weights
from openstroke.models.openstroke2 import flat_links, loss_v2
from openstroke.models.openstroke58 import directed_junction_geometry_v58
from openstroke.models.openstroke59_line import hierarchical_line_loss_v59
from openstroke.models.openstroke61_obj import decode_objects_v61
from openstroke.models.openstroke62_obj import (
    OBJ_V62_LOSS_W,
    OpenStroke62Line,
    OpenStroke62Poly,
    UnifiedObjectRefinerV62,
    object_centric_loss_v62,
)
from openstroke.train import add_args, describe_arch, finalize

from test_os57 import SMALL
from test_os59_poly import _make_micro_dash_and_grid_page
from test_os61_obj import _make_line_run_page


def _make_multihop_noxh_and_eag_page():
    """Synthetic NOXH1 + 0875 EAG torture page:
      - 0: solid Elbow seed (red, w=0.5, x=0..20, y=50) -> will have b_s = +5.0
      - 1..10: 10 collinear same-pen micro-dashes (red, w=0.5, len=2.5, gap=1.5) chained from (20,50) to (60,50)
               -> hop = 1..10, all start at b_s = -3.0 (p_s ~ 0.047 < 0.08)!
      - 11: cross-pen EAG louver stroke (green, w=0.25) touching seed at (20,50) -> same_l1 = False!
      - 12..16: 5 isolated same-pen BG micro-dashes (blue, w=0.5) far away at y=180 -> comp_max_p < 0.35!
    """
    shapes = []
    labels = []
    seq = 1
    # 0: seed
    shapes.append({"items": [["l", [0.0, 50.0], [20.0, 50.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.5, "dashes": "[] 0", "closePath": False, "seqno": seq})
    labels.append(1); seq += 1
    # 1..10: 10 collinear same-pen micro-dashes (gap=1.5 pt -> gap(2) edges chain all 10 hops!)
    x = 21.5
    for _ in range(10):
        shapes.append({"items": [["l", [x, 50.0], [x + 2.5, 50.0]]], "type": "s", "color": [1.0, 0.0, 0.0], "width": 0.5, "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(1); seq += 1
        x += 4.0
    # 11: cross-pen EAG stroke touching seed endpoint (20, 50)
    shapes.append({"items": [["l", [20.0, 50.0], [20.0, 75.0]]], "type": "s", "color": [0.0, 0.8, 0.0], "width": 0.25, "dashes": "[] 0", "closePath": False, "seqno": seq})
    labels.append(0); seq += 1
    # 12..16: isolated BG micro-dash chain far away (no seed)
    bx = 10.0
    for _ in range(5):
        shapes.append({"items": [["l", [bx, 180.0], [bx + 2.5, 180.0]]], "type": "s", "color": [0.0, 0.0, 1.0], "width": 0.5, "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(0); seq += 1
        bx += 4.0

    arrays, _ = payload_arrays({"shapes": shapes, "document_metadata": {"page_width": 250.0, "page_height": 250.0}}, mode="hvac")
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    pg = page_from_arrays(arrays, "multihop_noxh_eag", mode="hvac", graph="contact", no_layers=True)
    return pg


def test_step0_parity_poly_and_line_including_real_checkpoints():
    torch.manual_seed(62)
    pg_poly, _ = _make_micro_dash_and_grid_page()
    b_poly = collate([window(pg_poly, 0, len(pg_poly))], n_levels=3, topo_mode="uni")

    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    for src_arch in ("openstroke60-poly", "openstroke59-poly", "openstroke58-poly", "openstroke61-poly"):
        kw = small_no_eg if src_arch == "openstroke61-poly" else SMALL
        ms = build(src_arch, N_FEATURES, stroke_classes=1, **kw).eval()
        m62 = build("openstroke62-poly", N_FEATURES, stroke_classes=1, **small_no_eg).eval()
        assert isinstance(m62, OpenStroke62Poly)
        assert m62.group_head is None and m62.edge_mlp is None
        assert isinstance(m62.obj_refiner_v62, UnifiedObjectRefinerV62)
        load_weights(m62, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            zs = ms(b_poly)
            z62 = m62(b_poly)
            assert float((zs - z62).abs().max()) < 1e-5, f"{src_arch} -> v62-poly diff={float((zs - z62).abs().max())}"
        assert getattr(m62, "_v62_ctx", None) is None
        if m62.img is not None:
            assert getattr(m62.img, "last_hi_info", None) is None

    rt_p = from_config(m62.config, weights_follow=True)
    assert isinstance(rt_p, OpenStroke62Poly) and rt_p.config["arch"] == "openstroke62-poly"
    assert ribbon.resolve(m62.config) is False

    pg_line = _make_line_run_page()
    b_line = collate([window(pg_line, 0, len(pg_line))], n_levels=3, topo_mode="uni")
    for src_arch in ("openstroke60-line", "openstroke59-line", "openstroke61-line"):
        ms = build(src_arch, N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        m62l = build("openstroke62-line", N_FEATURES, stroke_classes=3, **small_no_eg).eval()
        assert isinstance(m62l, OpenStroke62Line)
        assert isinstance(m62l.obj_refiner_v62, UnifiedObjectRefinerV62)
        load_weights(m62l, ms.state_dict(), new_heads=True)
        with torch.inference_mode():
            zs = ms(b_line)
            z62 = m62l(b_line)
            assert float((zs - z62).abs().max()) < 1e-5, f"{src_arch} -> v62-line diff={float((zs - z62).abs().max())}"
        assert getattr(m62l, "_v62_ctx", None) is None
        if m62l.img is not None:
            assert getattr(m62l.img, "last_hi_info", None) is None

    rt_l = from_config(m62l.config, weights_follow=True)
    assert isinstance(rt_l, OpenStroke62Line) and rt_l.config["arch"] == "openstroke62-line"
    assert ribbon.resolve(m62l.config) is False

    # Direct Step-0 parity on REAL E178/E177/E173 (-poly) and E176 (-line) checkpoints if present on disk
    b5_poly = collate([window(pg_poly, 0, len(pg_poly))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E178", Path(r"F:\Downloads\e178_os60_poly_hvac_v9\e178_os60_poly_hvac_v9\fold0\best_deploy.pt")),
        ("E179", Path(r"F:\Downloads\e179_os61_poly_obj_hvac_v99\e179_os61_poly_obj_hvac_v99\fold0\best_deploy.pt")),
        ("E177", Path(r"F:\Downloads\e177_os59_poly_hvac_v9_dash6\fold0\best_deploy.pt")),
        ("E173", Path(r"F:\Downloads\e173_os58_hvac_bal_split_tpl\fold0\epochs\ep14_deploy.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, ck["model"])
            cfg62 = {**ck["config"], **ARCHS["openstroke62-poly"], "arch": "openstroke62-poly"}
            m_up = from_config(cfg62, weights_follow=True).eval()
            load_weights(m_up, ck["model"], new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5_poly) - m_up(b5_poly)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke62-Poly Step-0 parity diff too large: {diff}"

    b5_line = collate([window(pg_line, 0, len(pg_line))], n_levels=5, topo_mode="uni")
    for label, ck_path in (
        ("E176-last", Path(r"F:\Downloads\e176_os60_line_fire3_v67\fold0\last.pt")),
        ("E176-best", Path(r"F:\Downloads\e176_os60_line_fire3_v67\fold0\best.pt")),
    ):
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            sd = (ck.get("ema") or {}).get("module") or ck["model"]
            m_src = from_config(ck["config"], weights_follow=True).eval()
            load_weights(m_src, sd)
            cfg62 = {**ck["config"], **ARCHS["openstroke62-line"], "arch": "openstroke62-line"}
            m_up = from_config(cfg62, weights_follow=True).eval()
            load_weights(m_up, sd, new_heads=True)
            with torch.inference_mode():
                diff = float((m_src(b5_line) - m_up(b5_line)).abs().max())
            assert diff < 1e-5, f"Real {label} -> OpenStroke62-Line Step-0 parity diff too large: {diff}"


def test_multihop_same_l1_pullin_and_zero_cross_pen_bleed():
    pg = _make_multihop_noxh_and_eag_page()
    b0 = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    B, N = b0["mask0"].shape
    m0 = b0["mask0"][0] > 0
    pos0 = b0["pos"][0]
    orig0 = torch.as_tensor(pg.index, dtype=torch.long)[pos0]
    links0 = flat_links(b0, full=True)
    _, ext0, _, gl10, ep_meta0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    ref = UnifiedObjectRefinerV62(dim=32, obj_mask_p=0.0).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.zero_()
        # Set edge_mlp bias = +1.5 (same_p ~ 0.818 >= 0.65 -> triggers multi-hop same_l1 CC pull-in,
        # while < 0.85 so cross-style 1-hop pull-in stays OFF!)
        ref.edge_mlp[-1].bias.fill_(1.5)
        ref.obj_mlp[-1].bias[0] = 5.0
        ref.bc_mlp[0].weight.fill_(1.0)
        ref.bc_mlp[1].weight[0, 1] = 2.0
        ref.bc_mlp[1].weight[1, 1] = -2.0
        ref.bc_mlp[3].weight[0, 0] = 3.0
        ref.bc_mlp[3].weight[0, 1] = -3.0
        ref.bc_mlp[3].bias[1] = 4.0

    # Map original shape ids -> window token positions
    tok_of = {int(orig0[i]): i for i in range(N) if m0[i]}
    z_in = torch.full((B, N), -3.0)
    z_in[0, tok_of[0]] = 5.0  # ONLY the solid Elbow seed (shape 0) is confident!
    h_dummy = torch.zeros((B, N, 32))
    v62_ctx = {"links": links0, "e_state": None, "r_ext": ext0, "r_geo_l1": gl10, "aff_logit": None}

    with torch.inference_mode():
        z_out, st = ref(h_dummy, z_in, b0, links0, ep_meta0, stroke_classes=1, v62_ctx=v62_ctx)

    in_cand = st["in_cand"].reshape(B, N)[0]
    # 1. ALL 10 collinear same-pen micro-dashes (hop = 1..10!) MUST enter in_cand and get rescued (> +1.5)!
    for sid in range(1, 11):
        ti = tok_of[sid]
        assert bool(in_cand[ti]), f"Micro-dash hop {sid} failed to enter in_cand via multi-hop same_l1 CC pull-in!"
        assert float(z_out[0, ti] - z_in[0, ti]) > 1.5, f"Micro-dash hop {sid} was not rescued: delta={float(z_out[0, ti] - z_in[0, ti])}"

    # 2. Cross-pen EAG louver (shape 11) touching the seed MUST NOT enter in_cand (delta == 0.0)!
    t_eag = tok_of[11]
    assert not bool(in_cand[t_eag]), "Cross-pen EAG stroke leaked into in_cand!"
    assert abs(float(z_out[0, t_eag] - z_in[0, t_eag])) < 1e-6

    # 3. Isolated same-pen BG micro-dash chain (shapes 12..16, comp_max_p < 0.35) MUST NOT enter in_cand!
    for sid in range(12, 17):
        ti = tok_of[sid]
        assert not bool(in_cand[ti]), f"Isolated BG micro-dash {sid} falsely entered in_cand!"
        assert abs(float(z_out[0, ti] - z_in[0, ti])) < 1e-6

    # 4. Negative z_obj suppresses spiked FP BG cluster (< -1.5)
    with torch.no_grad():
        ref.obj_mlp[-1].bias[0] = -5.0
    z_bg = torch.full((B, N), -6.0)
    for sid in range(12, 17):
        z_bg[0, tok_of[sid]] = 1.0
    with torch.inference_mode():
        z_bg_out, _ = ref(h_dummy, z_bg, b0, links0, ep_meta0, stroke_classes=1, v62_ctx=v62_ctx)
    for sid in range(12, 17):
        assert float(z_bg_out[0, tok_of[sid]] - z_bg[0, tok_of[sid]]) < -1.5


def test_exact_invariance_with_nonzero_weights_and_trunk_context():
    pg, _ = _make_micro_dash_and_grid_page(n_micro=10)
    b0 = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    N = b0["mask0"].shape[1]
    m0 = b0["mask0"][0] > 0
    pos0 = b0["pos"][0]
    links0 = flat_links(b0, full=True)
    _, ext0, _, gl10, ep0 = directed_junction_geometry_v58(b0, links0[0], links0[1], links0[2], b0["x"], style=True)

    torch.manual_seed(162)
    ref = UnifiedObjectRefinerV62(dim=32, e_state_dim=16, obj_mask_p=0.0).eval()
    with torch.no_grad():
        ref.bc_mlp[-1].weight.normal_(0.0, 0.25)
        ref.bc_mlp[-1].bias.normal_(0.0, 0.1)

    h_base = torch.randn(len(pg), 32)
    z_base = torch.linspace(-2.5, 2.5, len(pg))
    # Build deterministic edge-symmetric e_state & aff_logit keyed by unordered page-node pair (min_p, max_p)
    node_sig = torch.randn(len(pg), 16)

    def _make_ctx(links, ext, gl1, pos):
        i, j, k = links
        pi, pj = pos[i], pos[j]
        in_tr = (k & 15) > 0
        es_tr = 0.5 * (node_sig[pi[in_tr]] + node_sig[pj[in_tr]]) + (node_sig[pi[in_tr]] - node_sig[pj[in_tr]]).abs()
        aff = (node_sig[pi] * node_sig[pj]).sum(dim=-1) * 0.25
        return {"links": links, "e_state": es_tr, "r_ext": ext, "r_geo_l1": gl1, "aff_logit": aff}

    ctx0 = _make_ctx(links0, ext0, gl10, pos0)
    with torch.inference_mode():
        z_ref, _ = ref(h_base[pos0][None, :], z_base[pos0][None, :], b0, links0, ep0, stroke_classes=1, v62_ctx=ctx0)
    ref_map = {int(pos0[i]): float(z_ref[0, i]) for i in range(N) if m0[i]}

    # 1. Edge (i <-> j) swap invariance (including leave-edge-out incident-edge aggregation!)
    links_sw = (links0[1], links0[0], links0[2])
    _, ext_sw, _, gl1_sw, ep_sw = directed_junction_geometry_v58(b0, links_sw[0], links_sw[1], links_sw[2], b0["x"], style=True)
    ctx_sw = _make_ctx(links_sw, ext_sw, gl1_sw, pos0)
    with torch.inference_mode():
        z_sw, _ = ref(h_base[pos0][None, :], z_base[pos0][None, :], b0, links_sw, ep_sw, stroke_classes=1, v62_ctx=ctx_sw)
    assert float((z_sw - z_ref).abs().max()) < 1e-5, f"Edge swap broke v62 symmetry: {float((z_sw - z_ref).abs().max())}"

    # 2. 8-fold dihedral invariance (k = 1..7)
    for k in range(1, 8):
        bk = collate([dihedral(window(pg, 0, len(pg)), k)], n_levels=3, topo_mode="uni")
        mk = bk["mask0"][0] > 0
        posk = bk["pos"][0]
        lk = flat_links(bk, full=True)
        _, extk, _, gl1k, epk = directed_junction_geometry_v58(bk, lk[0], lk[1], lk[2], bk["x"], style=True)
        ctxk = _make_ctx(lk, extk, gl1k, posk)
        with torch.inference_mode():
            zk, _ = ref(h_base[posk][None, :], z_base[posk][None, :], bk, lk, epk, stroke_classes=1, v62_ctx=ctxk)
        max_d = max(abs(float(zk[0, i]) - ref_map[int(posk[i])]) for i in range(len(posk)) if mk[i])
        assert max_d < 1e-4, f"Dihedral k={k} broke UnifiedObjectRefinerV62 invariance: max|diff|={max_d}"

    # 3. Path-reversal invariance
    w_rev = window(pg, 0, len(pg))
    w_rev["pts"] = w_rev["pts"][:, ::-1, :].copy()
    b_rev = collate([w_rev], n_levels=3, topo_mode="uni")
    mr = b_rev["mask0"][0] > 0
    posr = b_rev["pos"][0]
    lr = flat_links(b_rev, full=True)
    _, extr, _, gl1r, epr = directed_junction_geometry_v58(b_rev, lr[0], lr[1], lr[2], b_rev["x"], style=True)
    ctxr = _make_ctx(lr, extr, gl1r, posr)
    with torch.inference_mode():
        zr, _ = ref(h_base[posr][None, :], z_base[posr][None, :], b_rev, lr, epr, stroke_classes=1, v62_ctx=ctxr)
    max_r = max(abs(float(zr[0, i]) - ref_map[int(posr[i])]) for i in range(len(posr)) if mr[i])
    assert max_r < 1e-4, f"Path reversal broke UnifiedObjectRefinerV62 invariance: max|diff|={max_r}"

    # 4. 0-PDF-layer invariance
    w_lay = window(pg, 0, len(pg))
    w_lay["layer"] = np.arange(len(w_lay["layer"]), dtype=w_lay["layer"].dtype)
    b_lay = collate([w_lay], n_levels=3, topo_mode="uni")
    ml = b_lay["mask0"][0] > 0
    posl = b_lay["pos"][0]
    ll = flat_links(b_lay, full=True)
    _, extl, _, gl1l, epl = directed_junction_geometry_v58(b_lay, ll[0], ll[1], ll[2], b_lay["x"], style=True)
    ctxl = _make_ctx(ll, extl, gl1l, posl)
    with torch.inference_mode():
        zl, _ = ref(h_base[posl][None, :], z_base[posl][None, :], b_lay, ll, epl, stroke_classes=1, v62_ctx=ctxl)
    max_l = max(abs(float(zl[0, i]) - ref_map[int(posl[i])]) for i in range(len(posl)) if ml[i])
    assert max_l < 1e-5, f"PDF layer scramble changed UnifiedObjectRefinerV62 output: max|diff|={max_l}"


def test_clean_zfinal_and_loss_v62_including_negative_page():
    pg, _ = _make_micro_dash_and_grid_page(n_micro=8)
    b = collate([window(pg, 0, len(pg))], n_levels=3, topo_mode="uni")
    links = flat_links(b, full=True)
    _, ext, _, gl1, ep = directed_junction_geometry_v58(b, links[0], links[1], links[2], b["x"], style=True)

    torch.manual_seed(7)
    ref = UnifiedObjectRefinerV62(dim=32, e_state_dim=16, obj_mask_p=1.0)  # 100% denoising trigger!
    with torch.no_grad():
        ref.bc_mlp[-1].weight.normal_(0.0, 0.2)
    h_d = torch.randn((1, b["mask0"].shape[1], 32), requires_grad=True)
    z_d = torch.linspace(-2.0, 2.0, b["mask0"].shape[1])[None, :].requires_grad_(True)
    in_tr = (links[2] & 15) > 0
    ctx = {"links": links, "e_state": torch.randn((int(in_tr.sum()), 16), requires_grad=True), "r_ext": ext, "r_geo_l1": gl1, "aff_logit": torch.randn(len(links[0]))}

    # Clean z_final guarantee: train() with obj_mask_p=1.0 MUST produce bit-identical z_final to eval()!
    ref.eval()
    with torch.inference_mode():
        z_eval, _ = ref(h_d.detach(), z_d.detach(), b, links, ep, stroke_classes=1, v62_ctx=ctx)
    ref.train()
    z_tr, st_tr = ref(h_d, z_d, b, links, ep, stroke_classes=1, v62_ctx=ctx)
    assert float((z_tr.detach() - z_eval).abs().max()) < 1e-5, "Denoising corrupted z_final during train()!"

    # Auxiliary denoising + hard-boundary same_l1 loss trains ALL submodules including e_state_proj, edge_enc, edge_mlp, obj_mlp, bc_mlp
    loss = object_centric_loss_v62(ref, st_tr, b)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    for name, p in (
        ("e_state_proj", ref.e_state_proj.weight),
        ("edge_enc", ref.edge_enc[1].weight),
        ("edge_mlp", ref.edge_mlp[1].weight),
        ("obj_mlp", ref.obj_mlp[1].weight),
        ("bc_mlp", ref.bc_mlp[-1].weight),
    ):
        assert p.grad is not None and float(p.grad.abs().max()) > 0.0, f"Zero gradient in {name}!"

    # Negative-only page (label == 0 everywhere): MUST still incur positive FP cluster loss!
    b_neg = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b_neg["label"] = torch.zeros_like(b_neg["label"])
    ref.zero_grad()
    z_fp = torch.full((1, b_neg["mask0"].shape[1]), 1.5, requires_grad=True)
    _, st_neg = ref(h_d.detach().requires_grad_(True), z_fp, b_neg, links, ep, stroke_classes=1, v62_ctx=ctx)
    loss_neg = object_centric_loss_v62(ref, st_neg, b_neg)
    assert torch.isfinite(loss_neg) and float(loss_neg.item()) > 0.0
    loss_neg.backward()
    assert ref.obj_mlp[1].weight.grad is not None and float(ref.obj_mlp[1].weight.grad.abs().max()) > 0.0


def test_decode_objects_v61_shared_flange_length_filter():
    # Duct {0 (long wall 80), 1 (long wall 80), 2 (short shared flange 15)} + Elbow {3 (arc 40), 4 (arc 35)}
    # Flange 2 touches BOTH 3 & 4 (<= 0.65*40=26) -> MUST be shared!
    # Long wall 0 touches 3 (80 > 26 and only 1 neighbor stroke) -> MUST NOT be shared!
    prob = np.array([0.95, 0.95, 0.92, 0.96, 0.94, 0.02], dtype=np.float32)
    lengths = np.array([80.0, 80.0, 15.0, 40.0, 35.0, 10.0], dtype=np.float32)
    edges = (
        np.array([[0, 1], [0, 2], [1, 2], [0, 3], [2, 3], [2, 4], [3, 4], [4, 5]], dtype=np.int64),
        np.array([4.0, 3.0, 3.0, -3.5, -3.5, -3.5, 4.0, -5.0], dtype=np.float32),
    )
    inst, objs = decode_objects_v61(prob, edges, thr=0.50, shared_boundary=True, lengths=lengths)
    assert len(objs) == 2
    elbow_obj = objs[int(inst[3])]
    assert 2 in elbow_obj["shared_strokes"], f"Short shared flange 2 should be shared, got {elbow_obj}"
    assert 0 not in elbow_obj["shared_strokes"], f"Long wall 0 must NOT be added to shared_strokes, got {elbow_obj}"


def test_param_budget_cli_presets_and_multistep_grad_flow():
    # 1. Production parameter budget: openstroke62-poly is STILL smaller than openstroke60-poly!
    m60_p = build("openstroke60-poly", N_FEATURES, img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)
    m62_p = build("openstroke62-poly", N_FEATURES, img_pretrained=False)
    n60_p = sum(p.numel() for p in m60_p.parameters())
    n62_p = sum(p.numel() for p in m62_p.parameters())
    assert n62_p < n60_p, f"openstroke62-poly (0 6cls) should still be smaller than v60-poly: {n62_p} vs {n60_p}"

    m60_l = build("openstroke60-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    m62_l = build("openstroke62-line", N_FEATURES, img_pretrained=False, stroke_classes=3)
    n60_l = sum(p.numel() for p in m60_l.parameters())
    n62_l = sum(p.numel() for p in m62_l.parameters())
    assert 22_000 < (n62_l - n60_l) < 32_000, f"Expected ~26.5K new params for v62-line, got +{n62_l - n60_l}"

    # 2. param_groups lr_scale: 2.0x on obj_refiner_v62, 0.1x on ResNet
    pgs = param_groups(m62_p, weight_decay=0.01, slow_image=True)
    id_to_lr = {id(p): g["lr_scale"] for g in pgs for p in g["params"]}
    assert id_to_lr[id(m62_p.obj_refiner_v62.e_state_proj.weight)] == 2.0
    assert id_to_lr[id(m62_p.obj_refiner_v62.edge_enc[1].weight)] == 2.0
    assert id_to_lr[id(m62_p.obj_refiner_v62.edge_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m62_p.obj_refiner_v62.obj_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m62_p.obj_refiner_v62.bc_mlp[1].weight)] == 2.0
    assert id_to_lr[id(m62_p.img.stem[0].weight)] == 0.1

    # 3. CLI presets & describe_arch
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap_p = ap.parse_args(["--model", "openstroke62-poly", "--data", "dummy"])
    finalize(ap_p)
    assert ap_p.obj_v62 is True and ap_p.group_head is False and ap_p.edge_head is False
    assert ap_p.select_by == "object" and abs(float(ap_p.dash_aug) - 0.45) < 1e-6
    assert describe_arch(m62_p.config) == "openstroke62-poly"

    ap_l = ap.parse_args(["--model", "openstroke62-line", "--data", "dummy"])
    finalize(ap_l)
    assert ap_l.obj_v62 is True and ap_l.group_head is False and ap_l.select_by == "stroke"
    assert describe_arch(m62_l.config).startswith("openstroke62-line")

    # 4. 3-step CPU training loop on BOTH openstroke62-poly (NO ocls!) & openstroke62-line (3-class, NO oinst!)
    small_no_eg = {k: v for k, v in SMALL.items() if k not in ("edge_head", "edge_pairs", "group_head")}
    torch.manual_seed(21)
    pg_p, _ = _make_micro_dash_and_grid_page()
    mp = build("openstroke62-poly", N_FEATURES, stroke_classes=1, **small_no_eg).train()
    opt_p = torch.optim.AdamW(param_groups(mp, 0.01), lr=2e-3)
    bp = collate([window(pg_p, 0, len(pg_p))], n_levels=3, topo_mode="uni")
    bp.pop("ocls", None)
    for _ in range(3):
        opt_p.zero_grad()
        zp = mp(bp)
        lm, _ = loss_v2(zp, bp, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v62(mp.obj_refiner_v62, mp.last_obj_v62, bp)
        (lm + OBJ_V62_LOSS_W * lo).backward()
        opt_p.step()
    assert float(mp.obj_refiner_v62.bc_mlp[-1].weight.detach().abs().max()) > 0.0
    assert float(mp.obj_refiner_v62.e_state_proj.weight.detach().abs().max()) > 0.0

    pg_l = _make_line_run_page()
    ml = build("openstroke62-line", N_FEATURES, stroke_classes=3, **small_no_eg).train()
    opt_l = torch.optim.AdamW(param_groups(ml, 0.01), lr=2e-3)
    bl = collate([window(pg_l, 0, len(pg_l))], n_levels=3, topo_mode="uni")
    for _ in range(3):
        opt_l.zero_grad()
        zl = ml(bl)
        lm, _ = hierarchical_line_loss_v59(zl, bl, pos_weight=2.0, alpha=0.5, lovasz=0.5)
        lo = object_centric_loss_v62(ml.obj_refiner_v62, ml.last_obj_v62, bl)
        (lm + OBJ_V62_LOSS_W * lo).backward()
        opt_l.step()
    assert float(ml.obj_refiner_v62.bc_mlp[-1].weight.detach().abs().max()) > 0.0
    assert float(ml.obj_refiner_v62.e_state_proj.weight.detach().abs().max()) > 0.0
