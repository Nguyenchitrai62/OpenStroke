"""Unit tests for F353: multi-segment chained tc=2 ribbon augmentation, page_ctx-consistent sparse_bg,
object_eval min_len=50 diagnostic, openstroke64-line zero-architecture-drift parity, and balanced split."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from openstroke import data as D
from openstroke import folds as F
from openstroke import object_eval as oe
from openstroke.models import ARCHS, build as build_model
from openstroke.train import PRESETS, adapt_dataset_heads


def _make_straight_window(segs: list[tuple[float, float, float, float]], labels, oinsts, oclss, *,
                          rgb=(1.0, 0.0, 0.0), width=1.0, extra_edges=None) -> dict:
    """Build a synthetic window dict matching openstroke.data.window() schema."""
    n = len(segs)
    n_pts = 16
    x = np.zeros((n, D.N_FEATURES), dtype=np.float32)
    xy = np.zeros((n, 2), dtype=np.float64)
    pts = np.zeros((n, n_pts, 2), dtype=np.float32)
    length = np.zeros(n, dtype=np.float32)
    t_s = (np.arange(n_pts, dtype=np.float64) + 0.5) / n_pts - 0.5
    for i, (x0, y0, x1, y1) in enumerate(segs):
        dx, dy = x1 - x0, y1 - y0
        L = float(np.hypot(dx, dy))
        length[i] = L
        xy[i] = [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
        pts[i] = (t_s[:, None] * np.array([[dx, dy]])).astype(np.float32)
        bw, bh = abs(dx), abs(dy)
        diag = max(float(np.hypot(bw, bh)), 1e-6)
        ang = float(np.arctan2(dy, dx))
        x[i, D._I["log_len"]] = np.log1p(L)
        x[i, D._I["log_bbox_w"]] = np.log1p(bw)
        x[i, D._I["log_bbox_h"]] = np.log1p(bh)
        x[i, D._I["log_bbox_diag"]] = np.log1p(diag)
        x[i, D._I["elong"]] = min(bw, bh) / max(bw, bh, 1e-6)
        x[i, D._I["fill_ratio"]] = L / diag / 10.0
        x[i, D._I["dir_cos2"]] = np.cos(2.0 * ang)
        x[i, D._I["dir_sin2"]] = np.sin(2.0 * ang)
        x[i, D._I["dir_coherence"]] = 1.0
        x[i, D._I["log_nseg"]] = np.log1p(1.0)
        x[i, D._I["frac_l"]] = 1.0
        x[i, D.TYPE_COLS[0]] = 1.0
        x[i, D.HAS_STROKE] = 1.0
        x[i, D.STROKE] = rgb
        x[i, D.LOG_WIDTH] = np.log1p(10.0 * width)
        x[i, D._I["stroke_opacity"]] = 1.0
    D._refresh_style_shares(x)
    pos = np.arange(100, 100 + n, dtype=np.int64)
    if extra_edges is None:
        e = np.zeros((0, 2), dtype=np.int64)
        ek = np.zeros((0,), dtype=np.int64)
    else:
        e = np.asarray([(pos[a], pos[b]) for a, b, _ in extra_edges], dtype=np.int64)
        ek = np.asarray([k for _, _, k in extra_edges], dtype=np.int64)
    return {
        "x": x, "xy": xy, "pts": pts,
        "layer": np.zeros(n, dtype=np.int64),
        "label": np.asarray(labels, dtype=np.int64),
        "length": length,
        "ylayer": np.zeros(n, dtype=np.float32),
        "pos": pos,
        "lw": np.ones(n, dtype=np.float32),
        "mode": np.full(n, 2, dtype=np.int64),
        "ltab": np.zeros((1, D.MAX_TOKENS), dtype=np.int64),
        "page_ctx": np.array([np.log1p(20000) / 12.0, 0.5, 0.8, 0.8, 0.7, 0.9], dtype=np.float32),
        "style": np.zeros(n, dtype=np.int64),
        "edges": e,
        "ekind": ek,
        "oinst": np.asarray(oinsts, dtype=np.int64),
        "ocls": np.asarray(oclss, dtype=np.int64),
        "octr": xy.astype(np.float32).copy(),
    }


def test_chain_straight_ribbons_respects_fire_classes_and_instances_and_remaps_edges():
    """Chained multi-segment tc=2 ribbons MUST NEVER cross label (main/branch/other), oinst, or ocls boundaries,
    and MUST remap external graph edges from absorbed chain tail segments onto the surviving keeper pos."""
    # Chain A: 3 touching segments of FIRE `main` (label=1, oinst=10, ocls=0)
    # Chain B: 3 touching segments of FIRE `branch` apt 1 (label=2, oinst=11, ocls=0) touching Chain A's end!
    # Chain C: 2 touching segments of FIRE `branch` apt 2 (label=2, oinst=12, ocls=0) touching Chain B's end!
    # Chain D: 2 touching background wall segments (label=0, oinst=-1, ocls=0) touching Chain C's end!
    # External junction E: perpendicular branch touching middle of Chain A (seg 1)
    segs = [
        (0.0, 0.0, 100.0, 0.0),      # 0: main inst=10
        (100.0, 0.0, 200.0, 0.0),    # 1: main inst=10 (bent at 200,0 -> 200,100)
        (200.0, 0.0, 200.0, 100.0),  # 2: main inst=10
        (200.0, 100.0, 300.0, 100.0),  # 3: branch inst=11 (touches seg 2!)
        (300.0, 100.0, 300.0, 200.0),  # 4: branch inst=11
        (300.0, 200.0, 400.0, 200.0),  # 5: branch inst=11
        (400.0, 200.0, 500.0, 200.0),  # 6: branch inst=12 (touches seg 5, different apt!)
        (500.0, 200.0, 500.0, 300.0),  # 7: branch inst=12
        (500.0, 300.0, 600.0, 300.0),  # 8: bg inst=-1 (touches seg 7!)
        (600.0, 300.0, 600.0, 400.0),  # 9: bg inst=-1
        (150.0, 0.0, 150.0, -80.0),    # 10: external stub (label=2, inst=99) touching seg 1 via edge!
    ]
    labels = [1, 1, 1, 2, 2, 2, 2, 2, 0, 0, 2]
    oinsts = [10, 10, 10, 11, 11, 11, 12, 12, -1, -1, 99]
    oclss = [0] * len(segs)
    # Edge from external stub 10 -> seg 1 (middle of Chain A) AND seg 2 -> seg 3 (main -> branch)
    w = _make_straight_window(segs, labels, oinsts, oclss, extra_edges=[(10, 1, 17), (2, 3, 17)])

    tgt = np.arange(len(segs), dtype=np.int64)
    ep_a = np.asarray([[s[0], s[1]] for s in segs], dtype=np.float64)
    ep_b = np.asarray([[s[2], s[3]] for s in segs], dtype=np.float64)
    hw = np.full(len(segs), 0.8, dtype=np.float64)
    sid = np.zeros(len(segs), dtype=np.int64)  # IDENTICAL visual pen across ALL strokes (worst-case stress test!)

    rng = np.random.default_rng(7)
    res = D._chain_straight_ribbons(w, tgt, ep_a, ep_b, hw, sid, rng, 16, max_segs=10)
    assert res is not None
    out, old_to_new, chained_local = res

    # Must have merged into fewer tokens while keeping ALL 5 distinct (label, oinst) groups strictly separate!
    assert len(out["x"]) < len(segs)
    # Check every surviving (label, oinst) pair is still present and pure
    surv_groups = set(zip(out["label"].tolist(), out["oinst"].tolist()))
    assert surv_groups == {(1, 10), (2, 11), (2, 12), (0, -1), (2, 99)}

    # Check chained ribbons have real multi-segment type_fs (tc=2) geometry (nseg >= 12) and matched length
    ch_rows = np.unique(old_to_new[tgt[chained_local]][old_to_new[tgt[chained_local]] >= 0])
    assert len(ch_rows) >= 2
    assert (out["x"][ch_rows, D._I["type_fs"]] > 0.5).all()
    assert (out["x"][ch_rows, D.HAS_FILL] > 0.5).all()
    assert (out["x"][ch_rows, D.HAS_STROKE] > 0.5).all()
    assert (np.expm1(out["x"][ch_rows, D._I["log_nseg"]]) >= 11.5).all()
    assert np.allclose(out["length"][ch_rows], np.expm1(out["x"][ch_rows, D._I["log_len"]]), rtol=1e-3)

    # External stub (10, inst=99) MUST still have an edge to Chain A (inst=10) after seg 1 was absorbed!
    pos_ext = int(out["pos"][out["oinst"] == 99][0])
    pos_main = set(out["pos"][out["oinst"] == 10].tolist())
    e = out["edges"]
    assert len(e) >= 1
    assert (e[:, 0] != e[:, 1]).all(), "No self-loops allowed"
    touches_ext_main = any((int(a) == pos_ext and int(b) in pos_main) or (int(b) == pos_ext and int(a) in pos_main) for a, b in e)
    assert touches_ext_main, "External junction edge must survive chain absorption via pos remapping"

    # Full collate must succeed cleanly with zero NaN/Inf
    b = D.collate([out])
    assert torch.isfinite(b["x"]).all() and torch.isfinite(b["pts"]).all()
    assert b["emask"].any()


def test_sparse_bg_updates_page_ctx_on_positive_and_noop_on_negative():
    """sparse_bg must shrink page_ctx[0] & update style shares on positive windows, and be a strict no-op on negatives."""
    segs = [(float(i * 10), 0.0, float(i * 10 + 8), 0.0) for i in range(120)]
    labels_pos = [1] * 10 + [0] * 110
    labels_neg = [0] * 120
    aug = D.Augment(fliplr=0.0, rot90=False, scale=0.0, color=0.0, gray=0.0, restyle=0.0, drop_tokens=0.0, sparse_bg=1.0)

    # Positive window: both global-sparse & spatial-zone exterior clearing modes must keep 100% FG, drop BG,
    # lower page_ctx[0], and stay finite (verify across multiple seeds covering both modes!)
    segs_2d = [(float((i % 12) * 20), float((i // 12) * 20), float((i % 12) * 20 + 12), float((i // 12) * 20)) for i in range(120)]
    w_pos = _make_straight_window(segs_2d, labels_pos, [1] * 10 + [-1] * 110, [0] * 120, extra_edges=[(0, 1, 17), (1, 50, 17)])
    old_pctx0 = float(w_pos["page_ctx"][0])
    for seed in (123, 124, 125, 126, 127):
        out_pos = D.augment(w_pos, aug, np.random.default_rng(seed))
        assert int((out_pos["label"] > 0).sum()) == 10, "Must keep 100% of positive strokes"
        assert len(out_pos["x"]) < 105, "Must drop substantial background strokes in both sparse_bg modes"
        assert float(out_pos["page_ctx"][0]) < old_pctx0, "page_ctx[0] (log_n_page) must decrease after sparse_bg"
        assert 0.0 < float(out_pos["page_ctx"][1]) <= 1.0
        b = D.collate([out_pos])
        assert torch.isfinite(b["x"]).all() and torch.isfinite(b["page_ctx"]).all()

    # Negative window: strict NO-OP (preserves 0 pt FP behavior on negative schematics!)
    w_neg = _make_straight_window(segs, labels_neg, [-1] * 120, [0] * 120)
    old_n = len(w_neg["x"])
    old_ctx = w_neg["page_ctx"].copy()
    out_neg = D.augment(w_neg, aug, np.random.default_rng(123))
    assert len(out_neg["x"]) == old_n
    assert np.allclose(out_neg["page_ctx"], old_ctx)


def test_object_eval_min_len_50_filters_micro_stubs_and_keeps_real_networks():
    """stroke_counts(min_len=50) filters <50pt micro-stubs/specks while preserving exact default behavior at min_len=0."""
    # Page with 1 real 1000pt network (2 strokes of 500pt, oinst=0) + 4 tiny 2pt stubs (oinst=1..4) + 3 tiny 3pt FP specks
    page = types.SimpleNamespace(
        stem="syn_plumb",
        mode="plumbing",
        label=np.array([1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.int64),
        length=np.array([500.0, 500.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float64),
        oinst=np.array([0, 0, 1, 2, 3, 4, -1, -1, -1], dtype=np.int64),
        ocls=None,
    )
    # Model catches the 1000pt network cleanly + misses the 4 tiny 2pt stubs + fires on 3 tiny 3pt FP specks
    prob = np.array([0.9, 0.9, 0.05, 0.05, 0.05, 0.05, 0.4, 0.4, 0.4], dtype=np.float32)
    edges = (np.array([[0, 1]], dtype=np.int64), np.array([3.0], dtype=np.float32))

    assert oe.has_micro_objects([page], min_len=50.0) is True
    c_all = oe.stroke_counts(page, prob, 0.20, edges, min_len=0.0)
    c_50 = oe.stroke_counts(page, prob, 0.20, edges, min_len=50.0)
    assert list(c_all) == [1.0, 4.0, 5.0]    # 1 matched, 4 pred (1 real + 3 specks), 5 gt (1 real + 4 stubs)
    assert list(c_50) == [1.0, 1.0, 1.0]     # 100% perfect on real >=50pt pipe networks!


def test_openstroke64_line_architecture_zero_drift_and_sparse_bg_adapt():
    """Confirm 0 architecture/param changes on openstroke64-line (FIRE 3-cls & PLUMBING binary) and sparse_bg=0.18 default."""
    m_fire = build_model("openstroke2", D.N_FEATURES, **{**ARCHS["openstroke64-line"], "stroke_classes": 3, "img_pretrained": False})
    m_plumb = build_model("openstroke2", D.N_FEATURES, **{**ARCHS["openstroke64-line"], "stroke_classes": 1, "img_pretrained": False})
    assert sum(p.numel() for p in m_fire.parameters()) == 17_624_603
    assert sum(p.numel() for p in m_plumb.parameters()) == 17_614_255
    assert PRESETS["openstroke64-line"][1]["sparse_bg"] == pytest.approx(0.22)
    # Historical presets untouched
    assert "sparse_bg" not in PRESETS["openstroke63-line"][1]
    assert "sparse_bg" not in PRESETS["openstroke62-line"][1]

    # Warm-start adaptation sets sparse_bg=0.22 for obj_v64 line runs unless explicitly overridden
    class _DummyPage:
        mode = "plumbing"
        label = np.array([0, 1], dtype=np.int64)
        def __len__(self): return 2

    args = types.SimpleNamespace(
        arch="openstroke64-line", graph_topo_uni=True, obj_v64=True, stroke_classes=0,
        sparse_bg=0.0, ribbon_aug=0.25, dash_aug=0.35, _explicit=set(), protocol=None,
    )
    adapt_dataset_heads(args, {"class_names": ["other", "pipe"]}, {"p1": _DummyPage()}, lambda *a, **k: None)
    assert args.sparse_bg == pytest.approx(0.22)

    # Explicit CLI override sparse_bg=0.0 wins
    args_exp = types.SimpleNamespace(
        arch="openstroke64-line", graph_topo_uni=True, obj_v64=True, stroke_classes=0,
        sparse_bg=0.0, ribbon_aug=0.25, dash_aug=0.35, _explicit={"sparse_bg"}, protocol=None,
    )
    adapt_dataset_heads(args_exp, {"class_names": ["other", "pipe"]}, {"p1": _DummyPage()}, lambda *a, **k: None)
    assert args_exp.sparse_bg == pytest.approx(0.0)


def test_plumbing_v8_balanced_split_history_zero_leakage():
    """Verify committed balanced split metadata for plumbing_v8_balanced."""
    hist = Path(__file__).resolve().parents[1] / "research" / "dataset_history" / "plumbing_v8_balanced"
    f_path = hist / "folds.json"
    p_path = hist / "protocol.json"
    if not f_path.exists():
        pytest.skip("balanced split history not exported yet")
    fd = F.load(f_path)
    pr = json.loads(p_path.read_text(encoding="utf-8"))
    assert fd["status"] == "confirmed" and fd["k"] == 1
    cohorts = pr["report_cohorts"]
    assert set(cohorts.keys()) == {"val_lan_tc0", "val_lan_tc2", "val_sql", "val_viewer", "val_neg_sch", "val_neg_hvac"}
    val_all = set().union(*cohorts.values())
    assert len(val_all) == 58
    assert not (set(pr["train_diag_stems"]) & val_all)

    local_ds = Path(__file__).resolve().parents[1] / "datasets" / "plumbing_v8_balanced"
    if local_ds.exists():
        mf = json.loads((local_ds / "manifest.json").read_text(encoding="utf-8"))
        res, warn = F.resolve(mf, F.load(local_ds / "folds.json"))
        assert warn == []
        assert sum(1 for _, fl, _ in res if fl != 0) == 673
        assert sum(1 for _, fl, _ in res if fl == 0) == 58


def test_real_plumbing_page_chained_ribbon_and_sparse_bg_smoke(tmp_path):
    """End-to-end smoke test on a real plumbing_v8_balanced page with ribbon_aug=1.0 & sparse_bg=1.0."""
    local_ds = Path(__file__).resolve().parents[1] / "datasets" / "plumbing_v8_balanced"
    sample = local_ds / "lan_chicland_dn_75fbdb57_p006.npz"
    if not sample.exists():
        pytest.skip("local plumbing_v8_balanced dataset not present")
    page = D.load_page(local_ds, sample.stem, "plumbing", tmp_path, graph="g5c1")
    w = D.window(page, 0, min(len(page), 16384))
    aug = D.Augment(
        fliplr=0.5, rot90=True, rot_free=0.35, scale=0.5, color=0.5, gray=0.1,
        restyle=0.75, restyle_mode="line", drop_tokens=0.05,
        ribbon_aug=1.0, dash_aug=0.35, sparse_bg=1.0,
    )
    out = D.augment(w, aug, np.random.default_rng(42))
    assert len(out["x"]) > 0
    assert (out["label"] > 0).any(), "Foreground strokes must survive chained ribbon + sparse_bg"
    assert (out["x"][:, D._I["type_fs"]] > 0.5).any(), "ribbon_aug=1.0 must synthesize type_fs (tc=2) shapes"
    b = D.collate([out])
    assert torch.isfinite(b["x"]).all() and torch.isfinite(b["pts"]).all() and torch.isfinite(b["page_ctx"]).all()


def test_style_global_v49_synced_v_out_and_page_mod_dropout():
    """F356: page_gate_drop_p=1.0 during train() must drop BOTH v_out and pg_upd (while keeping s_out & eval() exact)."""
    from openstroke.models.openstroke49 import StyleGlobalV49

    torch.manual_seed(0)
    mod = StyleGlobalV49(dim=32, heads=2, page_gate=True, page_gate_drop_p=1.0)
    # Give non-zero weights to out & page_mod so dropout effect is directly measurable
    with torch.no_grad():
        mod.out.weight.normal_(0.0, 0.2)
        mod.page_mod.weight.normal_(0.0, 0.2)
    segs = [(float(i * 10), 0.0, float(i * 10 + 8), 0.0) for i in range(16)]
    w = _make_straight_window(segs, [1] * 4 + [0] * 12, [0] * 4 + [-1] * 12, [0] * 16)
    b = D.collate([w])
    h = torch.randn(1, 16, 32)

    mod.eval()
    with torch.no_grad():
        y_eval = mod(h, b)
        pg_eval = mod.last_page_logit.clone()
    assert torch.isfinite(y_eval).all() and torch.isfinite(pg_eval).all()

    # In train() with page_gate_drop_p=1.0, v_out & pg_upd are both zeroed, changing output vs eval()
    # while still emitting last_page_logit for supervision!
    mod.train()
    mod.style_drop_p = 0.0
    with torch.no_grad():
        y_drop = mod(h, b)
        pg_drop = mod.last_page_logit.clone()
    assert torch.allclose(pg_eval, pg_drop, atol=1e-5), "last_page_logit supervision must stay intact"
    assert (y_eval - y_drop).abs().max().item() > 1e-3, "v_out + pg_upd dropout must actually change h in train()"


def test_plumbing_v9_notext_zero_okr_qc_and_zero_leakage():
    """Verify plumbing_v9_notext history & local dataset carry 0 OKR/QC pages, 0 mislabeled neg_hvac, 0 warnings."""
    hist = Path(__file__).resolve().parents[1] / "research" / "dataset_history" / "plumbing_v9_notext"
    f_path = hist / "folds.json"
    p_path = hist / "protocol.json"
    if not f_path.exists():
        pytest.skip("plumbing_v9_notext history not exported yet")
    fd = F.load(f_path)
    pr = json.loads(p_path.read_text(encoding="utf-8"))
    assert fd["status"] == "confirmed" and fd["k"] == 1
    cohorts = pr["report_cohorts"]
    assert set(cohorts.keys()) == {"val_lan_tc0", "val_lan_tc2", "val_sql", "val_viewer", "val_neg_sch", "val_neg_hvac"}
    val_all = set().union(*cohorts.values())
    assert len(val_all) == 59
    assert not any("okr" in s.lower() or "_qc_" in s.lower() for s in val_all)
    assert "neg_hvac_2025_oct_q1_f7616579_p012" not in val_all
    assert "neg_hvac_2023_les_hn_f3a6e0ea_p038" not in val_all

    local_ds = Path(__file__).resolve().parents[1] / "datasets" / "plumbing_v9_notext"
    if local_ds.exists():
        mf = json.loads((local_ds / "manifest.json").read_text(encoding="utf-8"))
        stems = [r["stem"] for r in mf["records"]]
        assert not any("okr" in s.lower() or "_qc_" in s.lower() for s in stems)
        res, warn = F.resolve(mf, F.load(local_ds / "folds.json"))
        assert warn == []
        assert sum(1 for _, fl, _ in res if fl != 0) == 594
        assert sum(1 for _, fl, _ in res if fl == 0) == 59
