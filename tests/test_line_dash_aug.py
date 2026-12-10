"""F317: ``dashize_window(line=True)`` -- CAD pipe linetypes for 1D networks (FIRE / PLUMBING).

Checks on a synthetic 3-class FIRE page (main / branch / background) that the 1D mode
  - produces the long-dash regime (18-45 pt dashes, gaps up to 36 pt) as well as medium and dense short dashes, no micro-dashes;
  - keeps every dash child on its parent's label, and labels grey dash-dot fillers ``other`` (0) with a grey pen;
  - explodes one pipe class at a time in some windows (main dashed, branch solid);
  - keeps the token budget, finite features and edges that point at live tokens;
  - runs through ``augment`` (restyle_mode="line"), ``collate`` and an OpenStroke60-Line forward pass;
  - is the default for 1D datasets (``adapt_dataset_heads`` sets ``dash_aug=0.35``) unless set on the command line.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from openstroke.data import STROKE, Augment, augment, collate, dashize_window, page_from_arrays, window
from openstroke.features import N_FEATURES
from openstroke.models import build

from test_os57 import SMALL


def _fire_page():
    shapes, labels = [], []
    seq = 1

    def add(a, b, color, width, lab):
        nonlocal seq
        shapes.append({"items": [["l", list(a), list(b)]], "type": "s", "color": color, "width": width,
                       "dashes": "[] 0", "closePath": False, "seqno": seq})
        labels.append(lab)
        seq += 1

    # main: 4 long straight runs, black 2.82 pt (label 1)
    for k in range(4):
        y = 100.0 + 150.0 * k
        add((50.0, y), (650.0, y), [0.0, 0.0, 0.0], 2.82, 1)
    # branch: 24 runs of 160 pt teeing off the mains, black 0.84 pt (label 2)
    for k in range(4):
        y = 100.0 + 150.0 * k
        for j in range(6):
            x = 80.0 + 100.0 * j
            add((x, y), (x, y + 140.0), [0.0, 0.0, 0.0], 0.84, 2)
    # background: grey architecture lines (label 0)
    for k in range(20):
        y = 90.0 + 31.0 * k
        add((20.0, y), (700.0, y), [0.5, 0.5, 0.5], 0.0, 0)
    payload = {"shapes": shapes, "document_metadata": {"page_width": 800.0, "page_height": 800.0}}
    from openstroke.infer import payload_arrays

    arrays, _ = payload_arrays(payload, mode="fire")
    n = len(shapes)
    arrays["label"] = np.asarray(labels, dtype=np.uint8)
    arrays["ocls"] = np.zeros(n, dtype=np.int8)
    arrays["oinst"] = np.full(n, -1, dtype=np.int32)
    arrays["octr"] = np.full((n, 2), np.nan, dtype=np.float32)
    return page_from_arrays(arrays, "fire_dash", mode="fire", graph="contact", no_layers=True)


def test_line_dash_regimes_labels_fillers_edges():
    pg = _fire_page()
    long_seen = short_seen = filler_seen = single_class_seen = False
    for seed in range(60):
        rng = np.random.default_rng(1000 + seed)
        w = window(pg, 0, len(pg))
        n0 = len(w["x"])
        lab0 = w["label"].copy()
        pos0 = w["pos"].copy()
        w2 = dashize_window(w, rng, max_added=1500, max_dashes_per_shape=200, line=True)
        assert np.isfinite(w2["x"]).all() and np.isfinite(w2["xy"]).all() and np.isfinite(w2["pts"]).all()
        assert len(w2["x"]) <= n0 + 1500
        live = set(w2["pos"].tolist())
        if len(w2["edges"]):
            assert all(int(u) in live and int(v) in live and u != v for u, v in w2["edges"].tolist())
        if len(w2["x"]) == n0:
            continue
        # tokens kept from the original window keep their labels
        kept = np.isin(pos0, w2["pos"])
        n_kept = int(kept.sum())
        assert np.array_equal(w2["label"][:n_kept], lab0[kept])
        new_lab = w2["label"][n_kept:]
        new_x = w2["x"][n_kept:]
        new_len = w2["length"][n_kept:]
        grey = np.abs(new_x[:, STROKE].astype(np.float64) - new_x[:, STROKE[0]][:, None]).max(1) < 1e-6
        grey &= (new_x[:, STROKE[0]] > 0.3) & (new_x[:, STROKE[0]] < 0.7)
        # exploded parents and their labels
        gone = ~kept
        parents_lab = set(lab0[gone].tolist())
        assert set(new_lab.tolist()) <= parents_lab | {0}
        assert float(new_len.min()) > 0.5, "1D mode never makes micro-dashes"
        med = float(np.median(new_len))
        long_seen |= med >= 18.0
        short_seen |= med <= 5.0
        fg_parents = set(lab0[gone][lab0[gone] > 0].tolist())
        single_class_seen |= len(fg_parents) == 1
        # fillers: short grey label-0 tokens whose parent was a pipe
        filler = grey & (new_lab == 0) & (new_len <= 6.01)
        if filler.any() and fg_parents:
            filler_seen = True
    assert long_seen and short_seen, (long_seen, short_seen)
    assert single_class_seen
    assert filler_seen


def test_line_dash_through_augment_collate_and_model():
    pg = _fire_page()
    m = build("openstroke60-line", N_FEATURES, stroke_classes=3, **SMALL).eval()
    aug = Augment(restyle=0.75, restyle_mode="line", ribbon_aug=0.25, dash_aug=1.0, drop_tokens=0.05)
    for seed in range(4):
        w = augment(window(pg, 0, len(pg)), aug, np.random.default_rng(7 + seed))
        assert np.isfinite(w["x"]).all()
        b = collate([w], n_levels=3, topo_mode="uni")
        with torch.inference_mode():
            z = m(b)
        assert torch.isfinite(z).all()


def test_line_dataset_defaults_dash_aug():
    from openstroke.train import adapt_dataset_heads

    pg = _fire_page()

    def run(explicit):
        a = argparse.Namespace(model="openstroke60-line", graph_topo_uni=True, stroke_classes=3,
                               class_names=["other", "main", "branch"], dash_aug=0.0, _explicit=explicit, protocol=None,
                               ribbon_aug=0.25, heavy_pen=0.0, select_by="stroke")
        man = {"primitive": "line", "class_names": ["other", "main", "branch"]}
        adapt_dataset_heads(a, man, {"p": pg}, say=lambda *_: None)
        return a.dash_aug

    assert run(set()) == 0.35
    assert run({"dash_aug"}) == 0.0
