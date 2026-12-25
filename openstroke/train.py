"""``openstroke train``: cross-validation by PDF on the E0 dataset (YOLO / OpenOBB-style CLI).

    openstroke train data=/content/dataset_local/e0 model=openstroke2 epochs=100

Each validation fold trains on the other folds and writes ``runs/train/fold<k>/`` (``best.pt``, ``last.pt``,
``results.csv``, ``results.png``, ``result.json``, ``val_scores.npz``); the run writes ``train.log``,
``args.json`` and ``summary.json``. Model defaults (window, batch, lr0...) depend on ``model=``
(``DEFAULTS``); anything passed on the command line wins.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .features import FEATURE_VERSION, PageTokens, page_tokens
from .folds import load as load_folds
from .folds import resolve


def cached_tokens(data: Path, stem: str, cache: Path, mode: str) -> PageTokens:
    """Hand features only (tree baseline)."""

    f = Path(cache) / f"{stem}.{FEATURE_VERSION}.npz"
    if f.exists():
        z = np.load(f)
        return PageTokens(stem=stem, mode=mode, x=z["x"], xy=z["xy"], layer=z["layer"], label=z["label"],
                          length=z["length"], keep=z["keep"])
    t = page_tokens(Path(data) / f"{stem}.npz", mode)
    Path(cache).mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz")  # atomic: runs sharing a cache must not read a half file
    np.savez(tmp, x=t.x, xy=t.xy, layer=t.layer, label=t.label, length=t.length, keep=t.keep)
    os.replace(tmp, f)
    return t


#: Per-model defaults (docs/OPENSTROKE1.md, docs/OPENSTROKE2.md §4, docs/OPENSTROKE3.md: why these values).
#: ``model=`` is required, as in YOLO: it names the architecture (or a run folder / .pt to start from).
DEFAULTS = {
    "openstroke1": dict(window=4096, batch=8, lr0=1e-3, epochs=30, lovasz=0.0, drop_path=0.0, val_batch=8,
                        restyle=0.0, relations=0),
    "openstroke2": dict(window=65536, batch=4, lr0=2e-3, epochs=100, lovasz=1.0, drop_path=0.3, val_batch=2,
                        restyle=0.5, relations=0),
    # v2 + message passing along the shape link graph (2 RelationBlocks); unstable when combined (LEDGER F25)
    "openstroke3": dict(window=65536, batch=4, lr0=2e-3, epochs=100, lovasz=1.0, drop_path=0.3, val_batch=2,
                        restyle=0.5, relations=2),
    # LitePT-style: graph mixing at level 0, serial conv at level 1, attention at levels 2-4 (docs/OPENSTROKE4.md)
    "openstroke4": dict(window=65536, batch=4, lr0=2e-3, epochs=100, lovasz=1.0, drop_path=0.3, val_batch=2,
                        restyle=0.5, relations=0),
}
#: ``model=<research version>`` (user 2026-11-17: one architecture name per research card, as OpenOBB): the network (models.ARCHS) and the
#: training recipe of that card's run. openstroke28 = E114 (docs/OPENSTROKE28.md), openstroke29 = E117 (OPENSTROKE29), openstroke30 = E120
#: (OPENSTROKE30), openstroke31 = E122 (OPENSTROKE31), openstroke34 = E127 (OPENSTROKE34). Every checkpoint saves its version in ``config["arch"]``; older checkpoints are named by their switches (describe_arch).
from .models import ARCHS  # noqa: E402

_RECIPE = dict(no_layers=True, feature_drop="layer_stats", restyle_mode="order")
PRESETS = {
    "openstroke28": ("openstroke2", {**ARCHS["openstroke28"], **_RECIPE}),
    "openstroke29": ("openstroke2", {**ARCHS["openstroke29"], **_RECIPE}),
    "openstroke30": ("openstroke2", {**ARCHS["openstroke30"], **_RECIPE, "closure": 0.5}),
    "openstroke31": ("openstroke2", {**ARCHS["openstroke31"], **_RECIPE, "closure": 0.5}),
    "openstroke35": ("openstroke2", {**ARCHS["openstroke35"], **_RECIPE, "closure": 0.5, "img_pretrained": False,
                                    "lr0": 0.001, "warmup_epochs": 1.0, "tta": False}),
    "openstroke34": ("openstroke2", {**ARCHS["openstroke34"], **_RECIPE, "closure": 0.5}),
    # OpenStroke36 / 37 (E130 / E131) are fine-tunes of E114 (docs/OPENSTROKE36.md, 37): the preset is the network with E114's recipe
    "openstroke36": ("openstroke2", {**ARCHS["openstroke36"], **_RECIPE}),
    "openstroke37": ("openstroke2", {**ARCHS["openstroke37"], **_RECIPE}),
    # OpenStroke41 (H162 + F228): end-to-end 6-class object model + OOD-robust style augmentation (hairline / pure-black invariance)
    "openstroke41": ("openstroke2", {**ARCHS["openstroke41"], **_RECIPE, "closure": 0.5, "select_by": "object",
                                     "restyle_mode": "robust", "restyle": 0.7}),
    # OpenStroke42 (H165 + F235): OpenStroke41 + StrokeContext + facing_edges + strict features + OOD domain randomization (sparse_bg + neg_boxes + viewer_clean_iso)
    "openstroke42": ("openstroke2", {**ARCHS["openstroke42"], **_RECIPE, "feature_drop": "strict", "closure": 0.5,
                                     "select_by": "object", "restyle_mode": "robust", "restyle": 0.8, "scale": 0.35,
                                     "paste": 0.5, "paste_mode": "fg", "sparse_bg": 0.3, "neg_boxes": 0.5,
                                     "viewer_clean_iso": True}),
    # OpenStroke43 (H168 + F238): OpenStroke41 (clean g3, NO facing_edges) + StrokeContext + fg_swap leak fix + context-matched neg_boxes v2 + blended select_by=object
    "openstroke43": ("openstroke2", {**ARCHS["openstroke43"], **_RECIPE, "closure": 0.5, "select_by": "object",
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.35, "lr0": 0.0005, "warmup_epochs": 1.0}),
    # OpenStroke44 (H170 + F241): OpenStroke41 + CADStem (img_cad, 2048px) + g3 CC topology (graph_topo) + 4-layer GAT (rel_attn=4) + neg_boxes v3 + width-order-preserving restyle_robust (NO StrokeContext!)
    "openstroke44": ("openstroke2", {**ARCHS["openstroke44"], **_RECIPE, "closure": 0.5, "select_by": "object",
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.45, "lr0": 0.0005, "warmup_epochs": 1.0}),
    # OpenStroke45 (H172 + F243): OpenStroke44 with style-consistent g3 CC + relative line-weight (graph_topo_v2, 7-dim) + neg_boxes v4 (no closed collar boxes; 2x2..2x5 thin workstation rows) + restyle_robust 75/20/5
    "openstroke45": ("openstroke2", {**ARCHS["openstroke45"], **_RECIPE, "closure": 0.5, "select_by": "object",
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.45, "lr0": 0.0005, "warmup_epochs": 1.0}),
    # OpenStroke46 Unified (H174 + H177): ONE general-purpose CAD vector+image model (0 layers, 0 system assumptions).
    # Auto-adapts output head (binary or K-class with manifest class_names) and optional instance heads to any training dataset.
    "openstroke46": ("openstroke2", {**ARCHS["openstroke46"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                     "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.45, "lr0": 0.0005, "warmup_epochs": 1.0}),
    # OpenStroke47 / openstroke_fire3: convenience multi-class preset on the EXACT SAME unified openstroke46 backbone
    "openstroke47": ("openstroke2", {**ARCHS["openstroke46"], **_RECIPE, "stroke_classes": 0,
                                     "restyle_mode": "fire", "restyle": 0.75, "scale": 1.0,
                                     "paste": 0.35, "paste_mode": "both", "select_by": "stroke",
                                     "lr0": 0.0008, "warmup_epochs": 2.0, "steps": 150, "epochs": 20}),
    # OpenStroke48 (docs/OPENSTROKE48.md): Universal CAD vector backbone (+BidirectionalPathEncoder, Endpoint FPN,
    # Directed Junction Geometry + Evolving Edge GATv2, Live Visual Style + Global Virtual Context, Shiloach-Vishkin CC + APPNP Diffusion)
    "openstroke48": ("openstroke2", {**ARCHS["openstroke48"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                     "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.45, "lr0": 0.0015, "warmup_epochs": 1.0, "epochs": 20}),
    # OpenStroke49 (docs/OPENSTROKE49.md): Heterophily-safe CAD vector + Stride-2 High-Res Raster + Exact 16-pt
    # Polyline T-Junction Geometry + 2-Proto Attention Style & Impurity Gate + Whole-Page PageGate + FAGCN Edge-Gated CC
    "openstroke49": ("openstroke2", {**ARCHS["openstroke49"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                     "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                     "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                     "neg_boxes": 0.45, "lr0": 0.0015, "warmup_epochs": 1.0, "epochs": 25}),
    # OpenStroke51-Poly (docs/OPENSTROKE51_POLY.md): Clean OpenStroke48 trunk + Exact True-Endpoint Recovery + Two-End Same-Layer-1
    # Endpoint GAT + Unbiased Morphology/Layer-1 Affinity Net + K-Step Iterative Denoising Belief Refiner (0 PDF layers, lossless input, heavy_pen=0)
    "openstroke51-poly": ("openstroke2", {**ARCHS["openstroke51-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke52-Poly (docs/OPENSTROKE52_POLY.md, F284 / H187): OpenStroke51-Poly whose rescue channel reads end contacts of any visual style (a stroke's
    # true end on the other stroke's polyline) instead of same-layer_1 end-to-end touches only, + short-member belief masking; same recipe
    "openstroke52-poly": ("openstroke2", {**ARCHS["openstroke52-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke53-Poly (docs/OPENSTROKE53_POLY.md, F289 / H188): OpenStroke52-Poly + contact (2.5 pt) and draw-order links for the rescue blocks
    # only (the trunk keeps the shared g3 graph); same recipe
    "openstroke53-poly": ("openstroke2", {**ARCHS["openstroke53-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke54-Poly (docs/OPENSTROKE54_POLY.md, F291 / H189): OpenStroke53-Poly + background-background affinity supervision + synthetic
    # parking-stall negatives (unseen drawings: parking stripes / grille slats picked at low thresholds); same recipe otherwise
    "openstroke54-poly": ("openstroke2", {**ARCHS["openstroke54-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "heavy_pen": 0.0, "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke55-Poly (docs/OPENSTROKE55_POLY.md, F293 / H190): OpenStroke54-Poly + drawing-order attention and style-run pooling in the trunk
    # (zero-init, Step 0 = the start checkpoint); same recipe
    "openstroke55-poly": ("openstroke2", {**ARCHS["openstroke55-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "heavy_pen": 0.0, "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke56-Poly (docs/OPENSTROKE56_POLY.md, F296 / H191): OpenStroke54-Poly + object-completeness loss (short members of an object, the missed
    # sides, are found 0.69 vs 0.96 for long ones); same network and recipe as OpenStroke54-Poly
    "openstroke56-poly": ("openstroke2", {**ARCHS["openstroke56-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.5, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "heavy_pen": 0.0, "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke57-Poly (docs/OPENSTROKE57_POLY.md, F301 / H192): OpenStroke56-Poly + unblocked trunk gradient through belief refiner
    # + stride-2 high-res CAD stem at exact true endpoints + closed-shape boundary contact unlock + Congruent CAD Template Context;
    # closure=0.0 avoids double-counting with obj_complete (0.25 final + 0.25 stage-1 at tau=0.5)
    "openstroke57-poly": ("openstroke2", {**ARCHS["openstroke57-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "heavy_pen": 0.0, "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke58-Poly (docs/OPENSTROKE58_POLY.md, F302 / H193): OpenStroke57-Poly + balanced window-level trunk/refiner gradient &
    # wide-range denoising (fake_neg in [-7.5, -0.5] + stage-1 soft-ceiling calibration) + style-separated rescue
    # channels (same-style chan_a vs cross-style chan_b) + live Congruent Template LOO Belief inside belief_refiner
    "openstroke58-poly": ("openstroke2", {**ARCHS["openstroke58-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "heavy_pen": 0.0, "lr0": 0.001, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke59-Poly (docs/OPENSTROKE59_POLY.md, F309 / H197): OpenStroke58-Poly + collinear dash-chain trunk guard
    # (tpl_dash_proj +192) + instant Dash-CC external seed propagation in refiner (v59_step +384, Mode D whole-dash-chain
    # drop + calibrated non-dash BG template spiking) + calibrated completeness (oc_final=0.25) + dash_aug=0.35
    # (standard CAD dashes 1.8-8.5 pt & micro-dashes 0.30-1.40 pt, mixed duct-dash/solid-elbow + balanced BG dashes).
    "openstroke59-poly": ("openstroke2", {**ARCHS["openstroke59-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "dash_aug": 0.35, "heavy_pen": 0.0, "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke60-Poly (docs/OPENSTROKE60_POLY.md, F312 / F314 / H198): OpenStroke59-Poly + direct un-attenuated same-style
    # Dash-CC seed adapter (v60_step +320) + smooth dash-exempt template gates (tpl_trunk_gate +3, v60_tpl_gate +4) +
    # stratified same-style length-ratio & cross-BG-suppressing affinity loss + fixed boost_micro_w style-group sync
    # + dash_aug=0.45 + calibrated oc_final=0.18 (+327 zero-init params, bit-exact Step-0 parity from E177 & E173).
    "openstroke60-poly": ("openstroke2", {**ARCHS["openstroke60-poly"], **_RECIPE, "edge_head": True, "edge_pairs": True,
                                          "group_head": True, "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "dash_aug": 0.45, "heavy_pen": 0.0, "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke58-Line (docs/OPENSTROKE58_LINE.md, F305 / H194): Task-specialized 1D pipe/wire sibling sharing the v58 trunk
    # (FIRE / PLUMBING / RC / ELC): unifies E162 (OpenStroke49 v49 modules + PageGate + FAGCN CC) + OpenStroke58-Poly
    # (CongruentTemplateContext + split-chan rescue + balanced wide denoising) + LineBeliefRefinerV58 (dual-channel
    # foreground-protected b_pipe & conditional u_role) + hierarchical_line_loss + neg_dims=0.35 dim/frame negatives.
    "openstroke58-line": ("openstroke2", {**ARCHS["openstroke58-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 20}),
    # OpenStroke59-Line (docs/OPENSTROKE59_LINE.md, F306 / H195): Structural-support & anti-teleportation 1D pipe/wire
    # variant (+704 zero-init params over v58-line, exact Step-0 parity from E174 & E162): non-diluted cross/tee max &
    # count + instant CC external T-seed + dash-chain vs parallel-template guard + cluster-aware same-style BG spikes +
    # Mode C whole-style/class drop + recall-safe calibrated PageGate + length-weighted hierarchical_line_loss_v59.
    "openstroke59-line": ("openstroke2", {**ARCHS["openstroke59-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 20}),
    # OpenStroke60-Line (docs/OPENSTROKE60_LINE.md, F307-F308 / H196): Stratified cross-style affinity (fixes 94:1
    # cross_l1 imbalance) + true multi-class log-odds stage-1 ceiling + partial-seed BG template spikes + structural
    # column-grid negative augmentation (Family C in neg_dims), +0 new params, bit-exact Step-0 parity from E175!
    "openstroke60-line": ("openstroke2", {**ARCHS["openstroke60-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 20}),
    # OpenStroke61-Poly (docs/OPENSTROKE61.md, F315 / H199): Unified Class-Agnostic Object-Centric 2D Architecture.
    # Drops HVAC-hardcoded 6cls GroupClsHead & legacy EdgeHeadV48 (-18.7K net params!), replacing them with
    # UnifiedObjectRefinerV61 (learned gap_img + 16D embed same_obj grouping + GPU class-agnostic binary objectness +
    # zero-init 2-way object-to-stroke broadcast; bit-exact Step-0 parity < 1e-5 from E177/E178/E173).
    "openstroke61-poly": ("openstroke2", {**ARCHS["openstroke61-poly"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "dash_aug": 0.45, "heavy_pen": 0.0, "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke61-Line (docs/OPENSTROKE61.md, F315 / H199): Unified Class-Agnostic Continuous-Run 1D Architecture.
    # Shares the exact same UnifiedObjectRefinerV61 (+17.5K params); object labels = dataset ``oinst``, a page without
    # ``oinst`` = one object of all its pipe strokes (F334, no in-trainer label derivation; exact Step-0 parity from E176).
    "openstroke61-line": ("openstroke2", {**ARCHS["openstroke61-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke62-Poly (docs/OPENSTROKE62.md, F321 / H200): Trunk-Aware Incident-Edge + Multi-Hop Object-Centric 2D Architecture.
    # Feeds zero-cost trunk e_state + r_ext + r_geo_l1 + aff_logit + leave-edge-out incident-edge flange context into
    # UnifiedObjectRefinerV62 (0 6cls, net -9.7K smaller than v60-poly), plus GPU multi-hop same_l1 CC pull-in
    # (hop=1..60 micro-dash rescue with 0% cross-pen bleed) & clean z_final + auxiliary multi-hop denoising.
    "openstroke62-poly": ("openstroke2", {**ARCHS["openstroke62-poly"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "dash_aug": 0.45, "heavy_pen": 0.0, "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke62-Line (docs/OPENSTROKE62.md, F321 / H200): Trunk-Aware Incident-Edge + Multi-Hop Continuous-Run 1D Architecture.
    # Shares UnifiedObjectRefinerV62 (+26.5K params) and multi-hop same_l1 pull-in; object labels as openstroke61-line (F334).
    "openstroke62-line": ("openstroke2", {**ARCHS["openstroke62-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke63-Poly (docs/OPENSTROKE63.md, F336 / H201): Stage-1-Anchored Wide Pull-In (max_pull_cc=2048, ±6.0 broadcast)
    # 2D Object-Centric Architecture (0 6cls, net -10.4K smaller than v60-poly; cures F325 NOXH1 512-cap & weak broadcast).
    "openstroke63-poly": ("openstroke2", {**ARCHS["openstroke63-poly"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.7, "paste": 0.5, "paste_mode": "fg",
                                          "neg_boxes": 0.45, "neg_parking": 0.35, "ribbon_canon": False, "ribbon_aug": 0.25,
                                          "dash_aug": 0.45, "heavy_pen": 0.0, "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke63-Line (docs/OPENSTROKE63.md, F336 / H201): Anti-Drowning Hub Refiner (v63_step) + Stage-1-Anchored Wide Pull-In
    # + Zero-Init Object-Level Class Consensus (obj_cls_head + bc_cls_mlp) + GPU Same-Pen Long-Dash Bridge (<=42pt).
    "openstroke63-line": ("openstroke2", {**ARCHS["openstroke63-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke64-Line (docs/OPENSTROKE64.md, F348 / H202): Barrier- & Topology-Aware Gap-Ray Grouping
    # (K=5 LoIAlign gap-ray + exact endpoint touch/corner topology + vector gap-ray barrier + visual-pen dashiness
    # + fixed-4D class-agreement + separated long-gap hard-negative loss; 100% FIRE -> PLUMBING transferable).
    "openstroke64-line": ("openstroke2", {**ARCHS["openstroke64-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True, "sparse_bg": 0.22,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke65-Line (docs/OPENSTROKE65.md, F359 / H203): Spatial Region Gate + Junction-Topology & Line-Graph Edge Consensus
    # (D4-invariant 4x4 SpatialRegionGateV65 + exact X/T/ep-ep junction & local-tangent pair features + 2-step FG-gated
    # line-graph edge consensus + normalized-focal & junction-margin loss; bit-exact Step-0 parity from v64 FIRE & PLUMBING).
    "openstroke65-line": ("openstroke2", {**ARCHS["openstroke65-line"], **_RECIPE,
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "stroke", "stroke_classes": 0,
                                          "restyle_mode": "line", "restyle": 0.75, "scale": 1.0, "rot_free": 0.35,
                                          "paste": 0.35, "paste_mode": "both", "pdf_balance": True, "sparse_bg": 0.22,
                                          "neg_boxes": 0.30, "neg_dims": 0.35, "neg_parking": 0.0,
                                          "ribbon_canon": False, "ribbon_aug": 0.35, "heavy_pen": 0.0,
                                          "lr0": 0.0005, "warmup_epochs": 1.0, "epochs": 15}),
    # OpenStroke66-Poly (docs/OPENSTROKE66.md, F361 / H204): Representation-Invariant, Scale-Generalizing 2D HVAC/Polygon Network
    # (0 log_nseg/close_path CAD-packing shortcut + Multi-Scale Symmetric CorridorContextV66 + 4x4 D4 SpatialRegionGateV65
    # + 12D Junction-Aware UnifiedObjectRefinerV66 + Lossless Coincident Dedup + explode_aug/spatial_zoom/dup_aug).
    "openstroke66-poly": ("openstroke2", {**ARCHS["openstroke66-poly"], **_RECIPE,
                                          "feature_drop": "layer_stats,cad_packing",
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.75, "scale": 1.35, "spatial_zoom": 0.75,
                                          "rot_free": 0.35, "paste": 0.5, "paste_mode": "fg",
                                          "sparse_bg": 0.20, "neg_boxes": 0.45, "neg_parking": 0.35,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "dash_aug": 0.45,
                                          "explode_aug": 0.55, "dup_aug": 0.15, "heavy_pen": 0.25,
                                          "lr0": 0.0005, "warmup_epochs": 1.5, "epochs": 20}),
    # OpenStroke67-Poly (docs/OPENSTROKE67.md, F363 / H205): End-to-End 2D CAD Object Grouping + Dynamic Multi-Class Network
    # (0 hardcoded class names — dynamic obj_classes from dataset manifest/ocls + GPU Facing-Parallel & Concentric-Arc
    # Cross-Interior Links [bit 64] + Multi-Scale CorridorContextV66 + 4x4 D4 SpatialRegionGateV65 + Visual+Geometric
    # UnifiedObjectRefinerV67 + Bidirectional heavy_pen + pale_fg + Un-flanged Explode Aug).
    "openstroke67-poly": ("openstroke2", {**ARCHS["openstroke67-poly"], **_RECIPE,
                                          "feature_drop": "layer_stats,cad_packing",
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "obj_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.75, "scale": 1.35, "spatial_zoom": 0.75,
                                          "rot_free": 0.35, "paste": 0.5, "paste_mode": "fg",
                                          "sparse_bg": 0.20, "neg_boxes": 0.45, "neg_parking": 0.35,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "dash_aug": 0.45,
                                          "explode_aug": 0.55, "dup_aug": 0.15, "heavy_pen": 0.35, "pale_fg": 0.25,
                                          "lr0": 0.0005, "warmup_epochs": 1.5, "epochs": 20}),
    # OpenStroke68-Poly (docs/OPENSTROKE68.md, F365 / H206): End-to-End Neural Closed-Polygon B-Rep Network
    # (0 HGB classifiers, 0 hardcoded class names — Stage-1 v67 calibrated + Stage-2 PolyBRepHeadV68 with shared-stroke
    # multi-membership, SymRoI5x5 D_4-invariant image pooling, 4-layer E_adj+E_ov Polygon Graph Transformer, dynamic
    # cls_head + iou_head + strictly antisymmetric ov_head [KEEP_BOTH, A_WINS, B_WINS]).
    "openstroke68-poly": ("openstroke2", {**ARCHS["openstroke68-poly"], **_RECIPE,
                                          "feature_drop": "layer_stats,cad_packing",
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "obj_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.75, "scale": 1.35, "spatial_zoom": 0.75,
                                          "rot_free": 0.35, "paste": 0.5, "paste_mode": "fg",
                                          "sparse_bg": 0.20, "neg_boxes": 0.45, "neg_parking": 0.35,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "dash_aug": 0.45,
                                          "explode_aug": 0.55, "dup_aug": 0.15, "heavy_pen": 0.35, "pale_fg": 0.25,
                                          "lr0": 0.0005, "warmup_epochs": 1.5, "epochs": 15}),
    # OpenStroke69-Poly (docs/OPENSTROKE69.md, F367 / H207): Pure-Neural 2-Phase Cascade B-Rep Polygon Network
    # (0 HGB classifiers, 0 hardcoded class names — Clean Stage-1 v66 + Facing Links [NO conflicting obj_v67] +
    # detached Stage-2 PolyBRepHeadV69: 76D CAD+Ink Morphology + Phase 2A [fg_head + cls_head + iou_head + 20D
    # antisymmetric ov_head] -> Phase 2B Clean-Graph 14D Topology Neural Refiner [100% Neural M5]).
    "openstroke69-poly": ("openstroke2", {**ARCHS["openstroke69-poly"], **_RECIPE,
                                          "feature_drop": "layer_stats,cad_packing",
                                          "edge_head": False, "edge_pairs": False, "group_head": False,
                                          "closure": 0.0, "select_by": "object", "stroke_classes": 0,
                                          "obj_classes": 0,
                                          "restyle_mode": "robust", "restyle": 0.75, "scale": 1.35, "spatial_zoom": 0.70,
                                          "rot_free": 0.35, "paste": 0.5, "paste_mode": "fg",
                                          "sparse_bg": 0.20, "neg_boxes": 0.45, "neg_parking": 0.35,
                                          "ribbon_canon": False, "ribbon_aug": 0.25, "dash_aug": 0.45,
                                          "explode_aug": 0.50, "dup_aug": 0.15, "heavy_pen": 0.20, "pale_fg": 0.10,
                                          "lr0": 0.0005, "warmup_epochs": 1.5, "epochs": 20}),
}
ALIASES = {
    "openstroke-v1": "openstroke28",
    "openstroke-v2": "openstroke30",
    "openstroke_fire3": "openstroke47",
    **{f"openstroke{n}": f"openstroke{n}-poly" for n in range(51, 59)},
    "openstroke-poly": "openstroke60-poly",
    "openstroke-line": "openstroke60-line",
}   # Task-variant aliases (-poly / -line) + backward-compatible earlier names
#: Training recipe a checkpoint passes on when a run starts from it (its args.json values; the command line still wins). Paths, epochs,
#: run names, the device and pretraining are never inherited.
#: ``steps`` is not inherited: it follows the new dataset (``steps=auto``) unless the command line sets it.
INHERIT = ("batch", "window", "val_batch", "lr0", "lrf", "cos_lr", "warmup_epochs", "weight_decay", "clip", "ema", "patience",
           "tta", "amp", "pos_weight", "poly", "alpha", "lovasz", "fliplr", "rot90", "rot_free", "scale", "color", "gray", "restyle", "restyle_mode",
           "drop_tokens", "paste", "paste_mode", "sparse_bg", "neg_boxes", "neg_parking", "neg_dims", "viewer_clean_iso", "pdf_balance",
           "modes", "no_layers", "viewer_share", "plumbing_share", "feature_drop", "pool_by", "layer_loss", "obj_loss", "edge_loss", "piece_loss", "group_loss", "select_by", "closure",
           "coincide", "img_ppt", "img_max_px", "img_aux", "mode_input", "drop_path", "style_drop_p", "belief_mask_p", "tpl_drop_p", "page_gate_drop_p", "ribbon_aug", "dash_aug", "explode_aug", "spatial_zoom", "dup_aug", "heavy_pen", "pale_fg")
#: Architecture switches read back from a checkpoint's config (what the network really is), for the log and args.json.
ARCH_KEYS = ("image_branch", "img_lum", "img_fpn", "img_cad", "img_cad_v2", "img_backbone", "no_layers", "layer_head", "obj_head", "mode_input", "layer_names",
             "group_context", "relations", "pool_by", "rel_attn", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "obj_classes", "obj_class_names", "page_gate_drop_p", "style_drop_p", "belief_mask_p", "tpl_drop_p", "stroke_classes")
MODEL_HELP = ("a research version (openstroke28 | openstroke29 | openstroke30 | openstroke31 | openstroke34 | openstroke35 | openstroke41 | openstroke42 | openstroke43 | openstroke44 | openstroke45 | openstroke46 | openstroke47 | openstroke48 | openstroke49 | openstroke51-poly | openstroke52-poly | openstroke53-poly | openstroke54-poly | openstroke55-poly | openstroke56-poly | openstroke57-poly | openstroke58-poly | openstroke59-poly | openstroke60-poly | openstroke61-poly | openstroke62-poly | openstroke63-poly | openstroke66-poly | openstroke67-poly | openstroke68-poly | openstroke69-poly | openstroke58-line | openstroke59-line | openstroke60-line | openstroke61-line | openstroke62-line | openstroke63-line | openstroke64-line | openstroke65-line | openstroke-poly | openstroke-line), a .pt or a run folder to start from (architecture and training "
              "recipe come from it; each fold of a run folder starts from its fold<k>/best.pt), or an old research name: openstroke1 | 2 | 3 | 4")


def describe_arch(config: dict) -> str:
    """Research version of a checkpoint's network (models.ARCHS): its ``arch`` when it is one, else the version with the most of its switches
    (checkpoints saved as "openstroke2"), also when a named version carries a newer version's switches; switches beyond that version
    follow (+ obj_head ...)."""
    net = ("image_branch", "img_lum", "img_fpn", "img_cad", "img_cad_v2", "no_layers", "layer_head", "obj_head", "mode_input", "layer_names", "group_context", "relations",
           "rel_attn", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "stroke_classes")

    def label(k, v):
        return k if v is True else f"{k}={int(v)}"   # counts, e.g. rel_attn=2 (OpenStroke30)

    def want(name):
        return {label(k, v) for k, v in ARCHS[name].items() if v and k in net and not (k == "stroke_classes" and int(v) <= 1)}

    on_map = {k: config[k] for k in net if config.get(k) and not (k == "stroke_classes" and int(config[k]) <= 1)}
    from .models import canonical_arch

    base = canonical_arch(config.get("arch"))
    best = None
    if base in ARCHS:   # a research version fine-tuned with more switches is the newer version they make (openstroke28 + rel_attn ... -> 30; openstroke41 + rel_attn=4 + img_cad + graph_topo -> 44)
        for k, v in ARCHS[base].items():
            if v and k in net and k not in on_map:
                on_map[k] = v
        best = base
    on = {label(k, v) for k, v in on_map.items()}
    if base == "openstroke2" or base in ARCHS:
        for name in ARCHS:
            if want(name) <= on and (best is None or not (want(best) <= on) or len(want(name)) >= len(want(best))):
                best = name
    if best is not None:
        extra = sorted(on - want(best))
        return best + (" + " + " + ".join(extra) if extra else "")
    return base + (" + " + " + ".join(sorted(on)) if on else "")


def _switch(v):
    """A switch read from the command line ("2", "true", 2, True) -> int / bool, so describe_arch sees the same values as a saved config."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "auto":
            return 0
        return int(s) if s.lstrip("-").isdigit() else s in ("1", "true", "yes", "on")
    return v


def run_version(args) -> str:
    """Research version of the network this run trains (the name its checkpoints save), e.g. openstroke30 when E114 (openstroke28) is
    fine-tuned with rel_attn=2 + edge_head; user 2026-11-18: the log must name the run's version, not the source's or the backbone's."""
    keys = ("image_branch", "img_lum", "img_fpn", "img_cad", "img_cad_v2", "no_layers", "layer_head", "obj_head", "mode_input", "layer_names", "group_context", "relations",
            "rel_attn", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "stroke_classes")
    return describe_arch({"arch": args.arch, **{k: _switch(getattr(args, k, None)) for k in keys}})


def arch_name(config: dict) -> str:
    """The research version a newly trained checkpoint saves as its ``arch`` (no extras; old research bases stay as they are). A research
    version fine-tuned with another version's switches saves that version (OpenStroke31 started from E114 / E121)."""
    from .models import canonical_arch

    arch = canonical_arch(config.get("arch"))
    return describe_arch(config).split(" + ")[0] if arch == "openstroke2" or arch in ARCHS else arch


def _checkpoint_of(model: str) -> Path | None:
    p = Path(model)
    ck = p / "fold0" / "best.pt" if p.is_dir() else p
    return ck if ck.exists() else None


def add_args(ap) -> None:
    a = ap.add_argument
    a("--data", default="datasets/e0")
    a("--folds", default=None, help="fold file (default: <data>/folds.json)")
    a("--gt-only", default="false", help="use the verified hvac10b AI_Takeoff GT subset")
    a("--hard-pairs", default="false", help="E132: rank same-style E114 errors on GT train, with fixed GT validation")
    a("--pdf-balance", default="false", help="give equal training sampling mass to each GT PDF")
    a("--fold", default="all", help="'all' or validation fold ids, e.g. 0,2")
    a("--modes", default="all", help="pages used, train and val: all | a comma list of fire, hvac, plumbing ('both' = all)")
    a("--model", default=None, help="required: " + MODEL_HELP)
    a("--weights", default=None, help="optional .pt checkpoint or run folder to warm-start when model= is an architecture preset (e.g. model=openstroke48 weights=.../last.pt)")
    a("--project", default="runs")
    a("--name", default="train", help="run folder project/name; taken -> name2, name3...")
    a("--out", default=None, help="explicit run folder (overrides project/name)")
    a("--exist-ok", action="store_true")
    a("--resume", default=None, help="true (latest run) or a run folder: continue unfinished folds from last.pt")
    a("--cache", default=None, help="feature cache (default: <project>/cache)")
    # schedule
    a("--epochs", type=int, default=None)
    a("--steps", type=_steps_arg, default="auto",
      help="optimizer steps per epoch: 'auto' (default: one epoch = one pass over the train pages, ceil(windows / batch), "
           "so bigger datasets train longer at the same epochs) or an integer (e.g. 200, the pre-0.64.2 default)")
    a("--batch", type=int, default=None, help="windows per step (micro-batch when grad_accum is an explicit int; effective batch when grad_accum=auto)")
    a("--grad-accum", default="auto",
      help="gradient accumulation micro-steps per optimizer step: 'auto' (splits batch on GPUs < 48 GiB to keep the same effective batch without OOM) or integer >= 1 (e.g. batch=4 grad_accum=1, or batch=2 grad_accum=2)")
    a("--window", type=int, default=None, help="shapes per window (train and val)")
    a("--val-batch", type=int, default=None)
    a("--lr0", "--lr", dest="lr0", type=float, default=None)
    a("--lrf", type=float, default=0.01, help="final lr = lr0 * lrf")
    a("--cos-lr", default="true")
    a("--warmup-epochs", type=float, default=1.0)
    a("--weight-decay", type=float, default=0.05)
    a("--clip", type=float, default=1.0)
    a("--ema", type=float, default=0.999)
    a("--patience", type=int, default=30)
    a("--val-every", type=int, default=1)
    a("--tta", default="true", help="final validation of best.pt with the 8 flips / quarter turns")
    a("--scores", default="false",
      help="true: after each fold, score its best.pt on every GT page of the dataset (split=all, TTA x1) -> <fold>/all_scores.npz, "
           "the same file `openstroke scores` writes (that command stays for re-scoring other checkpoints)")
    a("--amp", default="true")
    a("--compile", default="off",
      help="optional torch.compile for CNN/embed frontend on CUDA sm_70+: 'off' (default: instant start for 15-20ep fine-tunes), 'auto' (benchmark vs eager with auto-fallback), or 'default'")
    a("--workers", type=lambda v: v if str(v).lower() == "auto" else int(v), default="auto",
      help="data processes; auto = by the CPU cores of this machine")
    a("--gpu-batch", default="false",
      help="build batches on the GPU (true / false / auto). Off by default: on G4 it was slower (LEDGER F28)")
    a("--feature-drop", default="", help="hide input features: comma list of groups (layer_stats, style_stats, colour) "
                                       "or feature names")
    a("--seed", type=int, default=0)
    a("--pretrain", type=float, default=0.0,
      help="E19: masked-shape pretraining with this mask ratio (e.g. 0.4) instead of the label loss; fine-tune after with model=<this run>")
    a("--parallel", type=int, default=1,
      help="run up to N folds at once, one process each on the same GPU (same results as one by one)")
    a("--child", type=int, default=None, help=argparse.SUPPRESS)  # internal: one fold of a parallel run
    a("--device", default="auto", help="auto: every GPU of the machine | 0: one GPU | 0,1: these GPUs | cpu; "
      "batch = windows per forward pass over all of them")
    # loss
    a("--pos-weight", type=float, default=2.0)
    a("--poly", type=float, default=0.0, help="E49: Poly-1 weight on BCE, rewards a correct answer as it grows more confident")
    a("--alpha", type=float, default=0.5, help="BCE weight = (length + 1) ** alpha")
    a("--lovasz", type=float, default=None, help="Lovasz (on probabilities) weight")
    # augmentation
    a("--fliplr", type=float, default=0.5)
    a("--rot90", default="true")
    a("--rot-free", type=float, default=0.0, help="F271: probability of continuous arbitrary-angle rotation in [-45, +45] deg")
    a("--scale", type=float, default=0.2)
    a("--color", type=float, default=0.5)
    a("--gray", type=float, default=0.1)
    a("--restyle", type=float, default=None, help="probability of random colours / widths per style group (F12)")
    a("--drop-tokens", type=float, default=0.1)
    a("--paste", type=float, default=0.0, help="OpenStroke32: probability of mixing a training window with another train page (H137 / H138)")
    a("--paste-mode", default="region", choices=("region", "fg", "both"),
      help="OpenStroke32: region = a square of another page around a GT object (E123); fg = this window's background + another page's GT objects (E124); both = either")
    a("--sparse-bg", type=float, default=0.0, help="OpenStroke42: probability of dropping 60-95% of background shapes (architecture-stripped OOD invariance)")
    a("--neg-boxes", type=float, default=0.0, help="OpenStroke42: probability of injecting same-style isolated hard-negative boxes / diffusers / louver grilles")
    a("--ribbon-canon", default="false",
      help="F279: rewrite AutoCAD triangulated thin ribbons into 1D strokes before the model (F270). Off by default: model input stays "
           "lossless and ribbon_aug teaches the invariance; the checkpoint records the setting and inference reads pages the same way")
    a("--ribbon-aug", type=float, default=None,
      help="F279: probability per window of redrawing 25-60%% of the stroke styles as real AutoCAD triangulated wide-polyline ribbons "
           "(label-blind, exact triangle geometry). Default: 0.25 for openstroke46+ (auto), else 0")
    a("--dash-aug", type=float, default=None,
      help="OpenStroke59/60-Poly (F309/F314): probability per window of exploding straight strokes into CAD dashed / micro-dashed chains "
           "(standard 1.8-8.5 pt & micro 0.28-1.35 pt, mixed duct-dash/solid-elbow + balanced BG dashes). Default: 0.45 for openstroke60-poly, 0.35 for openstroke59-poly, else 0")
    a("--explode-aug", type=float, default=0.0,
      help="OpenStroke66-Poly (F361): probability per window of exploding multi-segment CAD polylines (2<=nseg<=32) into exact Revit-style nseg=1 line tokens (+ un-flanged duct sub-mode)")
    a("--spatial-zoom", type=float, default=0.0,
      help="OpenStroke66-Poly (F361): probability of cropping spatially before zoom-in (s>1.25) so ImageBranch CNN & vector coords both see 1/4\"-scale wide ducts")
    a("--dup-aug", type=float, default=0.0,
      help="OpenStroke66-Poly (F361): probability per window of adding label-blind near-coincident (0.02-0.18 pt) duplicate strokes (Revit 3D->2D jitter invariance)")
    a("--heavy-pen", type=float, default=None,
      help="F279: probability per window of making 1-2 random stroke styles the heaviest pen of the window (label-blind; breaks the "
           "'thickest pen = duct' shortcut on drawings whose background is drawn heavier than the ducts). Default: 0.15 for 2D region "
           "runs of openstroke46+ (auto), else 0")
    a("--pale-fg", type=float, default=0.0,
      help="OpenStroke67-Poly (F363): probability per window of setting 1-2 random styles to thin pale grey (0.16-0.38 pt, RGB 0.45-0.78) "
           "so architectural-heavy / faint-duct drawings (US Revit OOD) stay detected without pen-darkness bias")
    a("--viewer-clean-iso", default="false", help="OpenStroke42: ignore loss (lw=0) on isolated 0-neighbor fittings / small boxes on Viewer V1 train pages only")
    # architecture
    a("--layer-pool", default="true")
    a("--mode-input", default="false", help="give the model the page's flow (fire / hvac / plumbing), zero-init")
    a("--layer-names", default="false", help="give the model the PDF layer names (hashed tokens), zero-init (H15)")
    a("--name-drop", type=float, default=0.3, help="with layer_names: probability of hiding a window's layer names")
    a("--layer-head", default="false", help="E24: second head, one 'pipe layer' logit per layer of the window")
    a("--layer-loss", type=float, default=0.5, help="weight of the layer-head BCE")
    a("--img-ppt", type=float, default=1.0, help="E34: image pixels per pt (capped by --img-max-px)")
    a("--img-max-px", type=int, default=1536, help="E34: largest image side, px")
    a("--img-fpn", default="false", help="E37: image branch with layer4 + FPN to stride 4 (zero-init, starts as without)")
    a("--img-cad", default="false", help="OpenStroke44 (H170): zero-init 2-channel CAD attribute raster stem [log_width, has_fill] fused into ImageBranch FPN")
    a("--img-cad-v2", default="false", help="OpenStroke46 (H174): 3-channel CAD stem [log_width, has_fill, is_curved] + dilated DWConv (d=2,4) fused into FPN")
    a("--img-backbone", default="resnet18", help="E48: image backbone, resnet18 | hgnetv2_b5 (OpenOBB's, Apache-2.0)")
    a("--img-weights", default=None, help="E48: state dict of a new image backbone (a floorplan-trained OpenOBB one), not stored in the checkpoint config")
    a("--obj-head", default="false", help="E62: HVAC object class + centre offset of every shape (docs/OPENSTROKE7.md)")
    a("--obj-loss", type=float, default=1.0, help="E62: weight of the object loss")
    a("--stroke-context", default="false", help="OpenStroke37: sample image features along and on both sides of a stroke")
    a("--continuation", default="false", help="OpenStroke36: refine stroke confidence from endpoint, gap and parallel-wall neighbours of frozen E114")
    a("--rel-attn", type=int, default=0, help="OpenStroke30: graph-attention blocks along the stroke link graph after the decoder, zero-init (H132)")
    a("--edge-head", default="false", help="OpenStroke30: same-object logit per linked stroke pair, trained from GT instances (H132)")
    a("--edge-loss", type=float, default=0.5, help="OpenStroke30: weight of the same-object link loss")
    a("--piece-head", default="false", help="OpenStroke34: object head on pieces of strokes (cut at corners / meeting points), needs a dataset with pieces (e12, H141)")
    a("--region-head", default="false", help="OpenStroke35: class and member mask per learned proposal")
    a("--region-recoverable", default="false", help="E134: supervise region masks that can reach IoU 0.50 after removing extra pieces")
    a("--piece-loss", type=float, default=1.0, help="OpenStroke34: weight of the piece loss (pipe + class + same-object links)")
    a("--edge-pairs", default="false", help="OpenStroke31: the link loss balances same- / other-object links between two true strokes (H136)")
    a("--group-head", default="false", help="OpenStroke41: object-level 8-class + FP-rejection head pooled over stroke clusters (H162)")
    a("--group-loss", type=float, default=0.5, help="OpenStroke41: weight of the object-cluster classification + FP-rejection loss")
    a("--facing-edges", default="false", help="OpenStroke42: include parallel facing-wall graph edges (ekind bit 8, n_kinds=16) in GraphAttention and EdgeHead")
    a("--graph-topo", default="false", help="OpenStroke44 (H170): inject 5 exact g3 connected-component topology features (span, size, length, degree, 2-hop) via zero-init MLP")
    a("--graph-topo-v2", default="false", help="OpenStroke45 (H172): inject 7 style-consistent g3 CC topology + relative line-weight features via zero-init MLP")
    a("--graph-topo-v3", default="false", help="OpenStroke46 legacy (H174): inject 12 style-consistent g3 CC + length-weighted width + curved/mid-box/arrowhead-louver features")
    a("--graph-topo-fire", default="false", help="OpenStroke47 legacy (H176): inject 12 FIRE topology features (2-core loops, tree-peeling depth, filled strip, sprinkler proximity)")
    a("--graph-topo-uni", default="false", help="OpenStroke46 Unified: inject 18 universal CAD-graph topology features (CC + length-weighted width + louvers + filled strips + 2-core loops + peel depth + terminal symbols)")
    a("--edge-style", default="false", help="OpenStroke46 (H174): append [|Δlog_w|/2, max|Δrgb|] (4D->6D) to GraphAttention & EdgeHead edge geometry (zero-init cols 4..5)")
    a("--path-conv", default="false", help="OpenStroke48: BidirectionalPathEncoder over dihedral/reversal-invariant curve/turning path features")
    a("--ep-img", default="false", help="OpenStroke48: Endpoint FPN image fusion at stroke endpoints (P=2, reversal-invariant)")
    a("--edge-geo-v2", default="false", help="OpenStroke48: 10D directed junction geometry (collinearity, T-asymmetry, gap, centrality) in GraphAttentionV48")
    a("--edge-evol", default="false", help="OpenStroke48: 32D evolving edge state (CEE) + query-conditioned dynamic GATv2 edge attention")
    a("--style-global", default="false", help="OpenStroke48: post-augment live visual style pooling + global virtual page context transformer")
    a("--topo-diffuse", default="false", help="OpenStroke48: Shiloach-Vishkin CC virtual bridge + 8-step learned edge-gated APPNP diffusion")
    a("--poly-tee-v49", default="false", help="OpenStroke49: exact 16-pt piecewise polyline T-junction incidence distance & local tangent geometry")
    a("--img-hi-v49", default="false", help="OpenStroke49: stride-2 high-res CAD detail stem (/2 = 2x spatial precision) fused at polyline & endpoints")
    a("--style-v49", default="false", help="OpenStroke49: 2-prototype attention style pooling + impurity gate + 6D whole-page virtual token context")
    a("--cc-v49", default="false", help="OpenStroke49: heterophily-safe learned edge-gated CC bridge + FAGCN signed contrast readout + fg_boundary_loss")
    a("--page-gate", default="false", help="OpenStroke49: auxiliary floor-plan vs negative-schematic PageGate head on virtual global tokens")
    a("--exact-ep-v51", default="false", help="OpenStroke51: recover exact true stroke endpoints (fixing L/32 offset) for FPN readout & 10D layer_1 edge geo")
    a("--l1-ep-gat", default="false", help="OpenStroke51: dedicated two-end (End-0 / End-1) same-layer_1 endpoint attention block")
    a("--l1-belief-v51", default="false", help="OpenStroke51: unbiased morphology/layer_1 affinity net + K-step iterative denoising belief refiner")
    a("--aff-bg-pairs", default="false", help="OpenStroke54: affinity loss also on background-background links whose stage-1 score is high (target 0)")
    a("--obj-complete", default="false", help="OpenStroke56: object-completeness loss (soft minimum of each GT object's member logits pushed to pipe)")
    a("--grad-belief-v57", default="false", help="OpenStroke57: unblock trunk gradients on unmasked tokens in Layer1BeliefRefiner (fixes F293)")
    a("--img-hi-v57", default="false", help="OpenStroke57: stride-2 high-res CAD stem (/2) sampled along polyline & exact recovered true endpoints")
    a("--closed-contact-v57", default="false", help="OpenStroke57: unlock closed shapes in physical boundary contact into chan_a via reversal-invariant mirror halves")
    a("--tpl-ctx-v57", default="false", help="OpenStroke57: Leave-One-Out Congruent CAD Template Cohort Context in trunk (zero-init, 0 PDF layers)")
    a("--bal-grad-v58", default="false", help="OpenStroke58: balanced window-level trunk/refiner gradient + wide-range denoising ([-7.5,-0.5]) + stage-1 soft-ceiling calibration")
    a("--split-chan-v58", default="false", help="OpenStroke58: split physical contact rescue into same-style chan_a and cross-style chan_b (prevents cross-style grille bleed)")
    a("--tpl-belief-v58", default="false", help="OpenStroke58: live Congruent CAD Template LOO Belief inside Layer1BeliefRefiner (zero-init, +256 params)")
    a("--poly-v59", default="false", help="OpenStroke59-Poly: collinear dash-chain trunk guard (tpl_dash_proj +192) + instant Dash-CC external seed propagation (v59_step +384) + calibrated oc_final=0.25")
    a("--poly-v60", default="false", help="OpenStroke60-Poly: direct same-style Dash-CC seed (v60_step +320) + smooth dash-exempt template gates (tpl_trunk_gate +3, v60_tpl_gate +4) + stratified length-ratio affinity + calibrated oc_final=0.18")
    a("--line-refiner-v58", default="false", help="OpenStroke58-Line: dual-channel foreground-protected belief refiner (any-pipe b_pipe + conditional sub-class u_role)")
    a("--hier-line-loss", default="false", help="OpenStroke58-Line: decoupled hierarchical recall-floor loss (0.65 any-pipe floor + 0.35 conditional sub-class role)")
    a("--line-v59", default="false", help="OpenStroke59-Line: structural-support refiner (cross/tee max & count, CC external T-seed, dash-chain template guard, cluster BG spikes, Mode C full style drop) + recall-safe PageGate + length-weighted hier loss")
    a("--line-v60", default="false", help="OpenStroke60-Line: stratified cross-style affinity loss + exact multi-class stage-1 log-odds ceiling + partial-seed BG template spikes + structural column-grid negatives")
    a("--obj-v61", default="false", help="OpenStroke61: Unified Class-Agnostic Object-Centric Refiner (gap_img + 16D embed same_obj grouping + GPU binary objectness + 2-way object-to-stroke broadcast; replaces HVAC 6cls loss)")
    a("--obj-v62", default="false", help="OpenStroke62: Trunk-Aware Incident-Edge Context + Multi-Hop same_l1 CC Pull-In Object-Centric Refiner (clean z_final + hard-boundary diff_obj_fg + auxiliary multi-hop denoising; 0 6cls)")
    a("--obj-v63", default="false", help="OpenStroke63: Anti-Drowning Hub Refiner + Stage-1-Anchored Wide Pull-In (2048) + Zero-Init Object-Level Class Consensus + GPU Same-Pen Long-Dash Bridge (<=42pt)")
    a("--obj-v64", default="false", help="OpenStroke64-Line: Barrier- & Topology-Aware Gap-Ray Grouping (K=5 LoIAlign + endpoint touch/corner + vector ray barrier + pen dashiness + class agreement + separated long-gap loss)")
    a("--obj-v65", default="false", help="OpenStroke65-Line: Spatial Region Gate (4x4 D4 grid) + Junction-Topology & 2-Step FG-Gated Line-Graph Edge Consensus + Focal/Junction-Margin Loss")
    a("--obj-v66", default="false", help="OpenStroke66-Poly (F361): Representation- & Scale-Generalizing 2D HVAC/Polygon Network (0 CAD-packing shortcut + CorridorContextV66 + 4x4 SpatialRegionGateV65 + 12D Junction-Aware Refiner)")
    a("--corridor-v66", default="false", help="OpenStroke66-Poly (F361): Multi-scale symmetric perpendicular CorridorContextV66 (4..72 pt) in ImageBranchV66")
    a("--drop-cad-packing", default="false", help="OpenStroke66-Poly (F361): Enforce mathematically 0 dependence on log_nseg and close_path across all branches")
    a("--dedup-coincident", default="false", help="OpenStroke66-Poly (F361): Lossless Revit 3D->2D exact-coincident stroke deduplication + scatter-back at inference")
    a("--obj-v67", default="false", help="OpenStroke67-Poly (F363): End-to-End 2D CAD Object Grouping (Facing Links) + Dynamic Multi-Class Refiner (0 hardcoded class names)")
    a("--facing-links", default="false", help="OpenStroke67-Poly (F363): GPU Facing-Parallel & Concentric-Arc Cross-Interior Links (ekind bit 64) for un-flanged ducts/elbows")
    a("--obj-classes", default="auto", help="OpenStroke67-Poly (F363): Dynamic object-level class head width: auto (detect from manifest obj_class_names / ocls), 0 (class-agnostic), or explicit K >= 2")
    a("--obj-class-names", default=None, help="OpenStroke67-Poly (F363): Optional comma-separated object class names overriding manifest.json obj_class_names")
    a("--poly-v68", default="false", help="OpenStroke68-Poly (F365): End-to-end closed-polygon B-Rep head (PolyBRepHeadV68: shared-stroke multi-membership, SymRoI5x5, 4-layer E_adj+E_ov Graph Transformer, cls+iou+antisymmetric overlap heads)")
    a("--poly-v69", default="false", help="OpenStroke69-Poly (F367): 2-Phase Cascade B-Rep head (PolyBRepHeadV69: 76D CAD+Ink Morphology, detached Stage-1, dedicated fg_head + cls + 20D antisymmetric ov_head + Phase 2B 14D Clean-Graph Neural Refiner)")
    a("--page-gate-drop-p", type=float, default=None, help="OpenStroke59-Line: training-only PageGate residual dropout probability (default 0.25)")
    a("--tpl-drop-p", type=float, default=None, help="OpenStroke57: stochastic template-context dropout probability during training (default 0.25)")
    a("--draw-order", default="false", help="OpenStroke55: drawing-order attention + style-run pooling between the U-Net and the graph blocks")
    a("--neg-parking", type=float, default=None, help="OpenStroke54: probability of injecting synthetic parking-stall rows (label 0) into a training window")
    a("--neg-dims", type=float, default=None, help="OpenStroke58-Line: probability of injecting same-pipe-style CAD dimension chains & repeated table/frame grids (label 0)")
    a("--contact-links", default="false", help="OpenStroke53: contact (2.5 pt) + draw-order links read by the rescue blocks only")
    a("--contact-v52", default="false", help="OpenStroke52: end-contact rescue channel (end on the other stroke's polyline, any visual style) + short-member belief masking")
    a("--style-drop-p", type=float, default=None, help="OpenStroke48/49/51: stochastic style-cohort drop/merge regularization probability")
    a("--belief-mask-p", type=float, default=None, help="OpenStroke51: training-only structured belief masking probability for Layer1BeliefRefiner")
    a("--stroke-classes", default="auto", help="Dynamic stroke output classes: auto (detect from dataset/manifest: binary -> 1 logit, K>=3 -> K logits), or explicit int (1, 3, 4, ...)")
    a("--class-names", default=None, help="Optional comma-separated stroke class names overriding manifest.json class_names (e.g. other,main,branch)")
    a("--select-by", default="stroke", choices=("stroke", "object"),
      help="OpenStroke41: checkpoint selection criterion (stroke = val stroke F2; object = mean GT+Viewer object F2)")
    a("--closure", type=float, default=0.0, help="OpenStroke30: weight of the closure loss (soft-min of each GT object's stroke logits -> 1; H133)")
    a("--img-aux", type=float, default=0.0, help="E38: weight of the dense pipe-ink loss on the FPN map (needs img_fpn)")
    a("--img-lum", default="false", help="E30: the image branch draws each shape with its own darkness (gray strokes gray)")
    a("--coincide", type=float, default=0.0, help="E36: no loss on true shapes whose (layer, style) group is < this share true")
    a("--restyle-mode", default="free", help="E30/F228/F264: free | order | robust (2D region, 5% flat width) | line / fire (1D path, 35% flat equal-width + s->fs ribbon)")
    a("--pool-by", default="layer", help="E31: layer (PDF layer field) | style (colour + fill + width + kind groups, layer_1)")
    a("--image-branch", default="false", help="E28: draw each window as an image, pretrained CNN features at every shape's points")
    a("--img-pretrained", default="true", help="E28: ImageNet weights for the image backbone (false: random init, for offline tests)")
    a("--layer-head-names", default="false", help="E27: the layer head also reads the layer name tokens (not the shape head)")
    a("--group-context", default="false", help="attention between layer groups and style groups (layer_1), zero-init (H16)")
    a("--relations", type=int, default=None,
      help="OpenStroke3: rounds of message passing along the shape link graph (endpoint / dash gap / tee), zero-init (H17)")
    a("--no-layers", default="false",
      help="OpenStroke28: every shape on one unnamed layer (input = drawing commands, styles, image); no layer statistics or pooling")
    a("--viewer-share", type=float, default=None,
      help="OpenStroke28: Viewer pages (vw_*) together get this share of the training windows, GT pages the rest")
    a("--plumbing-share", type=float, default=None,
      help="PLUMBING pages together get this share of training windows (default: by size, like every page)")
    a("--drop-path", type=float, default=None)
    a("--patch", type=int, default=1024)
    a("--dims", default="64,96,128,192,256")
    a("--enc-depths", default="2,2,2,4,2")
    a("--dec-depths", default="1,1,1,1")
    a("--dim", type=int, default=128, help="openstroke1 width")
    a("--depth", type=int, default=4, help="openstroke1 depth")
    a("--k", type=int, default=16, help="openstroke1 neighbours")
    # back-compat switches of the first CLI
    a("--no-layer-pool", action="store_true", help=argparse_suppress())


def argparse_suppress():
    import argparse

    return argparse.SUPPRESS


def score_fold(args, fold_dir: Path, data: Path, cache: Path, say) -> Path | None:
    """``scores=true``: ``openstroke scores`` on the fold's best.pt right after training (every page of the run's split=all,
    automatically including ``vw_*`` Viewer pages unless ``gt_only=true``, TTA x1, the run's own data and feature cache)
    -> ``<fold>/all_scores.npz``. A failure only warns: best.pt is saved, and the printed command resumes from parts."""
    best = Path(fold_dir) / "best.pt"
    out = Path(fold_dir) / "all_scores.npz"
    include_viewer = not bool(getattr(args, "gt_only", False))
    rerun = (
        f"openstroke scores model={best} data={data} split=all tta=1"
        + (" viewer=true" if include_viewer else "")
        + f" out={out}"
    )
    if not best.exists():
        say(f"WARNING: scores=true but {best} is missing; nothing scored")
        return None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from .score_all import score_all

        scope = "every page" if include_viewer else "every GT page"
        say(f"scores  {best.name} on {scope} (split=all, TTA x1) -> {out}")
        return score_all(
            best, data, out, cache=cache, tta=1, device=getattr(args, "device", "auto"),
            viewer=include_viewer, split="all", log=say,
        )
    except Exception as exc:  # noqa: BLE001 - training already succeeded; scoring can be rerun on its own
        say(f"WARNING: scores=true failed ({type(exc).__name__}: {exc}); rerun with: {rerun}")
        return None


def _steps_arg(v):
    """``steps=``: "auto" or an integer >= 1."""
    if isinstance(v, str) and v.strip().lower() == "auto":
        return "auto"
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError(f"steps must be >= 1 or 'auto', got {v!r}")
    return n


def _bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"expected true/false, got {v!r}")


def _parser_defaults():
    ap = argparse.ArgumentParser()
    add_args(ap)
    return ap.parse_args([])


def _boolish(v) -> bool:
    try:
        return _bool(v)
    except SystemExit:
        return False


def _parse_stroke_classes(v) -> int:
    if v is None:
        return 0
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "auto", "0", "none"):
            return 0
        return max(int(s), 0)
    return max(int(v), 0)


def _ints(v):
    return [int(x) for x in str(v).split(",")] if isinstance(v, str) else list(v)


def finalize(args):
    if not args.model:
        res = str(getattr(args, "resume", None) or "").lower()
        if res in ("", "false", "0", "no"):
            raise SystemExit("model= is required (as in YOLO): " + MODEL_HELP +
                             "\n  e.g. openstroke train model=openstroke3 data=...")
        run = latest_run(Path(args.project), args.name) if res in ("true", "1", "yes") else Path(args.resume)
        args.model = json.loads((run / "args.json").read_text(encoding="utf-8"))["model"]
    explicit = set(getattr(args, "_explicit", None) or ())
    args.start = None
    args.model = ALIASES.get(str(args.model), args.model)
    if args.model in PRESETS:   # a research version: its switches and recipe unless the command line sets them
        arch, flags = PRESETS[args.model]
        for k, v in flags.items():
            if k not in explicit:
                setattr(args, k, v)
        if getattr(args, "weights", None):
            import torch

            ck_path = _checkpoint_of(args.weights)
            if ck_path is None:
                raise SystemExit(f"weights={args.weights}: checkpoint not found")
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = dict(ck["config"])
            prev = dict(ck.get("args") or {})
            if "lr0" not in explicit:
                args.lr0 = 0.0005
            args.start = {
                "checkpoint": str(ck_path),
                "architecture": describe_arch(cfg),
                "run": Path(prev.get("out") or prev.get("name") or "").name or None,
                "epoch": None if ck.get("epoch") is None else int(ck["epoch"]) + 1,
                "val_f2": ck.get("val_f2") or ck.get("best"),
                "threshold": ck.get("threshold"),
                "recipe": {},
                "new_heads": [
                    k for k in ("obj_head", "layer_head", "edge_head", "rel_attn", "piece_head", "region_head",
                                "continuation", "stroke_context", "group_head", "facing_edges", "img_cad", "img_cad_v2",
                                "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni",
                                "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global",
                                "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate",
                                "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "obj_classes", "stroke_classes")
                    if _switch(getattr(args, k, None)) and (
                        (_switch(getattr(args, k, None)) > int(cfg.get(k) or 0))
                        if k in ("rel_attn", "stroke_classes", "obj_classes")
                        else (not cfg.get(k))
                    )
                ],
            }
    elif args.model in DEFAULTS:
        arch = args.model
    else:  # start from a checkpoint: its architecture and its training recipe (OpenOBB-style)
        import torch

        ck_path = _checkpoint_of(args.model)
        if ck_path is None:
            raise SystemExit(f"model={args.model}: expected " + MODEL_HELP)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["config"])
        from .models import base_arch

        arch = base_arch(cfg.get("arch"))   # research version (openstroke30 ...) -> its backbone's defaults; either repo's prefix
        prev = dict(ck.get("args") or {})
        took = {}
        for k in INHERIT:
            if k not in explicit and prev.get(k) is not None:
                setattr(args, k, prev[k])
                took[k] = prev[k]
        for k in ARCH_KEYS:   # what the network is (the config), unless the command adds a head
            if k in cfg and k not in explicit:   # anything the command line sets wins (a new head, another image backbone...)
                setattr(args, k, cfg[k])
        args.start = {"checkpoint": str(ck_path), "architecture": describe_arch(cfg), "run": Path(prev.get("out") or prev.get("name") or "").name or None,
                      "epoch": None if ck.get("epoch") is None else int(ck["epoch"]) + 1, "val_f2": ck.get("val_f2") or ck.get("best"),
                      "threshold": ck.get("threshold"), "recipe": took,
                      "new_heads": [k for k in ("obj_head", "layer_head", "edge_head", "rel_attn", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "img_cad", "img_cad_v2", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "obj_classes", "stroke_classes") if k in explicit and _switch(getattr(args, k, None)) and ((_switch(getattr(args, k, None)) > int(cfg.get(k) or 0)) if k in ("rel_attn", "stroke_classes", "obj_classes") else (not cfg.get(k)))]}
    for k, v in DEFAULTS[arch].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    args.arch = arch
    if not isinstance(args.feature_drop, list):
        args.feature_drop = [f.strip() for f in str(args.feature_drop or "").split(",") if f.strip()]
    for k in ("gt_only", "pdf_balance", "hard_pairs", "region_recoverable", "cos_lr", "tta", "amp", "rot90", "layer_pool", "mode_input", "layer_names", "group_context", "layer_head", "layer_head_names", "image_branch", "img_pretrained", "img_lum", "img_fpn", "img_cad", "img_cad_v2", "obj_head", "no_layers", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "viewer_clean_iso", "ribbon_canon"):
        setattr(args, k, _bool(getattr(args, k)))
    args.stroke_classes = _parse_stroke_classes(getattr(args, "stroke_classes", "auto"))
    args.obj_classes = _parse_stroke_classes(getattr(args, "obj_classes", "auto"))
    ga = getattr(args, "grad_accum", "auto")
    if ga is None or str(ga).strip().lower() in ("", "auto"):
        args.grad_accum = "auto"
    else:
        try:
            ga_i = int(str(ga).strip())
        except ValueError as exc:
            raise ValueError(f"grad_accum must be 'auto' or an integer >= 1, got {ga!r}") from exc
        if ga_i < 1:
            raise ValueError(f"grad_accum must be >= 1, got {ga_i}")
        args.grad_accum = ga_i
    if isinstance(getattr(args, "class_names", None), str):
        cn = [x.strip() for x in args.class_names.split(",") if x.strip()]
        args.class_names = cn or None
    if isinstance(getattr(args, "obj_class_names", None), str):
        ocn = [x.strip() for x in args.obj_class_names.split(",") if x.strip()]
        args.obj_class_names = ocn or None
    if args.graph_topo_uni:
        args.graph_topo = False
        args.graph_topo_v2 = False
        args.graph_topo_v3 = False
        args.graph_topo_fire = False
    elif args.graph_topo_fire:
        args.graph_topo = False
        args.graph_topo_v2 = False
        args.graph_topo_v3 = False
    elif args.graph_topo_v3:
        args.graph_topo = False
        args.graph_topo_v2 = False
    elif args.graph_topo_v2:
        args.graph_topo = False
    if args.img_cad_v2:
        args.img_cad = False
    if getattr(args, "poly_v69", False):
        args.poly_v68 = False
        args.obj_v67 = False
        args.obj_v66 = True
    if args.obj_v67:
        args.obj_v61 = args.obj_v62 = args.obj_v63 = args.obj_v64 = args.obj_v65 = args.obj_v66 = False
    if args.obj_v66:
        args.obj_v61 = args.obj_v62 = args.obj_v63 = args.obj_v64 = args.obj_v65 = False
    if args.obj_v65:
        args.obj_v61 = args.obj_v62 = args.obj_v63 = args.obj_v64 = False
    if args.obj_v64:
        args.obj_v61 = args.obj_v62 = args.obj_v63 = False
    if args.hard_pairs and "tta" not in explicit:
        args.tta = False
    if args.no_layer_pool:
        args.layer_pool = False
    args.dims, args.enc_depths, args.dec_depths = _ints(args.dims), _ints(args.enc_depths), _ints(args.dec_depths)
    return args


def _cache_one(job):
    from .data import load_page

    data, stem, mode, cache, graph, no_layers, pieces, poly68_classes, poly_ver = job
    load_page(
        data, stem, mode, cache, graph=graph, no_layers=no_layers, pieces=pieces,
        poly68_classes=poly68_classes, poly_ver=poly_ver,
    )   # writes the cache files (features + graph + optional poly68/poly69.npz)
    return stem


def build_cache(data: Path, entries, cache: Path, graph: bool, no_layers: bool, say, workers: int | None = None,
                *, pieces: bool = True, poly68_classes: list[str] | tuple[str, ...] | None = None, poly_ver: int = 68) -> None:
    """Features of the pages missing from the cache, computed in parallel processes, with progress (speed, user 2026-11-16: the first
    run on a fresh cache took 4 min one page at a time, silently). Same files as load_page writes; pages already cached are skipped."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .data import page_cache_name
    from .engine.poly_pool import _start_worker
    from .engine.side_worker import cpus as usable_cpus
    from .engine.side_worker import free_ram_gb

    pv = 69 if int(poly_ver) == 69 else 68
    if pv == 69:
        from .poly_brep_v69 import POLY69_CACHE_TAG as poly_tag
    else:
        poly_tag = "poly68"

    def _missing(s: str) -> bool:
        if not (Path(cache) / page_cache_name(s, no_layers)).exists():
            return True
        if poly68_classes and (Path(data) / "gt" / f"{s}.json").is_file() and not (Path(cache) / f"{s}.{poly_tag}.npz").exists():
            return True
        return False

    todo = [(data, s, m, cache, graph, no_layers, pieces, poly68_classes, pv) for s, _, m in entries if _missing(s)]
    if not todo:
        return
    # heaviest pages first: with the pages in name order the run ended waiting for a few large ones
    size = lambda j: os.path.getsize(p) if (p := Path(data) / f"{j[1]}.npz").exists() else 0  # noqa: E731
    todo.sort(key=size, reverse=True)
    n = workers or max(1, min(16, usable_cpus() - 1, len(todo)))
    free = free_ram_gb()
    if free and not workers:   # the heaviest pages run together: a page file of 1 MB takes about 0.15 GB on top of 1.2 GB per process
        need, fit = 0.0, 0
        for j in todo[:n]:
            need += 1.2 + 0.15 * size(j) / 1e6
            if need > 0.85 * free:
                break
            fit += 1
        if fit < n:
            say(f"WARNING: {free:.0f} GB of free RAM: {max(1, fit)} processes for the cache instead of {n}, slower")
        n = max(1, fit)
    tag = f"features+poly{pv}" if poly68_classes else "features"
    say(f"{tag} {len(todo)} pages to compute ({len(entries) - len(todo)} cached), {n} processes -> {cache}")
    t0 = time.time()
    if n == 1:
        for i, j in enumerate(todo, 1):
            _cache_one(j)
            if i % 20 == 0 or i == len(todo):
                say(f"         {i}/{len(todo)} pages ({time.time() - t0:.0f}s)")
        return
    with ProcessPoolExecutor(n, initializer=_start_worker) as ex:   # one core per page, no helpers inside
        for i, _ in enumerate(as_completed([ex.submit(_cache_one, j) for j in todo]), 1):
            _.result()
            if i % 20 == 0 or i == len(todo):
                say(f"         {i}/{len(todo)} pages ({time.time() - t0:.0f}s)")


def next_run_dir(path: Path) -> Path:
    """``runs/train`` if unused, else ``runs/train2``, ``train3``... (as YOLO / OpenOBB)."""

    if not (path / "train.log").exists():
        return path
    i = 2
    while (path.parent / f"{path.name}{i}" / "train.log").exists():
        i += 1
    return path.parent / f"{path.name}{i}"


def latest_run(project: Path, name: str) -> Path:
    runs = [p for p in project.glob(f"{name}*") if (p / "train.log").exists()]
    if not runs:
        raise SystemExit(f"resume: no run under {project}/{name}*")
    return max(runs, key=lambda p: (p / "train.log").stat().st_mtime)


def init_checkpoint(model_arg: str, fold: int, weights: str | None = None) -> Path | None:
    """``model=`` (or optional ``weights=`` with a preset ``model=``) -> checkpoint to start fold ``fold`` from
    (None: a fresh model). A run folder gives each fold its own ``fold<k>/best.pt``, so no fold starts from weights
    that saw its validation pages."""

    src = weights or model_arg
    src = ALIASES.get(str(src), src) if isinstance(src, str) else src
    if src in DEFAULTS or src in PRESETS:
        return None
    p = Path(src)
    if p.is_dir():
        ck = p / f"fold{fold}" / "best.pt"
        if not ck.exists():
            raise FileNotFoundError(f"{'weights' if weights else 'model'}={src}: no {ck}")
        return ck
    if p.suffix == ".pt" and p.exists():
        return p
    raise ValueError(f"{'weights' if weights else 'model'}={src!r}: expected one of {tuple(DEFAULTS)}, a run folder or an existing .pt")


def _child_args(args):
    """A fold process of ``parallel=N``: the parent's finalized arguments, one fold, the parent's run folder."""

    out = Path(args.out)
    prev = json.loads((out / "args.json").read_text(encoding="utf-8"))
    # a run started by an older version lacks newer options: take their defaults (their old behaviour)
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = argparse.Namespace(**{**vars(ap.parse_args([])), **prev})
    for k in ("gt_only", "pdf_balance", "hard_pairs", "region_recoverable", "cos_lr", "tta", "amp", "rot90", "layer_pool", "mode_input", "layer_names", "group_context", "layer_head", "layer_head_names", "image_branch", "img_pretrained", "img_lum", "img_fpn", "img_cad", "img_cad_v2", "obj_head", "no_layers", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse", "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate", "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links", "viewer_clean_iso", "ribbon_canon"):
        setattr(ns, k, _bool(getattr(ns, k)))
    ns.stroke_classes = _parse_stroke_classes(getattr(ns, "stroke_classes", 1))
    ns.obj_classes = _parse_stroke_classes(getattr(ns, "obj_classes", 0))
    ns.child, ns.fold, ns.parallel, ns.workers = args.child, str(args.child), 1, args.workers
    ns.resume, ns.out, ns.exist_ok = bool(args.resume), str(out), True
    return ns


def _run_parallel(args, run, out_root, say) -> None:
    """One ``openstroke train --child k`` process per fold, at most ``args.parallel`` at a time. Each writes
    ``fold<k>/train.log`` and ``fold<k>/console.log``; this process prints each fold's validation rows."""

    import csv

    n = max(1, min(args.parallel, len(run)))
    from .engine.trainer import resolve_workers

    workers = max(2, min(resolve_workers(args.workers), (os.cpu_count() or 8) // n - 1))
    say(f"parallel {n} fold processes on one device, {workers} data workers each "
        f"(per fold: {out_root}/fold<k>/train.log, console.log)")
    queue, live, seen, failed = list(run), {}, {}, []
    while queue or live:
        while queue and len(live) < n:
            f = queue.pop(0)
            fo = out_root / f"fold{f}"
            fo.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "openstroke", "train", "--child", str(f), "--out", str(out_root),
                   "--workers", str(workers)] + (["--resume", "true"] if args.resume else [])
            con = open(fo / "console.log", "a", encoding="utf-8")
            pkg_root = str(Path(__file__).resolve().parents[1])
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))}
            live[f] = (subprocess.Popen(cmd, stdout=con, stderr=subprocess.STDOUT, env=env), con)
            say(f"fold {f + 1}: started (pid {live[f][0].pid})")
        time.sleep(5)
        for f in sorted(live):
            csvp = out_root / f"fold{f}" / "results.csv"
            if csvp.exists():
                rows = list(csv.DictReader(open(csvp, encoding="utf-8")))
                for r in rows[seen.get(f, 0):]:
                    if r.get("F2"):
                        say(f"fold {f + 1}  epoch {r['epoch']:>3}/{args.epochs}  bce {float(r['bce_loss']):.4f}  "
                            f"P {float(r['P']):.3f} R {float(r['R']):.3f} F2 {float(r['F2']):.3f} "
                            f"F2@0.5 {float(r['F2@0.5']):.3f} thr {float(r['thr']):.2f}  {r['epoch_s']}s")
                seen[f] = len(rows)
        for f in sorted(live):
            proc, con = live[f]
            if proc.poll() is None:
                continue
            con.close()
            del live[f]
            tail = (out_root / f"fold{f}" / "console.log").read_text(encoding="utf-8", errors="replace").splitlines()
            if proc.returncode == 0:
                start = max((i for i, l in enumerate(tail) if l.startswith(f"Fold {f + 1} best.pt")), default=len(tail))
                block = []
                for line in tail[start:]:
                    if line.startswith("fold ") and " done (" in line:
                        break
                    block.append(line)
                say("\n".join(block))
            else:
                failed.append(f)
                say(f"fold {f + 1}: FAILED (exit {proc.returncode}); last lines of console.log:\n" + "\n".join(tail[-15:]))
    if failed:
        say(f"WARNING: folds {[f + 1 for f in failed]} failed; rerun with resume=true (finished folds are skipped)")


def _evaluate_stroke_run(args, data, folds, cache, out, say, result):
    """Run the fixed comparison after a GT-only, layer-free stroke fine-tune."""
    import torch

    from .compare_stroke_checkpoints import evaluate

    device = "cuda" if args.device == "auto" else args.device
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        say("Paired stroke evaluation skipped (requires a CUDA runtime)")
        return {"status": "skipped", "reason": "CUDA required"}
    candidate = "best.pt"
    label = candidate
    if args.hard_pairs:
        epoch = result.get("best_finetuned_epoch")
        if epoch is None:
            say("Paired stroke evaluation skipped (no checkpoint after a successful update)")
            return {"status": "skipped", "reason": "no updated weights"}
        candidate = "best_finetuned.pt"
        label = f"{candidate} (epoch {epoch})"
    try:
        report = evaluate(
            data, init_checkpoint(args.model, 0), out / "fold0" / candidate,
            out=out, folds=folds, cache=cache, device=device,
            baseline_label="input checkpoint", candidate_label=label, log=say,
        )
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        say(f"WARNING: paired stroke evaluation failed ({message}). Training checkpoints are saved in {out}.")
        return {"status": "failed", "error": message}
    return {"status": "complete", "report": report.relative_to(out.resolve()).as_posix()}


#: options that describe the data, not the network: a dataset with its own protocol does not take them from the start checkpoint (F213:
#: E114 was trained with modes=hvac and viewer_share=0.65, which would drop every FIRE / PLUMBING page of fire1 / thin1)
DATA_OPTIONS = {"modes": "all", "viewer_share": None, "plumbing_share": None}


def apply_protocol(args, manifest: dict, say) -> None:
    """F213: a dataset's ``manifest["protocol"]`` = {"name", "sampling": {cohort: share} | None, "select": [cohorts]} sets how train
    windows are drawn and which val cohorts pick the threshold and best.pt (data.page_cohort: ``fire:gt``, ``plumbing:viewer`` ...), so the
    command stays ``data model epochs project name``. The command line still wins: an explicit ``plumbing_share`` / ``viewer_share``
    replaces the protocol's sampling, an explicit ``modes`` filters pages. Datasets without a protocol (e11, e12) are unchanged."""
    protocol = manifest.get("protocol")
    args.protocol = protocol
    if not protocol:
        return
    if getattr(args, "gt_only", False):
        raise ValueError("gt_only=true is the HVAC hvac10b GT split; this dataset carries its own protocol (drop gt_only)")
    explicit = set(getattr(args, "_explicit", None) or ())
    reset = {}
    for k, default in DATA_OPTIONS.items():
        if k not in explicit and getattr(args, k, default) != default:
            reset[k] = getattr(args, k)
            setattr(args, k, default)
    if protocol.get("sampling") and (args.viewer_share is not None or args.plumbing_share is not None):
        args.protocol = {**protocol, "sampling": None}
        say("protocol sampling replaced by the command line's plumbing_share / viewer_share")
    p = args.protocol
    say(f"protocol {p.get('name', '?')}: sampling " + (", ".join(f"{g} {v:g}" for g, v in p["sampling"].items()) if p.get("sampling")
                                                        else "sqrt(shapes) per page") +
        f"; threshold and best.pt on the mean stroke F2 of {', '.join(p.get('select') or ['all val pages'])}"
        + (f"; not taken from the checkpoint: {reset}" if reset else ""))


def filter_modes(args, entries, say):
    """Keep the pages of ``args.modes``. A ``modes`` taken from the start checkpoint (not typed) that matches no page of this dataset
    describes the checkpoint's data, not this one: it is dropped together with the checkpoint's viewer_share / plumbing_share
    (F213b: EF2 on a thin1 zip without a protocol kept E114's modes=hvac and trained on 0 pages). No page left is an error."""
    if str(args.modes) not in ("all", "both"):
        keep = {m.strip() for m in str(args.modes).split(",") if m.strip()}
        bad = keep - {"fire", "hvac", "plumbing"}
        if bad:
            raise SystemExit(f"modes={args.modes}: unknown {sorted(bad)} (fire, hvac, plumbing)")
        kept = [e for e in entries if e[2] in keep]
        explicit = set(getattr(args, "_explicit", None) or ())
        if not kept and entries and "modes" not in explicit:
            reset = {k: getattr(args, k) for k, d in DATA_OPTIONS.items() if k not in explicit and getattr(args, k, d) != d}
            for k in reset:
                setattr(args, k, DATA_OPTIONS[k])
            say(f"WARNING: the checkpoint's {reset} matches no page of this dataset ({', '.join(sorted({e[2] for e in entries}))}): "
                "not applied" + ("" if getattr(args, "protocol", None) else
                                 "; manifest.json has no protocol (zip built before F213): rebuild / re-upload it for cohort sampling "
                                 "and selection"))
        else:
            entries = kept
    if not entries:
        raise SystemExit(f"no page to train on (modes={args.modes}); pass modes=all or check data= / folds=")
    return entries


def dataset_primitive(manifest: dict, pages: dict) -> str:
    """Classify a CAD vector dataset purely by its geometric primitive (discipline-agnostic):
    - ``"region"``: 2D closed-boundary objects with multi-stroke polygon instances & region classes
      (``oinst >= 0`` and ``ocls > 0`` — e.g. ducts, fittings, beams, rooms, equipment panels).
    - ``"line"``: 1D path/network strokes without 2D region instances (binary or multi-class stroke
      labels — e.g. fire/plumbing pipes, electrical conduits, centerlines).
    An explicit ``manifest["primitive"]`` in ``{"region", "line"}`` overrides auto-detection."""
    m_prim = str(manifest.get("primitive") or "").strip().lower()
    if m_prim in ("region", "line"):
        return m_prim
    has_region_inst = any(
        getattr(p, "oinst", None) is not None
        and getattr(p, "ocls", None) is not None
        and bool((p.oinst >= 0).any())
        and bool((p.ocls > 0).any())
        for p in pages.values()
    )
    return "region" if has_region_inst else "line"


def report_object_labels(pages: dict, say) -> None:
    """Object models (OpenStroke61 / 62): say where the object labels come from (F334, user 2026-12-11).

    Object labels come only from the dataset ``oinst``; a positive page without ``oinst`` trains with all its foreground
    strokes as ONE object (the default for tasks that only need strokes). A dataset that mixes both teaches two object
    definitions at once, so that is called out loudly; foreground strokes without ``oinst`` on labelled pages are counted.
    """
    pos, lab, miss_len, fg_len, unlabelled = 0, 0, 0.0, 0.0, []
    for s, p in pages.items():
        y = np.asarray(p.label) > 0
        if not y.any():
            continue
        pos += 1
        oi = getattr(p, "oinst", None)
        if oi is None or not (np.asarray(oi)[y] >= 0).any():
            unlabelled.append(s)
            continue
        lab += 1
        L = np.asarray(p.length, np.float64)
        fg_len += float(L[y].sum())
        miss_len += float(L[y & (np.asarray(oi) < 0)].sum())
    say(f"objects {lab} / {pos} positive pages carry oinst; {len(unlabelled)} without -> one object per page"
        + (f"; {100 * miss_len / fg_len:.2f} % of foreground length on labelled pages has no oinst (left out of the object loss)"
           if fg_len > 0 and miss_len > 0 else ""))
    if lab and unlabelled:
        say(f"WARNING objects: dataset mixes pages with and without oinst ({lab} vs {len(unlabelled)}): two object "
            f"definitions in one run. Without oinst, e.g. {', '.join(unlabelled[:5])}")


def dataset_object_names(data: Path, stems: list[str]) -> dict[str, int]:
    """Object names of the label files with their counts, most frequent first."""
    from collections import Counter

    c: Counter = Counter()
    for s in stems:
        f = Path(data) / "gt" / f"{s}.json"
        if f.is_file():
            c.update(str(o.get("shape_name") or "").strip() for o in json.loads(f.read_text(encoding="utf-8")) if len(o.get("vertices") or []) >= 3)
    c.pop("", None)
    return dict(c.most_common())


def adapt_dataset_heads(args, manifest: dict, pages: dict, say) -> None:
    """Dynamic output-head & minimal two-primitive (`region` vs `line`) adaptation:
    - Infers stroke class count + class_names from the dataset/manifest (binary {0, 1} -> 1-logit sigmoid;
      K >= 3 -> K-logit softmax).
    - Uses pure geometry (`dataset_primitive`: 2D closed `"region"` vs 1D `"line"`), zero discipline-name
      hardcoding, while keeping ONE universal `OpenStroke48 + g4` vector backbone across all CAD drawings."""
    from .metrics import FIRE3_CLASSES, resolve_class_names

    explicit = set(getattr(args, "_explicit", None) or ())
    m_names = manifest.get("class_names")
    if isinstance(m_names, (list, tuple)) and len(m_names) >= 2:
        m_names = [str(x) for x in m_names]
    else:
        m_names = None

    max_lab = max((int(p.label.max()) for p in pages.values() if len(p)), default=1)
    n_raw = max(len(m_names) if m_names else 0, max_lab + 1, 2)

    if "stroke_classes" not in explicit or int(getattr(args, "stroke_classes", 0) or 0) == 0:
        args.stroke_classes = 1 if n_raw <= 2 else int(n_raw)
    else:
        args.stroke_classes = max(int(args.stroke_classes), 1)

    if args.stroke_classes > 1:
        if getattr(args, "class_names", None) and len(args.class_names) == args.stroke_classes:
            args.class_names = [str(x) for x in args.class_names]
        elif m_names and len(m_names) >= args.stroke_classes:
            args.class_names = m_names[: args.stroke_classes]
        elif args.stroke_classes == 3 and pages and all(p.mode == "fire" for p in pages.values()):
            args.class_names = list(FIRE3_CLASSES)
        else:
            args.class_names = list(resolve_class_names(args.stroke_classes))
    else:
        if not getattr(args, "class_names", None) and m_names and len(m_names) == 2:
            args.class_names = list(m_names)

    prim = dataset_primitive(manifest, pages)
    is_uni = bool(getattr(args, "graph_topo_uni", False)) or str(getattr(args, "model", "")) in (
        "openstroke46", "openstroke47", "openstroke48", "openstroke49",
        *(f"openstroke{n}" for n in range(51, 59)),
        *(f"openstroke{n}-poly" for n in range(51, 59)),
        "openstroke58-line", "openstroke59-line", "openstroke60-line", "openstroke-poly", "openstroke-line", "openstroke_fire3",
    )
    adapted = []
    if args.stroke_classes > 1 or (is_uni and prim == "line"):
        for k, off_val in (("edge_head", False), ("edge_pairs", False), ("group_head", False), ("closure", 0.0), ("viewer_clean_iso", False)):
            if k not in explicit and getattr(args, k, off_val) != off_val:
                setattr(args, k, off_val)
                adapted.append(f"{k}={off_val}")
        if "select_by" not in explicit and getattr(args, "select_by", "stroke") == "object" and (args.stroke_classes > 1 or prim == "line"):
            args.select_by = "stroke"
            adapted.append("select_by=stroke")
    if is_uni and prim == "line":
        line_defaults = {
            "restyle_mode": "line",
            "restyle": 0.75,
            "scale": 1.0,
            "rot_free": 0.35,
            "paste": 0.35,
            "paste_mode": "both",
            # Synthetic 2D box/arrow negatives help multi-class 1D path runs separate symbols from branches,
            # while binary 1D path runs keep pure CAD negatives so filled-polyline ribbons stay unbiased.
            "neg_boxes": 0.30 if args.stroke_classes > 1 else 0.0,
            # F317: pipes drawn as CAD linetypes (long 18-45 pt dashes with 10-36 pt gaps, dense short dashes, dash-dot
            # with grey fillers) on any class; balanced with dashed background so "dashed" never means "pipe"
            "dash_aug": 0.35,
        }
        if getattr(args, "obj_v64", False) or getattr(args, "obj_v65", False):
            # F353/F356: dual-mode sparse_bg (50% global sparse + 50% spatial-zone exterior clearing, positive windows
            # only + page_ctx sync) so sparse/outdoor perimeter plans (e.g. `p111`) stay active while negatives stay 0 pt.
            line_defaults["sparse_bg"] = 0.22
        if getattr(args, "obj_v65", False):
            # F359: stronger filled-ribbon augmentation so rare tc=2 filled pipes do not decay in late epochs.
            line_defaults["ribbon_aug"] = 0.35
        if not ((getattr(args, "protocol", None) or {}).get("sampling")):
            line_defaults["pdf_balance"] = True
        for k, val in line_defaults.items():
            if k not in explicit and getattr(args, k, None) != val:
                setattr(args, k, val)
                adapted.append(f"{k}={val}")
    elif is_uni and prim == "region":
        # Prevent high-precision GT pages from being starved when mixed with bulk `vw_*` Viewer pages
        # (e.g. e13_v6 has 20 GT + 168 Viewer = 10.6% GT without viewer_share=0.65).
        has_vw = any(s.startswith("vw_") for s in pages)
        has_gt = any(not s.startswith("vw_") for s in pages)
        if (
            has_vw
            and has_gt
            and "viewer_share" not in explicit
            and getattr(args, "viewer_share", None) is None
            and not getattr(args, "gt_only", False)
            and not ((getattr(args, "protocol", None) or {}).get("sampling"))
        ):
            args.viewer_share = 0.65
            adapted.append("viewer_share=0.65")

    # F279: lossless input + representation invariance by augmentation (all primitives); heavy pens only matter for 2D regions
    if is_uni and getattr(args, "ribbon_aug", None) is None:
        args.ribbon_aug = 0.25
        adapted.append("ribbon_aug=0.25")
    if is_uni and prim == "region" and getattr(args, "heavy_pen", None) is None:
        args.heavy_pen = 0.15
        adapted.append("heavy_pen=0.15")

    if args.stroke_classes > 1:
        say(f"classes [{prim}] dynamic output head: K={args.stroke_classes} {args.class_names}"
            + (f"  (adapted: {', '.join(adapted)})" if adapted else ""))
    elif adapted:
        say(f"classes [{prim}] binary sigmoid head  (adapted: {', '.join(adapted)})")

    # OpenStroke67/68/69-Poly: dynamic object-level class head driven purely by dataset manifest / ocls (0 hardcoded names)
    if getattr(args, "obj_v67", False) or getattr(args, "poly_v69", False):
        tag_o = "v69" if getattr(args, "poly_v69", False) else "v67"
        mo_names = manifest.get("obj_class_names")
        if isinstance(mo_names, (list, tuple)) and len(mo_names) >= 2:
            mo_names = [str(x) for x in mo_names]
        else:
            mo_names = None
        max_oc = max(
            (int(p.ocls.max()) for p in pages.values() if getattr(p, "ocls", None) is not None and len(p.ocls)),
            default=0,
        )
        n_obj_raw = max(len(mo_names) if mo_names else 0, (max_oc + 1) if max_oc > 0 else 0)
        if mo_names and getattr(args, "poly_v69", False):
            n_obj_raw = len(mo_names)   # polygon targets are matched to the labels by name, never by the npz class number
        if "obj_classes" not in explicit or int(getattr(args, "obj_classes", 0) or 0) == 0:
            args.obj_classes = int(n_obj_raw) if n_obj_raw >= 2 else 0
        else:
            args.obj_classes = max(int(args.obj_classes), 0)
        if args.obj_classes >= 2:
            if getattr(args, "obj_class_names", None) and len(args.obj_class_names) == args.obj_classes:
                args.obj_class_names = [str(x) for x in args.obj_class_names]
            elif mo_names and len(mo_names) >= args.obj_classes:
                args.obj_class_names = mo_names[: args.obj_classes]
            else:
                args.obj_class_names = ["other"] + [f"obj_{k}" for k in range(1, args.obj_classes)]
            say(f"objects [{tag_o}] dynamic multi-class head: K_obj={args.obj_classes} {args.obj_class_names}")
        else:
            args.obj_class_names = None
            say(f"objects [{tag_o}] class-agnostic mode (no ocls / obj_class_names in dataset)")


def main_train(args) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")   # asking for the GPU must not start CUDA before engine.multi_gpu forks
    if getattr(args, "child", None) is not None:
        args = _child_args(args)
    if not hasattr(args, "arch"):
        args = finalize(args)
    from .data import load_page, pack_edges, page_bytes
    from .engine.trainer import Trainer, summarize

    data = Path(args.data)
    project = Path(args.project)
    child = getattr(args, "child", None)
    if child is not None:
        out_root = Path(args.out)
    elif args.resume and str(args.resume).lower() not in ("false", "0", "no"):
        out_root = latest_run(project, args.name) if str(args.resume).lower() in ("true", "1", "yes") else Path(args.resume)
        args.resume = True
        prev = json.loads((out_root / "args.json").read_text(encoding="utf-8"))
        prev_os37 = prev.get("stroke_context", False) and not prev.get("group_head", False) and not prev.get("facing_edges", False)
        fixed_schedule = prev.get("model") == "openstroke35" or prev.get("continuation", False) or prev_os37 or prev.get("hard_pairs", False)
        requested_epochs = args.epochs if "epochs" in (getattr(args, "_explicit", None) or []) else None
        # every option of the run being resumed (an option newer than the run keeps its default = old behaviour);
        # only how this session runs it may change
        for k, v in prev.items():
            if k not in ("resume", "parallel", "child", "workers", "device", "out", "exist_ok", "val_batch", "grad_accum", "compile"):
                setattr(args, k, v)
        args.region_recoverable = prev.get("region_recoverable", False)
        if "ribbon_canon" not in prev:   # F279: runs older than the setting read pages as their architecture did
            from .ribbon import resolve as _ribbon_resolve

            args.ribbon_canon = _ribbon_resolve({"arch": prev.get("arch") or prev.get("model"), **prev})
        if fixed_schedule and requested_epochs is not None:
            if requested_epochs < prev["epochs"] or requested_epochs > 50:
                raise ValueError("The 50-epoch schedule expects the same or a larger epoch budget up to 50")
            args.epochs = requested_epochs
    else:
        args.resume = False
        out_root = Path(args.out) if args.out else project / args.name
        if not args.exist_ok:
            out_root = next_run_dir(out_root)
    data = Path(args.data)  # after a resume restored the run's own options (it used to stay at the default data)
    out_root.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else data.parent / "cache"   # next to the dataset (local disk on Colab), not in project
    log_dir = out_root / f"fold{child}" if child is not None else out_root
    log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / "train.log", "a", encoding="utf-8")

    def log(s):  # file only
        logf.write(s + "\n")
        logf.flush()

    def say(s):  # console + file
        print(s, flush=True)
        log(s)

    folds_path = Path(args.folds) if args.folds else data / "folds.json"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    folds = load_folds(folds_path)
    entries, warn = resolve(manifest, folds)
    apply_protocol(args, manifest, say)
    region_protocol = args.model == "openstroke35" or getattr(args, "region_head", False)
    if args.continuation:
        if not (args.gt_only and args.no_layers and args.epochs <= 50) or any(
                (args.layer_head, args.layer_names, args.layer_head_names, args.obj_head, args.edge_head,
                 args.rel_attn, args.piece_head, args.region_head, args.pretrain, args.paste)):
            raise ValueError("OpenStroke36 expects the GT-only split, a stroke-only no-layer checkpoint, and at most 50 epochs")
    if args.stroke_context and not args.group_head and not args.facing_edges:
        if not (args.start and args.gt_only and args.no_layers and args.image_branch and args.img_fpn
                and 1 <= args.epochs <= 50) or any(
                (args.layer_head, args.layer_names, args.layer_head_names, args.obj_head, args.edge_head,
                 args.piece_head, args.region_head, args.continuation, args.pretrain, args.paste)):
            raise ValueError("OpenStroke37 requires fine-tuning a layer-free image+FPN stroke checkpoint on the GT-only split")
    if args.hard_pairs:
        if not (args.start and args.start["architecture"] == "openstroke28" and args.gt_only and args.no_layers
                and str(args.fold) in ("all", "0") and 1 <= args.epochs <= 50
                and args.val_every == 1 and not args.tta) or any(
                (args.layer_head, args.layer_names, args.layer_head_names, args.obj_head, args.edge_head,
                 args.piece_head, args.region_head, args.continuation, args.stroke_context,
                 args.closure, args.img_aux, args.pretrain, args.paste)):
            raise ValueError("hard_pairs requires an E114-style stroke checkpoint, GT-only fold 0, val_every=1 and tta=false")
    gt_only = bool(args.gt_only or region_protocol)
    if region_protocol:
        if not args.no_layers or args.layer_names or args.layer_head_names or args.paste:
            raise ValueError("OpenStroke35 needs layer-free inputs and aligned piece geometry (paste=0)")
        if args.epochs > 50 and args.model == "openstroke35":
            raise ValueError("OpenStroke35 pilot schedule is fixed at 50 epochs")
    if args.region_recoverable and not (args.region_head and args.piece_head and args.piece_loss > 0 and not args.pretrain):
        raise ValueError("region_recoverable requires supervised training of the piece and region heads")
    if gt_only:
        from .region_data import gt_entries

        entries, proof = gt_entries(data, manifest, entries, require_pieces=bool(args.piece_head or region_protocol))
        proof["seed"] = args.seed
        train_seed = manifest.get("e12", {}).get("train_seed") if region_protocol else None
        if train_seed:
            proof["train_candidates"] = train_seed
        (out_root / "gt_split.json").write_text(json.dumps(proof, indent=1), encoding="utf-8")
        say("GT-only hvac10b: 19 train / 5 val, seed " + str(args.seed))
        if train_seed:
            say(f"Train pieces from stage-1 predictions: TTA x{train_seed['tta']} at {train_seed['threshold']}, "
                f"teacher SHA256 {train_seed['teacher_sha256']}")
        cache = cache / ("hvac35_gt_e12" if region_protocol else "hvac_gt")
    entries = filter_modes(args, entries, say)
    if child is None:
        (out_root / "args.json").write_text(json.dumps(vars(args), indent=1, default=str), encoding="utf-8")
    st = getattr(args, "start", None)
    version = run_version(args)
    if st:   # what is being loaded, in plain words (user 2026-11-16)
        say(f"start   {st['checkpoint']}")
        say(f"        weights of {st['architecture']}" + (f" | run {st['run']}" if st.get('run') else "") +
            (f" | epoch {st['epoch']}" if st.get('epoch') else "") + (f" | val F2 {float(st['val_f2']):.3f}" if st.get('val_f2') else "") +
            f"  ->  trains {version}" + (f" (new: {', '.join(st['new_heads'])})" if st.get('new_heads') else ""))
        if st.get("recipe"):   # only what differs from the defaults: the rest is the usual recipe
            base = vars(_parser_defaults()) | DEFAULTS.get(args.arch, {})
            diff = {k: v for k, v in st["recipe"].items() if base.get(k) != v and not (isinstance(v, bool) and str(base.get(k)).lower() == str(v).lower())}
            say("        recipe from the checkpoint" + (": " + " ".join(f"{k}={','.join(v) if isinstance(v, list) else v}" for k, v in diff.items())
                                                         if diff else ": the defaults"))
    elif args.model in PRESETS:
        say(f"start   new {args.model} ({PRESETS[args.model][0]} + " + " + ".join(k if v is True else f"{k}={v}" for k, v in PRESETS[args.model][1].items()
                                                                            if k in ARCH_KEYS and v) + ")")
    if args.region_recoverable:
        say("E134 region targets: match raw IoU >= 0.50 first, then recover unmatched proposals with GT length coverage >= 0.50")
    say(f"OpenStroke train  {out_root}  {version}  model={args.model}  data={data}  folds={folds_path.name} "
        f"[{folds.get('status')}]")
    if folds.get("status") != "confirmed":
        say("WARNING: fold file is a proposal, not confirmed by the user: numbers are provisional")
    dups = [w.split("(", 1)[1].split(")", 1)[0] for w in warn if "duplicate_choice" in w]
    if dups:
        say(f"WARNING: {len(dups)} pages with two GT versions skipped (no duplicate_choice): {', '.join(dups)}")
    for w in warn:
        log("WARNING: " + w)
    say(f"train   epochs={args.epochs} steps={args.steps} batch={args.batch} grad_accum={getattr(args, 'grad_accum', 'auto')} window={args.window} lr0={args.lr0} "
        f"lrf={args.lrf} {'cos' if args.cos_lr else 'linear'} warmup={args.warmup_epochs}ep wd={args.weight_decay} "
        f"ema={args.ema} clip={args.clip} patience={args.patience} amp={args.amp}"
        + (f" select_by={args.select_by}" if getattr(args, "select_by", "stroke") != "stroke" else ""))
    say(f"loss    BCE (length+1)^{args.alpha} x pos_weight {args.pos_weight}" + (f" + Lovasz {args.lovasz}" if args.lovasz else "")
        + (f" + GroupCls {args.group_loss}" if getattr(args, "group_head", False) and getattr(args, "group_loss", 0) else ""))
    say(f"augment flip {args.fliplr} | rot90 {args.rot90}"
        + (f" | rot_free {args.rot_free}" if getattr(args, "rot_free", 0) else "")
        + f" | scale ±{args.scale} | color perm {args.color} | gray "
        f"{args.gray} | restyle {args.restyle} ({args.restyle_mode}) | drop shapes ≤{args.drop_tokens}"
        + (f" | page mix {args.paste} ({getattr(args, 'paste_mode', 'region')})" if getattr(args, "paste", 0) else "")
        + (f" | sparse_bg {args.sparse_bg}" if getattr(args, "sparse_bg", 0) else "")
        + (f" | neg_boxes {args.neg_boxes}" if getattr(args, "neg_boxes", 0) else "")
        + (f" | neg_parking {args.neg_parking}" if getattr(args, "neg_parking", 0) else "")
        + (f" | neg_dims {args.neg_dims}" if getattr(args, "neg_dims", 0) else "")
        + (f" | ribbon_aug {args.ribbon_aug}" if getattr(args, "ribbon_aug", 0) else "")
        + (f" | dash_aug {args.dash_aug}" if getattr(args, "dash_aug", 0) else "")
        + (f" | explode_aug {args.explode_aug}" if getattr(args, "explode_aug", 0) else "")
        + (f" | spatial_zoom {args.spatial_zoom}" if getattr(args, "spatial_zoom", 0) else "")
        + (f" | dup_aug {args.dup_aug}" if getattr(args, "dup_aug", 0) else "")
        + (f" | heavy_pen {args.heavy_pen}" if getattr(args, "heavy_pen", 0) else "")
        + (f" | pale_fg {args.pale_fg}" if getattr(args, "pale_fg", 0) else "")
        + (" | viewer_clean_iso" if getattr(args, "viewer_clean_iso", False) else "")
        + (" | TTA x8 on final val" if args.tta else ""))
    say(f"inputs  mode_input={args.mode_input}  layer_names={args.layer_names} (name_drop {args.name_drop})  "
        f"group_context={args.group_context}  relations={args.relations}  feature_drop={args.feature_drop or '-'}  "
        f"plumbing_share={args.plumbing_share}  no_layers={getattr(args, 'no_layers', False)}  viewer_share={getattr(args, 'viewer_share', None)}"
        f"  ribbon_canon={bool(getattr(args, 'ribbon_canon', False))}")
    t0 = time.time()
    pages = {}
    graph = (bool(getattr(args, "relations", 0)) or args.arch == "openstroke4" or bool(getattr(args, "rel_attn", 0))
             or bool(getattr(args, "edge_head", False)) or bool(getattr(args, "group_head", False)))
    if args.continuation:
        graph = "continuation"
    elif getattr(args, "facing_edges", False):
        graph = "facing"
    elif getattr(args, "contact_links", False):   # OpenStroke53 (F289)
        graph = "contact"
    no_layers = bool(getattr(args, "no_layers", False))
    pieces = bool(args.piece_head)
    from .ribbon import set_enabled as _ribbon_set

    _ribbon_set(bool(getattr(args, "ribbon_canon", False)))   # F279: workers started below inherit it
    use_p68 = bool(getattr(args, "poly_v68", False))
    use_p69 = bool(getattr(args, "poly_v69", False))
    use_poly = use_p68 or use_p69
    poly_ver = 69 if use_p69 else 68
    p68_classes = None
    if use_poly:
        if getattr(args, "obj_class_names", None):
            p68_classes = list(args.obj_class_names)
        elif isinstance(manifest.get("obj_class_names"), (list, tuple)) and len(manifest["obj_class_names"]) >= 2:
            p68_classes = [str(x) for x in manifest["obj_class_names"]]
        elif use_p69:
            found = dataset_object_names(data, [s for s, _, _ in entries])
            if found:
                p68_classes = ["other", *found]
                manifest = {**manifest, "obj_class_names": p68_classes}
                say(f"objects [v69] manifest names no object classes; taken from the labels: {found}")
        if use_p69 and p68_classes:
            from .poly_brep import map_gt_poly_name

            left = {k: n for k, n in dataset_object_names(data, [s for s, _, _ in entries]).items() if map_gt_poly_name(k, p68_classes)[0] <= 0}
            if left:
                say(f"objects [v69] labelled but not trained on (background): {left}")
    build_cache(
        data, entries, cache, graph, no_layers, say, workers=2 if args.continuation else None,
        pieces=pieces, poly68_classes=p68_classes, poly_ver=poly_ver,
    )
    need_mseg = float(getattr(args, "explode_aug", 0.0) or 0.0) > 0.0
    for s, _, mode in entries:
        pages[s] = pack_edges(load_page(
            data, s, mode, cache, graph=graph, no_layers=no_layers, pieces=pieces,
            attach_mseg=need_mseg, poly68_classes=p68_classes, poly_ver=poly_ver,
        ))
    adapt_dataset_heads(args, manifest, pages, say)
    if use_poly and getattr(args, "obj_class_names", None):
        if not p68_classes:
            from .data import attach_poly68
            for s, pg in pages.items():
                if pg.poly68 is None:
                    attach_poly68(pg, data / f"{s}.npz", data / "gt" / f"{s}.json", cache, args.obj_class_names, poly_ver=poly_ver)
        n_p68 = sum(1 for pg in pages.values() if pg.poly68 is not None and len(pg.poly68["poly_geo"]) > 0)
        tot_p68 = sum(len(pg.poly68["poly_geo"]) for pg in pages.values() if pg.poly68 is not None)
        say(f"poly{poly_ver}  {n_p68}/{len(pages)} pages cached ({tot_p68:,} closed B-Rep proposals, K_obj={args.obj_classes})")
    if getattr(args, "obj_v61", False) or getattr(args, "obj_v62", False) or getattr(args, "obj_v63", False) or getattr(args, "obj_v64", False) or getattr(args, "obj_v65", False) or getattr(args, "obj_v66", False) or getattr(args, "obj_v67", False) or use_poly:
        report_object_labels(pages, say)
    if child is None:
        (out_root / "args.json").write_text(json.dumps(vars(args), indent=1, default=str), encoding="utf-8")
    say(f"data    {len(pages)} pages, {sum(len(p) for p in pages.values()) / 1e6:.2f}M shapes "
        f"(features {time.time() - t0:.0f}s, cache {cache})")
    from .engine.side_worker import free_ram_gb

    free, held = free_ram_gb(), sum(page_bytes(p) for p in pages.values()) / 2**30
    if free is not None:
        say(f"RAM     the pages hold {held:.1f} GB, {free:.1f} GB still free")
    say(f"save    {out_root}/fold<k>/ (best.pt, last.pt, results.csv/png, result.json), summary.json")
    fold_ids = sorted({f for _, f, _ in entries if f >= 0})  # fold -1 = train only (pseudo-labelled pages, E24)
    run = fold_ids if str(args.fold) == "all" else [int(f) for f in str(args.fold).split(",")]
    pdf_by_stem = None
    if gt_only or getattr(args, "pdf_balance", False):
        recs = manifest.get("records") or manifest.get("pages") or []
        pdf_by_stem = {
            r["stem"]: str(r.get("project") or r.get("document_sha256") or r.get("sha256") or r["stem"])
            for r in recs
            if r.get("stem") and r.get("status", "ok") == "ok"
        }
        # Fill any loaded page stem missing from manifest records with its own stem so lookup never fails
        for s in pages:
            pdf_by_stem.setdefault(s, s)
    trainer = Trainer(args, log, say, pdf_by_stem=pdf_by_stem)
    results = {}
    if child is None and getattr(args, "parallel", 1) > 1 and len(run) > 1:
        _run_parallel(args, run, out_root, say)
        for f in run:
            rj = out_root / f"fold{f}" / "result.json"
            if rj.exists():
                results[f] = json.loads(rj.read_text(encoding="utf-8"))
        run = []
    for f in run:
        fo = out_root / f"fold{f}"
        if args.resume and (fo / "result.json").exists():
            previous = json.loads((fo / "result.json").read_text(encoding="utf-8"))
            os37_run = args.stroke_context and not args.group_head and not args.facing_edges
            if (args.model != "openstroke35" and not args.continuation and not os37_run and not args.hard_pairs) or previous.get("epochs_trained", 0) >= args.epochs:
                results[f] = previous
                say(f"fold {f + 1}: done earlier, skipped")
                if _bool(getattr(args, "scores", False)) and not (fo / "all_scores.npz").exists():
                    score_fold(args, fo, data, cache, say)
                continue
        val = [pages[s] for s, ff, _ in entries if ff == f]
        train = [pages[s] for s, ff, _ in entries if ff != f]
        try:
            init_ck = init_checkpoint(args.model, f, getattr(args, "weights", None))
        except (FileNotFoundError, ValueError):
            if not (args.resume and (fo / "last.pt").exists()):
                raise
            init_ck = None
        results[f] = trainer.run_fold(f, len(fold_ids), train, val, fo, init=init_ck)
        if _bool(getattr(args, "scores", False)):
            score_fold(args, fo, data, cache, say)
    if child is not None:
        say(f"fold {child + 1} done ({(time.time() - t0) / 3600:.2f} h)")
        logf.close()
        return 0
    summary = summarize(results, pages, out_root, say)
    sel = (getattr(args, "protocol", None) or {}).get("select") or []
    at = summary.get("at_fold_threshold", {}) if isinstance(summary, dict) else {}
    if sel and all(g in at for g in sel):   # F213: the number best.pt was chosen on
        say(f"SUMMARY select (mean of {', '.join(sel)}): F2 {np.mean([at[g]['f2'] for g in sel]):.3f} "
            f"R {np.mean([at[g]['recall'] for g in sel]):.3f} P {np.mean([at[g]['precision'] for g in sel]):.3f}")
    for f, result in results.items():
        live = result.get("objects", {}).get("live_regions")
        if live is not None:
            say(f"OpenStroke35 best epoch {result['best_epoch']} | OBJECTS live regions GT: "
                f"F2 {live['f2']:.3f} P {live['precision']:.3f} R {live['recall']:.3f}")
            summary.setdefault("live_regions", {})[str(f)] = live
    summary["fold_status"] = folds.get("status")
    compare_strokes = (
        args.gt_only and args.no_layers and 0 in results and args.model not in DEFAULTS and args.model not in PRESETS
        and not any((args.pretrain, args.obj_head, args.edge_head, args.piece_head, args.region_head, args.layer_head, args.group_head))
        and "val_at_threshold" in results[0]
    )
    summary_path = out_root / "summary.json"
    if compare_strokes:
        summary["stroke_evaluation"] = {"status": "pending"}
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    say(f"\nResults saved to {out_root} ({(time.time() - t0) / 3600:.2f} h)")
    if compare_strokes:
        summary["stroke_evaluation"] = _evaluate_stroke_run(args, data, folds_path, cache, out_root, say, results[0])
        staged = summary_path.with_suffix(".json.tmp")
        staged.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        staged.replace(summary_path)
    for f, result in results.items():   # last lines of the log: deploy speed, torch.compile off vs on (GPU runs)
        for line in (result.get("deploy_speed") or {}).get("log") or []:
            say(line.replace("Deploy speed", f"Deploy speed fold {f + 1}", 1) if len(results) > 1 else line)
    logf.close()
    return 0
