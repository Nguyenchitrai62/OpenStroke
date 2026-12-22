"""Model registry: ``model=openstroke1 | openstroke2 | openstroke3`` (same batch dict in, one logit per token out).
openstroke3 = the openstroke2 network with 2 RelationBlocks (docs/OPENSTROKE3.md)."""

from __future__ import annotations

import re

import torch.nn as nn

#: Research versions (docs/OPENSTROKE<N>.md), as OpenOBB names its networks: each is the OpenStroke2 backbone with fixed switches. The name is
#: what a checkpoint's ``config["arch"]`` says, so any version can be rebuilt, compared or rolled back to. Checkpoints saved before these names
#: (arch "openstroke2") are recognised by their switches (train.describe_arch).
ARCHS = {
    "openstroke28": dict(image_branch=True, img_lum=True, img_fpn=True, no_layers=True),                # E114: strokes, no layers, image branch + FPN
    "openstroke29": dict(image_branch=True, img_lum=True, img_fpn=True, no_layers=True, obj_head=True),  # E116 / E117: + per-stroke class head
    "openstroke30": dict(image_branch=True, img_lum=True, img_fpn=True, no_layers=True, rel_attn=2, edge_head=True),   # E120: + link-graph attention, link head
    "openstroke31": dict(image_branch=True, img_lum=True, img_fpn=True, no_layers=True, rel_attn=2, edge_head=True, edge_pairs=True),   # E122: link loss on balanced true-true pairs
    "openstroke34": dict(image_branch=True, img_lum=True, img_fpn=True, no_layers=True, rel_attn=2, edge_head=True, edge_pairs=True,
                         piece_head=True),   # E127: + object head on pieces of strokes with confidence passed along touching pieces
}
ARCHS["openstroke35"] = {**ARCHS["openstroke34"], "region_head": True}
ARCHS["openstroke36"] = {**ARCHS["openstroke28"], "continuation": True}
ARCHS["openstroke37"] = {**ARCHS["openstroke28"], "stroke_context": True}
ARCHS["openstroke41"] = {**ARCHS["openstroke31"], "group_head": True}
ARCHS["openstroke42"] = {**ARCHS["openstroke41"], "stroke_context": True, "facing_edges": True}
ARCHS["openstroke43"] = {**ARCHS["openstroke41"], "stroke_context": True}
ARCHS["openstroke44"] = {**ARCHS["openstroke41"], "img_cad": True, "img_max_px": 2048, "graph_topo": True, "rel_attn": 4}
ARCHS["openstroke45"] = {**ARCHS["openstroke41"], "img_cad": True, "img_max_px": 2048, "graph_topo_v2": True, "rel_attn": 4}
ARCHS["openstroke46"] = dict(image_branch=True, img_lum=True, img_fpn=True, img_cad_v2=True, img_max_px=2048,
                             no_layers=True, rel_attn=4, edge_style=True, graph_topo_uni=True)
ARCHS["openstroke47"] = dict(image_branch=True, img_lum=True, img_fpn=True, img_cad_v2=True, img_max_px=2048,
                             no_layers=True, rel_attn=4, edge_style=True, graph_topo_fire=True, stroke_classes=3)
from .openstroke48 import OPENSTROKE48_ARCH, OS48_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke49 import OPENSTROKE49_ARCH, OS49_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke51 import OPENSTROKE51_ARCH, OS51_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke52 import OPENSTROKE52_ARCH  # noqa: E402
from .openstroke53 import OPENSTROKE53_ARCH  # noqa: E402
from .openstroke54 import OPENSTROKE54_ARCH  # noqa: E402
from .openstroke55 import OPENSTROKE55_ARCH  # noqa: E402
from .openstroke56 import OPENSTROKE56_ARCH  # noqa: E402
from .openstroke57 import OPENSTROKE57_ARCH, OS57_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke58 import OPENSTROKE58_ARCH, OS58_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke59_poly import OPENSTROKE59_POLY_ARCH, OS59_POLY_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke60_poly import OPENSTROKE60_POLY_ARCH, OS60_POLY_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke58_line import OPENSTROKE58_LINE_ARCH, OS58_LINE_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke59_line import OPENSTROKE59_LINE_ARCH, OS59_LINE_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke60_line import OPENSTROKE60_LINE_ARCH, OS60_LINE_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke61_obj import OPENSTROKE61_LINE_ARCH, OPENSTROKE61_POLY_ARCH, OS61_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke62_obj import OPENSTROKE62_LINE_ARCH, OPENSTROKE62_POLY_ARCH, OS62_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke63_obj import OPENSTROKE63_LINE_ARCH, OPENSTROKE63_POLY_ARCH, OS63_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke64_obj import OPENSTROKE64_LINE_ARCH, OS64_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke65_obj import OPENSTROKE65_LINE_ARCH, OS65_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke66_obj import OPENSTROKE66_POLY_ARCH, OS66_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke67_obj import OPENSTROKE67_POLY_ARCH, OS67_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke68_poly import OPENSTROKE68_POLY_ARCH, OS68_OPTIONAL_PREFIXES  # noqa: E402
from .openstroke69_poly import OPENSTROKE69_POLY_ARCH, OS69_OPTIONAL_PREFIXES  # noqa: E402

ARCHS["openstroke48"] = dict(OPENSTROKE48_ARCH)
ARCHS["openstroke49"] = dict(OPENSTROKE49_ARCH)
ARCHS["openstroke51-poly"] = dict(OPENSTROKE51_ARCH)
ARCHS["openstroke52-poly"] = dict(OPENSTROKE52_ARCH)
ARCHS["openstroke53-poly"] = dict(OPENSTROKE53_ARCH)
ARCHS["openstroke54-poly"] = dict(OPENSTROKE54_ARCH)
ARCHS["openstroke55-poly"] = dict(OPENSTROKE55_ARCH)
ARCHS["openstroke56-poly"] = dict(OPENSTROKE56_ARCH)
ARCHS["openstroke57-poly"] = dict(OPENSTROKE57_ARCH)
ARCHS["openstroke58-poly"] = dict(OPENSTROKE58_ARCH)
ARCHS["openstroke59-poly"] = dict(OPENSTROKE59_POLY_ARCH)
ARCHS["openstroke60-poly"] = dict(OPENSTROKE60_POLY_ARCH)
ARCHS["openstroke58-line"] = dict(OPENSTROKE58_LINE_ARCH)
ARCHS["openstroke59-line"] = dict(OPENSTROKE59_LINE_ARCH)
ARCHS["openstroke60-line"] = dict(OPENSTROKE60_LINE_ARCH)
ARCHS["openstroke61-poly"] = dict(OPENSTROKE61_POLY_ARCH)
ARCHS["openstroke61-line"] = dict(OPENSTROKE61_LINE_ARCH)
ARCHS["openstroke62-poly"] = dict(OPENSTROKE62_POLY_ARCH)
ARCHS["openstroke62-line"] = dict(OPENSTROKE62_LINE_ARCH)
ARCHS["openstroke63-poly"] = dict(OPENSTROKE63_POLY_ARCH)
ARCHS["openstroke63-line"] = dict(OPENSTROKE63_LINE_ARCH)
ARCHS["openstroke64-line"] = dict(OPENSTROKE64_LINE_ARCH)
ARCHS["openstroke65-line"] = dict(OPENSTROKE65_LINE_ARCH)
ARCHS["openstroke66-poly"] = dict(OPENSTROKE66_POLY_ARCH)
ARCHS["openstroke67-poly"] = dict(OPENSTROKE67_POLY_ARCH)
ARCHS["openstroke68-poly"] = dict(OPENSTROKE68_POLY_ARCH)
ARCHS["openstroke69-poly"] = dict(OPENSTROKE69_POLY_ARCH)
#: Task-variant aliases (2D polygon/block `-poly` vs 1D pipe/wire `-line`) + backward-compatible legacy v51-v58 names.
ARCH_ALIASES = {
    **{f"openstroke{n}": f"openstroke{n}-poly" for n in range(51, 59)},
    "openstroke-poly": "openstroke60-poly",
    "openstroke-line": "openstroke60-line",
}
MODELS = ("openstroke1", "openstroke2", "openstroke3", "openstroke4", *ARCHS)


def canonical_arch(name) -> str:
    """A checkpoint's arch name -> this code's name: the research and the product (renamed) copies of the package save their own prefix,
    and a checkpoint of either loads in both. ``None`` (first trainer) -> openstroke1."""
    s = re.sub(r"^(?:open|hicas)stroke", "openstroke", str(name or "openstroke1"))
    return ARCH_ALIASES.get(s, s)


def base_arch(name) -> str:
    """The network class a name builds: a research version (ARCHS) is the openstroke2 backbone with its switches."""
    name = canonical_arch(name)
    return "openstroke2" if name in ARCHS else name
#: OpenStroke4 (docs/OPENSTROKE4.md): LitePT-style split. Level 0 (shapes) mixes along the link graph, level 1 (2 pt
#: cells) only by the serial conv, attention only at levels 2-4 where tokens are few.
OPENSTROKE4_MIXERS = ("graph", "conv", "attn", "attn", "attn")


def openstroke4_mixers(n_levels: int) -> tuple:
    """Graph at level 0, serial conv at level 1 when there are >= 4 levels, attention above (5 levels: the default)."""
    m = ["graph"] + (["conv"] if n_levels >= 4 else [])
    return tuple(m + ["attn"] * (n_levels - len(m)))


class OpenStroke1Batch(nn.Module):
    """v1 (kNN attention, docs/OPENSTROKE1.md) behind the batch-dict interface of the engine."""

    def __init__(self, n_features: int, dim: int = 128, depth: int = 4, heads: int = 4, k: int = 16,
                 layer_pool: bool = True, **_):
        super().__init__()
        from ..model import OpenStroke1

        self.net = OpenStroke1(n_features, dim=dim, depth=depth, heads=heads, k=k, layer_pool=layer_pool)
        self.config = {"arch": "openstroke1", **self.net.config}

    def set_normalization(self, mean, std):
        self.net.set_normalization(mean, std)

    def forward(self, b):
        return self.net(b["x"], b["xy0"], b["layer"], b["mask0"])


def build(name: str, n_features: int, **cfg) -> nn.Module:
    name = canonical_arch(name)
    if name == "openstroke1":
        keep = {k: cfg[k] for k in ("dim", "depth", "heads", "k", "layer_pool") if k in cfg}
        return OpenStroke1Batch(n_features, **keep)
    if name in ("openstroke2", "openstroke3", "openstroke4") or name in ARCHS:
        from .openstroke2 import OpenStroke2

        if name in ARCHS:   # a research version: its switches, unless the config says otherwise (a head added on top)
            cfg = {**ARCHS[name], **{k: v for k, v in cfg.items() if v is not None}}

        if name == "openstroke3" and not cfg.get("relations"):
            cfg = {**cfg, "relations": 2}
        if name == "openstroke4" and not cfg.get("mixers"):
            cfg = {**cfg, "mixers": openstroke4_mixers(len(cfg.get("dims") or (64, 96, 128, 192, 256)))}

        keep = {k: cfg[k] for k in ("n_points", "dims", "enc_depths", "dec_depths", "head_dim", "patch", "drop_path",
                                    "layer_pool", "shuffle_orders", "mode_input", "layer_names", "group_context", "relations", "mixers",
                                    "feature_drop", "pretrain", "layer_head", "layer_head_names", "image_branch", "img_pretrained", "img_lum",
                                    "pool_by", "img_ppt", "img_max_px", "img_fpn", "img_aux", "img_backbone", "img_weights", "obj_head", "rel_attn", "edge_head", "edge_pairs", "piece_head", "region_head", "continuation", "stroke_context", "group_head", "facing_edges", "img_cad", "img_cad_v2", "graph_topo", "graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni", "edge_style", "stroke_classes", "class_names") if k in cfg}
        _OS48_FLAGS = ("path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse")
        _OS49_FLAGS = ("poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate")
        _OS51_FLAGS = ("exact_ep_v51", "l1_ep_gat", "l1_belief_v51")
        _OS57_FLAGS = ("grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57")
        _OS58_FLAGS = ("bal_grad_v58", "split_chan_v58", "tpl_belief_v58")
        _OS59_POLY_FLAGS = ("poly_v59",)
        _OS60_POLY_FLAGS = ("poly_v60",)
        _OS58_LINE_FLAGS = ("line_refiner_v58", "hier_line_loss")
        _OS59_LINE_FLAGS = ("line_v59",)
        _OS60_LINE_FLAGS = ("line_v60",)
        _OS61_FLAGS = ("obj_v61",)
        _OS62_FLAGS = ("obj_v62",)
        _OS63_FLAGS = ("obj_v63",)
        _OS64_FLAGS = ("obj_v64",)
        _OS65_FLAGS = ("obj_v65",)
        _OS66_FLAGS = ("obj_v66",)
        _OS67_FLAGS = ("obj_v67",)
        _OS68_FLAGS = ("poly_v68",)
        _OS69_FLAGS = ("poly_v69",)
        if name == "openstroke69-poly" or any(cfg.get(k) for k in _OS69_FLAGS):
            from .openstroke69_poly import OpenStroke69Poly

            os69_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS66_FLAGS, *_OS69_FLAGS,
                              "corridor_v66", "drop_cad_packing", "dedup_coincident", "reg_drop_p",
                              "facing_links", "obj_classes", "obj_class_names",
                              "poly_dim", "poly_depth_2a", "poly_depth_2b", "poly_heads", "poly_geo_skip", "nested_objects",
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke69Poly(n_features, **os69_poly_keep)
            m.config = {"arch": "openstroke69-poly", **m.config}
            return m
        if name == "openstroke68-poly" or any(cfg.get(k) for k in _OS68_FLAGS):
            from .openstroke68_poly import OpenStroke68Poly

            os68_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS67_FLAGS, *_OS68_FLAGS,
                              "corridor_v66", "drop_cad_packing", "dedup_coincident", "reg_drop_p",
                              "facing_links", "obj_classes", "obj_class_names",
                              "poly_dim", "poly_depth", "poly_heads",
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke68Poly(n_features, **os68_poly_keep)
            m.config = {"arch": "openstroke68-poly", **m.config}
            return m
        if name == "openstroke67-poly" or any(cfg.get(k) for k in _OS67_FLAGS):
            from .openstroke67_obj import OpenStroke67Poly

            os67_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS67_FLAGS,
                              "corridor_v66", "drop_cad_packing", "dedup_coincident", "reg_drop_p",
                              "facing_links", "obj_classes", "obj_class_names",
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke67Poly(n_features, **os67_poly_keep)
            m.config = {"arch": "openstroke67-poly", **m.config}
            return m
        if name == "openstroke66-poly" or any(cfg.get(k) for k in _OS66_FLAGS):
            from .openstroke66_obj import OpenStroke66Poly

            os66_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS66_FLAGS,
                              "corridor_v66", "drop_cad_packing", "dedup_coincident", "reg_drop_p",
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke66Poly(n_features, **os66_poly_keep)
            m.config = {"arch": "openstroke66-poly", **m.config}
            return m
        if name == "openstroke65-line" or any(cfg.get(k) for k in _OS65_FLAGS):
            from .openstroke65_obj import OpenStroke65Line

            os65_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS, *_OS65_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke65Line(n_features, **os65_line_keep)
            m.config = {"arch": "openstroke65-line", **m.config}
            return m
        if name == "openstroke64-line" or any(cfg.get(k) for k in _OS64_FLAGS):
            from .openstroke64_obj import OpenStroke64Line

            os64_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS, *_OS64_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke64Line(n_features, **os64_line_keep)
            m.config = {"arch": "openstroke64-line", **m.config}
            return m
        if name == "openstroke63-line" or (
            any(cfg.get(k) for k in _OS63_FLAGS) and any(cfg.get(k) for k in (*_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS))
        ):
            from .openstroke63_obj import OpenStroke63Line

            os63_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS, *_OS63_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke63Line(n_features, **os63_line_keep)
            m.config = {"arch": "openstroke63-line", **m.config}
            return m
        if name == "openstroke63-poly" or any(cfg.get(k) for k in _OS63_FLAGS):
            from .openstroke63_obj import OpenStroke63Poly

            os63_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS63_FLAGS,
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke63Poly(n_features, **os63_poly_keep)
            m.config = {"arch": "openstroke63-poly", **m.config}
            return m
        if name == "openstroke62-line" or (
            any(cfg.get(k) for k in _OS62_FLAGS) and any(cfg.get(k) for k in (*_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS))
        ):
            from .openstroke62_obj import OpenStroke62Line

            os62_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS, *_OS62_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke62Line(n_features, **os62_line_keep)
            m.config = {"arch": "openstroke62-line", **m.config}
            return m
        if name == "openstroke62-poly" or any(cfg.get(k) for k in _OS62_FLAGS):
            from .openstroke62_obj import OpenStroke62Poly

            os62_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS62_FLAGS,
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke62Poly(n_features, **os62_poly_keep)
            m.config = {"arch": "openstroke62-poly", **m.config}
            return m
        if name == "openstroke61-line" or (
            any(cfg.get(k) for k in _OS61_FLAGS) and any(cfg.get(k) for k in (*_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS))
        ):
            from .openstroke61_obj import OpenStroke61Line

            os61_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS, *_OS61_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke61Line(n_features, **os61_line_keep)
            m.config = {"arch": "openstroke61-line", **m.config}
            return m
        if name == "openstroke61-poly" or any(cfg.get(k) for k in _OS61_FLAGS):
            from .openstroke61_obj import OpenStroke61Poly

            os61_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, *_OS61_FLAGS,
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke61Poly(n_features, **os61_poly_keep)
            m.config = {"arch": "openstroke61-poly", **m.config}
            return m
        if name == "openstroke60-line" or any(cfg.get(k) for k in _OS60_LINE_FLAGS):
            from .openstroke60_line import OpenStroke60Line

            os60_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, *_OS60_LINE_FLAGS,
                              "page_gate_drop_p", "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke60Line(n_features, **os60_line_keep)
            m.config = {"arch": "openstroke60-line", **m.config}
            return m
        if name == "openstroke59-line" or any(cfg.get(k) for k in _OS59_LINE_FLAGS):
            from .openstroke59_line import OpenStroke59Line

            os59_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, *_OS59_LINE_FLAGS, "page_gate_drop_p",
                              "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke59Line(n_features, **os59_line_keep)
            m.config = {"arch": "openstroke59-line", **m.config}
            return m
        if name == "openstroke58-line" or any(cfg.get(k) for k in _OS58_LINE_FLAGS):
            from .openstroke58_line import OpenStroke58Line

            os58_line_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS49_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS58_LINE_FLAGS, "tpl_drop_p", "edge_dim", "diff_steps",
                              "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke58Line(n_features, **os58_line_keep)
            m.config = {"arch": "openstroke58-line", **m.config}
            return m
        if name == "openstroke60-poly" or any(cfg.get(k) for k in _OS60_POLY_FLAGS):
            from .openstroke60_poly import OpenStroke60Poly

            os60_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, *_OS60_POLY_FLAGS, "tpl_drop_p", "edge_dim", "diff_steps",
                              "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke60Poly(n_features, **os60_poly_keep)
            m.config = {"arch": "openstroke60-poly", **m.config}
            return m
        if name == "openstroke59-poly" or any(cfg.get(k) for k in _OS59_POLY_FLAGS):
            from .openstroke59_poly import OpenStroke59Poly

            os59_poly_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, *_OS59_POLY_FLAGS, "tpl_drop_p", "edge_dim", "diff_steps",
                              "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke59Poly(n_features, **os59_poly_keep)
            m.config = {"arch": "openstroke59-poly", **m.config}
            return m
        if name == "openstroke58-poly" or any(cfg.get(k) for k in _OS58_FLAGS):
            from .openstroke58 import OpenStroke58

            os58_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, *_OS58_FLAGS, "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke58(n_features, **os58_keep)
            m.config = {"arch": "openstroke58-poly" if name == "openstroke58-poly" else name, **m.config}
            return m
        if name == "openstroke57-poly" or any(cfg.get(k) for k in _OS57_FLAGS):
            from .openstroke57 import OpenStroke57

            os57_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              *_OS57_FLAGS, "tpl_drop_p", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke57(n_features, **os57_keep)
            m.config = {"arch": "openstroke57-poly" if name == "openstroke57-poly" else name, **m.config}
            return m
        if name == "openstroke56-poly" or cfg.get("obj_complete"):
            from .openstroke56 import OpenStroke56

            os56_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "obj_complete",
                              "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke56(n_features, **os56_keep)
            m.config = {"arch": "openstroke56-poly" if name == "openstroke56-poly" else name, **m.config}
            return m
        if name == "openstroke55-poly" or cfg.get("draw_order"):
            from .openstroke55 import OpenStroke55

            os55_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "draw_patch",
                              "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke55(n_features, **os55_keep)
            m.config = {"arch": "openstroke55-poly" if name == "openstroke55-poly" else name, **m.config}
            return m
        if name == "openstroke54-poly" or cfg.get("aff_bg_pairs"):
            from .openstroke54 import OpenStroke54

            os54_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "aff_bg_pairs", "edge_dim", "diff_steps",
                              "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke54(n_features, **os54_keep)
            m.config = {"arch": "openstroke54-poly" if name == "openstroke54-poly" else name, **m.config}
            return m
        if name == "openstroke53-poly" or cfg.get("contact_links"):
            from .openstroke53 import OpenStroke53

            os53_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "contact_links", "edge_dim", "diff_steps", "style_drop_p",
                              "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke53(n_features, **os53_keep)
            m.config = {"arch": "openstroke53-poly" if name == "openstroke53-poly" else name, **m.config}
            return m
        if name == "openstroke52-poly" or cfg.get("contact_v52"):
            from .openstroke52 import OpenStroke52

            os52_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "contact_v52", "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p",
                              "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke52(n_features, **os52_keep)
            m.config = {"arch": "openstroke52-poly" if name == "openstroke52-poly" else name, **m.config}
            return m
        if name == "openstroke51-poly" or any(cfg.get(k) for k in _OS51_FLAGS):
            from .openstroke51 import OpenStroke51

            os51_keep = {
                **keep,
                **{
                    k: cfg[k]
                    for k in (*_OS48_FLAGS, *_OS51_FLAGS, "edge_dim", "diff_steps", "style_drop_p", "belief_mask_p", "belief_steps")
                    if k in cfg
                },
            }
            m = OpenStroke51(n_features, **os51_keep)
            m.config = {"arch": "openstroke51-poly" if name == "openstroke51-poly" else name, **m.config}
            return m
        if name == "openstroke49" or any(cfg.get(k) for k in _OS49_FLAGS):
            from .openstroke49 import OpenStroke49

            os49_keep = {
                **keep,
                **{k: cfg[k] for k in (*_OS48_FLAGS, *_OS49_FLAGS, "edge_dim", "diff_steps", "style_drop_p") if k in cfg},
            }
            m = OpenStroke49(n_features, **os49_keep)
            m.config = {"arch": "openstroke49" if name == "openstroke49" else name, **m.config}
            return m
        if name == "openstroke48" or any(cfg.get(k) for k in _OS48_FLAGS):
            from .openstroke48 import OpenStroke48

            os48_keep = {**keep, **{k: cfg[k] for k in (*_OS48_FLAGS, "edge_dim", "diff_steps", "style_drop_p") if k in cfg}}
            m = OpenStroke48(n_features, **os48_keep)
            m.config = {"arch": "openstroke48" if name == "openstroke48" else name, **m.config}
            return m
        m = OpenStroke2(n_features, **keep)
        m.config = {"arch": name, **m.config}
        return m
    raise ValueError(f"model={name!r}: expected one of {MODELS}")


def from_config(config: dict, weights_follow: bool = False) -> nn.Module:
    """``weights_follow``: a full state dict is loaded right after, so pretrained sub-networks (E28 image branch) need not be
    downloaded."""
    cfg = dict(config)
    if weights_follow and cfg.get("image_branch"):
        cfg["img_pretrained"] = False
    name = cfg.pop("arch", "openstroke1")  # checkpoints of the first trainer (v1) had no "arch"
    n = cfg.pop("n_features")
    cfg.pop("no_layers", None)  # OpenStroke28: how pages are read, not a network option
    return build(name, n, **cfg)


#: Optional task-specific heads that may be added or dropped during cross-system / dynamic-class transfer learning
_OPTIONAL_HEAD_PREFIXES = ("layer_mlp.", "lh_name", "img.", "mode_embed.", "obj_mlp.", "gat.", "edge_mlp.",
                           "piece.", "continuation.", "group_head.", "topo_mlp.", "head.3.", "mask_token", "recon.",
                           *OS49_OPTIONAL_PREFIXES, *OS51_OPTIONAL_PREFIXES, "draw_ctx.", *OS57_OPTIONAL_PREFIXES,
                           *OS58_OPTIONAL_PREFIXES, *OS59_POLY_OPTIONAL_PREFIXES, *OS60_POLY_OPTIONAL_PREFIXES, *OS58_LINE_OPTIONAL_PREFIXES, *OS59_LINE_OPTIONAL_PREFIXES, *OS60_LINE_OPTIONAL_PREFIXES, *OS61_OPTIONAL_PREFIXES, *OS62_OPTIONAL_PREFIXES, *OS63_OPTIONAL_PREFIXES, *OS64_OPTIONAL_PREFIXES, *OS65_OPTIONAL_PREFIXES, *OS66_OPTIONAL_PREFIXES, *OS67_OPTIONAL_PREFIXES, *OS68_OPTIONAL_PREFIXES, *OS69_OPTIONAL_PREFIXES)
_DROPPABLE_SRC_PREFIXES = ("layer_mlp.", "lh_name", "mode_embed.", "obj_mlp.", "edge_mlp.",
                           "piece.", "continuation.", "group_head.", "mask_token", "recon.",
                           "img.cad_stem.", "topo_mlp.", *OS49_OPTIONAL_PREFIXES, *OS51_OPTIONAL_PREFIXES, "draw_ctx.",
                           *OS57_OPTIONAL_PREFIXES, *OS58_OPTIONAL_PREFIXES, *OS59_POLY_OPTIONAL_PREFIXES, *OS60_POLY_OPTIONAL_PREFIXES, *OS58_LINE_OPTIONAL_PREFIXES, *OS59_LINE_OPTIONAL_PREFIXES, *OS60_LINE_OPTIONAL_PREFIXES, *OS61_OPTIONAL_PREFIXES, *OS62_OPTIONAL_PREFIXES, *OS63_OPTIONAL_PREFIXES, *OS64_OPTIONAL_PREFIXES, *OS65_OPTIONAL_PREFIXES, *OS66_OPTIONAL_PREFIXES, *OS67_OPTIONAL_PREFIXES, *OS68_OPTIONAL_PREFIXES, *OS69_OPTIONAL_PREFIXES)
_RESIZE_HEAD_PREFIXES = ("head.3.", "topo_mlp.", "img.cad_stem.", "style_ctx.", "comp_ctx.", "obj_refiner_v63.obj_cls_head.", "obj_refiner_v64.obj_cls_head.", "obj_refiner_v65.obj_cls_head.", "obj_refiner_v66.obj_cls_head.", "obj_refiner_v67.obj_cls_head_v67.", "poly_head_v68.node_enc.", "poly_head_v68.cls_head.", "poly_head_v68.ov_sym_mlp.", "poly_head_v68.ov_dir_mlp.", "poly_head_v69.cls_head_1.", "poly_head_v69.ov_sym_mlp.", "poly_head_v69.ov_dir_mlp.", "poly_head_v69.clean_in_proj.", "poly_head_v69.cls_delta_2b.")


def load_weights(model: nn.Module, state: dict, new_heads: bool = False) -> None:
    """Load a state dict, accepting v1 checkpoints of the first trainer (keys without the ``net.`` prefix).
    ``new_heads``: supports upgrading architecture branches (``topo_mlp``, ``img.cad_stem``, ``geo_b`` 4D->6D,
    ``kind`` 8->16), changing dynamic output head classes (``head.3.*``), and transferring the unified backbone
    across systems with different optional auxiliary heads (e.g. HVAC ``group_head``/``edge_mlp`` -> multi-class FIRE)."""

    if any("._orig_mod." in k or k.startswith("_orig_mod.") for k in state):
        state = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in state.items()}
    if isinstance(model, OpenStroke1Batch) and not any(k.startswith("net.") for k in state):
        model.net.load_state_dict(state)
        return
    own = model.state_dict()
    if "feat_keep" in own and "feat_keep" not in state:  # checkpoints from before feature_drop: every feature kept
        state = {**state, "feat_keep": own["feat_keep"]}
    if new_heads:
        # OpenStroke67-Poly (H205 / F363): seamlessly remap obj_refiner_v66/v63/v62.* -> obj_refiner_v67.*
        # on warm-start from E188 (openstroke66-poly), E183 (v63), or E180 (v62) checkpoints!
        has_own_v67 = any(k.startswith("obj_refiner_v67.") for k in own)
        has_src_v67 = any(k.startswith("obj_refiner_v67.") for k in state)
        if has_own_v67 and not has_src_v67:
            src_pref = None
            for cand_p in ("obj_refiner_v66.", "obj_refiner_v63.", "obj_refiner_v62."):
                if any(k.startswith(cand_p) for k in state):
                    src_pref = cand_p
                    break
            if src_pref is not None:
                remapped = {}
                for k, v in state.items():
                    if k.startswith(src_pref):
                        nk = "obj_refiner_v67." + k[len(src_pref):]
                        if nk in own and tuple(v.shape) == tuple(own[nk].shape):
                            remapped[nk] = v
                    else:
                        remapped[k] = v
                state = remapped
        # OpenStroke66-Poly (H204 / F361): seamlessly remap obj_refiner_v63.* or obj_refiner_v62.* -> obj_refiner_v66.*
        # on warm-start from E183 (openstroke63-poly) or E180 (openstroke62-poly) checkpoints!
        has_own_v66 = any(k.startswith("obj_refiner_v66.") for k in own)
        has_src_v66 = any(k.startswith("obj_refiner_v66.") for k in state)
        has_src_v63_66 = any(k.startswith("obj_refiner_v63.") for k in state)
        has_src_v62_66 = any(k.startswith("obj_refiner_v62.") for k in state)
        if has_own_v66 and not has_src_v66 and (has_src_v63_66 or has_src_v62_66):
            src_pref = "obj_refiner_v63." if has_src_v63_66 else "obj_refiner_v62."
            remapped = {}
            for k, v in state.items():
                if k.startswith(src_pref):
                    nk = "obj_refiner_v66." + k[len(src_pref):]
                    if nk in own and tuple(v.shape) == tuple(own[nk].shape):
                        remapped[nk] = v
                else:
                    remapped[k] = v
            state = remapped
        # OpenStroke65 (H203 / F359): seamlessly remap obj_refiner_v64.* (or v63.*) -> obj_refiner_v65.* on warm-start
        # (bit-exact Step-0 parity from E186d PLUMBING / E185 FIRE AND clean cross-discipline weight transfer!)
        has_own_v65 = any(k.startswith("obj_refiner_v65.") for k in own)
        has_src_v65 = any(k.startswith("obj_refiner_v65.") for k in state)
        has_src_v64 = any(k.startswith("obj_refiner_v64.") for k in state)
        has_src_v63 = any(k.startswith("obj_refiner_v63.") for k in state)
        if has_own_v65 and not has_src_v65 and (has_src_v64 or has_src_v63):
            src_pref = "obj_refiner_v64." if has_src_v64 else "obj_refiner_v63."
            remapped = {}
            for k, v in state.items():
                if k.startswith(src_pref):
                    nk = "obj_refiner_v65." + k[len(src_pref):]
                    if nk in own and tuple(v.shape) == tuple(own[nk].shape):
                        remapped[nk] = v
                else:
                    remapped[k] = v
            state = remapped
        # OpenStroke64 (H202 / F348): seamlessly remap obj_refiner_v63.* -> obj_refiner_v64.* on warm-start
        # (bit-exact Step-0 parity from E184 -> E185 FIRE AND clean shape-matched transfer into binary PLUMBING!)
        has_own_v64 = any(k.startswith("obj_refiner_v64.") for k in own)
        has_src_v63 = any(k.startswith("obj_refiner_v63.") for k in state)
        has_src_v64 = any(k.startswith("obj_refiner_v64.") for k in state)
        if has_own_v64 and has_src_v63 and not has_src_v64:
            remapped = {}
            for k, v in state.items():
                if k.startswith("obj_refiner_v63."):
                    nk = "obj_refiner_v64." + k[len("obj_refiner_v63."):]
                    if nk in own and tuple(v.shape) == tuple(own[nk].shape):
                        remapped[nk] = v
                else:
                    remapped[k] = v
            state = remapped
        # OpenStroke42 (F235): seamlessly expand 8-kind edge embeddings (g3) -> 16-kind (g3f1 with facing bit 8), zero-init rows 8..15
        # OpenStroke46 (H174): seamlessly expand 4D edge_geometry linear weights (geo_b, geo_v, edge_mlp.geo) -> 6D, zero-init cols 4..5
        # OpenStroke46 Unified: drop shape-mismatched dynamic head / topo_mlp / cad_stem keys and unused optional auxiliary heads
        cleaned = {}
        for k, v in state.items():
            if k not in own and k.startswith(_DROPPABLE_SRC_PREFIXES):
                continue
            if (k in own and k.endswith(("kind.weight", "kind_b.weight", "kind_v.weight"))
                    and v.ndim == 2 and own[k].ndim == 2
                    and v.shape[1] == own[k].shape[1] and v.shape[0] < own[k].shape[0]):
                padded = own[k].new_zeros(own[k].shape)
                padded[: v.shape[0]] = v.to(padded.dtype)
                cleaned[k] = padded
            elif (k in own and k.endswith(("geo_b.weight", "geo_v.weight", "edge_mlp.geo.weight"))
                    and v.ndim == 2 and own[k].ndim == 2
                    and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1]):
                padded = own[k].new_zeros(own[k].shape)
                padded[:, : v.shape[1]] = v.to(padded.dtype)
                cleaned[k] = padded
            elif k in own and k.startswith(_RESIZE_HEAD_PREFIXES) and tuple(v.shape) != tuple(own[k].shape):
                continue
            else:
                cleaned[k] = v
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        bad = [k for k in missing if not k.startswith(_OPTIONAL_HEAD_PREFIXES)]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")
        return
    model.load_state_dict(state)


def loss(name: str, logits, batch, pos_weight: float, alpha: float, lovasz: float, poly: float = 0.0,
         class_weights=None, label_smoothing: float = 0.0):
    from .openstroke2 import loss_v2

    return loss_v2(logits, batch, pos_weight=pos_weight, alpha=alpha, lovasz=lovasz, poly=poly,
                   class_weights=class_weights, label_smoothing=label_smoothing)
