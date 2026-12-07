"""OpenStroke53: OpenStroke52 whose rescue blocks read every vector relation the page offers (F289).

Research card: ``docs/OPENSTROKE53_POLY.md`` (hypothesis ``H188``).

The shared link graph (g3: endpoint / dash gap / tee within 0.5 pt) is kept exactly for the trunk (GraphAttention, EdgeGatedDiffusion,
topology features, edge head), so Step 0 equals E155 and the trunk sees what E155 learned on. Only the OpenStroke51/52 rescue blocks
(two-end endpoint block, affinity net, belief refiner) read two extra link kinds, built from the vector data alone (no labels, no PDF
layers), at data time (``graph.contact_links``, cached as ``*.graph.g5c1.npz``):

  - **contact** (kind bit 16): an endpoint within 2.5 pt of another shape's endpoint or segment body. CAD joints are often drawn
    0.5-2.5 pt off; g3 misses them.
  - **draw order** (kind bit 32): each shape and the 2 shapes drawn right after it (``seqno``). CAD draws an object's lines in a run.

F289 probe (Val13, E166 at 0.95): of the missed sides of partial GT objects, 63 % have a g3 link to a picked side of their object,
72 % a contact link, 34 % a draw-order link, 81 % any of them. Cost: +7.3 rescue links per shape (g3 4.6).

The affinity net learns which kinds carry continuity (its kind embedding grows to all 64 bit combinations); the endpoint slots of
OpenStroke52 put contact links into the two-end channel; draw-order-only links reach the refiner's low-prior channel.
"""
from __future__ import annotations

import torch.nn as nn

from .openstroke2 import flat_links
from .openstroke51 import directed_junction_geometry_v51
from .openstroke52 import OPENSTROKE52_ARCH, OpenStroke52, directed_junction_geometry_v52

#: Architecture switches defining OpenStroke53 in ``openstroke.models.ARCHS``.
OPENSTROKE53_ARCH = {**OPENSTROKE52_ARCH, "contact_links": True}

#: kind bits 1 / 2 / 4 / 8 (shared graph) + 16 contact + 32 draw order
RESCUE_KINDS = 64


class OpenStroke53(OpenStroke52):
    """OpenStroke52 + contact (2.5 pt) and draw-order links for the rescue blocks only."""

    def __init__(self, n_features: int, *args, contact_links: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.contact_links = bool(contact_links)
        if self.contact_links and self.l1_aff is not None:
            self.l1_aff.kind_emb = nn.Embedding(RESCUE_KINDS, self.l1_aff.kind_emb.embedding_dim)
            nn.init.normal_(self.l1_aff.kind_emb.weight, std=0.02)
        self.config.update(arch="openstroke53-poly", contact_links=self.contact_links)

    def _junction_geometry(self, b: dict, links):
        """The trunk needs only geo6 / geo_ext / geo_dir / geo_l1 (identical in v51 and v52): skip the end slots, the rescue blocks
        get their own geometry on every link (F289 speed)."""
        if not self.contact_links:
            return super()._junction_geometry(b, links)
        return directed_junction_geometry_v51(b, links[0], links[1], links[2], b["x"], style=self.edge_style)

    def _rescue_inputs(self, b: dict, links, link_geo, link_ext, geo_l1, ep_meta):
        if not self.contact_links:
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        full = flat_links(b, full=True)
        if full is None or (links is not None and len(full[0]) == len(links[0])):
            return super()._rescue_inputs(b, links, link_geo, link_ext, geo_l1, ep_meta)
        g6, ext, _, gl1, meta = directed_junction_geometry_v52(b, full[0], full[1], full[2], b["x"], style=self.edge_style)
        if not self.edge_geo_v2:
            ext = None
        return full, g6, ext, gl1, meta
