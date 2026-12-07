"""OpenStroke54: OpenStroke53 trained against background spread on unseen drawings (F291).

Research card: ``docs/OPENSTROKE54_POLY.md`` (hypothesis ``H189``).

E166-E168 pick parking stripes and air-grille slats on unseen drawings, and far more at the low thresholds the post-processed object
F2 prefers (F290: E167 @0.50 picks 3.7k pt of parking stripes and 3.7k pt of 0875 grille slats; @0.95 280 / 190 pt). Runs of
background lines touch each other and are drawn in a row, so the rescue blocks (which OpenStroke53 gives contact and draw-order links)
can carry a high score from one line to the next. Two training-side changes, no new parameters:

  - ``aff_bg_pairs``: the affinity loss also sees background-background links where the stage-1 score of either end is >= 0.5, with
    target 0 (OpenStroke51-53 supervised only links touching a pipe stroke, so links inside a background run were never taught);
  - ``neg_parking`` (augmentation): 1-3 synthetic parking-stall rows per window in a duct's own pen, with their contact / draw-order
    links (``data.inject_parking_rows``).

Same network as OpenStroke53 (a v53 checkpoint loads verbatim; from E155 Step 0 = E155).
"""
from __future__ import annotations

from .openstroke53 import OPENSTROKE53_ARCH, OpenStroke53

#: Architecture switches defining OpenStroke54 in ``openstroke.models.ARCHS``.
OPENSTROKE54_ARCH = {**OPENSTROKE53_ARCH, "aff_bg_pairs": True}


class OpenStroke54(OpenStroke53):
    """OpenStroke53 + background-background affinity supervision (the trainer reads ``aff_bg_pairs``)."""

    def __init__(self, n_features: int, *args, aff_bg_pairs: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.aff_bg_pairs = bool(aff_bg_pairs)
        self.config.update(arch="openstroke54-poly", aff_bg_pairs=self.aff_bg_pairs)
