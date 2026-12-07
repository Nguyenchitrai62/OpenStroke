"""OpenStroke56: OpenStroke54 trained to find every side of an object (F296).

Research card: ``docs/OPENSTROKE56_POLY.md`` (hypothesis ``H191``).

E166-E169 leave about one GT object in ten with a side missing (0.098-0.108 at 0.95, F287 / F290 / F295 / F296); four versions of
link-based rescue (v51-v54) did not move it. The missed sides are the short members of their object: on Val13 (E169 last, 0.50) the
members shorter than 0.35 x their object's longest member are found 0.690 of the time, the long ones 0.957 (F296). The length-weighted
stroke losses do not see this: those short members are 34 % of the true members of multi-member objects but 12.5 % of the true length,
and a stroke F2 by length barely moves when they are missed.

Training-side change, no new parameters (a v54 checkpoint loads verbatim; Step 0 = the start checkpoint):

  - ``obj_complete``: per GT object of >= 2 members in the window (``oinst``), a soft minimum of its members' logits
    (``-tau * logsumexp(-z / tau)``, tau 0.5) is pushed towards "pipe" (``softplus(-zmin)``), every object weighted the same. Applied to
    the stage-1 logit (the only path into the trunk: the refiner reads a detached belief, F293) and to the final logit.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .openstroke54 import OPENSTROKE54_ARCH, OpenStroke54

#: Architecture switches defining OpenStroke56 in ``openstroke.models.ARCHS``.
OPENSTROKE56_ARCH = {**OPENSTROKE54_ARCH, "obj_complete": True}

OBJ_COMPLETE_W = 0.25
OBJ_COMPLETE_TAU = 0.5


def object_completeness_loss(logit: torch.Tensor, b: dict, tau: float = OBJ_COMPLETE_TAU) -> torch.Tensor:
    """Mean over GT objects (>= 2 members in the window) of ``softplus(-softmin(member logits))``; 0 when there is none."""
    if logit is None or logit.dim() != 2 or "oinst" not in b:
        return logit.new_zeros(()) if logit is not None else torch.zeros(())
    inst = b["oinst"]
    m = (b["mask0"] > 0) & (b["label"] > 0) & (inst >= 0)
    if not bool(m.any()):
        return logit.new_zeros(()).float()
    B, N = inst.shape
    span = int(inst.max()) + 1
    key = (inst.clamp(min=0) + torch.arange(B, device=inst.device)[:, None] * span)[m]
    z = logit.float()[m]
    u = -z / tau
    K = B * span
    mx = torch.full((K,), float("-inf"), device=z.device).scatter_reduce(0, key, u, reduce="amax", include_self=True)
    s = torch.zeros(K, device=z.device).index_add_(0, key, torch.exp(u - mx[key]))
    cnt = torch.zeros(K, device=z.device).index_add_(0, key, torch.ones_like(z))
    ok = cnt >= 2
    if not bool(ok.any()):
        return logit.new_zeros(()).float()
    zmin = -tau * (mx[ok] + torch.log(s[ok]))
    return F.softplus(-zmin).mean()


class OpenStroke56(OpenStroke54):
    """OpenStroke54 + object-completeness loss (the trainer reads ``obj_complete``)."""

    def __init__(self, n_features: int, *args, obj_complete: bool = True, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.obj_complete = bool(obj_complete)
        self.config.update(arch="openstroke56-poly", obj_complete=self.obj_complete)
