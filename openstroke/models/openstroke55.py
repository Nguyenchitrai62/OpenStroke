"""OpenStroke55: OpenStroke54 + drawing-order context in the trunk (F293).

Research card: ``docs/OPENSTROKE55_POLY.md`` (hypothesis ``H190``).

CAD draws a pipe network one item after another: on Val13 81 % of the GT objects lie entirely inside one run of consecutively drawn
shapes of the same visual style (pen colour + width + fill + draw type), 0.944 of an object's length on average (F293). Up to v54 the
trunk sees the drawing order only as one number per shape (its rank on the page, ``seqno_rank``): attention windows follow space-filling
curves, and the draw-order links of v53/v54 reach only the rescue blocks.

One zero-init block between the U-Net decoder and the graph blocks (``DrawOrderContext``), computed on the GPU from what every batch
already carries (no new data, cache or graph):

  - **draw-order attention**: the level-0 tokens sorted by drawing order (``seqno_rank``; the training augmentation flips and rotates the
    rank cyclically, so only the relative order is usable), multi-head attention inside patches of ``draw_patch`` consecutive shapes,
    2-D RoPE on the shapes' positions;
  - **style-run pooling**: runs of consecutively drawn shapes with the same live visual style (``live_visual_style_ids``, post-restyle);
    mean + max of each run's token features, its size and length, sent back to the run's members (runs of >= 2 shapes).

Both output projections start at zero, so Step 0 equals the checkpoint it starts from (E155 / v54). Runs mix pipe and background
(17 % of the true length in runs < 90 % pure on Val13, 41 % on train GT): the run summary is context for a learned gate, not a vote.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import LEVEL_CELLS
from ..features import FEATURE_NAMES
from .openstroke2 import PatchAttention
from .openstroke48 import live_visual_style_ids
from .openstroke51 import grad_ckpt_on, maybe_checkpoint
from .openstroke54 import OPENSTROKE54_ARCH, OpenStroke54

#: Architecture switches defining OpenStroke55 in ``openstroke.models.ARCHS``.
OPENSTROKE55_ARCH = {**OPENSTROKE54_ARCH, "draw_order": True}

SEQ = FEATURE_NAMES.index("seqno_rank")
DRAW_PATCH = 128


def draw_order_perm(b: dict) -> torch.Tensor:
    """(B, N) permutation sorting each window's tokens by drawing order (padding last)."""
    mask = b["mask0"]
    rank = b["x"][..., SEQ].float()
    key = torch.where(mask, rank, torch.full_like(rank, 3.0))
    return torch.argsort(key, dim=1, stable=True)


def style_runs(b: dict, perm: torch.Tensor, max_styles: int = 128) -> torch.Tensor:
    """(B, N) run id of each token: consecutive (in drawing order) valid tokens of the same live visual style share an id."""
    mask = b["mask0"]
    sid, _ = live_visual_style_ids(b["x"], b["length"], mask, max_styles=max_styles)
    s = torch.gather(sid, 1, perm)
    m = torch.gather(mask, 1, perm)
    new = torch.ones_like(m)
    new[:, 1:] = (s[:, 1:] != s[:, :-1]) | ~m[:, 1:] | ~m[:, :-1]
    rid = torch.cumsum(new.to(torch.int64), dim=1) - 1
    run = torch.empty_like(rid)
    run.scatter_(1, perm, rid)
    return run


class DrawOrderContext(nn.Module):
    """Draw-order patch attention + style-run pooling on level-0 tokens; both outputs zero-init (Step-0 identity)."""

    def __init__(self, dim: int, heads: int, patch: int = DRAW_PATCH, max_styles: int = 128):
        super().__init__()
        self.max_styles = int(max_styles)
        self.norm_a = nn.LayerNorm(dim)
        self.attn = PatchAttention(dim, heads, patch)
        nn.init.zeros_(self.attn.proj.weight)
        nn.init.zeros_(self.attn.proj.bias)
        self.norm_r = nn.LayerNorm(dim)
        self.run_in = nn.Linear(2 * dim + 3, dim)
        self.run_out = nn.Linear(dim, dim)
        nn.init.zeros_(self.run_out.weight)
        nn.init.zeros_(self.run_out.bias)

    def forward(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        mask = b["mask0"]
        B, N, C = h.shape
        mf = mask[..., None].to(h.dtype)
        perm = draw_order_perm(b)
        pos = b["xy0"] / LEVEL_CELLS[0] / 8.0
        h = h + self.attn(self.norm_a(h), pos, mask, perm).to(h.dtype) * mf

        run = style_runs(b, perm, self.max_styles)
        key = (run + torch.arange(B, device=h.device, dtype=run.dtype)[:, None] * N).reshape(-1)
        m = mask.reshape(-1)
        mfl = m.float()
        hn = self.norm_r(h).float().reshape(B * N, C) * mfl[:, None]
        cnt = torch.zeros(B * N, device=h.device, dtype=torch.float32).index_add_(0, key, mfl)
        L = (b["length"].float().clamp(min=0.0).reshape(-1)) * mfl
        Lr = torch.zeros(B * N, device=h.device, dtype=torch.float32).index_add_(0, key, L)
        mean = torch.zeros(B * N, C, device=h.device, dtype=torch.float32).index_add_(0, key, hn) / cnt.clamp(min=1.0)[:, None]
        hmx = hn.masked_fill(~m[:, None], float("-inf"))
        mx = torch.full((B * N, C), float("-inf"), device=h.device, dtype=torch.float32)
        mx = mx.scatter_reduce(0, key[:, None].expand(-1, C), hmx, reduce="amax", include_self=True)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        c_k, L_k = cnt[key], Lr[key]
        extra = torch.stack([torch.log1p(c_k), torch.log1p(L_k), L / L_k.clamp(min=1e-3)], dim=-1)
        msg = self.run_out(F.gelu(self.run_in(torch.cat([mean[key], mx[key], extra], dim=-1))))
        multi = ((c_k >= 2) & m).to(h.dtype)[:, None]
        return h + (msg.to(h.dtype) * multi).reshape(B, N, C)


class OpenStroke55(OpenStroke54):
    """OpenStroke54 + ``DrawOrderContext`` between the U-Net decoder and the graph blocks."""

    def __init__(self, n_features: int, *args, draw_order: bool = True, draw_patch: int = DRAW_PATCH, **kwargs):
        super().__init__(n_features, *args, **kwargs)
        self.draw_order = bool(draw_order)
        self.draw_ctx = None
        if self.draw_order:
            dim = int(self.config["dims"][0])
            heads = max(dim // int(self.config.get("head_dim") or 16), 1)
            self.draw_ctx = DrawOrderContext(dim, heads, int(draw_patch))
        self.config.update(arch="openstroke55-poly", draw_order=self.draw_order, draw_patch=int(draw_patch))

    def _after_trunk(self, h: torch.Tensor, b: dict) -> torch.Tensor:
        if self.draw_ctx is None:
            return h
        return maybe_checkpoint(grad_ckpt_on(self), self.draw_ctx, h, b)
