"""Edge operations with a hand-written backward: the same values and gradients, far less memory kept for the backward pass.

Autograd keeps one copy of a node table per edge and per use: ``z[j] * w`` keeps ``z[j]`` (E rows) although ``z`` (N rows) and ``j``
are already there, and ``index_add_`` keeps its whole source only to know its shape. On a dense window (400k links, 68k strokes) that
is 3 of the 10 GiB of one training step. The functions here keep the node table and the indices, and gather again in backward (one
memory read, what reading the stored copy would have cost).

``light_recompute`` does the same for small per-point / per-link MLPs: few operations, wide tensors, so keeping their inputs and running
them again in backward is much cheaper than storing them.

``OPENSTROKE_LEAN=0`` restores the plain autograd path (comparison only). Inference never takes the lean path.
"""

from __future__ import annotations

import os

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

LEAN_ENV = "OPENSTROKE_LEAN"


_AUTO: str | None = None


def set_auto_lean(parts: str | None) -> None:
    """What the trainer chose for this GPU; ``OPENSTROKE_LEAN`` in the environment wins."""
    global _AUTO
    _AUTO = parts


def _part(name: str) -> bool:
    """``OPENSTROKE_LEAN``: ``1`` everything, ``0`` nothing, or a comma list of ``norm`` (faster), ``ops`` (a quarter less memory of the
    link blocks, 2 % slower), ``recompute`` (less again, 6 % slower). Unset: the trainer's choice, else everything.
    ``torch.compile`` gets the plain operations: it fuses and recomputes by itself."""
    if torch.compiler.is_compiling():
        return False
    v = (os.environ.get(LEAN_ENV) or _AUTO or "1").strip().lower()
    return v not in ("0", "off", "false", "no") and (v in ("", "1", "on", "true", "yes") or name in v.split(","))


#: (parts, peak GiB per dense window without recompute blocks, share of it kept free), fastest first (F385, Tesla T4: 1285 / 1318 / 1390 ms)
LEVELS = (("norm", 15.4, 1.35), ("ops,norm", 14.1, 1.3))


def resolve_lean(gpu_mem_gb: float | None, micro_batch: int, half: bool = True) -> str:
    """Parts for this much VRAM: memory is only saved where it is short, since saving it costs time."""
    if gpu_mem_gb is None:
        return "1"
    mb = max(1, int(micro_batch)) * (1.0 if half else 1.6)
    return next((parts for parts, gb, room in LEVELS if 0.8 + room * gb * mb <= float(gpu_mem_gb)), "1")


def lean_on() -> bool:
    return torch.is_grad_enabled() and _part("ops")


def light_recompute(module: torch.nn.Module, fn, *args):
    """``fn(*args)``; in training its inner activations are computed again in backward (``fn`` must draw no random numbers)."""
    if module.training and torch.is_grad_enabled() and _part("recompute"):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def _sum_at(n: int, idx: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    return src.new_zeros((n, *src.shape[1:])).index_add_(0, idx, src)


#: rows of a link table handled at once where memory counts (a 65k window has up to 900k links)
LINK_CHUNK = 196608


def by_links(module: torch.nn.Module, fn, n: int, *args):
    """``fn(slice, *args)`` over ``n`` links -> one row (or value) per link. In inference, and in training when small MLPs are recomputed,
    slice after slice: the wide input table never exists as a whole. ``fn`` must treat every link on its own."""
    grad = module.training and torch.is_grad_enabled()
    if torch.compiler.is_compiling() or n <= LINK_CHUNK or (torch.is_grad_enabled() and not (grad and _part("recompute"))):
        return light_recompute(module, fn, slice(0, n), *args)
    return torch.cat([light_recompute(module, fn, slice(s, min(s + LINK_CHUNK, n)), *args) for s in range(0, n, LINK_CHUNK)])


class _ScatterSum(Function):
    @staticmethod
    def forward(ctx, src, dst, n):
        ctx.save_for_backward(dst)
        return _sum_at(n, dst, src)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (dst,) = ctx.saved_tensors
        return g.index_select(0, dst), None, None


def scatter_sum(src: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """``zeros(n, ...).index_add_(0, dst, src)`` without keeping ``src``."""
    if src.requires_grad and lean_on():
        return _ScatterSum.apply(src, dst, n)
    return _sum_at(n, dst, src)


class _EdgeDot(Function):
    @staticmethod
    def forward(ctx, a, c, i, j):
        ctx.save_for_backward(a, c, i, j)
        return (a.index_select(0, i) * c.index_select(0, j)).sum(-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        a, c, i, j = ctx.saved_tensors
        g = g.unsqueeze(-1)
        ga = _sum_at(a.shape[0], i, g * c.index_select(0, j)) if ctx.needs_input_grad[0] else None
        gc = _sum_at(c.shape[0], j, g * a.index_select(0, i)) if ctx.needs_input_grad[1] else None
        return ga, gc, None, None


def edge_dot(a: torch.Tensor, c: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """``(a[i] * c[j]).sum(-1)`` per link."""
    if lean_on() and a.dtype == c.dtype:
        return _EdgeDot.apply(a, c, i, j)
    return (a[i] * c[j]).sum(-1)


class _NodeEdgeDot(Function):
    @staticmethod
    def forward(ctx, a, e, i):
        ctx.save_for_backward(a, e, i)
        return (a.index_select(0, i) * e).sum(-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        a, e, i = ctx.saved_tensors
        g = g.unsqueeze(-1)
        ga = _sum_at(a.shape[0], i, g * e) if ctx.needs_input_grad[0] else None
        ge = g * a.index_select(0, i) if ctx.needs_input_grad[1] else None
        return ga, ge, None


def node_edge_dot(a: torch.Tensor, e: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """``(a[i] * e).sum(-1)``: node table ``a`` against a per-link tensor ``e``."""
    if lean_on() and a.dtype == e.dtype:
        return _NodeEdgeDot.apply(a, e, i)
    return (a[i] * e).sum(-1)


class _Exchange(Function):
    @staticmethod
    def forward(ctx, z, w_ij, w_ji, i, j):
        ctx.save_for_backward(z, w_ij, w_ji, i, j)
        out = torch.zeros_like(z)
        out.index_add_(0, i, z.index_select(0, j) * w_ij)
        out.index_add_(0, j, z.index_select(0, i) * w_ji)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        z, w_ij, w_ji, i, j = ctx.saved_tensors
        gi, gj = g.index_select(0, i), g.index_select(0, j)
        gz = None
        if ctx.needs_input_grad[0]:
            gz = _sum_at(z.shape[0], j, gi * w_ij)
            gz.index_add_(0, i, gj * w_ji)
        g1 = (gi * z.index_select(0, j)).sum(-1, keepdim=True) if ctx.needs_input_grad[1] else None
        g2 = (gj * z.index_select(0, i)).sum(-1, keepdim=True) if ctx.needs_input_grad[2] else None
        return gz, g1, g2, None, None


def exchange(z: torch.Tensor, w_ij: torch.Tensor, w_ji: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """One weighted message round over undirected links: ``out[i] += z[j] * w_ij``, ``out[j] += z[i] * w_ji`` (``w`` ends in a 1-dim)."""
    if lean_on() and z.dtype == w_ij.dtype:
        return _Exchange.apply(z, w_ij, w_ji, i, j)
    out = torch.zeros_like(z)
    out.index_add_(0, i, z[j] * w_ij)
    out.index_add_(0, j, z[i] * w_ji)
    return out


class _AttnValues(Function):
    """Both directions of ``agg[dst] += (v[src] + e0 +- ed) * a`` with ``v`` (N, C), ``e0`` / ``ed`` (E, C), ``a`` (E, H)."""

    @staticmethod
    def forward(ctx, v, e0, ed, a_ij, a_ji, i, j):
        ctx.save_for_backward(v, e0, ed, a_ij, a_ji, i, j)
        H = a_ij.shape[1]
        out = v.new_zeros((v.shape[0], H, v.shape[1] // H))
        for src, dst, a, s in ((j, i, a_ij, 1), (i, j, a_ji, -1)):
            m = v.index_select(0, src) + (e0 if ed is None else torch.add(e0, ed, alpha=s))
            out.index_add_(0, dst, m.view(-1, H, out.shape[2]) * a[..., None])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        v, e0, ed, a_ij, a_ji, i, j = ctx.saved_tensors
        E, H, C = a_ij.shape[0], a_ij.shape[1], v.shape[1]
        need = ctx.needs_input_grad
        gv, ge, gs, ga = (torch.zeros_like(v) if need[0] else None), [], [], []
        for src, dst, a, s, na in ((j, i, a_ij, 1, need[3]), (i, j, a_ji, -1, need[4])):
            gd = g.index_select(0, dst)
            if na:
                m = v.index_select(0, src) + (e0 if ed is None else torch.add(e0, ed, alpha=s))
                ga.append((gd * m.view(E, H, -1)).sum(-1))
            else:
                ga.append(None)
            gm = (gd * a[..., None]).reshape(E, C)
            if gv is not None:
                gv.index_add_(0, src, gm)
            ge.append(gm)
        g0 = ge[0] + ge[1] if need[1] else None
        gdir = ge[0] - ge[1] if (ed is not None and need[2]) else None
        return gv, g0, gdir, ga[0], ga[1], None, None


def attn_values(v, e0, ed, a_ij, a_ji, i, j) -> torch.Tensor:
    """Attention-weighted neighbour values of undirected links -> (N, H, C // H); ``ed`` (or None) changes sign with the direction."""
    H = a_ij.shape[1]
    if lean_on() and v.dtype == e0.dtype == a_ij.dtype and (ed is None or ed.dtype == v.dtype):
        return _AttnValues.apply(v, e0, ed, a_ij, a_ji, i, j)
    out = torch.zeros(v.shape[0], H, v.shape[1] // H, device=v.device, dtype=v.dtype)
    e1, e2 = (e0, e0) if ed is None else (e0 + ed, e0 - ed)
    out.index_add_(0, i, (v[j] + e1).view(-1, H, out.shape[2]) * a_ij[..., None])
    out.index_add_(0, j, (v[i] + e2).view(-1, H, out.shape[2]) * a_ji[..., None])
    return out


class _PoolNodeEdge(Function):
    """``out[dst] += (node[src] + edge[eid]) * alpha`` in float32."""

    @staticmethod
    def forward(ctx, node, edge, alpha, src, eid, dst, n):
        ctx.save_for_backward(node, edge, alpha, src, eid, dst)
        m = (node.index_select(0, src) + edge.index_select(0, eid)).float()
        return _sum_at(n, dst, m * alpha[:, None])

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        node, edge, alpha, src, eid, dst = ctx.saved_tensors
        gd = g.index_select(0, dst)
        need = ctx.needs_input_grad
        ga = (gd * (node.index_select(0, src) + edge.index_select(0, eid)).float()).sum(-1) if need[2] else None
        gm = gd * alpha[:, None]
        gn = _sum_at(node.shape[0], src, gm).to(node.dtype) if need[0] else None
        ge = _sum_at(edge.shape[0], eid, gm).to(edge.dtype) if need[1] else None
        return gn, ge, ga, None, None, None, None


def pool_node_edge(node, edge, alpha, src, eid, dst, n: int) -> torch.Tensor:
    if lean_on():
        return _PoolNodeEdge.apply(node, edge, alpha, src, eid, dst, n)
    return _sum_at(n, dst, (node[src] + edge[eid]).float() * alpha[:, None])


class _NormLinear(Function):
    """``linear(layer_norm(x))`` as one matrix product: r * (x @ (W * w)^T - mean * sum(W * w)) + W @ b + c, with r = 1 / std.

    The E x D normalised table is never written, forward or backward. Computed in float32 (the inputs of ``layer_norm`` under autocast)."""

    @staticmethod
    def forward(ctx, x, w, b, W, c, eps):
        v, m = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
        r = torch.rsqrt(v + eps)
        Ww = W * w
        s = Ww.sum(1)
        h = torch.addcmul(x @ Ww.t(), m, s, value=-1).mul_(r)     # linear part of the normalised input, before the biases
        ctx.save_for_backward(x, m, r, w, b, W, h)
        return h + (W @ b + c)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, m, r, w, b, W, h = ctx.saved_tensors
        need, D = ctx.needs_input_grad, x.shape[1]
        gs, gr = g.sum(0), g * r
        gx = None
        if need[0]:
            Ww = W * w
            k = (g * h).sum(1, keepdim=True).mul_(r * r / D)
            shift = m * k - (gr @ Ww.sum(1)).unsqueeze(1) / D
            gx = (gr @ Ww).addcmul_(x, k, value=-1).add_(shift)
        H = gr.t() @ x - gr.t() @ m if (need[1] or need[3]) else None      # g^T @ normalised x
        return (gx, (W * H).sum(0) if need[1] else None, gs @ W if need[2] else None,
                H * w + gs[:, None] * b if need[3] else None, gs if need[4] else None, None)


#: rows from which the CUDA layer_norm kernel falls behind (T4: 37 ms for 814k x 126, against 3 ms to read the table)
NORM_LINEAR_MIN_ROWS = 16384


def norm_linear(norm: torch.nn.LayerNorm, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """``F.linear(norm(x), weight, bias)`` for a long (E, D) table; same function, several times faster on a GPU."""
    if x.ndim != 2 or x.shape[0] < NORM_LINEAR_MIN_ROWS or not _part("norm"):
        return torch.nn.functional.linear(norm(x), weight, bias)
    dev = x.device.type
    out = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else weight.dtype
    with torch.autocast(dev, enabled=False):
        c = weight.new_zeros(weight.shape[0]) if bias is None else bias
        y = _NormLinear.apply(x.float(), norm.weight.float(), norm.bias.float(), weight.float(), c.float(), norm.eps)
    return y.to(out)


def norm_first(seq: torch.nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """``seq(x)``, with a leading LayerNorm + Linear done as one product."""
    if len(seq) < 2 or not (isinstance(seq[0], torch.nn.LayerNorm) and isinstance(seq[1], torch.nn.Linear)):
        return seq(x)
    y = norm_linear(seq[0], x, seq[1].weight, seq[1].bias)
    for m in seq[2:]:
        y = m(y)
    return y
