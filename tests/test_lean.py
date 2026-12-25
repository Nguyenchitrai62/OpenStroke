"""Edge operations with a hand-written backward: same values and gradients as plain autograd, less memory; fp16 region sums stay finite."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from openstroke.models import lean  # noqa: E402

N, E, H, C = 50, 400, 4, 16


def _inputs(*shapes, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*s, generator=g, dtype=torch.float64, requires_grad=True) for s in shapes]


def _idx(n, k, seed):
    return torch.randint(0, n, (k,), generator=torch.Generator().manual_seed(seed))


I, J = _idx(N, E, 1), _idx(N, E, 2)
CASES = {
    "scatter_sum": (((E, 3),), lambda s: lean.scatter_sum(s, I, N)),
    "edge_dot": (((N, H, C), (N, H, C)), lambda a, c: lean.edge_dot(a, c, I, J)),
    "edge_dot_same_table": (((N, H, C),), lambda a: lean.edge_dot(a, a, I, J)),
    "node_edge_dot": (((N, H, C), (E, H, C)), lambda a, e: lean.node_edge_dot(a, e, I)),
    "exchange": (((N, H, C), (E, H, 1), (E, H, 1)), lambda z, u, w: lean.exchange(z, u, w, I, J)),
    "attn_values": (((N, H * C), (E, H * C), (E, H * C), (E, H), (E, H)), lambda v, e, d, a, c: lean.attn_values(v, e, d, a, c, I, J)),
    "attn_values_undirected": (((N, H * C), (E, H * C), (E, H), (E, H)), lambda v, e, a, c: lean.attn_values(v, e, None, a, c, I, J)),
    "pool_node_edge": (((N, C), (E, C), (900,)),
                       lambda n, e, a: lean.pool_node_edge(n.float(), e.float(), a.float(), _idx(N, 900, 3), _idx(E, 900, 4), _idx(30, 900, 5), 30)),
}


@pytest.mark.parametrize("name", CASES)
def test_same_values_and_gradients_as_autograd(name, monkeypatch):
    shapes, fn = CASES[name]
    res = {}
    for on in ("1", "0"):
        monkeypatch.setenv(lean.LEAN_ENV, on)
        xs = _inputs(*shapes)
        out = fn(*xs)
        out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(9), dtype=out.dtype))
        res[on] = [out.detach(), *(x.grad for x in xs)]
    tol = 1e-5 if name == "pool_node_edge" else 1e-12
    for a, b in zip(res["1"], res["0"]):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_exchange_keeps_no_per_link_copy(monkeypatch):
    held = {}
    for on in ("1", "0"):
        monkeypatch.setenv(lean.LEAN_ENV, on)
        z, u, w = _inputs((N, H, C), (E, H, 1), (E, H, 1))
        seen = {}
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (seen.update({t.untyped_storage().data_ptr(): t.nbytes}), t)[1], lambda t: t):
            lean.exchange(z, u, w, I, J)
        held[on] = sum(seen.values())
    assert held["1"] < 0.25 * held["0"], held


def test_light_recompute_only_in_training(monkeypatch):
    monkeypatch.setenv(lean.LEAN_ENV, "1")
    m = torch.nn.Linear(4, 4)
    calls = []

    def fn(x):
        calls.append(1)
        return m(x)

    x = torch.randn(3, 4, requires_grad=True)
    lean.light_recompute(m.train(), fn, x).sum().backward()
    assert len(calls) == 2
    calls.clear()
    lean.light_recompute(m.eval(), fn, x).sum().backward()
    with torch.no_grad():
        lean.light_recompute(m.train(), fn, x)
    assert len(calls) == 2


def test_region_sums_do_not_overflow_fp16():
    from openstroke.models.openstroke65_obj import _sum_cells

    w, x = torch.full((1, 2000, 2), 60.0), torch.ones(1, 2000, 3)      # the sum, 120,000, is past the largest fp16 number
    with torch.autocast("cpu", dtype=torch.float16):
        assert torch.isinf(torch.einsum("bnk,bnc->bkc", w, x)).all()
        torch.testing.assert_close(_sum_cells(w, x), torch.full((1, 2, 3), 120000.0))
    with torch.autocast("cpu", dtype=torch.bfloat16):                  # unchanged where the weights were trained
        torch.testing.assert_close(_sum_cells(w, x), torch.einsum("bnk,bnc->bkc", w, x))


def test_norm_linear_is_layer_norm_then_linear(monkeypatch):
    x, w, b, W, c = _inputs((40, 9), (9,), (9,), (5, 9), (5,))
    assert torch.autograd.gradcheck(lambda *a: lean._NormLinear.apply(*a, 1e-5), (x, w, b, W, c))
    monkeypatch.setattr(lean, "NORM_LINEAR_MIN_ROWS", 1)
    seq = torch.nn.Sequential(torch.nn.LayerNorm(9), torch.nn.Linear(9, 5), torch.nn.GELU(), torch.nn.Linear(5, 1))
    with torch.no_grad():
        for p in seq.parameters():
            p.add_(0.3 * torch.randn_like(p))
    x = (100 * torch.randn(64, 9)).requires_grad_()            # raw link features are not normalised
    res = []
    for fn in (seq, lambda t: lean.norm_first(seq, t)):
        seq.zero_grad(), setattr(x, "grad", None)
        y = fn(x)
        y.square().sum().backward()
        res.append([y.detach(), x.grad, *(p.grad.clone() for p in seq.parameters())])
    for p, q in zip(*res):
        torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-5)


def test_memory_is_saved_only_where_it_is_short(monkeypatch):
    monkeypatch.delenv(lean.LEAN_ENV, raising=False)
    assert [lean.resolve_lean(gb, mb) for gb, mb in ((95.0, 4), (79.2, 4), (44.7, 2), (22.5, 1), (14.6, 1), (None, 1))] == [
        "norm", "ops,norm", "norm", "norm", "1", "1"]
    try:
        lean.set_auto_lean("norm")
        assert lean._part("norm") and not lean.lean_on()
        monkeypatch.setenv(lean.LEAN_ENV, "ops")              # the environment wins
        assert lean.lean_on() and not lean._part("norm")
    finally:
        lean.set_auto_lean(None)


def test_links_slice_by_slice_same_values_and_gradients(monkeypatch):
    m = torch.nn.Linear(6, 1).double()
    x = torch.randn(100, 6, dtype=torch.float64)
    seen = []

    def fn(s, t):
        seen.append(s)
        return m(t[s]).tanh().squeeze(-1)

    res = {}
    for parts, chunk in (("1", 30), ("norm", 30), ("1", 1000)):
        monkeypatch.setenv(lean.LEAN_ENV, parts), monkeypatch.setattr(lean, "LINK_CHUNK", chunk)
        m.zero_grad(), seen.clear()
        y = lean.by_links(m.train(), fn, 100, x)
        y.square().sum().backward()
        res[parts, chunk] = (y.detach(), m.weight.grad.clone(), len(seen))
    (y0, g0, n0), (y1, g1, n1), (y2, g2, n2) = res.values()
    assert (n0, n1, n2) == (8, 1, 2)                 # 4 slices, each once more in backward; whole table where speed counts; whole, recomputed
    for y, g in ((y0, g0), (y2, g2)):
        torch.testing.assert_close(y, y1), torch.testing.assert_close(g, g1)
    seen.clear(), monkeypatch.setattr(lean, "LINK_CHUNK", 30)
    with torch.no_grad():
        torch.testing.assert_close(lean.by_links(m.eval(), fn, 100, x), y1)
    assert len(seen) == 4
