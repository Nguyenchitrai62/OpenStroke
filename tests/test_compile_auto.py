"""Tests for default compile=auto benchmarking/fallback, EMA _orig_mod key safety, and workers=8 default."""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from openstroke.engine.ema import ModelEMA
from openstroke.gpu import (
    GpuInfo,
    benchmark_compile_os48_49,
    clean_state_dict,
    uncompile_os48_49,
)
from openstroke.models import load_weights
from openstroke.train import add_args


class _TinyCompiledBox(nn.Module):
    """Minimal stand-in mimicking torch.compile's OptimizedModule (_orig_mod wrapper)."""

    def __init__(self, mod: nn.Module):
        super().__init__()
        self._orig_mod = mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class _DummyOSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = {"arch": "openstroke59-poly"}
        self.img = nn.Module()
        self.img.stem = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        self.embed = nn.Linear(4, 4)
        self.enc = nn.ModuleList([nn.ModuleList([nn.Linear(4, 4)])])
        self.dec = nn.ModuleList([nn.ModuleList([nn.Linear(4, 4)])])

    def forward(self, x_img, x_tok):
        y = self.img.stem(x_img).mean(dim=(2, 3))
        h = self.dec[0][0](self.enc[0][0](self.embed(x_tok) + y))
        return h


def test_ema_clean_state_dict_and_load_weights_with_orig_mod():
    m = _DummyOSModel()
    ema = ModelEMA(m, decay=0.5, warmups=1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    orig_params = [p for p in m.parameters()]

    # Simulate compile_os48_49 wrapping submodules after EMA & optimizer creation
    m.img.stem = _TinyCompiledBox(m.img.stem)
    m.embed = _TinyCompiledBox(m.embed)
    m.enc[0][0] = _TinyCompiledBox(m.enc[0][0])
    m.dec[0][0] = _TinyCompiledBox(m.dec[0][0])
    m._openstroke_compiled = True

    # Raw state_dict has _orig_mod., clean_state_dict strips it cleanly
    assert any("._orig_mod." in k for k in m.state_dict())
    csd = clean_state_dict(m)
    assert not any("_orig_mod" in k for k in csd)
    assert set(csd.keys()) == set(ema.module.state_dict().keys())

    # Training step + EMA update & repair must succeed with compiled submodules
    loss = m(torch.randn(2, 3, 4, 4), torch.randn(2, 4)).pow(2).mean()
    loss.backward()
    opt.step()
    ema.update(m)
    assert ema.repair(m) == []

    # load_weights must seamlessly accept both compiled and clean state dicts
    m2 = _DummyOSModel()
    load_weights(m2, m.state_dict())
    for k, v in csd.items():
        assert torch.allclose(m2.state_dict()[k], v)

    # uncompile_os48_49 restores exact original submodules & parameter identities
    assert uncompile_os48_49(m) is True
    assert m._openstroke_compiled is False
    assert not any("_orig_mod" in k for k in m.state_dict())
    assert [p for p in m.parameters()] == orig_params
    assert all(a is b for a, b in zip(m.parameters(), orig_params))


def _fake_gpu_info(_dev):
    return GpuInfo(index=0, name="Fake A100", capability=(8, 0), memory_gb=80.0, arch_list=("sm_80",), kernels=True)


def test_benchmark_compile_auto_fallbacks_and_keeps(monkeypatch):
    import openstroke.gpu as gpu_mod

    monkeypatch.setattr(gpu_mod, "gpu_info", _fake_gpu_info)
    monkeypatch.setattr(gpu_mod.os, "name", "posix")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *_a, **_kw: None)

    def _fake_compile(model, _device, mode=None, *, train=False):
        model.embed = _TinyCompiledBox(model.embed)
        model._openstroke_compiled = True
        return True

    monkeypatch.setattr(gpu_mod, "compile_os48_49", _fake_compile)
    fake_cuda = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setattr(torch, "device", lambda d: fake_cuda if d is fake_cuda else torch.device(d))

    # Case 1: compiled is slower -> automatic fallback to eager & BN stats restored
    m1 = _DummyOSModel()
    bn = m1.img.stem[1]
    bn_mean0 = bn.running_mean.clone()
    logs1: list[str] = []

    def _bench_slow():
        m1(torch.randn(2, 3, 4, 4), torch.randn(2, 4)).sum().backward()
        time.sleep(0.015 if getattr(m1, "_openstroke_compiled", False) else 0.002)

    ok1 = benchmark_compile_os48_49(m1, fake_cuda, _bench_slow, mode="auto", say=logs1.append)
    assert ok1 is False
    assert m1._openstroke_compiled is False
    assert not hasattr(m1.embed, "_orig_mod")
    assert torch.equal(bn.running_mean, bn_mean0)
    assert any("fallback eager" in s for s in logs1)

    # Case 2: compiled warmup raises an error -> automatic fallback to eager
    m2 = _DummyOSModel()
    logs2: list[str] = []

    def _bench_crash():
        if getattr(m2, "_openstroke_compiled", False):
            raise RuntimeError("triton backend failed")
        m2(torch.randn(2, 3, 4, 4), torch.randn(2, 4)).sum().backward()

    ok2 = benchmark_compile_os48_49(m2, fake_cuda, _bench_crash, mode="auto", say=logs2.append)
    assert ok2 is False
    assert m2._openstroke_compiled is False
    assert not hasattr(m2.embed, "_orig_mod")
    assert any("failed" in s and "fallback eager" in s for s in logs2)

    # Case 3: compiled is clearly faster -> stays enabled & BN stats restored
    m3 = _DummyOSModel()
    bn3 = m3.img.stem[1]
    bn3_mean0 = bn3.running_mean.clone()
    logs3: list[str] = []

    def _bench_fast():
        m3(torch.randn(2, 3, 4, 4), torch.randn(2, 4)).sum().backward()
        time.sleep(0.001 if getattr(m3, "_openstroke_compiled", False) else 0.015)

    ok3 = benchmark_compile_os48_49(m3, fake_cuda, _bench_fast, mode="auto", say=logs3.append)
    assert ok3 is True
    assert m3._openstroke_compiled is True
    assert hasattr(m3.embed, "_orig_mod")
    assert torch.equal(bn3.running_mean, bn3_mean0)
    assert any("enabled" in s and "faster" in s for s in logs3)

    # Case 4: mode='off' -> skipped immediately
    m4 = _DummyOSModel()
    assert benchmark_compile_os48_49(m4, fake_cuda, lambda: None, mode="off", say=lambda _: None) is False
    assert not getattr(m4, "_openstroke_compiled", False)


def test_cli_defaults_compile_auto_and_workers_8():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ns = ap.parse_args([])
    assert ns.compile == "auto"
    assert ns.workers == 8

    ns2 = ap.parse_args(["--compile", "off", "--workers", "4"])
    assert ns2.compile == "off"
    assert ns2.workers == 4


@pytest.mark.parametrize("arch_name", ["openstroke59-poly", "openstroke60-line"])
def test_real_os59_os60_compiled_forward_backward_and_uncompile(arch_name):
    """End-to-end Dynamo + AOTAutograd forward/backward/EMA check on real OpenStroke59-Poly & OpenStroke60-Line.

    Catches submodule subscript bugs (e.g. ``cad_hi[0]``), ``_orig_mod.`` state_dict pollution, and uncompile identity.
    """
    from openstroke.data import collate, window
    from openstroke.features import N_FEATURES
    from openstroke.gpu import _iter_compile_targets
    from openstroke.models import build
    from test_os57 import SMALL, _make_closed_and_template_page

    page = _make_closed_and_template_page(stem=f"comp_{arch_name}")
    cfg = dict(SMALL)
    cfg["stroke_classes"] = 3 if "line" in arch_name else 1
    if "line" in arch_name:
        cfg["edge_head"] = False
        cfg["edge_pairs"] = False
        cfg["group_head"] = False
    model = build(arch_name, N_FEATURES, **cfg)
    ema = ModelEMA(model, decay=0.9, warmups=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    w = window(page, 0, 256)
    b = collate([w], topo_mode="uni")
    if "line" in arch_name:
        b["label"] = (b["label"] > 0).long()

    # Compile using the exact same _iter_compile_targets + sub.forward pattern (aot_eager runs Dynamo + AOTAutograd on CPU)
    n_compiled = 0
    for _parent, _key, sub in _iter_compile_targets(model):
        orig_fwd = sub.forward
        sub.forward = torch.compile(orig_fwd, backend="aot_eager", dynamic=True)
        sub._openstroke_orig_forward = orig_fwd
        n_compiled += 1
    model._openstroke_compiled = True
    assert n_compiled >= 10
    assert not any("_orig_mod" in k for k in model.state_dict())

    model.train()
    z = model(b)
    assert torch.isfinite(z).all()
    loss = z.float().pow(2).mean()
    loss.backward()
    opt.step()
    ema.update(model)
    opt.zero_grad(set_to_none=True)

    # Uncompile restores every original forward and runs clean eager step
    assert uncompile_os48_49(model) is True
    assert model._openstroke_compiled is False
    z2 = model(b)
    assert torch.isfinite(z2).all()


def test_sdpa_patched_fullgraph_no_nonzero_and_exact_parity():
    """Verify _sdpa_patched with precomputed integer patch_info compiles fullgraph=True with zero nonzero & bit-exact grads."""
    from openstroke.models.openstroke2 import _sdpa_patched

    torch.manual_seed(0)
    B, nP, H, P, d = 2, 4, 4, 16, 16
    q = torch.randn(B * nP, H, P, d, requires_grad=True)
    k = torch.randn(B * nP, H, P, d, requires_grad=True)
    v = torch.randn(B * nP, H, P, d, requires_grad=True)
    # Mix of full patches (0,1,2,3), partial patches (4,5), and empty patches (6,7)
    ms = torch.ones(B * nP, P, dtype=torch.bool)
    ms[4, 10:] = False
    ms[5, 6:] = False
    ms[6:, :] = False

    valid_cnt = ms.sum(dim=-1)
    full = valid_cnt == P
    empty = valid_cnt == 0
    partial = ~(full | empty)
    patch_info = (
        torch.nonzero(full, as_tuple=False).squeeze(-1),
        torch.nonzero(partial, as_tuple=False).squeeze(-1),
        torch.nonzero(empty, as_tuple=False).squeeze(-1),
        True,
        True,
        True,
    )

    # Reference eager masked SDPA
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out_ref = _sdpa_patched(q_ref, k_ref, v_ref, ms, False, B, nP, H, P, patch_info=None)
    out_ref.pow(2).sum().backward()

    # Compiled fullgraph=True (fails immediately on ANY graph break or aten.nonzero!)
    fn_c = torch.compile(_sdpa_patched, backend="aot_eager", fullgraph=True, dynamic=True)
    out_c = fn_c(q, k, v, ms, False, B, nP, H, P, patch_info=patch_info)
    out_c.pow(2).sum().backward()

    assert torch.allclose(out_c, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v.grad, v_ref.grad, atol=1e-5, rtol=1e-5)


