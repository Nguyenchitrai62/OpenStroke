"""Tests for gradient accumulation and automatic VRAM micro-batch splitting."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openstroke.data import Page, WindowDataset, collate
from openstroke.engine.trainer import Trainer, resolve_micro_batch
from openstroke.models import build as build_model
from openstroke.train import add_args, finalize


def test_resolve_micro_batch_explicit_and_auto():
    # Explicit integer grad_accum always wins regardless of GPU VRAM
    assert resolve_micro_batch(4, 1, 39.5) == (4, 1, None)
    assert resolve_micro_batch(2, 2, 95.0) == (2, 2, None)
    assert resolve_micro_batch(1, 4, 95.0) == (1, 4, None)

    # Large GPUs (>= 48 GiB) keep batch=4, grad_accum=1 unchanged
    assert resolve_micro_batch(4, "auto", 95.0) == (4, 1, None)
    assert resolve_micro_batch(4, "auto", 79.2) == (4, 1, None)
    assert resolve_micro_batch(4, "auto", 48.0) == (4, 1, None)

    # A100 40GB (~39.5 GiB) and L40S (~44.5 GiB): split 4 -> 2 x 2
    mb, acc, note = resolve_micro_batch(4, "auto", 39.5)
    assert (mb, acc) == (2, 2)
    assert note and "micro_batch=2 x grad_accum=2" in note
    assert mb * acc == 4

    # 24 GiB / 16 GiB GPUs: split 4 -> 1 x 4
    mb24, acc24, note24 = resolve_micro_batch(4, "auto", 22.5)
    assert (mb24, acc24) == (1, 4)
    assert note24 and "micro_batch=1 x grad_accum=4" in note24

    # CPU, small window, non-image model, or batch=1 stay unsplit
    assert resolve_micro_batch(4, "auto", None) == (4, 1, None)
    assert resolve_micro_batch(4, "auto", 39.5, window=4096) == (4, 1, None)
    assert resolve_micro_batch(4, "auto", 39.5, has_image=False) == (4, 1, None)
    assert resolve_micro_batch(1, "auto", 22.5) == (1, 1, None)

    with pytest.raises(ValueError):
        resolve_micro_batch(4, 0, 39.5)


def test_cli_grad_accum_parsing():
    def _parse(argv: list[str]):
        ap = argparse.ArgumentParser()
        add_args(ap)
        args = ap.parse_args(argv)
        return finalize(args)

    a_def = _parse(["--model", "openstroke59-poly"])
    assert a_def.grad_accum == "auto"

    a_one = _parse(["--model", "openstroke59-poly", "--batch", "4", "--grad-accum", "1"])
    assert a_one.batch == 4 and a_one.grad_accum == 1

    a_two = _parse(["--model", "openstroke60-line", "--batch", "2", "--grad-accum", "2"])
    assert a_two.batch == 2 and a_two.grad_accum == 2

    with pytest.raises(ValueError):
        _parse(["--model", "openstroke59-poly", "--grad-accum", "0"])
    with pytest.raises(ValueError):
        _parse(["--model", "openstroke59-poly", "--grad-accum", "invalid"])


def _dummy_page(stem: str, n: int = 32, seed: int = 0) -> Page:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.5, size=(n, 47)).astype(np.float32)
    xy = rng.uniform(0.0, 200.0, size=(n, 2)).astype(np.float64)
    pts = np.repeat(xy[:, None, :], 16, axis=1).astype(np.float64)
    pts += rng.normal(0.0, 2.0, size=pts.shape)
    label = np.zeros(n, dtype=np.float32)
    label[: max(2, n // 4)] = 1.0
    length = rng.uniform(5.0, 40.0, size=n).astype(np.float64)
    layer = np.zeros(n, dtype=np.int64)
    return Page(
        stem=stem,
        mode="hvac",
        x=x,
        xy=xy,
        pts=pts,
        layer=layer,
        label=label,
        length=length,
        index=np.arange(n, dtype=np.int64),
    )


def test_gradient_accumulation_matches_full_batch():
    """Accumulating 2 micro-batches of 2 produces the exact same parameter update as 1 full batch of 4."""
    torch.manual_seed(123)
    m_full = build_model("openstroke1", 47, dim=32, depth=1, heads=2, k=4, layer_pool=False)
    m_acc = build_model("openstroke1", 47, dim=32, depth=1, heads=2, k=4, layer_pool=False)
    m_acc.load_state_dict(m_full.state_dict())
    m_full.eval()  # disable stochastic dropout so full vs accumulated step is deterministic
    m_acc.eval()

    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    opt_acc = torch.optim.AdamW(m_acc.parameters(), lr=1e-3)

    page = _dummy_page("p0", n=24, seed=7)
    wins = [
        {"x": page.x, "xy": page.xy, "pts": page.pts, "layer": page.layer,
         "label": page.label, "length": page.length, "pos": page.index, "mode": np.zeros(len(page), np.int64)}
        for _ in range(4)
    ]
    # Give each window slightly different features/labels so micro-batches differ
    rng = np.random.default_rng(42)
    for w in wins:
        w["x"] = (w["x"] + rng.normal(0.0, 0.2, size=w["x"].shape)).astype(np.float32)

    b4 = collate(wins)
    b2_a = collate(wins[:2])
    b2_b = collate(wins[2:])

    # Full batch=4, grad_accum=1
    opt_full.zero_grad(set_to_none=True)
    z4 = m_full(b4)
    loss4 = torch.nn.functional.binary_cross_entropy_with_logits(z4, b4["label"])
    loss4.backward()

    # Accumulated batch=2 x grad_accum=2
    opt_acc.zero_grad(set_to_none=True)
    for sub in (b2_a, b2_b):
        z2 = m_acc(sub)
        loss2 = torch.nn.functional.binary_cross_entropy_with_logits(z2, sub["label"]) / 2.0
        loss2.backward()

    max_grad_diff = max(
        float((p1.grad - p2.grad).abs().max())
        for p1, p2 in zip(m_full.parameters(), m_acc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_grad_diff < 1e-5, f"grad_accum gradient drift too large: {max_grad_diff}"

    opt_full.step()
    opt_acc.step()
    max_w_diff = max(
        float((p1.detach() - p2.detach()).abs().max())
        for p1, p2 in zip(m_full.parameters(), m_acc.parameters())
    )
    assert max_w_diff < 2e-4, f"grad_accum weight drift too large: {max_w_diff}"


def test_trainer_end_to_end_grad_accum_parity(tmp_path: Path):
    """Full Trainer.run_fold with batch=2 grad_accum=2 runs the exact same step budget & schedule as batch=4 grad_accum=1."""
    train_pages = [_dummy_page("tr0", n=24, seed=1), _dummy_page("tr1", n=24, seed=2)]
    val_pages = [_dummy_page("va0", n=24, seed=3)]

    def _run(name: str, batch: int, grad_accum: int):
        ap = argparse.ArgumentParser()
        add_args(ap)
        cfg = finalize(ap.parse_args([
            "--model", "openstroke1",
            "--dim", "32", "--depth", "1", "--k", "4", "--layer-pool", "false",
            "--epochs", "1", "--steps", "2", "--batch", str(batch), "--grad-accum", str(grad_accum),
            "--window", "24", "--val-batch", "2", "--lr0", "0.001", "--warmup-epochs", "0",
            "--workers", "0", "--device", "cpu", "--amp", "false", "--tta", "false",
            "--fliplr", "0", "--rot90", "false", "--scale", "0", "--color", "0", "--gray", "0",
            "--restyle", "0", "--drop-tokens", "0", "--lovasz", "0", "--seed", "7",
            "--data", str(tmp_path),
        ]))
        cfg._explicit = {"pos_weight"}
        out = tmp_path / name
        logs: list[str] = []
        tr = Trainer(cfg, logs.append, logs.append)
        res = tr.run_fold(0, 1, train_pages, val_pages, out, init=None)
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        return res, logs, ck

    res4, _, ck4 = _run("b4_a1", batch=4, grad_accum=1)
    res2, logs2, ck2 = _run("b2_a2", batch=2, grad_accum=2)
    assert any("grad_accum=2: micro_batch=2 x 2 (effective batch=4)" in s for s in logs2)
    assert abs(float(res4["val_at_threshold"]["f2"]) - float(res2["val_at_threshold"]["f2"])) < 1e-4
    assert ck4["iter"] == ck2["iter"] == 2
    assert (tmp_path / "b2_a2" / "best.pt").exists()
    assert (tmp_path / "b2_a2" / "results.csv").exists()
    # Both runs start from identical weights and see the exact same 8 windows over 2 optimizer steps
    # (small drift <= 5e-3 comes solely from stochastic Dropout(0.1) inside OpenStroke1 blocks in train mode)
    max_w_diff = max(
        float((ck4["model"][k].float() - ck2["model"][k].float()).abs().max())
        for k in ck4["model"]
    )
    assert max_w_diff < 5e-3, f"Trainer.run_fold unexpected weight divergence: {max_w_diff}"
