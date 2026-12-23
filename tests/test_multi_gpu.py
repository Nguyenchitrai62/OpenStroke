"""Training on several GPUs (engine.multi_gpu), checked with two CPU processes: same windows, same step, same files as one device."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import pytest  # noqa: E402
import torch  # noqa: E402

from openstroke.engine import multi_gpu as mg  # noqa: E402
from openstroke.engine.trainer import Trainer  # noqa: E402
from openstroke.train import add_args, finalize  # noqa: E402
from test_grad_accum import _dummy_page  # noqa: E402


def test_ranks_together_see_the_windows_of_one_gpu():
    for micro, accum, world, steps in ((1, 2, 2, 5), (2, 1, 2, 3), (1, 1, 4, 4), (2, 2, 2, 3)):
        per_step = micro * accum * world
        parts = [mg.rank_indices(steps * per_step, micro, r, world) for r in range(world)]
        assert {len(p) for p in parts} == {steps * accum * micro}
        for s in range(steps):   # the same optimizer step holds the same items
            got = sorted(i for p in parts for i in p[s * accum * micro:(s + 1) * accum * micro])
            assert got == list(range(s * per_step, (s + 1) * per_step))


def test_device_choice(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    pick = lambda **k: mg.train_devices(SimpleNamespace(**{"device": "auto", **k}))  # noqa: E731
    assert pick() == [0, 1] and pick(device="0,1") == [0, 1] and pick(device="1,0") == [1, 0]
    assert pick(device="0") == [] and pick(device="cpu") == [] and pick(child=0) == [] and pick(parallel=2) == []
    with pytest.raises(ValueError):
        pick(device="0,2")
    assert [mg.usable_world(b, n) for b, n in ((4, 2), (1, 2), (3, 2), (4, 3), (8, 4))] == [2, 1, 1, 2, 4]


def _cfg(tmp_path, batch, accum, epochs=2, extra=()):
    ap = argparse.ArgumentParser()
    add_args(ap)
    cfg = finalize(ap.parse_args([
        "--model", "openstroke1", "--dim", "32", "--depth", "1", "--k", "4", "--layer-pool", "false",
        "--epochs", str(epochs), "--steps", "3", "--batch", str(batch), "--grad-accum", str(accum), "--window", "24", "--val-batch", "2",
        "--lr0", "0.001", "--warmup-epochs", "0", "--workers", "0", "--device", "cpu", "--amp", "false", "--tta", "false",
        "--fliplr", "0", "--rot90", "false", "--scale", "0", "--color", "0", "--gray", "0", "--restyle", "0", "--drop-tokens", "0",
        "--lovasz", "0", "--seed", "7", "--data", str(tmp_path), *extra]))
    cfg._explicit = {"pos_weight"}
    return cfg


def _run(tmp_path, monkeypatch, name, devices, batch, accum, **kw):
    tr = Trainer(_cfg(tmp_path, batch, accum, **kw), lambda *_: None, (logs := []).append)
    monkeypatch.setattr(tr, "_plan_ranks", lambda: devices)
    monkeypatch.setattr(torch.nn.functional, "dropout", lambda x, *a, **k: x)
    pages = [_dummy_page("tr0", n=24, seed=1), _dummy_page("tr1", n=24, seed=2)]
    res = tr.run_fold(0, 1, pages, [_dummy_page("va0", n=24, seed=3)], tmp_path / name, init=None)
    assert tr.ranks is None and not torch.distributed.is_initialized()
    return res, logs, torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=False)


def test_two_processes_train_like_one(tmp_path, monkeypatch):
    one, _, a = _run(tmp_path, monkeypatch, "one", [], 4, 1)
    two, logs, b = _run(tmp_path, monkeypatch, "two", ["cpu", "cpu"], 4, 1)
    assert any("2 GPUs x micro_batch=2 x grad_accum=1" in s for s in logs)
    assert a["iter"] == b["iter"] == 6 and a["ema"]["updates"] == b["ema"]["updates"]
    # dropout cannot be switched off in the other process, so weights agree up to its noise
    assert max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"]) < 1e-2
    assert abs(one["val_at_threshold"]["f2"] - two["val_at_threshold"]["f2"]) < 0.05
    rows = (tmp_path / "two" / "results.csv").read_text().splitlines()
    assert len(rows) == 3, "one row per epoch, written by rank 0 only"
    assert (tmp_path / "two" / "best.pt").exists() and (tmp_path / "two" / "gpu1.log").exists()


def _reduce(rank, port, q):
    mg._init_group(rank, 2, port, "gloo")
    r = mg.Ranks(rank, 2)
    p = [torch.nn.Parameter(torch.zeros(3)) for _ in range(3)]
    p[0].grad = torch.full((3,), 1.0 + rank)
    if rank == 1:
        p[1].grad = torch.full((3,), 4.0)
    ok1 = bool(r.average_grads(p, torch.tensor(True)))
    ok2 = bool(r.average_grads(p, torch.tensor(rank == 0)))
    sums = r.reduce_epoch({"bce": 1.0 + rank}, 10, 1.0 + rank, "cpu")
    q.put((rank, p[0].grad.tolist(), p[1].grad.tolist(), p[2].grad, ok1, ok2, sums, r.broadcast(rank)))
    torch.distributed.destroy_process_group()


def test_gradients_are_averaged_and_one_bad_rank_skips_the_step():
    ctx = torch.multiprocessing.get_context("spawn")
    q, port = ctx.Queue(), mg._free_port()
    ps = [ctx.Process(target=_reduce, args=(r, port, q)) for r in range(2)]
    [p.start() for p in ps]
    got = [q.get(timeout=90) for _ in ps]
    [p.join() for p in ps]
    for rank, g0, g1, g2, ok1, ok2, sums, said in got:
        assert g0 == [1.5] * 3 and g1 == [2.0] * 3 and g2 is None
        assert ok1 and not ok2 and said == 0
        assert sums == ({"bce": 1.5}, 20, 2.0)
