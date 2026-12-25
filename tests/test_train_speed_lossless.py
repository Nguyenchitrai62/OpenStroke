"""v0.64.2 training-speed changes that must not change results: steps=auto, background checkpoint writes, batched role Lovasz."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from openstroke.engine.async_save import AsyncWriter, cpu_snapshot  # noqa: E402
from openstroke.engine.trainer import (AUTO_STEPS_MAX, AUTO_STEPS_MIN, effective_batch, resolve_steps,  # noqa: E402
                                       windows_per_pass)
from openstroke.models.openstroke2 import _lovasz_grad, role_lovasz_batched  # noqa: E402


class _P:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


# ---------------------------------------------------------------- steps=auto
def test_windows_per_pass_and_effective_batch():
    assert windows_per_pass([_P(10), _P(65536), _P(65537), _P(200_000)], 65536) == 1 + 1 + 2 + 4
    assert effective_batch(4, "auto") == 4
    assert effective_batch(2, 2) == 4
    assert effective_batch(2, "2") == 4


def test_resolve_steps_int_kept_auto_one_pass_and_clamped():
    pages = [_P(65536 * 3)] * 400                     # 1,200 windows
    assert resolve_steps(200, pages, 65536, 4) == (200, None)
    n, note = resolve_steps("auto", pages, 65536, 4)
    assert n == 300 and "steps=auto -> 300" in note
    assert resolve_steps("auto", [_P(10)] * 3, 65536, 4)[0] == AUTO_STEPS_MIN
    assert resolve_steps("auto", [_P(65536 * 50)] * 1000, 65536, 4)[0] == AUTO_STEPS_MAX
    with pytest.raises(ValueError):
        resolve_steps(0, pages, 65536, 4)


def test_cli_default_auto_and_steps_not_inherited():
    from openstroke import train as T

    ap = argparse.ArgumentParser()
    T.add_args(ap)
    assert ap.parse_args([]).steps == "auto"
    assert ap.parse_args(["--steps", "120"]).steps == 120
    assert ap.parse_args(["--steps", "AUTO"]).steps == "auto"
    assert "steps" not in T.INHERIT


# ---------------------------------------------------------------- background checkpoint writes
def test_async_writer_snapshot_is_isolated_and_files_match(tmp_path):
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m(torch.randn(5, 3)).sum().backward()
    opt.step()
    ref = {"model": {k: v.clone() for k, v in m.state_dict().items()}, "opt": opt.state_dict()}
    w = AsyncWriter(enabled=True)
    w.save({"model": m.state_dict(), "opt": opt.state_dict(), "args": {"steps": 7}}, tmp_path / "last.pt")
    with torch.no_grad():                      # later steps must not leak into the file being written
        for p in m.parameters():
            p.add_(1.0)
    w.close()
    ck = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    for k, v in ref["model"].items():
        assert torch.equal(ck["model"][k], v)
    assert ck["args"] == {"steps": 7}
    assert not list(tmp_path.glob("*.tmp"))
    m2 = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    m2.load_state_dict(ck["model"])            # per-module _metadata kept


def test_cpu_snapshot_keeps_state_dict_metadata():
    sd = torch.nn.BatchNorm1d(2).state_dict()
    snap = cpu_snapshot(sd)
    assert getattr(snap, "_metadata", None) == sd._metadata
    assert all(snap[k] is not sd[k] for k in sd)


def test_async_writer_reraises_errors(tmp_path):
    w = AsyncWriter(enabled=True)
    w.submit(lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        w.wait()
    w.close()


# ---------------------------------------------------------------- batched role Lovasz == the old loops
def _ref_v58(q_fg, y_role, fg_m):
    K_fg = q_fg.shape[-1]
    r_lvs = []
    for bi in range(q_fg.shape[0]):
        mi = fg_m[bi]
        if not bool(mi.any()):
            continue
        qi, yi = q_fg[bi][mi], y_role[bi][mi]
        c_lvs = []
        for c_idx in range(K_fg):
            fg_c = (yi == c_idx).float()
            if fg_c.sum() == 0:
                continue
            err_c = (fg_c - qi[:, c_idx]).abs()
            es, ord_c = torch.sort(err_c, descending=True)
            c_lvs.append(torch.dot(es, _lovasz_grad(fg_c[ord_c])))
        if c_lvs:
            r_lvs.append(torch.stack(c_lvs).mean())
    return torch.stack(r_lvs).mean() if r_lvs else q_fg.sum() * 0.0


def _ref_v59(q_fg, y_role, fg_m, w_lv):
    K_fg = q_fg.shape[-1]
    r_lvs = []
    for bi in range(q_fg.shape[0]):
        mi = fg_m[bi]
        if not bool(mi.any()):
            continue
        qi, yi, wi = q_fg[bi][mi], y_role[bi][mi], w_lv[bi][mi]
        c_lvs = []
        for c_idx in range(K_fg):
            fg_c = (yi == c_idx).float()
            gt_w_tot = (fg_c * wi).sum()
            if gt_w_tot <= 0:
                k_top = min(16, qi.shape[0])
                vals, top_i = qi[:, c_idx].topk(k_top)
                tw = wi[top_i]
                c_lvs.append((vals * tw).sum() / tw.sum().clamp(min=1e-6))
                continue
            err_c = (fg_c - qi[:, c_idx]).abs()
            es, ord_c = torch.sort(err_c, descending=True)
            ws = wi[ord_c]
            gts = fg_c[ord_c] * ws
            inter = gt_w_tot - gts.cumsum(0)
            union = gt_w_tot + ((1.0 - fg_c[ord_c]) * ws).cumsum(0)
            jac = 1.0 - inter / union.clamp(min=1e-6)
            if jac.numel() > 1:
                jac = torch.cat([jac[:1], jac[1:] - jac[:-1]])
            c_lvs.append(torch.dot(es, jac))
        if c_lvs:
            r_lvs.append(torch.stack(c_lvs).mean())
    return torch.stack(r_lvs).mean() if r_lvs else q_fg.sum() * 0.0


def _case(seed, B=4, N=300, K=2):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, N, K, generator=g, dtype=torch.float32, requires_grad=True)
    y = torch.randint(0, K, (B, N), generator=g)
    m = torch.rand(B, N, generator=g) < 0.6
    m[1] = False                                   # an empty window
    y[2][m[2]] = 0                                 # a window where class 1 is absent
    w = torch.rand(B, N, generator=g, dtype=torch.float32) * 3 + 0.1
    return z, y, m, w


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("K", [2, 3])
def test_role_lovasz_batched_matches_loops_value_and_grad(seed, K):
    z, y, m, w = _case(seed, K=K)
    for kind in ("v58", "v59"):
        z1 = z.detach().clone().requires_grad_(True)
        z2 = z.detach().clone().requires_grad_(True)
        q1, q2 = torch.softmax(z1, -1), torch.softmax(z2, -1)
        if kind == "v58":
            a, b = _ref_v58(q1, y, m), role_lovasz_batched(q2, y, m)
        else:
            a, b = _ref_v59(q1, y, m, w), role_lovasz_batched(q2, y, m, weights=w, absent_topk=16)
        a.backward()
        b.backward()
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), (kind, float(a), float(b))
        assert torch.allclose(z1.grad, z2.grad, atol=1e-6, rtol=1e-4), kind


def test_role_lovasz_batched_ties_and_no_tokens():
    q = torch.full((2, 8, 2), 0.5, dtype=torch.float32)    # every error ties
    y = torch.tensor([[0, 1] * 4, [1] * 8])
    m = torch.ones(2, 8, dtype=torch.bool)
    assert torch.allclose(_ref_v58(q, y, m), role_lovasz_batched(q, y, m))
    w = torch.ones(2, 8, dtype=torch.float32)
    assert torch.allclose(_ref_v59(q, y, m, w), role_lovasz_batched(q, y, m, weights=w, absent_topk=16))
    none = torch.zeros(2, 8, dtype=torch.bool)
    assert float(role_lovasz_batched(q, y, none)) == 0.0


def test_train_cli_steps_auto_end_to_end(tmp_path, monkeypatch, capsys):
    """steps=auto through the real trainer: resolved from the fold's train pages, logged, background checkpoints on disk."""
    torch.set_num_threads(1)
    from test_model import _synthetic

    import openstroke.engine.trainer as tr
    from openstroke.cli import main
    from openstroke.folds import propose
    import json

    data, manifest = _synthetic(tmp_path)
    (data / "folds.json").write_text(json.dumps(propose(manifest, k=2)))
    monkeypatch.setattr(tr, "AUTO_STEPS_MIN", 1)          # tiny synthetic pages: keep the CPU run short
    assert main(["train", f"data={data}", "fold=0", "batch=2", "window=128", "val_batch=2", "workers=0", "device=cpu",
                 "tta=false", f"project={tmp_path / 'runs'}", "model=openstroke2", "dims=16,32", "enc_depths=1,1",
                 "dec_depths=1", "patch=32", "epochs=1", "name=auto"]) == 0
    out = capsys.readouterr().out
    assert "steps=auto ->" in out
    run = tmp_path / "runs" / "auto"
    assert json.loads((run / "args.json").read_text(encoding="utf-8"))["steps"] == "auto"
    ck = torch.load(run / "fold0" / "last.pt", map_location="cpu", weights_only=False)
    assert isinstance(ck["args"]["steps"], int) and ck["args"]["steps"] >= 1
    assert not list((run / "fold0").glob("*.tmp"))
    assert not (run / "fold0" / "all_scores.npz").exists()       # scores is opt-in


def test_train_cli_scores_true_writes_the_same_file_as_openstroke_scores(tmp_path, monkeypatch):
    """scores=true: after the fold, all_scores.npz next to best.pt, identical to a separate `openstroke scores` run."""
    torch.set_num_threads(1)
    from test_model import _synthetic

    import numpy as np
    import json
    from openstroke.cli import main
    from openstroke.folds import propose
    from openstroke.score_all import read_meta

    data, manifest = _synthetic(tmp_path)
    (data / "folds.json").write_text(json.dumps(propose(manifest, k=2)))
    assert main(["train", f"data={data}", "fold=0", "steps=2", "batch=2", "window=128", "val_batch=2", "workers=0",
                 "device=cpu", "tta=false", f"project={tmp_path / 'runs'}", "model=openstroke2", "dims=16,32",
                 "enc_depths=1,1", "dec_depths=1", "patch=32", "epochs=1", "scores=true", "name=sc"]) == 0
    fold = tmp_path / "runs" / "sc" / "fold0"
    got = fold / "all_scores.npz"
    assert got.exists()
    ref = tmp_path / "ref_scores.npz"
    assert main(["scores", f"--model={fold / 'best.pt'}", f"--data={data}", "--split=all", "--tta=1",
                 f"--out={ref}", "--device=cpu", f"--cache={data.parent / 'cache'}"]) == 0
    with np.load(got) as a, np.load(ref) as b:
        keys = [k for k in a.files if k != "__meta"]
        assert keys and sorted(keys) == sorted(k for k in b.files if k != "__meta")
        for k in keys:
            assert np.array_equal(a[k], b[k]), k
        ma, mb = read_meta(a), read_meta(b)
        assert ma["tta"] == mb["tta"] == 1 and ma["pages"] == mb["pages"]


# ---------------------------------------------------------------- settings that follow the machine
def test_workers_auto_follows_the_machine_and_explicit_values_are_kept():
    from openstroke.engine.trainer import resolve_workers

    assert [resolve_workers("auto", cpus=c, fork=True) for c in (2, 4, 12, 48)] == [2, 4, 10, 16]
    assert resolve_workers("auto", cpus=48, fork=False) == 8 and resolve_workers("auto", 2, cpus=4, fork=True) == 2
    assert resolve_workers(4, cpus=48) == 4 and resolve_workers(0, cpus=48) == 0 and resolve_workers(8, 2, cpus=4) == 2


def test_cpu_limit_of_a_container(tmp_path):
    from openstroke.engine.side_worker import cpus

    free = cpus(str(tmp_path))
    (tmp_path / "cpu.max").write_text("200000 100000\n")
    assert cpus(str(tmp_path)) == min(free, 2)
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cpus(str(tmp_path)) == free


def test_timed_loader_gives_every_batch_and_measures_the_wait():
    import time

    from openstroke.engine.trainer import TimedLoader

    def slow():
        for i in range(3):
            time.sleep(0.02)
            yield i

    class DL(list):
        def __iter__(self):
            return slow()

    t = TimedLoader(DL([0, 1, 2]))
    assert len(t) == 3 and list(t) == [0, 1, 2] and t.wait >= 0.05


def test_grad_ckpt_auto_leaves_more_room_in_fp32():
    from openstroke.models.openstroke51 import resolve_grad_ckpt

    assert resolve_grad_ckpt(16.0, 1, env_val="")[0] == "light"
    assert resolve_grad_ckpt(16.0, 1, env_val="", half=False)[0] == "max"
