"""Verify OpenStroke saves compact training accuracy metadata (date + train_metrics) into .pt checkpoints."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch = pytest.importorskip("torch")
torch.set_num_threads(1)


def _synthetic_page(stem: str, seed: int, n: int = 36):
    from openstroke.data import Page
    from openstroke.features import N_FEATURES

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.5, (n, N_FEATURES)).astype(np.float32)
    xy = rng.uniform(20.0, 180.0, (n, 2)).astype(np.float32)
    pts = rng.uniform(-10.0, 10.0, (n, 16, 2)).astype(np.float16)
    layer = np.zeros(n, dtype=np.int64)
    label = (rng.random(n) > 0.6).astype(np.uint8)
    label[0], label[1] = 1, 0
    length = rng.uniform(5.0, 40.0, n).astype(np.float32)
    index = np.arange(n, dtype=np.int64)
    return Page(stem=stem, mode="hvac", x=x, xy=xy, pts=pts, layer=layer, label=label, length=length, index=index)


def test_trainer_and_strip_save_train_metrics(tmp_path):
    from openstroke.engine.trainer import Trainer
    from openstroke.train import add_args, finalize

    ap = argparse.ArgumentParser()
    add_args(ap)
    cfg = finalize(ap.parse_args([
        "--data", str(tmp_path), "--model", "openstroke2", "--epochs", "2", "--steps", "2",
        "--batch", "1", "--val-batch", "1", "--window", "64", "--patch", "16",
        "--dims", "16,32", "--enc-depths", "1,1", "--dec-depths", "1",
        "--device", "cpu", "--workers", "0", "--tta", "false",
        "--gt-only", "true", "--no-layers", "true", "--seed", "0", "--val-every", "1",
        "--img-pretrained", "false",
    ]))

    fold_out = tmp_path / "fold0"
    Trainer(cfg, log=lambda s: None, say=lambda s: None).run_fold(
        0, 1, [_synthetic_page("train_p1", 1), _synthetic_page("train_p2", 2)], [_synthetic_page("val_p1", 3)], fold_out
    )

    for fname in ("best.pt", "last.pt", "best_deploy.pt", "last_deploy.pt"):
        ck = torch.load(fold_out / fname, map_location="cpu", weights_only=fname.endswith("_deploy.pt"))
        assert isinstance(ck["date"], str)
        tm = ck["train_metrics"]
        assert {"P", "R", "F1", "F2", "F2@0.5", "threshold", "tta", "epochs_trained"} <= set(tm)
        assert tm["epochs_trained"] == 2


def test_resume_after_final_epoch_runs_finish_fold_directly(tmp_path):
    """If finish_fold crashed after epoch N/N (e.g. OOM), resume must skip training and finish val/deploy cleanly."""
    from openstroke.engine.trainer import Trainer
    from openstroke.train import add_args, finalize

    ap = argparse.ArgumentParser()
    add_args(ap)
    cfg = finalize(ap.parse_args([
        "--data", str(tmp_path), "--model", "openstroke2", "--epochs", "2", "--steps", "2",
        "--batch", "1", "--val-batch", "1", "--window", "64", "--patch", "16",
        "--dims", "16,32", "--enc-depths", "1,1", "--dec-depths", "1",
        "--device", "cpu", "--workers", "0", "--tta", "false",
        "--gt-only", "true", "--no-layers", "true", "--seed", "0", "--val-every", "1",
        "--img-pretrained", "false",
    ]))
    fold_out = tmp_path / "fold0"
    train_p = [_synthetic_page("train_p1", 1), _synthetic_page("train_p2", 2)]
    val_p = [_synthetic_page("val_p1", 3)]
    Trainer(cfg, log=lambda s: None, say=lambda s: None).run_fold(0, 1, train_p, val_p, fold_out)

    # Simulate a crash right before finish_fold outputs were written
    for fname in ("result.json", "val_scores.npz", "val_scores_last.npz", "best_deploy.pt", "last_deploy.pt"):
        (fold_out / fname).unlink(missing_ok=True)

    cfg.resume = True
    logs = []
    res = Trainer(cfg, log=logs.append, say=logs.append).run_fold(0, 1, train_p, val_p, fold_out)
    assert res["epochs_trained"] == 2
    assert (fold_out / "result.json").exists()
    assert (fold_out / "val_scores.npz").exists()
    assert (fold_out / "best_deploy.pt").exists()
    assert (fold_out / "last_deploy.pt").exists()
    assert not any(line.startswith("epoch ") for line in logs)
