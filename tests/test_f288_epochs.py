"""F288: per-epoch artifacts for product-metric selection (deploy weights + compact val scores) and their switch."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from openstroke.engine.trainer import SAVE_EPOCHS_ENV, save_epoch_artifacts, save_epochs_on
from openstroke.features import N_FEATURES
from openstroke.models import build, from_config, load_weights


def test_save_epochs_switch(monkeypatch):
    monkeypatch.delenv(SAVE_EPOCHS_ENV, raising=False)
    assert save_epochs_on(SimpleNamespace(select_by="object"))
    assert not save_epochs_on(SimpleNamespace(select_by="stroke"))
    monkeypatch.setenv(SAVE_EPOCHS_ENV, "0")
    assert not save_epochs_on(SimpleNamespace(select_by="object"))
    monkeypatch.setenv(SAVE_EPOCHS_ENV, "1")
    assert save_epochs_on(SimpleNamespace(select_by="stroke"))


def test_save_epoch_artifacts_roundtrip(tmp_path):
    m = build("openstroke48", N_FEATURES, stroke_classes=1, dims=(32, 48, 64), enc_depths=(1, 1, 1), dec_depths=(1, 1),
              img_pretrained=False, img_max_px=128)
    pages = [SimpleNamespace(stem="doc1_p0001", index=np.array([3, 0, 2, 1])), SimpleNamespace(stem="vw_2_p0001", index=np.array([1, 0]))]
    scores = [np.array([0.1, 0.9, 0.5, 0.97], np.float32), np.array([0.2, 0.8], np.float32)]
    gdec = [(np.array([0, -1, 0, 1]), np.array([0, 1]), np.full((2, 8), 0.125)), (np.array([-1, 0]), np.array([0]), np.full((1, 8), 0.125))]
    c = SimpleNamespace(select_by="object", epochs=15)
    save_epoch_artifacts(tmp_path, 6, m, pages, scores, gdec, {"threshold": 0.95, "f2": 0.949}, 0.9038, c, log=lambda *_: None)
    d = tmp_path / "epochs"
    z = np.load(d / "val_ep07.npz", allow_pickle=True)
    assert z["doc1_p0001"].dtype == np.float16 and np.allclose(z["doc1_p0001"], scores[0], atol=1e-3)
    assert z["vw_2_p0001__index"].tolist() == [1, 0] and z["doc1_p0001__ginst"].tolist() == [0, -1, 0, 1]
    meta = json.loads(str(z["__meta"]))
    assert meta["epoch"] == 7 and meta["threshold"] == 0.95
    ck = torch.load(d / "ep07_deploy.pt", map_location="cpu", weights_only=False)
    assert ck["threshold"] == 0.95 and not (d / "ep07.tmp.pt").exists()
    m2 = from_config(ck["config"], weights_follow=True)
    load_weights(m2, ck["model"], new_heads=False)
