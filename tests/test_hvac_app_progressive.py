"""Tests for progressive raw-first streaming in app/hvac_app.py + app/hvac_viewer.html."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import hvac_app  # noqa: E402
from openstroke.geometry import PageSegments  # noqa: E402


def test_raw_result_streams_before_postproc_completes(monkeypatch, tmp_path):
    """Verify raw model JSON is served immediately via /api/result&raw=1 while slow post-processing runs,
    and /api/logic_result delivers post-processing (with system='hvac') once done."""
    post_gate = threading.Event()
    post_entered = threading.Event()

    class _DummyPred:
        default_mode = "hvac"
        config = {"no_layers": True, "group_head": False}

        def predict_payload(self, payload, mode="hvac", tta=1, on_stage=None):
            if on_stage:
                on_stage("features", 0, 0)
                on_stage("model", 1, 1)
            seg = np.array([[0.0, 0.0, 100.0, 0.0], [100.0, 0.0, 100.0, 20.0]], dtype=np.float32)
            segs = PageSegments(seg=seg, owner=np.array([0, 1], np.int64), shape_offsets=np.array([0, 1, 2], np.int64))
            attrs = {
                "layer_id": np.array([0, 0], np.int32),
                "layer_names": np.array(["0"]),
                "stroke_rgb": np.zeros((2, 3), np.float32),
                "width": np.array([0.5, 0.5], np.float32),
                "op_counts": np.array([[1, 0, 0, 0], [1, 0, 0, 0]], np.int32),
            }
            return {
                "prob": np.array([0.92, 0.88], np.float32),
                "kept": 2,
                "info": {"segments": segs, "attrs": attrs, "length": np.array([100.0, 20.0], np.float32), "shapes": 2, "width": 200.0, "height": 100.0},
            }

    def _slow_logic(job, thr, **kw):
        post_entered.set()
        post_gate.wait(timeout=5.0)
        return {
            "system": "hvac",
            "thr": thr,
            "objects": 1,
            "counts": {"Duct": 1},
            "classes": ["other", "Duct"],
            "cls": hvac_app.b64(np.array([1, 1], np.int8)),
            "inst": hvac_app.b64(np.array([0, 0], np.int32)),
            "polys": [{"c": "Duct", "name": "Duct", "v": [[0, 0], [100, 0], [100, 20], [0, 20]], "g": []}],
            "seconds": 0.5,
        }

    pfile = tmp_path / "page-0001.json"
    pfile.write_text(json.dumps({"shapes": [], "document_metadata": {"page_width": 200.0, "page_height": 100.0}}), encoding="utf-8")

    monkeypatch.setitem(hvac_app.APP, "pred", _DummyPred())
    monkeypatch.setitem(hvac_app.APP, "info", {"no_layers": True, "is_object_model": False})
    monkeypatch.setitem(hvac_app.APP, "warming", False)
    monkeypatch.setitem(hvac_app.APP, "error", None)
    monkeypatch.setitem(hvac_app.APP, "post_system", "hvac")
    monkeypatch.setattr(hvac_app, "run_logic", _slow_logic)

    doc_id = "testdoc01"
    doc = {
        "id": doc_id,
        "dir": str(tmp_path),
        "pdf": str(tmp_path / "dummy.pdf"),
        "name": "dummy.pdf",
        "pages": 1,
        "sizes": [(200.0, 100.0)],
        "jobs": {},
        "order": [],
        "lock": threading.Lock(),
    }
    monkeypatch.setitem(hvac_app.DOCS, doc_id, doc)
    job = hvac_app.new_job(doc, 1)
    job["started"] = True
    job["t0"] = time.time()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), hvac_app.Handler)
    port = srv.server_address[1]
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    worker_t = threading.Thread(target=hvac_app.run_page, args=(job, doc), daemon=True)
    worker_t.start()

    try:
        assert post_entered.wait(timeout=5.0), "run_page did not enter post-processing stage"

        # 1) While postproc is BLOCKED, /api/job MUST already report raw=True, done=False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/job?id={job['id']}", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["raw"] is True
        assert st["done"] is False

        # 2) /api/result?raw=1 MUST immediately return the raw strokes WITHOUT waiting for postproc
        t0 = time.perf_counter()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/result?id={job['id']}&raw=1", timeout=5) as r:
            raw_res = json.loads(r.read().decode("utf-8"))
        assert time.perf_counter() - t0 < 1.0
        assert raw_res["n"] == 2
        assert "prob" in raw_res and "seg" in raw_res
        assert "logic" not in raw_res

        # 3) Release postproc -> /api/job reports done=True and /api/logic_result returns system='hvac'
        post_gate.set()
        worker_t.join(timeout=5.0)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/job?id={job['id']}", timeout=5) as r:
            st2 = json.loads(r.read().decode("utf-8"))
        assert st2["done"] is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/logic_result?id={job['id']}", timeout=5) as r:
            lr = json.loads(r.read().decode("utf-8"))
        assert lr["id"] == job["id"]
        assert lr["logic"]["system"] == "hvac"
        assert lr["logic"]["objects"] == 1
        assert "seg" not in lr  # lightweight payload, no 30MB stroke resend!
    finally:
        post_gate.set()
        srv.shutdown()
        srv.server_close()


def test_hvac_viewer_html_progressive_hooks():
    """Verify hvac_viewer.html contains the progressive raw-first hooks and balanced script tags."""
    html = (ROOT / "app" / "hvac_viewer.html").read_text(encoding="utf-8")
    assert "/api/result?id=' + job + '&raw=1'" in html
    assert "/api/logic_result?id=' + job" in html
    assert "const hasPostReady = () =>" in html
    assert "const effMode = (mode === 'post' && !hasPostReady()) ? 'raw' : mode;" in html
    assert html.count("<script>") == 1 and html.count("</script>") == 1
