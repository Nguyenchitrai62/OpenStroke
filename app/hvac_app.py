"""OpenStroke HVAC test app (OpenStroke28 stroke model): drop a PDF, pick a page, see which strokes the model picks, move the threshold and
watch the selection change at once, then run AI_Takeoff's HVAC logic on the strokes above the threshold and see the objects it builds.

    py -3.12 app/hvac_app.py --model F:\\Downloads\\v28.pt [--port 8765]      (run_app.bat does this and opens the browser)

Steps for a page, the same as training (no augmentation, no layers for the model):
  1. Trích PDF          tools/extract_payload.py with AI_Takeoff's Python (pdf_etl / PyMuPDF stay out of this package)
  2. Đọc nét vẽ         every stroke -> shape, length, direction, colour, width, dash / fill, neighbours (openstroke.features)
  3. Chạy model         one probability per stroke (openstroke.infer.Predictor; the checkpoint says it reads no layers)
The threshold, the colours and the selection are computed in the browser. "Chạy logic HVAC" sends the strokes with p >= threshold to
extract_hvac.detection.run_detection (tools/run_hvac_logic.py), on their own PDF layer or all on one layer, and shows its objects.
Working files live in a temporary folder removed when the app stops. Only standard-library HTTP; no Streamlit.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXTRACTOR = os.environ.get("OPENSTROKE_EXTRACTOR_PYTHON", r"F:\Source_code\AI_Takeoff\BE\.venv\Scripts\python.exe")
HTML = Path(__file__).with_name("hvac_viewer.html")
WORK = Path(tempfile.mkdtemp(prefix="openstroke_hvac_"))
APP = {"pred": None, "info": None, "error": None, "model": None}
DOCS: dict[str, dict] = {}
JOBS: dict[str, dict] = {}
MODEL_LOCK = threading.Lock()  # one page through the model at a time (CPU)
try:
    import orjson as _orjson
except ImportError:
    _orjson = None


class _ExtractorWorker:
    """Persistent AI_Takeoff extractor subprocess: avoids cold PyMuPDF/pdf_etl startup & Windows 11 EcoQoS throttling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._err_tail: deque[str] = deque(maxlen=40)

    def start(self) -> None:
        with self._lock:
            self._ensure()

    def _drain_stderr(self, pipe) -> None:
        try:
            for line in pipe:
                self._err_tail.append(line.rstrip())
        except Exception:
            pass

    def _ensure(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._err_tail.clear()
        self._proc = subprocess.Popen(
            [EXTRACTOR, str(ROOT / "tools" / "extract_payload.py"), "worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(ROOT),
        )
        assert self._proc.stdout is not None
        if self._proc.stderr is not None:
            threading.Thread(target=self._drain_stderr, args=(self._proc.stderr,), daemon=True).start()
        ready = False
        last_line = ""
        for _ in range(32):
            line = self._proc.stdout.readline()
            if not line:
                break
            last_line = line
            if '"ready":true' in line:
                ready = True
                break
        if not ready:
            err = "\n".join(self._err_tail)[-1000:]
            self._close_unlocked()
            raise RuntimeError(f"extract_payload worker failed to start: {last_line!r}\n{err}")
        return self._proc

    def _close_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def call(self, *args) -> dict:
        with self._lock:
            for attempt in range(2):
                proc = self._ensure()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(json.dumps({"args": [str(a) for a in args]}) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise EOFError("extractor worker exited unexpectedly")
                    resp = json.loads(line)
                    if not resp.get("ok"):
                        raise RuntimeError(resp.get("error") or "extract_payload worker error")
                    return resp["res"]
                except (BrokenPipeError, EOFError, OSError):
                    self._close_unlocked()
                    if attempt == 1:
                        raise
            raise RuntimeError("extract_payload worker unavailable")


_EXTRACTOR_WORKER = _ExtractorWorker()


def tool(script: str, *args, timeout: int = 1800) -> dict:
    """A tool run with AI_Takeoff's Python; -> the JSON of its last output line."""
    # Keep long multi-page ``thumbs`` on its own subprocess so it never blocks page-1 extraction in _EXTRACTOR_WORKER.
    if script == "extract_payload.py" and (not args or str(args[0]) != "thumbs"):
        try:
            return _EXTRACTOR_WORKER.call(*args)
        except Exception:
            pass  # safe fallback to one-shot subprocess
    r = subprocess.run([EXTRACTOR, str(ROOT / "tools" / script), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"{script} lỗi ({EXTRACTOR}):\n" + (r.stderr or r.stdout)[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def ghost_strokes(attrs) -> np.ndarray:
    """Shapes whose outline is white: invisible on the page (CAD text masks / wipeouts are white filled triangles whose shared edge
    would show as a diagonal if drawn in grey). The view draws them only when the model picks them."""
    rgb = np.asarray(attrs["stroke_rgb"], float).reshape(len(attrs["width"]), -1)
    return np.all(np.nan_to_num(rgb, nan=0.0) >= 0.95, axis=1)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def load_model(path: str, threads: int) -> None:
    try:
        import psutil
        import torch

        from openstroke.infer import Predictor
        torch.set_flush_denormal(True)
        workers = 2 if psutil.virtual_memory().available >= 12 * 2**30 else 1
        pred = Predictor(path, threads=threads, workers=workers)
        info = pred.describe()
        stroke_classes = int(pred.config.get("stroke_classes", 1) or 1)
        raw_names = info.get("class_names")
        if raw_names:
            class_names = [str(c) for c in raw_names]
        elif stroke_classes > 1:
            class_names = ["other"] + [f"class_{c}" for c in range(1, stroke_classes)]
        else:
            class_names = []
        is_multiclass = stroke_classes > 1 or len(class_names) > 1
        is_obj = bool(pred.config.get("group_head"))
        info["no_layers"] = bool(pred.config.get("no_layers"))
        info["is_object_model"] = is_obj
        info["stroke_classes"] = stroke_classes
        info["class_names"] = class_names or None
        info["is_multiclass"] = is_multiclass
        info["model_kind"] = (
            "multiclass" if is_multiclass else ("object" if is_obj else "stroke")
        )
        APP.setdefault("post_system", "none")
        APP["warming"] = True
        t0 = time.time()
        rng = np.random.default_rng(0)  # warm-up: the first page through the model pays for allocations / thread pools, not the user's
        xy = rng.uniform(0, 500, (400, 4))
        pred.predict_payload({"shapes": [{"items": [["l", [a, b], [c, d]]], "type": "s", "color": [0, 0, 0], "width": 0.3, "layer": "0",
                                          "rect": [min(a, c), min(b, d), max(a, c), max(b, d)]} for a, b, c, d in xy],
                              "document_metadata": {"page_width": 500.0, "page_height": 500.0}},
                             mode=pred.default_mode, tta=1)
        if pred.device.type == "cuda":   # A1-size page: CUDA context, cuBLAS / cuDNN handles, kernels, allocator (not the user's page)
            pred.warmup()
        info["runtime"] = pred.runtime
        info["warmup_s"] = round(time.time() - t0, 1)
        APP.update(pred=pred, info=info, model=path, warming=False)
    except Exception as e:  # shown in the page
        APP["error"] = f"Không nạp được model {path}: {type(e).__name__}: {e}"


# ------------------------------------------------------------------ page runs
STEP_NAMES_OBJECT = (("pdf", "Trích PDF"), ("features", "Tiền xử lý"), ("model", "Chạy model"), ("post", "Hậu kỳ"))
STEP_NAMES_STROKE = (("pdf", "Trích PDF"), ("features", "Tiền xử lý"), ("model", "Chạy model"), ("post", "Hậu kỳ"))
STEP_NAMES = STEP_NAMES_STROKE
# Best post-processing for stroke-only models (no PDF layer: layer_1 style + shape refine + closed faces v2)
POST_DEFAULT = {"how": "style", "thr": 0.05, "refine": True, "faces": True, "must": False}


def _step_names() -> tuple[tuple[str, str], ...]:
    info = APP.get("info") or {}
    return STEP_NAMES_OBJECT if info.get("is_object_model") else STEP_NAMES_STROKE


def post_defaults() -> dict:
    """Default threshold from user override or checkpoint; post-processing system starts at ``none`` until chosen."""
    info = APP.get("info") or {}
    thr = APP.get("post_thr")
    if thr is None:
        thr = info.get("threshold")
    sys_name = APP.get("post_system") or "none"
    return {**POST_DEFAULT, "thr": round(float(thr), 2) if thr is not None else POST_DEFAULT["thr"], "system": sys_name}
# faces: closed regions of the strokes p >= 0.3 named by a classifier, added where the logic left nothing (openstroke.hvac_faces, F151)
FACES_MODEL = Path(os.environ.get("OPENSTROKE_FACES_MODEL", ROOT / "models" / "hvac_faces.joblib"))
_FACES = {}


def faces_classifier():
    """The face classifier (tools/fit_hvac_faces.py), loaded once; None when the file is missing (the step is then skipped)."""
    if "clf" not in _FACES:
        from openstroke.hvac_faces import load_classifier
        _FACES["clf"] = load_classifier(FACES_MODEL) if FACES_MODEL.exists() else None
    return _FACES["clf"]
LAYER_MEAN = 0.1


def new_job(doc: dict, page: int) -> dict:
    """The job of a page (made once per page; queued, not started: the PDF's queue thread runs the pages one after another)."""
    with doc["lock"]:
        if page in doc["jobs"]:
            return JOBS[doc["jobs"][page]]
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "doc": doc["id"], "page": page, "t0": None, "error": None, "done": False, "started": False,
               "steps": [{"key": k, "name": n, "state": "wait", "seconds": None, "detail": ""} for k, n in _step_names()]}
        JOBS[jid] = job
        doc["jobs"][page] = jid
        return job


def want(doc: dict, page: int) -> dict:
    """The user opened this page: it runs next (after the page now in the model)."""
    job = new_job(doc, page)
    with doc["lock"]:
        if not job["started"]:
            doc["order"] = [page] + [x for x in doc["order"] if x != page]
    return job


def run_queue(doc: dict) -> None:
    """Every page of the PDF in turn (page 1 first, a page the user opens jumps the line), then its preview image."""
    while True:
        with doc["lock"]:
            if not doc["order"]:
                return
            page = doc["order"].pop(0)
        job = new_job(doc, page)
        if job["started"]:
            continue
        job["started"], job["t0"] = True, time.time()
        run_page(job, doc)
        if job["done"]:
            try:
                job["preview"] = tool("extract_payload.py", "preview", doc["pdf"], page, timeout=300)["png"]
            except Exception:  # noqa: BLE001  (the page still shows, without the picture underneath)
                pass


def step(job: dict, key: str, detail: str = "") -> None:
    now = time.time()
    for s in job["steps"]:
        if s["state"] == "run" and s["key"] != key:
            s["state"], s["seconds"] = "done", round(now - s["t"], 1)
        if s["key"] == key:
            if s["state"] != "run":
                s["state"], s["t"] = "run", now
            s["detail"] = detail


def _dumps_json(obj) -> bytes:
    return _orjson.dumps(obj) if _orjson is not None else json.dumps(obj).encode("utf-8")


def run_page(job: dict, doc: dict) -> None:
    try:
        while APP.get("pred") is None or APP.get("warming"):   # a PDF dropped while the model still loads waits for it
            if APP.get("error"):
                raise RuntimeError(APP["error"])
            step(job, "pdf", "chờ model nạp xong")
            time.sleep(0.5)
        for s, (_, name) in zip(job["steps"], _step_names()):
            s["name"] = name
        pfile = Path(doc["dir"]) / f"page-{job['page']:04d}.json"
        step(job, "pdf")
        if not pfile.exists():
            extra_args = ("--no-layers",) if (APP.get("info") or {}).get("no_layers") else ()
            tool("extract_payload.py", "page", doc["pdf"], job["page"], pfile, *extra_args)
        from openstroke.sources import load_payload
        payload = load_payload(pfile)
        app_info = APP.get("info") or {}
        pred = APP["pred"]
        step(job, "features", "chờ model rảnh" if MODEL_LOCK.locked() else "")
        with MODEL_LOCK:
            def on_stage(name, done, total):
                step(job, name, f"{done} / {total} cửa sổ" if total else "")
            out = pred.predict_payload(payload, mode=pred.default_mode, tta=1, on_stage=on_stage)
        info = out["info"]
        seg = info["segments"]
        xy = seg.seg.reshape(-1, 2)
        lo = xy.min(axis=0) if len(xy) else np.zeros(2)
        span = np.maximum((xy.max(axis=0) - lo) if len(xy) else np.ones(2), 1e-6)
        q = np.round((xy - lo) / span * 65535).astype(np.uint16)
        attrs = info["attrs"]
        cls_prob = out.get("cls_prob")
        class_names = list(out.get("class_names") or app_info.get("class_names") or [])
        mc_extra: dict = {}
        if cls_prob is not None and np.asarray(cls_prob).ndim == 2 and cls_prob.shape[1] >= 2:
            cp = np.asarray(cls_prob, np.float32)
            cnames = class_names if len(class_names) == cp.shape[1] else ["other"] + [f"class_{c}" for c in range(1, cp.shape[1])]
            fg_cls = (1 + np.argmax(cp[:, 1:], axis=1)).astype(np.uint8)
            mc_extra = {
                "class_names": cnames,
                "fgcls": b64(fg_cls),
                "cprob": [b64(np.round(np.clip(cp[:, c], 0.0, 1.0) * 255).astype(np.uint8)) for c in range(1, cp.shape[1])],
            }
        step(job, "post")
        job["data"] = {"payload": str(pfile), "prob": out["prob"], "cls_prob": cls_prob, "class_names": class_names or None,
                       "oprob": out.get("oprob"), "edges": out.get("edges"),
                       "group_objects": out.get("group_objects"), "segs": seg, "attrs": attrs,
                       "parent_index": info.get("parent_index"),
                       "length": info["length"].astype(np.float64)}
        raw_res = {
            "id": job["id"], "file": doc["name"], "page": job["page"], "pages": doc["pages"], "w": info["width"], "h": info["height"],
            "n": int(info["shapes"]), "m": int(len(seg.seg)), "kept": out["kept"], "lo": lo.tolist(), "span": span.tolist(),
            "seg": b64(q), "off": b64(seg.shape_offsets.astype(np.int32)), "prob": b64(np.round(out["prob"] * 255).astype(np.uint8)),
            "len": b64(info["length"].astype(np.float32)), "layer": b64(attrs["layer_id"].astype(np.int32)),
            "ghost": b64(ghost_strokes(attrs).astype(np.uint8)),
            "layers": [str(n) for n in attrs["layer_names"]], "seconds": {s["key"]: s["seconds"] for s in job["steps"]},
            "total_s": None, **mc_extra}
        # Pre-serialize raw JSON BEFORE CPU-bound post-processing so the browser can pull raw strokes in <10ms
        # via a GIL-free socket write without waiting for post-processing to finish.
        job["raw_bytes"] = _dumps_json(raw_res)
        job["result"] = raw_res
        pd = post_defaults()
        if pd["system"] != "none":
            time.sleep(0.22)   # let polling HTTP thread grab /api/job + raw_bytes before CPU-bound postproc starts
        try:
            logic_res = run_logic(job, pd["thr"], system=pd["system"])
        except Exception as e:  # noqa: BLE001  (the model result still shows; the logic error is reported with it)
            logic_res = {"error": f"{type(e).__name__}: {e}"}
        step(job, "_end")
        secs = {s["key"]: s["seconds"] for s in job["steps"]}
        tot_s = round(time.time() - job["t0"], 1)
        job["result"]["logic"] = logic_res
        job["result"]["seconds"] = secs
        job["result"]["total_s"] = tot_s
        job["logic_bytes"] = _dumps_json({"id": job["id"], "logic": logic_res, "seconds": secs, "total_s": tot_s})
        job["done"] = True
    except Exception as e:  # noqa: BLE001
        job["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        for s in job["steps"]:
            if s["state"] == "run":
                s["state"] = "fail"


CLIP_PT = 1.0   # F180: the selected object's strokes are drawn only this far outside its outline (an object ends at its corners)


def _grown_many(verts_list: list) -> list[list]:
    """Batch version of ``_grown``: vectorized Shapely buffers over all objects in one C pass."""
    import shapely

    out: list[list] = [[] for _ in verts_list]
    idx, polys = [], []
    for i, v in enumerate(verts_list):
        if len(v or []) >= 3:
            idx.append(i)
            polys.append(shapely.Polygon(np.asarray(v, float)))
    if not polys:
        return out
    arr = shapely.buffer(shapely.buffer(np.asarray(polys, dtype=object), 0.0, quad_segs=16), CLIP_PT, quad_segs=16, join_style="mitre", mitre_limit=3.0)
    for i, g in zip(idx, arr):
        if g.is_empty:
            continue
        if g.geom_type != "Polygon":
            g = max(shapely.get_parts(g), key=lambda q: q.area)
        out[i] = np.round(np.asarray(g.exterior.coords)[:-1], 1).tolist()
    return out


def _grown(v) -> list:
    """The object's outline grown by CLIP_PT (mitred corners): the viewer clips the selected object's strokes to it."""
    return _grown_many([v])[0]


def run_logic(job: dict, thr: float, how: str = "style", refine_shapes: bool = True, faces: bool = True, legacy: bool = False,
              must: bool = False, system: str | None = None) -> dict:
    """Run user-selected post-processing pipeline on the raw stroke predictions of the page.

    ``system`` chooses the discipline pipeline independently of the model's raw classes:
      - ``"fire"`` / ``"plumbing"``: layer-free ``decode_fire_network`` (class-tagged 2-vertex pipe Lines + Elbow/Tee/Cross
        fittings; gap 12 pt for FIRE, 20 pt for PLUMBING; closed zero-leaf frame pruning when ``branch`` class exists).
      - ``"hvac"``: 6-class HVAC closed faces (+ neural GroupClsHead when present, else AI_Takeoff HVAC logic + refine + faces).
      - ``"none"``: skip post-processing (raw stroke classes only).
    """
    d = job["data"]
    eff_sys = str(system or APP.get("post_system") or "none").strip().lower()
    if eff_sys == "none":
        return {
            "kind": "none",
            "system": "none",
            "thr": thr,
            "selected": int((d["prob"] >= thr).sum()),
            "objects": 0,
            "fittings_count": 0,
            "counts": {},
            "lengths": {},
            "classes": list(d.get("class_names") or ["other"]),
            "cls": b64(np.zeros(len(d["prob"]), dtype=np.int8)),
            "inst": b64(np.full(len(d["prob"]), -1, dtype=np.int32)),
            "lines": [],
            "fittings": [],
            "polys": [],
            "seconds": 0.0,
        }
    if eff_sys in ("fire", "plumbing"):
        from openstroke.line_decoder import decode_fire_network

        t0 = time.time()
        sel = np.flatnonzero(d["prob"] >= thr)
        dec = decode_fire_network(
            d["segs"], d["prob"], d.get("cls_prob"), d["length"],
            thr=thr, class_names=d.get("class_names"), mode=eff_sys, attrs=d.get("attrs"),
        )
        lines_out = [
            {
                "c": ln["pipe_class"],
                "name": ln["shape_name"],
                "len": ln["length"],
                "score": ln["score"],
                "n": len(ln["members"]),
                "v": [[round(float(x), 1), round(float(y), 1)] for x, y in ln["vertices"]],
            }
            for ln in dec["lines"]
        ]
        fittings_out = [
            {
                "c": ft["shape_name"],
                "pipe": ft.get("pipe_class") or "pipe",
                "xy": [round(float(ft["point"][0]), 1), round(float(ft["point"][1]), 1)],
            }
            for ft in dec["fittings"]
        ]
        return {
            "kind": "line",
            "system": eff_sys,
            "thr": thr,
            "how": f"{eff_sys}_lines",
            "selected": int(len(sel)),
            "objects": len(lines_out),
            "fittings_count": len(fittings_out),
            "dropped_loops": int(dec["dropped_loops"]),
            "counts": dec["counts"],
            "lengths": dec["lengths"],
            "classes": list(dec["classes"]),
            "cls": b64(dec["cls"].astype(np.int8)),
            "inst": b64(dec["inst"].astype(np.int32)),
            "lines": lines_out,
            "fittings": fittings_out,
            "polys": [],
            "seconds": round(time.time() - t0, 2),
        }

    from openstroke.objects import HVAC_CLASSES, assign_objects
    from openstroke.relabel import object_strokes

    doc = DOCS[job["doc"]]
    if d.get("group_objects") is not None and how not in ("layers", "real") and not legacy:
        from openstroke.hvac_faces import detect_inner_mieng_gio, faces_first_hybrid, hybrid_group_objects, segment_objects
        from openstroke.objects import class_of

        t0 = time.time()
        sel = np.flatnonzero(d["prob"] >= thr)
        clf = faces_classifier() if faces else None
        seg_extra = {}
        if clf is not None:
            ops = np.asarray(d["attrs"]["op_counts"])
            objects, cls, inst = faces_first_hybrid(
                d["segs"], d["prob"], ops[:, 1] > 0, d["length"], *clf, d["group_objects"], thr=thr, attrs=d["attrs"]
            )
            sobj = segment_objects(objects, d["segs"], d["prob"] >= thr)
            ocls = np.asarray([class_of(o.get("shape_name")) or 0 for o in objects] + [0], np.int64)
            seg_extra = {"sinst": b64(sobj.astype(np.int32)), "scls": b64(np.where(sobj >= 0, ocls[sobj], 0).astype(np.int8))}
            how_used, e2e = "faces_hybrid", False
        else:
            objects, cls, inst = hybrid_group_objects(
                d["segs"], d["prob"], d["length"], d["group_objects"], face_objects=None, thr=thr
            )
            dampers = detect_inner_mieng_gio(objects, d["segs"], attrs=d["attrs"])
            if dampers:
                objects = list(objects) + dampers
            how_used, e2e = "end2end", True

        counts, polys = {}, []
        grown = _grown_many([o.get("vertices") or [] for o in objects])
        for o, gv in zip(objects, grown):
            k = class_of(o.get("shape_name"))
            n = HVAC_CLASSES[k] if k else f"khác: {o.get('shape_name')}"
            counts[n] = counts.get(n, 0) + 1
            v = o.get("vertices") or []
            polys.append({"c": HVAC_CLASSES[k] if k else "khác", "name": o.get("shape_name"), "score": o.get("score"),
                          "refined": o.get("refined"),
                          "v": np.round(np.asarray(v, float), 1).tolist() if len(v) >= 3 else [], "g": gv})
        return {"system": "hvac", "thr": thr, "how": how_used, "refine": False, "faces": clf is not None, "legacy": False, "logic_objects": 0,
                "dropped": 0, "added_faces": len(objects) if clf is not None else 0, "fixed": {}, "end2end": e2e,
                "selected": int(len(sel)), "objects": len(objects), "texts": 0, "counts": counts,
                "classes": list(HVAC_CLASSES), "cls": b64(cls.astype(np.int8)), "inst": b64(inst.astype(np.int32)),
                "polys": polys, **seg_extra, "seconds": round(time.time() - t0, 2)}

    if how == "layers":
        names = np.array([str(x) for x in d["attrs"]["layer_names"]])[d["attrs"]["layer_id"]]
        uniq, inv = np.unique(names, return_inverse=True)
        mean = np.bincount(inv, d["prob"] * d["length"], len(uniq)) / np.maximum(np.bincount(inv, d["length"], len(uniq)), 1e-9)
        chosen = [str(x) for x in uniq[(mean >= LAYER_MEAN) & (uniq != "")]]
        sel = np.flatnonzero(np.isin(names, chosen))
        spec = {"layers": chosen, "stray": []}
        thr = LAYER_MEAN
    else:
        sel = np.flatnonzero(d["prob"] >= thr)
        pidx = d.get("parent_index")
        raw_sel = np.unique(pidx[sel]) if (pidx is not None and len(pidx) == len(d["prob"])) else sel
        spec = {"selected": raw_sel.tolist(), "how": how}
    key = f"{job['page']}_{how}_{thr:.2f}"
    choice = Path(doc["dir"]) / f"choice_{key}.json"
    out = Path(doc["dir"]) / f"logic_{key}.json"
    t0 = time.time()
    if not out.exists():
        choice.write_text(json.dumps(spec), encoding="utf-8")
        tool("run_hvac_logic.py", d["payload"], choice, doc["pdf"], job["page"], out)
    res = json.loads(out.read_text(encoding="utf-8"))
    objects = res["objects"]
    n_logic = len(objects)
    if refine_shapes:   # shape rules: thin "ducts" -> Chân rẽ, arc-less elbows -> Elbow vuông, small square "ducts" (symbol boxes) out
        from openstroke.hvac_refine import refine
        objects = refine(objects, d["segs"], d["attrs"], d["prob"], thr if how != "layers" else 0.05)
    n_refined = len(objects)
    clf = faces_classifier() if faces else None
    if clf is not None:   # closed regions the logic missed (Viewer / NOCOLOR-style drawings, F151)
        from openstroke.hvac_faces import PICK_THR, post_objects
        ops = np.asarray(d["attrs"]["op_counts"])
        # the logic's objects stay; faces of the strokes the model is sure of (p >= max(thr, 0.3): strokes below 0.3 cut ducts into
        # pieces, F153) are added where the logic left nothing, and every closed region of picked strokes nothing covers becomes one
        # user 2026-11-16 (F156): 1) closed regions inside one item, 2) smallest closed regions of end-touching strokes, 3) the
        # logic for the strokes left; every closed region of picked strokes is an object. legacy=True: the logic first (F151 / F152)
        objects = post_objects(objects, d["segs"], d["prob"], ops[:, 1] > 0, *clf, thr=max(thr, PICK_THR),
                               order="logic" if legacy else "items", graph=not legacy, must=must and not legacy,   # F172: off by default (closed noise regions became objects)
                               stroke_cls=d.get("oprob"), edges=d.get("edges"))   # OpenStroke29 checkpoints name regions by their strokes' classes
    mask = object_strokes("hvac", objects, d["segs"], d["attrs"], d["length"]) if objects else np.zeros(len(d["prob"]), bool)
    cls, inst, _ = assign_objects(d["segs"], objects, mask, by_edge=True)   # F180: an object's strokes end at its corners
    seg_extra = {}
    if clf is not None and not legacy:   # per segment (F156): an item drawing two objects shows two
        from openstroke.hvac_faces import segment_objects
        sobj = segment_objects(objects, d["segs"], d["prob"] >= thr)
        from openstroke.objects import class_of as _co
        ocls = np.asarray([_co(o.get("shape_name")) or (HVAC_CLASSES.index("Tee") if str(o.get("shape_name", "")).startswith("Tee") else 0)
                           for o in objects] + [0], np.int64)
        seg_extra = {"sinst": b64(sobj.astype(np.int32)), "scls": b64(np.where(sobj >= 0, ocls[sobj], 0).astype(np.int8))}
    from openstroke.objects import class_of
    counts, polys = {}, []
    grown = _grown_many([o.get("vertices") or [] for o in objects])
    for o, gv in zip(objects, grown):
        k = class_of(o.get("shape_name"))
        n = HVAC_CLASSES[k] if k else f"khác: {o.get('shape_name')}"
        counts[n] = counts.get(n, 0) + 1
        v = o.get("vertices") or []   # one entry per object, same index as inst (an object without a polygon keeps an empty one)
        polys.append({"c": HVAC_CLASSES[k] if k else "khác", "name": o.get("shape_name"), "refined": o.get("refined"),
                      "v": np.round(np.asarray(v, float), 1).tolist() if len(v) >= 3 else [], "g": gv})
    fixed = {}
    for o in objects:
        if o.get("refined"):
            fixed[o["refined"]] = fixed.get(o["refined"], 0) + 1
    return {"system": "hvac", "thr": thr, "how": how, "refine": bool(refine_shapes), "faces": clf is not None, "legacy": bool(legacy), "logic_objects": n_logic,
            "dropped": n_logic - n_refined, "added_faces": len(objects) - n_refined, "fixed": fixed,
            "selected": int(len(sel)), "objects": len(objects), "texts": res.get("texts", 0), "counts": counts,
            "classes": list(HVAC_CLASSES), "cls": b64(cls.astype(np.int8)), "inst": b64(inst.astype(np.int32)), "polys": polys, **seg_extra,
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet console
        return

    def send_raw_json(self, body: bytes, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_raw_json(_dumps_json(obj), code=code)

    def body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                body = HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/model":
                ready = APP.get("pred") is not None and not APP.get("warming")
                self.send_json({"model": APP["model"], "info": APP["info"] if ready else None, "error": APP["error"], "post": post_defaults(),
                                "loading": not ready and APP["error"] is None})
            elif u.path == "/api/thumbs":
                doc = DOCS[q["doc"]]
                if "thumbs" not in doc:
                    out = Path(doc["dir"]) / "thumbs"
                    tool("extract_payload.py", "thumbs", doc["pdf"], out, timeout=120)
                    doc["thumbs"] = [{"page": i, "w": round(w), "h": round(h),
                                      "img": base64.b64encode((out / f"page-{i:04d}.jpg").read_bytes()).decode() if (out / f"page-{i:04d}.jpg").exists() else None}
                                     for i, (w, h) in enumerate(doc["sizes"], 1)]
                self.send_json(doc["thumbs"])
            elif u.path == "/api/doc":
                doc = DOCS[q["doc"]]
                st = {}
                for page in range(1, doc["pages"] + 1):
                    j = JOBS.get(doc["jobs"].get(page, ""))
                    st[page] = "done" if j and j["done"] else "error" if j and j["error"] else "run" if j and j["started"] else "wait"
                self.send_json({"pages": st})
            elif u.path == "/api/job":
                job = JOBS[q["id"]]
                el = round(time.time() - job["t0"], 1) if job["t0"] else 0.0
                self.send_json({"steps": [{k: s[k] for k in ("name", "state", "seconds", "detail")} for s in job["steps"]], "elapsed": el,
                                "done": job["done"], "error": job["error"], "queued": not job["started"],
                                "raw": job.get("result") is not None})   # the model result can be shown before the post-processing ends
            elif u.path == "/api/result":
                job = JOBS[q["id"]]
                if q.get("raw") == "1" and job.get("raw_bytes") is not None:
                    self.send_raw_json(job["raw_bytes"])
                elif not job["done"] and job.get("raw_bytes") is not None:
                    self.send_raw_json(job["raw_bytes"])
                else:
                    self.send_json(job["result"])
            elif u.path == "/api/logic_result":
                job = JOBS[q["id"]]
                if job.get("logic_bytes") is not None:
                    self.send_raw_json(job["logic_bytes"])
                else:
                    r = job.get("result") or {}
                    self.send_json({"id": job["id"], "logic": r.get("logic"), "seconds": r.get("seconds"), "total_s": r.get("total_s")})
            elif u.path == "/api/preview":
                job = JOBS[q["id"]]
                if "preview" not in job:
                    job["preview"] = tool("extract_payload.py", "preview", DOCS[job["doc"]]["pdf"], job["page"], timeout=300)["png"]
                self.send_json({"png": job["preview"]})
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/pdf":
                if q.get("system"):
                    APP["post_system"] = str(q["system"]).strip().lower()
                if q.get("thr"):
                    try:
                        APP["post_thr"] = round(max(0.01, min(0.99, float(q["thr"]))), 2)
                    except ValueError:
                        pass
                data = self.body()
                did = uuid.uuid4().hex[:10]
                d = WORK / did
                d.mkdir(parents=True)
                pdf = d / "file.pdf"
                pdf.write_bytes(data)
                info = tool("extract_payload.py", "info", pdf, timeout=300)
                doc = DOCS[did] = {"id": did, "dir": str(d), "pdf": str(pdf), "name": q.get("name") or "file.pdf", "pages": info["pages"],
                                   "sizes": info["sizes"], "jobs": {}, "order": list(range(1, info["pages"] + 1)), "lock": threading.Lock()}
                threading.Thread(target=run_queue, args=(doc,), daemon=True).start()   # all pages, in the background, right away
                self.send_json({"doc": did, "name": doc["name"], "pages": info["pages"]})
            elif u.path == "/api/run":
                a = json.loads(self.body() or b"{}")
                if APP["error"]:
                    raise RuntimeError(APP["error"])
                if a.get("system"):
                    APP["post_system"] = str(a["system"]).strip().lower()
                if a.get("thr") is not None:
                    APP["post_thr"] = round(max(0.01, min(0.99, float(a["thr"]))), 2)
                doc = DOCS[a["doc"]]
                job = want(doc, max(1, min(int(a["page"]), doc["pages"])))
                self.send_json({"job": job["id"]})
            elif u.path == "/api/logic":
                a = json.loads(self.body() or b"{}")
                job = JOBS[a["job"]]
                sys_arg = a.get("system")
                if sys_arg:
                    APP["post_system"] = str(sys_arg).strip().lower()
                thr_val = round(float(a["thr"]), 2)
                APP["post_thr"] = thr_val
                logic_res = run_logic(job, thr_val, system=sys_arg)
                job["result"]["logic"] = logic_res
                job["logic_bytes"] = _dumps_json({
                    "id": job["id"],
                    "logic": logic_res,
                    "seconds": job["result"].get("seconds"),
                    "total_s": job["result"].get("total_s"),
                })
                self.send_json(logic_res)
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # a cmd window's code page cannot print Vietnamese: never crash on a message
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("OPENSTROKE_MODEL", ""))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    model = a.model.strip().strip('"')
    if not model or not Path(model).exists():
        print(f"Không thấy model: {model!r}. Sửa MODEL= trong run_app.bat hoặc kéo thả file .pt vào run_app.bat.")
        return 1
    if not Path(EXTRACTOR).exists():
        print(f"Không thấy Python của AI_Takeoff ({EXTRACTOR}); đặt OPENSTROKE_EXTRACTOR_PYTHON trỏ tới python có pdf_etl.")
        return 1
    threads = max(1, (os.cpu_count() or 2) // 2)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    try:
        from openstroke.infer import _configure_cpu_runtime

        _configure_cpu_runtime()
    except Exception:
        pass
    threading.Thread(target=lambda: _EXTRACTOR_WORKER.start(), daemon=True).start()
    threading.Thread(target=load_model, args=(model, threads), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"OpenStroke Viewer: {url}  (model {model}; Ctrl+C để dừng)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _EXTRACTOR_WORKER.close()
        srv.server_close()
        shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
