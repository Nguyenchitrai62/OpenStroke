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
    n = len(attrs["width"])
    rgb = np.asarray(attrs["stroke_rgb"], float)
    if n == 0 or rgb.size == 0:  # blank page (no vector shapes): reshape(0, -1) is ambiguous in numpy
        return np.zeros(n, bool)
    rgb = rgb.reshape(n, -1)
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
        obj_classes = int(pred.config.get("obj_classes", 0) or 0)
        raw_obj_names = info.get("obj_class_names") or pred.config.get("obj_class_names")
        obj_class_names = [str(c) for c in raw_obj_names] if raw_obj_names else (
            (["other"] + [f"obj_{c}" for c in range(1, obj_classes)]) if obj_classes >= 2 else []
        )
        is_v69_poly = bool(pred.config.get("poly_v69"))
        is_v68_poly = bool(pred.config.get("poly_v68")) or is_v69_poly
        is_v67_obj = bool(pred.config.get("obj_v67")) and obj_classes >= 2 and not is_v68_poly
        is_obj = bool(pred.config.get("group_head")) or is_v67_obj or is_v68_poly
        info["no_layers"] = bool(pred.config.get("no_layers"))
        info["is_object_model"] = is_obj
        info["is_v69_poly"] = is_v69_poly
        info["is_v68_poly"] = is_v68_poly
        info["is_v67_obj"] = is_v67_obj
        info["obj_classes"] = obj_classes
        info["obj_class_names"] = obj_class_names or None
        info["facing_links"] = bool(pred.config.get("facing_links"))
        info["stroke_classes"] = stroke_classes
        info["class_names"] = class_names or None
        info["is_multiclass"] = is_multiclass
        info["model_kind"] = (
            "multiclass" if is_multiclass else ("e2e_v68" if is_v68_poly else ("e2e_v67" if is_v67_obj else ("object" if is_obj else "stroke")))
        )
        # F346: 3+ class line models (FIRE main/branch) train-sweep F2 threshold down to ~0.20 which admits
        # callout leader arrows & low-conf bg FPs; default the viewer & postproc threshold to the verified 0.50 point.
        if stroke_classes >= 3 and float(info.get("threshold") or 0.0) < 0.50:
            info["ckpt_threshold"] = round(float(info.get("threshold") or 0.0), 2)
            info["threshold"] = 0.50
        if is_v68_poly:   # the slider is the stroke probability the objects are built from, not the checkpoint's stroke-F2 point
            from openstroke.poly_brep_v69 import POLY69_PROP_THR

            info["ckpt_threshold"] = round(float(info.get("threshold") or 0.0), 2)
            info["threshold"] = POLY69_PROP_THR if is_v69_poly else 0.25
        APP.setdefault("post_system", "none")
        APP.setdefault("other_thr", 0.75)
        APP.setdefault("v68_fg_thr", 0.45)
        APP.setdefault("v68_suffix", False)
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

        # Preload small CPU post-processing models ONCE at startup for legacy/stroke models;
        # OpenStroke67-Poly & OpenStroke68-Poly run directly from the neural model (0 HGB).
        aux_models: dict = {}
        if not (is_v67_obj or is_v68_poly):
            tf0 = time.perf_counter()
            clf_loaded = faces_classifier()
            tf_ms = round((time.perf_counter() - tf0) * 1000.0, 1)
            aux_models["faces_v21"] = {
                "loaded": clf_loaded is not None,
                "name": FACES_MODEL.name,
                "path": str(FACES_MODEL),
                "size_mb": round(FACES_MODEL.stat().st_size / (1024 * 1024), 2) if FACES_MODEL.exists() else 0.0,
                "load_ms": tf_ms,
            }
            tm0 = time.perf_counter()
            suite_loaded = micro_suite()
            tm_ms = round((time.perf_counter() - tm0) * 1000.0, 1)
            if suite_loaded is not None and "m3_pc_v3" in suite_loaded:
                suite_models = ["M3 v3.1 (3-HGB 63f)", "M4 NMS (2-HGB 34f)", "M6 Hở miệng (2-HGB 26f)", "M5 v3.1 (Graph 32f)"]
                suite_tag = "M3/M4/M6/M5"
            elif suite_loaded is not None:
                suite_models = ["M1 Gap", "M2 Merge", "M3 Dual (3-HGB+Atom)", "M4 v2 NMS (34f)", "M5 Graph Clf (28f)"]
                suite_tag = "M1..M5"
            else:
                suite_models = []
                suite_tag = ""
            aux_models["micro_suite"] = {
                "loaded": suite_loaded is not None,
                "name": MICRO_SUITE_MODEL.name,
                "version": str(suite_loaded.get("version", "v1")) if suite_loaded is not None else "",
                "path": str(MICRO_SUITE_MODEL),
                "size_mb": float(suite_loaded.get("_size_mb", 0.0)) if suite_loaded is not None else 0.0,
                "load_ms": tm_ms,
                "models": suite_models,
            }
            APP.setdefault("hvac_engine", "micro_2m" if suite_loaded is not None else "legacy_v21")
        else:
            clf_loaded = suite_loaded = None
            tf_ms = tm_ms = 0.0
            suite_tag = ""
            APP.setdefault("hvac_engine", "e2e_v67")

        info["runtime"] = pred.runtime
        info["warmup_s"] = round(time.time() - t0, 1)
        info["aux_models"] = aux_models
        if is_v68_poly:
            v_tag = "OpenStroke69-Poly (2-Phase Cascade B-Rep · 0 HGB)" if is_v69_poly else "OpenStroke68-Poly (Closed-Polygon B-Rep · 0 HGB)"
            print(
                f"[Startup] Đã nạp sẵn model {v_tag}:\n"
                f"  • Model chính : {Path(path).name} ({pred.runtime}, warmup {info['warmup_s']}s)\n"
                f"  • Đầu ra trực tiếp: {max(0, obj_classes - 1)} lớp object khép kín ({', '.join((obj_class_names or [])[1:])}) + bảo toàn nét chung",
                flush=True,
            )
        elif is_v67_obj:
            print(
                f"[Startup] Đã nạp sẵn model OpenStroke67-Poly (Raw Object Viewer):\n"
                f"  • Model chính : {Path(path).name} ({pred.runtime}, warmup {info['warmup_s']}s)\n"
                f"  • Đầu ra raw  : {max(0, obj_classes - 1)} lớp object ({', '.join((obj_class_names or [])[1:])}) · không chạy hậu kỳ cũ",
                flush=True,
            )
        else:
            print(
                f"[Startup] Đã nạp sẵn model 1 lần:\n"
                f"  • Model nét chính : {Path(path).name} ({pred.runtime}, warmup {info['warmup_s']}s)\n"
                f"  • Hậu kỳ chuẩn    : {FACES_MODEL.name} ({'OK ' + str(aux_models['faces_v21']['size_mb']) + ' MB, ' + str(tf_ms) + ' ms' if clf_loaded is not None else 'chưa có'})\n"
                f"  • Bộ Micro-Model  : {MICRO_SUITE_MODEL.name} ({'OK ' + str(aux_models['micro_suite']['size_mb']) + ' MB, ' + str(tm_ms) + ' ms — ' + aux_models['micro_suite']['version'] + ' (' + suite_tag + ')' if suite_loaded is not None else 'chưa có'})",
                flush=True,
            )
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
    sys_name = "none" if (info.get("is_v67_obj") or info.get("is_v68_poly")) else (APP.get("post_system") or "none")
    hvac_engine = APP.get("hvac_engine") or ("e2e_v68" if info.get("is_v68_poly") else ("e2e_v67" if info.get("is_v67_obj") else ("micro_2m" if MICRO_SUITE_MODEL.exists() else "legacy_v21")))
    return {
        **POST_DEFAULT,
        "thr": round(float(thr), 2) if thr is not None else POST_DEFAULT["thr"],
        "other_thr": round(float(APP.get("other_thr", 0.75)), 2),
        "v68_fg_thr": round(float(APP.get("v68_fg_thr", 0.45)), 2),
        "v68_suffix": bool(APP.get("v68_suffix", False)),
        "system": sys_name,
        "hvac_engine": hvac_engine,
    }


def _extract_v68_shared_seams(objs: list[dict]) -> tuple[list[list[list[float]]], list[list[float]]]:
    """Compute exact clipped shared-flange seam segments between touching surviving v68 polygons (< 3 ms)."""
    import shapely

    n = len(objs)
    per_obj: list[list[list[float]]] = [[] for _ in range(n)]
    all_seams: list[list[float]] = []
    if n < 2:
        return per_obj, all_seams
    polys: list = []
    p_idx: list[int] = []
    for i, o in enumerate(objs):
        v = o.get("vertices") or []
        if len(v) >= 3:
            pg = shapely.Polygon(np.asarray(v, float))
            if pg.is_valid and not pg.is_empty and pg.area > 0:
                polys.append(pg)
                p_idx.append(i)
    if len(polys) < 2:
        return per_obj, all_seams
    arr = np.asarray(polys, dtype=object)
    exts = shapely.get_exterior_ring(arr)
    bufs = shapely.buffer(exts, 0.35, quad_segs=2)
    tree = shapely.STRtree(bufs)
    qi, qj = tree.query(exts, predicate="intersects")
    seen: set[tuple[int, int]] = set()

    def _emit_geom(g, ia: int, ib: int, min_seg: float):
        if g.is_empty:
            return
        gt = g.geom_type
        if gt == "LineString":
            c = np.asarray(g.coords, dtype=np.float64)
            if len(c) >= 2 and float(g.length) >= 1.5:
                for k in range(len(c) - 1):
                    if float(np.hypot(c[k + 1, 0] - c[k, 0], c[k + 1, 1] - c[k, 1])) >= min_seg:
                        seg4 = [round(float(c[k, 0]), 1), round(float(c[k, 1]), 1), round(float(c[k + 1, 0]), 1), round(float(c[k + 1, 1]), 1)]
                        per_obj[ia].append(seg4)
                        per_obj[ib].append(seg4)
                        all_seams.append(seg4)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                _emit_geom(sub, ia, ib, min_seg)

    for a_loc, b_loc in zip(qi.tolist(), qj.tolist()):
        if a_loc >= b_loc:
            continue
        pair = (a_loc, b_loc)
        if pair in seen:
            continue
        seen.add(pair)
        # Prefer exact shared B-Rep edge (zero corner bleed); fall back to 0.35 pt tolerance for near-touching caps
        inter = exts[a_loc].intersection(exts[b_loc])
        if not inter.is_empty and float(inter.length) >= 1.5:
            _emit_geom(inter, p_idx[a_loc], p_idx[b_loc], min_seg=0.5)
        else:
            inter_b = exts[a_loc].intersection(bufs[b_loc])
            if not inter_b.is_empty and float(inter_b.length) >= 1.5:
                _emit_geom(inter_b, p_idx[a_loc], p_idx[b_loc], min_seg=1.2)
    return per_obj, all_seams


def _pack_v68_objects(
    v68_raw: dict,
    segs,
    attrs: dict | None,
    *,
    prob: np.ndarray | None = None,
    fg_thr: float = 0.45,
    with_suffix: bool = False,
) -> dict:
    """Decode & serialize ``OpenStroke68-Poly`` closed polygons for the Dark Viewer (< 5 ms raw, < 15 ms + suffix)."""
    from openstroke.poly_brep import apply_hvac_suffixes_v68, decode_v68_objects

    t0 = time.perf_counter()
    names = list(v68_raw.get("obj_class_names") or [])
    if v68_raw.get("fg_probs") is not None:
        from openstroke.poly_brep_v69 import decode_v69_objects

        objs = decode_v69_objects(
            v68_raw.get("polys") or [],
            v68_raw.get("cls_probs"),
            v68_raw.get("fg_probs"),
            v68_raw.get("iou_pred"),
            v68_raw.get("ov_ij"),
            v68_raw.get("ov_probs"),
            names,
            ov_feat=v68_raw.get("ov_feat"),
            bdry_p=v68_raw.get("bdry_p"),
            bdry_s=v68_raw.get("bdry_s"),
            bdry_w=v68_raw.get("bdry_w"),
            prob=prob,
            fg_thr=fg_thr,
            is_open=v68_raw.get("is_open"),
            pre_kept_idx=v68_raw.get("pre_kept_idx"),
            bdry_m=v68_raw.get("bdry_m"),
            bdry_b=v68_raw.get("bdry_b"),
            nest_guard=bool(v68_raw.get("nest_guard", True)),
            over_idx=v68_raw.get("over_idx"),
            bdry_prob_thr=min(0.25, float(v68_raw.get("prop_thr", 0.25))),
        )
    else:
        objs = decode_v68_objects(
            v68_raw.get("polys") or [],
            v68_raw.get("cls_probs"),
            v68_raw.get("iou_pred"),
            v68_raw.get("ov_ij"),
            v68_raw.get("ov_probs"),
            names,
            bdry_p=v68_raw.get("bdry_p"),
            bdry_s=v68_raw.get("bdry_s"),
            bdry_w=v68_raw.get("bdry_w"),
            prob=prob,
            fg_thr=fg_thr,
            is_open=v68_raw.get("is_open"),
        )
    if with_suffix and objs and segs is not None:
        ops = np.asarray(attrs["op_counts"]) if (attrs and "op_counts" in attrs) else None
        curved = (ops[:, 1] > 0) if (ops is not None and ops.ndim == 2) else None
        objs = apply_hvac_suffixes_v68(objs, segs, curved, attrs=attrs, include_mieng_gio=True)
    grown = _grown_many([o.get("vertices") or [] for o in objs]) if objs else []
    per_seams, all_seams = _extract_v68_shared_seams(objs)
    counts: dict[str, int] = {}
    packed_objs: list[dict] = []
    for idx, o in enumerate(objs):
        nm = str(o.get("shape_name") or "other")
        counts[nm] = counts.get(nm, 0) + 1
        sh = [int(s) for s in (o.get("shared_strokes") or [])]
        v = o.get("vertices") or []
        gv = grown[idx] if idx < len(grown) else []
        packed_objs.append({
            "id": idx,
            "c": nm,
            "cid": int(o.get("class_id") or 0),
            "v": [[round(float(x), 1), round(float(y), 1)] for x, y in v] if len(v) >= 3 else [],
            "g": gv,
            "sc": round(float(o.get("score") or 0.0), 4),
            "pc": round(float(o.get("p_cls") or 0.0), 4),
            "po": round(float(o.get("p_other") or 0.0), 4),
            "iou": round(float(o.get("iou") or 0.0), 4),
            "t2": str(o.get("top2_name") or ""),
            "t2p": round(float(o.get("top2_p") or 0.0), 4),
            "open": bool(o.get("is_open", False)),
            "st": [int(s) for s in (o.get("strokes") or [])],
            "sh": sh,
            "bw": [int(s) for s in (o.get("borrowed_strokes") or [])],
            "rs": [int(s) for s in (o.get("rescued_strokes") or [])],
            "sh_v": per_seams[idx],
        })
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "v68_poly": True,
        "v68_n": len(packed_objs),
        "v68_shared_n": len(all_seams),
        "v68_shared_segs": all_seams,
        "v68_fg_thr": round(float(fg_thr), 2),
        "v68_prop_thr": round(float(v68_raw["prop_thr"]), 2) if v68_raw.get("prop_thr") is not None else None,
        "v68_suffix": bool(with_suffix),
        "v68_ms": dt_ms,
        "v68_counts": counts,
        "v68_names": names,
        "v68_objs": packed_objs,
    }


def _object_changes(old: list[dict], new: list[dict]) -> tuple[int, int]:
    """(objects of ``new`` that ``old`` does not have, objects of ``old`` gone from ``new``): same outline = IoU >= 0.5."""
    import shapely

    a, b = ([shapely.make_valid(shapely.Polygon(o["v"])) for o in xs if len(o.get("v") or []) >= 3] for xs in (old, new))
    if not a or not b:
        return len(b), len(a)
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    bi, ai = shapely.STRtree(a).query(b, predicate="intersects")
    inter = shapely.area(shapely.intersection(b[bi], a[ai]))
    same = inter >= 0.5 * (shapely.area(b)[bi] + shapely.area(a)[ai] - inter)
    return len(b) - len(np.unique(bi[same])), len(a) - len(np.unique(ai[same]))


def rebuild_v68_objects(job: dict, thr: float, fg_thr: float, with_suffix: bool) -> dict:
    """The objects of a finished page at another stroke threshold: only the object half of the model runs again.

    The features of the stroke pass are kept for one page, the last one that ran. Another page runs in full and is kept instead.
    """
    from openstroke.sources import load_source

    d, pred = job["data"], APP["pred"]
    t0 = time.perf_counter()
    with MODEL_LOCK:
        t1 = time.perf_counter()
        kept_id, state = APP.get("poly_state") or (None, None)
        full = kept_id != job["id"]
        if full:
            APP["poly_state"] = state = None   # free the other page first
            out = pred.predict_payload(load_source(Path(d["payload"])), mode=pred.default_mode, tta=1, prop_thr=thr, keep_state=True)
            raw = out["poly_v68_raw"]
            APP["poly_state"] = (job["id"], out["poly_state"])
        else:
            raw = pred.build_objects(state, thr)
        t2 = time.perf_counter()
    packed = _pack_v68_objects(raw, d["segs"], d.get("attrs"), prob=d.get("prob"), fg_thr=fg_thr, with_suffix=with_suffix)
    added, gone = _object_changes((job["result"] or {}).get("v68_objs") or [], packed["v68_objs"])
    d["poly_v68_raw"] = raw
    job["result"].update(packed)
    job["raw_bytes"] = None   # the page as first computed: the browser gets ``result`` from now on
    return {**packed, "rebuild": {"added": added, "removed": gone, "full": full, "model_s": round(t2 - t1, 2),
                                  "wait_s": round(t1 - t0, 2), "seconds": round(time.perf_counter() - t0, 2)}}


# faces: closed regions of the strokes p >= 0.3 named by a classifier (openstroke.hvac_faces, F151)
FACES_MODEL = Path(os.environ.get("OPENSTROKE_FACES_MODEL", ROOT / "models" / "hvac_faces.joblib"))
MICRO_SUITE_MODEL = Path(os.environ.get("OPENSTROKE_MICRO_MODEL", ROOT / "models" / "hvac_micro_suite.joblib"))
_FACES: dict = {}
_MICRO: dict = {}
_AUX_LOCK = threading.Lock()

HVAC_ENGINE_LABELS = {
    "e2e_v67": "End-to-End v67 Thuần hình học (0 HGB · Đa lớp + Hậu tố/MG)",
    "micro_2m": "Micro-Suite v3.1 (M3 + M4 + M5 + M6 Cứu nét hở · Đề xuất)",
    "micro_4m": "4 Micro-Model thuần (M1 + M2 + M3a + M4)",
    "legacy_v21": "Hậu kỳ chuẩn v21 (1 Model + Heuristic)",
}


def faces_classifier():
    """The face classifier (hvac_faces.joblib), loaded once; None when the file is missing."""
    if "clf" not in _FACES:
        with _AUX_LOCK:
            if "clf" not in _FACES:
                from openstroke.hvac_faces import load_classifier
                _FACES["clf"] = load_classifier(FACES_MODEL) if FACES_MODEL.exists() else None
    return _FACES["clf"]


def micro_suite():
    """The CPU micro-model suite (hvac_micro_suite.joblib: M1/M2/M3a/M4), loaded once at startup."""
    if "suite" not in _MICRO:
        with _AUX_LOCK:
            if "suite" not in _MICRO:
                if MICRO_SUITE_MODEL.exists():
                    from openstroke.hvac_micro import load_micro_suite
                    _MICRO["suite"] = load_micro_suite(MICRO_SUITE_MODEL)
                else:
                    _MICRO["suite"] = None
    return _MICRO["suite"]


def _build_timing_summary(stages: list[dict], total_s: float) -> dict:
    """Summarize exact Model CPU ms vs CAD Logic ms across all recorded stages."""
    tot_ms = round(max(total_s * 1000.0, 0.0), 1)
    model_ms = round(sum(float(s["ms"]) for s in stages if s.get("kind") == "model"), 1)
    logic_ms = round(sum(float(s["ms"]) for s in stages if s.get("kind") == "logic"), 1)
    rem_ms = round(max(0.0, tot_ms - model_ms - logic_ms), 1)
    full_stages = list(stages)
    if rem_ms >= 2.0:
        full_stages.append({"stage": "Chuẩn bị hiển thị & mã hóa dữ liệu", "kind": "logic", "ms": rem_ms, "detail": ""})
        logic_ms = round(logic_ms + rem_ms, 1)
    denom = max(model_ms + logic_ms, 1e-6)
    return {
        "total_ms": tot_ms,
        "total_s": round(total_s, 3),
        "model_ms": model_ms,
        "model_s": round(model_ms / 1000.0, 3),
        "logic_ms": logic_ms,
        "logic_s": round(logic_ms / 1000.0, 3),
        "model_pct": round(100.0 * model_ms / denom, 1),
        "logic_pct": round(100.0 * logic_ms / denom, 1),
        "stages": full_stages,
    }


def _log_post_timing(doc_name: str, page: int, title: str, thr: float, count_str: str, timing: dict) -> None:
    """Print a clean, readable stage-by-stage timing breakdown (Model vs Logic) to stdout."""
    lines = [
        f"┌─ [Hậu kỳ · {title}] {doc_name} (tr.{page}) | ngưỡng {thr:.2f} | {count_str} | Tổng {timing['total_s']:.2f}s",
        f"│  ▶ Model CPU : {timing['model_s']:6.3f}s ({timing['model_pct']:4.1f}%)   │   ▶ Logic hình học : {timing['logic_s']:6.3f}s ({timing['logic_pct']:4.1f}%)",
    ]
    for s in timing["stages"]:
        tag = "MODEL" if s["kind"] == "model" else "LOGIC"
        sec = float(s["ms"]) / 1000.0
        det = f"  ({s['detail']})" if s.get("detail") else ""
        lines.append(f"│    [{tag}] {s['stage']:<42s} : {sec:6.3f}s ({float(s['ms']):6.1f} ms){det}")
    lines.append("└" + "─" * 78)
    print("\n".join(lines), flush=True)


LAYER_MEAN = 0.1


def new_job(doc: dict, page: int) -> dict:
    """The job of a page (made once per page; queued, not started: the PDF's queue thread runs the queued pages one after another)."""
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
    """The user opened this page: it runs next (after the page now in the model). Pages only run when opened (user 2026-12-16):
    a multi-page PDF is not processed page after page on its own."""
    job = new_job(doc, page)
    with doc["lock"]:
        if not job["started"]:
            doc["order"] = [page] + [x for x in doc["order"] if x != page]
        if not doc.get("runner"):
            doc["runner"] = True
            threading.Thread(target=run_queue, args=(doc,), daemon=True).start()
    return job


def run_queue(doc: dict) -> None:
    """The pages the user opened, in turn (the last one opened jumps the line), then each one's preview image."""
    while True:
        with doc["lock"]:
            if not doc["order"]:
                doc["runner"] = False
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


def _pack_raw_v67_objects(
    prob: np.ndarray,
    edges,
    oprob: np.ndarray,
    length: np.ndarray,
    seg,
    obj_names: list[str],
    *,
    thr: float = 0.40,
    other_thr: float = 0.75,
) -> dict:
    """Decode pure neural-model multi-class objects directly from OpenStroke67-Poly outputs (zero post-processing).

    Uses H142 signed mutex partition on the model's learned same-object edges + length-weighted
    ``oprob`` class voting with hierarchical ``p_other < other_thr`` decision rule. Keeps rejected
    ``other`` clusters tagged as ``cls == 0`` so the viewer can optionally toggle & inspect them.
    """
    from openstroke.obj_groups import color_groups
    from openstroke.stroke_groups import stroke_instances

    t0 = time.perf_counter()
    p_arr = np.asarray(prob, dtype=np.float64)
    n = len(p_arr)
    op = np.asarray(oprob, dtype=np.float64)
    k_obj = int(op.shape[1]) if op.ndim == 2 else 2
    names = [str(x) for x in obj_names] if (obj_names and len(obj_names) >= k_obj) else (["other"] + [f"obj_{k}" for k in range(1, k_obj)])
    L = np.maximum(np.asarray(length, dtype=np.float64), 1e-6)

    if edges is not None and len(edges[0]):
        ep = np.asarray(edges[0], dtype=np.int64).reshape(-1, 2)
        ep_pr = np.clip(np.asarray(edges[1], dtype=np.float64), 1e-6, 1.0 - 1e-6)
        ez = np.log(ep_pr / (1.0 - ep_pr))
        raw_inst = stroke_instances(p_arr, float(thr), ep, ez)
    else:
        raw_inst = np.where(p_arr >= float(thr), np.arange(n, dtype=np.int64), -1)

    compact = np.full(n, -1, dtype=np.int32)
    valid = raw_inst >= 0
    counts: dict[str, int] = {}
    if valid.any():
        v_idx = np.flatnonzero(valid)
        cids, inv = np.unique(raw_inst[valid], return_inverse=True)
        k_tot = len(cids)
        compact[v_idx] = inv.astype(np.int32)
        w_v = L[v_idx]
        w_sum = np.maximum(np.bincount(inv, weights=w_v, minlength=k_tot), 1e-9)
        votes = np.zeros((k_tot, k_obj), dtype=np.float64)
        for ck in range(k_obj):
            votes[:, ck] = np.bincount(inv, weights=op[v_idx, ck] * w_v, minlength=k_tot) / w_sum

        p_oth = np.clip(votes[:, 0], 0.0, 1.0)
        fg_votes = votes[:, 1:]
        fg_ord = np.argsort(-fg_votes, axis=1)
        best_fg = 1 + fg_ord[:, 0]
        best_fg_p = np.clip(fg_votes[np.arange(k_tot), fg_ord[:, 0]], 0.0, 1.0)
        if fg_votes.shape[1] >= 2:
            top2_fg = 1 + fg_ord[:, 1]
            top2_fg_p = np.clip(fg_votes[np.arange(k_tot), fg_ord[:, 1]], 0.0, 1.0)
        else:
            top2_fg = np.zeros(k_tot, dtype=np.int64)
            top2_fg_p = np.zeros(k_tot, dtype=np.float64)

        is_rej = p_oth >= float(other_thr)
        cls_arr = np.where(is_rej, 0, best_fg).astype(np.uint8)
        n_rej = int(is_rej.sum())
        n_kept = int(k_tot - n_rej)
        for ck in range(1, k_obj):
            cnt_k = int((cls_arr == ck).sum())
            if cnt_k > 0:
                counts[names[ck]] = cnt_k

        conf_u8 = np.round(np.clip(1.0 - p_oth, 0.0, 1.0) * 255.0).astype(np.uint8)
        pcls_u8 = np.round(best_fg_p * 255.0).astype(np.uint8)
        oth_u8 = np.round(p_oth * 255.0).astype(np.uint8)
        bfg_u8 = best_fg.astype(np.uint8)
        t2c_u8 = top2_fg.astype(np.uint8)
        t2p_u8 = np.round(top2_fg_p * 255.0).astype(np.uint8)
        col_u8 = color_groups(compact, seg)
    else:
        n_kept = n_rej = k_tot = 0
        cls_arr = np.zeros(0, dtype=np.uint8)
        conf_u8 = pcls_u8 = oth_u8 = bfg_u8 = t2c_u8 = t2p_u8 = col_u8 = np.zeros(0, dtype=np.uint8)

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "mobj_v67": True,
        "mobj": b64(compact),
        "mobj_n": n_kept,
        "mobj_rej": n_rej,
        "mobj_total": k_tot,
        "mobj_cls": b64(cls_arr),
        "mobj_bestfg": b64(bfg_u8),
        "mobj_conf": b64(conf_u8),
        "mobj_pcls": b64(pcls_u8),
        "mobj_oth": b64(oth_u8),
        "mobj_top2_cls": b64(t2c_u8),
        "mobj_top2_p": b64(t2p_u8),
        "mobj_names": names,
        "mobj_col": b64(col_u8),
        "mobj_counts": counts,
        "mobj_thr": round(float(thr), 2),
        "mobj_other_thr": round(float(other_thr), 2),
        "mobj_ms": dt_ms,
    }


def _dumps_json(obj) -> bytes:
    # OPT_NON_STR_KEYS: /api/doc keys pages by int (orjson refuses them otherwise: "Dict key must be str")
    return _orjson.dumps(obj, option=_orjson.OPT_NON_STR_KEYS) if _orjson is not None else json.dumps(obj).encode("utf-8")


def run_page(job: dict, doc: dict) -> None:
    try:
        while APP.get("pred") is None or APP.get("warming"):   # a PDF dropped while the model still loads waits for it
            if APP.get("error"):
                raise RuntimeError(APP["error"])
            step(job, "pdf", "chờ model nạp xong")
            time.sleep(0.5)
        for s, (_, name) in zip(job["steps"], _step_names()):
            s["name"] = name
        pdir = Path(doc["dir"])
        p_hvc_zst = pdir / f"page-{job['page']:04d}.hvc1.zst"
        p_hvc_gz = pdir / f"page-{job['page']:04d}.hvc1.gz"
        p_json = pdir / f"page-{job['page']:04d}.json"
        if p_hvc_zst.exists():
            pfile = p_hvc_zst
        elif p_hvc_gz.exists():
            pfile = p_hvc_gz
        elif p_json.exists():
            pfile = p_json
        else:
            from openstroke.hicasvec import _zstd as _has_zstd

            pfile = p_hvc_zst if _has_zstd is not None else p_hvc_gz
        step(job, "pdf")
        if not pfile.exists():
            extra_args = ("--no-layers",) if (APP.get("info") or {}).get("no_layers") else ()
            tool("extract_payload.py", "page", doc["pdf"], job["page"], pfile, *extra_args)
        from openstroke.sources import load_source
        payload = load_source(pfile)
        app_info = APP.get("info") or {}
        pred = APP["pred"]
        step(job, "features", "chờ model rảnh" if MODEL_LOCK.locked() else "")
        with MODEL_LOCK:
            def on_stage(name, done, total):
                step(job, name, f"{done} / {total} cửa sổ" if total else "")
            poly_kw = {}
            if app_info.get("is_v68_poly"):
                APP["poly_state"] = None   # one page's features at a time
                poly_kw = {"prop_thr": post_defaults()["thr"], "keep_state": True}
            out = pred.predict_payload(payload, mode=pred.default_mode, tta=1, on_stage=on_stage, **poly_kw)
            if out.get("poly_state") is not None:
                APP["poly_state"] = (job["id"], out["poly_state"])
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
        group_objects = out.get("group_objects")
        if group_objects is None and out.get("edges") is not None and cls_prob is None:
            # F324: OpenStroke61 / 62 have no GroupClsHead; their own class-agnostic objects feed the same post-processing slot
            from openstroke.obj_groups import group_objects_from_edges
            group_objects = group_objects_from_edges(out["prob"], out["edges"], info["length"], edge_logits=False)
        pd = post_defaults()
        view_groups = group_objects
        if view_groups is None and out.get("edges") is not None:
            # F346 (user): Raw "Object của model" tab always shows genuine raw model items decoded directly
            # from the model's own learned `same_obj` edges (zero heuristic post-processing / stroke_networks).
            from openstroke.obj_groups import group_objects_from_edges
            view_groups = group_objects_from_edges(
                out["prob"], out["edges"], info["length"], thr=pd["thr"], cls_prob=cls_prob, edge_logits=False,
            )
        job["data"] = {"payload": str(pfile), "prob": out["prob"], "cls_prob": cls_prob, "class_names": class_names or None,
                       "oprob": out.get("oprob"), "edges": out.get("edges"),
                       "group_objects": group_objects, "poly_v68_raw": out.get("poly_v68_raw"),
                       "segs": seg, "attrs": attrs,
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
        if app_info.get("is_v68_poly") and out.get("poly_v68_raw") is not None:
            raw_res.update(_pack_v68_objects(
                out["poly_v68_raw"], seg, attrs, prob=out["prob"],
                fg_thr=pd.get("v68_fg_thr", 0.45), with_suffix=bool(pd.get("v68_suffix", False)),
            ))
        elif app_info.get("is_v67_obj") and out.get("oprob") is not None:
            # OpenStroke67-Poly: decode pure neural-model multi-class objects directly (zero post-processing)
            mnames = list(app_info.get("obj_class_names") or (view_groups or {}).get("names") or [])
            raw_res.update(_pack_raw_v67_objects(
                out["prob"], out.get("edges"), out["oprob"], info["length"].astype(np.float64), seg, mnames,
                thr=pd["thr"], other_thr=pd.get("other_thr", 0.75),
            ))
        elif view_groups is not None and view_groups.get("source") == "obj_v61":
            # F328 / F346: objects decoded strictly from model same_obj links (zero heuristic post-processing)
            raw_inst = np.asarray(view_groups["instance_id"], np.int32)
            from openstroke.obj_groups import color_groups

            raw_res["mobj"] = b64(raw_inst)
            raw_res["mobj_n"] = int(len(view_groups["cluster_ids"]))
            if "cluster_cls" in view_groups and len(view_groups["cluster_cls"]):
                raw_res["mobj_cls"] = b64(np.asarray(view_groups["cluster_cls"], np.uint8))
            # neighbouring objects never share a colour, so two touching groups cannot be read as one
            raw_res["mobj_col"] = b64(color_groups(raw_inst, seg))
        # Pre-serialize raw JSON BEFORE CPU-bound post-processing so the browser can pull raw strokes in <10ms
        # via a GIL-free socket write without waiting for post-processing to finish.
        job["raw_bytes"] = _dumps_json(raw_res)
        job["result"] = raw_res
        if pd["system"] != "none":
            time.sleep(0.22)   # let polling HTTP thread grab /api/job + raw_bytes before CPU-bound postproc starts
        try:
            logic_res = run_logic(job, pd["thr"], system=pd["system"], hvac_engine=pd["hvac_engine"])
        except Exception as e:  # noqa: BLE001  (the model result still shows; the logic error is reported with it)
            logic_res = {"error": f"{type(e).__name__}: {e}"}
        step(job, "_end")
        secs = {s["key"]: s["seconds"] for s in job["steps"]}
        tot_s = round(time.time() - job["t0"], 1)
        print(
            f"[Trang xong] {doc['name']} (tr.{job['page']}) | Tổng {tot_s:.1f}s "
            f"(PDF {secs.get('pdf', '–')}s · Tiền XL {secs.get('features', '–')}s · Model nét {secs.get('model', '–')}s · Hậu kỳ {secs.get('post', '–')}s)",
            flush=True,
        )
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


def _run_tray(job: dict, doc: dict, thr: float) -> dict:
    """Hệ hậu kỳ TRAY: nhận diện phụ kiện thang máng cáp / busway (co, tê, côn thu) bằng module phu_kien_thang_mang
    (như PDF Vector AI Studio) trên các nét model gán cable_tray / thang_mang_cap / busway với p >= ngưỡng.
    Kết quả cùng dạng hậu kỳ HVAC (đa giác + đoạn nét theo phụ kiện) để viewer vẽ, chọn, lọc lớp và xuất như các hệ khác."""
    import phu_kien_app

    d = job["data"]
    t0 = time.perf_counter()
    names = list(d.get("class_names") or [])
    cp = d.get("cls_prob")
    if cp is None or len(names) < 2 or not any(n in phu_kien_app.LOP_PHU_KIEN for n in names):
        raise RuntimeError(f"Model không có lớp {' / '.join(phu_kien_app.LOP_PHU_KIEN)} để nhận diện phụ kiện "
                           f"(lớp của model: {', '.join(names) or 'không tên'})")
    cp = np.asarray(cp)
    fg = 1 + np.argmax(cp[:, 1:], axis=1)
    sel = d["prob"] >= thr
    class_shapes = {n: np.flatnonzero(sel & (fg == c)).tolist() for c, n in enumerate(names)
                    if c > 0 and n in phu_kien_app.LOP_PHU_KIEN}
    stages = []
    t_b = time.perf_counter()
    if "pk_bang" not in job:   # bảng nét kiểu Studio của trang: dựng một lần cho mỗi trang
        from openstroke.sources import load_payload

        job["pk_bang"] = phu_kien_app.bang_net(load_payload(d["payload"]), len(d["prob"]), d.get("parent_index"))
        stages.append({"stage": "Bảng nét kiểu Studio (item, layer)", "kind": "logic",
                       "ms": round((time.perf_counter() - t_b) * 1000.0, 2), "detail": f"{len(job['pk_bang']['kieu'])} nét"})
    t_pk = time.perf_counter()
    r = phu_kien_app.hau_ky(job["pk_bang"], class_shapes, d["segs"].seg, d["segs"].owner)
    che_do = ", ".join(f"{l['name']}: {l['che_do']}" for l in r["lop"]) or "không có nét thang / busway"
    stages.append({"stage": "Nhận diện phụ kiện (phu_kien_thang_mang)", "kind": "logic",
                   "ms": round((time.perf_counter() - t_pk) * 1000.0, 2), "detail": f"{len(r['polys'])} phụ kiện · {che_do}"})
    grown = _grown_many([p["v"] for p in r["polys"]])
    for p, gv in zip(r["polys"], grown):
        p["g"] = gv
    tot_s = time.perf_counter() - t0
    timing = _build_timing_summary(stages, tot_s)
    _log_post_timing(doc["name"], job["page"], "TRAY (phụ kiện thang máng)", thr, f"{len(r['polys'])} phụ kiện", timing)
    return {
        "system": "tray", "engine_label": "Phụ kiện thang máng / busway · ghép vách theo co", "thr": thr,
        "how": "phu_kien",
        "selected": int(sum(len(v) for v in class_shapes.values())), "objects": len(r["polys"]), "texts": 0,
        "counts": r["counts"], "tray_lop": r["lop"], "classes": r["classes"],
        "cls": b64(r["cls"].astype(np.int8)), "inst": b64(r["inst"].astype(np.int32)),
        "sinst": b64(r["sinst"].astype(np.int32)), "scls": b64(r["scls"].astype(np.int8)),
        "body": b64(r["body"]), "body_cls": b64(r["body_cls"]), "body_names": r["body_names"],
        "polys": r["polys"], "micro_stages": None, "seconds": round(tot_s, 2), "timing": timing,
    }


def run_logic(job: dict, thr: float, how: str = "style", refine_shapes: bool = True, faces: bool = True, legacy: bool = False,
              must: bool = False, system: str | None = None, hvac_engine: str | None = None) -> dict:
    """Run user-selected post-processing pipeline on the raw stroke predictions of the page.

    ``system`` chooses the discipline pipeline independently of the model's raw classes:
      - ``"fire"`` / ``"plumbing"``: layer-free ``decode_fire_network``.
      - ``"hvac"``: chooses among ``micro_2m`` (recommended 2 CPU micro-models), ``micro_4m`` (4 CPU micro-models),
        or ``legacy_v21`` (``faces_first_hybrid`` + ``hvac_faces.joblib``).
      - ``"none"``: skip post-processing (raw stroke classes only).
    """
    d = job["data"]
    doc = DOCS[job["doc"]]
    eff_sys = str(system or APP.get("post_system") or "none").strip().lower()
    if eff_sys == "none" or len(d["prob"]) == 0:   # blank page: nothing to post-process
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
            "micro_stages": None,
            "seconds": 0.0,
            "timing": None,
        }
    if eff_sys == "tray":
        return _run_tray(job, doc, thr)
    if eff_sys in ("fire", "plumbing"):
        from openstroke.line_decoder import decode_fire_network

        t0 = time.perf_counter()
        sel = np.flatnonzero(d["prob"] >= thr)
        t_dec = time.perf_counter()
        dec = decode_fire_network(
            d["segs"], d["prob"], d.get("cls_prob"), d["length"],
            thr=thr, class_names=d.get("class_names"), mode=eff_sys, attrs=d.get("attrs"),
        )
        stages = [{"stage": f"Giải mã mạng tuyến ống {eff_sys.upper()} (CAD)", "kind": "logic", "ms": round((time.perf_counter() - t_dec) * 1000.0, 2), "detail": f"{len(dec['lines'])} tuyến"}]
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
        tot_s = time.perf_counter() - t0
        timing = _build_timing_summary(stages, tot_s)
        _log_post_timing(doc["name"], job["page"], eff_sys.upper(), thr, f"{len(lines_out)} tuyến · {len(fittings_out)} PK", timing)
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
            "micro_stages": None,
            "seconds": round(tot_s, 2),
            "timing": timing,
        }

    from openstroke.hvac_faces import detect_inner_mieng_gio, faces_first_hybrid, hybrid_group_objects, segment_objects
    from openstroke.objects import HVAC_CLASSES, assign_objects, class_of
    from openstroke.relabel import object_strokes

    suite = micro_suite()
    app_info = APP.get("info") or {}
    has_e2e_v67 = bool(app_info.get("is_v67_obj")) and not bool(app_info.get("is_v68_poly")) and d.get("oprob") is not None
    default_eng = "e2e_v67" if has_e2e_v67 else ("micro_2m" if suite is not None else "legacy_v21")
    req_engine = str(hvac_engine or APP.get("hvac_engine") or default_eng).strip().lower()
    if req_engine not in ("e2e_v67", "micro_2m", "micro_4m", "legacy_v21"):
        req_engine = default_eng
    if req_engine == "e2e_v67" and not has_e2e_v67:
        req_engine = "micro_2m" if suite is not None else "legacy_v21"
    if req_engine in ("micro_2m", "micro_4m") and suite is None:
        req_engine = "e2e_v67" if has_e2e_v67 else "legacy_v21"

    # OpenStroke67-Poly End-to-End Pure-Geometry Decoder (0 HGB classifiers, dynamic multi-class + suffixes + Miệng gió)
    if req_engine == "e2e_v67" and how not in ("layers", "real") and not legacy:
        from openstroke.hvac_e2e_poly import decode_e2e_polygons

        t0 = time.perf_counter()
        sel = np.flatnonzero(d["prob"] >= thr)
        ops = np.asarray(d["attrs"]["op_counts"])
        stages: list[dict] = []
        obj_names = list(app_info.get("obj_class_names") or (d.get("group_objects") or {}).get("names") or [])
        objects, cls, inst = decode_e2e_polygons(
            d["segs"], d["prob"], d.get("edges"), d.get("oprob"), obj_names, ops[:, 1] > 0,
            thr=thr, other_thr=0.50, edges_are_probs=True, length=d.get("length"), attrs=d["attrs"],
            include_mieng_gio=True, apply_suffixes=True, signed=True, timing_out=stages,
        )
        t_vis = time.perf_counter()
        sobj = segment_objects(objects, d["segs"], d["prob"] >= thr)
        ocls_idx = np.asarray([class_of(o.get("shape_name")) or 0 for o in objects] + [0], np.int64)
        seg_extra = {"sinst": b64(sobj.astype(np.int32)), "scls": b64(np.where(sobj >= 0, ocls_idx[sobj], 0).astype(np.int8))}
        # Map per-shape cls into HVAC_CLASSES indices so viewer stroke coloring matches polys consistently
        cls_hvac = np.zeros(len(d["prob"]), dtype=np.int8)
        for oid_i, o in enumerate(objects):
            k = class_of(o.get("shape_name")) or 0
            if k > 0:
                cls_hvac[inst == oid_i] = np.int8(k)
        counts, polys = {}, []
        grown = _grown_many([o.get("vertices") or [] for o in objects])
        for o, gv in zip(objects, grown):
            k = class_of(o.get("shape_name"))
            n = HVAC_CLASSES[k] if k else str(o.get("shape_name") or "khác")
            counts[n] = counts.get(n, 0) + 1
            v = o.get("vertices") or []
            polys.append({"c": HVAC_CLASSES[k] if k else str(o.get("shape_name") or "khác"),
                          "name": o.get("shape_name"), "score": o.get("score"),
                          "refined": o.get("refined"),
                          "v": np.round(np.asarray(v, float), 1).tolist() if len(v) >= 3 else [], "g": gv})
        stages.append({"stage": "Chuẩn bị hiển thị (segment map + buffer)", "kind": "logic", "ms": round((time.perf_counter() - t_vis) * 1000.0, 2), "detail": f"{len(objects)} obj"})
        tot_s = time.perf_counter() - t0
        timing = _build_timing_summary(stages, tot_s)
        eng_label = HVAC_ENGINE_LABELS["e2e_v67"]
        _log_post_timing(doc["name"], job["page"], eng_label, thr, f"{len(objects)} object", timing)
        return {
            "system": "hvac", "engine": "e2e_v67", "engine_label": eng_label, "thr": thr, "how": "e2e_v67",
            "refine": False, "faces": False, "legacy": False, "logic_objects": 0,
            "dropped": 0, "added_faces": len(objects), "fixed": {}, "end2end": True,
            "selected": int(len(sel)), "objects": len(objects), "texts": 0, "counts": counts,
            "classes": list(HVAC_CLASSES), "cls": b64(cls_hvac), "inst": b64(inst.astype(np.int32)),
            "polys": polys, **seg_extra, "micro_stages": None, "seconds": round(tot_s, 2), "timing": timing,
        }

    # F324: micro-dash duct walls the stroke head scores ~0.01 although the model links them to a confident elbow
    # (OpenStroke61 / 62 same_obj edges; measured on E180 os62 only, so gated on its class-agnostic objects)
    g_src = (d.get("group_objects") or {}).get("source")
    lift_extra: dict = {}
    if g_src in ("obj_v61", "obj_v67") and d.get("edges") is not None and how not in ("layers", "real") and not legacy:
        from openstroke.obj_groups import promote_dash_chains

        p_up, _lifted = promote_dash_chains(d["prob"], d["edges"], d["segs"], d["length"], d["attrs"], thr=thr, edge_logits=False)
        if _lifted.any():
            d = {**d, "prob": p_up}
            lift_extra = {"lifted": b64(_lifted.astype(np.uint8)), "n_lifted": int(_lifted.sum())}

    # Micro-Model CPU engines (work uniformly for BOTH stroke-only AND group-head models!)
    if req_engine in ("micro_2m", "micro_4m") and how not in ("layers", "real") and not legacy:
        from openstroke.hvac_micro import predict_micro_hvac

        t0 = time.perf_counter()
        sel = np.flatnonzero(d["prob"] >= thr)
        ops = np.asarray(d["attrs"]["op_counts"])
        stages: list[dict] = []
        micro_trace: dict = {}
        objects, cls, inst = predict_micro_hvac(
            d["segs"], d["prob"], ops[:, 1] > 0, suite,
            engine=req_engine, thr=thr, length=d.get("length"), attrs=d["attrs"],
            timing_out=stages, trace_out=micro_trace,
        )
        t_vis = time.perf_counter()
        sobj = segment_objects(objects, d["segs"], d["prob"] >= thr)
        ocls = np.asarray([class_of(o.get("shape_name")) or 0 for o in objects] + [0], np.int64)
        seg_extra = {"sinst": b64(sobj.astype(np.int32)), "scls": b64(np.where(sobj >= 0, ocls[sobj], 0).astype(np.int8))}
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
        stages.append({"stage": "Chuẩn bị hiển thị (segment map + buffer)", "kind": "logic", "ms": round((time.perf_counter() - t_vis) * 1000.0, 2), "detail": f"{len(objects)} obj"})
        tot_s = time.perf_counter() - t0
        timing = _build_timing_summary(stages, tot_s)
        eng_label = HVAC_ENGINE_LABELS.get(req_engine, req_engine)
        _log_post_timing(doc["name"], job["page"], eng_label, thr, f"{len(objects)} object", timing)
        return {
            "system": "hvac", "engine": req_engine, "engine_label": eng_label, "thr": thr, "how": req_engine,
            "refine": False, "faces": True, "legacy": False, "logic_objects": 0,
            "dropped": 0, "added_faces": len(objects), "fixed": {}, "end2end": False,
            "selected": int(len(sel)), "objects": len(objects), "texts": 0, "counts": counts,
            "classes": list(HVAC_CLASSES), "cls": b64(cls.astype(np.int8)), "inst": b64(inst.astype(np.int32)),
            "polys": polys, **seg_extra, **lift_extra, "micro_stages": micro_trace, "seconds": round(tot_s, 2), "timing": timing,
        }

    # Production faces_first_hybrid (works for both group_objects and stroke-only models when hvac_faces.joblib exists)
    if how not in ("layers", "real") and not legacy:
        t0 = time.perf_counter()
        sel = np.flatnonzero(d["prob"] >= thr)
        clf = faces_classifier() if faces else None
        stages = []
        seg_extra = {}
        if clf is not None:
            ops = np.asarray(d["attrs"]["op_counts"])
            objects, cls, inst = faces_first_hybrid(
                d["segs"], d["prob"], ops[:, 1] > 0, d["length"], *clf, d.get("group_objects"),
                thr=thr, attrs=d["attrs"], timing_out=stages,
            )
            t_vis = time.perf_counter()
            sobj = segment_objects(objects, d["segs"], d["prob"] >= thr)
            ocls = np.asarray([class_of(o.get("shape_name")) or 0 for o in objects] + [0], np.int64)
            seg_extra = {"sinst": b64(sobj.astype(np.int32)), "scls": b64(np.where(sobj >= 0, ocls[sobj], 0).astype(np.int8))}
            how_used, e2e = "faces_hybrid", False
        elif d.get("group_objects") is not None and d["group_objects"].get("source") not in ("obj_v61", "obj_v67"):   # class-agnostic objects name nothing
            t_g = time.perf_counter()
            objects, cls, inst = hybrid_group_objects(
                d["segs"], d["prob"], d["length"], d["group_objects"], face_objects=None, thr=thr
            )
            dampers = detect_inner_mieng_gio(objects, d["segs"], attrs=d["attrs"])
            if dampers:
                objects = list(objects) + dampers
            stages.append({"stage": "Group head objects + Miệng gió", "kind": "logic", "ms": round((time.perf_counter() - t_g) * 1000.0, 2), "detail": f"{len(objects)} obj"})
            t_vis = time.perf_counter()
            how_used, e2e = "end2end", True
        else:
            objects = None  # fall through to legacy AI_Takeoff subprocess if neither faces nor group_objects exists

        if objects is not None:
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
            stages.append({"stage": "Chuẩn bị hiển thị (segment map + buffer)", "kind": "logic", "ms": round((time.perf_counter() - t_vis) * 1000.0, 2), "detail": f"{len(objects)} obj"})
            tot_s = time.perf_counter() - t0
            timing = _build_timing_summary(stages, tot_s)
            eng_label = HVAC_ENGINE_LABELS["legacy_v21"]
            _log_post_timing(doc["name"], job["page"], eng_label, thr, f"{len(objects)} object", timing)
            return {
                "system": "hvac", "engine": "legacy_v21", "engine_label": eng_label, "thr": thr, "how": how_used,
                "refine": False, "faces": clf is not None, "legacy": False, "logic_objects": 0,
                "dropped": 0, "added_faces": len(objects) if clf is not None else 0, "fixed": {}, "end2end": e2e,
                "selected": int(len(sel)), "objects": len(objects), "texts": 0, "counts": counts,
                "classes": list(HVAC_CLASSES), "cls": b64(cls.astype(np.int8)), "inst": b64(inst.astype(np.int32)),
                "polys": polys, **seg_extra, **lift_extra, "micro_stages": None, "seconds": round(tot_s, 2), "timing": timing,
            }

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
            "micro_stages": None, "seconds": round(time.time() - t0, 1)}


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
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # the browser left (reload, re-drop, tab closed) before the reply: nothing to send, not an error
            self.close_connection = True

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
                    st[page] = ("done" if j and j["done"] else "error" if j and j["error"] else "run" if j and j["started"]
                                else "queue" if j else "wait")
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
                if q.get("hvac_engine"):
                    APP["hvac_engine"] = str(q["hvac_engine"]).strip().lower()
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
                                   "sizes": info["sizes"], "jobs": {}, "order": [], "runner": False, "lock": threading.Lock()}
                # no page runs yet: each page starts when the user opens it (/api/run → want)
                self.send_json({"doc": did, "name": doc["name"], "pages": info["pages"]})
            elif u.path == "/api/run":
                a = json.loads(self.body() or b"{}")
                if APP["error"]:
                    raise RuntimeError(APP["error"])
                if a.get("system"):
                    APP["post_system"] = str(a["system"]).strip().lower()
                if a.get("hvac_engine"):
                    APP["hvac_engine"] = str(a["hvac_engine"]).strip().lower()
                if a.get("thr") is not None:
                    APP["post_thr"] = round(max(0.01, min(0.99, float(a["thr"]))), 2)
                doc = DOCS[a["doc"]]
                job = want(doc, max(1, min(int(a["page"]), doc["pages"])))
                self.send_json({"job": job["id"]})
            elif u.path == "/api/v68_objects":
                a = json.loads(self.body() or b"{}")
                job = JOBS[a["job"]]
                d = job["data"]
                if d.get("poly_v68_raw") is None:
                    raise RuntimeError("Model hiện tại không có đầu ra polygon khép kín (OpenStroke68-Poly).")
                fg_val = round(max(0.05, min(0.95, float(a.get("fg_thr", APP.get("v68_fg_thr") or 0.45)))), 2)
                suf_val = bool(a.get("with_suffix", APP.get("v68_suffix", False)))
                APP["v68_fg_thr"] = fg_val
                APP["v68_suffix"] = suf_val
                packed = _pack_v68_objects(d["poly_v68_raw"], d["segs"], d.get("attrs"), prob=d.get("prob"), fg_thr=fg_val, with_suffix=suf_val)
                if job.get("result") is not None:
                    job["result"].update(packed)
                self.send_json(packed)
            elif u.path == "/api/v68_rebuild":
                a = json.loads(self.body() or b"{}")
                job = JOBS[a["job"]]
                if not job.get("done") or job["data"].get("poly_v68_raw") is None:
                    raise RuntimeError("Trang chưa chạy xong hoặc model không trả object khép kín.")
                thr_val = round(max(0.01, min(0.99, float(a["thr"]))), 2)
                fg_val = round(max(0.05, min(0.95, float(a.get("fg_thr", APP.get("v68_fg_thr") or 0.45)))), 2)
                suf_val = bool(a.get("with_suffix", APP.get("v68_suffix", False)))
                APP.update(post_thr=thr_val, v68_fg_thr=fg_val, v68_suffix=suf_val)
                self.send_json(rebuild_v68_objects(job, thr_val, fg_val, suf_val))
            elif u.path == "/api/raw_objects":
                a = json.loads(self.body() or b"{}")
                job = JOBS[a["job"]]
                d = job["data"]
                if d.get("oprob") is None:
                    raise RuntimeError("Model hiện tại không có đầu ra object đa lớp (OpenStroke67-Poly).")
                thr_val = round(max(0.01, min(0.99, float(a.get("thr", APP.get("post_thr") or 0.40)))), 2)
                oth_val = round(max(0.05, min(0.99, float(a.get("other_thr", APP.get("other_thr") or 0.75)))), 2)
                APP["post_thr"] = thr_val
                APP["other_thr"] = oth_val
                app_info = APP.get("info") or {}
                mnames = list(app_info.get("obj_class_names") or (d.get("group_objects") or {}).get("names") or [])
                packed = _pack_raw_v67_objects(
                    d["prob"], d.get("edges"), d["oprob"], d["length"], d["segs"], mnames,
                    thr=thr_val, other_thr=oth_val,
                )
                if job.get("result") is not None:
                    job["result"].update(packed)
                self.send_json(packed)
            elif u.path == "/api/logic":
                a = json.loads(self.body() or b"{}")
                job = JOBS[a["job"]]
                sys_arg = a.get("system")
                if sys_arg:
                    APP["post_system"] = str(sys_arg).strip().lower()
                eng_arg = a.get("hvac_engine")
                if eng_arg:
                    APP["hvac_engine"] = str(eng_arg).strip().lower()
                thr_val = round(float(a["thr"]), 2)
                APP["post_thr"] = thr_val
                logic_res = run_logic(job, thr_val, system=sys_arg, hvac_engine=eng_arg)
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
