"""Inference and deployment interface (OpenOBB-style): vector payload -> raw per-shape predictions.

    from openstroke import OpenStroke
    model = OpenStroke("best.pt")                         # auto GPU (bf16 + fused Conv/BN + channels_last) or CPU
    results = model.predict("page-0001.v0.json.gz")       # or model(payload_dict), folder, glob, or list of sources
    for r in results:
        r.prob, r.valid, r.edges, r.groups, r.speed       # strictly RAW outputs; post-processing lives in a separate module

No ``mode`` (discipline) is required: modern OpenStroke checkpoints are purely vector-driven (``mode_input=False``),
so any model trained on HVAC / FIRE / PLUMBING / custom vector datasets runs through the exact same interface.
Legacy ``Predictor`` is retained for full backward compatibility (``mode`` is now optional).
"""
from __future__ import annotations

import ctypes
import glob as _glob
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import log
from .results import Results, Strokes
from .sources import load_payload, load_source  # noqa: F401  (re-exported for callers)

_CPU_RUNTIME_CONFIGURED = False


def gpu_batch_size(dev) -> int:
    """Windows of one inference pass: 1 on the CPU, up to ``GPU_BATCH`` where they fit (1.3 to 1.6 GB each; two at once take 12 % less time
    per window than one, F385)."""
    if dev.type == "cpu":
        return 1
    from . import gpu

    info = gpu.gpu_info(dev)
    return GPU_BATCH if info is None or not info.memory_gb else max(1, min(GPU_BATCH, int((info.memory_gb - 1.0) / 1.5)))


def _configure_cpu_runtime() -> None:
    """Eliminate Windows 11 EcoQoS E-core throttling & OpenMP spin-wait stalls on CPU (exact parity, 3.8x-5.5x on multi-window)."""
    global _CPU_RUNTIME_CONFIGURED
    import torch

    torch.set_flush_denormal(True)
    if _CPU_RUNTIME_CONFIGURED:
        return
    _CPU_RUNTIME_CONFIGURED = True
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetProcessInformation.restype = wintypes.BOOL

            class _PPTS(ctypes.Structure):
                _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

            # ProcessPowerThrottling (4): PROCESS_POWER_THROTTLING_EXECUTION_SPEED (1), State=0 (opt out of EcoQoS)
            proc = k32.GetCurrentProcess()
            st = _PPTS(1, 1, 0)
            k32.SetProcessInformation(proc, 4, ctypes.byref(st), ctypes.sizeof(st))
            k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.SetPriorityClass.restype = wintypes.BOOL
            k32.SetPriorityClass(proc, 0x00000020)  # NORMAL_PRIORITY_CLASS
        except Exception:
            pass
        try:
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            k32.GetModuleHandleW.restype = wintypes.HMODULE
            if k32.GetModuleHandleW("libiomp5md.dll"):
                iomp = ctypes.CDLL("libiomp5md.dll")
                iomp.kmp_set_blocktime.argtypes = [ctypes.c_int]
                iomp.kmp_set_blocktime(0)
        except Exception:
            pass

#: window used when a checkpoint does not record its training arguments (first v1 trainer)
DEFAULT_WINDOW = {"openstroke1": 4096, "openstroke2": 65536, "openstroke3": 65536, "openstroke4": 65536}
GPU_BATCH = 4
PAYLOAD_EXT = (".json", ".gz", ".zst", ".hvc", ".hvc1")
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


def _device(device=None):
    """'auto' | None | 'cpu' | 0 | '0' | 'cuda' | 'cuda:1' -> torch.device (matches OpenOBB). A GPU this PyTorch build
    cannot run (no kernels for its architecture, failed smoke test) falls back to the CPU with a warning (openstroke.gpu)."""
    from .gpu import resolve_device

    return resolve_device(device)


def compile_mode(compile=None) -> str | None:
    """``compile=`` of OpenStroke / predict (as OpenOBB): False (off), True ('default') or a torch.compile mode name.
    When None, reads ``OPENSTROKE_COMPILE`` (default off)."""
    if compile is None:
        compile = os.environ.get("OPENSTROKE_COMPILE", "0")
    if isinstance(compile, str):
        v = compile.strip().lower()
        if v in ("", "0", "false", "no", "off", "none"):
            return None
        if v in ("1", "true", "yes", "on"):
            return "default"
        if v not in COMPILE_MODES:
            raise ValueError(f"compile={compile!r}: use True / False or one of {', '.join(COMPILE_MODES)}")
        return v
    return "default" if compile else None


def validate_payload(payload: Any) -> Any:
    """Validate an incoming page payload (legacy ``dict``, columnar ``HicasVecPage``, or raw/compressed bytes)."""
    from .hicasvec import decode_bytes, is_hicasvec_page

    if is_hicasvec_page(payload):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        decoded = decode_bytes(payload, prefer_columnar=True)
        return decoded if is_hicasvec_page(decoded) else validate_payload(decoded)
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict, HicasVecPage, or encoded bytes, got {type(payload).__name__}")
    shapes = payload.get("shapes")
    if shapes is None:
        raise ValueError("payload is missing required key 'shapes'")
    if not isinstance(shapes, (list, tuple)):
        raise TypeError(f"payload['shapes'] must be a list of shape dicts, got {type(shapes).__name__}")
    return payload


def _is_payload_file(p: Path) -> bool:
    from .hicasvec import is_hicasvec_file

    name = p.name.lower()
    if ".view." in name or name.endswith(".svg.gz"):
        return False
    return is_hicasvec_file(p) or name.endswith(".json") or name.endswith(".json.gz") or name.endswith(".json.zst")


def _payload_files(s: str) -> list[Path]:
    p = Path(s)
    if any(ch in s for ch in "*?["):
        files = sorted(Path(f) for f in _glob.glob(s, recursive=True) if Path(f).is_file() and _is_payload_file(Path(f)))
    elif p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and _is_payload_file(f))
    elif not p.exists():
        raise FileNotFoundError(f"{s} does not exist")
    elif not _is_payload_file(p):
        raise ValueError(f"unsupported payload source {s!r} (expected .hvc1.zst/.hvc1.gz/.json/.json.gz)")
    else:
        files = [p]
    return files


def list_sources(source: Any) -> list[tuple[str, Any]]:
    """Normalize ``source`` -> list of ``(name, payload | loader)`` (lazy file loading, as OpenOBB).

    Accepts: a payload ``dict``, a columnar ``HicasVecPage``, raw/compressed ``bytes`` (HVC1 or JSON),
    a ``.hvc1.zst`` / ``.hvc1.gz`` / ``.json`` / ``.json.gz`` path, a directory, a glob pattern,
    or a list/tuple mixing any of the above.
    """
    from .hicasvec import is_hicasvec_page

    if source is None:
        raise ValueError("source is required (dict, HicasVecPage, bytes, path, folder, glob, or list)")
    if is_hicasvec_page(source):
        return [("payload0.hvc1", source)]
    if isinstance(source, (bytes, bytearray, memoryview)):
        decoded = validate_payload(source)
        name = "payload0.hvc1" if is_hicasvec_page(decoded) else "payload0.json"
        return [(name, decoded)]
    if isinstance(source, dict):
        return [("payload0.json", validate_payload(source))]
    if isinstance(source, (list, tuple)):
        out: list[tuple[str, Any]] = []
        for i, item in enumerate(source):
            for name, src in list_sources(item):
                if name == "payload0.json":
                    name = f"payload{i}.json"
                elif name == "payload0.hvc1":
                    name = f"payload{i}.hvc1"
                out.append((name, src))
        return out
    if isinstance(source, (str, Path)):
        files = _payload_files(str(source))
        if not files:
            raise FileNotFoundError(f"no payload files (.hvc1.zst/.hvc1.gz/.json/.json.gz) found in {source}")
        return [(str(f), lambda f=f: validate_payload(load_source(f))) for f in files]
    raise TypeError(f"unsupported source type {type(source).__name__}: expected dict, HicasVecPage, bytes, path, folder, glob, or list")


def payload_arrays(
    payload: Any,
    mode: str | None = None,
    stem: str = "page",
    *,
    canonicalize: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build the E0 npz arrays of a payload page in memory (every label ``other``, no GT); returns (arrays, page info).

    Accepts a legacy ``dict``, a columnar ``HicasVecPage`` (zero-dict fast path), or raw/compressed ``bytes``.
    ``canonicalize=True`` (F273) splits compound stroked PDF paths (disconnected sub-paths or closed loop + inner
    detail lines merged by monochrome PDF exporters) into canonical geometric sub-shapes, preserving exact
    ``parent_index`` mapping back to the raw payload shapes in ``info``.
    """
    from .build import COORDINATE_FRAME, SCHEMA_VERSION, shape_attributes
    from .geometry import canonicalize_shapes, page_segments
    from .hicasvec import hvc_to_e0_arrays, is_hicasvec_page
    from .labels import LABEL_SCHEMA

    payload = validate_payload(payload)
    if is_hicasvec_page(payload):
        return hvc_to_e0_arrays(payload, mode=mode, stem=stem, canonicalize=canonicalize)
    raw_shapes = payload.get("shapes") or []
    if canonicalize:
        shapes, parent_index = canonicalize_shapes(raw_shapes, return_parents=True)
    else:
        shapes = raw_shapes
        parent_index = np.arange(len(raw_shapes), dtype=np.int64)
    meta = payload.get("document_metadata") or {}
    n = len(shapes)
    segs = page_segments(shapes)
    length = segs.shape_length().astype(np.float32)
    attrs = shape_attributes(shapes, segs)
    meta_dict = {
        "stem": stem,
        "mode": mode or "raw",
        "schema_version": SCHEMA_VERSION,
        "label_schema": LABEL_SCHEMA,
        "coordinate_frame": COORDINATE_FRAME,
        "source": "payload (inference, no GT)",
    }
    arrays = {
        "meta": np.array(json.dumps(meta_dict)),
        "label": np.zeros(n, np.uint8),
        "true_frac": np.zeros(n, np.float32),
        "length": length,
        "segments": segs.seg.astype(np.float32),
        "shape_offsets": segs.shape_offsets,
        "seg_inside": np.zeros(len(segs.seg), np.float32),
        "qa_suspicious_other": np.zeros(n, np.uint8),
        "gt_class": np.array([], dtype=str),
        "gt_coverage": np.zeros(0, np.float32),
        **attrs,
    }
    info = {
        "shapes": n,
        "raw_shapes": len(raw_shapes),
        "parent_index": parent_index,
        "canonicalized": bool(canonicalize and n != len(raw_shapes)),
        "width": float(meta.get("page_width") or 0),
        "height": float(meta.get("page_height") or 0),
        "segments": segs,
        "length": length,
        "attrs": attrs,
    }
    return arrays, info


def payload_npz(
    payload: dict,
    path: Path,
    mode: str | None = None,
    stem: str = "page",
    compress: bool = False,
    *,
    canonicalize: bool = True,
) -> dict[str, Any]:
    """Write the E0 npz fields of a payload page with every label ``other`` (no GT); returns page info."""
    arrays, info = payload_arrays(payload, mode=mode, stem=stem, canonicalize=canonicalize)
    (np.savez_compressed if compress else np.savez)(path, **arrays)
    return info


def _compile_submodules(model, device, mode: str | None) -> bool:
    """Optionally compile the heavy CNN trunk of ImageBranch on GPU (exact parity, graceful fallback as OpenOBB)."""
    import torch

    if mode is None or not hasattr(torch, "compile"):
        return False
    if torch.device(device).type == "cpu":
        log.warn("compile: CPU inductor compilation is skipped; running eager")
        return False
    from .gpu import gpu_info

    info = gpu_info(device)
    if info is not None and not info.compile_ok:
        log.warn(f"compile: Triton needs sm_70+, {info.name} is {info.sm}; running eager")
        return False
    img = getattr(model, "img", None)
    if img is None:
        return False
    try:
        if getattr(img, "stem", None) is not None:
            img.stem = torch.compile(img.stem, mode=mode, dynamic=True)
            img.layer2 = torch.compile(img.layer2, mode=mode, dynamic=True)
            img.layer3 = torch.compile(img.layer3, mode=mode, dynamic=True)
            if getattr(img, "layer4", None) is not None:
                img.layer4 = torch.compile(img.layer4, mode=mode, dynamic=True)
        if getattr(img, "cad_stem", None) is not None:
            img.cad_stem = torch.compile(img.cad_stem, mode=mode, dynamic=True)
        return True
    except Exception as exc:
        log.warn(f"compile={mode!r} failed ({type(exc).__name__}: {exc}); running eager")
        return False


def _load_checkpoint_into_model(ck_path: Path, dev, *, fuse: bool = True, channels_last: bool | None = None):
    """Load any OpenStroke training or stripped deploy checkpoint -> (model, meta dict).

    ``channels_last=None``: NHWC conv weights where they pay (CPU, half precision on tensor cores; openstroke.gpu)."""
    import torch

    from . import gpu

    from .models import canonical_arch, from_config, load_weights
    from .models.image_branch import fuse_image_branch

    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if "config" not in ck:
        kind = f"OpenOBB {ck.get('version', '')}" if "classes" in ck else "không phải model nét OpenStroke"
        raise ValueError(f"{ck_path.name}: checkpoint {kind}. Chỉ nạp được checkpoint model nét OpenStroke (.pt).")

    config = dict(ck["config"])
    arch = canonical_arch(config.get("arch"))
    model = from_config(config, weights_follow=True)
    raw_sd = (ck.get("ema") or {}).get("module") or ck["model"]
    # Stripped half=True deploy checkpoints store float16 weights -> promote cleanly back to float32 before loading
    sd = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float16 else v) for k, v in raw_sd.items()}
    load_weights(model, sd)

    if config.get("no_layers"):
        model.config["no_layers"] = True

    if dev.type == "cuda":
        # TF32 where it exists; cudnn.benchmark OFF for inference: the image branch renders windows at up to 48 sizes and
        # autotuning every conv for each new size made the first pages slower on the GPU than on the CPU
        gpu.configure(dev, train=False)
    else:
        _configure_cpu_runtime()

    model.to(dev).eval().requires_grad_(False)
    if channels_last is None:
        channels_last = gpu.channels_last_ok(dev, gpu.amp_dtype(dev))
    if fuse:
        fuse_image_branch(model, channels_last=channels_last)

    args = ck.get("args") or {}
    default_mode = ck.get("default_mode")
    if default_mode is None:
        m_arg = str(args.get("modes") or "").strip().lower()
        if m_arg in ("fire", "hvac", "plumbing"):
            default_mode = m_arg

    meta = {
        "config": config,
        "arch": arch,
        "window": int(ck.get("window") or args.get("window") or DEFAULT_WINDOW.get(arch, 65536)),
        "threshold": float(ck.get("threshold", 0.5)),
        "tta": int(ck.get("tta", 1)),
        "val_f2": ck.get("val_f2"),
        "epoch": ck.get("epoch"),
        "mode_input": bool(config.get("mode_input", False)),
        "default_mode": default_mode,
        "feature_names": ck.get("feature_names"),
        "deploy": bool(ck.get("deploy", False)),
    }
    return model, meta


@dataclass
class PolyState:
    """What the stroke pass of one page leaves for the closed-polygon head (``OpenStroke.build_objects``); never modified."""

    inputs: dict[str, Any] | None
    dedup_keep: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        """Memory the state keeps alive (arrays and tensors, GPU ones included)."""
        seen, total, todo = set(), 0, [self.inputs, self.dedup_keep]
        while todo:
            v = todo.pop()
            if v is None or id(v) in seen:
                continue
            seen.add(id(v))
            if isinstance(v, dict):
                todo.extend(v.values())
            elif isinstance(v, (tuple, list)):
                todo.extend(v)
            elif hasattr(v, "nbytes"):
                total += int(v.nbytes)
            elif hasattr(v, "__dict__"):
                todo.extend(vars(v).values())
        return total


class OpenStroke:
    """OpenOBB-style deployment & training entry point for OpenStroke vector models.

    Deployment (raw inference only — post-processing is kept in a separate module, no ``mode`` needed):

        from openstroke import OpenStroke
        model = OpenStroke("best.pt")
        for r in model.predict("page-0001.v0.json.gz"):      # or model(payload_dict)
            print(r.prob, r.valid, r.edges, r.groups, r.speed)

    Training from a named architecture or checkpoint:

        OpenStroke("openstroke45").train(data="datasets/e13_v4", epochs=15)
    """

    task = "stroke"

    def __init__(
        self,
        model: str | Path = "best.pt",
        *,
        device: str | int | None = None,
        batch: int | None = None,
        threads: int | None = None,
        workers: int = 1,
        compile: bool | str | None = None,
        fuse: bool = True,
    ):
        self.ckpt_path = str(model)
        self.path = Path(model)
        self._threads = threads
        self._workers = int(workers)
        self._batch_arg = batch
        self._fuse = bool(fuse)
        self.compile = compile_mode(compile)
        self.model = None
        self.device = None
        self.config: dict[str, Any] = {}
        self.arch: str = ""
        self.window: int = 65536
        self.threshold: float = 0.5
        self.tta: int = 1
        self.val_f2 = None
        self.epoch = None
        self.mode_input: bool = False
        self.default_mode: str | None = None
        self.feature_names = None
        self.deploy: bool = False
        self.batch: int = 1
        self.pool = None
        self.pool_error = None
        self.amp_dtype = None     # autocast dtype on CUDA (None = fp32), chosen per GPU by openstroke.gpu
        self.runtime = ""         # one line: device, precision, backend flags
        self.fallbacks: list[str] = []   # what the predictor had to give up on this machine since loading (also logged)

        if self.ckpt_path.lower().endswith(".pt") or self.path.is_file():
            if not self.path.exists():
                raise FileNotFoundError(self.ckpt_path)
            self._load(device=device, compile=self.compile)

    def _load(self, device=None, compile=None) -> None:
        import torch

        if self._threads:
            torch.set_num_threads(int(self._threads))
        dev = _device(device)
        model, meta = _load_checkpoint_into_model(self.path, dev, fuse=self._fuse)
        self.model = model
        self.device = dev
        self.config = meta["config"]
        self.arch = meta["arch"]
        self.window = meta["window"]
        self.threshold = meta["threshold"]
        self.tta = meta["tta"]
        self.val_f2 = meta["val_f2"]
        self.epoch = meta["epoch"]
        self.mode_input = meta["mode_input"]
        self.default_mode = meta["default_mode"]
        self.feature_names = meta["feature_names"]
        self.deploy = meta["deploy"]
        from .ribbon import resolve as _ribbon_resolve

        #: F279: read pages exactly as this checkpoint was trained (ribbon canonicalizer on / off); may be overridden by hand
        self.ribbon_canon: bool = _ribbon_resolve(self.config)
        self.batch = int(self._batch_arg) if self._batch_arg is not None else gpu_batch_size(dev)
        from . import gpu

        self.amp_dtype = gpu.amp_dtype(dev)
        self.runtime = gpu.describe(dev, self.amp_dtype)

        if self.pool is not None:
            self.pool.close()
            self.pool = None
        needs_inproc = (
            getattr(self.model, "obj_mlp", None) is not None
            or getattr(self.model, "edge_mlp", None) is not None
            or getattr(self.model, "obj_refiner_v61", None) is not None
            or getattr(self.model, "obj_refiner_v62", None) is not None
            or getattr(self.model, "obj_refiner_v63", None) is not None
            or getattr(self.model, "obj_refiner_v64", None) is not None
            or getattr(self.model, "obj_refiner_v65", None) is not None
            or getattr(self.model, "obj_refiner_v66", None) is not None
            or getattr(self.model, "obj_refiner_v67", None) is not None
            or getattr(self.model, "group_head", None) is not None
            or int(getattr(self.model, "stroke_classes", 1)) > 1
        )
        if dev.type == "cpu" and self._workers > 1 and not needs_inproc:
            from .parallel import WindowPool

            self.pool = WindowPool(self.path, self._workers, self._threads or torch.get_num_threads())

        mode = compile_mode(compile)
        self.compile = mode if _compile_submodules(self.model, dev, mode) else None
        self.fallbacks = []
        self._log_setup(device)

    def _log_setup(self, asked=None) -> None:
        """One line per load: what runs where, and which of it was chosen automatically. A warning when no GPU is used unasked."""
        import torch

        how = "set by the caller" if self._batch_arg is not None else "auto"
        line = (f"loaded {self.path.name} ({self.arch}) | {self.runtime} | batch {self.batch} ({how}) | window {self.window} | "
                f"compile {self.compile or 'off'}")
        if self.device.type == "cuda":
            try:
                free, total = torch.cuda.mem_get_info(self.device)
                line += f" | {free / 2**30:.1f} of {total / 2**30:.1f} GB VRAM free"
            except Exception:       # a figure for the log only
                pass
            log.info(line)
        elif str(asked).strip().lower().startswith("cpu"):
            log.info(line)
        else:
            log.warn(f"{line} | NO USABLE GPU, running on the CPU (pass device='cpu' if this is intended)")

    def _fell_back(self, msg: str) -> None:
        self.__dict__.setdefault("fallbacks", []).append(msg)
        log.warn(msg)

    def _resolve_mode(self, mode: str | None = None) -> str:
        if not self.mode_input:
            return mode or "raw"
        if mode:
            return str(mode)
        if self.default_mode:
            return self.default_mode
        return "hvac"

    def to(self, device) -> "OpenStroke":
        self._load(device=device, compile=self.compile)
        return self

    def eval(self) -> "OpenStroke":
        if self.model is not None:
            self.model.eval()
        return self

    def fuse(self) -> "OpenStroke":
        if self.model is not None:
            from .models.image_branch import fuse_image_branch

            from . import gpu

            fuse_image_branch(self.model, channels_last=gpu.channels_last_ok(self.device, self.amp_dtype))
        return self

    def describe(self) -> dict[str, Any]:
        from .train import describe_arch

        return {
            "checkpoint": str(self.path),
            "arch": describe_arch(self.config) if self.config else self.ckpt_path,
            "device": str(self.device) if self.device is not None else None,
            "window": self.window,
            "threshold": self.threshold,
            "stroke_classes": int(self.config.get("stroke_classes", 1) or 1),
            "class_names": list(self.config["class_names"]) if self.config.get("class_names") else None,
            "obj_classes": int(self.config.get("obj_classes", 0) or 0),
            "obj_class_names": list(self.config["obj_class_names"]) if self.config.get("obj_class_names") else None,
            "poly_v68": bool(self.config.get("poly_v68", False)),
            "poly_v69": bool(self.config.get("poly_v69", False)),
            "tta_used_in_val": self.tta,
            "val_f2": self.val_f2,
            "epoch": None if self.epoch is None else int(self.epoch) + 1,
            "mode_input": self.mode_input,
            "deploy": self.deploy,
            "compiled": bool(self.compile),
            "precision": "fp32" if self.amp_dtype is None else str(self.amp_dtype).replace("torch.", ""),
            "runtime": self.runtime,
            "batch": self.batch,
            "fallbacks": list(self.fallbacks),
            "ribbon_canon": bool(getattr(self, "ribbon_canon", True)),
        }

    def info(self, verbose: bool = True) -> str:
        n = sum(p.numel() for p in self.model.parameters()) if self.model is not None else 0
        d = self.describe()
        line = (
            f"OpenStroke ({d['arch']}): {n / 1e6:.2f}M params, device={d['device']}, "
            f"window={self.window}, threshold={self.threshold:.2f}, deploy={self.deploy}"
        )
        if verbose:
            print(line)
        return line

    def warmup(self, n_shapes: int = 256) -> float:
        """Warm up on synthetic payloads (recommended once on server startup); returns the time in ms.

        On CUDA a second, A1-size page also runs: the first real page then no longer pays for the CUDA context, cuBLAS /
        cuDNN handles, lazily loaded kernels and the allocator growing to full-size windows and images."""
        rng = np.random.default_rng(0)

        def synth(w: float, h: float, n: int) -> dict:
            p0 = rng.uniform(0.0, 1.0, (n, 2)) * (w, h)
            p1 = np.clip(p0 + rng.normal(0.0, 40.0, (n, 2)), 0.0, (w, h))
            return {
                "shapes": [
                    {"items": [["l", [float(a), float(b)], [float(c), float(d)]]], "type": "s",
                     "color": [0.0, 0.0, 0.0], "width": 0.35, "layer": "0"}
                    for (a, b), (c, d) in zip(p0, p1)
                ],
                "document_metadata": {"page_width": float(w), "page_height": float(h)},
            }

        pages = [synth(500.0, 500.0, int(n_shapes))]
        if self.device is not None and self.device.type == "cuda":
            pages.append(synth(2384.0, 1684.0, max(int(n_shapes), 4000)))
        t0 = time.perf_counter()
        for page in pages:
            self.predict(page, tta=1, verbose=False)
        return round((time.perf_counter() - t0) * 1e3, 1)

    def _to_cpu(self) -> None:
        """Move the loaded model to the CPU (the GPU cannot run this PyTorch build's kernels)."""
        import torch

        self.model.to("cpu")
        self.device = torch.device("cpu")
        self.amp_dtype = None
        if self._batch_arg is None:
            self.batch = 1
        _configure_cpu_runtime()

    def _run_guarded(self, fn, batch: int):
        """``fn(batch)`` with automatic fallbacks, each one logged: out of memory -> batch 1, then the CPU; a dtype / kernel the GPU does not support
        (bf16 on Turing, a missing SDPA / cuBLAS kernel) -> fp32; no kernel of this build runs on the GPU -> CPU."""
        import torch

        from . import gpu

        def vram() -> str:
            try:
                free, total = torch.cuda.mem_get_info(self.device)
                return f"{free / 2**30:.1f} of {total / 2**30:.1f} GB free"
            except Exception:       # a figure for the log only
                return "free memory unknown"

        for _ in range(4):
            try:
                out = fn(batch)
                if self.amp_dtype == torch.float16 and getattr(self.model, "_fp16_unsafe", False):     # logged by predict_page
                    self.amp_dtype = None
                    self.runtime = gpu.describe(self.device, None)
                    self.fallbacks.append("fp16 overflowed: fp32 from now on, slower")
                return out
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    self._fell_back(f"GPU out of memory even at batch 1 ({vram()}): this model now runs on the CPU, MUCH SLOWER, "
                                    f"until it is loaded again")
                    self._to_cpu()
                    self.runtime = gpu.describe(self.device, self.amp_dtype)
                    continue
                self._fell_back(f"GPU out of memory at batch {batch} ({vram()}): batch 1 from now on, slower, until the model is loaded again")
                self.batch = batch = 1
            except RuntimeError as exc:
                if self.device is None or self.device.type != "cuda":
                    raise
                if self.amp_dtype is not None and gpu.is_precision_error(exc):
                    self._fell_back(f"{gpu.dtype_name(self.amp_dtype)} failed on this GPU ({type(exc).__name__}: "
                                    f"{str(exc)[:200]}): fp32 from now on, slower")
                    self.amp_dtype = None
                elif gpu.is_kernel_error(exc):
                    self._fell_back(f"this PyTorch build cannot run on the GPU ({str(exc)[:200]}): this model now runs on the CPU, "
                                    f"MUCH SLOWER")
                    self._to_cpu()
                    batch = self.batch
                else:
                    raise
                self.runtime = gpu.describe(self.device, self.amp_dtype)
        return fn(batch)

    def strip(self, out: str | Path | None = None, half: bool = False) -> str:
        """Export a stripped deployment checkpoint (no training paths/args; optional fp16 weights)."""
        from .strip import strip as _strip

        return _strip(self.path, out=out, half=half)

    def __call__(self, source: Any, **kw):
        return self.predict(source, **kw)

    def _predict_one(
        self,
        payload: dict,
        path_name: str,
        *,
        mode: str | None = None,
        tta: int = 1,
        batch: int | None = None,
        include_groups: bool = True,
        include_edges: bool = True,
        include_info: bool = False,
        group_strokes: bool = False,
        canonicalize: bool = True,
        on_stage=None,
        save_dir: Path | None = None,
        prop_thr: float | None = None,
        keep_state: bool = False,
        auto_scale: bool | None = None,
    ) -> Results:
        import torch

        from .data import page_from_arrays
        from .engine.trainer import predict_page
        from .features import FEATURE_NAMES
        from .train import describe_arch

        if self.feature_names is not None and tuple(self.feature_names) != tuple(FEATURE_NAMES):
            raise ValueError("checkpoint was trained on another feature set than this code version")
        if group_strokes and getattr(self.model, "edge_mlp", None) is None and getattr(self.model, "obj_refiner_v61", None) is None and getattr(self.model, "obj_refiner_v62", None) is None and getattr(self.model, "obj_refiner_v63", None) is None and getattr(self.model, "obj_refiner_v64", None) is None and getattr(self.model, "obj_refiner_v65", None) is None and getattr(self.model, "obj_refiner_v66", None) is None and getattr(self.model, "obj_refiner_v67", None) is None:
            raise ValueError("group_strokes needs a checkpoint with a same-object edge head")

        eff_mode = self._resolve_mode(mode)
        eff_batch = max(int(batch), 1) if batch is not None else self.batch
        if self.fallbacks and self.device.type == "cpu":
            log.warn(f"still on the CPU after a fallback: {self.fallbacks[-1]}")
        eff_tta = max(int(tta), 1)

        t0 = time.perf_counter()
        if on_stage:
            on_stage("features", 0, 0)
        arrays, info = payload_arrays(payload, mode=eff_mode, canonicalize=canonicalize)
        n_shapes = info["shapes"]
        dedup_keep = dedup_map = None
        arrays_in = arrays
        if bool(self.config.get("dedup_coincident", False)) and n_shapes > 1:
            from .geometry import coincident_duplicate_map, slice_e0_arrays

            keep_idx, orig_to_compact = coincident_duplicate_map(arrays)
            if len(keep_idx) < n_shapes:
                arrays_in = slice_e0_arrays(arrays, keep_idx)
                dedup_keep = keep_idx
                dedup_map = orig_to_compact
        n_eff = len(dedup_keep) if dedup_keep is not None else n_shapes

        graph: bool | str = (
            bool(self.config.get("relations", 0))
            or "graph" in (self.config.get("mixers") or [])
            or bool(self.config.get("rel_attn", 0))
            or bool(self.config.get("edge_head"))
            or bool(self.config.get("group_head"))
        )
        if self.config.get("continuation"):
            graph = "continuation"
        elif self.config.get("facing_edges"):
            graph = "facing"
        elif self.config.get("contact_links"):   # OpenStroke53 (F289): contact / draw-order links for the rescue blocks
            graph = "contact"
        from .ribbon import enabled as _ribbon_enabled

        with _ribbon_enabled(bool(getattr(self, "ribbon_canon", True))):
            page = page_from_arrays(arrays_in, "page", mode=eff_mode, graph=graph, no_layers=bool(self.config.get("no_layers")))
        t1 = time.perf_counter()

        prob = np.zeros(n_eff, np.float32)
        valid = np.zeros(n_eff, bool)
        if len(page):
            valid[page.index] = True

        if on_stage:
            on_stage("model", 0, 0)

        pc_out = e_out = g_out = c_out = h_out = None
        n_scls = int(getattr(self.model, "stroke_classes", 1))
        has_obj_v67_cls = getattr(self.model, "obj_refiner_v67", None) is not None and int(getattr(self.model, "obj_classes", 0)) >= 2
        has_poly_v68 = (
            getattr(self.model, "poly_head_v68", None) is not None
            or getattr(self.model, "poly_head_v69", None) is not None
        )
        if len(page):
            on_batch = (lambda done, total: on_stage("model", done, total)) if on_stage else None
            has_cls = getattr(self.model, "obj_mlp", None) is not None or has_obj_v67_cls
            has_edge = (getattr(self.model, "edge_mlp", None) is not None or getattr(self.model, "obj_refiner_v61", None) is not None or getattr(self.model, "obj_refiner_v62", None) is not None or getattr(self.model, "obj_refiner_v63", None) is not None or getattr(self.model, "obj_refiner_v64", None) is not None or getattr(self.model, "obj_refiner_v65", None) is not None or getattr(self.model, "obj_refiner_v66", None) is not None or getattr(self.model, "obj_refiner_v67", None) is not None) and (include_edges or include_groups or group_strokes or has_poly_v68)
            has_group = (getattr(self.model, "group_head", None) is not None) and include_groups
            has_scls = n_scls > 1
            p = None
            if self.pool is not None and not (has_cls or has_edge or has_group or has_scls or has_poly_v68):
                with tempfile.TemporaryDirectory() as td:
                    npz = Path(td) / "page.npz"
                    np.savez(npz, **arrays_in)
                    p = self.pool.predict(page, npz, eff_mode, graph, self.window, eff_tta, on_batch)
                if p is None and self.pool:
                    self.pool_error = self.pool.error
                    self._fell_back(f"the CPU worker pool failed ({self.pool_error}): one process from now on, slower")
                    self.pool.close()
                    self.pool = None
            if p is None:
                outs: dict = {}

                def run(batch_size):
                    outs.update(pc=[] if has_cls else None, e=[] if has_edge else None, g=[] if has_group else None,
                                c=[] if has_scls else None, h=[] if has_poly_v68 else None)
                    return predict_page(
                        self.model, page, self.window, self.device, batch=batch_size, tta=eff_tta, amp_dtype=self.amp_dtype,
                        on_batch=on_batch, obj_out=outs["pc"], edge_out=outs["e"], group_out=outs["g"], cls_out=outs["c"],
                        h_out=outs["h"],
                    )

                p = self._run_guarded(run, eff_batch)
                pc_out, e_out, g_out, c_out, h_out = outs["pc"], outs["e"], outs["g"], outs["c"], outs["h"]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            prob[page.index] = p
        t2 = time.perf_counter()

        cls_prob = None
        class_names = None
        if n_scls > 1:
            from .metrics import resolve_class_names

            class_names = resolve_class_names(n_scls, self.config.get("class_names"))
            cls_prob = np.zeros((n_eff, n_scls), np.float32)
            cls_prob[:, 0] = 1.0
            if c_out and len(page):
                cls_prob[page.index] = c_out[0]

        oprob = None
        if pc_out:
            if has_obj_v67_cls:
                k_obj = int(pc_out[0].shape[1])
                oprob = np.zeros((n_eff, k_obj), np.float32)
                oprob[:, 0] = 1.0
                if len(page):
                    oprob[page.index] = pc_out[0].astype(np.float32)
            else:
                from .objects import N_CLASSES

                oprob = np.zeros((n_eff, N_CLASSES), np.float32)
                c = min(int(pc_out[0].shape[1]), N_CLASSES)
                oprob[page.index, :c] = pc_out[0][:, :c]

        edges = None
        e_logits_out = None
        if e_out and (include_edges or group_strokes):
            ep_idx = page.index[e_out[0][0]] if len(e_out[0][0]) else np.zeros((0, 2), np.int64)
            e_logits_out = e_out[0][1].astype(np.float32, copy=False)
            ep_pr = (1.0 / (1.0 + np.exp(-np.clip(e_logits_out.astype(np.float64), -20.0, 20.0)))).astype(np.float32)
            edges = (ep_idx, ep_pr)

        groups = None
        extra: dict[str, Any] = {}
        if g_out and len(page):
            from .models.group_head import OBJ8_CLASSES, supplement_fg_edges
            from .stroke_groups import stroke_instances

            p_page = prob[page.index]
            e_pairs, e_logits = e_out[0] if e_out else (np.zeros((0, 2), np.int64), np.zeros(0, np.float32))
            e_pairs, e_logits = supplement_fg_edges(
                self.model, g_out[0][0], page, p_page, self.threshold, e_pairs, e_logits,
                info.get("segments"), n_eff, self.device,
            )
            if include_edges and len(e_pairs):
                e_logits_out = e_logits.astype(np.float32, copy=False)
                edges = (
                    page.index[e_pairs],
                    (1.0 / (1.0 + np.exp(-np.clip(e_logits_out.astype(np.float64), -20.0, 20.0)))).astype(np.float32),
                )
            inst_p = (
                stroke_instances(p_page, self.threshold, e_pairs, e_logits)
                if len(e_pairs)
                else np.where(p_page >= self.threshold, np.arange(len(p_page), dtype=np.int64), -1)
            )
            cids, cprobs = self.model.group_head.classify_page_clusters(
                g_out[0][0], page, p_page, self.threshold, (e_pairs, e_logits) if len(e_pairs) else None, inst_p, self.device
            )
            full_inst = np.full(n_eff, -1, np.int64)
            full_inst[page.index] = inst_p
            scls = np.zeros((n_eff, g_out[0][1].shape[1]), np.float32)
            scls[page.index] = g_out[0][1]
            groups = {
                "instance_id": full_inst,
                "cluster_ids": cids,
                "cluster_probs": cprobs,
                "stroke_cls": scls,
                "names": OBJ8_CLASSES,
            }
        elif has_obj_v67_cls and include_groups and oprob is not None and len(page):
            from .stroke_groups import stroke_instances

            p_page = prob[page.index]
            e_pairs, e_logits = e_out[0] if e_out else (np.zeros((0, 2), np.int64), np.zeros(0, np.float32))
            inst_p = (
                stroke_instances(p_page, self.threshold, e_pairs, e_logits)
                if len(e_pairs)
                else np.where(p_page >= self.threshold, np.arange(len(p_page), dtype=np.int64), -1)
            )
            full_inst = np.full(n_eff, -1, np.int64)
            full_inst[page.index] = inst_p
            valid_c = inst_p >= 0
            k_obj = int(oprob.shape[1])
            if valid_c.any():
                cids, inv_c = np.unique(inst_p[valid_c], return_inverse=True)
                w_c = np.maximum(np.asarray(page.length, np.float64)[valid_c], 1e-6)
                op_p = oprob[page.index][valid_c].astype(np.float64)
                w_sum = np.maximum(np.bincount(inv_c, weights=w_c, minlength=len(cids)), 1e-9)
                cprobs = np.zeros((len(cids), k_obj), np.float32)
                for ck in range(k_obj):
                    cprobs[:, ck] = (np.bincount(inv_c, weights=op_p[:, ck] * w_c, minlength=len(cids)) / w_sum).astype(np.float32)
            else:
                cids = np.zeros(0, np.int64)
                cprobs = np.zeros((0, k_obj), np.float32)
            obj_names = list(self.config.get("obj_class_names") or (["other"] + [f"obj_{k}" for k in range(1, k_obj)]))
            groups = {
                "instance_id": full_inst,
                "cluster_ids": cids.astype(np.int64),
                "cluster_probs": cprobs,
                "stroke_cls": oprob,
                "names": obj_names,
                "source": "obj_v67",
            }

        # OpenStroke68-Poly (F365): end-to-end closed-polygon B-Rep head directly inside model inference (0 HGB!)
        if has_poly_v68 and len(page):
            from .engine.trainer import poly_page_inputs
            from .relabel import page_segments_of

            tiled = None
            if getattr(self.model, "poly_head_v69", None) is not None:
                from .tiling import auto_scale_enabled, probe_scale_trigger, run_tiled_poly_v69

                if auto_scale_enabled(auto_scale):
                    probe_thr = float(prop_thr) if prop_thr is not None else 0.20
                    should_tile, med_w, scale, _ = probe_scale_trigger(arrays_in, prob, prop_thr=probe_thr)
                    if should_tile:
                        tiled = run_tiled_poly_v69(
                            self,
                            arrays_in,
                            prob,
                            med_w=med_w,
                            scale=scale,
                            eff_mode=eff_mode,
                            graph=graph,
                            eff_batch=eff_batch,
                            eff_tta=eff_tta,
                            prop_thr=prop_thr,
                            dedup_keep=dedup_keep,
                        )

            if tiled is not None:
                prob, tiled_objs, tiled_meta = tiled
                names = list(getattr(self.model, "obj_class_names", None) or [])
                extra["objects_v68"] = tiled_objs
                extra["poly_v68_raw"] = {
                    "prop_thr": float(prop_thr) if prop_thr is not None else 0.20,
                    "objects": tiled_objs,
                    "obj_class_names": names,
                    "tiled_scale": tiled_meta,
                }
                extra["tiled_scale"] = tiled_meta
            else:
                segs_eff = page_segments_of(arrays_in)
                cur_eff = (arrays_in["op_counts"][:, 1] > 0) if "op_counts" in arrays_in else np.zeros(n_eff, dtype=bool)
                inputs = poly_page_inputs(
                    self.model,
                    page,
                    prob[page.index],
                    pc_out[0] if pc_out else None,
                    h_out[0] if h_out else None,
                    e_out[0] if e_out else None,
                    self.device,
                    segs=segs_eff,
                    curved=cur_eff,
                    n_shapes=n_eff,
                    attrs=arrays_in,
                )
                state = PolyState(inputs, dedup_keep)
                v68_res = self.build_objects(state, prop_thr)
                extra["objects_v68"] = v68_res["objects"]
                extra["poly_v68_raw"] = v68_res
                if keep_state:
                    extra["poly_state"] = state

        # OpenStroke66-Poly (F361): scatter deduplicated compact predictions losslessly back to full len(canon_shapes)
        if dedup_keep is not None and dedup_map is not None:
            prob = prob[dedup_map]
            valid = valid[dedup_map]
            if cls_prob is not None:
                cls_prob = cls_prob[dedup_map]
            if oprob is not None:
                oprob = oprob[dedup_map]
            if groups is not None:
                groups["instance_id"] = groups["instance_id"][dedup_map]
                if groups.get("stroke_cls") is not None:
                    groups["stroke_cls"] = groups["stroke_cls"][dedup_map]
            if edges is not None:
                ep_orig = dedup_keep[edges[0]] if len(edges[0]) else np.zeros((0, 2), np.int64)
                ep_pr = edges[1]
                orig_ar = np.arange(n_shapes, dtype=np.int64)
                rep_orig = dedup_keep[dedup_map]
                dup_i = np.flatnonzero(rep_orig != orig_ar)
                if len(dup_i):
                    twin_e = np.stack([rep_orig[dup_i], dup_i], axis=1)
                    ep_orig = np.concatenate([ep_orig, twin_e], axis=0) if len(ep_orig) else twin_e
                    ep_pr = np.concatenate([ep_pr, np.ones(len(dup_i), np.float32)], axis=0)
                    if e_logits_out is not None:
                        e_logits_out = np.concatenate([e_logits_out, np.full(len(dup_i), 12.0, np.float32)], axis=0)
                edges = (ep_orig, ep_pr)

        if self.config.get("region_head"):
            from .piece_candidates import predict_regions

            extra = self._run_guarded(
                lambda bs: predict_regions(self.model, page, info, prob, self.window, self.device, bs, self.amp_dtype), eff_batch)

        if group_strokes:
            from .stroke_groups import stroke_instances

            pairs, logits = (edges[0], e_logits_out) if (edges is not None and e_logits_out is not None) else (np.empty((0, 2), np.int64), np.empty(0))
            extra["instance_id"] = stroke_instances(prob, self.threshold, pairs, logits)
        t3 = time.perf_counter()

        speed = {
            "preprocess": (t1 - t0) * 1e3,
            "inference": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
        }
        return Results(
            Strokes(prob, valid, edges=edges if include_edges else None, groups=groups, oprob=oprob,
                    cls_prob=cls_prob, class_names=class_names),
            path=path_name,
            threshold=self.threshold,
            arch=describe_arch(self.config),
            speed=speed,
            info=info if include_info else None,
            save_dir=str(save_dir) if save_dir is not None else None,
            extra=extra,
        )

    def build_objects(self, state: "PolyState", prop_thr: float | None = None) -> dict[str, Any]:
        """The object half of a prediction: faces of the strokes ``p >= prop_thr``, scored by the network.

        ``_predict_one`` itself ends with this call, so a kept ``state`` (``keep_state=True`` -> ``extra["poly_state"]``) gives
        exactly the objects of a full prediction at another ``prop_thr`` without scoring the strokes again.
        """
        from .engine.trainer import run_poly_inputs

        res = run_poly_inputs(self.model, state.inputs, prop_thr=prop_thr)
        dk = state.dedup_keep
        if dk is not None:   # stroke numbers of the page without its coincident copies -> numbers in the payload
            for o in res["objects"]:
                for sk in ("strokes", "shared_strokes", "borrowed_strokes", "rescued_strokes"):
                    if o.get(sk):
                        o[sk] = [int(dk[s]) for s in o[sk] if 0 <= int(s) < len(dk)]
            bs_arr = res.get("bdry_s")
            if bs_arr is not None and len(bs_arr):
                res["bdry_s"] = dk[np.clip(bs_arr, 0, len(dk) - 1)]
        return res

    def predict(
        self,
        source: Any,
        *,
        tta: int = 1,
        batch: int | None = None,
        device: str | int | None = None,
        stream: bool = False,
        include_groups: bool = True,
        include_edges: bool = True,
        include_info: bool = False,
        save: bool = False,
        save_json: bool = False,
        project: str | Path | None = None,
        name: str | None = None,
        exist_ok: bool = False,
        verbose: bool = False,
        compile: bool | str | None = None,
        on_stage=None,
        mode: str | None = None,
        canonicalize: bool = True,
        prop_thr: float | None = None,
        auto_scale: bool | None = None,
    ):
        """Run raw inference on one or more vector page payloads -> ``list[Results]`` (or generator if ``stream=True``).

        No ``mode`` is required: ``mode`` is only accepted for backward compatibility with legacy ``mode_input=True``
        checkpoints. Post-processing is intentionally NOT performed here.
        ``prop_thr``: closed-polygon models only, the stroke probability that lets a stroke draw objects (None: the model's own).
        """
        if compile is not None:
            new_c = compile_mode(compile)
            if self.model is None:
                self.compile = new_c
            elif new_c != self.compile:
                self._load(device=self.device if device in (None, "") else device, compile=new_c)
        if self.model is None:
            self._load(device=device, compile=self.compile)
        elif device not in (None, "", "auto") and _device(device) != self.device:
            self._load(device=device, compile=self.compile)

        save_dir = None
        if save or save_json:
            from .train import next_run_dir

            base = Path(project or "runs/predict") / (name or "predict")
            save_dir = base if exist_ok else next_run_dir(base)
            save_dir.mkdir(parents=True, exist_ok=True)

        srcs = list_sources(source)

        def _gen():
            t_sum = np.zeros(3, dtype=np.float64)
            n_done = 0
            for k, (path_name, item) in enumerate(srcs):
                pay = item() if callable(item) else item
                r = self._predict_one(
                    pay,
                    path_name,
                    mode=mode,
                    tta=tta,
                    batch=batch,
                    include_groups=include_groups,
                    include_edges=include_edges,
                    include_info=include_info,
                    canonicalize=canonicalize,
                    on_stage=on_stage,
                    save_dir=save_dir,
                    prop_thr=prop_thr,
                    auto_scale=auto_scale,
                )
                t_sum += [r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]]
                n_done += 1
                if verbose:
                    print(
                        f"page {k + 1}/{len(srcs)} {path_name}: {r.verbose()}"
                        f"pre {r.speed['preprocess']:.1f}ms, infer {r.speed['inference']:.1f}ms, raw-head {r.speed['postprocess']:.1f}ms"
                    )
                if save_dir is not None:
                    from .hicasvec import strip_payload_suffix

                    stem = strip_payload_suffix(Path(path_name).name)
                    if save:
                        r.save_npz(save_dir / f"{stem}.npz")
                    if save_json:
                        r.save_json(save_dir / f"{stem}.json")
                yield r
            if verbose and n_done:
                avg = t_sum / n_done
                print(
                    f"Speed: {avg[0]:.1f}ms preprocess, {avg[1]:.1f}ms inference, {avg[2]:.1f}ms raw-head per page"
                )
            if verbose and save_dir is not None:
                print(f"Results saved to {save_dir}")

        return _gen() if stream else list(_gen())

    def train(self, data: str | Path, **kw) -> int:
        """Train or fine-tune using the same CLI options as ``openstroke train`` (as ``OpenOBB(...).train(...)``)."""
        from .cli import main as cli_main

        argv = ["train", f"model={self.ckpt_path}", f"data={data}"]
        for k, v in kw.items():
            if v is not None:
                argv.append(f"{k}={str(v).lower() if isinstance(v, bool) else v}")
        return cli_main(argv)


class Predictor(OpenStroke):
    """Backward-compatible wrapper around ``OpenStroke`` (``predict_payload`` returns legacy dict; ``mode`` optional)."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        threads: int | None = None,
        workers: int = 1,
        batch: int | None = None,
        compile: bool | str | None = None,
    ):
        super().__init__(checkpoint, device=device, batch=batch, threads=threads, workers=workers, compile=compile)

    def predict_payload(
        self,
        payload: dict,
        mode: str | None = None,
        tta: int = 1,
        on_stage=None,
        *,
        group_strokes: bool = False,
        include_groups: bool = True,
        include_edges: bool = True,
        canonicalize: bool = True,
        prop_thr: float | None = None,
        keep_state: bool = False,
        auto_scale: bool | None = None,
    ) -> dict[str, Any]:
        """Legacy dict output: ``{"prob", "valid", "oprob", "edges", "group_objects", "info", "kept", "seconds"}``.

        ``mode`` is optional and ignored by all modern ``no_layers`` / ``mode_input=False`` checkpoints. ``keep_state`` adds
        ``"poly_state"`` for ``build_objects`` (closed-polygon models; it holds the page's features in memory).
        """
        r = self._predict_one(
            validate_payload(payload),
            "payload0.json",
            mode=mode,
            tta=tta,
            include_groups=include_groups,
            include_edges=include_edges,
            include_info=True,
            group_strokes=group_strokes,
            canonicalize=canonicalize,
            on_stage=on_stage,
            prop_thr=prop_thr,
            keep_state=keep_state,
            auto_scale=auto_scale,
        )
        return r.to_legacy_dict()
