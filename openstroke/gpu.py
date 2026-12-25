"""Runtime capability detection: one place that decides device, mixed precision and CUDA backend flags for any GPU.

Why (user 2026-11-27): an RTX 2070 SUPER (Turing, sm_75) failed with "sm75 not supported / no bf16". Since torch 2.x
``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True`` and answers True on Turing, so the code
autocast to bf16 that Turing only emulates (slow) and some kernels (SDPA, cuBLAS / cuDNN bf16, Triton) refuse.
The first page on the GPU was also slower than on the CPU: ``cudnn.benchmark`` re-tuned every conv for each new
image size (the image branch renders windows at up to 48 sizes), so inference paid autotuning again and again.

Rules (each GPU picks its own path, nothing to configure):

- device: a CUDA device whose architecture this PyTorch build has no kernels for (``torch.cuda.get_arch_list()``)
  or that fails a tiny smoke test falls back to the CPU with a clear warning instead of crashing mid-page;
- precision ``auto``: native bf16 (sm_80+: Ampere, Ada, Hopper, Blackwell) -> bf16; tensor-core fp16 (sm_70 / sm_75:
  Volta, Turing incl. T4 / RTX 20xx) -> fp16 (inference checks every output for inf / NaN and redoes the page in fp32,
  training falls back to fp32 when fp16 keeps overflowing); older -> fp32. ``OPENSTROKE_AMP=bf16|fp16|fp32`` forces one;
- backend flags: TF32 only where it exists (sm_80+); ``cudnn.benchmark`` off unless ``OPENSTROKE_CUDNN_BENCHMARK=1``:
  training meets new conv shapes all the time, and tuning them cost 30 % of every step on a T4, not only of the first epoch (F386);
- channels_last only where it pays: CPU (oneDNN) and half precision on tensor cores (sm_70+), not fp32 on the GPU;
- torch.compile only on sm_70+ (Triton's minimum).
"""
from __future__ import annotations

import json
import os
import re
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

AMP_ENV = "OPENSTROKE_AMP"
BENCHMARK_ENV = "OPENSTROKE_CUDNN_BENCHMARK"
AUTOTUNE_ENV = "OPENSTROKE_AUTOTUNE"
LAYOUT_ENV = "OPENSTROKE_CHANNELS_LAST"
CACHE_ENV = "OPENSTROKE_CACHE"
CPU_BF16_ENV = "OPENSTROKE_CPU_BF16"
COMPILE_ENV = "OPENSTROKE_COMPILE"
_OFF = ("fp32", "float32", "off", "none", "0", "false", "no")

#: messages of kernels / dtypes a GPU or a PyTorch build does not support (retry in fp32, or on the CPU)
_PRECISION_ERRORS = re.compile(
    r"bfloat16|bf16|\bsm_?\d{2,3}\b|not (?:be )?supported|no kernel image|CUBLAS_STATUS_(?:NOT_SUPPORTED|ARCH_MISMATCH)|"
    r"CUDNN_STATUS_(?:NOT_SUPPORTED|ARCH_MISMATCH)|FlashAttention|Ampere|compute capability|cuda capability",
    re.IGNORECASE,
)
_KERNEL_ERRORS = re.compile(r"no kernel image|ARCH_MISMATCH|not compatible with the current PyTorch|cuda capability",
                            re.IGNORECASE)


class NonFiniteOutput(RuntimeError):
    """fp16 inference produced inf / NaN (weights trained in bf16 can overflow fp16): the caller redoes it in fp32."""


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    capability: tuple[int, int]
    memory_gb: float
    kernels: bool                  # this PyTorch build ships SASS or PTX that runs on the device
    arch_list: tuple[str, ...]

    @property
    def sm(self) -> str:
        return f"sm_{self.capability[0]}{self.capability[1]}"

    @property
    def bf16(self) -> bool:        # native bf16 tensor cores (emulated bf16 on Turing is slow and partly unsupported)
        return self.capability >= (8, 0)

    @property
    def fp16(self) -> bool:        # fp16 tensor cores
        return self.capability >= (7, 0)

    @property
    def tf32(self) -> bool:
        return self.capability >= (8, 0)

    @property
    def compile_ok(self) -> bool:  # Triton needs sm_70+
        return self.capability >= (7, 0)


@dataclass(frozen=True)
class Plan:
    """How a model runs on a device: autocast dtype (None = fp32) and NHWC image conv weights or not."""

    dtype: object = None
    channels_last: bool = False
    source: str = "rule"  # rule | tuned | cache | env | fallback

    @property
    def label(self) -> str:
        return f"{dtype_name(self.dtype)}+{'NHWC' if self.channels_last else 'NCHW'}"


def _arch_num(tag: str) -> tuple[str, tuple[int, int], bool] | None:
    """'sm_86' -> ('sm', (8, 6), False); 'compute_120' -> ('compute', (12, 0), False); 'sm_90a' -> ('sm', (9, 0), True)."""
    m = re.fullmatch(r"(sm|compute)_(\d+)([a-z]?)", tag.strip())
    if not m:
        return None
    n = int(m.group(2))
    return m.group(1), (n // 10, n % 10), bool(m.group(3))


def build_supports(capability: tuple[int, int], arch_list) -> bool:
    """Whether a PyTorch build compiled for ``arch_list`` runs on a GPU of ``capability``.

    SASS (``sm_XY``) runs on the same major version with an equal or higher minor (sm_80 code runs on sm_86);
    arch-specific variants (``sm_90a``) only on that exact GPU; PTX (``compute_XY``) is JIT-compiled for any newer GPU.
    An empty list (unknown build) is trusted."""
    tags = [t for t in (arch_list or []) if t]
    if not tags:
        return True
    cap = tuple(capability)
    for t in tags:
        parsed = _arch_num(t)
        if parsed is None:
            continue
        kind, (maj, mnr), specific = parsed
        if kind == "sm" and maj == cap[0] and (mnr == cap[1] if specific else mnr <= cap[1]):
            return True
        if kind == "compute" and not specific and (maj, mnr) <= cap:
            return True
    return False


def _index(device) -> int:
    import torch

    dev = torch.device(device)
    return dev.index if dev.index is not None else torch.cuda.current_device()


@lru_cache(maxsize=None)
def _gpu_info(index: int) -> GpuInfo:
    import torch

    p = torch.cuda.get_device_properties(index)
    cap = (int(p.major), int(p.minor))
    try:
        arch = tuple(torch.cuda.get_arch_list())
    except Exception:  # noqa: BLE001
        arch = ()
    return GpuInfo(index, str(p.name), cap, round(p.total_memory / 2**30, 1), build_supports(cap, arch), arch)


def gpu_info(device) -> GpuInfo | None:
    """Capabilities of a CUDA device (None for the CPU)."""
    import torch

    if torch.device(device).type != "cuda":
        return None
    return _gpu_info(_index(device))


@lru_cache(maxsize=None)
def _smoke(index: int) -> str | None:
    """Run a matmul and a conv on the device: None when they work, else the error text."""
    import torch

    try:
        dev = torch.device("cuda", index)
        a = torch.randn(64, 64, device=dev)
        (a @ a).sum().item()
        x = torch.randn(1, 3, 32, 32, device=dev)
        torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device=dev)).sum().item()
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def parse_device(device=None):
    """'auto' | None | 'cpu' | 0 | '0' | 'cuda' | 'cuda:1' | '0,1' -> torch.device (no capability check)."""
    import torch

    if device in (None, "", "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if isinstance(device, int) or (isinstance(device, str) and device.strip().isdigit()):
        device = f"cuda:{int(device)}"
    if isinstance(device, str) and "," in device:
        device = f"cuda:{int(device.split(',')[0])}"
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            warnings.warn(f"device={device!r}: CUDA is not available in this PyTorch build, running on the CPU", stacklevel=3)
            return torch.device("cpu")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def resolve_device(device=None):
    """``parse_device`` + a check that this PyTorch build actually runs on the GPU; falls back to the CPU otherwise."""
    import torch

    dev = parse_device(device)
    if dev.type != "cuda":
        return dev
    info = gpu_info(dev)
    err = None if info.kernels else (f"this PyTorch build has kernels for {', '.join(info.arch_list) or '?'}, "
                                     f"not for {info.sm}")
    err = err or _smoke(info.index)
    if err:
        warnings.warn(f"GPU {info.name} ({info.sm}) cannot run this PyTorch build ({err}); running on the CPU. "
                      f"Install a PyTorch wheel built for {info.sm} (e.g. the cu126 / cu128 builds) to use the GPU.",
                      stacklevel=3)
        return torch.device("cpu")
    return dev


def amp_dtype(device, *, train: bool = False, override: str | None = None):
    """Autocast dtype for ``device`` (None = fp32 / autocast off). See the module docstring for the rules."""
    import torch

    info = gpu_info(device)
    if info is None:
        return None
    mode = str(override if override is not None else os.environ.get(AMP_ENV, "auto")).strip().lower()
    if mode in _OFF:
        return None
    if mode in ("bf16", "bfloat16"):
        if info.bf16:
            return torch.bfloat16
        warnings.warn(f"{AMP_ENV}=bf16: {info.name} ({info.sm}) has no native bf16, using the automatic choice", stacklevel=2)
    elif mode in ("fp16", "float16", "half"):
        return torch.float16
    elif mode not in ("auto", ""):
        raise ValueError(f"{AMP_ENV}={mode!r}: use auto, bf16, fp16 or fp32")
    if info.bf16:
        return torch.bfloat16
    if info.fp16:
        return torch.float16
    return None


def configure(device, *, train: bool) -> None:
    """CUDA backend flags for the device: TF32 where it exists, PyTorch matmul precision, no cuDNN autotuning. ``train`` is kept for the callers: both cases use the same flags."""
    import torch

    info = gpu_info(device)
    if info is None:
        return
    torch.backends.cuda.matmul.allow_tf32 = info.tf32
    torch.backends.cudnn.allow_tf32 = info.tf32
    if hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("high" if info.tf32 else "highest")
        except Exception:  # noqa: BLE001
            pass
    env = os.environ.get(BENCHMARK_ENV)
    torch.backends.cudnn.benchmark = env is not None and env.strip().lower() not in _OFF


def channels_last_ok(device, dtype) -> bool:
    """NHWC conv weights pay off on the CPU (oneDNN) and in half precision on tensor cores; fp32 on a GPU stays NCHW."""
    import torch

    info = gpu_info(device)
    if info is None:
        return True
    return info.fp16 and dtype in (torch.float16, torch.bfloat16)


def _env_amp() -> str:
    mode = str(os.environ.get(AMP_ENV, "auto")).strip().lower()
    if mode in ("", "auto"):
        return "auto"
    if mode in _OFF:
        return "fp32"
    if mode in ("bf16", "bfloat16"):
        return "bf16"
    if mode in ("fp16", "float16", "half"):
        return "fp16"
    raise ValueError(f"{AMP_ENV}={mode!r}: use auto, bf16, fp16 or fp32")


def _env_layout() -> bool | None:
    v = os.environ.get(LAYOUT_ENV)
    if v is None or v.strip().lower() in ("", "auto"):
        return None
    return v.strip().lower() not in _OFF


def rule_plan(device, amp: bool = True, *, train: bool = False) -> Plan:
    """Heuristic plan for ``device`` without running runtime benchmarks."""
    dtype = amp_dtype(device, train=train) if amp else None
    cl = _env_layout()
    info = gpu_info(device)
    if cl is None:
        return Plan(dtype, channels_last_ok(device, dtype), "rule")
    return Plan(dtype, bool(cl), "env" if info is not None else "rule")


def candidates(device, amp: bool = True, *, train: bool = False) -> list[Plan]:
    """Candidate (dtype x layout) plans worth timing on ``device`` (GTX / T4 / RTX 20-50 / L40S / A100 / RTX 5000-6000)."""
    import torch

    info = gpu_info(device)
    if info is None or not amp:
        return [rule_plan(device, amp, train=train)]
    env_amp = _env_amp()
    cl = _env_layout()
    dtype = amp_dtype(device, train=train)
    # Force explicit AMP override if non-auto
    if env_amp != "auto":
        layouts = [cl] if cl is not None else ([True, False] if dtype is not None else [False])
        return list(dict.fromkeys(Plan(dtype, bool(c and (dtype is not None)), "tuned") for c in layouts))
    # sm_80+ (Ampere / Ada / Hopper / Blackwell): native bf16 Tensor Cores; test NHWC vs NCHW
    if info.bf16:
        layouts = [cl] if cl is not None else [True, False]
        return [Plan(torch.bfloat16, bool(c), "tuned") for c in layouts]
    # sm_70 / sm_75 (Volta / Turing: V100, T4, RTX 20xx, Quadro RTX 5000, AND non-Tensor-Core GTX 1650/1660):
    # Tensor-Core GPUs fly on fp16+NHWC/NCHW; GTX 16xx (no Tensor Cores) may be faster & overflow-free in fp32+NCHW!
    if info.fp16:
        layouts = [cl] if cl is not None else [True, False]
        out = [Plan(torch.float16, bool(c), "tuned") for c in layouts]
        out.append(Plan(None, False, "tuned"))
        return list(dict.fromkeys(out))
    # < sm_70 (Pascal P100 sm_60 vs GTX 10xx sm_61): test fp32 vs fp16 on NCHW
    return [Plan(None, False, "tuned"), Plan(torch.float16, False, "tuned")]


def _cache_path() -> Path:
    root = os.environ.get(CACHE_ENV)
    return (Path(root) if root else Path.home() / ".cache" / "openstroke") / "gpu_plans.json"


#: raise when a change of the code can change which plan wins: plans measured before are then measured again (2: fp16 no longer overflows)
PLAN_REVISION = 3


def _plan_key(model, device, train: bool) -> str:
    import torch

    info = gpu_info(device)
    cfg = getattr(model, "config", None) or {}
    arch = str(cfg.get("arch") or type(model).__name__)
    n = sum(p.numel() for p in model.parameters())
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 0
    return f"{info.name}|{info.sm}|torch {torch.__version__}|cudnn {cudnn}|{arch}|{n}|{'train_fb' if train else 'infer'}|r{PLAN_REVISION}"


def _load_plan_cache() -> dict:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _save_plan_cache(key: str, plan: Plan, times: dict) -> None:
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = _load_plan_cache()
        data[key] = {
            "dtype": dtype_name(plan.dtype),
            "channels_last": bool(plan.channels_last),
            "ms": {k: round(v, 2) for k, v in times.items()},
        }
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _dtype_from_name(name: str):
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(name))


def _floats(out):
    import torch

    if isinstance(out, torch.Tensor):
        yield out
    elif isinstance(out, dict):
        for v in out.values():
            yield from _floats(v)
    elif isinstance(out, (list, tuple)):
        for v in out:
            yield from _floats(v)


def _finite(out) -> bool:
    import torch

    ts = [t for t in _floats(out) if t.is_floating_point() and t.numel()]
    return (not ts) or bool(torch.stack([torch.isfinite(t).all() for t in ts]).all())


def _time_plan(model, plan: Plan, device, fn, warmup: int = 1, runs: int = 2, best_ms: float | None = None,
               *, train: bool = False) -> float:
    import torch
    from .models.image_branch import set_image_channels_last

    set_image_channels_last(model, plan.channels_last)
    out = None
    grad_ctx = nullcontext() if train else torch.inference_mode()
    with grad_ctx, torch.autocast(device_type="cuda", dtype=plan.dtype or torch.float32, enabled=plan.dtype is not None):
        for _ in range(warmup):
            out = None
            out = fn()
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(runs):
            out = None
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
            if best_ms is not None and ts[-1] > 1.5 * best_ms:
                break
    finite = (out is None) or (plan.dtype is None) or _finite(out)
    out = None
    if not finite:
        raise NonFiniteOutput("non-finite output during autotune")
    return sorted(ts)[len(ts) // 2]


def plan_for(model, device, fn=None, *, amp: bool = True, train: bool = False, verbose: bool = True) -> Plan:
    """Pick and cache the empirically fastest ``Plan(dtype, channels_last)`` for ``model`` on ``device`` (OpenOBB F119).

    On CUDA (when ``fn`` is given, autotune is enabled, and ``OPENSTROKE_AUTOTUNE != 0``), benchmarks candidate
    plans on the real input batch once per GPU + PyTorch + cuDNN + model tuple and persists to ``gpu_plans.json``.
    """
    import torch
    from .models.image_branch import set_image_channels_last

    plan = getattr(model, "_openstroke_plan", None)
    if plan is not None:
        return plan if amp or plan.dtype is None else Plan(None, plan.channels_last, plan.source)
    dev = torch.device(device)
    rule = rule_plan(dev, amp, train=train)
    cands = candidates(dev, amp, train=train)
    tune = (
        dev.type == "cuda"
        and amp
        and fn is not None
        and len(cands) > 1
        and not getattr(model, "_openstroke_compiled", False)
        and os.environ.get(AUTOTUNE_ENV, "1").strip().lower() not in _OFF
    )
    if not tune:
        plan = rule
    else:
        key = _plan_key(model, dev, train)
        hit = _load_plan_cache().get(key)
        if hit is not None and any(
            c.channels_last == bool(hit.get("channels_last")) and dtype_name(c.dtype) == hit.get("dtype")
            for c in cands
        ):
            plan = Plan(_dtype_from_name(hit["dtype"]), bool(hit["channels_last"]), "cache")
            if verbose:
                print(f"gpu: {'train' if train else 'infer'} {plan.label}, as measured on this GPU before ({_cache_path()})", flush=True)
        else:
            times: dict[Plan, float] = {}
            first = (rule.dtype, rule.channels_last)
            for c in sorted(cands, key=lambda c: (c.dtype, c.channels_last) != first):
                try:
                    times[c] = _time_plan(model, c, dev, fn, best_ms=min(times.values()) if times else None, train=train)
                except Exception as exc:  # noqa: BLE001
                    if not (isinstance(exc, NonFiniteOutput) or is_precision_error(exc)):
                        raise
                    from . import log

                    log.warn(f"{c.label} cannot be used for {'training' if train else 'inference'} on this GPU: "
                             f"{type(exc).__name__} {str(exc)[:160]}")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if times:
                if train:
                    # Require NHWC to beat NCHW by >2% in training so sub-1% noise never flips into slower NHWC backward
                    best = min(times, key=lambda cand: times[cand] * (1.02 if cand.channels_last else 1.0))
                else:
                    best = min(times, key=times.get)
            else:
                best = None
            plan = Plan(best.dtype, best.channels_last, "tuned") if best else rule
            _save_plan_cache(key, plan, {c.label: t for c, t in times.items()})
            if verbose and times:
                info = gpu_info(dev)
                print(
                    f"gpu: {info.name} ({info.sm}) {'train' if train else 'infer'} autotune "
                    + ", ".join(f"{c.label} {t:.1f} ms" for c, t in times.items())
                    + f" -> {plan.label}",
                    flush=True,
                )
    if dev.type == "cuda":
        set_image_channels_last(model, plan.channels_last)
    model._openstroke_plan = plan
    return plan


def is_precision_error(exc: BaseException) -> bool:
    """A dtype / kernel the GPU or the build does not support (worth one retry in fp32)."""
    return isinstance(exc, NonFiniteOutput) or bool(_PRECISION_ERRORS.search(str(exc)))


def is_kernel_error(exc: BaseException) -> bool:
    """No kernel of this build runs on the GPU at all (retry on the CPU)."""
    return bool(_KERNEL_ERRORS.search(str(exc)))


def dtype_name(dtype) -> str:
    import torch

    return {torch.bfloat16: "bf16", torch.float16: "fp16"}.get(dtype, "fp32")


def describe(device, dtype=None) -> str:
    """One log line: 'cuda:0 NVIDIA GeForce RTX 2070 SUPER (sm_75, 8.0 GB) | fp16 (no native bf16) | cudnn.benchmark off'."""
    import torch

    info = gpu_info(device)
    if info is None:
        dt = "bf16" if (dtype == torch.bfloat16 or (dtype is None and cpu_bf16_ok())) else "fp32"
        return f"cpu ({torch.get_num_threads()} threads) | {dt}"
    why = " (no native bf16)" if dtype == torch.float16 and not info.bf16 else ""
    return (f"cuda:{info.index} {info.name} ({info.sm}, {info.memory_gb} GB) | {dtype_name(dtype)}{why} | "
            f"tf32 {'on' if torch.backends.cuda.matmul.allow_tf32 else 'off'} | "
            f"cudnn.benchmark {'on' if torch.backends.cudnn.benchmark else 'off'}")


def cpu_bf16_ok() -> bool:
    """Return True on CPUs with native AVX-512 BF16 / Intel AMX hardware (or explicit OPENSTROKE_CPU_BF16 override)."""
    v = os.environ.get(CPU_BF16_ENV, "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on", "bf16"):
        return True
    try:
        import torch

        fn = getattr(getattr(torch.ops, "mkldnn", None), "_is_mkldnn_bf16_supported", None)
        return bool(fn()) if fn is not None else False
    except Exception:  # noqa: BLE001
        return False


def clean_state_dict(model) -> dict:
    """Return ``model.state_dict()`` with any ``torch.compile`` ``_orig_mod.`` prefixes stripped."""
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in model.state_dict().items()}


def _is_compile_error(exc: BaseException) -> bool:
    """Return True if ``exc`` looks like a TorchDynamo / TorchInductor / Triton compile/runtime failure."""
    mod = f"{type(exc).__module__}.{type(exc).__name__}".lower()
    if any(tok in mod for tok in ("dynamo", "inductor", "triton", "backendcompilerfailed", "torchruntimeerror")):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("torch._dynamo", "torch._inductor", "triton", "backendcompilerfailed", "inductorerror"))


def _iter_compile_targets(model, train: bool = True):
    """Yield clean CNN/path-conv frontend submodules of OpenStroke48+ for ``torch.compile``, and in training the graph attention and
    endpoint blocks: fused, a T4 step takes 10 % less for about a minute of compilation (F385).

    Excludes ``enc``/``dec`` (16 separate blocks that already invoke FlashAttention-2 CUDA kernels and otherwise
    add 5-7 min of Inductor startup compile time on 15-epoch fine-tunes).
    """
    img = getattr(model, "img", None)
    if img is not None:
        for nm in ("stem", "layer2", "layer3", "layer4", "cad_stem", "cad_hi", "smooth"):
            sub = getattr(img, nm, None)
            if sub is not None:
                yield img, nm, sub
    embed = getattr(model, "embed", None)
    if embed is not None:
        yield model, "embed", embed
    if train:
        gat = getattr(model, "gat", None)
        if gat is not None:
            yield from ((gat, i, m) for i, m in enumerate(gat))
        ep = getattr(model, "l1_ep_blk", None)
        if ep is not None:
            yield model, "l1_ep_blk", ep


def uncompile_os48_49(model) -> bool:
    """Unwrap submodules compiled by ``compile_os48_49`` back to eager ``forward`` / ``_orig_mod``."""
    restored = False
    for parent, key, sub in _iter_compile_targets(model):
        orig_fwd = getattr(sub, "_openstroke_orig_forward", None)
        if orig_fwd is not None:
            sub.forward = orig_fwd
            delattr(sub, "_openstroke_orig_forward")
            restored = True
        elif hasattr(sub, "_orig_mod"):
            if isinstance(key, int):
                parent[key] = sub._orig_mod
            else:
                setattr(parent, key, sub._orig_mod)
            restored = True
    model._openstroke_compiled = False
    return restored


def _resolve_compile_mode(mode: str | bool | None) -> tuple[str | None, bool]:
    """Resolve ``(compile_mode_or_None, is_auto)`` from CLI/env setting."""
    if mode is None:
        mode = os.environ.get(COMPILE_ENV, "")
    if isinstance(mode, bool):
        return ("default", False) if mode else (None, False)
    v = str(mode).strip().lower()
    if v in ("", "0", "false", "no", "off", "none"):
        return None, False
    if v == "auto":
        return "default", True
    if v in ("1", "true", "yes", "on"):
        return "default", False
    return v, False


def compile_supported(arch: str) -> bool:
    """Architectures whose image frontend + embed (``_iter_compile_targets``) are compiled: OpenStroke48 / 49 and every
    later ``-poly`` (51+) / ``-line`` (58+) version. Open-ended on purpose: a fixed list stopped at 62 and left
    ``openstroke63-*`` eager (E182 ~8 min / epoch, F341)."""
    import re

    if arch in ("openstroke48", "openstroke49"):
        return True
    m = re.fullmatch(r"openstroke(\d+)-(poly|line)", arch or "")
    return bool(m) and int(m.group(1)) >= (51 if m.group(2) == "poly" else 58)


def compile_os48_49(model, device, mode: str | bool | None = None, *, train: bool = False) -> bool:
    """Selectively ``torch.compile`` hot fixed/clean-graph submodules of OpenStroke48+ on sm_70+ GPUs.

    Compiles ``sub.forward`` (OpenOBB pattern) so every module keeps its original class (subscriptable
    ``nn.Sequential`` like ``cad_hi[0]``) and clean ``state_dict()`` keys (no ``_orig_mod.`` prefix).
    """
    import torch

    mode_s, is_auto = _resolve_compile_mode(mode)
    if mode_s is None or not hasattr(torch, "compile"):
        return False
    if is_auto and os.name != "posix":
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    info = gpu_info(dev)
    if info is None or not info.compile_ok:
        return False
    from .models import canonical_arch

    cfg = getattr(model, "config", None) or {}
    arch = canonical_arch(cfg.get("arch") or "")
    if not compile_supported(arch):
        return False
    try:
        try:
            import torch._dynamo as dynamo

            dynamo.config.suppress_errors = True
            if hasattr(dynamo.config, "cache_size_limit"):
                dynamo.config.cache_size_limit = max(int(dynamo.config.cache_size_limit), 32)
        except Exception:  # noqa: BLE001
            pass
        for _parent, _key, sub in _iter_compile_targets(model, train):
            if getattr(sub, "_openstroke_orig_forward", None) is None and not hasattr(sub, "_orig_mod"):
                orig_fwd = sub.forward
                sub.forward = torch.compile(orig_fwd, mode=mode_s, dynamic=True)
                sub._openstroke_orig_forward = orig_fwd
        model._openstroke_compiled = True
        return True
    except Exception as exc:  # noqa: BLE001
        uncompile_os48_49(model)
        warnings.warn(f"compile_os48_49={mode_s!r} failed ({type(exc).__name__}: {exc}); running eager", stacklevel=2)
        return False


def benchmark_compile_os48_49(
    model,
    device,
    bench_fn,
    mode: str | bool | None = "auto",
    *,
    train: bool = True,
    min_speedup: float = 1.03,
    say=print,
) -> bool:
    """Enable ``compile_os48_49`` with automatic warmup error-fallback and (in ``auto`` mode) eager-vs-compiled check.

    Saves and restores RNG + BatchNorm running stats so benchmarking has zero side effects on training.
    Falls back cleanly to eager (unwrapping every ``_orig_mod``) if compilation raises any exception (including
    Triton/Inductor/OOM errors) or if ``auto`` mode measures less than ``min_speedup`` over eager.
    """
    import torch

    mode_s, is_auto = _resolve_compile_mode(mode)
    if mode_s is None or not hasattr(torch, "compile"):
        return False
    if is_auto and os.name != "posix":
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    info = gpu_info(dev)
    if info is None or not info.compile_ok:
        return False

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _time_steps(n_steps: int = 2) -> float:
        ts = []
        for _ in range(n_steps):
            _sync()
            t0 = time.perf_counter()
            bench_fn()
            _sync()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        return ts[len(ts) // 2]

    cpu_rng = torch.random.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    bn_state = [
        (
            m,
            m.running_mean.clone() if m.running_mean is not None else None,
            m.running_var.clone() if m.running_var is not None else None,
            m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
        )
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    try:
        t_eager = None
        if is_auto:
            bench_fn()
            t_eager = _time_steps(2)
        if not compile_os48_49(model, dev, mode=mode_s, train=train):
            return False
        say(f"torch.compile({mode_s}): compiling hot submodules (first step ~30-60s)...")
        t_c0 = time.perf_counter()
        bench_fn()   # triggers Inductor compilation + verifies forward/backward work end-to-end
        _sync()
        warmup_s = time.perf_counter() - t_c0
        if is_auto and t_eager is not None:
            t_comp = _time_steps(2)
            speedup = t_eager / max(t_comp, 1e-9)
            if speedup < float(min_speedup):
                uncompile_os48_49(model)
                say(
                    f"torch.compile({mode_s}): no gain ({speedup:.2f}x; eager {t_eager:.3f}s vs "
                    f"compiled {t_comp:.3f}s/step, warmup {warmup_s:.1f}s) -> fallback eager"
                )
                return False
            say(
                f"torch.compile({mode_s}): {speedup:.2f}x faster (eager {t_eager:.3f}s -> "
                f"compiled {t_comp:.3f}s/step, warmup {warmup_s:.1f}s), enabled"
            )
            return True
        say(f"torch.compile({mode_s}): enabled (warmup {warmup_s:.1f}s)")
        return True
    except Exception as exc:  # noqa: BLE001
        uncompile_os48_49(model)
        model.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        say(f"torch.compile({mode_s}) failed ({type(exc).__name__}: {exc}) -> fallback eager")
        return False
    finally:
        model.zero_grad(set_to_none=True)
        for m, rm, rv, nb in bn_state:
            if rm is not None and m.running_mean is not None:
                m.running_mean.copy_(rm)
            if rv is not None and m.running_var is not None:
                m.running_var.copy_(rv)
            if nb is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(nb)
        torch.random.set_rng_state(cpu_rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng, dev)
