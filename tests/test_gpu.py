"""openstroke.gpu: device / precision / backend choice per GPU architecture, and the runtime fallbacks (CPU-only checks)."""
from __future__ import annotations


import pytest

torch = pytest.importorskip("torch")

from openstroke import gpu  # noqa: E402
from openstroke.engine import trainer  # noqa: E402

CUDA0 = torch.device("cuda", 0)


def info(cap, name="GPU", arch=("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120")):
    return gpu.GpuInfo(0, name, cap, 8.0, gpu.build_supports(cap, arch), tuple(arch))


@pytest.fixture
def fake_gpu(monkeypatch):
    def use(cap, **kw):
        g = info(cap, **kw)
        monkeypatch.setattr(gpu, "gpu_info", lambda device: None if torch.device(device).type == "cpu" else g)
        return g
    monkeypatch.delenv(gpu.AMP_ENV, raising=False)
    monkeypatch.delenv(gpu.BENCHMARK_ENV, raising=False)
    return use


def test_build_supports_sass_ptx_and_arch_specific():
    assert gpu.build_supports((7, 5), ["sm_75", "sm_86"])
    assert gpu.build_supports((8, 6), ["sm_80"])                    # sm_80 SASS runs on sm_86
    assert not gpu.build_supports((7, 5), ["sm_80", "sm_90"])       # Turing without sm_75 code: not runnable
    assert gpu.build_supports((7, 5), ["sm_80", "compute_70"])      # PTX JIT for a newer GPU
    assert not gpu.build_supports((9, 1), ["sm_90a"])               # arch-specific only on that exact GPU
    assert gpu.build_supports((12, 0), ["sm_100", "sm_120"])        # 3-digit Blackwell tags
    assert gpu.build_supports((7, 5), [])                           # unknown build: trusted


def test_turing_gets_fp16_not_emulated_bf16(fake_gpu):
    g = fake_gpu((7, 5), name="NVIDIA GeForce RTX 2070 SUPER")
    assert g.kernels and not g.bf16 and g.fp16 and not g.tf32
    assert gpu.amp_dtype(CUDA0) == torch.float16
    assert gpu.amp_dtype(CUDA0, train=True) == torch.float16


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_ampere_and_newer_use_bf16(fake_gpu, cap):
    fake_gpu(cap)
    assert gpu.amp_dtype(CUDA0) == torch.bfloat16


def test_pascal_runs_fp32_and_cpu_has_no_autocast(fake_gpu):
    fake_gpu((6, 1), arch=("sm_61",))
    assert gpu.amp_dtype(CUDA0) is None
    assert gpu.amp_dtype(torch.device("cpu")) is None


def test_env_override(fake_gpu, monkeypatch):
    fake_gpu((7, 5))
    monkeypatch.setenv(gpu.AMP_ENV, "fp32")
    assert gpu.amp_dtype(CUDA0) is None
    monkeypatch.setenv(gpu.AMP_ENV, "bf16")                          # not native on Turing -> automatic choice
    with pytest.warns(UserWarning, match="no native bf16"):
        assert gpu.amp_dtype(CUDA0) == torch.float16
    monkeypatch.setenv(gpu.AMP_ENV, "nonsense")
    with pytest.raises(ValueError):
        gpu.amp_dtype(CUDA0)


def test_configure_benchmark_only_on_request(fake_gpu, monkeypatch):
    fake_gpu((7, 5))
    for train in (False, True):                                      # new conv shapes in every window: tuning them never pays (F386)
        torch.backends.cudnn.benchmark = True
        gpu.configure(CUDA0, train=train)
        assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cuda.matmul.allow_tf32 is False            # Turing has no TF32
    monkeypatch.setenv(gpu.BENCHMARK_ENV, "1")
    gpu.configure(CUDA0, train=True)
    assert torch.backends.cudnn.benchmark is True
    torch.backends.cudnn.benchmark = False


def test_channels_last_only_where_it_pays(fake_gpu):
    fake_gpu((7, 5))
    assert gpu.channels_last_ok(torch.device("cpu"), None)
    assert gpu.channels_last_ok(CUDA0, torch.float16)
    assert not gpu.channels_last_ok(CUDA0, None)                     # fp32 on the GPU stays NCHW


def test_resolve_device_falls_back_when_build_has_no_kernels(fake_gpu, monkeypatch):
    fake_gpu((7, 5), arch=("sm_80", "sm_90", "sm_120"))
    monkeypatch.setattr(gpu, "parse_device", lambda device=None: CUDA0)
    with pytest.warns(UserWarning, match="sm_75"):
        assert gpu.resolve_device("cuda").type == "cpu"


def test_error_classification():
    assert gpu.is_precision_error(RuntimeError("expected scalar type BFloat16 but sm_75 is not supported"))
    assert gpu.is_precision_error(gpu.NonFiniteOutput("x"))
    assert gpu.is_kernel_error(RuntimeError("CUDA error: no kernel image is available for execution on the device"))
    assert not gpu.is_precision_error(RuntimeError("shape mismatch: [3, 4] vs [4, 5]"))


def test_predict_page_redoes_fp16_overflow_in_fp32(monkeypatch, caplog):
    calls = []

    def fake(model, page, window_size, device, batch, tta, amp_dtype, **outs):
        calls.append(amp_dtype)
        if amp_dtype == torch.float16:
            raise gpu.NonFiniteOutput("inf")
        return "fp32-result"

    monkeypatch.setattr(trainer, "_predict_page", fake)
    model = torch.nn.Linear(1, 1)
    assert trainer.predict_page(model, None, 1, torch.device("cpu"), amp_dtype=torch.float16) == "fp32-result"
    assert "runs in fp32" in caplog.text
    assert calls == [torch.float16, None] and model._fp16_unsafe
    assert trainer.predict_page(model, None, 1, torch.device("cpu"), amp_dtype=torch.float16) == "fp32-result"
    assert calls[-1] is None                                         # the model stays in fp32 afterwards


def test_check_finite_raises_on_nan():
    model = torch.nn.Linear(1, 1)
    trainer._check_finite(model, torch.zeros(3))
    with pytest.raises(gpu.NonFiniteOutput):
        trainer._check_finite(model, torch.tensor([0.0, float("nan")]))


def _guarded_predictor(monkeypatch, amp):
    from openstroke.infer import OpenStroke

    p = OpenStroke.__new__(OpenStroke)
    p.model, p.device, p.amp_dtype, p.batch, p._batch_arg, p.runtime = torch.nn.Linear(1, 1), CUDA0, amp, 4, None, ""
    monkeypatch.setattr(gpu, "describe", lambda device, dtype=None: f"{device} {dtype}")
    return p


def test_run_guarded_unsupported_bf16_retries_in_fp32(monkeypatch, caplog):
    p = _guarded_predictor(monkeypatch, torch.bfloat16)
    seen = []

    def fn(batch):
        seen.append(p.amp_dtype)
        if p.amp_dtype is not None:
            raise RuntimeError("FlashAttention only supports Ampere GPUs or newer (bf16 on sm_75)")
        return "ok"

    assert p._run_guarded(fn, 4) == "ok" and "fp32 from now on" in caplog.text
    assert seen == [torch.bfloat16, None] and p.amp_dtype is None


def test_run_guarded_missing_kernels_moves_to_cpu(monkeypatch, caplog):
    p = _guarded_predictor(monkeypatch, None)

    def fn(batch):
        if p.device.type == "cuda":
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return batch

    assert p._run_guarded(fn, 4) == 1 and "runs on the CPU" in caplog.text
    assert p.device.type == "cpu"


def test_time_plan_inference_disables_autograd_and_releases_prev_output(monkeypatch):
    """Regression for A100 40GB OOM in finish_fold: train=False autotune must run under inference_mode."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    model = torch.nn.Linear(4, 2)
    assert all(p.requires_grad for p in model.parameters())
    x = torch.randn(3, 4)
    seen = []

    def fn():
        y = model(x)
        seen.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled(), y.requires_grad))
        return y

    plan = gpu.Plan(None, False, "tuned")
    ms = gpu._time_plan(model, plan, torch.device("cpu"), fn, warmup=1, runs=2, train=False)
    assert ms >= 0.0
    assert seen == [(False, True, False)] * 3

    seen.clear()
    ms_tr = gpu._time_plan(model, plan, torch.device("cpu"), fn, warmup=1, runs=2, train=True)
    assert ms_tr >= 0.0
    assert seen == [(True, False, True)] * 3


def test_compile_supported_covers_every_later_version():
    """F341: the compile allow-list stopped at 62, so openstroke63-* trained eager (E182 ~8 min / epoch)."""
    from openstroke.gpu import compile_supported

    for arch in ("openstroke48", "openstroke49", "openstroke51-poly", "openstroke62-poly", "openstroke63-poly",
                 "openstroke58-line", "openstroke62-line", "openstroke63-line", "openstroke70-line"):
        assert compile_supported(arch), arch
    for arch in ("openstroke47", "openstroke50-poly", "openstroke57-line", "openstroke28", ""):
        assert not compile_supported(arch), arch


def test_inference_batch_follows_the_vram(monkeypatch):
    from types import SimpleNamespace

    import torch

    from openstroke import gpu
    from openstroke.infer import gpu_batch_size

    got = []
    for gb in (2.0, 4.0, 6.0, 8.0, 48.0):
        monkeypatch.setattr(gpu, "gpu_info", lambda d, gb=gb: SimpleNamespace(memory_gb=gb))
        got.append(gpu_batch_size(torch.device("cuda")))
    assert got == [1, 2, 3, 4, 4] and gpu_batch_size(torch.device("cpu")) == 1


def test_out_of_memory_ends_on_the_cpu_and_says_so(caplog):
    import torch

    from openstroke.infer import OpenStroke

    p = OpenStroke.__new__(OpenStroke)
    p.model, p.device, p.amp_dtype, p._batch_arg, p.batch = torch.nn.Linear(1, 1), torch.device("cuda"), None, None, 4
    calls = []

    def fn(batch):
        calls.append((batch, p.device.type))
        if p.device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("full")
        return batch

    assert p._run_guarded(fn, 4) == 1
    said = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(said) == 2 and "batch 1 from now on" in said[0] and "runs on the CPU" in said[1] and p.fallbacks == said
    assert calls == [(4, "cuda"), (1, "cuda"), (1, "cpu")]


def test_fp16_overflow_shows_in_the_predictor(monkeypatch):
    p = _guarded_predictor(monkeypatch, torch.float16)
    p.fallbacks = []
    p.model._fp16_unsafe = True
    assert p._run_guarded(lambda batch: "ok", 4) == "ok"
    assert p.amp_dtype is None and len(p.fallbacks) == 1 and p._run_guarded(lambda batch: "ok", 4) == "ok" and len(p.fallbacks) == 1


def test_log_is_seen_without_and_with_a_logging_setup(monkeypatch, capsys, caplog):
    from openstroke import log

    monkeypatch.setattr(log.LOG, "hasHandlers", lambda: False)
    log.info("one"), log.warn("two"), log.warn("two")
    err = capsys.readouterr().err
    assert "INFO openstroke: one" in err and err.count("WARNING openstroke: two") == 2      # repeated, unlike warnings.warn
    monkeypatch.undo()
    log.info("three")
    assert "three" in caplog.text and not capsys.readouterr().err


@pytest.mark.parametrize("asked, level", [("cpu", "INFO"), (None, "WARNING"), ("cuda:0", "WARNING")])
def test_load_line_warns_when_no_gpu_is_used(caplog, asked, level):
    from pathlib import Path

    from openstroke.infer import OpenStroke

    p = OpenStroke.__new__(OpenStroke)
    p.path, p.arch, p.runtime, p.batch, p._batch_arg, p.window, p.compile = Path("a/best.pt"), "m", "cpu | fp32", 1, None, 65536, None
    p.device = torch.device("cpu")
    p._log_setup(asked)
    assert [r.levelname for r in caplog.records] == [level]
    assert "best.pt" in caplog.text and "batch 1 (auto)" in caplog.text and ("NO USABLE GPU" in caplog.text) == (level == "WARNING")


def test_plan_says_why_a_precision_was_dropped(monkeypatch, caplog, capsys, tmp_path):
    monkeypatch.setenv(gpu.CACHE_ENV, str(tmp_path)), monkeypatch.delenv(gpu.AUTOTUNE_ENV, raising=False)
    fp16, fp32 = gpu.Plan(torch.float16, False, "rule"), gpu.Plan(None, False, "rule")
    monkeypatch.setattr(gpu, "rule_plan", lambda *a, **k: fp16), monkeypatch.setattr(gpu, "candidates", lambda *a, **k: [fp16, fp32])
    monkeypatch.setattr(gpu, "_plan_key", lambda *a: "k"), monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(gpu, "gpu_info", lambda d: gpu.GpuInfo(0, "T4", (7, 5), 14.6, True, ()))
    monkeypatch.setattr("openstroke.models.image_branch.set_image_channels_last", lambda *a: None)

    def timed(model, plan, *a, **k):
        if plan.dtype is not None:
            raise gpu.NonFiniteOutput("inf in the logits")
        return 5.0

    monkeypatch.setattr(gpu, "_time_plan", timed)
    for said in ("autotune", "as measured on this GPU before"):         # measured, then remembered
        assert gpu.plan_for(torch.nn.Linear(1, 1), CUDA0, fn=lambda: None, train=True).dtype is None
        assert said in capsys.readouterr().out
    assert "cannot be used for training" in caplog.text and "inf in the logits" in caplog.text


def test_lost_helper_process_is_logged_once(caplog):
    from openstroke.engine.side_worker import SideWorker

    w = SideWorker()
    w._lost("stopped"), w._lost("stopped")
    assert caplog.text.count("helper process") == 1
    w = SideWorker()
    w.close(), w._lost("stopped")                                       # a normal end says nothing
    assert caplog.text.count("helper process") == 1
