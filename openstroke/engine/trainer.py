"""Cross-validation trainer with YOLO / OpenOBB conventions.

Per validation fold: AdamW (no weight decay on norms / biases), linear warmup then cosine (or linear) decay
from ``lr0`` to ``lr0 * lrf``, AMP (bf16 when the GPU has it, else fp16 + GradScaler), gradient clipping,
EMA weights for validation and checkpoints, non-finite steps skipped, ``best.pt`` (EMA, by val F2),
``last.pt`` (everything, for ``resume``), ``results.csv`` / ``results.png``, early stop after
``patience`` epochs without a better F2. The run ends with a per-page table and a summary over folds.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ..data import (Augment, Page, WindowDataset, coincident_weights, collate, describe, dihedral, eval_windows, page_cohort, raw_items,
                    viewer_isolated_weights, window)
from ..features import FEATURE_NAMES, N_FEATURES
from ..gpu_batch import build_batch
from ..metrics import length_counts, per_page, prf, sweep
from .console import VAL_HEAD, EpochBar, dur, table, val_row
from .async_save import AsyncWriter
from .poly_pool import PolyPool, keep_links
from .ema import ModelEMA
from .report import append_results, plot_results


def param_groups(model, weight_decay, slow_image=True):
    """AdamW groups; the pretrained image backbone (E28 ``img.``, not its new ``img.proj``) learns at 0.1 x lr,
    and newly added OpenStroke51-68 modules learn at 2.0 x lr on warm-start."""

    is_v69 = bool(getattr(model, "poly_v69", False) and getattr(model, "poly_head_v69", None) is not None)
    is_v68 = bool(getattr(model, "poly_v68", False) and getattr(model, "poly_head_v68", None) is not None)
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = p.ndim < 2 or "norm" in n or n.endswith(".bias")
        slow = slow_image and n.startswith("img.") and not n.startswith(("img.proj", "img.stroke_context.", "img.cad_stem.", "img.cad_hi.", "img.corridor_v66."))
        if is_v69:
            # OpenStroke69-Poly: train new 2-Phase Stage-2 PolyBRepHeadV69 at 2.4x lr (1.2e-3),
            # tiny zero-init facing_enc at 1.0x lr, and gently calibrate Stage-1 v66 at 0.4x lr (2e-4)
            if n.startswith("poly_head_v69."):
                lr_scale = 2.4
            elif n.startswith("obj_refiner_v66.facing_enc."):
                lr_scale = 1.0
            elif slow:
                lr_scale = 0.1
            else:
                lr_scale = 0.4
        elif is_v68:
            # OpenStroke68-Poly: train new Stage-2 PolyBRepHeadV68 at 2.0x lr while gently calibrating Stage-1 v67 at 0.4x lr
            if n.startswith("poly_head_v68."):
                lr_scale = 2.0
            elif slow:
                lr_scale = 0.1
            else:
                lr_scale = 0.4
        else:
            fast = n.startswith(("img.proj_true_ep_", "img.cad_hi.", "img.proj_hi_", "img.corridor_v66.", "l1_ep_blk.", "l1_aff.", "belief_refiner.", "draw_ctx.", "tpl_ctx.", "tpl_dash_proj.", "tpl_trunk_gate.", "obj_refiner_v61.", "obj_refiner_v62.", "obj_refiner_v63.", "obj_refiner_v64.", "obj_refiner_v65.", "obj_refiner_v66.", "obj_refiner_v67.", "style_ctx.reg_gate.")) or ".geo_l1_" in n   # OpenStroke51-67-Poly / OpenStroke58-65-Line
            lr_scale = 0.1 if slow else (2.0 if fast else 1.0)
        groups.setdefault((nd, lr_scale), []).append(p)
    return [{"params": ps, "weight_decay": 0.0 if nd else weight_decay, "lr_scale": lr_scale}
            for (nd, lr_scale), ps in groups.items()]


def lr_factor(it: int, total: int, warmup: int, lrf: float, cos: bool) -> float:
    warm = min(1.0, (it + 1) / max(warmup, 1))
    prog = min(max(it - warmup, 0) / max(total - warmup, 1), 1.0)
    f = lrf + (1 - lrf) * (0.5 * (1 + math.cos(math.pi * prog)) if cos else (1 - prog))
    return warm * f


def use_gpu_batch(cfg, device) -> bool:
    v = str(getattr(cfg, "gpu_batch", "auto")).lower()
    return device.type == "cuda" if v == "auto" else v in ("1", "true", "yes")


def resolve_micro_batch(
    batch: int,
    grad_accum: str | int | None,
    gpu_mem_gb: float | None,
    *,
    window: int = 65536,
    has_image: bool = True,
) -> tuple[int, int, str | None]:
    """Resolve ``(micro_batch, accum_steps, note)`` so ``micro_batch * accum_steps`` equals the effective batch.

    - Explicit integer ``grad_accum >= 1`` (e.g. ``batch=4 grad_accum=1`` or ``batch=2 grad_accum=2``):
      obeys the caller verbatim: ``micro_batch = batch``, ``accum_steps = int(grad_accum)``.
    - ``grad_accum == "auto"`` (default): keeps ``(batch, 1)`` on CPU, small windows (< 32k), non-image models,
      or GPUs with ``>= 48.0 GiB`` VRAM (A100 80GB, H100 80GB, RTX PRO 6000 96GB). On smaller GPUs
      (e.g. A100 40GB -> ``max_mb=2``; L4/RTX 24GB -> ``max_mb=1``), splits ``batch`` into exact divisors
      ``(mb, batch // mb)`` so effective batch, steps/epoch, LR schedule, and gradients stay identical while
      cutting peak activation VRAM by ``accum_steps``x.
    """
    b = max(1, int(batch))
    if grad_accum is not None and str(grad_accum).strip().lower() not in ("", "auto"):
        a = int(grad_accum)
        if a < 1:
            raise ValueError(f"grad_accum must be >= 1, got {a}")
        return b, a, None
    if gpu_mem_gb is None or not has_image or int(window) < 32768 or b <= 1:
        return b, 1, None
    mem = float(gpu_mem_gb)
    if mem >= 48.0:
        return b, 1, None
    max_mb = 2 if mem >= 30.0 else 1
    if b <= max_mb:
        return b, 1, None
    mb = 1
    for cand in range(min(max_mb, b), 0, -1):
        if b % cand == 0:
            mb = cand
            break
    accum = b // mb
    note = (
        f"auto VRAM guard ({mem:.1f} GiB < 48 GiB): "
        f"batch={b} -> micro_batch={mb} x grad_accum={accum} (effective batch={b})"
    )
    return mb, accum, note


#: ``steps=auto`` bounds: tiny datasets still get a meaningful epoch, huge ones keep validation reasonably frequent.
AUTO_STEPS_MIN, AUTO_STEPS_MAX = 50, 2000


def effective_batch(batch, grad_accum) -> int:
    """Windows per optimizer step: ``batch`` under ``grad_accum=auto`` (the split keeps it), ``batch * grad_accum`` otherwise."""
    b = max(1, int(batch or 1))
    if grad_accum is not None and str(grad_accum).strip().lower() not in ("", "auto"):
        return b * max(1, int(grad_accum))
    return b


def windows_per_pass(pages, window: int) -> int:
    """Windows that tile every page once (``ceil(shapes / window)``, at least one per page)."""
    w = max(1, int(window))
    return int(sum(max(1, -(-len(p) // w)) for p in pages))


def resolve_steps(steps, pages, window: int, eff_batch: int) -> tuple[int, str | None]:
    """Optimizer steps per epoch. An integer is kept as given; ``"auto"`` (default) makes one epoch one pass over the train
    pages: ``ceil(windows_per_pass / eff_batch)``, clamped to ``[AUTO_STEPS_MIN, AUTO_STEPS_MAX]``. Sampling is unchanged
    (pages ~ sqrt(shapes), random crops); only the epoch length follows the dataset size, so warmup / patience / EMA warmup /
    cosine (all derived from steps x epochs) scale with it."""
    if steps is not None and str(steps).strip().lower() not in ("", "auto"):
        n = int(steps)
        if n < 1:
            raise ValueError(f"steps must be >= 1 or 'auto', got {n}")
        return n, None
    wins = windows_per_pass(pages, window)
    eb = max(1, int(eff_batch))
    n = min(AUTO_STEPS_MAX, max(AUTO_STEPS_MIN, -(-wins // eb)))
    return n, (f"steps=auto -> {n} steps/epoch (one pass = {wins:,} windows of {int(window):,} over {len(pages)} train pages, "
               f"batch {eb})")


PROFILE_ENV = "OPENSTROKE_PROFILE_STEPS"


def _worker_init_fn(_worker_id: int) -> None:
    """Prevent DataLoader CPU workers from spawning nested OpenMP/MKL thread pools that thrash the host CPU."""
    import torch

    torch.set_num_threads(1)


def resolve_workers(workers, world: int = 1, cpus: int | None = None, fork: bool | None = None) -> int:
    """DataLoader processes of one GPU. ``auto``: one per CPU core that is left, 16 at most (every window is seeded by its index, so the
    number changes the speed only). Without fork (Windows) every process holds its own copy of the pages: 8 at most."""
    from .side_worker import cpus as usable_cpus

    cpus = usable_cpus() if cpus is None else cpus
    fork = (os.name == "posix") if fork is None else fork
    if str(workers).strip().lower() == "auto":
        return max(1, min(16 if fork else 8, cpus if cpus <= 4 else cpus - 2) // world)
    n = int(workers)
    return n if world == 1 or not n else max(1, min(n, cpus // world))


class TimedLoader:
    """Iterates a DataLoader and adds up the time training waited for the next batch."""

    def __init__(self, dl):
        self.dl, self.wait = dl, 0.0

    def __len__(self):
        return len(self.dl)

    def __iter__(self):
        it = iter(self.dl)
        while True:
            t = time.perf_counter()
            b = next(it, None)
            self.wait += time.perf_counter() - t
            if b is None:
                return
            yield b


def to_device(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def _update_scale(scaler) -> None:
    """``GradScaler.update`` after a skipped step; when an OOM left no gradient at all there is nothing to update from."""
    try:
        scaler.update()
    except AssertionError:
        pass


def _effective_dtype(model, amp_dtype):
    """Autocast dtype of an inference forward: None = fp32. A model whose fp16 outputs overflowed once stays in fp32."""
    import torch

    if amp_dtype == torch.float16 and getattr(model, "_fp16_unsafe", False):
        return None
    return amp_dtype


def _check_finite(model, raw_z) -> None:
    """fp16 inference: inf / NaN in the outputs (bf16-trained weights can overflow fp16) -> NonFiniteOutput (redo in fp32)."""
    import torch

    from ..gpu import NonFiniteOutput

    outs = [raw_z]
    h = getattr(model, "last_h", None)
    if h is not None:
        outs.append(h)
    e = getattr(model, "last_edge", None)
    if e is not None:
        outs.append(e[0])
    o = getattr(model, "last_obj", None)
    if o is not None:
        outs.append(o)
    oc = getattr(model, "last_obj_cls", None)
    if oc is not None:
        outs.append(oc)
    if not all(bool(torch.isfinite(t).all()) for t in outs if torch.is_tensor(t) and t.is_floating_point()):
        raise NonFiniteOutput("fp16 forward produced inf / NaN")


def score_items(model, page: Page, items: list, window_size: int, device, amp_dtype=None, use_layer: bool = False, use_obj: bool = False,
                edge_acc: list | None = None, piece_acc: list | None = None, group_acc: list | None = None,
                prebuilt_b: dict | None = None, h_acc: list | None = None, maps_out: list | None = None):
    """One batch of (window start, dihedral view) -> token positions, their probabilities, their layer probabilities (or None)."""

    import torch

    from ..models.openstroke2 import topo_mode_of

    with torch.inference_mode():
        if prebuilt_b is not None:
            b = to_device(prebuilt_b, device) if device.type == "cuda" else prebuilt_b
        else:
            ws = []
            for s, k in items:
                w0 = window(page, s, window_size)
                w0.pop("poly68", None)   # Never pass training cache into inference/validation!
                ws.append(dihedral(w0, k) if k else w0)
            t_mode = topo_mode_of(model)
            if device.type == "cuda" and not t_mode:
                b = build_batch(ws, device)
            else:
                b = to_device(collate(ws, topo_mode=t_mode), device)
        dtype = _effective_dtype(model, amp_dtype)
        use_cpu_bf16 = False
        if device.type == "cpu" and dtype is None:
            from ..gpu import cpu_bf16_ok

            use_cpu_bf16 = cpu_bf16_ok()
        ac_dtype = dtype or (torch.bfloat16 if use_cpu_bf16 else torch.float32)
        cap_v68 = h_acc is not None and (getattr(model, "poly_head_v68", None) is not None or getattr(model, "poly_head_v69", None) is not None)
        if cap_v68:
            model._capture_v68_ctx = True
        try:
            with torch.autocast(device_type=device.type, dtype=ac_dtype,
                                enabled=(device.type == "cuda" and dtype is not None) or use_cpu_bf16):
                raw_z = model(b).float()
        finally:
            if cap_v68:
                model._capture_v68_ctx = False
        v68_ctx = getattr(model, "_last_v68_ctx", None) if cap_v68 else None
        if cap_v68:
            model._last_v68_ctx = None
        if dtype == torch.float16:
            _check_finite(model, raw_z)
        if raw_z.ndim == 3 and raw_z.shape[-1] > 1:
            scls_p = torch.softmax(raw_z, dim=-1)
            prob = (1.0 - scls_p[..., 0]).cpu().numpy()
            scls_np = scls_p.cpu().numpy()
        else:
            prob = torch.sigmoid(raw_z).cpu().numpy()
            scls_np = None
        pos = b["pos"].cpu().numpy()
        m = pos >= 0
        if cap_v68 and v68_ctx is not None and v68_ctx.get("h") is not None:
            hv_cpu = v68_ctx["h"].half().cpu().numpy()
            h_acc.append([(pos[bi][m[bi]], hv_cpu[bi][m[bi]]) for bi in range(len(items))])
            if maps_out is not None and len(items) == 1 and items[0][1] == 0:
                maps_out.append((v68_ctx.get("hi_info"), v68_ctx.get("fpn_info")))
        tok = None
        if use_layer:
            lp = torch.sigmoid(model.last_layer.float())
            tok = torch.gather(lp, 1, b["layer"].clamp(max=lp.shape[1] - 1)).cpu().numpy()[m]
        cls = None
        if use_obj:   # the class head ran in the same forward pass: read it here instead of a second pass (speed)
            o_v67 = getattr(model, "last_obj_cls", None)
            if o_v67 is not None:
                cls = torch.softmax(o_v67.float(), dim=-1).cpu().numpy()[m]   # OpenStroke67: dynamic (M, K_obj) probs
            elif getattr(model, "last_obj", None) is not None:
                from ..objects import N_CLASSES, OFFSET_SCALE
                o = model.last_obj.float()
                cls = torch.cat([torch.softmax(o[..., :N_CLASSES], -1), o[..., N_CLASSES:] * OFFSET_SCALE], -1).cpu().numpy()[m]   # probs + offset (pt)
        if group_acc is not None and getattr(model, "group_head", None) is not None and getattr(model, "last_h", None) is not None:
            hf = model.last_h.float()
            scls = torch.softmax(model.group_head.forward_strokes(hf), -1).half().cpu().numpy()
            hf_cpu = hf.half().cpu().numpy()
            # Keep per-window slices so predict_page uses C-vectorized direct indexing instead of slow np.add.at (~3x faster!)
            group_acc.append([(pos[bi][m[bi]], hf_cpu[bi][m[bi]], scls[bi][m[bi]]) for bi in range(len(items))])
        if edge_acc is not None and getattr(model, "last_edge", None) is not None:   # OpenStroke30: same-object logit per link, as page positions
            z, i, j = model.last_edge
            pf = pos.reshape(-1)
            a, c = pf[i.cpu().numpy()], pf[j.cpu().numpy()]
            ok = (a >= 0) & (c >= 0)
            edge_acc.append((np.minimum(a, c)[ok], np.maximum(a, c)[ok], z.float().cpu().numpy()[ok]))
        lp = getattr(model, "last_piece", None)
        if piece_acc is not None and lp is not None:   # OpenStroke34: piece outputs of the plain views (pieces are not turned by TTA here)
            plain = np.array([k == 0 for _, k in items])
            pid = b["pc_id"].cpu().numpy()
            pm = b["pc_mask"].cpu().numpy() & plain[:, None]
            fg = torch.sigmoid(lp["fg"].float()).cpu().numpy()
            pc = torch.softmax(lp["cls"].float(), -1).cpu().numpy()
            if "region_features" in lp:
                pc = np.concatenate((pc, lp["region_features"].float().cpu().numpy()), axis=-1)
            P = pid.shape[1]
            li, lj = lp["i"].cpu().numpy(), lp["j"].cpu().numpy()
            ok = plain[li // P] & plain[lj // P] if len(li) else np.zeros(0, bool)
            a, c = pid.reshape(-1)[li[ok]], pid.reshape(-1)[lj[ok]]
            piece_acc.append((pid[pm], fg[pm], pc[pm], np.minimum(a, c), np.maximum(a, c), lp["link"].float().cpu().numpy()[ok]))
    return pos[m], prob[m], tok, cls, (scls_np[m] if scls_np is not None else None)


def predict_page(model, page: Page, window_size: int, device, batch: int = 4, tta: int = 1, amp_dtype=None,
                 layer_out: list | None = None, on_batch=None, obj_out: list | None = None, edge_out: list | None = None,
                 piece_out: list | None = None, group_out: list | None = None, cls_out: list | None = None,
                 h_out: list | None = None):
    """Probabilities for every token of ``page``: windows with stride window/2 and ``tta`` dihedral views,
    all averaged. With a layer head and ``layer_out`` given, also appends each token's layer probability (its layer's
    logit in each window it was in, averaged the same way). For multi-class stroke models (``stroke_classes > 1``),
    returns foreground probability ``1 - p_other`` and appends full ``(N, C)`` class probabilities into ``cls_out``.

    ``amp_dtype``: autocast dtype on CUDA, None = fp32 (see ``openstroke.gpu.amp_dtype``). fp16 outputs with inf / NaN
    (bf16-trained weights overflowing on a GPU without bf16, e.g. Turing) redo the page in fp32, and the model stays in
    fp32 from then on (the output lists are only appended once the whole page is done)."""
    import torch

    args = (model, page, window_size, device, batch, tta)
    outs = dict(layer_out=layer_out, on_batch=on_batch, obj_out=obj_out, edge_out=edge_out, piece_out=piece_out,
                group_out=group_out, cls_out=cls_out, h_out=h_out)
    from ..gpu import NonFiniteOutput

    try:
        return _predict_page(*args, _effective_dtype(model, amp_dtype), **outs)
    except NonFiniteOutput:
        if amp_dtype != torch.float16:
            raise
        model._fp16_unsafe = True
        from .. import log

        log.warn("fp16 inference overflowed (inf / NaN): this model runs in fp32 on this GPU from now on, slower")
        return _predict_page(*args, None, **outs)


def _merge_eval_singles(singles: list[dict]) -> dict:
    """Stack B single-window collated dicts into one padded batch matching ``collate(ws, ...)`` bit-for-bit."""
    import torch

    if len(singles) == 1:
        return singles[0]
    B = len(singles)
    out: dict[str, torch.Tensor] = {}
    _FILL_NEG1 = {"pos", "oinst"}
    for key, t0 in singles[0].items():
        if key in ("mode", "page_ctx") or t0.ndim <= 1:
            out[key] = torch.cat([s[key] for s in singles], dim=0)
        elif key.startswith("perm"):
            M = max(int(s[key].shape[2]) for s in singles)
            if all(int(s[key].shape[2]) == M for s in singles):
                out[key] = torch.cat([s[key] for s in singles], dim=0)
            else:
                buf = torch.arange(M, dtype=t0.dtype).view(1, 1, M).expand(B, int(t0.shape[1]), M).clone()
                for bi, s in enumerate(singles):
                    m = int(s[key].shape[2])
                    buf[bi, :, :m] = s[key][0]
                out[key] = buf
        else:
            M = max(int(s[key].shape[1]) for s in singles)
            if all(int(s[key].shape[1]) == M for s in singles):
                out[key] = torch.cat([s[key] for s in singles], dim=0)
            else:
                shape = (B, M, *t0.shape[2:])
                if key in _FILL_NEG1:
                    buf = torch.full(shape, -1, dtype=t0.dtype)
                elif key == "pair_teacher":
                    buf = torch.full(shape, -1.0, dtype=t0.dtype)
                elif key == "lw":
                    buf = torch.ones(shape, dtype=t0.dtype)
                else:
                    buf = torch.zeros(shape, dtype=t0.dtype)
                for bi, s in enumerate(singles):
                    m = int(s[key].shape[1])
                    buf[bi, :m] = s[key][0]
                out[key] = buf
    return out


def _build_eval_batch(
    page: Page,
    sub_items: list[tuple[int, int]],
    window_size: int,
    t_mode: str | None,
    *,
    tta: int = 1,
    win_cache: dict | None = None,
    topo_ex=None,
    pin: bool = False,
):
    """Build one inference/eval batch with TTA ``topo_feat`` reuse + multi-threaded CPU collate & topology.

    Because every feature in ``topo_feat`` is strictly dihedral-invariant (flip / rot90), ``tta > 1`` views of
    the same window ``s`` reuse the cached base window ``w0`` and sorted ``topo_feat`` lookup (eliminating up to
    7x redundant ``window()`` + ``topo_uni`` passes with exact parity). When ``tta == 1`` and ``len(sub_items) > 1``,
    runs ``window + collate + compute_graph_topo`` concurrently across batch items via ``topo_ex``.
    """
    import torch

    use_tta_cache = (t_mode is not None) and (tta > 1) and (win_cache is not None)
    if win_cache is not None and len(win_cache) >= 2:
        cur_s = {s for s, _ in sub_items}
        for k_old in list(win_cache):
            if k_old not in cur_s:
                del win_cache[k_old]

    if topo_ex is not None and len(sub_items) > 1 and not use_tta_cache and getattr(page, "pieces", None) is None:
        def _build_one(item: tuple[int, int]) -> dict:
            s, k = item
            w0 = window(page, s, window_size)
            w0.pop("poly68", None)
            wk = dihedral(w0, k) if k else w0
            return collate([wk], topo_mode=t_mode)

        b_cpu = _merge_eval_singles(list(topo_ex.map(_build_one, sub_items)))
        if pin:
            b_cpu = {k: (v.pin_memory() if hasattr(v, "pin_memory") else v) for k, v in b_cpu.items()}
        return b_cpu

    entries = []
    for s, k in sub_items:
        cached = win_cache.get(s) if win_cache is not None else None
        if cached is None:
            w0 = window(page, s, window_size)
            w0.pop("poly68", None)
            t_lookup = None
            if use_tta_cache:
                b0 = collate([w0], topo_mode=t_mode)
                m0 = b0["mask0"][0].numpy()
                pos0 = b0["pos"][0, m0].numpy()
                tf0 = b0["topo_feat"][0, m0].numpy()
                if len(pos0):
                    o0 = np.argsort(pos0)
                    t_lookup = (pos0[o0], tf0[o0])
                else:
                    t_lookup = (np.zeros(0, np.int64), np.zeros((0, tf0.shape[-1]), np.float32))
            if win_cache is not None:
                win_cache[s] = (w0, t_lookup)
        else:
            w0, t_lookup = cached
        entries.append((dihedral(w0, k) if k else w0, t_lookup))

    ws = [e[0] for e in entries]
    b_cpu = collate(ws, topo_mode=None)
    if t_mode is not None:
        B_cur, N_cur = b_cpu["mask0"].shape
        if use_tta_cache:
            d_t = entries[0][1][1].shape[-1]
            tf_out = torch.zeros((B_cur, N_cur, d_t), dtype=torch.float32)
            for bi, (_, (pos0_s, tf0_s)) in enumerate(entries):
                if not len(pos0_s):
                    continue
                pm = b_cpu["mask0"][bi].numpy()
                pos_k = b_cpu["pos"][bi, pm].numpy()
                if len(pos_k):
                    idx = np.searchsorted(pos0_s, pos_k)
                    tf_out[bi, pm] = torch.from_numpy(tf0_s[idx])
            b_cpu["topo_feat"] = tf_out
        else:
            from ..models.openstroke2 import compute_graph_topo

            if topo_ex is not None and B_cur > 1:
                _KEYS = ("mask0", "xy0", "length", "x", "edges", "emask", "ekind")
                avail = [kk for kk in _KEYS if kk in b_cpu]

                def _one_topo(bi: int):
                    return compute_graph_topo({kk: b_cpu[kk][bi:bi + 1] for kk in avail}, t_mode)

                b_cpu["topo_feat"] = torch.cat(list(topo_ex.map(_one_topo, range(B_cur))), dim=0)
            else:
                b_cpu["topo_feat"] = compute_graph_topo(b_cpu, t_mode)
    if pin:
        b_cpu = {k: (v.pin_memory() if hasattr(v, "pin_memory") else v) for k, v in b_cpu.items()}
    return b_cpu


def _add_rows(total: np.ndarray, pos: np.ndarray, vals: np.ndarray) -> None:
    """``np.add.at(total, pos, vals)`` for (n, C) float64 totals, one ``np.bincount`` per column (~10x faster; the same sums,
    float64 rounding aside)."""
    n = total.shape[0]
    for j in range(total.shape[1]):
        total[:, j] += np.bincount(pos, weights=vals[:, j], minlength=n)


def _predict_page(model, page: Page, window_size: int, device, batch: int = 4, tta: int = 1, amp_dtype=None,
                  layer_out: list | None = None, on_batch=None, obj_out: list | None = None, edge_out: list | None = None,
                  piece_out: list | None = None, group_out: list | None = None, cls_out: list | None = None,
                  h_out: list | None = None):

    total = np.zeros(len(page), np.float64)
    count = np.zeros(len(page), np.float64)
    ltotal = np.zeros(len(page), np.float64)
    use_layer = layer_out is not None and getattr(model, "layer_mlp", None) is not None
    use_obj = obj_out is not None and (
        getattr(model, "obj_mlp", None) is not None
        or (getattr(model, "obj_refiner_v67", None) is not None and int(getattr(model, "obj_classes", 0)) >= 2)
    )
    use_group = group_out is not None and getattr(model, "group_head", None) is not None
    use_cls = cls_out is not None and int(getattr(model, "stroke_classes", 1)) > 1
    use_h68 = h_out is not None and (getattr(model, "poly_head_v68", None) is not None or getattr(model, "poly_head_v69", None) is not None)
    ctotal = None
    sctotal = None
    htotal = None
    stotal = None
    h68_total = None
    items = [(s, k) for s in eval_windows(page, window_size) for k in range(tta)]
    single_plain_ok = use_h68 and len(items) == 1 and items[0][1] == 0
    v68_maps_acc = [] if single_plain_ok else None
    edge_acc = [] if edge_out is not None and (getattr(model, "edge_mlp", None) is not None or getattr(model, "obj_refiner_v61", None) is not None or getattr(model, "obj_refiner_v62", None) is not None or getattr(model, "obj_refiner_v63", None) is not None or getattr(model, "obj_refiner_v64", None) is not None or getattr(model, "obj_refiner_v65", None) is not None or getattr(model, "obj_refiner_v66", None) is not None or getattr(model, "obj_refiner_v67", None) is not None) else None
    piece_acc = [] if piece_out is not None and getattr(model, "piece", None) is not None and page.pieces is not None else None
    model.eval()
    n_page = len(page)
    batches = [items[a:a + batch] for a in range(0, len(items), batch)]

    from concurrent.futures import ThreadPoolExecutor
    from ..models.openstroke2 import topo_mode_of

    t_mode = topo_mode_of(model)
    use_prefetch = (device.type == "cuda") and len(batches) > 1
    n_topo_workers = min(4, max(1, os.cpu_count() or 1)) if (t_mode is not None or batch > 1) else 1
    win_cache = {} if (tta > 1 and items) else None

    def _acc_batch(pos, prob, tok, cls, scls, g_batch, h_batch=None):
        nonlocal sctotal, ctotal, htotal, stotal, h68_total, total, count, ltotal
        total += np.bincount(pos, weights=prob, minlength=n_page)
        count += np.bincount(pos, minlength=n_page)
        if use_cls and scls is not None:
            if sctotal is None:
                sctotal = np.zeros((n_page, scls.shape[1]), np.float64)
            _add_rows(sctotal, pos, scls)
        if use_layer:
            ltotal += np.bincount(pos, weights=tok, minlength=n_page)
        if use_obj:
            if ctotal is None:
                ctotal = np.zeros((len(page), cls.shape[1]), np.float64)
            _add_rows(ctotal, pos, cls)
        if use_group and g_batch:
            for p_w, h_w, s_w in g_batch[0]:
                if not len(p_w):
                    continue
                if htotal is None:
                    htotal = np.zeros((n_page, h_w.shape[1]), np.float32)
                    stotal = np.zeros((n_page, s_w.shape[1]), np.float32)
                htotal[p_w] += h_w
                stotal[p_w] += s_w
        if use_h68 and h_batch:
            for p_w, h_w in h_batch[0]:
                if not len(p_w):
                    continue
                if h68_total is None:
                    h68_total = np.zeros((n_page, h_w.shape[1]), np.float32)
                h68_total[p_w] += h_w

    def _maybe_plan(prebuilt_b):
        nonlocal amp_dtype
        if device.type != "cuda" or amp_dtype is None or getattr(model, "_fp16_unsafe", False):
            return prebuilt_b
        existing = getattr(model, "_openstroke_plan", None)
        if existing is not None:
            amp_dtype = existing.dtype
            return prebuilt_b
        img = getattr(model, "img", None)
        is_compiled = bool(getattr(model, "_openstroke_compiled", False)) or (
            img is not None and any(hasattr(getattr(img, nm, None), "_orig_mod") for nm in ("stem", "layer2", "layer3"))
        )
        b_dev = to_device(prebuilt_b, device)
        if is_compiled:
            return b_dev
        from ..gpu import plan_for
        import torch

        def _infer_once():
            with torch.inference_mode():
                return model(b_dev)

        plan = plan_for(model, device, fn=_infer_once, amp=True, train=False, verbose=False)
        amp_dtype = plan.dtype
        return b_dev

    if use_prefetch:
        with ThreadPoolExecutor(max_workers=1) as ex, (
            ThreadPoolExecutor(max_workers=n_topo_workers) if n_topo_workers > 1 else nullcontext()
        ) as topo_ex:
            t_ex = topo_ex if n_topo_workers > 1 else None
            fut = ex.submit(
                _build_eval_batch, page, batches[0], window_size, t_mode,
                tta=tta, win_cache=win_cache, topo_ex=t_ex, pin=True,
            )
            done = 0
            for bi, sub in enumerate(batches):
                prebuilt = fut.result()
                if bi + 1 < len(batches):
                    fut = ex.submit(
                        _build_eval_batch, page, batches[bi + 1], window_size, t_mode,
                        tta=tta, win_cache=win_cache, topo_ex=t_ex, pin=True,
                    )
                if bi == 0:
                    prebuilt = _maybe_plan(prebuilt)
                g_batch = [] if use_group else None
                h_batch = [] if use_h68 else None
                pos, prob, tok, cls, scls = score_items(
                    model, page, sub, window_size, device, amp_dtype, use_layer, use_obj, edge_acc,
                    piece_acc, group_acc=g_batch, prebuilt_b=prebuilt, h_acc=h_batch, maps_out=v68_maps_acc,
                )
                _acc_batch(pos, prob, tok, cls, scls, g_batch, h_batch)
                done += len(sub)
                if on_batch is not None:
                    on_batch(done, len(items))
    elif batches:
        with (ThreadPoolExecutor(max_workers=n_topo_workers) if n_topo_workers > 1 else nullcontext()) as topo_ex:
            t_ex = topo_ex if n_topo_workers > 1 else None
            done = 0
            for bi, sub in enumerate(batches):
                prebuilt = None
                if tta > 1 or len(sub) > 1 or device.type == "cuda":
                    prebuilt = _build_eval_batch(
                        page, sub, window_size, t_mode,
                        tta=tta, win_cache=win_cache, topo_ex=t_ex, pin=(device.type == "cuda"),
                    )
                    if bi == 0:
                        prebuilt = _maybe_plan(prebuilt)
                g_batch = [] if use_group else None
                h_batch = [] if use_h68 else None
                pos, prob, tok, cls, scls = score_items(
                    model, page, sub, window_size, device, amp_dtype, use_layer, use_obj, edge_acc,
                    piece_acc, group_acc=g_batch, prebuilt_b=prebuilt, h_acc=h_batch, maps_out=v68_maps_acc,
                )
                _acc_batch(pos, prob, tok, cls, scls, g_batch, h_batch)
                done += len(sub)
                if on_batch is not None:
                    on_batch(done, len(items))
    if use_cls:
        nc = int(getattr(model, "stroke_classes", 3))
        if sctotal is not None:
            cls_out.append((sctotal / np.maximum(count, 1)[:, None]).astype(np.float32))
        else:
            z0 = np.zeros((n_page, nc), np.float32)
            z0[:, 0] = 1.0
            cls_out.append(z0)
    if use_layer:
        layer_out.append(ltotal / np.maximum(count, 1))
    if use_obj:   # (n, N_CLASSES + 2): class probabilities, then the offset to the object centre in pt
        obj_out.append(ctotal / np.maximum(count, 1)[:, None] if ctotal is not None else np.zeros((len(page), 0)))
    if use_group:
        denom = np.maximum(count, 1.0).astype(np.float32)[:, None]
        if htotal is not None:
            group_out.append(((htotal / denom).astype(np.float16), (stotal / denom).astype(np.float16)))
        else:
            C = getattr(model.group_head, "dim", 64)
            K = getattr(model.group_head, "n_classes", 8)
            group_out.append((np.zeros((len(page), C), np.float16), np.zeros((len(page), K), np.float16)))
    if use_h68:
        denom = np.maximum(count, 1.0).astype(np.float32)[:, None]
        c_dim = int(model.config["dims"][0])
        h_arr = (h68_total / denom).astype(np.float16) if h68_total is not None else np.zeros((len(page), c_dim), np.float16)
        h_out.append({"h": h_arr, "maps": v68_maps_acc[0] if (v68_maps_acc and len(v68_maps_acc) == 1) else None})
    if edge_acc is not None:   # (E, 2) page positions (a < b) and the mean same-object logit over windows and views
        edge_out.append(merge_edges(edge_acc, len(page)))
    if piece_acc is not None:   # OpenStroke34: per piece (npz row) its mean pipe probability / class probabilities, per link its mean logit
        q = merge_pieces(piece_acc)
        if model.piece.region is not None:
            from ..objects import N_CLASSES
            embedding = q["cls"][:, N_CLASSES:]
            q["cls"] = q["cls"][:, :N_CLASSES].copy()
            q.update(model.piece.region.decode_page(page, q, embedding))
        piece_out.append(q)
    return total / np.maximum(count, 1)


def merge_pieces(acc: list) -> dict:
    """Piece outputs seen in several windows: means per piece id and per link. -> {pid, fg, cls, pe (E, 2), plink}."""
    if not acc:
        return {"pid": np.zeros(0, np.int64), "fg": np.zeros(0, np.float32), "cls": np.zeros((0, 0), np.float32),
                "pe": np.zeros((0, 2), np.int64), "plink": np.zeros(0, np.float32)}
    ids = np.concatenate([x[0] for x in acc]).astype(np.int64)
    u, inv = np.unique(ids, return_inverse=True)
    cnt = np.bincount(inv)
    fg = np.bincount(inv, weights=np.concatenate([x[1] for x in acc])) / cnt
    cl = np.concatenate([x[2] for x in acc])
    cls = np.stack([np.bincount(inv, weights=cl[:, k], minlength=len(u)) for k in range(cl.shape[1])], 1) / cnt[:, None]
    n = int(max(u.max() if len(u) else 0, max((x[4].max() for x in acc if len(x[4])), default=0))) + 1
    pe, plink = merge_edges([(x[3], x[4], x[5]) for x in acc], n)
    return {"pid": u, "fg": fg.astype(np.float32), "cls": cls.astype(np.float32), "pe": pe, "plink": plink}


def merge_edges(acc: list, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per link seen in several windows / views: its mean logit. -> ((E, 2) int64, (E,) float32)."""
    if not acc:
        return np.zeros((0, 2), np.int64), np.zeros(0, np.float32)
    a = np.concatenate([x[0] for x in acc]).astype(np.int64)
    if not len(a):
        return np.zeros((0, 2), np.int64), np.zeros(0, np.float32)
    b = np.concatenate([x[1] for x in acc]).astype(np.int64)
    z = np.concatenate([x[2] for x in acc]).astype(np.float64)
    raw_k = a * n + b
    order = np.argsort(raw_k, kind="quicksort")
    sk = raw_k[order]
    chg = np.empty(len(sk), dtype=bool)
    chg[0] = True
    if len(sk) > 1:
        chg[1:] = sk[1:] != sk[:-1]
    starts = np.flatnonzero(chg)
    key = sk[starts]
    cnt = np.empty(len(starts), dtype=np.float64)
    cnt[:-1] = starts[1:] - starts[:-1]
    cnt[-1] = len(sk) - starts[-1]
    mean = np.add.reduceat(z[order], starts) / cnt
    return np.stack([key // n, key % n], 1), mean.astype(np.float32)


def class_accuracy(pages, obj_out) -> tuple[float, dict]:
    """OpenStroke29: length-weighted accuracy of the class head on the labelled strokes that have a class (ocls > 0), overall and per
    class (6 benchmark classes: square-to-round variants merged into their base; Tee kept). -> (overall, {class: accuracy})."""
    from ..objects import HVAC6_MERGE_IDX, HVAC_CLASSES, N_CLASSES

    def m6(k):
        k = np.asarray(k)
        out = k.copy()
        for a, b in HVAC6_MERGE_IDX.items():
            out[k == a] = b if b is not None else a
        return out

    hit = np.zeros(N_CLASSES)
    tot = np.zeros(N_CLASSES)
    for p, pc in zip(pages, obj_out):
        y = (p.label > 0) & (p.ocls > 0)
        if not y.any():
            continue
        g = m6(p.ocls[y])
        pr = pc[y, :N_CLASSES].copy()
        pr[:, 0] = -1.0
        q = m6(pr.argmax(1))
        w = p.length[y]
        np.add.at(tot, g, w)
        np.add.at(hit, g, w * (q == g))
    per = {HVAC_CLASSES[k]: float(hit[k] / tot[k]) for k in range(1, N_CLASSES) if tot[k] > 0}
    return float(hit.sum() / max(tot.sum(), 1e-9)), per


def poly_page_inputs(
    model,
    page: Page,
    prob_page: np.ndarray,
    oprob_page: np.ndarray | None,
    h_info: dict | None,
    escore: tuple[np.ndarray, np.ndarray] | None,
    device,
    *,
    segs=None,
    curved: np.ndarray | None = None,
    n_shapes: int | None = None,
    attrs: dict | None = None,
) -> dict | None:
    """Everything the closed-polygon head reads from the stroke pass of ONE page; nothing in it depends on a threshold.

    ``run_poly_inputs`` turns it into objects and never changes it, so one stroke pass can be followed by any number of
    object passes (the test viewer rebuilds the objects at another stroke threshold). None: no head or an empty page.
    """
    import torch

    is_v69 = getattr(model, "poly_head_v69", None) is not None
    if (not is_v69 and getattr(model, "poly_head_v68", None) is None) or len(page) == 0:
        return None

    if segs is None:
        cached_s = getattr(page, "_v68_segs_cache", None)
        if cached_s is None and getattr(page, "npz_path", None):
            from ..relabel import page_segments_of

            with np.load(page.npz_path, allow_pickle=True) as z:
                segs_l = page_segments_of(z)
                n_sh_l = len(segs_l.shape_offsets) - 1
                cur_l = (z["op_counts"][:, 1] > 0) if "op_counts" in z.files else np.zeros(n_sh_l, dtype=bool)
                attrs_l = {k: z[k] for k in ("width", "stroke_rgb", "type_code") if k in z.files}
            cached_s = (segs_l, cur_l, n_sh_l)
            page._v68_segs_cache = cached_s
            page._v69_attrs_cache = attrs_l if len(attrs_l) == 3 else None
        if cached_s is None:
            return None
        segs, curved, n_shapes = cached_s
    if attrs is None and is_v69:
        attrs = getattr(page, "_v69_attrs_cache", None)
        if attrs is None and getattr(page, "npz_path", None):
            try:
                with np.load(page.npz_path, allow_pickle=True) as z:
                    attrs_l = {k: z[k] for k in ("width", "stroke_rgb", "type_code") if k in z.files}
                attrs = attrs_l if len(attrs_l) == 3 else None
                page._v69_attrs_cache = attrs
            except Exception:
                attrs = None

    n_sh = int(n_shapes) if n_shapes is not None else max(int(len(segs.shape_offsets) - 1), int(page.index.max()) + 1)
    prob_full = np.zeros(n_sh, dtype=np.float32)
    prob_full[page.index] = np.asarray(prob_page, dtype=np.float32)

    oprob_full = None
    if oprob_page is not None and oprob_page.ndim == 2 and oprob_page.shape[1] >= 2:
        oprob_full = np.zeros((n_sh, oprob_page.shape[1]), dtype=np.float32)
        oprob_full[:, 0] = 1.0
        oprob_full[page.index] = np.asarray(oprob_page, dtype=np.float32)

    c_dim = int(model.config["dims"][0])
    h_full = np.zeros((n_sh, c_dim), dtype=np.float32)
    if h_info is not None and h_info.get("h") is not None and len(h_info["h"]) == len(page):
        h_full[page.index] = np.asarray(h_info["h"], dtype=np.float32)

    edges_full = None
    if escore is not None and len(escore[0]):
        ep_idx = page.index[escore[0]]
        ep_pr = (1.0 / (1.0 + np.exp(-np.clip(np.asarray(escore[1], dtype=np.float64), -20.0, 20.0)))).astype(np.float32)
        edges_full = (ep_idx, ep_pr)

    # Compute exact page center matching collate()'s `(min + max) / 2`
    xy_p = np.asarray(page.xy, dtype=np.float64)
    center_xy = (xy_p.min(axis=0) + xy_p.max(axis=0)) * 0.5
    maps = h_info.get("maps") if isinstance(h_info, dict) else None
    if maps is not None and maps[0] is not None:
        hi_info, fpn_info = maps
    elif getattr(model, "img", None) is not None and hasattr(model.img, "extract_feature_maps"):
        with torch.inference_mode():
            xy0_t = torch.from_numpy((xy_p - center_xy[None, :]).astype(np.float32)).unsqueeze(0).to(device)
            pts_t = torch.from_numpy(np.asarray(page.pts, dtype=np.float32)).unsqueeze(0).to(device)
            x_t = torch.from_numpy(np.asarray(page.x, dtype=np.float32)).unsqueeze(0).to(device)
            m_t = torch.ones((1, len(page)), dtype=torch.bool, device=device)
            hi_info, fpn_info = model.img.extract_feature_maps(xy0_t, pts_t, x_t, m_t)
    else:
        hi_info = fpn_info = None

    return {
        "h_stroke": torch.from_numpy(h_full),
        "prob": prob_full,
        "oprob": oprob_full,
        "hi_info": hi_info,
        "fpn_info": fpn_info,
        "segs": segs,
        "curved": curved,
        "center_xy": center_xy,
        "edges": edges_full,
        "length": segs.shape_length().astype(np.float64),
        "attrs": attrs,
    }


def run_poly_inputs(
    model,
    inputs: dict | None,
    *,
    prop_thr: float | None = None,
    fg_thr: float = 0.45,
    keep_both_thr: float = 0.45,
    iou_min: float = 0.30,
    max_polys: int | None = None,
    proposals: tuple | None = None,
) -> dict:
    """Closed objects of one page from ``poly_page_inputs``: build the faces of strokes ``p >= prop_thr``, then score them."""
    if inputs is None:
        return {"objects": [], "polys": [], "obj_class_names": list(model.config.get("obj_class_names") or [])}
    x = inputs
    if getattr(model, "poly_head_v69", None) is not None:
        return model.predict_poly_v69(
            x["h_stroke"], x["prob"], x["hi_info"], x["fpn_info"], x["segs"], x["curved"],
            center_xy=x["center_xy"], edges=x["edges"], edges_are_probs=True, length=x["length"], attrs=x["attrs"],
            prop_thr=prop_thr,
            fg_thr=fg_thr, keep_both_thr=keep_both_thr, iou_min=iou_min,
            max_polys=int(max_polys) if max_polys is not None else 2500, proposals=proposals,
        )
    return model.predict_poly_v68(
        x["h_stroke"], x["prob"], x["oprob"], x["hi_info"], x["fpn_info"], x["segs"], x["curved"],
        center_xy=x["center_xy"], edges=x["edges"], length=x["length"],
        prop_thr=float(prop_thr) if prop_thr is not None else 0.25,
        fg_thr=fg_thr, keep_both_thr=keep_both_thr, iou_min=iou_min,
        max_polys=int(max_polys) if max_polys is not None else 1200,
    )


def run_poly_v68_page(
    model,
    page: Page,
    prob_page: np.ndarray,
    oprob_page: np.ndarray | None,
    h_info: dict | None,
    escore: tuple[np.ndarray, np.ndarray] | None,
    device,
    *,
    segs=None,
    curved: np.ndarray | None = None,
    n_shapes: int | None = None,
    attrs: dict | None = None,
    **kw,
) -> dict:
    """Run the ``OpenStroke68Poly`` / ``OpenStroke69Poly`` closed-polygon B-Rep head on ONE full page (0 HGB).

    Shared by live Val ``POLY50``/``POLY75`` evaluation (``trainer.py``) and ``score_all.py``; ``infer.py`` calls the same two
    steps. ``kw``: the thresholds and ``proposals`` of ``run_poly_inputs``.
    """
    inputs = poly_page_inputs(model, page, prob_page, oprob_page, h_info, escore, device, segs=segs, curved=curved,
                              n_shapes=n_shapes, attrs=attrs)
    return run_poly_inputs(model, inputs, **kw)


def evaluate(model, pages, cfg, device, amp_dtype, tta=1, layer_out: list | None = None, obj_out: list | None = None,
             edge_out: list | None = None, piece_out: list | None = None, group_out: list | None = None,
             cls_out: list | None = None, h_out: list | None = None):
    scores = [predict_page(model, p, cfg.window, device, cfg.val_batch, tta, amp_dtype, layer_out, obj_out=obj_out, edge_out=edge_out,
                           piece_out=piece_out if p.pieces is not None else None, group_out=group_out, cls_out=cls_out, h_out=h_out)
              for p in pages]
    equal_pages = getattr(cfg, "gt_only", False) and not any(
        getattr(model, key, None) is not None for key in ("obj_mlp", "edge_mlp", "piece", "layer_mlp", "group_head", "obj_refiner_v61", "obj_refiner_v62", "obj_refiner_v63", "obj_refiner_v64", "obj_refiner_v65", "obj_refiner_v66"))
    labels, lengths = [p.label for p in pages], [p.length for p in pages]
    if getattr(cfg, "hard_pairs", False):
        from ..hard_pairs import THRESHOLD

        fixed, at05 = sweep(scores, labels, lengths, thresholds=np.array([THRESHOLD, 0.5]), equal_pages=True)["curve"]
        return scores, fixed, at05
    select = (getattr(cfg, "protocol", None) or {}).get("select")
    if select:   # a dataset protocol (F213): threshold and best.pt from the mean F2 of the selected cohorts
        best, at05 = cohort_select(scores, pages, select)
        return scores, best, at05
    sw = sweep(scores, labels, lengths, equal_pages=equal_pages)
    at05 = next(r for r in sw["curve"] if abs(r["threshold"] - 0.5) < 1e-9)
    best_row = sw["best"]
    # F249: When select_by=object on a flat F2 plateau (e.g. E151 F2=0.943..0.945 across thr=0.45..0.75), break ties
    # within 0.003 of peak F2 by maximizing Stroke F1 (higher Precision without sacrificing F2) so late epochs land at
    # their true operating threshold (~0.70) instead of randomly picking thr=0.45 and getting penalized vs early epochs.
    if str(getattr(cfg, "select_by", "stroke")) == "object" and sw["curve"]:
        peak_f2 = float(best_row["f2"])
        def _f1_key(r):
            p_r, r_r = float(r["precision"]), float(r["recall"])
            f1_r = (2.0 * p_r * r_r / (p_r + r_r)) if (p_r + r_r) > 0.0 else 0.0
            return (f1_r, float(r["f2"]), float(r["threshold"]))
        plateau = [r for r in sw["curve"] if float(r["f2"]) >= peak_f2 - 0.003]
        if plateau:
            best_row = max(plateau, key=_f1_key)
    return scores, best_row, at05


#: F288: ``OPENSTROKE_SAVE_EPOCHS=0`` turns the per-epoch artifacts off (on by default for ``select_by=object`` runs).
SAVE_EPOCHS_ENV = "OPENSTROKE_SAVE_EPOCHS"


def save_epochs_on(c) -> bool:
    """F288: keep the validated epochs of the second half of the run (deploy weights + compact val scores) so the epoch and the threshold can be chosen by the
    product metric (objects after the HVAC post-processing, ``tools/select_by_product.py``) instead of the training fitness: E166's
    fitness picked the stroke-optimal threshold 0.95 while the post-processed polygon F2 peaks near 0.7."""
    env = os.environ.get(SAVE_EPOCHS_ENV)
    if env is not None:
        return env != "0"
    return str(getattr(c, "select_by", "stroke")) == "object"


def _train_metrics(bst: dict | None, *, at05: dict | None = None, fitness: float | None = None,
                   threshold: float | None = None, tta: int | None = None, best_epoch: int | None = None,
                   epochs_trained: int | None = None, fold: int | None = None,
                   multiclass: dict | None = None, objects: dict | None = None) -> dict:
    """Compact JSON-safe validation accuracy summary stored inside .pt checkpoints (like YOLO's train_metrics)."""
    m: dict = {}
    if isinstance(bst, dict):
        p, r = float(bst.get("precision", 0.0)), float(bst.get("recall", 0.0))
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        m.update(P=round(p, 4), R=round(r, 4), F1=round(f1, 4), F2=round(float(bst.get("f2", 0.0)), 4))
        if isinstance(bst.get("cohorts"), dict) and bst["cohorts"]:
            m["cohorts"] = {
                g: {k: round(float(v[src]), 4) for k, src in (("P", "precision"), ("R", "recall"), ("F2", "f2")) if src in v}
                for g, v in bst["cohorts"].items() if isinstance(v, dict)
            }
    if isinstance(at05, dict) and "f2" in at05:
        m["F2@0.5"] = round(float(at05["f2"]), 4)
    if fitness is not None and float(fitness) >= 0:
        m["fitness"] = round(float(fitness), 4)
    if threshold is not None:
        m["threshold"] = round(float(threshold), 4)
    if tta is not None:
        m["tta"] = int(tta)
    if best_epoch is not None and int(best_epoch) >= 0:
        m["best_epoch"] = int(best_epoch) + 1
    if epochs_trained:
        m["epochs_trained"] = int(epochs_trained)
    if fold is not None:
        m["fold"] = int(fold)
    if isinstance(multiclass, dict):
        mc: dict = {}
        if "macro_fg_f2" in multiclass:
            mc["macro_fg_f2"] = round(float(multiclass["macro_fg_f2"]), 4)
        if isinstance(multiclass.get("per_class"), dict):
            mc["per_class"] = {
                c: {k: round(float(v[src]), 4) for k, src in (("P", "precision"), ("R", "recall"), ("F2", "f2")) if src in v}
                for c, v in multiclass["per_class"].items() if isinstance(v, dict)
            }
        if mc:
            m["multiclass"] = mc
    if isinstance(objects, dict):
        objs = {}
        for suite in ("strokes", "mx", "6cls", "cls", "poly50", "poly75", "lines", "pieces"):
            grps = (objects.get(suite) or {}).get("groups")
            if isinstance(grps, dict) and grps:
                objs[suite] = {
                    g: {k: round(float(v[src]), 4) for k, src in (("P", "precision"), ("R", "recall"), ("F2", "f2")) if src in v}
                    for g, v in grps.items() if isinstance(v, dict)
                }
        if objs:
            m["objects"] = objs
    return m


def save_epoch_artifacts(out: Path, epoch: int, model, val_pages, scores, gdec, bst: dict, fitness: float, c, log=print,
                         writer: AsyncWriter | None = None) -> None:
    """``<fold>/epochs/ep<NN>_deploy.pt`` (float16 deploy checkpoint, ~34 MB) and ``<fold>/epochs/val_ep<NN>.npz`` (TTA x1 stroke
    probabilities as float16 + the group decode the post-processing reads; the page index is in ``val_scores.npz``).
    With ``writer`` the weights and arrays are snapshotted now and written in the background (same files)."""
    from .async_save import cpu_snapshot

    ck = cpu_snapshot({"model": model.state_dict(), "config": model.config, "epoch": epoch, "threshold": bst["threshold"],
                       "val_f2": bst["f2"], "fitness": fitness, "feature_names": FEATURE_NAMES, "args": vars(c),
                       "date": datetime.now().isoformat(timespec="seconds"),
                       "train_metrics": _train_metrics(bst, fitness=fitness, threshold=bst["threshold"], tta=1,
                                                       best_epoch=epoch, epochs_trained=epoch + 1)})
    arrs = {}
    for i, (p, s) in enumerate(zip(val_pages, scores)):
        arrs[p.stem] = np.asarray(s, np.float16)
        arrs[f"{p.stem}__index"] = p.index.astype(np.int32)
        if gdec is not None:
            inst, cids, cprobs = gdec[i]
            arrs[f"{p.stem}__ginst"] = np.array(inst, np.int32)
            arrs[f"{p.stem}__gcids"] = np.array(cids, np.int32)
            arrs[f"{p.stem}__gcprobs"] = np.asarray(cprobs, np.float16)
    meta = json.dumps({"epoch": epoch + 1, "threshold": float(bst["threshold"]), "val_f2": float(bst["f2"]), "fitness": float(fitness)})
    if writer is None:
        _write_epoch_artifacts(out, epoch, ck, arrs, meta, log)
    else:
        writer.submit(_write_epoch_artifacts, out, epoch, ck, arrs, meta, log)


def _write_epoch_artifacts(out: Path, epoch: int, ck: dict, arrs: dict, meta: str, log=print) -> None:
    import torch

    from ..strip import strip

    d = Path(out) / "epochs"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"ep{epoch + 1:02d}"
    tmp = d / f"{tag}.tmp.pt"
    try:
        torch.save(ck, tmp)
        strip(tmp, d / f"{tag}_deploy.pt", half=True)
    finally:
        tmp.unlink(missing_ok=True)
    np.savez_compressed(d / f"val_{tag}.npz", **arrs, __meta=np.array(meta))
    log(f"epochs/{tag}: deploy weights + val scores saved")


def compute_object_fitness(bst: dict, rec: dict) -> float:
    """F245 / F249: Precision- & object-aware composite fitness for ``select_by=object`` (fixes E150/E151 early-epoch freeze).

    Formula: ``0.25 * Stroke_F1 + 0.15 * Stroke_F2 + 0.25 * PureObj_mx + 0.35 * PureObj_6cls``
    (gracefully falls back when ``mx`` or ``6cls`` is absent for older architectures).
    """
    p = float(bst.get("precision", 0.0))
    r = float(bst.get("recall", 0.0))
    f2 = float(bst.get("f2", 0.0))
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else f2

    mx = None
    if "obj_mx_GT" in rec and "obj_mx_Viewer" in rec:
        mx = 0.5 * (float(rec["obj_mx_GT"]) + float(rec["obj_mx_Viewer"]))
    elif "obj_mx_all" in rec:
        mx = float(rec["obj_mx_all"])

    c6 = None
    if "obj_cls_GT" in rec and "obj_cls_Viewer" in rec:
        c6 = 0.5 * (float(rec["obj_cls_GT"]) + float(rec["obj_cls_Viewer"]))
    elif "obj_cls_all" in rec:
        c6 = float(rec["obj_cls_all"])
    elif "obj_6cls_GT" in rec and "obj_6cls_Viewer" in rec:
        c6 = 0.5 * (float(rec["obj_6cls_GT"]) + float(rec["obj_6cls_Viewer"]))
    elif "obj_6cls_all" in rec:
        c6 = float(rec["obj_6cls_all"])

    p50 = None
    if "obj_poly50_GT" in rec and "obj_poly50_Viewer" in rec:
        p50 = 0.5 * (float(rec["obj_poly50_GT"]) + float(rec["obj_poly50_Viewer"]))
    elif "obj_poly50_all" in rec:
        p50 = float(rec["obj_poly50_all"])
    p75 = None
    if "obj_poly75_GT" in rec and "obj_poly75_Viewer" in rec:
        p75 = 0.5 * (float(rec["obj_poly75_GT"]) + float(rec["obj_poly75_Viewer"]))
    elif "obj_poly75_all" in rec:
        p75 = float(rec["obj_poly75_all"])
    if p50 is not None and p75 is not None:
        return 0.15 * f1 + 0.10 * f2 + 0.35 * p50 + 0.40 * p75

    if mx is not None and c6 is not None:
        return 0.25 * f1 + 0.15 * f2 + 0.25 * mx + 0.35 * c6
    if mx is not None:
        return 0.35 * f1 + 0.25 * f2 + 0.40 * mx
    if c6 is not None:
        return 0.35 * f1 + 0.25 * f2 + 0.40 * c6
    return 0.55 * f1 + 0.45 * f2


def cohort_groups(pages) -> dict[str, str] | None:
    """{stem: cohort} when the val pages are not all HVAC (fire1 / thin1, F213), else None (the GT / Viewer groups of HVAC logs)."""
    if all(p.mode == "hvac" for p in pages):
        return None
    return {p.stem: page_cohort(p.mode, p.stem) for p in pages}


def cohort_select(scores, pages, select) -> tuple[dict, dict]:
    """F213: length-micro stroke F2 per cohort (data.page_cohort) on one threshold grid; the threshold maximises the mean F2 of the
    ``select`` cohorts present (each cohort weighs the same, however many pages or strokes it has). -> (best, at 0.5), each with
    precision / recall / f2 = the means over the selected cohorts and ``cohorts`` = {cohort: its row, pages, strokes, true length}."""
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(pages):
        groups.setdefault(page_cohort(p.mode, p.stem), []).append(i)
    curves = {g: sweep([scores[i] for i in idx], [pages[i].label for i in idx], [pages[i].length for i in idx])["curve"]
              for g, idx in groups.items()}
    sel = [g for g in select if g in curves] or sorted(curves)
    n = len(next(iter(curves.values())))

    def row(j):
        mean = {k: float(np.mean([curves[g][j][k] for g in sel])) for k in ("precision", "recall", "f2")}
        return {"threshold": curves[sel[0]][j]["threshold"], **mean, "selected": sel,
                "cohorts": {g: {**curves[g][j], "pages": len(groups[g]), "shapes": sum(len(pages[i]) for i in groups[g]),
                                "true_length": float(sum(pages[i].length[pages[i].label > 0].sum() for i in groups[g]))}
                            for g in sorted(curves)}}

    j = max(range(n), key=lambda j: np.mean([curves[g][j]["f2"] for g in sel]))
    j05 = next(k for k in range(n) if abs(curves[sel[0]][k]["threshold"] - 0.5) < 1e-9)
    return row(j), row(j05)


def _plan_region_masks(val_pages: list[Page], data_dir: Path | None) -> dict[str, np.ndarray]:
    """Load per-token inside-plan_regions boolean masks from ``<data>/gt/<stem>.json`` (cached per fold)."""
    if data_dir is None:
        return {}
    gt_dir = Path(data_dir) / "gt"
    if not gt_dir.is_dir():
        return {}
    out: dict[str, np.ndarray] = {}
    for p in val_pages:
        gp = gt_dir / f"{p.stem}.json"
        if not gp.is_file():
            continue
        try:
            gj = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            continue
        prs = gj.get("plan_regions") or []
        if not prs:
            continue
        xy = np.asarray(p.xy, dtype=np.float64)
        m = np.zeros(len(p), dtype=bool)
        for pr in prs:
            arr = np.asarray(pr, dtype=np.float64)
            if arr.ndim == 1 and len(arr) == 4:
                x0, y0, x1, y1 = arr
            elif arr.ndim == 2 and len(arr) >= 2:
                x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
                x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
            else:
                continue
            m |= (xy[:, 0] >= x0 - 10.0) & (xy[:, 0] <= x1 + 10.0) & (xy[:, 1] >= y0 - 10.0) & (xy[:, 1] <= y1 + 10.0)
        if m.any():
            out[p.stem] = m
    return out


def _print_report_cohorts(
    val_pages: list[Page],
    vscores: list[np.ndarray],
    thr: float,
    protocol: dict,
    pr_masks: dict[str, np.ndarray],
    rec: dict,
) -> None:
    """F270: Print per-cohort Val diagnostics (e.g. val_lan_tc0, val_lan_tc2, val_sql_full, val_sql_pr,
    val_neg_schem, val_all_pr) every epoch without altering the frozen primary metric."""
    cohorts = protocol.get("report_cohorts") or {}
    if not cohorts:
        return
    by_stem = {p.stem: i for i, p in enumerate(val_pages)}
    for cname, stems in cohorts.items():
        idxs = [by_stem[s] for s in stems if s in by_stem]
        if not idxs:
            continue
        t_len = float(sum(val_pages[i].length[val_pages[i].label > 0].sum() for i in idxs))
        n_sh = sum(len(val_pages[i]) for i in idxs)
        if t_len <= 0.0:
            fp_t = float(sum(val_pages[i].length[vscores[i] >= thr].sum() for i in idxs))
            fp_05 = float(sum(val_pages[i].length[vscores[i] >= 0.5].sum() for i in idxs))
            print(f"{cname:>12}  {len(idxs):>10}  {n_sh:>10,}  FP@{thr:.2f}={fp_t:,.0f}pt  FP@0.50={fp_05:,.0f}pt", flush=True)
            rec[f"FP:{cname}"] = round(fp_t, 1)
            continue
        tp = fp = fn = tp5 = fp5 = fn5 = 0.0
        for i in idxs:
            p = val_pages[i]
            a, b, c = length_counts(vscores[i] >= thr, p.label, p.length)
            tp += a; fp += b; fn += c
            a5, b5, c5 = length_counts(vscores[i] >= 0.5, p.label, p.length)
            tp5 += a5; fp5 += b5; fn5 += c5
        r_t = prf(tp, fp, fn)
        r_5 = prf(tp5, fp5, fn5)
        print(val_row(cname[:12], len(idxs), n_sh, t_len, r_t["precision"], r_t["recall"], r_t["f2"], r_5["f2"], thr), flush=True)
        rec[f"F2:{cname}"] = round(float(r_t["f2"]), 4)
        # If this cohort has plan_regions masks (e.g. sqlite_gt), also print inside-plan_regions score!
        if any(val_pages[i].stem in pr_masks for i in idxs):
            tp_p = fp_p = fn_p = tp5_p = fp5_p = fn5_p = 0.0
            t_len_p = 0.0
            for i in idxs:
                p = val_pages[i]
                pm = pr_masks.get(p.stem)
                sc_i = vscores[i][pm] if pm is not None else vscores[i]
                lb_i = p.label[pm] if pm is not None else p.label
                ln_i = p.length[pm] if pm is not None else p.length
                t_len_p += float(ln_i[lb_i > 0].sum())
                a, b, c = length_counts(sc_i >= thr, lb_i, ln_i)
                tp_p += a; fp_p += b; fn_p += c
                a5, b5, c5 = length_counts(sc_i >= 0.5, lb_i, ln_i)
                tp5_p += a5; fp5_p += b5; fn5_p += c5
            rp = prf(tp_p, fp_p, fn_p)
            rp5 = prf(tp5_p, fp5_p, fn5_p)
            print(val_row(f"{cname[:9]}_pr", len(idxs), n_sh, t_len_p, rp["precision"], rp["recall"], rp["f2"], rp5["f2"], thr), flush=True)
            rec[f"F2:{cname}_pr"] = round(float(rp["f2"]), 4)

    # Also print overall all-Val score with sqlite_gt masked to plan_regions (matches AI_Takeoff official evaluator)
    if pr_masks:
        tp_a = fp_a = fn_a = tp5_a = fp5_a = fn5_a = 0.0
        t_len_a = 0.0
        for p, sc in zip(val_pages, vscores):
            pm = pr_masks.get(p.stem)
            sc_i = sc[pm] if pm is not None else sc
            lb_i = p.label[pm] if pm is not None else p.label
            ln_i = p.length[pm] if pm is not None else p.length
            t_len_a += float(ln_i[lb_i > 0].sum())
            a, b, c = length_counts(sc_i >= thr, lb_i, ln_i)
            tp_a += a; fp_a += b; fn_a += c
            a5, b5, c5 = length_counts(sc_i >= 0.5, lb_i, ln_i)
            tp5_a += a5; fp5_a += b5; fn5_a += c5
        ra = prf(tp_a, fp_a, fn_a)
        ra5 = prf(tp5_a, fp5_a, fn5_a)
        print(val_row("all_pr", len(val_pages), sum(len(p) for p in val_pages), t_len_a,
                      ra["precision"], ra["recall"], ra["f2"], ra5["f2"], thr), flush=True)
        rec["F2:all_pr"] = round(float(ra["f2"]), 4)

        # OpenStroke49 read-only diagnostic: clean-pipe F2 inside plan_regions excluding deterministic non-pipe
        # vectorized SHX text glyphs & small arrowheads on auto-curated `lan_*` Val pages (frozen `all` untouched).
        from ..features import FEATURE_NAMES as _FN

        _fi = {nm: idx for idx, nm in enumerate(_FN)}
        i_ll, i_ld, i_ln, i_tfs = _fi["log_len"], _fi["log_bbox_diag"], _fi["log_nseg"], _fi["type_fs"]
        tp_c = fp_c = fn_c = tp5_c = fp5_c = fn5_c = t_len_c = 0.0
        has_lan_clean = False
        for p, sc in zip(val_pages, vscores):
            pm = pr_masks.get(p.stem)
            keep_c = pm.copy() if pm is not None else np.ones(len(p), dtype=bool)
            if str(p.stem).startswith("lan_") and len(p.x):
                diag_c = np.expm1(np.clip(p.x[:, i_ld].astype(np.float64), 0.0, 12.0))
                nseg_c = np.expm1(np.clip(p.x[:, i_ln].astype(np.float64), 0.0, 10.0))
                len_c = np.expm1(np.clip(p.x[:, i_ll].astype(np.float64), 0.0, 12.0))
                y_pos = p.label > 0
                is_glyph = y_pos & (diag_c <= 10.0) & (nseg_c >= 2.5) & ((diag_c / np.maximum(len_c, 1e-6)) < 0.65)
                is_arrow = y_pos & (p.x[:, i_tfs] > 0.5) & (nseg_c <= 4.5) & (diag_c <= 15.0)
                bad_c = is_glyph | is_arrow
                if bad_c.any():
                    has_lan_clean = True
                    keep_c &= ~bad_c
            sc_i, lb_i, ln_i = sc[keep_c], p.label[keep_c], p.length[keep_c]
            t_len_c += float(ln_i[lb_i > 0].sum())
            a, b, c = length_counts(sc_i >= thr, lb_i, ln_i)
            tp_c += a; fp_c += b; fn_c += c
            a5, b5, c5 = length_counts(sc_i >= 0.5, lb_i, ln_i)
            tp5_c += a5; fp5_c += b5; fn5_c += c5
        if has_lan_clean:
            rc = prf(tp_c, fp_c, fn_c)
            rc5 = prf(tp5_c, fp5_c, fn5_c)
            print(val_row("all_clean_pr", len(val_pages), sum(len(p) for p in val_pages), t_len_c,
                          rc["precision"], rc["recall"], rc["f2"], rc5["f2"], thr), flush=True)
            rec["F2:all_clean_pr"] = round(float(rc["f2"]), 4)


def stroke_class_weights(pages, n_classes: int, pos_weight: float = 2.0) -> list[float]:
    """Dynamic length-balanced foreground class weights for K-class stroke CE (0=other -> 1.0, 1..K-1 balanced
    by inverse sqrt of true length share, scaled around 2.0*pos_weight and clamped to [max(pos_weight, 1.5),
    max(pos_weight*3.5, 6.0)] so rare backbone classes like FIRE main never drown under branch/background strokes)."""
    k = max(int(n_classes), 2)
    tot = np.zeros(k, dtype=np.float64)
    for p in pages:
        y = np.clip(p.label.astype(np.int64), 0, k - 1)
        tot += np.bincount(y, weights=np.maximum(p.length.astype(np.float64), 0.0), minlength=k)[:k]
    w = np.ones(k, dtype=np.float64)
    fg = tot[1:]
    seen = fg > 0
    if seen.any():
        inv = np.where(seen, 1.0 / np.sqrt(np.maximum(fg, 1.0)), 0.0)
        inv[seen] = inv[seen] / inv[seen].mean()
        base = max(float(pos_weight) * 2.0, 3.0)
        lo, hi = max(float(pos_weight), 1.5), max(float(pos_weight) * 3.5, 6.0)
        w[1:] = np.where(seen, np.clip(inv * base, lo, hi), base)
    else:
        w[1:] = max(float(pos_weight) * 2.0, 3.0)
    return w.astype(np.float32).tolist()


def binary_pos_weight(pages, base_pos_weight: float = 2.0) -> tuple[float, float, float]:
    """Auto-calibrate binary BCE ``(pos_weight, label_smoothing, true_len_share)`` for sparse binary datasets.

    Dense datasets (e.g. HVAC, true length >= 5%) stay bit-exact at ``(base_pos_weight, 0.0)``.
    Ultra-sparse 1D-pipe binary datasets (e.g. PLUMBING, true length ~1.5-3%) scale ``pos_weight`` by
    ``0.65 * sqrt((1 - pi) / pi)`` clamped to ``[base_pos_weight, 6.0]`` with mild ``label_smoothing=0.015``
    (matching multi-class FIRE F253 to prevent threshold drift to 0.05 and recall collapse on 98%-background windows)."""
    pos_l = sum(float(p.length[p.label > 0].sum()) for p in pages)
    tot_l = sum(float(p.length.sum()) for p in pages)
    pi = pos_l / max(tot_l, 1e-9)
    if pi <= 0.0 or pi >= 0.05:
        return float(base_pos_weight), 0.0, float(pi)
    eff_pw = float(np.clip(0.65 * math.sqrt((1.0 - pi) / max(pi, 1e-6)), float(base_pos_weight), 6.0))
    # OpenStroke49: balanced 0.008 smoothing avoids both the 0.015 background floor (E158 thr=0.05)
    # and the rapid logit overconfidence/overfit seen at 0.003 (E159 train3=0.932 at Ep 8).
    return round(eff_pw, 2), 0.008, float(pi)


def object_class_weights(pages) -> list[float]:
    """E62: class weights of the object loss, the inverse square root of each class's true length in the train pages (0 for class 0)."""

    from ..objects import N_CLASSES

    tot = np.zeros(N_CLASSES)
    for p in pages:
        if p.ocls is not None:
            tot += np.bincount(p.ocls, weights=p.length, minlength=N_CLASSES)[:N_CLASSES]
    w = np.where(tot > 0, 1.0 / np.sqrt(np.maximum(tot, 1.0)), 0.0)
    w[0] = 0.0
    seen = w > 0
    if seen.any():
        w[seen] = w[seen] / w[seen].mean()
    return w.astype(np.float32).tolist()


def object_loss(out, b, class_weight, alpha: float = 0.5):
    """E62: cross-entropy of the object class and smooth L1 of the centre offset, on shapes that draw an object; weighted by (length + 1) ** alpha."""

    import torch
    import torch.nn.functional as F

    from ..objects import N_CLASSES

    m = (b["ocls"] > 0) & b["mask0"]
    if not bool(m.any()):
        return out.float().sum() * 0.0
    w = (b["length"][m].float().clamp(min=0) + 1.0) ** alpha
    o = out.float()[m]
    ce = F.cross_entropy(o[:, :N_CLASSES], b["ocls"][m], weight=class_weight, reduction="none")
    reg = F.smooth_l1_loss(o[:, N_CLASSES:], b["ooff"][m].float(), reduction="none").sum(-1)
    return ((ce + reg) * w).sum() / w.sum().clamp(min=1e-6)


def predict_objects(model, page, window_size: int, device, batch: int = 4, amp_dtype=None):
    """E62: per shape of ``page``, object class probabilities (n, classes) and offset to the object centre (n, 2) in pt; one view, windows averaged."""

    import torch

    from ..objects import N_CLASSES, OFFSET_SCALE

    n = len(page)
    prob = np.zeros((n, N_CLASSES), np.float64)
    off = np.zeros((n, 2), np.float64)
    count = np.zeros(n, np.float64)
    starts = eval_windows(page, window_size)
    model.eval()
    with torch.inference_mode():
        for a in range(0, len(starts), batch):
            ws = [window(page, s, window_size) for s in starts[a:a + batch]]
            b = build_batch(ws, device) if device.type == "cuda" else to_device(collate(ws), device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                enabled=device.type == "cuda" and amp_dtype is not None):
                model(b)
            o = model.last_obj.float()
            pr = torch.softmax(o[..., :N_CLASSES], -1).cpu().numpy()
            of = (o[..., N_CLASSES:] * OFFSET_SCALE).cpu().numpy()
            pos = b["pos"].cpu().numpy()
            k = pos >= 0
            np.add.at(prob, pos[k], pr[k])
            np.add.at(off, pos[k], of[k])
            np.add.at(count, pos[k], 1.0)
    c = np.maximum(count, 1.0)[:, None]
    return prob / c, off / c


def layer_loss(logits, b):
    """BCE of the layer head: one target per (window, layer) = whether that layer is a pipe layer of its page
    (``data.layer_targets``), weighted by sqrt of the layer's length in the window."""

    import torch

    B, n_l = logits.shape
    m = b["mask0"] > 0
    key = (b["layer"] + torch.arange(B, device=logits.device)[:, None] * n_l)[m]
    z = lambda: torch.zeros(B * n_l, device=logits.device, dtype=torch.float32)  # noqa: E731
    cnt = z().index_add_(0, key, torch.ones_like(key, dtype=torch.float32))
    y = z().index_add_(0, key, b["ylayer"][m].float()) / cnt.clamp(min=1)
    w = z().index_add_(0, key, b["length"][m].float()).sqrt()
    ok = cnt > 0
    w = w[ok] / w[ok].mean().clamp(min=1e-6)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits.reshape(-1)[ok].float(), y[ok], weight=w, pos_weight=torch.tensor(3.0, device=logits.device))


class Trainer:
    ranks = None       # engine.multi_gpu.Ranks while a fold trains on several GPUs
    poly_pool = None   # engine.poly_pool.PolyPool, started by the first validation that needs it

    def __init__(self, cfg, log, say, pdf_by_stem=None):
        self.cfg, self.log, self.say = cfg, log, say
        self.pdf_by_stem = pdf_by_stem
        self._steps_req = getattr(cfg, "steps", "auto")   # "auto" or an int; resolved per fold from its train pages

    def _device(self):
        from .. import gpu

        c = self.cfg
        # any GPU (openstroke.gpu): a build without kernels for it -> CPU; bf16 where native (sm_80+), fp16 + GradScaler
        # on Volta / Turing (T4, RTX 20xx), fp32 below; TF32 only where it exists; cuDNN autotuning on for training
        dev = gpu.resolve_device(c.device)
        if dev.type == "cuda":
            gpu.configure(dev, train=True)
        else:
            from ..infer import _configure_cpu_runtime

            _configure_cpu_runtime()
        amp_dtype = gpu.amp_dtype(dev, train=True)
        return dev, amp_dtype, dev.type == "cuda" and c.amp and amp_dtype is not None

    def build_model(self, train_pages, init=None):
        import torch

        from ..models import build, from_config, load_weights

        c = self.cfg
        if init is not None:
            ck = torch.load(init, map_location="cpu", weights_only=False)
            # Prefer smooth EMA weights when warm-starting from a training last.pt checkpoint (F308)
            if isinstance(ck.get("ema"), dict) and isinstance(ck["ema"].get("module"), dict):
                ck["model"] = ck["ema"]["module"]
            cfg = dict(ck["config"])
            # heads asked for on the command line but absent from the checkpoint start fresh (E26: pretrained -> two heads)
            extra = {k: True for k in ("layer_head", "layer_head_names", "image_branch", "img_lum", "obj_head", "edge_head", "group_head", "facing_edges")
                     if getattr(c, k, False) and not cfg.get(k)}
            if getattr(c, "edge_pairs", False) and not cfg.get("edge_pairs"):   # OpenStroke31: same network, another link loss
                extra["edge_pairs"] = True
            if getattr(c, "piece_head", False) and not cfg.get("piece_head"):   # OpenStroke34: new piece head on a trained model
                extra["piece_head"] = True
            if getattr(c, "region_head", False) and not cfg.get("region_head"):
                extra.update(piece_head=True, region_head=True)
            if getattr(c, "stroke_context", False) and not cfg.get("stroke_context"):
                extra["stroke_context"] = True
            if getattr(c, "img_cad", False) and not cfg.get("img_cad") and not getattr(c, "img_cad_v2", False):
                extra["img_cad"] = True
            if getattr(c, "img_cad_v2", False) and not cfg.get("img_cad_v2"):
                extra["img_cad_v2"] = True
                extra["img_cad"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("img.cad_stem.")}
            if getattr(c, "graph_topo", False) and not cfg.get("graph_topo") and not any(getattr(c, k, False) for k in ("graph_topo_v2", "graph_topo_v3", "graph_topo_fire", "graph_topo_uni")):
                extra["graph_topo"] = True
            if getattr(c, "graph_topo_v2", False) and not cfg.get("graph_topo_v2") and not any(getattr(c, k, False) for k in ("graph_topo_v3", "graph_topo_fire", "graph_topo_uni")):
                extra["graph_topo_v2"] = True
                extra["graph_topo"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("topo_mlp.")}
            if getattr(c, "graph_topo_v3", False) and not cfg.get("graph_topo_v3") and not any(getattr(c, k, False) for k in ("graph_topo_fire", "graph_topo_uni")):
                extra["graph_topo_v3"] = True
                extra["graph_topo_v2"] = False
                extra["graph_topo"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("topo_mlp.")}
            if getattr(c, "graph_topo_fire", False) and not cfg.get("graph_topo_fire") and not getattr(c, "graph_topo_uni", False):
                extra["graph_topo_fire"] = True
                extra["graph_topo_v3"] = False
                extra["graph_topo_v2"] = False
                extra["graph_topo"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("topo_mlp.")}
            if getattr(c, "graph_topo_uni", False) and not cfg.get("graph_topo_uni"):
                extra["graph_topo_uni"] = True
                extra["graph_topo_fire"] = False
                extra["graph_topo_v3"] = False
                extra["graph_topo_v2"] = False
                extra["graph_topo"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("topo_mlp.")}
            if getattr(c, "edge_style", False) and not cfg.get("edge_style"):
                extra["edge_style"] = True
            for ok48 in ("path_conv", "ep_img", "edge_geo_v2", "edge_evol", "style_global", "topo_diffuse",
                         "poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate",
                         "exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete",
                         "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57",
                         "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60",
                         "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69", "corridor_v66", "drop_cad_packing", "dedup_coincident", "facing_links"):
                if getattr(c, ok48, False) and not cfg.get(ok48):
                    extra[ok48] = True
            if any(getattr(c, k51, False) for k51 in ("exact_ep_v51", "l1_ep_gat", "l1_belief_v51", "contact_v52", "contact_links", "aff_bg_pairs", "draw_order", "obj_complete", "grad_belief_v57", "img_hi_v57", "closed_contact_v57", "tpl_ctx_v57", "bal_grad_v58", "split_chan_v58", "tpl_belief_v58", "poly_v59", "poly_v60", "line_refiner_v58", "hier_line_loss", "line_v59", "line_v60", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68", "poly_v69")):
                for k49 in ("poly_tee_v49", "img_hi_v49", "style_v49", "cc_v49", "page_gate"):
                    if cfg.get(k49) and not getattr(c, k49, False):
                        extra[k49] = False
            if getattr(c, "page_gate_drop_p", None) is not None and float(getattr(c, "page_gate_drop_p")) != float(cfg.get("page_gate_drop_p", 0.0)):
                extra["page_gate_drop_p"] = float(getattr(c, "page_gate_drop_p"))
            if getattr(c, "style_drop_p", None) is not None and float(getattr(c, "style_drop_p")) != float(cfg.get("style_drop_p", 0.30)):
                extra["style_drop_p"] = float(getattr(c, "style_drop_p"))
            if getattr(c, "belief_mask_p", None) is not None and float(getattr(c, "belief_mask_p")) != float(cfg.get("belief_mask_p", 0.50)):
                extra["belief_mask_p"] = float(getattr(c, "belief_mask_p"))
            if getattr(c, "tpl_drop_p", None) is not None and float(getattr(c, "tpl_drop_p")) != float(cfg.get("tpl_drop_p", 0.25)):
                extra["tpl_drop_p"] = float(getattr(c, "tpl_drop_p"))
            for hk in ("edge_head", "edge_pairs", "group_head", "obj_head", "piece_head", "region_head", "obj_complete", "obj_v61", "obj_v62", "obj_v63", "obj_v64", "obj_v65", "obj_v66", "obj_v67", "poly_v68"):
                if cfg.get(hk) and not getattr(c, hk, False):
                    extra[hk] = False
            if getattr(c, "obj_v67", False):
                extra["arch"] = "openstroke67-poly"
                if "facing_links" in cfg and bool(getattr(c, "facing_links", True)) != bool(cfg.get("facing_links")):
                    extra["facing_links"] = bool(getattr(c, "facing_links", True))
                oc_req = max(int(getattr(c, "obj_classes", 0) or 0), 0)
                if oc_req != int(cfg.get("obj_classes", 0) or 0):
                    extra["obj_classes"] = oc_req
                    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("obj_refiner_v67.obj_cls_head_v67.")}
                ocn_req = getattr(c, "obj_class_names", None)
                if oc_req >= 2 and ocn_req and list(ocn_req) != list(cfg.get("obj_class_names") or []):
                    extra["obj_class_names"] = list(ocn_req)
                elif oc_req < 2 and cfg.get("obj_class_names"):
                    extra["obj_class_names"] = None
            if getattr(c, "poly_v68", False):
                extra["arch"] = "openstroke68-poly"
                extra["poly_v68"] = True
                if not cfg.get("obj_v67"):
                    extra["obj_v67"] = True
                oc_req = max(int(getattr(c, "obj_classes", 0) or 0), 0)
                if oc_req >= 2 and oc_req != int(cfg.get("obj_classes", 0) or 0):
                    extra["obj_classes"] = oc_req
                    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith(("obj_refiner_v67.obj_cls_head_v67.", "poly_head_v68."))}
                ocn_req = getattr(c, "obj_class_names", None)
                if oc_req >= 2 and ocn_req and list(ocn_req) != list(cfg.get("obj_class_names") or []):
                    extra["obj_class_names"] = list(ocn_req)
            if getattr(c, "poly_v69", False):
                extra["arch"] = "openstroke69-poly"
                extra["poly_v69"] = True
                extra["poly_geo_skip"] = True   # v0.69.5: outline-only evidence; zero-init when the source run has none
                extra["poly_v68"] = False
                extra["obj_v67"] = False
                if not cfg.get("obj_v66"):
                    extra["obj_v66"] = True
                if "facing_links" not in cfg or bool(getattr(c, "facing_links", True)) != bool(cfg.get("facing_links")):
                    extra["facing_links"] = bool(getattr(c, "facing_links", True))
                oc_req = max(int(getattr(c, "obj_classes", 0) or 0), 0)
                if oc_req >= 2 and oc_req != int(cfg.get("obj_classes", 0) or 0):
                    extra["obj_classes"] = oc_req
                ocn_req = getattr(c, "obj_class_names", None)
                src_names = list(cfg.get("obj_class_names") or [])
                if oc_req >= 2 and ocn_req and any(k.startswith("poly_head_v69.") for k in ck["model"]) and (
                        [str(x).strip().lower() for x in ocn_req] != [str(x).strip().lower() for x in src_names]):
                    if src_names:
                        from ..models.openstroke69_poly import transfer_poly_classes_v69

                        ck["model"], kept_n, new_n = transfer_poly_classes_v69(ck["model"], src_names, list(ocn_req), int(cfg.get("poly_dim", 128) or 128))
                        self.say(f"classes [v69] head kept from the source run; same name: {kept_n or 'none'}; new: {new_n or 'none'}")
                    else:
                        ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("poly_head_v69.")}
                if oc_req >= 2 and ocn_req and list(ocn_req) != list(cfg.get("obj_class_names") or []):
                    extra["obj_class_names"] = list(ocn_req)
                if any(k.startswith(("obj_refiner_v67.", "poly_head_v68.")) for k in ck["model"]):
                    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith(("obj_refiner_v67.", "poly_head_v68."))}
            sc_req = max(int(getattr(c, "stroke_classes", 1) or 1), 1)
            if sc_req != int(cfg.get("stroke_classes", 1) or 1):
                extra["stroke_classes"] = sc_req
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("head.3.")}
            cn_req = getattr(c, "class_names", None)
            if sc_req > 1 and cn_req and list(cn_req) != list(cfg.get("class_names") or []):
                extra["class_names"] = list(cn_req)
            elif sc_req == 1 and cfg.get("class_names"):
                extra["class_names"] = None
            if int(getattr(c, "img_max_px", 1536) or 1536) != int(cfg.get("img_max_px", 1536) or 1536):
                extra["img_max_px"] = int(c.img_max_px)
            if getattr(c, "continuation", False) and not cfg.get("continuation"):
                extra["continuation"] = True
            if int(getattr(c, "rel_attn", 0) or 0) > int(cfg.get("rel_attn", 0) or 0):   # OpenStroke30/44: zero-init extra graph attention blocks
                extra["rel_attn"] = int(c.rel_attn)
            if str(getattr(c, "pool_by", "layer")) != cfg.get("pool_by", "layer"):  # E31: re-group LayerPool (same weights)
                extra["pool_by"] = str(getattr(c, "pool_by", "layer"))
            if extra.get("image_branch"):
                extra["img_pretrained"] = bool(getattr(c, "img_pretrained", True))
                extra["img_ppt"] = float(getattr(c, "img_ppt", 1.0))  # E34: resolution of the new image branch
                extra["img_max_px"] = int(getattr(c, "img_max_px", 1536))
            new_bb = str(getattr(c, "img_backbone", "resnet18"))
            if new_bb != cfg.get("img_backbone", "resnet18"):  # E48: another image backbone; old image weights do not apply, the projections restart at 0
                extra["img_backbone"] = new_bb
                extra["img_weights"] = getattr(c, "img_weights", None)
                extra["img_pretrained"] = False
                ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("img.")}
            fd = sorted(getattr(c, "feature_drop", None) or [])
            if fd != sorted(cfg.get("feature_drop") or []):   # F185: the command's feature mask wins over the checkpoint's (it was ignored)
                extra["feature_drop"] = fd or None
                ck["model"] = {k: v for k, v in ck["model"].items() if k != "feat_keep"}   # the new mask, not the checkpoint's
            if getattr(c, "mode_input", False) and not cfg.get("mode_input"):  # E47: the page's system, known before inference; zero-init
                extra["mode_input"] = True
            if getattr(c, "img_fpn", False) and not cfg.get("img_fpn"):  # E37: new layer4 starts from ImageNet, not random
                extra["img_fpn"] = True
            if float(getattr(c, "img_aux", 0) or 0) > 0 and not cfg.get("img_aux"):
                extra["img_aux"] = True
            model = from_config({**cfg, **extra}, weights_follow=not (extra.get("image_branch") or extra.get("img_fpn") or extra.get("img_backbone")))
            load_weights(model, ck["model"], new_heads=bool(extra))
            self.log(f"init from {init}")
            return self._tag_layers(model)
        model = build(c.arch, N_FEATURES, dims=c.dims, enc_depths=c.enc_depths, dec_depths=c.dec_depths,
                      patch=c.patch, drop_path=c.drop_path, layer_pool=c.layer_pool, dim=c.dim, depth=c.depth, k=c.k,
                      mode_input=getattr(c, "mode_input", False), layer_names=getattr(c, "layer_names", False),
                      group_context=getattr(c, "group_context", False), relations=getattr(c, "relations", 0),
                      feature_drop=getattr(c, "feature_drop", None) or None,
                      pretrain=float(getattr(c, "pretrain", 0) or 0) > 0,
                      layer_head=bool(getattr(c, "layer_head", False)),
                      layer_head_names=bool(getattr(c, "layer_head_names", False)),
                      image_branch=bool(getattr(c, "image_branch", False)),
                      img_pretrained=bool(getattr(c, "img_pretrained", True)),
                      img_lum=bool(getattr(c, "img_lum", False)), pool_by=str(getattr(c, "pool_by", "layer")),
                      img_ppt=float(getattr(c, "img_ppt", 1.0)), img_max_px=int(getattr(c, "img_max_px", 1536)),
                      img_fpn=bool(getattr(c, "img_fpn", False)), img_aux=float(getattr(c, "img_aux", 0) or 0) > 0,
                      obj_head=bool(getattr(c, "obj_head", False)), rel_attn=int(getattr(c, "rel_attn", 0) or 0),
                      edge_head=bool(getattr(c, "edge_head", False)), edge_pairs=bool(getattr(c, "edge_pairs", False)),
                      piece_head=bool(getattr(c, "piece_head", False)), region_head=bool(getattr(c, "region_head", False)),
                      continuation=bool(getattr(c, "continuation", False)),
                      stroke_context=bool(getattr(c, "stroke_context", False)),
                      group_head=bool(getattr(c, "group_head", False)),
                      facing_edges=bool(getattr(c, "facing_edges", False)),
                      img_cad=bool(getattr(c, "img_cad", False)),
                      img_cad_v2=bool(getattr(c, "img_cad_v2", False)),
                      graph_topo=bool(getattr(c, "graph_topo", False)),
                      graph_topo_v2=bool(getattr(c, "graph_topo_v2", False)),
                      graph_topo_v3=bool(getattr(c, "graph_topo_v3", False)),
                      graph_topo_fire=bool(getattr(c, "graph_topo_fire", False)),
                      graph_topo_uni=bool(getattr(c, "graph_topo_uni", False)),
                      edge_style=bool(getattr(c, "edge_style", False)),
                      path_conv=bool(getattr(c, "path_conv", False)),
                      ep_img=bool(getattr(c, "ep_img", False)),
                      edge_geo_v2=bool(getattr(c, "edge_geo_v2", False)),
                      edge_evol=bool(getattr(c, "edge_evol", False)),
                      style_global=bool(getattr(c, "style_global", False)),
                      topo_diffuse=bool(getattr(c, "topo_diffuse", False)),
                      poly_tee_v49=bool(getattr(c, "poly_tee_v49", False)),
                      img_hi_v49=bool(getattr(c, "img_hi_v49", False)),
                      style_v49=bool(getattr(c, "style_v49", False)),
                      cc_v49=bool(getattr(c, "cc_v49", False)),
                      page_gate=bool(getattr(c, "page_gate", False)),
                      exact_ep_v51=bool(getattr(c, "exact_ep_v51", False)),
                      l1_ep_gat=bool(getattr(c, "l1_ep_gat", False)),
                      l1_belief_v51=bool(getattr(c, "l1_belief_v51", False)),
                      contact_v52=bool(getattr(c, "contact_v52", False)),
                      contact_links=bool(getattr(c, "contact_links", False)),
                      aff_bg_pairs=bool(getattr(c, "aff_bg_pairs", False)),
                      draw_order=bool(getattr(c, "draw_order", False)),
                      obj_complete=bool(getattr(c, "obj_complete", False)),
                      grad_belief_v57=bool(getattr(c, "grad_belief_v57", False)),
                      img_hi_v57=bool(getattr(c, "img_hi_v57", False)),
                      closed_contact_v57=bool(getattr(c, "closed_contact_v57", False)),
                      tpl_ctx_v57=bool(getattr(c, "tpl_ctx_v57", False)),
                      bal_grad_v58=bool(getattr(c, "bal_grad_v58", False)),
                      split_chan_v58=bool(getattr(c, "split_chan_v58", False)),
                      tpl_belief_v58=bool(getattr(c, "tpl_belief_v58", False)),
                      poly_v59=bool(getattr(c, "poly_v59", False)),
                      poly_v60=bool(getattr(c, "poly_v60", False)),
                      line_refiner_v58=bool(getattr(c, "line_refiner_v58", False)),
                      hier_line_loss=bool(getattr(c, "hier_line_loss", False)),
                      line_v59=bool(getattr(c, "line_v59", False)),
                      line_v60=bool(getattr(c, "line_v60", False)),
                      obj_v61=bool(getattr(c, "obj_v61", False)),
                      obj_v62=bool(getattr(c, "obj_v62", False)),
                      obj_v63=bool(getattr(c, "obj_v63", False)),
                      obj_v64=bool(getattr(c, "obj_v64", False)),
                      obj_v65=bool(getattr(c, "obj_v65", False)),
                      obj_v66=bool(getattr(c, "obj_v66", False)),
                      obj_v67=bool(getattr(c, "obj_v67", False)),
                      poly_v68=bool(getattr(c, "poly_v68", False)),
                      poly_v69=bool(getattr(c, "poly_v69", False)),
                      poly_geo_skip=bool(getattr(c, "poly_v69", False)),
                      corridor_v66=bool(getattr(c, "corridor_v66", False)),
                      drop_cad_packing=bool(getattr(c, "drop_cad_packing", False)),
                      dedup_coincident=bool(getattr(c, "dedup_coincident", False)),
                      facing_links=bool(getattr(c, "facing_links", False)),
                      obj_classes=max(int(getattr(c, "obj_classes", 0) or 0), 0),
                      obj_class_names=getattr(c, "obj_class_names", None),
                      page_gate_drop_p=float(getattr(c, "page_gate_drop_p", 0.0) if getattr(c, "page_gate_drop_p", None) is not None else 0.0),
                      tpl_drop_p=float(getattr(c, "tpl_drop_p", 0.25) if getattr(c, "tpl_drop_p", None) is not None else 0.25),
                      style_drop_p=float(getattr(c, "style_drop_p", 0.30) if getattr(c, "style_drop_p", None) is not None else 0.30),
                      belief_mask_p=float(getattr(c, "belief_mask_p", 0.50) if getattr(c, "belief_mask_p", None) is not None else 0.50),
                      stroke_classes=max(int(getattr(c, "stroke_classes", 1) or 1), 1),
                      class_names=getattr(c, "class_names", None),
                      # OpenStroke38: a fresh model may read the image with OpenOBB's backbone (img_weights = its weights)
                      img_backbone=str(getattr(c, "img_backbone", "resnet18") or "resnet18"),
                      img_weights=getattr(c, "img_weights", None))
        rng = np.random.default_rng(0)
        xs = np.concatenate([p.x[rng.choice(len(p), min(len(p), 100_000), replace=False)] for p in train_pages])
        model.set_normalization(xs.mean(axis=0), xs.std(axis=0))
        return self._tag_layers(model)

    def _tag_layers(self, model):
        """OpenStroke28: the checkpoint remembers that its pages were read without layers (inference does the same)."""
        if bool(getattr(self.cfg, "no_layers", False)):
            model.config = {**model.config, "no_layers": True}
        # F279: the checkpoint remembers how its pages were read (ribbon canonicalizer), inference reads them the same way
        model.config = {**model.config, "ribbon_canon": bool(getattr(self.cfg, "ribbon_canon", False))}
        return model

    def _plan_ranks(self) -> list[str]:
        """Devices to train on in parallel (engine.multi_gpu); [] = this process alone."""
        from . import multi_gpu

        c = self.cfg
        ids = multi_gpu.train_devices(c)
        if len(ids) < 2:
            return []
        if "," not in str(c.device) and len(set(multi_gpu.gpu_models())) != 1:
            self.say(f"the {len(ids)} GPUs are not the same model: training on cuda:{ids[0]} (device=0,1 uses them anyway)")
            return []
        why = multi_gpu.unsupported(c)
        if why:
            self.say(f"{why} trains on one GPU: using cuda:{ids[0]} of {ids}")
            return []
        world = multi_gpu.usable_world(c.batch, len(ids))
        if world < len(ids):
            self.say(f"batch={c.batch} splits evenly over {world} of {len(ids)} GPUs")
        return [f"cuda:{i}" for i in ids[:world]] if world > 1 else []

    def run_fold(self, fold, n_folds, train_pages, val_pages, out: Path, init=None):
        """One fold, on every GPU of ``device`` (rank 0 is this process)."""
        fold_args = (fold, n_folds, train_pages, val_pages, out, init)
        devices = self._plan_ranks()
        if not devices:
            return self._run_fold(*fold_args)
        from . import multi_gpu

        self.say(f"training on {len(devices)} GPUs ({', '.join(devices)}), one process each")
        group = multi_gpu.start(self, devices, fold_args, out)
        self.ranks, failed = group.ranks, True
        try:
            result = self._run_fold(*fold_args)
            failed = False
            return result
        finally:
            self.ranks = None
            group.close(failed)

    def _run_fold(self, fold, n_folds, train_pages, val_pages, out: Path, init=None):
        import torch

        from ..models import loss as loss_fn
        from . import multi_gpu

        c = self.cfg
        ranks = self.ranks   # None on one GPU; ranks above 0 train only: no validation, no files
        world, main = (ranks.world, ranks.main) if ranks else (1, True)
        out.mkdir(parents=True, exist_ok=True)
        device, amp_dtype, amp = self._device()
        torch.manual_seed(c.seed + fold)
        c.steps, steps_note = resolve_steps(self._steps_req, train_pages, c.window,
                                            effective_batch(c.batch, getattr(c, "grad_accum", "auto")))
        if steps_note:
            self.say(steps_note)
        # checkpoints are snapshotted to CPU then written by a background thread (same files; OPENSTROKE_ASYNC_SAVE=0 writes inline)
        writer = AsyncWriter(enabled=os.environ.get("OPENSTROKE_ASYNC_SAVE", "1") != "0") if main else multi_gpu.NullWriter()
        last = out / "last.pt"
        hard_pairs = getattr(c, "hard_pairs", False)
        recoverable = getattr(c, "region_recoverable", False)
        if hard_pairs and device.type != "cuda":
            raise ValueError("hard_pairs requires a CUDA runtime for teacher scoring and training")
        model = self.build_model(train_pages, init).to(device)
        if device.type == "cuda":
            from ..gpu import channels_last_ok, describe as gpu_describe
            from ..models.image_branch import enable_image_channels_last

            if channels_last_ok(device, amp_dtype if amp else None):   # NHWC pays with half precision on tensor cores only
                enable_image_channels_last(model)
            self.say("device  " + gpu_describe(device, amp_dtype if amp else None))
        else:
            self.say(f"WARNING: no GPU in use, training on the CPU ({torch.get_num_threads()} threads): MUCH SLOWER")
        if hard_pairs:
            from ..hard_pairs import LOSS_WEIGHT, MARGIN, MAX_RECALL_DROP, MIN_F2_GAIN, THRESHOLD, rank_loss

            self.say(f"Scoring the input checkpoint on {len(train_pages)} GT train pages for hard pairs (TTA x1)")
            pages_with_pairs = 0
            # Run before restoring last.pt, so a resume always uses the original teacher.
            for i, page in enumerate(train_pages, 1):
                scores = predict_page(model, page, c.window, device, c.val_batch, 1, amp_dtype).astype(np.float32)
                if not np.isfinite(scores).all():
                    raise ValueError(f"Non-finite input checkpoint scores on {page.stem}")
                page.pair_teacher = scores
                valid = page.length > 0
                missed = valid & (page.label > 0) & (scores < THRESHOLD)
                extra = valid & (page.label == 0) & (scores >= THRESHOLD)
                shared = np.intersect1d(page.style[missed], page.style[extra])
                pages_with_pairs += bool(len(shared))
                self.say(f"  [{i}/{len(train_pages)}] {page.stem}: {len(shared)} hard-pair styles")
            if not pages_with_pairs:
                raise ValueError("No same-style errors found on GT train")
            self.say(f"Hard pairs: {pages_with_pairs}/{len(train_pages)} pages eligible, "
                     f"rank weight {LOSS_WEIGHT:g}, margin {MARGIN:g}; fixed GT threshold {THRESHOLD:.2f}")

        continuation = getattr(model, "continuation", None)
        if continuation is not None:
            model.requires_grad_(False)
            continuation.requires_grad_(True)
        ema = ModelEMA(model, decay=c.ema, warmups=max(c.steps, 100))
        region_pilot = getattr(c, "model", None) == "openstroke35"
        stroke_context = getattr(getattr(model, "img", None), "stroke_context", None)
        os37_pilot = stroke_context is not None and getattr(model, "group_head", None) is None and not model.config.get("facing_edges", False)
        fixed_schedule = region_pilot or continuation is not None or os37_pilot or hard_pairs
        pgs = param_groups(model, c.weight_decay, slow_image=not region_pilot)
        if device.type == "cuda":
            try:
                opt = torch.optim.AdamW(pgs, lr=c.lr0, betas=(0.9, 0.999), fused=True)
            except (TypeError, RuntimeError):
                opt = torch.optim.AdamW(pgs, lr=c.lr0, betas=(0.9, 0.999))
        else:
            opt = torch.optim.AdamW(pgs, lr=c.lr0, betas=(0.9, 0.999))
        scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
        start_epoch, it, best, best_epoch = 0, 0, -1.0, -1
        if c.resume and last.exists():
            ck = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            if ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
            if fixed_schedule and "rng" in ck:
                torch.set_rng_state(ck["rng"].cpu())
                if device.type == "cuda" and ck.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
            start_epoch, it, best, best_epoch = ck["epoch"] + 1, ck["iter"], ck["best"], ck["best_epoch"]
            self.say(f"resume  fold {fold} from epoch {start_epoch + 1} (best F2 {best:.4f} at epoch {best_epoch + 1})")
        if ranks:
            ranks.sync_model(model)
            torch.manual_seed(c.seed + fold + 7919 * ranks.rank)   # same weights, different dropout per GPU
        trained_key = (False, -1.0)
        trained_epoch = None
        hard_baseline = None
        if hard_pairs and start_epoch:
            hard_baseline = json.loads((out / "before_finetune.json").read_text(encoding="utf-8"))["validation"]
            updated = out / "best_finetuned.pt"
            if updated.exists():
                trained = torch.load(updated, map_location="cpu", weights_only=False)
                if trained["epoch"] < start_epoch:
                    trained_key = (trained["recall_ok"], trained["fitness"])
                    trained_epoch = trained["epoch"] + 1
                del trained
        nparams = sum(p.numel() for p in model.parameters())
        names = ", ".join(sorted({p.stem.split("_gt")[0] for p in val_pages}))
        self.say(f"\nFold {fold + 1}/{n_folds}  val: {describe(val_pages)} [{names}]  |  train: {describe(train_pages)}")
        if val_pages:
            tl = sum(float(p.length[p.label > 0].sum()) for p in val_pages)
            pi = tl / max(sum(float(p.length.sum()) for p in val_pages), 1e-9)
            self.say(f"baseline val F2 if every shape is called true (no learning): {5 * pi / (4 * pi + 1):.3f} "
                     f"(true = {pi:.1%} of length)")
        from ..train import arch_name, describe_arch
        model.config["arch"] = arch_name(model.config)   # the research version (openstroke28 / 29 / 30 / 41) saved in the checkpoint
        ema.module.config["arch"] = model.config["arch"]
        if getattr(model, "poly_v69", False):
            from ..poly_brep import csr_to_polygons
            from ..poly_brep_v69 import labels_nest

            nest = labels_nest([csr_to_polygons(p.gt_poly68["gt_poly_xy"], p.gt_poly68["gt_poly_off"]) for p in train_pages
                                if getattr(p, "gt_poly68", None)])
            model.config["nested_objects"] = ema.module.config["nested_objects"] = nest
            if nest:
                self.say("objects [v69] training labels nest: an object inside another one is kept when the overlap head says so")
        if fold == 0 or start_epoch == 0:
            self.say(f"model   {describe_arch(model.config)} {nparams / 1e6:.2f}M params, " + json.dumps(model.config))
            if continuation is not None:
                trainable = sum(p.numel() for p in continuation.parameters())
                self.say(f"Frozen E114 backbone; {trainable:,} trainable continuation parameters, cosine schedule 50 epochs")
        aug = Augment(fliplr=c.fliplr, rot90=c.rot90, scale=c.scale, color=c.color, gray=c.gray, restyle=c.restyle,
                      restyle_mode=str(getattr(c, "restyle_mode", "free")),
                      name_drop=getattr(c, "name_drop", 0.0)
                      if getattr(c, "layer_names", False) or getattr(c, "layer_head_names", False) else 0.0,
                      drop_tokens=c.drop_tokens, paste=float(getattr(c, "paste", 0.0) or 0.0),
                      paste_mode=str(getattr(c, "paste_mode", "region") or "region"),
                      sparse_bg=float(getattr(c, "sparse_bg", 0.0) or 0.0),
                      neg_boxes=float(getattr(c, "neg_boxes", 0.0) or 0.0),
                      neg_parking=float(getattr(c, "neg_parking", 0.0) or 0.0),
                      neg_dims=float(getattr(c, "neg_dims", 0.0) or 0.0),
                      rot_free=float(getattr(c, "rot_free", 0.0) or 0.0),
                      ribbon_aug=float(getattr(c, "ribbon_aug", 0.0) or 0.0),
                      dash_aug=float(getattr(c, "dash_aug", 0.0) or 0.0),
                      explode_aug=float(getattr(c, "explode_aug", 0.0) or 0.0),
                      spatial_zoom=float(getattr(c, "spatial_zoom", 0.0) or 0.0),
                      dup_aug=float(getattr(c, "dup_aug", 0.0) or 0.0),
                      heavy_pen=float(getattr(c, "heavy_pen", 0.0) or 0.0),
                      pale_fg=float(getattr(c, "pale_fg", 0.0) or 0.0))
        gpu_batch = (use_gpu_batch(c, device) and getattr(model, "piece", None) is None and getattr(model, "poly_head_v68", None) is None and getattr(model, "poly_head_v69", None) is None
                     and aug.sparse_bg <= 0 and aug.neg_boxes <= 0 and aug.neg_parking <= 0 and aug.neg_dims <= 0 and aug.rot_free <= 0
                     and aug.ribbon_aug <= 0 and aug.dash_aug <= 0 and aug.explode_aug <= 0 and aug.spatial_zoom <= 0 and aug.dup_aug <= 0 and aug.heavy_pen <= 0 and aug.pale_fg <= 0)   # pieces / sparse_bg / neg_boxes / neg_dims / rot_free / dash_aug / explode_aug / spatial_zoom / dup_aug / pale_fg run in numpy (data.augment)
        co = float(getattr(c, "coincide", 0) or 0)
        clean_iso = bool(getattr(c, "viewer_clean_iso", False))
        for p in train_pages:  # E36 coincide + OpenStroke42 Viewer V1 isolated-object hygiene (train pages only; val untouched)
            w_p = coincident_weights(p, co) if co > 0 else None
            if clean_iso:
                wi = viewer_isolated_weights(p)
                w_p = wi if w_p is None else (w_p * wi)
            p.lw = w_p
        if co > 0:
            n0 = sum(float(p.length[p.lw == 0].sum()) for p in train_pages if p.lw is not None)
            n1 = sum(float(p.length[p.label > 0].sum()) for p in train_pages)
            self.say(f"coincide {co}: {n0 / max(n1, 1e-9):.1%} of the true length of the train pages carries no loss")
        if clean_iso:
            vw_tr = [p for p in train_pages if str(p.stem).startswith("vw_")]
            n0 = sum(float(p.length[(p.label > 0) & (p.lw == 0)].sum()) for p in vw_tr if p.lw is not None)
            n1 = sum(float(p.length[p.label > 0].sum()) for p in vw_tr)
            self.say(f"viewer_clean_iso: {n0 / max(n1, 1e-9):.2%} of Viewer train true length (isolated fittings / small boxes) ignored (lw=0)")
        gpu_mem_gb = (
            float(torch.cuda.get_device_properties(device).total_memory) / (2 ** 30)
            if device.type == "cuda" else None
        )
        micro_batch, accum, vram_note = resolve_micro_batch(
            c.batch // world,
            getattr(c, "grad_accum", "auto"),
            gpu_mem_gb,
            window=c.window,
            has_image=getattr(model, "img", None) is not None,
        )
        eff_batch = micro_batch * accum * world
        if world > 1:
            self.say(f"batch   {eff_batch} windows per step = {world} GPUs x micro_batch={micro_batch} x grad_accum={accum}")
        elif vram_note:
            self.say(vram_note)
        elif accum > 1:
            self.say(f"grad_accum={accum}: micro_batch={micro_batch} x {accum} (effective batch={eff_batch})")
        from ..models.openstroke51 import effective_grad_ckpt, resolve_grad_ckpt, set_auto_grad_ckpt

        auto_gc, gc_note = resolve_grad_ckpt(gpu_mem_gb, micro_batch, window=c.window, half=bool(amp and amp_dtype is not None))
        from ..models.lean import LEAN_ENV, resolve_lean, set_auto_lean

        lean = resolve_lean(gpu_mem_gb, micro_batch, half=bool(amp and amp_dtype is not None)) if auto_gc == "0" else "1"
        set_auto_lean(lean)
        set_auto_grad_ckpt(auto_gc)
        if gc_note and lean != "1" and not os.environ.get(LEAN_ENV):
            gc_note = f"VRAM    {gpu_mem_gb:.0f} GiB: fastest settings, nothing is recomputed ({lean})"
        if gc_note:
            if auto_gc != "0":
                gc_note += "; activations are computed twice to fit, slower than with more VRAM"
            elif lean == "1" and gpu_mem_gb is not None:
                gc_note += "; small link blocks are computed twice to fit, 6-8 % slower than with more VRAM"
            self.say(gc_note)

        oom_tries = range(5)   # one per step down of the recompute level, plus the final attempt

        def _step_down_grad_ckpt(where: str) -> bool:
            nonlocal lean
            cur = effective_grad_ckpt()
            if lean != "1" and not os.environ.get(LEAN_ENV):     # first give up the settings that trade memory for speed
                lean = "1"
                set_auto_lean(lean)
                opt.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                self.say(f"WARNING: CUDA OOM during {where} -> saving memory in the link blocks, 6-8 % slower from now on")
                return True
            nxt = {"0": "light", "light": "1", "1": "max"}.get(cur)
            if nxt is None:
                return False
            set_auto_grad_ckpt(nxt)
            opt.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self.say(f"WARNING: CUDA OOM during {where} at grad_ckpt={cur} -> stepping down to grad_ckpt={nxt}, slower from now on")
            return True
        ds = WindowDataset(train_pages, c.steps * eff_batch, c.window, aug, seed=c.seed + 1000 * fold,
                           plumbing_share=getattr(c, "plumbing_share", None), raw=gpu_batch,
                           viewer_share=getattr(c, "viewer_share", None),
                           pdf_by_stem=self.pdf_by_stem if getattr(c, "pdf_balance", False) else None,
                           cohort_share=(getattr(c, "protocol", None) or {}).get("sampling"))
        if (getattr(c, "protocol", None) or {}).get("sampling"):
            mass = {}
            for p, weight in zip(train_pages, ds.prob):
                g = page_cohort(p.mode, p.stem)
                mass[g] = [mass.get(g, [0, 0.0])[0] + 1, mass.get(g, [0, 0.0])[1] + float(weight)]
            self.say("sampling " + "  ".join(f"{g} {v[1]:.0%} ({v[0]} pages)" for g, v in sorted(mass.items())) + "  (dataset protocol)")
        if self.pdf_by_stem is not None:
            mass = {}
            for p, weight in zip(train_pages, ds.prob):
                key = self.pdf_by_stem[p.stem]
                mass[key] = mass.get(key, 0.0) + float(weight)
            self.say(f"PDF sampling: {len(mass)} train PDFs, min {min(mass.values()):.1%}, max {max(mass.values()):.1%}")
        from functools import partial
        from ..models.openstroke2 import topo_mode_of

        t_mode = topo_mode_of(model)
        col_fn = raw_items if gpu_batch else (partial(collate, topo_mode=t_mode) if t_mode else collate)
        from .side_worker import cpus as usable_cpus, free_ram_gb

        n_workers = resolve_workers(c.workers, world)
        if os.name != "posix" and str(c.workers).strip().lower() == "auto" and (free := free_ram_gb()) is not None:
            from ..data import page_bytes

            each = 0.6 + sum(page_bytes(p) for p in train_pages) / 2**30      # without fork every worker holds the pages again
            fit = max(1, int(0.8 * free / each / world))
            if fit < n_workers:
                self.say(f"WARNING: {free:.0f} GB of free RAM, {each:.1f} GB a worker: {fit} data workers instead of {n_workers}, slower")
                n_workers = fit
        dl = torch.utils.data.DataLoader(ds, batch_size=micro_batch, shuffle=False, num_workers=n_workers,
                                         sampler=multi_gpu.rank_indices(len(ds), micro_batch, ranks.rank, world) if ranks else None,
                                         collate_fn=col_fn,
                                         pin_memory=device.type == "cuda" and not gpu_batch,
                                         persistent_workers=n_workers > 0,
                                         worker_init_fn=_worker_init_fn if n_workers > 0 else None,
                                         prefetch_factor=4 if n_workers else None)
        if fold == 0 or start_epoch == 0:
            t_note = f" + topo({t_mode}) in workers" if (t_mode and not gpu_batch) else ""
            self.say(f"batches built on {'the GPU (gpu_batch)' if gpu_batch else 'CPU workers' + t_note}" + ("" if gpu_batch else f" ({n_workers})"))
            if not gpu_batch:
                self.say(f"workers {n_workers} ({'auto' if str(c.workers).strip().lower() == 'auto' else 'workers=' + str(c.workers)}, "
                         f"{usable_cpus()} usable CPU cores)")
        total_iters = (50 if fixed_schedule else c.epochs) * c.steps
        warmup = int(c.warmup_epochs * c.steps)
        mae_ratio = float(getattr(c, "pretrain", 0) or 0)  # E19: masked-shape pretraining instead of the label loss
        cols = ["mse"] if mae_ratio > 0 else (["bce", "lovasz"] if c.lovasz > 0 else ["bce"])
        scw = None
        eff_pw = float(c.pos_weight)
        bin_ls = 0.0
        if mae_ratio <= 0 and int(getattr(model, "stroke_classes", 1)) > 1:
            from ..metrics import resolve_class_names
            n_sc = int(model.stroke_classes)
            w_sc = stroke_class_weights(train_pages, n_sc, c.pos_weight)
            scw = torch.tensor(w_sc, device=device)
            cn = resolve_class_names(n_sc, model.config.get("class_names"))
            self.say("class_weights  " + "  ".join(f"{nm}={wt:.2f}" for nm, wt in zip(cn, w_sc)))
        elif mae_ratio <= 0 and "pos_weight" not in (getattr(c, "_explicit", None) or ()):
            eff_pw, bin_ls, pi_tr = binary_pos_weight(train_pages, c.pos_weight)
            if bin_ls > 0.0 or eff_pw != float(c.pos_weight):
                self.say(f"binary_imbalance  train true_len={pi_tr:.2%} -> auto pos_weight={eff_pw:.2f}, label_smoothing={bin_ls:.3f}")
        use_hier_line = bool(mae_ratio <= 0 and getattr(model, "hier_line_loss", False))
        use_line_v59 = bool(mae_ratio <= 0 and getattr(model, "line_v59", False))
        use_line_v60 = bool(mae_ratio <= 0 and getattr(model, "line_v60", False))
        use_poly_v60 = bool(mae_ratio <= 0 and getattr(model, "poly_v60", False))
        use_obj_v61 = bool(mae_ratio <= 0 and getattr(model, "obj_v61", False) and getattr(model, "obj_refiner_v61", None) is not None)
        use_obj_v62 = bool(mae_ratio <= 0 and getattr(model, "obj_v62", False) and getattr(model, "obj_refiner_v62", None) is not None)
        use_obj_v63 = bool(mae_ratio <= 0 and getattr(model, "obj_v63", False) and getattr(model, "obj_refiner_v63", None) is not None)
        use_obj_v64 = bool(mae_ratio <= 0 and getattr(model, "obj_v64", False) and getattr(model, "obj_refiner_v64", None) is not None)
        use_obj_v65 = bool(mae_ratio <= 0 and getattr(model, "obj_v65", False) and getattr(model, "obj_refiner_v65", None) is not None)
        use_obj_v66 = bool(mae_ratio <= 0 and getattr(model, "obj_v66", False) and getattr(model, "obj_refiner_v66", None) is not None)
        use_obj_v67 = bool(mae_ratio <= 0 and getattr(model, "obj_v67", False) and getattr(model, "obj_refiner_v67", None) is not None)
        use_poly_v68 = bool(mae_ratio <= 0 and getattr(model, "poly_v68", False) and getattr(model, "poly_head_v68", None) is not None)
        use_poly_v69 = bool(mae_ratio <= 0 and getattr(model, "poly_v69", False) and getattr(model, "poly_head_v69", None) is not None)
        if use_hier_line:
            if use_line_v59:
                from ..models.openstroke59_line import hierarchical_line_loss_v59 as hierarchical_line_loss
            else:
                from ..models.openstroke58_line import hierarchical_line_loss

            if int(getattr(model, "stroke_classes", 1)) > 1:
                cols = cols + ["pipe", "role"]
        if hard_pairs:
            cols = cols + ["rank"]
        if mae_ratio <= 0 and getattr(c, "layer_head", False):
            cols = cols + ["layer"]
        aux_w = float(getattr(c, "img_aux", 0) or 0)  # E38: dense pipe-ink loss of the image branch
        from ..models.image_branch import aux_loss
        if mae_ratio <= 0 and aux_w > 0:
            cols = cols + ["aux"]
        obj_w = float(getattr(c, "obj_loss", 1.0) or 0.0) if getattr(model, "obj_mlp", None) is not None else 0.0
        if mae_ratio <= 0 and obj_w > 0:
            cols = cols + ["obj"]
            cw = torch.tensor(object_class_weights(train_pages), device=device)
        closure_w = float(getattr(c, "closure", 0) or 0) if mae_ratio <= 0 else 0.0
        edge_w = float(getattr(c, "edge_loss", 0.5) or 0) if mae_ratio <= 0 and getattr(model, "edge_mlp", None) is not None else 0.0
        if closure_w > 0:
            cols = cols + ["close"]
        if edge_w > 0:
            cols = cols + ["edge"]
        piece_w = float(getattr(c, "piece_loss", 1.0) or 0) if mae_ratio <= 0 and getattr(model, "piece", None) is not None else 0.0
        if piece_w > 0:
            cols = cols + ["piece"]
        region = getattr(getattr(model, "piece", None), "region", None)
        if region is not None:
            cols = cols + ["region"]
        group_w = float(getattr(c, "group_loss", 0.5) or 0) if mae_ratio <= 0 and getattr(model, "group_head", None) is not None else 0.0
        gcw = None
        if group_w > 0:
            from ..models.group_head import group_class_weights, group_cls_loss
            cols = cols + ["grp"]
            gcw = torch.tensor(group_class_weights(train_pages), device=device)
        page_gate_w = 0.15 if (mae_ratio <= 0 and bool(getattr(model, "page_gate", False))) else 0.0
        fg_bnd_w = 0.15 if (mae_ratio <= 0 and bool(getattr(model, "cc_v49", False))) else 0.0
        stage1_w = 0.35 if (mae_ratio <= 0 and bool(getattr(model, "l1_belief_v51", False))) else 0.0
        l1_aff_w = (0.25 if use_line_v60 else (0.20 if use_poly_v60 else 0.15)) if (mae_ratio <= 0 and bool(getattr(model, "l1_belief_v51", False))) else 0.0
        if page_gate_w > 0:
            cols = cols + ["pg"]
        if fg_bnd_w > 0:
            cols = cols + ["fgb"]
        if stage1_w > 0:
            cols = cols + ["s1"]
        if l1_aff_w > 0:
            cols = cols + ["aff"]
        obj_v61_w = 0.0
        if use_obj_v61:
            from ..models.openstroke61_obj import OBJ_V61_LOSS_W, object_centric_loss_v61

            obj_v61_w = OBJ_V61_LOSS_W
            cols = cols + ["obj61"]
        obj_v62_w = 0.0
        if use_obj_v62:
            from ..models.openstroke62_obj import OBJ_V62_LOSS_W, object_centric_loss_v62

            obj_v62_w = OBJ_V62_LOSS_W
            cols = cols + ["obj62"]
        obj_v63_w = 0.0
        if use_obj_v63:
            from ..models.openstroke63_obj import OBJ_V63_LOSS_W, object_centric_loss_v63

            obj_v63_w = OBJ_V63_LOSS_W
            cols = cols + ["obj63"]
        obj_v64_w = 0.0
        if use_obj_v64:
            from ..models.openstroke64_obj import OBJ_V64_LOSS_W, object_centric_loss_v64

            obj_v64_w = OBJ_V64_LOSS_W
            cols = cols + ["obj64"]
        obj_v65_w = 0.0
        reg_v65_w = 0.0
        if use_obj_v65:
            from ..models.openstroke65_obj import (
                OBJ_V65_LOSS_W,
                REG_V65_LOSS_W,
                object_centric_loss_v65,
                spatial_region_gate_loss_v65,
            )

            obj_v65_w = OBJ_V65_LOSS_W
            reg_v65_w = REG_V65_LOSS_W
            cols = cols + ["obj65", "reg"]
        obj_v66_w = 0.0
        if use_obj_v66:
            from ..models.openstroke66_obj import (
                OBJ_V66_LOSS_W,
                REG_V66_LOSS_W,
                object_centric_loss_v63 as object_centric_loss_v66,
                spatial_region_gate_loss_v65,
            )

            obj_v66_w = OBJ_V66_LOSS_W
            reg_v65_w = REG_V66_LOSS_W
            cols = cols + ["obj66", "reg"]
        obj_v67_w = 0.0
        poly_v68_w = 0.0
        poly_v69_w = 0.0
        if use_obj_v67:
            from ..models.openstroke67_obj import (
                OBJ_V67_LOSS_W,
                REG_V67_LOSS_W,
                object_centric_loss_v67,
                spatial_region_gate_loss_v65,
            )

            obj_v67_w = OBJ_V67_LOSS_W
            reg_v65_w = REG_V67_LOSS_W
            cols = cols + ["obj67", "reg"]
        if use_poly_v68:
            from ..models.openstroke68_poly import (
                POLY_V68_LOSS_W,
                object_centric_loss_v68,
                poly_brep_loss_v68,
            )

            object_centric_loss_v67 = object_centric_loss_v68
            poly_v68_w = POLY_V68_LOSS_W
            cols = cols + ["poly68"]
        if use_poly_v69:
            from ..models.openstroke69_poly import POLY_V69_LOSS_W, poly_brep_loss_v69

            poly_v69_w = POLY_V69_LOSS_W
            cols = cols + ["poly69"]
        oc_final_w = oc_s1_w = 0.0
        oc_tau = 0.5
        s1_cal_w = 0.0
        s1_cal_margin = 5.0
        if mae_ratio <= 0 and bool(getattr(model, "obj_complete", False)):   # OpenStroke56 (F296) / OpenStroke57 (F301) / OpenStroke58 (F302)
            from ..models.openstroke56 import OBJ_COMPLETE_TAU, OBJ_COMPLETE_W, object_completeness_loss

            if use_poly_v60:
                from ..models.openstroke60_poly import (
                    OBJ_COMPLETE_V60_POLY_FINAL_W,
                    OBJ_COMPLETE_V60_POLY_S1_W,
                    OBJ_COMPLETE_V60_POLY_TAU,
                )
                oc_final_w, oc_s1_w, oc_tau = OBJ_COMPLETE_V60_POLY_FINAL_W, OBJ_COMPLETE_V60_POLY_S1_W, OBJ_COMPLETE_V60_POLY_TAU
            elif bool(getattr(model, "poly_v59", False)):
                from ..models.openstroke59_poly import (
                    OBJ_COMPLETE_V59_POLY_FINAL_W,
                    OBJ_COMPLETE_V59_POLY_S1_W,
                    OBJ_COMPLETE_V59_POLY_TAU,
                )
                oc_final_w, oc_s1_w, oc_tau = OBJ_COMPLETE_V59_POLY_FINAL_W, OBJ_COMPLETE_V59_POLY_S1_W, OBJ_COMPLETE_V59_POLY_TAU
            elif bool(getattr(model, "bal_grad_v58", False)):
                from ..models.openstroke58 import (
                    OBJ_COMPLETE_V58_FINAL_W,
                    OBJ_COMPLETE_V58_S1_W,
                    OBJ_COMPLETE_V58_TAU,
                )
                oc_final_w, oc_s1_w, oc_tau = OBJ_COMPLETE_V58_FINAL_W, OBJ_COMPLETE_V58_S1_W, OBJ_COMPLETE_V58_TAU
            elif bool(getattr(model, "grad_belief_v57", False)):
                from ..models.openstroke57 import (
                    OBJ_COMPLETE_V57_FINAL_W,
                    OBJ_COMPLETE_V57_S1_W,
                    OBJ_COMPLETE_V57_TAU,
                )
                oc_final_w, oc_s1_w, oc_tau = OBJ_COMPLETE_V57_FINAL_W, OBJ_COMPLETE_V57_S1_W, OBJ_COMPLETE_V57_TAU
            else:
                oc_final_w = oc_s1_w = OBJ_COMPLETE_W
                oc_tau = OBJ_COMPLETE_TAU
            cols = cols + ["oc"]
        if mae_ratio <= 0 and bool(getattr(model, "bal_grad_v58", False)):   # OpenStroke58 (F302) / OpenStroke60-Line (F308): soft-ceiling calibration on z0
            if use_line_v60:
                from ..models.openstroke60_line import (
                    STAGE1_LOGIT_CAL_V60_MARGIN as STAGE1_LOGIT_CAL_MARGIN,
                    STAGE1_LOGIT_CAL_V60_W as STAGE1_LOGIT_CAL_W,
                    stage1_logit_cal_loss_v60 as stage1_logit_cal_loss,
                )
            else:
                from ..models.openstroke58 import STAGE1_LOGIT_CAL_MARGIN, STAGE1_LOGIT_CAL_W, stage1_logit_cal_loss

            s1_cal_w, s1_cal_margin = STAGE1_LOGIT_CAL_W, STAGE1_LOGIT_CAL_MARGIN
        if mae_ratio > 0:
            self.say(f"pretrain masked shapes: {mae_ratio:.0%} of tokens hidden, recon of their features (labels unused)")
        pr_masks = _plan_region_masks(val_pages, Path(c.data) if getattr(c, "data", None) else None) if (getattr(c, "protocol", None) or {}).get("report_cohorts") else {}
        if ((getattr(c, "gt_only", False) or (getattr(c, "protocol", None) or {}).get("select")) and init is not None and val_pages and mae_ratio == 0
                and (not c.resume or (hard_pairs and start_epoch == 0))):   # F213: also the start checkpoint on a protocol dataset
            inputs, initial, _ = evaluate(ema.module, val_pages, c, device, amp_dtype)
            if hard_pairs:
                hard_baseline = initial
            labels, lengths, stems = [p.label for p in val_pages], [p.length for p in val_pages], [p.stem for p in val_pages]
            by_page = per_page(inputs, labels, lengths, stems, initial["threshold"])
            before = {"validation": initial, "pages": by_page}
            (out / "before_finetune.json").write_text(json.dumps(before, indent=1), encoding="utf-8")
            self.say(f"Before fine-tune: GT validation stroke F2 {initial['f2']:.3f} "
                     f"P {initial['precision']:.3f} R {initial['recall']:.3f} @ {initial['threshold']:.2f}")
            if "macro_f2" in initial:
                self.say(f"  Mean PDF F2 {initial['macro_f2']:.3f}, worst PDF {initial['worst_f2']:.3f}")
            for g, v in (initial.get("cohorts") or {}).items():
                self.say(f"  {g}: F2 {v['f2']:.3f} P {v['precision']:.3f} R {v['recall']:.3f} ({v['pages']} pages)")
            for row in by_page if len(by_page) <= 12 else []:   # every page is in before_finetune.json
                self.say(f"  {row['stem']} F2 {row['f2']:.3f} P {row['precision']:.3f} R {row['recall']:.3f}")
            # A fine-tune that never improves over its input should keep the input.
            if not any(getattr(model, key, None) is not None for key in ("obj_mlp", "edge_mlp", "piece", "layer_mlp", "group_head", "obj_refiner_v61", "obj_refiner_v62", "obj_refiner_v63", "obj_refiner_v64", "obj_refiner_v65", "obj_refiner_v66", "obj_refiner_v67")):
                best = initial.get("macro_f2", initial["f2"])
                torch.save({"model": ema.module.state_dict(), "config": ema.module.config, "epoch": -1,
                            "threshold": initial["threshold"], "val_f2": initial["f2"], "fitness": best,
                            "feature_names": FEATURE_NAMES, "args": vars(c)}, out / "best.pt")
        epochs_trained = start_epoch
        history = []
        b = logits = total = parts = vscores = ev = pv = gv = cv = None
        for epoch in range(start_epoch, c.epochs):
            ds.epoch = epoch
            if ranks:
                ranks.sync_model(model)   # the ranks take equal steps; this only removes rounding differences
            if continuation is None:
                model.train()
            else:
                model.eval()
                continuation.train()
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sums_t, n, shapes_t, bad = {}, 0, torch.zeros((), device=device, dtype=torch.int64), 0
            epoch_pairs = 0
            epoch_recovered, epoch_regions = 0, 0
            bar = EpochBar(epoch, c.epochs, c.steps, cols, c.window, header=True)
            opt.zero_grad(set_to_none=True)
            step_idx = 0
            cycle_finite_t = torch.ones((), device=device, dtype=torch.bool)
            cycle_count = 0
            cycle_parts: dict[str, torch.Tensor] = {}
            cycle_shapes_t = torch.zeros((), device=device, dtype=torch.int64)
            cycle_pairs = 0
            cycle_recovered = 0
            cycle_regions = 0
            n_dl = len(dl)
            prof_steps = int(os.environ.get(PROFILE_ENV, "0") or 0)   # F341: opt-in GPU op profile of epoch 1
            prof = None
            timed = TimedLoader(dl)
            for bi, b in enumerate(timed):
                step_pairs = 0
                recovered, regions = 0, 0
                if cycle_count == 0:
                    for g in opt.param_groups:
                        g["lr"] = c.lr0 * lr_factor(it, total_iters, warmup, c.lrf, c.cos_lr) * g.get("lr_scale", 1.0)
                if gpu_batch:
                    b = build_batch([w for w, _ in b], device, aug, [s for _, s in b])
                else:
                    b = to_device(b, device)
                if mae_ratio > 0:
                    b["mae"] = (torch.rand(b["mask0"].shape, device=device) < mae_ratio) & (b["mask0"] > 0)
                if (
                    device.type == "cuda"
                    and amp
                    and epoch == start_epoch
                    and bi == 0
                    and getattr(model, "_openstroke_plan", None) is None
                    and not getattr(model, "_openstroke_compiled", False)
                ):
                    from ..gpu import COMPILE_ENV, Plan, amp_dtype as rule_dtype, benchmark_compile_os48_49, plan_for
                    from ..models.image_branch import set_image_channels_last

                    cpu_rng = torch.random.get_rng_state()
                    gpu_rng = torch.cuda.get_rng_state(device)

                    def _bench_train_step():
                        model.zero_grad(set_to_none=True)
                        z_t = model(b)
                        z_t.float().sum().backward()
                        model.zero_grad(set_to_none=True)
                        return z_t.detach()

                    try:
                        for _oom_try in oom_tries:
                            if not main:   # measured once, on rank 0
                                tr_plan = Plan(*ranks.broadcast(None))
                                set_image_channels_last(model, tr_plan.channels_last)
                                model._openstroke_plan = tr_plan
                                break
                            try:
                                tr_plan = plan_for(model, device, fn=_bench_train_step, amp=True, train=True, verbose=True)
                                if ranks:
                                    ranks.broadcast((tr_plan.dtype, tr_plan.channels_last, tr_plan.source))
                                break
                            except torch.cuda.OutOfMemoryError:
                                if not _step_down_grad_ckpt("plan_for warmup"):
                                    raise
                    finally:
                        torch.random.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(gpu_rng, device)
                    amp_dtype = tr_plan.dtype
                    amp = bool(amp_dtype is not None)
                    if not amp and rule_dtype(device, train=True) is not None:
                        self.say("WARNING: half precision does not work or does not pay here: training in fp32, slower and with more VRAM")
                    set_image_channels_last(ema.module, tr_plan.channels_last)
                    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
                    explicit_args = getattr(c, "_explicit", None) or ()
                    env_compile = os.environ.get(COMPILE_ENV, "").strip()
                    if "compile" in explicit_args:
                        compile_mode = getattr(c, "compile", "auto")
                    elif env_compile:
                        compile_mode = env_compile
                    else:
                        compile_mode = getattr(c, "compile", "auto")
                    if str(compile_mode).strip().lower() == "auto" and ((c.epochs - start_epoch) < 3 or c.steps < 20):
                        compile_mode = "off"
                    if not main:
                        compile_mode = "on" if ranks.broadcast(None) else "off"

                    def _bench_compile_step():
                        model.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                            z_t = model(b)
                        z_t.float().sum().backward()
                        model.zero_grad(set_to_none=True)
                        return z_t.detach()

                    benchmark_compile_os48_49(
                        model,
                        device,
                        _bench_compile_step,
                        mode=compile_mode,
                        train=True,
                        say=self.say,
                    )
                    if ranks and main:
                        ranks.broadcast(bool(getattr(model, "_openstroke_compiled", False)))
                    opt.zero_grad(set_to_none=True)
                oom_skipped = False
                for _oom_try in oom_tries:
                    try:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                            logits = model(b)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if not _step_down_grad_ckpt("forward"):
                            raise
                        if cycle_count > 0:
                            oom_skipped = True
                            break
                    except Exception as exc:  # noqa: BLE001
                        from ..gpu import _is_compile_error, uncompile_os48_49

                        if getattr(model, "_openstroke_compiled", False) and _is_compile_error(exc):
                            uncompile_os48_49(model)
                            self.say(f"WARNING: torch.compile runtime error ({type(exc).__name__}: {exc}) -> fallback eager")
                            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                                logits = model(b)
                            break
                        else:
                            raise
                if oom_skipped:
                    cycle_finite_t = torch.zeros((), device=device, dtype=torch.bool)
                    if is_step := ((bi + 1) % accum == 0) or (bi + 1 == n_dl):
                        if ranks:   # the other GPUs are waiting for this step
                            ranks.average_grads(model.parameters(), cycle_finite_t)
                        bad += 1
                        opt.zero_grad(set_to_none=True)
                        it += 1
                        step_idx += 1
                        cycle_finite_t = torch.ones((), device=device, dtype=torch.bool)
                        cycle_count = 0
                        cycle_parts = {}
                        cycle_shapes_t = torch.zeros((), device=device, dtype=torch.int64)
                        cycle_pairs = 0
                        cycle_recovered = 0
                        cycle_regions = 0
                    continue
                if mae_ratio > 0:
                    err = ((logits.float() - model.target_features(b)) ** 2).mean(-1)
                    total = err[b["mae"]].mean()
                    parts = {"mse": total}
                else:
                    if use_hier_line:
                        total, parts = hierarchical_line_loss(
                            logits, b, eff_pw, c.alpha, c.lovasz, float(getattr(c, "poly", 0.0) or 0.0),
                            class_weights=scw,
                        )
                    else:
                        total, parts = loss_fn(c.arch, logits, b, eff_pw, c.alpha, c.lovasz, float(getattr(c, "poly", 0.0) or 0.0),
                                               class_weights=scw, label_smoothing=bin_ls)
                    if hard_pairs:
                        rank, step_pairs = rank_loss(logits, b)
                        total = total + LOSS_WEIGHT * rank
                        parts["rank"] = rank
                    if getattr(model, "layer_mlp", None) is not None and "ylayer" in b:
                        lb = layer_loss(model.last_layer, b)
                        total = total + float(getattr(c, "layer_loss", 0.5)) * lb
                        parts = {**parts, "layer": lb}
                    if closure_w > 0 or edge_w > 0:   # OpenStroke30 (H132 / H133)
                        from ..models.openstroke2 import closure_loss, edge_loss
                        if closure_w > 0:
                            lc = closure_loss(logits, b)
                            total = total + closure_w * lc
                            parts = {**parts, "close": lc}
                        if edge_w > 0:
                            le = edge_loss(model.last_edge, b, pairs=bool(getattr(model, "edge_pairs", False)))
                            total = total + edge_w * le
                            parts = {**parts, "edge": le}
                    if piece_w > 0 and getattr(model, "last_piece", None) is not None:   # OpenStroke34 (H141)
                        from ..models.openstroke2 import piece_loss
                        lpc = piece_loss(model.last_piece, b)
                        total = total + piece_w * lpc
                        parts = {**parts, "piece": lpc}
                        if region is not None:
                            lrgn, recovered, regions = region.training_loss(model.last_piece, b, recoverable=recoverable)
                            total = total + lrgn
                            parts["region"] = lrgn
                    if obj_w > 0 and "ocls" in b and model.last_obj is not None:
                        lo = object_loss(model.last_obj, b, cw, c.alpha)
                        total = total + obj_w * lo
                        parts = {**parts, "obj": lo}
                    if group_w > 0 and getattr(model, "last_h", None) is not None:
                        lg = group_cls_loss(model.group_head, model.last_h, logits, model.last_edge, b, gcw, c.alpha)
                        total = total + group_w * lg
                        parts = {**parts, "grp": lg}
                    if obj_v61_w > 0 and getattr(model, "last_obj_v61", None) is not None:
                        lo61 = object_centric_loss_v61(model.obj_refiner_v61, model.last_obj_v61, b)
                        total = total + obj_v61_w * lo61
                        parts = {**parts, "obj61": lo61}
                    if obj_v62_w > 0 and getattr(model, "last_obj_v62", None) is not None:
                        lo62 = object_centric_loss_v62(model.obj_refiner_v62, model.last_obj_v62, b)
                        total = total + obj_v62_w * lo62
                        parts = {**parts, "obj62": lo62}
                    if obj_v63_w > 0 and getattr(model, "last_obj_v63", None) is not None:
                        lo63 = object_centric_loss_v63(model.obj_refiner_v63, model.last_obj_v63, b)
                        total = total + obj_v63_w * lo63
                        parts = {**parts, "obj63": lo63}
                    if obj_v64_w > 0 and getattr(model, "last_obj_v64", None) is not None:
                        lo64 = object_centric_loss_v64(model.obj_refiner_v64, model.last_obj_v64, b)
                        total = total + obj_v64_w * lo64
                        parts = {**parts, "obj64": lo64}
                    if obj_v65_w > 0 and getattr(model, "last_obj_v65", None) is not None:
                        lo65 = object_centric_loss_v65(model.obj_refiner_v65, model.last_obj_v65, b)
                        total = total + obj_v65_w * lo65
                        parts = {**parts, "obj65": lo65}
                    if obj_v66_w > 0 and getattr(model, "last_obj_v66", None) is not None:
                        lo66 = object_centric_loss_v66(model.obj_refiner_v66, model.last_obj_v66, b)
                        total = total + obj_v66_w * lo66
                        parts = {**parts, "obj66": lo66}
                    if obj_v67_w > 0 and getattr(model, "last_obj_v67", None) is not None:
                        lo67 = object_centric_loss_v67(model.obj_refiner_v67, model.last_obj_v67, b)
                        total = total + obj_v67_w * lo67
                        parts = {**parts, "obj67": lo67}
                    if poly_v68_w > 0 and getattr(model, "last_poly_v68", None) is not None:
                        lp68 = poly_brep_loss_v68(model.last_poly_v68, b)
                        total = total + poly_v68_w * lp68
                        parts = {**parts, "poly68": lp68}
                    if poly_v69_w > 0 and getattr(model, "last_poly_v69", None) is not None:
                        lp69 = poly_brep_loss_v69(model.last_poly_v69, b)
                        total = total + poly_v69_w * lp69
                        parts = {**parts, "poly69": lp69}
                    if reg_v65_w > 0 and getattr(model, "last_reg_state", None) is not None:
                        lreg = spatial_region_gate_loss_v65(model.last_reg_state, b)
                        total = total + reg_v65_w * lreg
                        parts = {**parts, "reg": lreg}
                    if page_gate_w > 0 or fg_bnd_w > 0:
                        from ..models.openstroke49 import fg_boundary_loss, page_gate_loss

                        if page_gate_w > 0 and getattr(model, "last_page_logit", None) is not None:
                            if use_line_v59:
                                from ..models.openstroke59_line import page_gate_loss_v59

                                lpg = page_gate_loss_v59(model.last_page_logit, b)
                            else:
                                lpg = page_gate_loss(model.last_page_logit, b)
                            total = total + page_gate_w * lpg
                            parts = {**parts, "pg": lpg}
                        if fg_bnd_w > 0 and getattr(model, "last_edge_gate", None) is not None:
                            lfb = fg_boundary_loss(model.last_edge_gate, b)
                            total = total + fg_bnd_w * lfb
                            parts = {**parts, "fgb": lfb}
                    if stage1_w > 0 and getattr(model, "last_stage1_logit", None) is not None:
                        if use_hier_line:
                            ls1, _ = hierarchical_line_loss(
                                model.last_stage1_logit, b, eff_pw, c.alpha, c.lovasz, float(getattr(c, "poly", 0.0) or 0.0),
                                class_weights=scw,
                            )
                        else:
                            ls1, _ = loss_fn(c.arch, model.last_stage1_logit, b, eff_pw, c.alpha, c.lovasz, float(getattr(c, "poly", 0.0) or 0.0),
                                             class_weights=scw, label_smoothing=bin_ls)
                        total = total + stage1_w * ls1
                        if s1_cal_w > 0:
                            total = total + s1_cal_w * stage1_logit_cal_loss(model.last_stage1_logit, b, margin=s1_cal_margin)
                        parts = {**parts, "s1": ls1}
                    if l1_aff_w > 0:
                        if use_line_v60:
                            from ..models.openstroke60_line import l1_affinity_loss_v60 as l1_affinity_loss
                        elif use_poly_v60:
                            from ..models.openstroke60_poly import l1_affinity_loss_v60_poly as l1_affinity_loss
                        else:
                            from ..models.openstroke51 import l1_affinity_loss

                        laff = l1_affinity_loss(getattr(model, "last_l1_affinity", None), b,
                                                z0=model.last_stage1_logit if getattr(model, "aff_bg_pairs", False) else None)
                        total = total + l1_aff_w * laff
                        parts = {**parts, "aff": laff}
                    if oc_final_w > 0 or oc_s1_w > 0:   # OpenStroke56 (0.25+0.25 @0.5) / OpenStroke57 (0.10+0.05 @1.0)
                        loc_f = object_completeness_loss(logits, b, tau=oc_tau)
                        loc_disp = loc_f
                        total = total + oc_final_w * loc_f
                        z0s = getattr(model, "last_stage1_logit", None)
                        if z0s is not None and oc_s1_w > 0:
                            loc_s1 = object_completeness_loss(z0s, b, tau=oc_tau)
                            total = total + oc_s1_w * loc_s1
                            loc_disp = loc_disp + loc_s1
                        parts = {**parts, "oc": loc_disp}
                    img = getattr(model, "img", None)
                    if aux_w > 0 and img is not None and img.last_aux is not None:
                        la = aux_loss(*img.last_aux)
                        img.last_aux = None
                        total = total + aux_w * la
                        parts = {**parts, "aux": la}
                is_step = ((bi + 1) % accum == 0) or (bi + 1 == n_dl)
                cycle_finite_t = cycle_finite_t & torch.isfinite(total.detach())
                cycle_count += 1
                loss_scaled = total / float(accum) if accum > 1 else total
                try:
                    scaler.scale(loss_scaled).backward()
                except torch.cuda.OutOfMemoryError:
                    if not _step_down_grad_ckpt("backward"):
                        raise
                    cycle_finite_t = torch.zeros((), device=device, dtype=torch.bool)
                except Exception as exc:  # noqa: BLE001
                    from ..gpu import _is_compile_error, uncompile_os48_49

                    if getattr(model, "_openstroke_compiled", False) and _is_compile_error(exc):
                        uncompile_os48_49(model)
                        self.say(f"WARNING: torch.compile backward error ({type(exc).__name__}: {exc}) -> fallback eager")
                        opt.zero_grad(set_to_none=True)
                        cycle_finite_t = torch.zeros((), device=device, dtype=torch.bool)
                    else:
                        raise
                for k, v in parts.items():
                    vd = v.detach().float()
                    cycle_parts[k] = vd if k not in cycle_parts else (cycle_parts[k] + vd)
                cycle_shapes_t = cycle_shapes_t + b["mask0"].sum()
                cycle_pairs += step_pairs
                cycle_recovered += recovered
                cycle_regions += regions
                if not is_step:
                    continue
                scaler.unscale_(opt)   # before averaging: each GPU keeps its own fp16 loss scale
                if ranks:
                    cycle_finite_t = ranks.average_grads(model.parameters(), cycle_finite_t)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip)
                if not bool(cycle_finite_t & torch.isfinite(gn)):
                    bad += 1
                    opt.zero_grad(set_to_none=True)
                    _update_scale(scaler)
                    it += 1
                    step_idx += 1
                    cycle_finite_t = torch.ones((), device=device, dtype=torch.bool)
                    cycle_count = 0
                    cycle_parts = {}
                    cycle_shapes_t = torch.zeros((), device=device, dtype=torch.int64)
                    cycle_pairs = 0
                    cycle_recovered = 0
                    cycle_regions = 0
                    continue
                scaler.step(opt)
                scaler.update()
                if main:
                    ema.update(model)
                opt.zero_grad(set_to_none=True)
                epoch_pairs += cycle_pairs
                epoch_recovered += cycle_recovered
                epoch_regions += cycle_regions
                # Accumulate per-step mean losses & shape counts on device (zero GPU->CPU syncs on non-display steps!)
                inv_c = 1.0 / float(max(cycle_count, 1))
                for k, vd in cycle_parts.items():
                    v_mean = vd * inv_c if cycle_count > 1 else vd
                    sums_t[k] = v_mean if k not in sums_t else (sums_t[k] + v_mean)
                shapes_t = shapes_t + cycle_shapes_t
                step_m_disp = cycle_shapes_t
                n += 1
                it += 1
                step_idx += 1
                if prof_steps and epoch == start_epoch:
                    prof = self._profile_tick(prof, step_idx, prof_steps, device)
                cycle_finite_t = torch.ones((), device=device, dtype=torch.bool)
                cycle_count = 0
                cycle_parts = {}
                cycle_shapes_t = torch.zeros((), device=device, dtype=torch.int64)
                cycle_pairs = 0
                cycle_recovered = 0
                cycle_regions = 0
                is_last = (step_idx >= c.steps) or (bi + 1 == n_dl)
                if is_last or (time.time() - bar.last >= bar.every):
                    bar.update(step_idx, {k: float(sums_t[k]) / n for k in sums_t}, int(step_m_disp),
                               torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None,
                               force=is_last)
            bar.close()
            sums = {k: float(v) for k, v in sums_t.items()}
            shapes = int(shapes_t)
            dt = time.time() - t0
            mem_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            if ranks:
                sums, shapes, mem_gb = ranks.reduce_epoch(sums, shapes, mem_gb, device)
            rec = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "epoch_s": round(dt, 1),
                   "shapes_s": round(shapes / max(dt, 1e-9)),
                   "max_mem_gb": round(mem_gb, 1) if device.type == "cuda" else ""}
            rec["wait_s"] = round(timed.wait, 1)
            rec.update({f"{k}_loss": round(v / max(n, 1), 5) for k, v in sums.items()})
            if timed.wait > 0.1 * dt and device.type == "cuda":
                self.say(f"WARNING: the GPU waited {timed.wait:.0f} of {dt:.0f} s for data: the CPU or the disk slows this epoch down, not the GPU "
                         f"({n_workers} workers, {usable_cpus()} usable CPU cores)")
            if bad:
                self.say(f"WARNING: {bad} non-finite steps skipped in epoch {epoch + 1}")
                if amp and amp_dtype == torch.float16 and bad >= max(5, 0.25 * (n + bad)):
                    # GPU without bf16 (Volta / Turing): fp16 keeps overflowing (often bf16-trained init weights) -> fp32
                    amp, amp_dtype = False, None
                    self.say("WARNING: fp16 keeps overflowing on this GPU: training and validation continue in fp32 "
                             "(set OPENSTROKE_AMP=fp32 to start in fp32)")
            if hard_pairs:
                rec["hard_pairs"] = epoch_pairs
                self.say(f"Hard pairs epoch {epoch + 1}: {epoch_pairs:,} used in successful steps")
                if not epoch_pairs:
                    self.say("WARNING: no hard pairs in successful batches this epoch")
            if recoverable:
                rec.update(region_recovered=epoch_recovered, region_proposals=epoch_regions)
                self.say(f"Region targets epoch {epoch + 1}: {epoch_recovered:,}/{epoch_regions:,} predicted proposals promoted "
                         "in successful training steps")
            if mae_ratio > 0:  # no labels to score: keep the latest EMA weights as the start for fine-tuning
                best, best_epoch = -1.0, epoch
                writer.save({"model": ema.module.state_dict(), "config": ema.module.config, "epoch": epoch,
                             "threshold": 0.5, "val_f2": -1.0, "feature_names": FEATURE_NAMES, "args": vars(c)},
                            out / "best.pt")
            elif val_pages and ((epoch + 1) % c.val_every == 0 or epoch + 1 == c.epochs):
                tv = time.time()
                if (free := free_ram_gb()) is not None and free < 3.0:
                    self.say(f"WARNING: {free:.1f} GB of free RAM before validation: the system may kill this run (use a smaller workers=)")
                ema.repair(model, self.log)
                oval = [] if getattr(ema.module, "obj_mlp", None) is not None and all(q.ocls is not None for q in val_pages) else None
                oval_v67 = [] if (getattr(ema.module, "obj_refiner_v67", None) is not None and int(getattr(ema.module, "obj_classes", 0)) >= 2) else None
                hval_v68 = [] if (getattr(ema.module, "poly_head_v68", None) is not None or getattr(ema.module, "poly_head_v69", None) is not None) else None
                ev = [] if (getattr(ema.module, "edge_mlp", None) is not None or getattr(ema.module, "obj_refiner_v61", None) is not None or getattr(ema.module, "obj_refiner_v62", None) is not None or getattr(ema.module, "obj_refiner_v63", None) is not None or getattr(ema.module, "obj_refiner_v64", None) is not None or getattr(ema.module, "obj_refiner_v65", None) is not None or getattr(ema.module, "obj_refiner_v66", None) is not None or getattr(ema.module, "obj_refiner_v67", None) is not None) else None
                pv = [] if getattr(ema.module, "piece", None) is not None else None
                gv = [] if getattr(ema.module, "group_head", None) is not None else None
                cv = [] if int(getattr(ema.module, "stroke_classes", 1)) > 1 else None
                vscores, bst, at05 = evaluate(ema.module, val_pages, c, device, amp_dtype, obj_out=oval if oval is not None else oval_v67, edge_out=ev, piece_out=pv, group_out=gv, cls_out=cv, h_out=hval_v68)
                p_v, r_v = float(bst["precision"]), float(bst["recall"])
                f1_v = (2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0.0 else float(bst["f2"])
                rec.update({"P": round(p_v, 4), "R": round(r_v, 4), "F1": round(f1_v, 4), "F2": round(bst["f2"], 4),
                            "F2@0.5": round(at05["f2"], 4), "thr": bst["threshold"]})
                print(VAL_HEAD + f"  ({dur(time.time() - tv)})")
                print(val_row("all" if "cohorts" not in bst else "select", len(val_pages), sum(len(p) for p in val_pages),
                              sum(float(p.length[p.label > 0].sum()) for p in val_pages),
                              bst["precision"], bst["recall"], bst["f2"], at05["f2"], bst["threshold"]), flush=True)
                for g, v in (bst.get("cohorts") or {}).items():   # F213: every cohort at the selected threshold
                    print(val_row(g + (" *" if g in bst["selected"] else ""), v["pages"], v["shapes"], v["true_length"],
                                  v["precision"], v["recall"], v["f2"], at05["cohorts"][g]["f2"], bst["threshold"]), flush=True)
                    rec[f"F2:{g}"] = round(v["f2"], 4)
                if (getattr(c, "protocol", None) or {}).get("report_cohorts"):
                    _print_report_cohorts(val_pages, vscores, float(bst["threshold"]), c.protocol, pr_masks, rec)
                fitness = bst.get("macro_f2", bst["f2"])
                if cv is not None:
                    from ..metrics import multiclass_metrics, resolve_class_names

                    mc_names = resolve_class_names(int(ema.module.stroke_classes), ema.module.config.get("class_names"))
                    # F253: score & select multi-class checkpoints at the calibrated foreground threshold (not hard
                    # argmax 0.50, which froze E153 best.pt at undertrained ep 3 despite stronger ep 14-20 EMA!)
                    mc = multiclass_metrics(cv, [p.label for p in val_pages], [p.length for p in val_pages],
                                            names=mc_names, fg_threshold=float(bst["threshold"]))
                    fitness = float(mc["fitness"])
                    rec["fitness"] = round(fitness, 4)
                    rec["macro_cls_f2"] = round(float(mc["macro_fg_f2"]), 4)
                    c_parts = []
                    for cname in mc_names[1:]:
                        cm = mc["per_class"][cname]
                        rec[f"F2_{cname}"] = round(float(cm["f2"]), 4)
                        c_parts.append(f"{cname} {cm['f2']:.3f} (P {cm['precision']:.2f} R {cm['recall']:.2f})")
                    print(f"     classes@{bst['threshold']:.2f}  " + " | ".join(c_parts)
                          + f" | macro {mc['macro_fg_f2']:.3f} | fitness {fitness:.4f}", flush=True)
                if "macro_f2" in bst:
                    rec.update(macro_f2=fitness, worst_f2=bst["worst_f2"])
                    self.say(f"GT validation mean PDF F2 {fitness:.3f}, worst PDF {bst['worst_f2']:.3f}")
                if not getattr(c, "gt_only", False) or ev is not None or pv is not None or gv is not None or hval_v68 is not None:
                    self.epoch_objects(val_pages, vscores, bst["threshold"], ev, pv, rec, gscores=gv, gmodel=ema.module, device=device,
                                       oscores_v67=oval_v67, obj_class_names=ema.module.config.get("obj_class_names"),
                                       hscores_v68=hval_v68)
                if str(getattr(c, "select_by", "stroke")) == "object":
                    fitness = compute_object_fitness(bst, rec)
                    rec["fitness"] = round(float(fitness), 4)
                    if "obj_poly50_all" in rec and "obj_poly75_all" in rec:
                        print(f"     fitness  {fitness:.4f} (0.15*F1 {f1_v:.4f} + 0.10*F2 {bst['f2']:.4f} + 0.35*poly50 + 0.40*poly75)", flush=True)
                    elif oval_v67 is not None:
                        print(f"     fitness  {fitness:.4f} (0.25*F1 {f1_v:.4f} + 0.15*F2 {bst['f2']:.4f} + 0.25*mx + 0.35*cls)", flush=True)
                    elif gv is not None:
                        print(f"     fitness  {fitness:.4f} (0.25*F1 {f1_v:.4f} + 0.15*F2 {bst['f2']:.4f} + 0.25*mx + 0.35*6cls)", flush=True)
                    else:
                        print(f"     fitness  {fitness:.4f} (0.35*F1 {f1_v:.4f} + 0.25*F2 {bst['f2']:.4f} + 0.40*mx, class-agnostic)", flush=True)
                # F292 (user: keep training fast): only the second half of the run, where best.pt can be chosen at all
                # (the fine-tune warm-up guard below keeps best.pt out of the first half)
                if save_epochs_on(c) and (epoch + 1) > int(c.epochs) // 2:
                    save_epoch_artifacts(out, epoch, ema.module, val_pages, vscores, getattr(self, "_last_gdec", None),
                                         bst, fitness, c, self.log, writer=writer)
                if pv is not None and "obj_pieces_all" in rec:
                    # OpenStroke34: best.pt must not keep an untrained piece head (E127 kept epoch 1 on a stroke F2 tie): F2 x piece object F2
                    fitness = bst["f2"] * rec["obj_pieces_all"]
                    rec["fitness"] = round(fitness, 4)
                if oval:   # OpenStroke29: what the class head adds, visible every epoch (user 2026-11-16)
                    acc, per = class_accuracy(val_pages, oval)
                    macro = float(np.mean(list(per.values()))) if per else 0.0
                    # best.pt must not keep an untrained class head (E116 kept epoch 1 by stroke F2 alone): F2 x class accuracy
                    fitness = bst["f2"] * (0.5 * acc + 0.5 * macro)
                    rec.update({"cls_acc": round(acc, 4), "cls_macro": round(macro, 4), "fitness": round(fitness, 4)})
                    print("       class  acc %.3f  macro %.3f | " % (acc, macro)
                          + "  ".join(f"{k} {v:.2f}" for k, v in per.items()) + "  (true strokes, by length)"
                          + "   fitness F2 x class %.4f" % fitness, flush=True)
                if region is not None:
                    from ..region_data import report_regions
                    diag = sorted(train_pages, key=lambda p: p.stem)[:3]
                    tq = []
                    evaluate(ema.module, diag, c, device, amp_dtype, piece_out=tq)
                    tr = report_regions(diag, tq, self.say, "train3")
                    rec["train_region_f2"] = tr["f2"]
                    rs = report_regions(val_pages, pv, self.say, "val")
                    fitness = rs["f2"]
                    rec.update(region_f2=fitness, region_precision=rs["precision"], region_recall=rs["recall"], fitness=fitness)
                if (continuation is not None or stroke_context is not None or hard_pairs
                        or (getattr(c, "gt_only", False) and region is None)
                        or (getattr(c, "protocol", None) or {}).get("train_diag_stems")):
                    # train3 next to val: the train / val gap diagnoses underfit vs overfit every epoch (AGENTS 0.12)
                    t_stems = (getattr(c, "protocol", None) or {}).get("train_diag_stems")
                    if t_stems:
                        by_ts = {p.stem: p for p in train_pages}
                        diag = [by_ts[s] for s in t_stems if s in by_ts][:3]
                    else:
                        diag = sorted(train_pages, key=lambda p: p.stem)[:3]
                    if diag:
                        train_scores = [predict_page(ema.module, p, c.window, device, c.val_batch, 1, amp_dtype) for p in diag]
                        train_rows = per_page(train_scores, [p.label for p in diag], [p.length for p in diag],
                                              [p.stem for p in diag], bst["threshold"])
                        rec["train3_f2"] = round(float(np.mean([r["f2"] for r in train_rows])), 4)
                        val_s = bst["f2"] if getattr(c, "select_by", "stroke") == "object" else fitness
                        self.say(f"Stroke F2 train3 {rec['train3_f2']:.3f} / val {val_s:.3f} @ {bst['threshold']:.2f}")
                if len(val_pages) <= 12:  # small val (dev split): every page, to see which one collapses
                    for pg, sc, row in zip(val_pages, vscores, per_page(vscores, [q.label for q in val_pages],
                                                                         [q.length for q in val_pages],
                                                                         [q.stem for q in val_pages], bst["threshold"])):
                        r05 = prf(*length_counts(sc >= 0.5, pg.label, pg.length))
                        print(val_row(pg.stem.split("_gt")[0][:12], 1, len(pg), float(pg.length[pg.label > 0].sum()),
                                      row["precision"], row["recall"], row["f2"], r05["f2"], bst["threshold"]), flush=True)
                        rec[f"F2:{pg.stem}"] = round(row["f2"], 4)
                # F245 / F249 / F253: Fine-tune convergence guard for select_by=object AND multi-class transfer runs
                # (>= 10 epochs) so early high-LR epochs (like E150 ep5 / E153 ep3) never freeze ahead of converged EMA.
                min_best_ep = int(round(float(getattr(c, "warmup_epochs", 1.0)))) + 2
                if int(c.epochs) >= 10:
                    min_best_ep = max(min_best_ep, int(c.epochs) // (3 if cv is not None else 2))
                warmup_guard = (
                    init is not None
                    and (str(getattr(c, "select_by", "stroke")) == "object" or cv is not None)
                    and int(c.epochs) >= min_best_ep + 3
                    and not hard_pairs
                )
                if warmup_guard and (epoch + 1) == min_best_ep and best_epoch + 1 < min_best_ep:
                    best = -1.0
                save_best = fitness > best
                save_finetuned = False
                if hard_pairs:
                    delta_f2 = fitness - hard_baseline["macro_f2"]
                    delta_recall = bst["recall"] - hard_baseline["recall"]
                    recall_ok = delta_recall >= -MAX_RECALL_DROP
                    passes = bool(epoch_pairs) and delta_f2 >= MIN_F2_GAIN and recall_ok
                    rec.update(delta_macro_f2=delta_f2, delta_recall=delta_recall, hard_pair_goal=passes)
                    self.say(f"GT fixed @{THRESHOLD:.2f}: mean PDF F2 {fitness:.4f} ({delta_f2:+.4f} vs E114), "
                             f"micro R {bst['recall']:.4f} ({delta_recall:+.4f}); "
                             f"pilot gate {'PASS' if passes else 'not met'}")
                    key = (recall_ok, fitness)
                    save_finetuned = bool(epoch_pairs) and key > trained_key
                    save_best = save_best and passes
                if save_best or save_finetuned:
                    checkpoint = {"model": ema.module.state_dict(), "config": ema.module.config, "epoch": epoch,
                                  "threshold": bst["threshold"], "val_f2": bst["f2"], "fitness": fitness,
                                  "feature_names": FEATURE_NAMES, "args": vars(c),
                                  "date": datetime.now().isoformat(timespec="seconds"),
                                  "train_metrics": _train_metrics(bst, at05=at05, fitness=fitness, threshold=bst["threshold"],
                                                                  tta=1, best_epoch=epoch, epochs_trained=epoch + 1, fold=fold)}
                    if save_finetuned:
                        checkpoint["recall_ok"] = recall_ok
                        writer.save(checkpoint, out / "best_finetuned.pt")
                        trained_key, trained_epoch = key, epoch + 1
                        self.say(f"best_finetuned.pt <- epoch {trained_epoch}")
                    if save_best:
                        best, best_epoch = fitness, epoch
                        writer.save(checkpoint, out / "best.pt")
                        self.log(f"best.pt <- epoch {epoch + 1} (val F2 {bst['f2']:.4f} @ {bst['threshold']:.2f}, fitness {best:.4f})")
            from ..gpu import clean_state_dict

            epochs_trained = epoch + 1
            rng = {"rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None} if fixed_schedule else {}
            writer.save({"model": clean_state_dict(model), "ema": ema.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), **rng, "epoch": epoch,
                         "iter": it, "best": best, "best_epoch": best_epoch, "config": model.config, "args": vars(c)}, last)
            history.append(rec)
            if main:
                append_results(out, rec)
                plot_results(out)
            self.log(f"epoch {epoch + 1}: " + json.dumps(rec))
            stop = bool(mae_ratio <= 0 and c.patience and best_epoch >= 0 and epoch - best_epoch >= c.patience)
            if ranks:
                stop = ranks.broadcast(stop)
            if stop:
                self.say(f"Stopping early: no better val score (F2, x class accuracy with a class head) for {c.patience} epochs (best {best:.4f} at epoch "
                         f"{best_epoch + 1}).")
                break
        if hard_pairs:
            chosen = f"epoch {trained_epoch}" if trained_epoch is not None else "none (no successful paired steps)"
            self.say(f"Hard-pair pilot GT gate {'PASS' if best_epoch >= 0 else 'not met'}; "
                     f"best trained checkpoint {chosen}, best.pt epoch {best_epoch + 1}")
        if not main:
            return None
        writer.close()   # every checkpoint of the fold is on disk before finish_fold reads best.pt / last.pt
        # Free training GPU memory (model + EMA + AdamW states + DataLoader workers) before finish_fold runs TTA x8
        set_auto_grad_ckpt(None)
        b = logits = total = parts = vscores = ev = pv = gv = cv = None
        model.zero_grad(set_to_none=True)
        model.to("cpu")
        del ema, opt, scaler, dl, ds, scw, gcw
        if device.type == "cuda":
            import gc

            gc.collect()
            torch.cuda.empty_cache()
        return self.finish_fold(fold, model, [] if mae_ratio > 0 else val_pages, out, device, amp_dtype, best,
                                best_epoch, nparams, epochs_trained, best_finetuned_epoch=trained_epoch)

    def finish_fold(self, fold, model, val_pages, out, device, amp_dtype, best, best_epoch, nparams, epochs_trained=None,
                    best_finetuned_epoch=None):
        import torch

        from ..models import from_config, load_weights

        c = self.cfg
        t_end = time.time()
        result = {"fold": fold, "val": [p.stem for p in val_pages], "params": nparams, "best_f2": best,
                  "best_epoch": best_epoch + 1, "epochs_trained": epochs_trained}
        if getattr(c, "hard_pairs", False):
            result.update(best_finetuned_epoch=best_finetuned_epoch, hard_pair_goal=best_epoch >= 0)
        if not val_pages or not (out / "best.pt").exists():
            (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            return result
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        m = from_config(ck["config"], weights_follow=True)
        load_weights(m, ck["model"])
        m.to(device).eval().requires_grad_(False)
        has_region = getattr(getattr(m, "piece", None), "region", None) is not None
        from ..models.image_branch import fuse_image_branch

        fuse_image_branch(m, channels_last=True)
        has_v68_poly = getattr(m, "poly_head_v68", None) is not None or getattr(m, "poly_head_v69", None) is not None
        # closed-polygon models are used with one view (app, deploy): eight views cost a minute and moved POLY50 by < 0.001
        tta = 8 if c.tta and not (has_v68_poly and "tta" not in (getattr(c, "_explicit", None) or ())) else 1
        has_v67_cls = getattr(m, "obj_refiner_v67", None) is not None and int(getattr(m, "obj_classes", 0)) >= 2
        lscores = [] if getattr(m, "layer_mlp", None) is not None else None
        oscores = [] if (getattr(m, "obj_mlp", None) is not None or has_v67_cls) else None
        hscores_v68 = [] if has_v68_poly else None
        escores = [] if (getattr(m, "edge_mlp", None) is not None or getattr(m, "obj_refiner_v61", None) is not None or getattr(m, "obj_refiner_v62", None) is not None or getattr(m, "obj_refiner_v63", None) is not None or getattr(m, "obj_refiner_v64", None) is not None or getattr(m, "obj_refiner_v65", None) is not None or getattr(m, "obj_refiner_v66", None) is not None or getattr(m, "obj_refiner_v67", None) is not None) else None
        pscores = [] if getattr(m, "piece", None) is not None else None
        gscores = [] if getattr(m, "group_head", None) is not None else None
        cscores = [] if int(getattr(m, "stroke_classes", 1)) > 1 else None
        scores, bst, at05 = evaluate(m, val_pages, c, device, amp_dtype, tta=tta, layer_out=lscores, obj_out=oscores, edge_out=escores,
                                     piece_out=pscores, group_out=gscores, cls_out=cscores, h_out=hscores_v68)
        thr = bst["threshold"]
        ck["threshold"] = thr
        ck["tta"] = tta
        torch.save(ck, out / "best.pt")
        labels = [p.label for p in val_pages]
        lengths = [p.length for p in val_pages]
        stems = [p.stem for p in val_pages]
        result.update({"tta": tta, "threshold": thr, "val_at_threshold": bst, "val_at_0.5": at05,
                       "pages": per_page(scores, labels, lengths, stems, thr),
                       "pages_at_0.5": per_page(scores, labels, lengths, stems, 0.5)})
        objs = {}
        mc_all = None
        if cscores:
            from ..metrics import multiclass_metrics, resolve_class_names

            mc_names = resolve_class_names(int(m.stroke_classes), m.config.get("class_names"))
            mc_all = multiclass_metrics(cscores, labels, lengths, names=mc_names, fg_threshold=float(thr))
            result["multiclass"] = mc_all
            result["multiclass_argmax"] = multiclass_metrics(cscores, labels, lengths, names=mc_names)
            for p, cp in zip(val_pages, cscores):
                objs[f"{p.stem}__cls_prob"] = cp.astype(np.float16)
            self.say(f"\nMulti-class stroke breakdown (thr={thr:.2f}, length-weighted, classes={mc_names}):")
            mrows = [[cname, f"{mc_all['per_class'][cname]['recall']:.3f}", f"{mc_all['per_class'][cname]['precision']:.3f}",
                      f"{mc_all['per_class'][cname]['f2']:.3f}"] for cname in mc_names]
            fg_lbl = f"fg(1..{len(mc_names) - 1})" if len(mc_names) != 3 else "pipe(1+2)"
            mrows.append([fg_lbl, f"{mc_all['pipe']['recall']:.3f}", f"{mc_all['pipe']['precision']:.3f}", f"{mc_all['pipe']['f2']:.3f}"])
            mrows.append(["macro_fg", "", "", f"{mc_all['macro_fg_f2']:.3f}"])
            self.say(table(mrows, ["class", "R", "P", "F2"]))
        if oscores is not None:  # E62 / OpenStroke29 / OpenStroke67: per-shape class probabilities, from the same TTA pass
            if has_v67_cls:
                for p, pc in zip(val_pages, oscores):
                    objs[f"{p.stem}__oprob"] = pc.astype(np.float16)
                if m.config.get("obj_class_names"):
                    objs["__obj_class_names"] = np.array(json.dumps(list(m.config["obj_class_names"])))
            else:
                from ..objects import N_CLASSES
                for p, pc in zip(val_pages, oscores):
                    objs[f"{p.stem}__oprob"] = pc[:, :N_CLASSES].astype(np.float16)
                    objs[f"{p.stem}__ooff"] = pc[:, N_CLASSES:].astype(np.float32)
        if escores:   # OpenStroke30 / F169: same-object logit of every linked stroke pair, as payload shape ids
            for p, s, (e, z) in zip(val_pages, scores, escores):
                e, z = keep_links(s, e, z)
                objs[f"{p.stem}__eij"] = p.index[e].astype(np.int32)
                objs[f"{p.stem}__elog"] = z.astype(np.float16)
        gdecoded = self._decode_groups(m, val_pages, scores, thr, escores, gscores, device) if gscores else None
        if gscores and gdecoded is not None:   # OpenStroke41: per-stroke 8-class probs + full-page cluster ids & 8-class probs
            for p, (_, scls), (inst, cids, cprobs) in zip(val_pages, gscores, gdecoded):
                objs[f"{p.stem}__scls"] = scls.astype(np.float16)
                objs[f"{p.stem}__ginst"] = inst.astype(np.int32)
                objs[f"{p.stem}__gcids"] = cids.astype(np.int32)
                objs[f"{p.stem}__gcprobs"] = cprobs.astype(np.float16)
        if pscores:   # OpenStroke34: piece outputs (npz piece rows; research/probes/piece_object_probe.py builds objects from them)
            for p, q in zip([p for p in val_pages if p.pieces is not None], pscores):
                if "region_id" in q:
                    objs[f"{p.stem}__region_id"] = q["region_id"].astype(np.int32)
                    objs[f"{p.stem}__region_cls"] = q["region_cls"].astype(np.int16)
                objs[f"{p.stem}__pid"] = q["pid"].astype(np.int32)
                objs[f"{p.stem}__pfg"] = q["fg"].astype(np.float16)
                objs[f"{p.stem}__pcls"] = q["cls"].astype(np.float16)
                objs[f"{p.stem}__pe"] = q["pe"].astype(np.int32)
                objs[f"{p.stem}__plink"] = q["plink"].astype(np.float16)
        np.savez_compressed(out / "val_scores.npz", **{s: sc.astype(np.float32) for s, sc in zip(stems, scores)},
                            **{f"{p.stem}__index": p.index for p in val_pages}, **objs,
                            **({f"{s}__layer": ls.astype(np.float32) for s, ls in zip(stems, lscores)} if lscores else {}))
        if getattr(getattr(m, "piece", None), "region", None) is None:
            (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        self.say(f"\nFold {fold + 1} best.pt (epoch {best_epoch + 1}){' + TTA x8' if tta > 1 else ''}, threshold {thr:.2f}")
        rows = [[p["stem"], f"{p['recall']:.3f}", f"{p['precision']:.3f}", f"{p['f2']:.3f}",
                 f"{p['true_length_share']:.1%}", f"{p['pred_length_share']:.1%}"] for p in result["pages"]]
        rows.append(["all", f"{bst['recall']:.3f}", f"{bst['precision']:.3f}", f"{bst['f2']:.3f}", "", ""])
        self.say(table(rows, ["page", "R", "P", "F2", "true", "pred"]))
        if "macro_f2" in bst:
            self.say(f"GT validation mean PDF F2 {bst['macro_f2']:.3f}, worst PDF {bst['worst_f2']:.3f}")
        obj = {}
        if not getattr(c, "gt_only", False) or escores is not None or pscores is not None or gscores is not None or hscores_v68 is not None:
            obj = self.object_report(val_pages, scores, thr, escores, pscores, gdecoded=gdecoded,
                                     oscores_v67=oscores if has_v67_cls else None,
                                     obj_class_names=m.config.get("obj_class_names"),
                                     hscores_v68=hscores_v68, gmodel=m, device=device)
        if getattr(getattr(m, "piece", None), "region", None) is not None:
            from ..region_data import report_regions
            obj["regions"] = report_regions(val_pages, pscores, self.say, "best val", details=True)
            from ..region_data import live_report
            obj["live_regions"] = live_report(m, val_pages, scores, Path(c.data), c.window, c.val_batch, device, amp_dtype, self.say)
        if obj:
            result["objects"] = obj
            (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        best_date = datetime.now().isoformat(timespec="seconds")
        best_tm = _train_metrics(bst, at05=at05, fitness=best if best >= 0 else bst["f2"], threshold=thr, tta=tta,
                                 best_epoch=best_epoch, epochs_trained=epochs_trained, fold=fold,
                                 multiclass=mc_all, objects=obj)
        ck["val_f2"] = float(bst["f2"])
        ck["date"] = best_date
        ck["train_metrics"] = best_tm
        torch.save(ck, out / "best.pt")
        m.to("cpu")
        del m
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        # F249: Auto-evaluate final EMA (last.pt) with TTA when best_epoch != epochs_trained so best vs last is always
        # directly comparable without a manual post-run cell, AND export compact FP16 deploy checkpoints (~35 MB).
        last_pt = out / "last.pt"
        if (last_pt.exists() and epochs_trained and best_epoch + 1 != epochs_trained
                and not getattr(c, "hard_pairs", False)
                and not has_region):
            ck_l = torch.load(last_pt, map_location="cpu", weights_only=False)
            ema_sd = (ck_l.get("ema") or {}).get("module") or ck_l.get("model")
            if ema_sd is not None:
                ml = from_config(ck_l["config"], weights_follow=True)
                load_weights(ml, ema_sd)
                ml.to(device).eval().requires_grad_(False)
                fuse_image_branch(ml, channels_last=True)
                l_has_v67_cls = getattr(ml, "obj_refiner_v67", None) is not None and int(getattr(ml, "obj_classes", 0)) >= 2
                l_os = [] if l_has_v67_cls else None
                l_es = [] if (getattr(ml, "edge_mlp", None) is not None or getattr(ml, "obj_refiner_v61", None) is not None or getattr(ml, "obj_refiner_v62", None) is not None or getattr(ml, "obj_refiner_v63", None) is not None or getattr(ml, "obj_refiner_v64", None) is not None or getattr(ml, "obj_refiner_v65", None) is not None or getattr(ml, "obj_refiner_v66", None) is not None or getattr(ml, "obj_refiner_v67", None) is not None) else None
                l_gs = [] if getattr(ml, "group_head", None) is not None else None
                l_cs = [] if int(getattr(ml, "stroke_classes", 1)) > 1 else None
                l_scores, l_bst, l_at05 = evaluate(ml, val_pages, c, device, amp_dtype, tta=tta,
                                                   obj_out=l_os, edge_out=l_es, group_out=l_gs, cls_out=l_cs)
                l_thr = float(l_bst["threshold"])
                l_objs = {}
                if l_os:
                    for p, pc in zip(val_pages, l_os):
                        l_objs[f"{p.stem}__oprob"] = pc.astype(np.float16)
                    if ml.config.get("obj_class_names"):
                        l_objs["__obj_class_names"] = np.array(json.dumps(list(ml.config["obj_class_names"])))
                if l_cs:
                    for p, cp in zip(val_pages, l_cs):
                        l_objs[f"{p.stem}__cls_prob"] = cp.astype(np.float16)
                if l_es:
                    for p, s, (e, z) in zip(val_pages, l_scores, l_es):
                        e, z = keep_links(s, e, z)
                        l_objs[f"{p.stem}__eij"] = p.index[e].astype(np.int32)
                        l_objs[f"{p.stem}__elog"] = z.astype(np.float16)
                l_gdec = self._decode_groups(ml, val_pages, l_scores, l_thr, l_es, l_gs, device) if l_gs else None
                if l_gs and l_gdec is not None:
                    for p, (_, scls), (inst, cids, cprobs) in zip(val_pages, l_gs, l_gdec):
                        l_objs[f"{p.stem}__scls"] = scls.astype(np.float16)
                        l_objs[f"{p.stem}__ginst"] = inst.astype(np.int32)
                        l_objs[f"{p.stem}__gcids"] = cids.astype(np.int32)
                        l_objs[f"{p.stem}__gcprobs"] = cprobs.astype(np.float16)
                np.savez_compressed(out / "val_scores_last.npz",
                                    **{s: sc.astype(np.float32) for s, sc in zip(stems, l_scores)},
                                    **{f"{p.stem}__index": p.index for p in val_pages}, **l_objs)
                result["last_val"] = {"epoch": epochs_trained, "threshold": l_thr, "val_at_threshold": l_bst, "val_at_0.5": l_at05}
                mc_str = ""
                l_mc = None
                if l_cs:
                    from ..metrics import multiclass_metrics, resolve_class_names

                    l_names = resolve_class_names(int(ml.stroke_classes), ml.config.get("class_names"))
                    l_mc = multiclass_metrics(l_cs, labels, lengths, names=l_names, fg_threshold=l_thr)
                    result["last_val"]["multiclass"] = l_mc
                    mc_str = " | " + " ".join(f"{nm}={l_mc['per_class'][nm]['f2']:.3f}" for nm in l_names[1:]) + f" macro={l_mc['macro_fg_f2']:.3f}"
                ck_l["threshold"] = l_thr
                ck_l["tta"] = tta
                ck_l["val_f2"] = float(l_bst["f2"])
                ck_l["date"] = datetime.now().isoformat(timespec="seconds")
                ck_l["train_metrics"] = _train_metrics(l_bst, at05=l_at05, threshold=l_thr, tta=tta,
                                                       best_epoch=int(epochs_trained) - 1, epochs_trained=epochs_trained,
                                                       fold=fold, multiclass=l_mc)
                torch.save(ck_l, last_pt)
                self.say(f"Fold {fold + 1} last.pt (epoch {epochs_trained}, EMA){' + TTA x8' if tta > 1 else ''}: "
                         f"F2 {l_bst['f2']:.4f} (P {l_bst['precision']:.3f} R {l_bst['recall']:.3f} @ {l_thr:.2f}){mc_str} -> val_scores_last.npz")
                (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
                ml.to("cpu")
                del ml
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
        elif last_pt.exists() and epochs_trained and best_epoch + 1 == epochs_trained:
            ck_l = torch.load(last_pt, map_location="cpu", weights_only=False)
            ck_l["threshold"] = thr
            ck_l["tta"] = tta
            ck_l["val_f2"] = float(bst["f2"])
            ck_l["date"] = best_date
            ck_l["train_metrics"] = best_tm
            torch.save(ck_l, last_pt)
        try:
            from ..strip import strip as _strip_ckpt
            _strip_ckpt(out / "best.pt", out / "best_deploy.pt", half=True)
            if last_pt.exists():
                _strip_ckpt(last_pt, out / "last_deploy.pt", half=True)
        except Exception as exc:
            self.log(f"auto-strip skipped: {exc}")
        # Deploy speed of best_deploy.pt with torch.compile off vs compile=True (GPU only: CPU compile needs a C++
        # compiler and CPU runs are not trained here). Measured here (val pages loaded), printed as the last lines of
        # the run log by openstroke.train; kept in result.json["deploy_speed"] ("log" = the printed lines).
        # F290 (user 2026-12-03): off by default. compile=True gave 1.00-1.03x on E166 / E167 and the two extra passes over the val
        # pages slow the end of every run; OPENSTROKE_SPEED_REPORT=1 turns it back on.
        if (os.environ.get("OPENSTROKE_SPEED_REPORT", "0") == "1" and torch.device(device).type == "cuda"
                and (out / "best_deploy.pt").exists()):
            from ..speed_report import compile_speed_report

            lines: list[str] = []
            speed = compile_speed_report(out / "best_deploy.pt", val_pages, device=device, say=lines.append)
            self.log("\n".join(lines))
            if speed is None and lines:
                speed = {"log": lines}
            elif speed:
                speed["log"] = lines
            if speed:
                result["deploy_speed"] = speed
                (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        if getattr(c, "region_recoverable", False):
            from ..replay_regions import report

            report(Path(c.data), out / "val_scores.npz", say=self.say, folds=Path(c.folds) if c.folds else None)
        if self.poly_pool is not None:
            self.poly_pool.close()
        self.say(f"final validation and files: {dur(time.time() - t_end)}")
        return result

    def _profile_tick(self, prof, step_idx: int, n_steps: int, device):
        """``OPENSTROKE_PROFILE_STEPS=N``: profile optimizer steps 4 .. 3+N of the first epoch (after warm-up / compile)
        and print the ops that take the most GPU (or CPU) time. Off by default; only measures, changes no math."""
        import torch
        from torch.profiler import ProfilerActivity, profile

        if prof is False:
            return prof
        if prof is None and step_idx == 3:
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
            prof = profile(activities=acts, record_shapes=False, with_stack=False)
            prof.__enter__()
            self._prof_t0 = time.perf_counter()
            return prof
        if prof is not None and step_idx == 3 + n_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall = time.perf_counter() - self._prof_t0
            prof.__exit__(None, None, None)
            key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
            self.say(f"profile {n_steps} steps: {wall / n_steps:.2f} s/step wall (sorted by {key})\n"
                     + prof.key_averages().table(sort_by=key, row_limit=25, max_name_column_width=60))
            return False   # done for this run
        return prof

    def _poly_pages(self, model, pages, scores, oscores, hscores, escores, device) -> list[dict | None]:
        """Closed-polygon objects of every page with labelled polygons (None for the others)."""
        has = [bool(getattr(p, "gt_poly68", None)) and len(p.gt_poly68.get("gt_poly_cls", ())) > 0 for p in pages]
        if self.poly_pool is None:
            self.poly_pool = PolyPool()
        return self.poly_pool.run(model, [p if h else None for p, h in zip(pages, has)], scores, oscores, hscores, escores, device)

    @staticmethod
    def _decode_groups(model, val_pages, scores, thr, escores, gscores, device):
        """OpenStroke41: full-page H142 mutex instances + GroupClsHead 8-class probabilities per val page."""
        from ..stroke_groups import stroke_instances

        out = []
        for i, p in enumerate(val_pages):
            if escores and len(escores[i][0]):
                inst = stroke_instances(scores[i], thr, escores[i][0], escores[i][1])
            else:
                inst = np.where(scores[i] >= thr, np.arange(len(scores[i]), dtype=np.int64), -1)
            cids, cprobs = model.group_head.classify_page_clusters(
                gscores[i][0], p, scores[i], thr, escores[i] if escores else None, inst, device
            )
            out.append((inst, cids, cprobs))
        return out

    def epoch_objects(self, val_pages, scores, thr, escores, pscores, rec: dict,
                      gscores=None, gmodel=None, device=None, oscores_v67=None, obj_class_names=None,
                      hscores_v68=None):
        """One line per epoch: object F2 (GT / Viewer) of strokes (CC), H142 mutex (mx), OpenStroke67 dynamic multi-class (cls), OpenStroke68 closed polygons (poly50 / poly75), OpenStroke41 6-class (6cls), and pieces."""
        from .. import object_eval as oe

        suites = []
        has_region_gt = any(getattr(p, "ocls", None) is not None and bool((p.ocls > 0).any()) for p in val_pages)
        show_ge50 = oe.has_micro_objects(val_pages, min_len=50.0)
        if escores is not None or has_region_gt:
            suites.append(
                ("strokes", {p.stem: oe.stroke_counts(p, s, thr, escores[i] if escores else None)
                             for i, (p, s) in enumerate(zip(val_pages, scores))})
            )
            if show_ge50:
                suites.append(
                    ("strokes50", {p.stem: oe.stroke_counts(p, s, thr, escores[i] if escores else None, min_len=50.0)
                                   for i, (p, s) in enumerate(zip(val_pages, scores))})
                )
        if escores:   # one (pairs, logits) per val page; an empty list (no link output) has nothing to decode
            suites.append(
                ("mx", {p.stem: oe.stroke_counts(p, s, thr, escores[i], signed=True)
                        for i, (p, s) in enumerate(zip(val_pages, scores))})
            )
        if oscores_v67:
            suites.append(
                ("cls", {p.stem: oe.object_counts_multiclass(
                    p, scores[i], thr, escores[i] if escores else None, oscores_v67[i], class_names=obj_class_names, signed=True
                ) for i, p in enumerate(val_pages)})
            )
        if hscores_v68 and gmodel is not None and (getattr(gmodel, "poly_head_v68", None) is not None or getattr(gmodel, "poly_head_v69", None) is not None) and obj_class_names:
            from ..poly_brep import csr_to_polygons, eval_poly_v68_counts

            p50_map, p75_map = {}, {}
            for p, res_p in zip(val_pages, self._poly_pages(gmodel, val_pages, scores, oscores_v67, hscores_v68, escores, device)):
                if res_p is None:
                    continue
                gtp = p.gt_poly68
                gp_list = csr_to_polygons(gtp["gt_poly_xy"], gtp["gt_poly_off"])
                c50, c75, _ = eval_poly_v68_counts(
                    res_p["objects"], gp_list, gtp["gt_poly_cls"], gtp.get("gt_poly_any_red"), obj_class_names,
                )
                p50_map[p.stem] = c50
                p75_map[p.stem] = c75
            if p50_map:
                suites.append(("poly50", p50_map))
                suites.append(("poly75", p75_map))
        self._last_gdec = None
        if gscores is not None and gmodel is not None and getattr(gmodel, "group_head", None) is not None:
            dec = self._decode_groups(gmodel, val_pages, scores, thr, escores, gscores, device)
            self._last_gdec = dec   # F288: reused by save_epoch_artifacts (post-processing needs the group decode)
            suites.append(
                ("6cls", {p.stem: oe.group_counts_6class(p, scores[i], thr, *dec[i])
                          for i, p in enumerate(val_pages)})
            )
        suites.append(
            ("pieces", {p.stem: oe.piece_counts(p, q) for p, q in
                        zip([p for p in val_pages if p.pieces is not None], pscores or [])})
        )
        parts = []
        for name, per in suites:
            per = {k: v for k, v in per.items() if v is not None}
            if not per:
                continue
            s = oe.summarize(per, cohort_groups(val_pages))
            sub = [f"{g} {v['f2']:.3f} (P {v['precision']:.2f} R {v['recall']:.2f})"
                   for g, v in s.items() if g != "all"]
            if not sub and "all" in s:
                v = s["all"]
                sub = [f"all {v['f2']:.3f} (P {v['precision']:.2f} R {v['recall']:.2f})"]
            parts.append(f"{name} " + "  ".join(sub))
            rec.update({f"obj_{name}_{g}": v["f2"] for g, v in s.items()})
        if parts:
            print("     objects  " + " | ".join(parts), flush=True)

    def object_report(self, val_pages, scores, thr, escores, pscores, gdecoded=None, oscores_v67=None, obj_class_names=None,
                      hscores_v68=None, gmodel=None, device=None) -> dict:
        """Object F2 from the model alone (openstroke.object_eval), printed in the log so no file has to leave Colab (user 2026-11-19)."""
        from .. import object_eval as oe

        res, by_stroke, by_stroke50, by_mx, by_6cls, by_cls, by_poly50, by_poly75, by_piece, by_lines = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        show_ge50 = oe.has_micro_objects(val_pages, min_len=50.0)
        cls_gt, cls_vw = {}, {}
        v67_cls_gt, v67_cls_vw = {}, {}
        v68_cls_gt, v68_cls_vw = {}, {}
        poly_res = None
        npz_by_stem: dict[str, Path] = {}
        data_dir = Path(self.cfg.data) if getattr(self.cfg, "data", None) else None
        if data_dir is not None and any(getattr(p, "mode", "hvac") in ("fire", "plumbing") for p in val_pages):
            mf = data_dir / "manifest.json"
            if mf.exists():
                try:
                    for rec in json.loads(mf.read_text(encoding="utf-8")).get("records", []):
                        if rec.get("stem") and rec.get("npz"):
                            npz_by_stem[rec["stem"]] = data_dir / rec["npz"]
                except Exception:
                    pass
        for i, p in enumerate(val_pages):
            c = oe.stroke_counts(p, scores[i], thr, escores[i] if escores else None)
            if c is not None:
                by_stroke[p.stem] = c
            if show_ge50:
                c50 = oe.stroke_counts(p, scores[i], thr, escores[i] if escores else None, min_len=50.0)
                if c50 is not None:
                    by_stroke50[p.stem] = c50
            if escores:
                cm = oe.stroke_counts(p, scores[i], thr, escores[i], signed=True)
                if cm is not None:
                    by_mx[p.stem] = cm
            if gdecoded is not None:
                bc = cls_vw if oe.group_of(p.stem) == "Viewer" else cls_gt
                c6 = oe.group_counts_6class(p, scores[i], thr, *gdecoded[i], by_class=bc)
                if c6 is not None:
                    by_6cls[p.stem] = c6
            if oscores_v67 is not None:
                bc67 = v67_cls_vw if oe.group_of(p.stem) == "Viewer" else v67_cls_gt
                c67 = oe.object_counts_multiclass(
                    p, scores[i], thr, escores[i] if escores else None, oscores_v67[i],
                    class_names=obj_class_names, by_class=bc67, signed=True,
                )
                if c67 is not None:
                    by_cls[p.stem] = c67
            if hscores_v68 is not None and gmodel is not None and (getattr(gmodel, "poly_head_v68", None) is not None or getattr(gmodel, "poly_head_v69", None) is not None) and obj_class_names:
                gtp = getattr(p, "gt_poly68", None)
                if gtp and len(gtp.get("gt_poly_cls", ())):
                    from ..poly_brep import csr_to_polygons, eval_poly_v68_counts

                    bc68 = v68_cls_vw if oe.group_of(p.stem) == "Viewer" else v68_cls_gt
                    if poly_res is None:
                        poly_res = self._poly_pages(gmodel, val_pages, scores, oscores_v67, hscores_v68, escores, device)
                    res_p = poly_res[i]
                    gp_list = csr_to_polygons(gtp["gt_poly_xy"], gtp["gt_poly_off"])
                    c50, c75, _ = eval_poly_v68_counts(
                        res_p["objects"], gp_list, gtp["gt_poly_cls"], gtp.get("gt_poly_any_red"), obj_class_names, by_class=bc68,
                    )
                    by_poly50[p.stem] = c50
                    by_poly75[p.stem] = c75
            if getattr(p, "mode", "hvac") in ("fire", "plumbing"):
                npzp = npz_by_stem.get(p.stem) or (data_dir / f"{p.stem}.npz" if data_dir is not None else None)
                if npzp is not None:
                    cl = oe.thin_line_counts(p, scores[i], thr, npzp)
                    if cl is not None:
                        by_lines[p.stem] = cl
        if pscores:
            for p, q in zip([p for p in val_pages if p.pieces is not None], pscores):
                c = oe.piece_counts(p, q)
                if c is not None:
                    by_piece[p.stem] = c
        poly_tag = "OpenStroke69" if (gmodel is not None and getattr(gmodel, "poly_head_v69", None) is not None) else "OpenStroke68"
        poly_head_tag = "PolyBRepHeadV69" if poly_tag == "OpenStroke69" else "PolyBRepHeadV68"
        for name, per_page, what in (
                ("strokes", by_stroke, f"strokes p >= {thr:.2f} joined by same-object links >= {oe.LINK}, matched without class"),
                ("strokes50", by_stroke50, f"real objects >= 50 pt (strokes p >= {thr:.2f}, links >= {oe.LINK}, excluding <50pt micro-stubs)"),
                ("mx", by_mx, f"strokes p >= {thr:.2f} grouped by H142 signed mutex partition, matched without class"),
                ("6cls", by_6cls, f"OpenStroke41 end-to-end 6-class objects (H142 mutex + GroupClsHead, FP rejected), matched WITH class"),
                ("cls", by_cls, f"OpenStroke67 dynamic multi-class objects (H142 mutex + obj_cls_head_v67, other rejected), matched WITH class"),
                ("poly50", by_poly50, f"{poly_tag} closed-polygon objects ({poly_head_tag}, 0 HGB, shared flanges preserved), polygon IoU >= 0.50 WITH class"),
                ("poly75", by_poly75, f"{poly_tag} closed-polygon objects ({poly_head_tag}, 0 HGB, shared flanges preserved), polygon IoU >= 0.75 WITH class"),
                ("pieces", by_piece, f"pieces p >= {oe.PIECE_THR} joined by links >= {oe.LINK} within one predicted class, matched with class "
                                     "on GT pages")):
            if not per_page:
                continue
            s = oe.summarize(per_page, cohort_groups(val_pages))
            res[name] = {"groups": s, "pages": {k: [int(x) for x in v] for k, v in per_page.items()}}
            self.say(f"\nObject F2 ({name}): {what}; IoU >= {oe.MATCH_IOU} on length, model only (no AI_Takeoff logic)")
            rows = [[g, v["pages"], f"{v['recall']:.3f}", f"{v['precision']:.3f}", f"{v['f2']:.3f}", v["matched"], v["predicted"], v["gt"]]
                    for g, v in s.items()]
            rows += [[k, "", f"{oe.f2(v)[2]:.3f}", f"{oe.f2(v)[1]:.3f}", f"{oe.f2(v)[0]:.3f}", int(v[0]), int(v[1]), int(v[2])]
                     for k, v in sorted(per_page.items(), key=lambda kv: oe.f2(kv[1])[0])]
            self.say(table(rows, ["group / page", "pages", "R", "P", "F2", "match", "pred", "gt"]))
            for g, v in s.items():
                self.say(f"OBJECTS {name} {g}: F2 {v['f2']:.3f} P {v['precision']:.3f} R {v['recall']:.3f}")
        if by_6cls:
            res["6cls"]["per_class"] = {}
            for gname, bc in (("GT", cls_gt), ("Viewer", cls_vw)):
                if not bc:
                    continue
                crows = []
                res["6cls"]["per_class"][gname] = {}
                for cname, cnt in bc.items():
                    f, pr, rc = oe.f2(cnt)
                    res["6cls"]["per_class"][gname][cname] = {
                        "f2": round(f, 4), "precision": round(pr, 4), "recall": round(rc, 4),
                        "matched": int(cnt[0]), "predicted": int(cnt[1]), "gt": int(cnt[2]),
                    }
                    crows.append([cname, f"{rc:.3f}", f"{pr:.3f}", f"{f:.3f}", int(cnt[0]), int(cnt[1]), int(cnt[2])])
                self.say(f"\nOpenStroke41 6-class breakdown ({gname}, model only):")
                self.say(table(crows, ["class", "R", "P", "F2", "match", "pred", "gt"]))
        if by_cls:
            res["cls"]["per_class"] = {}
            for gname, bc in (("GT", v67_cls_gt), ("Viewer", v67_cls_vw)):
                if not bc:
                    continue
                crows = []
                res["cls"]["per_class"][gname] = {}
                for cname, cnt in bc.items():
                    f, pr, rc = oe.f2(cnt)
                    res["cls"]["per_class"][gname][cname] = {
                        "f2": round(f, 4), "precision": round(pr, 4), "recall": round(rc, 4),
                        "matched": int(cnt[0]), "predicted": int(cnt[1]), "gt": int(cnt[2]),
                    }
                    crows.append([cname, f"{rc:.3f}", f"{pr:.3f}", f"{f:.3f}", int(cnt[0]), int(cnt[1]), int(cnt[2])])
                self.say(f"\nOpenStroke67 dynamic multi-class breakdown ({gname}, model only):")
                self.say(table(crows, ["class", "R", "P", "F2", "match", "pred", "gt"]))
        if by_poly50:
            res["poly50"]["per_class"] = {}
            for gname, bc in (("GT", v68_cls_gt), ("Viewer", v68_cls_vw)):
                if not bc:
                    continue
                crows = []
                res["poly50"]["per_class"][gname] = {}
                for cname, cnt in bc.items():
                    f, pr, rc = oe.f2(cnt)
                    res["poly50"]["per_class"][gname][cname] = {
                        "f2": round(f, 4), "precision": round(pr, 4), "recall": round(rc, 4),
                        "matched": int(cnt[0]), "predicted": int(cnt[1]), "gt": int(cnt[2]),
                    }
                    crows.append([cname, f"{rc:.3f}", f"{pr:.3f}", f"{f:.3f}", int(cnt[0]), int(cnt[1]), int(cnt[2])])
                self.say(f"\n{poly_tag} closed-polygon POLY50 breakdown ({gname}, 0 HGB, model only):")
                self.say(table(crows, ["class", "R", "P", "F2", "match", "pred", "gt"]))
        if by_lines:
            s = oe.summarize_lines(by_lines, cohort_groups(val_pages))
            res["lines"] = {"groups": s, "pages": {k: [round(float(x), 1) for x in v] for k, v in by_lines.items()}}
            self.say(f"\nObject F2 (lines): line_decoder.decode_lines on strokes p >= {thr:.2f} vs GT decoded lines "
                     "(collinear pipe-length F2, 0 layers, no AI_Takeoff logic)")
            lrows = [[g, v["pages"], f"{v['recall']:.3f}", f"{v['precision']:.3f}", f"{v['f2']:.3f}",
                      f"{v['pred_len']:.0f}", f"{v['gt_len']:.0f}"] for g, v in s.items()]
            lrows += [[k, "", f"{oe.line_f2(v)[2]:.3f}", f"{oe.line_f2(v)[1]:.3f}", f"{oe.line_f2(v)[0]:.3f}",
                       f"{v[2]:.0f}", f"{v[3]:.0f}"]
                      for k, v in sorted(by_lines.items(), key=lambda kv: oe.line_f2(kv[1])[0])]
            self.say(table(lrows, ["group / page", "pages", "R", "P", "F2", "pred_pt", "gt_pt"]))
            for g, v in s.items():
                self.say(f"OBJECTS lines {g}: F2 {v['f2']:.3f} P {v['precision']:.3f} R {v['recall']:.3f}")
        if by_piece:   # which step loses objects: one model output at a time replaced by its label (scoring only)
            pp = [(p, q) for p, q in zip([p for p in val_pages if p.pieces is not None], pscores)]
            rows, diag = [], {}
            for arm, kw in oe.PIECE_DIAG:
                per = {p.stem: c for p, q in pp if (c := oe.piece_counts(p, q, **kw)) is not None}
                s = oe.summarize(per)
                diag[arm] = s
                rows.append([arm] + [f"{s[g]['f2']:.3f} (P {s[g]['precision']:.2f} R {s[g]['recall']:.2f}, {s[g]['predicted']}/{s[g]['gt']})"
                                     if g in s else "" for g in ("GT", "Viewer")])
            res["pieces"]["diagnosis"] = diag
            self.say("\nPieces diagnosis (labels replace one model output at a time; for reading only, not a result)")
            self.say(table(rows, ["arm", "GT F2 (P R, pred/gt)", "Viewer F2 (P R, pred/gt)"]))
        return res


def summarize(results: dict[int, dict], pages: dict[str, Page], out: Path, say) -> dict:
    """Micro over every fold's validation pages (each at its fold's threshold, and at 0.5)."""

    summary = {}
    for key, thr_of in (("at_fold_threshold", lambda r: r["threshold"]), ("at_0.5", lambda r: 0.5)):
        acc: dict[str, list[float]] = {}
        for f, r in results.items():
            fo = out / f"fold{f}"
            if "threshold" not in r or not (fo / "val_scores.npz").exists():
                continue
            z = np.load(fo / "val_scores.npz")
            for s in r["val"]:
                p = pages[s]
                tp, fp, fn = length_counts(z[s] >= thr_of(r), p.label, p.length)
                for k in dict.fromkeys(("all", p.mode, page_cohort(p.mode, p.stem))):
                    a = acc.setdefault(k, [0.0, 0.0, 0.0])
                    a[0] += tp
                    a[1] += fp
                    a[2] += fn
        summary[key] = {k: prf(*v) for k, v in acc.items()}
    rows = []
    for f, r in sorted(results.items()):
        if "val_at_threshold" in r:
            v = r["val_at_threshold"]
            rows.append([f"fold {f + 1}", len(r["val"]), r["best_epoch"], f"{r['threshold']:.2f}", f"{v['recall']:.3f}",
                         f"{v['precision']:.3f}", f"{v['f2']:.3f}"])
    for k, v in summary.get("at_fold_threshold", {}).items():
        rows.append([k, "", "", "", f"{v['recall']:.3f}", f"{v['precision']:.3f}", f"{v['f2']:.3f}"])
    if not rows:  # a pretraining run (E19) scores nothing
        say("\nno scored validation (pretraining run: fine-tune it with model=<this run folder>)")
        return summary
    say("\nCross-validation summary (micro over every fold's val pages, length-weighted)")
    say(table(rows, ["", "pages", "best_ep", "thr", "R", "P", "F2"]))
    for k, v in summary.get("at_0.5", {}).items():
        say(f"SUMMARY at_0.5 {k}: R {v['recall']:.3f} P {v['precision']:.3f} F2 {v['f2']:.3f}")
    for k, v in summary.get("at_fold_threshold", {}).items():
        say(f"SUMMARY {k}: R {v['recall']:.3f} P {v['precision']:.3f} F2 {v['f2']:.3f}")
    worst = sorted((p for r in results.values() for p in r.get("pages", [])), key=lambda p: p["f2"])
    if worst:
        say("Pages by F2 (worst first):")
        say(table([[p["stem"], pages[p["stem"]].mode, f"{p['recall']:.3f}", f"{p['precision']:.3f}", f"{p['f2']:.3f}",
                    f"{p['true_length_share']:.1%}", f"{p['pred_length_share']:.1%}"] for p in worst],
                  ["page", "mode", "R", "P", "F2", "true", "pred"]))
    return summary
