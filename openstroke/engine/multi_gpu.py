"""Training on several GPUs of one machine (Kaggle T4 x2, workstations): one process per GPU, averaged gradients.

``openstroke train`` uses every identical GPU it sees; ``device=0`` keeps one, ``device=0,1`` names them. ``batch`` is the number of
windows per forward pass over all GPUs, so the optimizer step sees the same windows, learning rate and schedule as on one GPU.

Why not ``DistributedDataParallel``: the losses read sub-modules and tensors kept on the model outside ``forward``, which its hooks do not
follow. Here every process runs the ordinary training loop on its share of the windows and the gradients are averaged once per step.
Rank 0 is the calling process: it alone validates, logs and writes checkpoints. The other ranks are forked before CUDA starts, so the
pages are held in memory once; where fork is not possible they are spawned with a copy.
"""

from __future__ import annotations

import copy
import os
import socket
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

TIMEOUT = timedelta(hours=6)   # the other ranks wait in a collective while rank 0 validates


def train_devices(cfg) -> list[int]:
    """GPU indices to train on. ``auto`` / ``cuda``: all visible GPUs of the same model; one index per entry of ``0,1``."""
    import torch

    dev = str(getattr(cfg, "device", "auto")).strip().lower()
    if dev in ("cpu", "mps") or getattr(cfg, "child", None) is not None or int(getattr(cfg, "parallel", 1) or 1) > 1:
        return []
    n = torch.cuda.device_count()
    if "," in dev:
        ids = [int(x.replace("cuda:", "")) for x in dev.split(",") if x.strip()]
        if len(set(ids)) != len(ids) or any(i < 0 or i >= n for i in ids):
            raise ValueError(f"device={dev}: this machine has {n} GPU(s)")
        return ids
    return list(range(n)) if dev in ("auto", "cuda", "", "none") else []


def gpu_models() -> list[str]:
    """Name and memory of every visible GPU, asked in another process: reading them starts CUDA, which rules out a fork here."""
    import subprocess

    code = ("import torch\nfor i in range(torch.cuda.device_count()):\n"
            "    p = torch.cuda.get_device_properties(i); print(p.name, p.total_memory >> 30)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    return r.stdout.split("\n")[:-1]


def unsupported(cfg) -> str | None:
    """Pilot recipes whose loop keeps per-process state that is not shared between ranks."""
    for key in ("hard_pairs", "continuation", "region_recoverable", "region_head"):
        if getattr(cfg, key, False) not in (False, None, "", "false", 0):
            return key
    return None


def usable_world(batch: int, n_gpu: int) -> int:
    """Largest number of ranks <= ``n_gpu`` that splits ``batch`` evenly (every rank must do the same number of passes)."""
    return next(w for w in range(max(1, min(int(n_gpu), int(batch))), 0, -1) if int(batch) % w == 0)


def rank_indices(n_items: int, micro: int, rank: int, world: int) -> list[int]:
    """Dataset items of ``rank``: micro-batches are dealt in turn, so the ranks together see the items of one GPU, step by step."""
    return [i for i in range(n_items) if (i // micro) % world == rank]


class NullWriter:
    """Checkpoint writer of the ranks that must not touch the run folder."""

    def save(self, *a, **k):
        pass

    submit = close = wait = save


class Ranks:
    """Collectives of one training process."""

    def __init__(self, rank: int, world: int):
        self.rank, self.world = rank, world

    @property
    def main(self) -> bool:
        return self.rank == 0

    def broadcast(self, value):
        """A small Python value of rank 0, on every rank."""
        import torch.distributed as dist

        box = [value]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def sync_model(self, model) -> None:
        import torch
        import torch.distributed as dist

        with torch.no_grad():
            for t in (*model.parameters(), *model.buffers()):
                dist.broadcast(t.data, src=0)

    def average_grads(self, params, ok):
        """Mean of the (already unscaled) gradients over the ranks, in place. ``ok``: 0-d bool tensor of this rank.
        -> 0-d bool tensor, true when every rank was ok. A gradient missing on one rank counts as zero there; missing on all, it stays
        ``None`` so the optimizer skips the parameter as on one GPU."""
        import torch
        import torch.distributed as dist

        params = [p for p in params if p.requires_grad]
        have = torch.tensor([p.grad is not None for p in params], dtype=torch.float32, device=ok.device)
        flags = torch.cat([ok.reshape(1).float(), have])
        dist.all_reduce(flags)
        used = [p for p, k in zip(params, (flags[1:] > 0).tolist()) if k]
        by_type: dict = {}
        for p in used:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            by_type.setdefault(p.grad.dtype, []).append(p.grad)
        for grads in by_type.values():
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat)
            flat /= self.world
            at = 0
            for g in grads:
                g.copy_(flat[at:at + g.numel()].view_as(g))
                at += g.numel()
        return flags[0] == self.world

    def reduce_epoch(self, sums: dict, shapes: int, mem_gb: float, device) -> tuple[dict, int, float]:
        """Epoch report over all ranks: mean of the loss sums, total shapes, highest memory."""
        import torch
        import torch.distributed as dist

        keys = sorted(sums)
        t = torch.tensor([*(sums[k] for k in keys), float(shapes)], dtype=torch.float64, device=device)
        m = torch.tensor([mem_gb], dtype=torch.float64, device=device)
        dist.all_reduce(t)
        dist.all_reduce(m, op=dist.ReduceOp.MAX)
        v = t.tolist()
        return {k: x / self.world for k, x in zip(keys, v)}, int(v[-1]), float(m.item())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_group(rank: int, world: int, port: int, backend: str) -> None:
    import torch.distributed as dist

    if os.name == "nt":
        os.environ.setdefault("USE_LIBUV", "0")   # the Windows wheels are built without it
    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world, timeout=TIMEOUT)


def _rank_main(rank, world, port, backend, device, cfg, pdf_by_stem, fold_args, log_path, conn, parent) -> None:
    """Body of ranks 1..world-1: the ordinary fold on this rank's share of the windows, output to its own log file."""
    import torch

    if backend == "nccl" and torch.cuda._is_in_bad_fork():
        conn.send("cuda was started before the fork")
        return
    conn.send("ok")
    conn.close()
    log = open(log_path, "w", encoding="utf-8", buffering=1)   # noqa: SIM115 - lives as long as the process
    sys.stdout = sys.stderr = log

    def follow_parent():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=follow_parent, daemon=True).start()
    from .trainer import Trainer

    try:
        torch.set_num_threads(1)   # as DataLoader workers: an OpenMP pool does not survive a fork
        if backend == "nccl":
            torch.cuda.set_device(torch.device(device))
        _init_group(rank, world, port, backend)
        cfg = copy.copy(cfg)
        cfg.device = device
        tr = Trainer(cfg, print, print, pdf_by_stem=pdf_by_stem)
        tr.ranks = Ranks(rank, world)
        tr._run_fold(*fold_args)
        torch.distributed.destroy_process_group()
    except BaseException:
        import traceback

        traceback.print_exc()
        log.flush()
        os._exit(1)


class RankGroup:
    """Rank 0's side: starts the other ranks, watches them, and ends them with the fold."""

    def __init__(self, procs, logs, ranks):
        self.procs, self.logs, self.ranks = procs, logs, ranks
        self._done = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while not self._done.wait(2):
            for p, log in zip(self.procs, self.logs):
                if p.exitcode not in (None, 0):   # rank 0 would wait for it in the next collective
                    tail = "\n".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
                    print(f"\nERROR: the training process of another GPU stopped (exit {p.exitcode}), {log}:\n{tail}", flush=True)
                    os._exit(1)

    def close(self, failed: bool) -> None:
        import torch.distributed as dist

        self._done.set()
        for p in self.procs:
            if failed:
                p.terminate()
            p.join(60)
            if p.is_alive():
                p.kill()
                p.join()
        if dist.is_initialized():
            dist.destroy_process_group()


def start(trainer, devices: list[str], fold_args: tuple, out: Path) -> RankGroup:
    """Start ranks 1.. on ``devices[1:]`` and join the group as rank 0. ``fold_args``: arguments of ``Trainer._run_fold``."""
    import multiprocessing as mp

    import torch

    world, port = len(devices), _free_port()
    backend = "nccl" if devices[0].startswith("cuda") else "gloo"
    cfg = copy.copy(trainer.cfg)
    cfg.steps = trainer._steps_req   # a previous fold replaced "auto" by its own number
    out.mkdir(parents=True, exist_ok=True)
    fold, n_folds, train_pages, _, run_out, init = fold_args
    args = (fold, n_folds, train_pages, [], run_out, init)   # no val pages: only rank 0 validates
    logs = [out / f"gpu{r}.log" for r in range(1, world)]
    methods = [m for m in ("fork", "spawn") if m in mp.get_all_start_methods()]
    why = None
    for method in methods:
        ctx = mp.get_context(method)
        procs, ready = [], []
        for r in range(1, world):
            mine, theirs = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_rank_main, args=(r, world, port, backend, devices[r], cfg, trainer.pdf_by_stem, args,
                                                     str(logs[r - 1]), theirs, os.getpid()))
            p.start()
            theirs.close()
            procs.append(p)
            ready.append(mine)
        said = []
        for c in ready:
            try:
                said.append(c.recv())
            except EOFError:
                said.append("the process ended while starting")
        if all(s == "ok" for s in said):
            break
        why = next(s for s in said if s != "ok")
        for p in procs:
            p.terminate()
            p.join()
    else:
        raise RuntimeError(f"could not start a training process per GPU: {why}")
    if backend == "nccl":
        torch.cuda.set_device(torch.device(devices[0]))
    group = RankGroup(procs, logs, Ranks(0, world))
    _init_group(0, world, port, backend)
    return group
