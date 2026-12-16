"""Background checkpoint writes for the trainer (same bytes on disk, the GPU does not wait for Drive / disk).

Each save takes a CPU snapshot first (on the training thread, so later optimizer steps cannot change what is written), then one
worker thread pickles and writes it to ``<path>.tmp`` and renames it over ``path`` (a crash never leaves a half-written
``last.pt`` / ``best.pt``). Writes run in submission order; ``wait()`` blocks until all are on disk and re-raises the first
error. The trainer calls ``wait()`` before anything reads these files (finish_fold, the end of the fold)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path


def cpu_snapshot(obj):
    """Deep copy of ``obj`` with every tensor detached and copied to CPU memory (dicts / lists / tuples recursed, other values
    kept). Copies even CPU tensors, so in-place updates after the call never reach the snapshot."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        out = type(obj)((k, cpu_snapshot(v)) for k, v in obj.items())
        meta = getattr(obj, "_metadata", None)   # nn.Module.state_dict() keeps per-module versions here (load_state_dict reads it)
        if meta is not None:
            out._metadata = type(meta)((k, dict(v)) for k, v in meta.items())
        return out
    if isinstance(obj, list):
        return [cpu_snapshot(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_snapshot(v) for v in obj)
    return obj


def atomic_torch_save(obj, path) -> None:
    """``torch.save`` to ``<path>.tmp`` then rename over ``path``."""
    import torch

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class AsyncWriter:
    """One background writer thread. ``enabled=False`` runs every job inline (identical behaviour, for tests / debugging)."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt") if self.enabled else None
        self._pending: list[Future] = []

    def submit(self, fn, *args, **kwargs) -> None:
        if self._ex is None:
            fn(*args, **kwargs)
            return
        self._pending = [f for f in self._pending if not f.done() or f.exception() is not None]
        self._pending.append(self._ex.submit(fn, *args, **kwargs))

    def save(self, obj, path) -> None:
        """Snapshot ``obj`` to CPU now, write it atomically in the background."""
        self.submit(atomic_torch_save, cpu_snapshot(obj), path)

    def wait(self) -> None:
        pending, self._pending = self._pending, []
        err = None
        for f in pending:
            try:
                f.result()
            except BaseException as e:  # noqa: BLE001 - re-raised below after every write finished
                err = err or e
        if err is not None:
            raise err

    def close(self) -> None:
        try:
            self.wait()
        finally:
            if self._ex is not None:
                self._ex.shutdown(wait=True)
                self._ex = None
