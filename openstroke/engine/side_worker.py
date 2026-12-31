"""One helper process that runs a pure-CPU function beside the caller (geometry is Python code: threads would share one core).

Started as ``python -m openstroke.engine.side_worker`` and fed through pipes, so user scripts need no ``if __name__ == "__main__"`` guard
and a CUDA process is never forked. The first caller does not wait for it to start: ``submit`` returns None until the helper is ready, and
after any failure, and the caller then does the work itself. ``OPENSTROKE_SIDE_WORKER=0`` turns it off."""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
import importlib
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time

ENV = "OPENSTROKE_SIDE_WORKER"
POOL_ENV = "OPENSTROKE_TILE_WORKERS"
MIN_CPUS = 3


def _write(f, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(data)))
    f.write(data)
    f.flush()


def _read(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError
    return pickle.loads(f.read(struct.unpack("<Q", head)[0]))


def cpus(root: str = "/sys/fs/cgroup") -> int:
    """CPU threads this process may use: the machine's, its affinity mask, and the CPU limit of its container (``docker run --cpus``)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):      # cgroup v2, v1
        try:
            quota, period = " ".join(open(os.path.join(root, f), encoding="ascii").read() for f in files).split()[:2]
            if quota != "max" and int(quota) > 0:
                n = min(n, max(1, round(int(quota) / int(period))))
            break
        except (OSError, ValueError):
            continue
    return n


def free_ram_gb() -> float | None:
    """Memory this process and its children may still take (None when unknown); the limit of a container counts."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]

            st = Status(size=ctypes.sizeof(Status))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.b / 2**30                                  # ullAvailPhys
        free = next(int(ln.split()[1]) for ln in open("/proc/meminfo", encoding="ascii") if ln.startswith("MemAvailable")) / 2**20
        try:
            top, now, stat = (open(f"/sys/fs/cgroup/memory.{k}", encoding="ascii").read().strip() for k in ("max", "current", "stat"))
            if top != "max":
                files = dict(ln.split() for ln in stat.splitlines())      # files read before count as used, but the system gives them back
                cached = int(files.get("inactive_file", 0)) + int(files.get("active_file", 0))
                free = min(free, (int(top) - int(now) + cached) / 2**30)
        except (OSError, ValueError):
            pass
        return free
    except Exception:  # noqa: BLE001
        return None


class SideWorker:
    def __init__(self):
        self.lock, self.proc, self.ready, self.dead = threading.Lock(), None, False, False

    def _start(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])), "CUDA_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "1", ENV: "0"}
        self.proc = subprocess.Popen([sys.executable, "-m", __name__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        atexit.register(self.close)

        def wait():
            try:
                self.ready = _read(self.proc.stdout) == "ready"
            except Exception:  # noqa: BLE001
                self._lost("did not start")

        threading.Thread(target=wait, daemon=True).start()

    def submit(self, func: str, *args, **kw):
        """Run ``"module:function"`` in the helper; returns ``get() -> result`` or None when the caller has to do it."""
        if self.dead or os.environ.get(ENV, "1") == "0" or getattr(sys, "frozen", False) or cpus() < MIN_CPUS:
            return None
        if not self.lock.acquire(blocking=False):      # busy with another page
            return None
        try:
            if self.proc is None:
                self._start()
            if not self.ready:
                self.lock.release()
                return None
            _write(self.proc.stdin, (func, args, kw))
        except Exception:  # noqa: BLE001
            self._lost("stopped")
            self.lock.release()
            return None

        def get():
            try:
                ok, value = _read(self.proc.stdout)
            except Exception as exc:  # noqa: BLE001
                self._lost("stopped")
                raise RuntimeError("the helper process stopped") from exc
            finally:
                self.lock.release()
            if not ok:
                raise RuntimeError(value)
            return value

        return get

    def _lost(self, how: str) -> None:
        if not self.dead:            # not after close()
            from .. import log

            log.warn(f"the helper process for closed polygons {how}: one CPU core from now on, slower on dense pages")
        self.close()

    def close(self) -> None:
        self.dead, self.ready = True, False
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()


SIDE = SideWorker()


class _PoolProc:
    """One persistent torch-free subprocess worker owned by ``SideWorkerPool``."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.ready = threading.Event()
        self.dead = False
        self._start()

    def _start(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENSTROKE_GEOM_THREADS": "1",
            ENV: "0",
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-m", __name__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def _wait_ready() -> None:
            try:
                if _read(self.proc.stdout) == "ready":
                    self.ready.set()
                else:
                    self.close()
            except Exception:  # noqa: BLE001
                self.close()

        threading.Thread(target=_wait_ready, daemon=True).start()

    def call(self, func: str, args: tuple, kw: dict, ready_timeout: float = 15.0):
        if self.dead or not self.ready.wait(timeout=ready_timeout) or self.proc is None:
            self.close()
            raise RuntimeError("tile worker did not become ready")
        try:
            _write(self.proc.stdin, (func, args, kw))
            ok, value = _read(self.proc.stdout)
        except Exception as exc:  # noqa: BLE001
            self.close()
            raise RuntimeError("tile worker stopped") from exc
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self) -> None:
        self.dead = True
        self.ready.set()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass


class SideWorkerPool:
    """Reusable pool of torch-free subprocesses for true multi-core CPU geometry (no GIL, no CUDA fork).

    Starts lazily only when tiled inference runs, so normal single-pass pages spawn zero extra processes.
    Controlled by ``OPENSTROKE_TILE_WORKERS`` (default: ``min(4, max(1, cpus() - 1))``; set ``0`` or ``1``
    to disable and run inline).
    """

    def __init__(self, max_workers: int = 4) -> None:
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._procs: list[_PoolProc] = []
        self._idle: queue.Queue[_PoolProc] = queue.Queue()
        self._io_exec: ThreadPoolExecutor | None = None
        self._closed = False

    def target_workers(self) -> int:
        if self._closed or getattr(sys, "frozen", False):
            return 1
        raw = os.environ.get(POOL_ENV, "").strip()
        if raw:
            try:
                return max(1, min(8, int(raw)))
            except ValueError:
                pass
        if os.environ.get(ENV, "1") == "0":
            return 1
        avail = cpus()
        if avail < MIN_CPUS:
            return 1
        return min(self._max_workers, max(1, avail - 1))

    def _ensure_started(self, n_needed: int) -> int:
        target = min(self.target_workers(), max(1, int(n_needed)))
        if target < 2:
            return 0
        with self._lock:
            if self._closed:
                return 0
            if not self._procs:
                atexit.register(self.close)
            while len(self._procs) < target:
                w = _PoolProc()
                self._procs.append(w)
                self._idle.put(w)
            if self._io_exec is None:
                self._io_exec = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="os-tile-io")
            return len(self._procs)

    def submit(self, func: str, *args, fallback=None, n_workers: int | None = None, **kw) -> Future:
        """Dispatch ``"module:function"`` to an idle subprocess; falls back inline if pool is disabled/broken."""
        n_active = self._ensure_started(self._max_workers if n_workers is None else n_workers)
        if n_active < 2 or self._io_exec is None:
            fut: Future = Future()
            try:
                fut.set_result(self._run_inline(func, args, kw, fallback))
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)
            return fut

        def _dispatch():
            worker = self._idle.get()
            try:
                if worker.dead:
                    return self._run_inline(func, args, kw, fallback)
                return worker.call(func, args, kw)
            except Exception:  # noqa: BLE001
                return self._run_inline(func, args, kw, fallback)
            finally:
                if not worker.dead and not self._closed:
                    self._idle.put(worker)

        return self._io_exec.submit(_dispatch)

    def map_jobs(self, func: str, items: list[tuple[tuple, dict]], fallback=None) -> list:
        """Run ``func`` across ``items`` in parallel (up to ``target_workers`` subprocesses) in input order."""
        if len(items) < 2 or self._ensure_started(len(items)) < 2:
            return [self._run_inline(func, args, kw, fallback) for args, kw in items]
        futs = [self.submit(func, *args, fallback=fallback, **kw) for args, kw in items]
        return [f.result() for f in futs]

    @staticmethod
    def _run_inline(func: str, args: tuple, kw: dict, fallback=None):
        if fallback is not None:
            return fallback(*args, **kw)
        mod, name = func.split(":")
        return getattr(importlib.import_module(mod), name)(*args, **kw)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            procs = list(self._procs)
            self._procs.clear()
            ex = self._io_exec
            self._io_exec = None
        for w in procs:
            w.close()
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


TILE_POOL = SideWorkerPool(max_workers=4)


def _main() -> None:
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr                             # a stray print must not enter the pipe
    importlib.import_module("openstroke.poly_brep_v69")
    _write(out, "ready")
    while True:
        try:
            func, args, kw = _read(inp)
        except EOFError:
            return
        try:
            mod, name = func.split(":")
            res = (True, getattr(importlib.import_module(mod), name)(*args, **kw))
        except Exception as exc:  # noqa: BLE001
            res = (False, f"{type(exc).__name__}: {exc}")
        _write(out, res)


if __name__ == "__main__":
    _main()
