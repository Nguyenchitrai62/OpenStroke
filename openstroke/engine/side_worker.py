"""One helper process that runs a pure-CPU function beside the caller (geometry is Python code: threads would share one core).

Started as ``python -m openstroke.engine.side_worker`` and fed through pipes, so user scripts need no ``if __name__ == "__main__"`` guard
and a CUDA process is never forked. The first caller does not wait for it to start: ``submit`` returns None until the helper is ready, and
after any failure, and the caller then does the work itself. ``OPENSTROKE_SIDE_WORKER=0`` turns it off."""

from __future__ import annotations

import atexit
import importlib
import os
import pickle
import struct
import subprocess
import sys
import threading

ENV = "OPENSTROKE_SIDE_WORKER"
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
