"""Do toc do va VRAM cua mot buoc train va mot luot infer tren GPU cua may nay. Chay duoc tren ca ban cu lan ban moi de so.

    python tools/do_toc_do.py                                   # ban ve gia lap, trong so ngau nhien: khong can du lieu
    python tools/do_toc_do.py --ckpt best.pt --data <dataset>   # trang that va trong so that
    python tools/do_toc_do.py --shapes 20000 --modes 0,1,max    # GPU nho

Moi dong: che do tinh lai (grad_ckpt), kieu so, giay moi cua so, VRAM dinh, loss. Ket qua ghi them vao do_toc_do.json.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from openstroke import gpu  # noqa: E402
from openstroke import models as M  # noqa: E402
from openstroke.data import collate, load_page, window  # noqa: E402

#: openstroke69-poly as trained (every other switch follows from these)
CONFIG = Path(__file__).with_name("do_toc_do_config.json")


def drawing(n: int, seed: int = 0, w: float = 2400.0, h: float = 1700.0) -> dict:
    """A made-up HVAC sheet with ``n`` shapes: ducts (pairs of walls and flanges), hatches, dashed axes, letters, curves."""
    rng = np.random.default_rng(seed)
    segs, off, width, rgb, label, inst = [], [0], [], [], [], []

    def add(s, lw, c, y=0, obj=-1):
        segs.extend(s)
        off.append(len(segs))
        width.append(lw), rgb.append(c), label.append(y), inst.append(obj)

    k = 0
    while len(off) - 1 < n:
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.random()
        if r < 0.06:                                      # a duct run: walls + flanges between pieces
            flip, d, x0 = rng.random() < 0.5, rng.uniform(8, 40), x
            f = (lambda a, b, c, e: (b, a, e, c)) if flip else (lambda a, b, c, e: (a, b, c, e))
            for _ in range(int(rng.integers(3, 12))):
                x1 = x0 + rng.uniform(15, 90)
                for s in ((x0, y, x1, y), (x0, y + d, x1, y + d), (x1, y, x1, y + d)):
                    add([f(*s)], 0.5, (0.0, 0.0, 1.0), 1, k)
                x0, k = x1, k + 1
        elif r < 0.10:                                    # hatch
            for i in range(int(rng.integers(20, 90))):
                add([(x + 3 * i, y, x + 3 * i + 30, y + 30)], 0.1, (0.6, 0.6, 0.6))
        elif r < 0.20:                                    # dashed line
            for i in range(int(rng.integers(8, 40))):
                add([(x + 9 * i, y, x + 9 * i + 6, y)], 0.25, (0.3, 0.3, 0.3))
        elif r < 0.75:                                    # a word: letters are short polylines
            for i in range(int(rng.integers(3, 14))):
                p = np.c_[x + 5 * i + rng.uniform(0, 4, 5), y + rng.uniform(0, 7, 5)]
                add([(*p[j], *p[j + 1]) for j in range(4)], 0.18, (0.0, 0.0, 0.0))
        else:                                             # walls and long lines
            L = rng.exponential(80)
            add([(x, y, x + L, y) if rng.random() < 0.5 else (x, y, x, y + L)], rng.choice([0.13, 0.25, 0.7]), (0.0, 0.0, 0.0))
    n = len(off) - 1
    seg, off = np.asarray(segs, np.float32), np.asarray(off, np.int64)
    ln = np.add.reduceat(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]), off[:-1]).astype(np.float32)
    cnt = np.diff(off)
    oinst, lab = np.asarray(inst, np.int64), np.asarray(label, np.uint8)
    lo = np.minimum(seg[:, :2], seg[:, 2:])
    hi = np.maximum(seg[:, :2], seg[:, 2:])
    bbox = np.c_[np.minimum.reduceat(lo, off[:-1]), np.maximum.reduceat(hi, off[:-1])]
    one, zero = np.ones(n, np.float32), np.zeros(n, np.uint8)
    return dict(meta=json.dumps({"stem": "gia_lap", "mode": "hvac", "page_width": w, "page_height": h}), label=lab, length=ln, segments=seg,
                shape_offsets=off, layer_id=np.zeros(n, np.int32), layer_names=np.array([""]), type_code=np.zeros(n, np.int8),
                stroke_rgb=np.asarray(rgb, np.float32), fill_rgb=np.full((n, 3), np.nan, np.float32), width=np.asarray(width, np.float32),
                stroke_opacity=one, fill_opacity=one * np.nan, close_path=zero, even_odd=zero, dashed=zero, seqno=np.arange(n),
                op_counts=np.c_[cnt, np.zeros((n, 3), int)].astype(np.int32), bbox=bbox.astype(np.float32), ocls=lab.astype(np.int8),
                oinst=oinst.astype(np.int32), octr=np.zeros((n, 2), np.float32))


def windows(a) -> list[dict]:
    tmp = Path(tempfile.mkdtemp(prefix="do_toc_do_"))
    if a.data:
        data, recs = Path(a.data), json.loads((Path(a.data) / "manifest.json").read_text(encoding="utf-8"))["records"]
        stems = sorted(r["stem"] for r in recs if r.get("status", "ok") == "ok")
        n = a.windows * a.batch
        stems = stems[:: max(1, len(stems) // n)][:n]
    else:
        data, stems = tmp, [f"gia_lap_{i}" for i in range(a.windows * a.batch)]
        for i, s in enumerate(stems):
            np.savez(tmp / f"{s}.npz", **drawing(a.shapes, seed=i))
    out = []
    ws = []
    for s in stems:
        page = load_page(data, s, "hvac", tmp / "cache", graph="contact", no_layers=True, pieces=False)
        start = max(0, (len(page) - a.shapes) // 2)
        ws.append(window(page, start, a.shapes))
        if len(ws) == a.batch:
            out.append(collate(ws, topo_mode="uni"))
            print(f"{s}: {a.batch} cua so, {int(out[-1]['mask0'].sum()):,} net, {int(out[-1]['emask'].sum()):,} lien ket", flush=True)
            ws = []
    return out


def total_loss(model, z, b):
    from openstroke.models.openstroke60_poly import l1_affinity_loss_v60_poly
    from openstroke.models.openstroke66_obj import object_centric_loss_v63

    arch = model.config.get("arch") or "openstroke69-poly"
    if int(getattr(model, "stroke_classes", 1)) > 1:           # several stroke classes (FIRE): any loss with the same graph will do
        t = z.float().square().mean() + 0.35 * model.last_stage1_logit.float().square().mean()
    else:
        t = M.loss(arch, z, b, 2.9, 0.5, 1.0)[0] + 0.35 * M.loss(arch, model.last_stage1_logit, b, 2.9, 0.5, 1.0)[0]
    for v in ("61", "62", "63", "64", "65", "67"):              # the link scores of the other object refiners
        s = getattr(model, f"last_obj_v{v}", None)
        if s and s.get("edge_logit") is not None and len(s["edge_logit"]):
            t = t + 0.1 * s["edge_logit"].float().square().mean()
    if int(getattr(model, "stroke_classes", 1)) > 1:
        return t
    t = t + 0.2 * l1_affinity_loss_v60_poly(model.last_l1_affinity, b, z0=model.last_stage1_logit)
    if "oinst" in b and getattr(model, "last_obj_v66", None):
        t = t + object_centric_loss_v63(model.obj_refiner_v66, model.last_obj_v66, b)
    return t


def profile(model, b, dtype, mode, dev):
    """GPU time of one training step: forward by top-level block, then every operation of the whole step."""
    from collections import defaultdict

    os.environ["OPENSTROKE_GRAD_CKPT"] = mode
    model.train()
    t, open_, events = defaultdict(float), {}, []

    def ev():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    for n, m in model.named_modules():
        if n and (n.count(".") == 0 or n.startswith(("img.", "gat.", "enc.", "obj_refiner_v66.")) and n.count(".") == 1):
            m.register_forward_pre_hook(lambda *_, n=n: open_.__setitem__(n, ev()))
            m.register_forward_hook(lambda *_, n=n: events.append((n, open_[n], ev())) and None)

    def timed_fn(n, f):                                 # helper functions of the model files, nested calls included
        def g(*x, **k):
            e = ev()
            r = f(*x, **k)
            events.append((n + "()", e, ev()))
            return r
        return g

    mods = [m for k, m in sys.modules.items() if k.startswith("openstroke.models.")]
    fns = {f: timed_fn(f.__name__, f) for m in mods for f in vars(m).values() if isinstance(f, types.FunctionType) and f.__module__.startswith("openstroke.models.")
           and f.__name__ not in ("light_recompute", "maybe_checkpoint", "lean_on", "effective_grad_ckpt", "grad_ckpt_on", "grad_ckpt_max_on", "grad_ckpt_gat_on")}
    for m in mods:
        for k, f in list(vars(m).items()):
            if isinstance(f, types.FunctionType) and f in fns:
                setattr(m, k, fns[f])
    for c in {k for m in model.modules() for k in type(m).__mro__ if k.__module__.startswith("openstroke.models.")}:
        for k, f in list(vars(c).items()):
            if isinstance(f, types.FunctionType) and k.startswith("_") and not k.startswith("__") or k == "score_clusters_v63":
                setattr(c, k, timed_fn(f"{c.__name__}.{k}", f))

    def step():
        torch.manual_seed(1)
        model.zero_grad(set_to_none=True)
        marks = [ev()]
        with torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            z = model(b)
            marks.append(ev())
            loss = total_loss(model, z, b)
        marks.append(ev())
        loss.backward()
        marks.append(ev())
        return marks

    for _ in range(3):
        step()
    events.clear()
    marks = step()
    torch.cuda.synchronize(dev)
    print("xuoi / loss / nguoc (ms):", [round(x.elapsed_time(y)) for x, y in zip(marks, marks[1:])])
    for n, x, y in events:
        t[n] += x.elapsed_time(y)
    for n, v in sorted(t.items(), key=lambda q: -q[1])[:64]:
        print(f"{v:8.1f} ms  {n}")
    A = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[A.CPU, A.CUDA], record_shapes=False) as pr:
        step()
        torch.cuda.synchronize(dev)
    print(pr.key_averages().table(sort_by="self_cuda_time_total", row_limit=28, max_name_column_width=48))
def compile_trial(model, bs, dtype, dev, names):
    """torch.compile (dynamic shapes) of the graph blocks, one after the other: ms per training step and compile seconds."""
    model.train()
    os.environ["OPENSTROKE_GRAD_CKPT"] = "0"

    def step(b):
        torch.manual_seed(1)
        model.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            loss = total_loss(model, model(b), b)
        loss.backward()
        return loss.detach()

    def bench(n=2):
        for b in bs:
            step(b)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t = time.perf_counter()
        for _ in range(n):
            ls = [step(b) for b in bs]
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t) / n / len(bs) * 1e3, torch.cuda.max_memory_allocated(dev) / 2**30, [round(float(x), 5) for x in ls]

    if names == ["lean"]:                                # which part of models/lean.py costs or saves time
        for _ in range(2):
            for v in ("1", "0", "norm", "ops", "ops,norm", "recompute,norm"):
                os.environ["OPENSTROKE_LEAN"] = v
                try:
                    print(f"LEAN={v}: %.0f ms, %.2f GB, loss %s" % bench(3), flush=True)
                except torch.OutOfMemoryError:
                    print(f"LEAN={v}: het VRAM", flush=True)
                    clean(model)
        return
    print("chua compile: %.0f ms, %.2f GB, loss %s" % bench(), flush=True)
    os.environ["OPENSTROKE_LEAN"] = "0"
    try:
        print("tat lean: %.0f ms, %.2f GB, loss %s" % bench(), flush=True)
    except torch.OutOfMemoryError:
        print("tat lean: het VRAM", flush=True)
        clean(model)
    mods = dict(model.named_modules())
    for name in names:
        group = [m for n, m in mods.items() if n == name or (name == "gat" and n.startswith("gat.") and n.count(".") == 1)]
        old = [m.forward for m in group]
        try:
            for m in group:
                m.forward = torch.compile(m.forward, dynamic=True)
            t = time.perf_counter()
            for b in bs:
                step(b)
            torch.cuda.synchronize(dev)
            first = time.perf_counter() - t
            print(f"+ {name}: lan dau {first:.0f} s, sau do %.0f ms, %.2f GB, loss %s" % bench(), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"+ {name}: LOI {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            for m, f in zip(group, old):
                m.forward = f
            clean(model)


def clean(model):
    model.zero_grad(set_to_none=True)
    for m in model.modules():
        for k in [k for k in vars(m) if k.startswith(("last_", "_last_", "_v62_ctx"))]:
            setattr(m, k, None)
    gc.collect()
    torch.cuda.empty_cache()


def memory(model, b, dtype, dev):
    """VRAM an inference pass adds on top of the weights, by block (peak while the block runs)."""
    model.eval()
    base, peak, rows = torch.cuda.memory_allocated(dev), [0], []

    def pre(n):
        def f(*_):
            peak[0] = max(peak[0], torch.cuda.max_memory_allocated(dev))
            torch.cuda.reset_peak_memory_stats(dev)
        return f

    def post(n):
        def f(*_):
            p = torch.cuda.max_memory_allocated(dev)
            rows.append((p - base, torch.cuda.memory_allocated(dev) - base, n))
            peak[0] = max(peak[0], p)
        return f

    for n, m in model.named_modules():
        if n and (n.count(".") == 0 or n.startswith(("img.", "gat.")) and n.count(".") == 1):
            m.register_forward_pre_hook(pre(n)), m.register_forward_hook(post(n))
    for _ in range(2):
        rows.clear()
        peak[0] = 0
        with torch.inference_mode(), torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            model(b)
        peak[0] = max(peak[0], torch.cuda.max_memory_allocated(dev))
    print(f"trong so + du lieu {base / 2**20:.0f} MiB, dinh them {(peak[0] - base) / 2**20:.0f} MiB")
    for p, left, n in sorted(rows, reverse=True)[:22]:
        print(f"{p / 2**20:7.0f} MiB dinh  {left / 2**20:6.0f} MiB con lai  {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"), ap.add_argument("--config", default=str(CONFIG), help="kien truc khi khong co --ckpt"), ap.add_argument("--data"), ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shapes", type=int, default=65536), ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1, help="so cua so trong mot luot (micro_batch): A100 80 GB va G4 dung 4")
    ap.add_argument("--modes", default="0,light,1,max"), ap.add_argument("--amp", default="auto,fp32")
    ap.add_argument("--runs", type=int, default=5), ap.add_argument("--out", default="do_toc_do.json"), ap.add_argument("--name")
    ap.add_argument("--compile-blocks", help="thu torch.compile tung khoi: gat,topo_diff,l1_aff,...")
    ap.add_argument("--memory", action="store_true", help="VRAM cua mot luot infer theo khoi")
    ap.add_argument("--profile", action="store_true", help="GPU time by block and by operation, first mode and precision only")
    a = ap.parse_args()
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("PyTorch tren may nay khong thay GPU: cai ban PyTorch co CUDA, hoac them --device cpu --shapes 8000")
    gpu.configure(dev, train=True)
    sync = (lambda: torch.cuda.synchronize(dev)) if cuda else (lambda: None)
    name = a.name or subprocess.run(["git", "log", "-1", "--format=%h"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    card = f"{torch.cuda.get_device_name(dev)} {torch.cuda.get_device_properties(dev).total_memory / 2**30:.1f} GB" if cuda else "CPU"
    print(f"ban {name} | {card} | torch {torch.__version__}", flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False) if a.ckpt else None
    torch.manual_seed(0)
    model = M.from_config(ck["config"] if ck else json.loads(Path(a.config).read_text(encoding="utf-8")))
    if ck:
        model.load_state_dict(ck["model"])
    model.to(dev)
    bs = [{k: v.to(dev) if torch.is_tensor(v) else v for k, v in b.items()} for b in windows(a)]
    auto = gpu.amp_dtype(dev, train=True) if cuda else None
    kinds = list(dict.fromkeys(auto if k == "auto" else None for k in a.amp.split(",")))
    rows, ref = [], {}

    def timed(kind, mode, dtype, fn):
        row = {"ban": name, "gpu": card, "viec": kind, "grad_ckpt": mode, "kieu_so": gpu.dtype_name(dtype)}
        try:
            for i in range(2):                          # warm up: kernels, allocator
                fn(bs[i % len(bs)])
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            ts, val = [], None
            for i in range(a.runs * len(bs)):
                sync()
                t = time.perf_counter()
                val = fn(bs[i % len(bs)])
                sync()
                ts.append((time.perf_counter() - t) / a.batch)
            row.update(giay=round(float(np.median(ts)), 4), vram_gb=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if cuda else None,
                       giu_cho_gb=round(torch.cuda.max_memory_reserved(dev) / 2**30, 2) if cuda else None, ket_qua=val)
        except torch.OutOfMemoryError:
            row.update(giay=None, vram_gb="het VRAM")
        model.zero_grad(set_to_none=True)
        for m in model.modules():                       # a step that ran out of memory leaves its graph in these
            for k in [k for k in vars(m) if k.startswith(("last_", "_last_", "_v62_ctx"))]:
                setattr(m, k, None)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        rows.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items() if k not in ("ban", "gpu")), flush=True)

    if a.compile_blocks:
        return compile_trial(model, bs, kinds[0], dev, a.compile_blocks.split(","))
    if a.memory:
        return memory(model, bs[-1], kinds[0], dev)
    if a.profile:
        return profile(model, bs[-1], kinds[0], a.modes.split(",")[0], dev)
    for dtype in kinds:
        ctx = lambda dtype=dtype: torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None)  # noqa: E731
        for mode in a.modes.split(","):
            os.environ["OPENSTROKE_GRAD_CKPT"] = mode
            model.train()

            def step(b):
                torch.manual_seed(1)
                model.zero_grad(set_to_none=True)
                with ctx():
                    loss = total_loss(model, model(b), b)
                loss.backward()
                return round(float(loss.detach()), 6)

            timed("train", mode, dtype, step)
        model.eval()

        def infer(b, dtype=dtype):
            with torch.inference_mode(), ctx():
                p = torch.sigmoid(model(b).float())
            key = id(b)
            if dtype is None:
                ref[key] = p
            return float(p.mean()) if torch.isfinite(p).all() else "KHONG HUU HAN"

        timed("infer", "-", dtype, infer)
    old = json.loads(Path(a.out).read_text(encoding="utf-8")) if Path(a.out).exists() else []
    Path(a.out).write_text(json.dumps(old + rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print("da ghi", Path(a.out).resolve())


if __name__ == "__main__":
    main()
