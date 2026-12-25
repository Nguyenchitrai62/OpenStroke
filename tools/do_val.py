"""Cham cac trang Val (chi model, TTA x1) o tung kieu so, luu xac suat va thoi gian. So hai ban code: chay o moi ban roi --compare.

    python tools/do_val.py --ckpt best.pt --data <dataset> --out moi.npz --amp bf16,fp16,fp32
    python tools/do_val.py --compare cu.npz moi.npz
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

THR = np.arange(0.05, 0.96, 0.05)


def f2(p, y, ln, t):
    q = p >= t
    tp = ln[q & y].sum()
    return 5 * tp / max(5 * tp + 4 * ln[~q & y].sum() + ln[q & ~y].sum(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"), ap.add_argument("--data"), ap.add_argument("--out"), ap.add_argument("--cache")
    ap.add_argument("--amp", default="bf16,fp16,fp32"), ap.add_argument("--device", default="cuda:0"), ap.add_argument("--max-pages", type=int, default=99)
    ap.add_argument("--compare", nargs=2), ap.add_argument("--against", nargs="+")
    a = ap.parse_args()
    if a.against:                                             # every run against one reference (fp32): is a difference more than rounding?
        r = np.load(a.against[0])
        lab, ln = r["label"].astype(bool), r["length"]
        ref = next(r[k] for k in r.files if k.startswith("p_"))
        for f in a.against:
            z = np.load(f)
            p = next(z[k] for k in z.files if k.startswith("p_"))
            print(f"{Path(f).stem:>14}: lech TB {np.abs(p - ref).mean():.2e} | " + " | ".join(
                f"@{t:.2f} F2 {f2(p, lab, ln, t):.5f} doi {int(((p >= t) != (ref >= t)).sum())}" for t in (0.05, 0.15, 0.3, 0.5)))
        return
    if a.compare:
        x, y = (np.load(f) for f in a.compare)
        lab, ln = x["label"].astype(bool), x["length"]
        for k in [k for k in x.files if k.startswith("p_")]:
            u, v = x[k], y[k]
            best = max(THR, key=lambda t: f2(u, lab, ln, t))
            print(f"{k[2:]}: F2 @{best:.2f} cu {f2(u, lab, ln, best):.5f} moi {f2(v, lab, ln, best):.5f} | lech xac suat TB {np.abs(u - v).mean():.1e} "
                  f"lon nhat {np.abs(u - v).max():.1e} | net doi quyet dinh {int(((u >= best) != (v >= best)).sum())}/{len(u)} | "
                  f"thoi gian cu {x['t_' + k[2:]].sum():.1f} s moi {y['t_' + k[2:]].sum():.1f} s")
        return
    import torch

    from openstroke import gpu
    from openstroke import models as M
    from openstroke.data import load_page
    from openstroke.engine.trainer import predict_page

    data, dev = Path(a.data), torch.device(a.device)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    val = {(g["sha256"], p) for g in json.loads((data / "folds.json").read_text(encoding="utf-8"))["groups"] if g["fold"] == 0 for p in g["pages"]}
    recs = [r for r in man["records"] if r.get("status", "ok") == "ok" and (r["document_sha256"], r["page_number"]) in val][: a.max_pages]
    cache = Path(a.cache or tempfile.mkdtemp())
    pages = [load_page(data, r["stem"], r["mode"], cache, graph="contact", no_layers=True, pieces=False) for r in recs]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = M.from_config(ck["config"])
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    out = {"label": np.concatenate([p.label for p in pages]), "length": np.concatenate([p.length for p in pages])}
    for name in a.amp.split(","):
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[name]
        model._openstroke_plan = gpu.Plan(dt, False, "env")      # exactly this precision: a T4 would quietly take fp16 for bf16
        predict_page(model, pages[0], 65536, dev, batch=1, tta=1, amp_dtype=dt)
        ps, ts = [], []
        for p in pages:
            t = time.perf_counter()
            ps.append(np.asarray(predict_page(model, p, 65536, dev, batch=1, tta=1, amp_dtype=dt, edge_out=[]), np.float32))
            ts.append(time.perf_counter() - t)
        out["p_" + name], out["t_" + name] = np.concatenate(ps), np.array(ts)
        print(name, len(pages), "trang", f"{sum(ts):.1f} s", flush=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
