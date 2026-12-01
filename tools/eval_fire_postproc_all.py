"""FIRE / PLUMBING post-processing on EVERY dataset page, old vs new, from the model's live scores (F277–F278).

Post-processing has no train / val leakage, so every page (train, val, hard negatives) is test material for it. Scores come from
``openstroke scores --split all`` (one or more npz; later files win on duplicate stems). Each variant is scored against the same
reference: GT strokes decoded with the current decoder (filled thick polylines as centerlines).

    py -3.12 tools/eval_fire_postproc_all.py --scores all_scores.npz
    py -3.12 tools/eval_fire_postproc_all.py --scores train_scores.npz val_scores.npz --pages 15

Reports per cohort (Train / Val positive pages, hard negatives) and the pages whose F2 moved most between variants.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VARIANTS = {
    "old": {"fill": False, "smooth": {"ring_mode": "core", "chain_ratio": 0.005}, "symbol_min_segs": 4, "glyph_max_diag": 0.0},   # before F277
    "new": {},                                                                      # current defaults
}
_ORIG: dict = {}
_SCORES: list = []


def _init(score_paths: list[str], variants: dict | None = None) -> None:
    import openstroke.line_decoder as ld

    _ORIG.update(canon=ld.canonicalize_fill_ribbons, smooth=ld._smooth_fire_topology, sym=ld.SYMBOL_MIN_SEGS, glyph=ld.GLYPH_MAX_DIAG)
    _SCORES[:] = [np.load(p, allow_pickle=True) for p in score_paths]
    if variants:
        VARIANTS.clear()
        VARIANTS.update(variants)


def _set_variant(ld, v: dict) -> None:
    """A variant overrides defaults: ``fill`` (bool), ``smooth`` (kwargs of the smoothing), ``symbol_min_segs``."""
    ld.canonicalize_fill_ribbons = _ORIG["canon"] if v.get("fill", True) else (
        lambda segs, tc, cand=None: (segs, np.zeros(len(segs.shape_offsets) - 1, dtype=bool)))
    ld._smooth_fire_topology = functools.partial(_ORIG["smooth"], **v.get("smooth", {}))
    ld.SYMBOL_MIN_SEGS = int(v.get("symbol_min_segs", _ORIG["sym"]))
    ld.GLYPH_MAX_DIAG = float(v.get("glyph_max_diag", _ORIG["glyph"]))


def _fit(pf: list, gf: list, tol: float = 4.0) -> np.ndarray:
    """[matched by position, matched with the same type, n_pred, n_gt] (greedy nearest within ``tol`` pt)."""
    from scipy.spatial import cKDTree

    P = np.array([f["point"] for f in pf], float).reshape(-1, 2)
    G = np.array([f["point"] for f in gf], float).reshape(-1, 2)
    tp = typed = 0
    if len(P) and len(G):
        d, idx = cKDTree(G).query(P, distance_upper_bound=tol)
        up: set[int] = set()
        ug: set[int] = set()
        for dv, i, j in sorted((float(dv), i, int(j)) for i, (dv, j) in enumerate(zip(d, idx)) if np.isfinite(dv)):
            if i not in up and j not in ug:
                up.add(i)
                ug.add(j)
                tp += 1
                typed += int(pf[i]["shape_name"] == gf[j]["shape_name"])
    return np.array([tp, typed, len(P), len(G)], float)


def _page(job: tuple[str, str, str, float]) -> tuple[str, dict | None]:
    stem, path, mode, thr = job
    import openstroke.line_decoder as ld
    from openstroke.relabel import page_segments_of

    sc = next((z for z in reversed(_SCORES) if stem in z.files), None)
    if sc is None:
        return stem, None
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in ("segments", "shape_offsets", "label", "length")}
        attrs = {k: z[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in z.files}
    segs = page_segments_of(d)
    y = d["label"].astype(np.int64)
    L = d["length"].astype(np.float64)
    n = len(y)
    prob = np.zeros(n)
    idx = sc[f"{stem}__index"]
    prob[idx] = sc[stem]
    three = mode == "fire" and f"{stem}__cls_prob" in sc.files
    cp = None
    if three:
        cp = np.zeros((n, 3))
        cp[:, 0] = 1.0
        cp[idx] = sc[f"{stem}__cls_prob"]
    names = ("other", "main", "branch") if three else ("other", "pipe")
    tc = attrs.get("type_code")
    _set_variant(ld, {})   # reference GT: current decoder
    pos = bool((y > 0).any())
    if pos:
        gt = ld.decode_lines(segs, (y > 0).astype(float), 0.5, mode=mode, type_code=tc)
        gm = ld.decode_lines(segs, (y == 1).astype(float), 0.5, mode=mode, type_code=tc)["lines"] if three else []
        gb = ld.decode_lines(segs, (y == 2).astype(float), 0.5, mode=mode, type_code=tc)["lines"] if three else []
    out: dict = {"pos": pos}
    for vn, v in VARIANTS.items():
        _set_variant(ld, v)
        t0 = time.perf_counter()
        r = ld.decode_fire_network(segs, prob, cp, L, thr=thr, class_names=names, mode=mode, attrs=attrs,
                                    style_prior=v.get("style_prior", True))
        dt = time.perf_counter() - t0
        pl = r["lines"]
        if not pos:
            out[vn] = {"fp_len": float(sum(ln["length"] for ln in pl)), "fp_lines": len(pl), "dt": dt}
            continue

        def vec(s: dict) -> np.ndarray:
            return np.array([s["recall"] * s["gt_len"], s["precision"] * s["pred_len"], s["pred_len"], s["gt_len"]])

        sa = ld.score_lines_length(pl, gt["lines"])
        res = {"la": vec(sa), "f2": sa["f2"], "fit": _fit(r["fittings"], gt["fittings"]), "dt": dt}
        if three:
            sm = ld.score_lines_length([o for o in pl if o["pipe_class"] == "main"], gm)
            sb = ld.score_lines_length([o for o in pl if o["pipe_class"] == "branch"], gb)
            res.update(lm=vec(sm), lb=vec(sb), f2m=sm["f2"], f2b=sb["f2"])
        out[vn] = res
    return stem, out


def _f2(v: np.ndarray) -> tuple[float, float, float]:
    p = v[1] / max(v[2], 1e-9)
    r = v[0] / max(v[3], 1e-9)
    return 5 * p * r / max(4 * p + r, 1e-9), p, r


def _fitf2(c: np.ndarray, k: int) -> float:
    p, r = c[k] / max(c[2], 1), c[k] / max(c[3], 1)
    return 5 * p * r / max(4 * p + r, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/fire_3cls_v5")
    ap.add_argument("--mode", default="fire", choices=("fire", "plumbing"))
    ap.add_argument("--thr", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", default=None, help='JSON {name: {"fill": bool, "smooth": {...}, "symbol_min_segs": int}}; default old vs new')
    ap.add_argument("--pages", type=int, default=12, help="pages listed with the largest old -> new F2 change (each direction)")
    args = ap.parse_args()

    man = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    split = {r["stem"]: r.get("split", "train") for r in man["records"] if r.get("status", "ok") == "ok"}
    jobs = [(st, str(args.data / f"{st}.npz"), args.mode, args.thr) for st in split if (args.data / f"{st}.npz").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=([str(p) for p in args.scores], json.loads(args.variants) if args.variants else None)) as ex:
        rows = [(st, o) for st, o in ex.map(_page, jobs, chunksize=2) if o is not None]
    print(f"{args.data.name} | {args.mode} @ thr={args.thr:.2f} | {len(rows)}/{len(jobs)} pages with scores | {time.time() - t0:.0f}s")
    cohorts = {
        "Train": [(s, o) for s, o in rows if o["pos"] and split[s] == "train"],
        "Val": [(s, o) for s, o in rows if o["pos"] and split[s] == "val"],
    }
    cohorts["ALL"] = cohorts["Train"] + cohorts["Val"]
    names = list(rows[0][1].keys() - {"pos"}) if rows else []
    names = [k for k in (json.loads(args.variants) if args.variants else VARIANTS) if k in names]
    for vn in names:
        print(f"== {vn}")
        for cn, rs in cohorts.items():
            if not rs:
                continue
            la = sum(o[vn]["la"] for _, o in rs)
            ft = sum(o[vn]["fit"] for _, o in rs)
            fa, pa, ra = _f2(la)
            cls_s = ""
            if "lm" in rs[0][1][vn]:
                fm = _f2(sum(o[vn]["lm"] for _, o in rs))[0]
                fb = _f2(sum(o[vn]["lb"] for _, o in rs))[0]
                cls_s = f" main={fm:.4f} branch={fb:.4f} macro={0.5 * (fm + fb):.4f}"
            worst = min(o[vn]["f2"] for _, o in rs)
            dt = sum(o[vn]["dt"] for _, o in rs)
            print(f"  {cn:5s} n={len(rs):3d} Line F2={fa:.4f} (P={pa:.4f} R={ra:.4f}){cls_s} | Fit pos={_fitf2(ft, 0):.4f} "
                  f"typed={_fitf2(ft, 1):.4f} (pred {int(ft[2])} / gt {int(ft[3])}) | worst page F2={worst:.4f} | {dt:.1f}s")
        neg = [(s, o) for s, o in rows if not o["pos"]]
        if neg:
            fp = sum(o[vn]["fp_len"] for _, o in neg)
            clean = sum(o[vn]["fp_lines"] == 0 for _, o in neg)
            print(f"  Neg   n={len(neg):3d} clean pages={clean}/{len(neg)} FP length={fp:.0f} pt")
    pos = cohorts["ALL"]
    if pos and len(names) >= 2:
        a, b = names[0], names[-1]
        key = "f2m" if "f2m" in pos[0][1][a] else "f2"
        diffs = sorted(((o[b]["f2"] - o[a]["f2"]) + ((o[b].get("f2m", 0) - o[a].get("f2m", 0)) + (o[b].get("f2b", 0) - o[a].get("f2b", 0))), s, o)
                       for s, o in pos)
        moved = [x for x in diffs if abs(x[0]) > 1e-4]
        print(f"pages changed: {len(moved)}/{len(pos)} (down {sum(x[0] < 0 for x in moved)}, up {sum(x[0] > 0 for x in moved)})")
        for d, s, o in [x for x in moved if x[0] < 0][: args.pages] + [x for x in moved[::-1] if x[0] > 0][: args.pages]:
            extra = f" main {o[a]['f2m']:.3f}->{o[b]['f2m']:.3f} branch {o[a]['f2b']:.3f}->{o[b]['f2b']:.3f}" if key == "f2m" else ""
            print(f"  {d:+.4f} {split[s]:5s} {s:36s} all {o[a]['f2']:.4f}->{o[b]['f2']:.4f}{extra}")


if __name__ == "__main__":
    main()
