"""Pick a run's deploy epoch and threshold by the product metric: HVAC objects after the shipped post-processing (F288).

The training fitness picks the stroke-optimal threshold (E166: 0.95), but the post-processing removes stray strokes while it cannot
recover missed ones, so the object F2 after post-processing peaks lower (E166 ~0.7). This tool scores every candidate checkpoint of a
run at several thresholds with ``hvac_faces.faces_first_hybrid`` and the GT polygons of the val pages, exactly like
``tools/eval_full_postproc.py`` (POLY = class-aware polygon F2, IoU >= 0.5; SEG = class-free stroke-assigned object F2), then writes

  - ``<fold>/product.json``: the whole table and the choice,
  - ``<fold>/product_deploy.pt``: the chosen checkpoint with ``threshold`` set to the chosen threshold (the app and the API read it).

Candidates: ``<fold>/epochs/val_epNN.npz`` + ``epNN_deploy.pt`` (saved by the trainer from 0.52.3, TTA x1), or for older runs
``val_scores.npz`` + ``best_deploy.pt`` and ``val_scores_last.npz`` + ``last_deploy.pt`` (TTA x8). The choice maximises POLY over all
val pages within a plateau of ``--tol`` (0.003, the noise of 13 pages), and inside it the higher polygon recall (post-processing
cannot add missed strokes), then the better worst page, then the lower threshold. Report the same table for every model you compare.

    py -3.12 tools/select_by_product.py F:/Downloads/e166_os51_hvac_layer16 --data datasets/e13_v7_clean
    py -3.12 tools/select_by_product.py <run> --data <dataset> --thr 0.5,0.6,0.7,0.8,0.9 --epochs 8-15
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

_W: dict = {}


def _init(clf_path: str) -> None:
    import openstroke.hvac_faces as hf

    _W["clf"], _W["classes"] = hf.load_classifier(clf_path)
    _W["scores"] = {}


def _scores(path: str):
    if path not in _W["scores"]:
        _W["scores"] = {path: np.load(path, allow_pickle=True)}   # one archive open per worker at a time
    return _W["scores"][path]


def _page(job):
    """-> (candidate, thr, stem, seg counts [tp, pred, gt], poly counts [tp, pred, gt])."""
    cand, spath, thr, stem, npz_path, gt_path = job
    import eval_full_postproc as ev
    import openstroke.hvac_faces as hf
    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import ANY_REDUCER, HVAC_CLASSES, assign_objects, base6, class_of, object_counts, resolve_any_reducer
    from openstroke.relabel import page_segments_of

    with np.load(npz_path, allow_pickle=True) as z:
        need = ("segments", "shape_offsets", "label", "length", "op_counts", "width", "type_code", "fill_opacity", "oinst", "ocls")
        d = {k: z[k] for k in need if k in z.files}
    segs = page_segments_of(d)
    y = d["label"].astype(bool)
    L = d["length"].astype(np.float64)
    cur = d["op_counts"][:, 1] > 0
    n = len(y)
    sc = _scores(spath)
    idx = sc[f"{stem}__index"].astype(np.int64)
    prob = np.zeros(n)
    prob[idx] = sc[stem].astype(np.float64)
    group_objs = None
    if f"{stem}__ginst" in sc.files:
        gm = np.full(n, -1, np.int64)
        gm[idx] = sc[f"{stem}__ginst"]
        group_objs = {"instance_id": gm, "cluster_ids": sc[f"{stem}__gcids"], "cluster_probs": sc[f"{stem}__gcprobs"]}
    raw_oi, raw_oc = d["oinst"], d["ocls"]
    ginst = np.full(n, -1, np.int64)
    gmap, any_i = {}, set()
    ok = np.flatnonzero(y & (raw_oi >= 0) & (raw_oc > 0))
    for gid in np.unique(raw_oi[ok]).tolist():
        m = ok[raw_oi[ok] == gid]
        cm = int(np.bincount(raw_oc[m], weights=L[m]).argmax())
        if 0 < cm < len(HVAC_CLASSES) and base6(HVAC_CLASSES[cm]) is not None:
            b6 = base6(HVAC_CLASSES[cm])
            ginst[m] = int(gid)
            gmap[int(gid)] = merge6_any(b6)
            if b6 == ANY_REDUCER:
                any_i.add(int(gid))
    objs, _, _ = hf.faces_first_hybrid(segs, prob, cur, L, _W["clf"], _W["classes"], group_objs, thr=thr, attrs=d)
    objs6 = [dict(o, shape_name=HVAC_CLASSES[merge6_any(base6(o["shape_name"]))]) for o in objs if base6(o.get("shape_name")) is not None]
    pcls = np.array([class_of(o["shape_name"]) for o in objs6] or [0], np.int64)
    _, pinst, _ = assign_objects(segs, objs6, prob >= thr, by_edge=True)
    co = resolve_any_reducer(pinst, pcls, ginst, gmap, L, any_i) if any_i else gmap
    seg = object_counts(pinst, pcls, ginst, co, L)[1:].sum(0)
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8")) if Path(gt_path).exists() else []
    poly = ev._poly_counts(objs, gt) if gt else np.zeros(3, np.int64)
    return cand, thr, stem, np.asarray(seg, float), np.asarray(poly, float)


def f2(c) -> tuple[float, float, float]:
    p, r = c[0] / max(c[1], 1e-9), c[0] / max(c[2], 1e-9)
    return 5 * p * r / max(4 * p + r, 1e-9), p, r


def candidates(fold: Path, epochs: str | None) -> list[tuple[str, Path, Path]]:
    """[(name, scores npz, deploy checkpoint)]."""
    ep = fold / "epochs"
    out = []
    if ep.is_dir() and any(ep.glob("val_ep*.npz")):
        want = None
        if epochs:
            a, _, b = epochs.partition("-")
            want = set(range(int(a), int(b or a) + 1))
        for s in sorted(ep.glob("val_ep*.npz")):
            k = int(s.stem[len("val_ep"):])
            if want is None or k in want:
                out.append((f"ep{k:02d}", s, ep / f"ep{k:02d}_deploy.pt"))
        return out
    for name, s, w in (("best", "val_scores.npz", "best_deploy.pt"), ("last", "val_scores_last.npz", "last_deploy.pt")):
        if (fold / s).exists():
            out.append((name, fold / s, fold / w))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder (with fold0/) or a fold folder")
    ap.add_argument("--data", type=Path, required=True, help="dataset folder: <stem>.npz + gt/<stem>.json of the val pages")
    ap.add_argument("--clf", type=Path, default=ROOT / "models" / "hvac_faces.joblib")
    ap.add_argument("--thr", default="0.5,0.6,0.7,0.8,0.9,0.95")
    ap.add_argument("--epochs", default=None, help="epoch range of saved epochs, e.g. 8-15 (default: all saved)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-write", action="store_true", help="print the table only")
    ap.add_argument("--tol", type=float, default=0.003, help="POLY plateau width (13 val pages: noise level)")
    a = ap.parse_args()

    fold = a.run / "fold0" if (a.run / "fold0").is_dir() else a.run
    cands = candidates(fold, a.epochs)
    if not cands:
        print(f"no candidate scores in {fold}")
        return 1
    thrs = [float(t) for t in a.thr.split(",")]
    jobs = []
    for name, spath, _ in cands:
        with np.load(spath, allow_pickle=True) as z:
            stems = [k for k in z.files if "__" not in k]
        for t in thrs:
            for st in stems:
                jobs.append((name, str(spath), t, st, str(a.data / f"{st}.npz"), str(a.data / "gt" / f"{st}.json")))
    agg: dict = {}
    page_f2: dict = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.clf),)) as ex:
        for name, t, st, seg, poly in ex.map(_page, jobs, chunksize=1):
            page_f2.setdefault((name, t), {})[st] = f2(poly)[0] if poly[2] > 0 else None
            grp = "VW" if st.startswith("vw_") else "GT"
            for g in (grp, "ALL"):
                k = (name, t, g)
                agg.setdefault(k, [np.zeros(3), np.zeros(3)])
                agg[k][0] += seg
                agg[k][1] += poly
    rows = []
    print(f"{'candidate':10s} {'thr':>5s} | {'POLY all':>8s} {'P':>6s} {'R':>6s} | {'POLY GT':>8s} {'POLY VW':>8s} | {'SEG all':>8s}")
    for name, _, _ in cands:
        for t in thrs:
            pa, pg, pv, sa = (f2(agg[(name, t, g)][i]) for g, i in (("ALL", 1), ("GT", 1), ("VW", 1), ("ALL", 0)))
            pages = [v for v in page_f2[(name, t)].values() if v is not None]
            worst = min(pages) if pages else 0.0
            rows.append({"candidate": name, "threshold": t, "poly_all": pa[0], "poly_p": pa[1], "poly_r": pa[2],
                         "poly_gt": pg[0], "poly_vw": pv[0], "seg_all": sa[0], "worst_page": worst, "pages": page_f2[(name, t)]})
            print(f"{name:10s} {t:5.2f} | {pa[0]:8.4f} {pa[1]:6.3f} {pa[2]:6.3f} | {pg[0]:8.4f} {pv[0]:8.4f} | {sa[0]:8.4f}"
                  f" | worst page {worst:.3f}")
    # F288 rule: a few thousandths on 13 pages are noise. Keep every (epoch, threshold) within --tol of the best POLY (the plateau),
    # then prefer polygon recall (post-processing removes stray strokes but cannot add missed ones), then the worst page (no page
    # collapse), then the lower threshold.
    top = max(r["poly_all"] for r in rows)
    plateau = [r for r in rows if r["poly_all"] >= top - a.tol]
    best = max(plateau, key=lambda r: (round(r["poly_r"], 3), round(r["worst_page"], 3), -r["threshold"]))
    print(f"\nplateau (POLY >= {top:.4f} - {a.tol}): " + ", ".join(f"{r['candidate']}@{r['threshold']:.2f}" for r in plateau))
    print(f"choice: {best['candidate']} @ {best['threshold']:.2f}  POLY all {best['poly_all']:.4f} (R {best['poly_r']:.3f}, "
          f"GT {best['poly_gt']:.4f}, VW {best['poly_vw']:.4f}, worst page {best['worst_page']:.3f})")
    if a.no_write:
        return 0
    deploy = dict((n, w) for n, _, w in cands)[best["candidate"]]
    import torch

    ck = torch.load(deploy, map_location="cpu", weights_only=False)
    ck["threshold_fitness"] = ck.get("threshold")
    ck["threshold"] = float(best["threshold"])
    ck["product_select"] = {"candidate": best["candidate"], "poly_all": best["poly_all"], "poly_r": best["poly_r"],
                            "poly_gt": best["poly_gt"], "poly_vw": best["poly_vw"], "worst_page": best["worst_page"],
                            "rule": f"plateau {a.tol} -> recall -> worst page -> lower threshold", "clf": a.clf.name}
    torch.save(ck, fold / "product_deploy.pt")
    (fold / "product.json").write_text(json.dumps({"choice": best, "rows": rows, "clf": str(a.clf), "data": str(a.data)},
                                                  indent=1), encoding="utf-8")
    print(f"-> {fold / 'product_deploy.pt'} (threshold {best['threshold']:.2f}), {fold / 'product.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
