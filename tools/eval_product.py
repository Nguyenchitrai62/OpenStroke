"""Product evaluation of HVAC stroke models: what the app shows, how sure we are that one model beats another (F299).

User 2026-12-03: versions whose numbers look level (or lower) are clearly better in use (E169 best @0.5). The earlier numbers had three
blind spots: a loose IoU 0.5 polygon match (an object missing a side still counts), no measure of object completeness after the
post-processing, and no statement of noise (13 val pages). This tool scores saved val scores exactly like ``select_by_product.py`` (the
app's ``faces_first_hybrid`` + ``models/hvac_faces.joblib`` + the model's own same-object groups) and reports per candidate:

  - ``POLY50``  class-aware polygon F2, IoU >= 0.50 (the old product number)
  - ``POLY75``  the same at IoU >= 0.75 (object shape quality: missing sides / extra fragments fail it)
  - ``FULL``    share of GT objects (>= 2 strokes) whose strokes the post-processing puts >= 95 % into ONE predicted object of the right
                class: the "every side found" rate the user looks at
  - ``FPobj``   predicted objects with no IoU 0.5 match, per page; ``worst`` the lowest page POLY50

and, for every candidate against the first (``--ref``), a paired bootstrap over the val pages (2000 resamples): mean difference and the
share of resamples where the candidate is better. ``P(better) >= 0.90`` is a real gain, ``0.10-0.90`` is within the noise of 13 pages.

    py -3.12 tools/eval_product.py --data datasets/e13_v7_clean \
        --cand e166=F:/Downloads/e166_os51_hvac_layer16/fold0/val_scores.npz@0.5,0.7 \
        --cand e169=F:/Downloads/e169_os54_hvac_bgguard/fold0/val_scores.npz@0.5,0.85

Each candidate is reported at its best threshold by POLY50 among the listed ones (and at every listed threshold in ``--all``).
For the deploy choice keep using ``select_by_product.py``; this tool is for comparing versions.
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

FULL_SHARE = 0.95
_W: dict = {}


def _init(clf_path: str) -> None:
    import openstroke.hvac_faces as hf

    _W["clf"], _W["classes"] = hf.load_classifier(clf_path)
    _W["scores"] = {}


def _poly_match(pred_objs, gt_objs, ious=(0.5, 0.75)) -> np.ndarray:
    """(len(ious), 3) greedy 1-to-1 class-aware polygon matches [tp, pred, gt] (rules of eval_full_postproc._poly_counts)."""
    import shapely
    from shapely.geometry import Polygon

    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import ANY_REDUCER, base6

    def polys(objs, gt):
        out, cls, anyr = [], [], []
        for o in objs:
            b = base6(o.get("shape_name") or "")
            v = o.get("vertices") or []
            if b is None or len(v) < 3:
                continue
            pg = Polygon(np.asarray(v, float)).buffer(0)
            if pg.geom_type == "MultiPolygon":
                pg = max(pg.geoms, key=lambda q: q.area)
            if pg.geom_type == "Polygon" and pg.area > 0:
                out.append(pg)
                cls.append(merge6_any(b))
                anyr.append(gt and b == ANY_REDUCER)
        return out, cls, anyr

    pp, pc, _ = polys(pred_objs, False)
    gp, gc, ga = polys(gt_objs, True)
    res = np.zeros((len(ious), 3), np.int64)
    res[:, 1], res[:, 2] = len(pp), len(gp)
    if not pp or not gp:
        return res
    tr = shapely.STRtree(gp)
    pairs = []
    for pi, p1 in enumerate(pp):
        for gi in tr.query(p1, predicate="intersects"):
            gi = int(gi)
            if pc[pi] != gc[gi] and not (ga[gi] and pc[pi] in (4, 5)):
                continue
            ia = p1.intersection(gp[gi]).area
            pairs.append((ia / max(p1.area + gp[gi].area - ia, 1e-9), pi, gi))
    pairs.sort(reverse=True)
    for k, t in enumerate(ious):
        up, ug = set(), set()
        for iou, pi, gi in pairs:
            if iou >= t and pi not in up and gi not in ug:
                up.add(pi)
                ug.add(gi)
        res[k, 0] = len(up)
    return res


def _page(job):
    cand, spath, thr, stem, npz_path, gt_path = job
    import openstroke.hvac_faces as hf
    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import HVAC_CLASSES, assign_objects, base6, class_of
    from openstroke.relabel import page_segments_of

    with np.load(npz_path, allow_pickle=True) as z:
        need = ("segments", "shape_offsets", "label", "length", "op_counts", "width", "type_code", "fill_opacity", "oinst", "ocls")
        d = {k: z[k] for k in need if k in z.files}
    segs = page_segments_of(d)
    y = d["label"].astype(bool)
    L = d["length"].astype(np.float64)
    n = len(y)
    if spath not in _W["scores"]:
        _W["scores"] = {spath: np.load(spath, allow_pickle=True)}
    sc = _W["scores"][spath]
    idx = sc[f"{stem}__index"].astype(np.int64)
    prob = np.zeros(n)
    prob[idx] = sc[stem].astype(np.float64)
    group_objs = None
    if f"{stem}__ginst" in sc.files:
        gm = np.full(n, -1, np.int64)
        gm[idx] = sc[f"{stem}__ginst"]
        group_objs = {"instance_id": gm, "cluster_ids": sc[f"{stem}__gcids"], "cluster_probs": sc[f"{stem}__gcprobs"]}
    objs, _, _ = hf.faces_first_hybrid(segs, prob, d["op_counts"][:, 1] > 0, L, _W["clf"], _W["classes"], group_objs, thr=thr, attrs=d)
    objs6 = [dict(o, shape_name=HVAC_CLASSES[merge6_any(base6(o["shape_name"]))]) for o in objs if base6(o.get("shape_name")) is not None]
    pcls = np.array([class_of(o["shape_name"]) for o in objs6] or [0], np.int64)
    _, pinst, _ = assign_objects(segs, objs6, prob >= thr, by_edge=True)
    # FULL: GT objects of >= 2 strokes whose strokes sit >= 95 % in one predicted object of the same (merged) class
    raw_oi, raw_oc = d["oinst"], d["ocls"]
    ok = np.flatnonzero(y & (raw_oi >= 0) & (raw_oc > 0))
    full = np.zeros(2, np.int64)
    for gid in np.unique(raw_oi[ok]).tolist():
        m = ok[raw_oi[ok] == gid]
        if len(m) < 2:
            continue
        cm = int(np.bincount(raw_oc[m], weights=L[m]).argmax())
        b6 = base6(HVAC_CLASSES[cm]) if 0 < cm < len(HVAC_CLASSES) else None
        if b6 is None:
            continue
        full[1] += 1
        pm = pinst[m]
        hit = pm >= 0
        if not hit.any():
            continue
        share = np.bincount(pm[hit], weights=L[m][hit], minlength=len(objs6))
        best = int(share.argmax())
        if share[best] >= FULL_SHARE * L[m].sum() and merge6_any(base6(HVAC_CLASSES[int(pcls[best])])) == merge6_any(b6):
            full[0] += 1
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8")) if Path(gt_path).exists() else []
    poly = _poly_match(objs, gt) if gt else np.zeros((2, 3), np.int64)
    return cand, thr, stem, poly, full


def f2(c) -> float:
    p, r = c[0] / max(c[1], 1e-9), c[0] / max(c[2], 1e-9)
    return 5 * p * r / max(4 * p + r, 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cand", action="append", required=True, help="name=scores.npz@thr[,thr...] (repeat; the first is the reference)")
    ap.add_argument("--clf", type=Path, default=ROOT / "models" / "hvac_faces.joblib")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--all", action="store_true", help="print every listed threshold, not only each candidate's best")
    ap.add_argument("--out", type=Path, default=None, help="JSON report")
    a = ap.parse_args()

    cands = []
    for spec in a.cand:
        name, rest = spec.split("=", 1)
        path, _, thrs = rest.rpartition("@")
        cands.append((name, path, [float(t) for t in thrs.split(",")]))
    first = np.load(cands[0][1], allow_pickle=True)
    stems = sorted(s for s in first.files if "__" not in s)
    jobs = [(name, path, t, st, str(a.data / f"{st}.npz"), str(a.data / "gt" / f"{st}.json"))
            for name, path, thrs in cands for t in thrs for st in stems]
    res: dict = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(a.clf),)) as ex:
        for cand, thr, stem, poly, full in ex.map(_page, jobs, chunksize=1):
            res.setdefault((cand, thr), {})[stem] = (poly, full)

    def summary(per):
        P = np.stack([per[s][0] for s in stems])          # (pages, 2, 3)
        Fu = np.stack([per[s][1] for s in stems])         # (pages, 2)
        tot = P.sum(0)
        worst = min(f2(P[i, 0]) for i in range(len(stems)) if P[i, 0, 2] > 0)
        return {"POLY50": f2(tot[0]), "POLY75": f2(tot[1]), "R50": tot[0, 0] / max(tot[0, 2], 1), "P50": tot[0, 0] / max(tot[0, 1], 1),
                "FULL": Fu[:, 0].sum() / max(Fu[:, 1].sum(), 1), "FPobj": (tot[0, 1] - tot[0, 0]) / len(stems), "worst": worst}, P, Fu

    best = {}
    print(f"{len(stems)} val pages | POLY50 / POLY75 class-aware polygon F2 | FULL = GT objects (>=2 strokes) >= {FULL_SHARE:.0%} in one object")
    print(f"{'candidate':14s} {'thr':>5s} | {'POLY50':>7s} {'P':>6s} {'R':>6s} | {'POLY75':>7s} | {'FULL':>6s} | {'FPobj/pg':>8s} | worst")
    for name, _, thrs in cands:
        rows = [(t,) + summary(res[(name, t)]) for t in thrs]
        bt = max(rows, key=lambda r: r[1]["POLY50"])
        best[name] = bt
        for t, s, _, _ in (rows if a.all else [bt]):
            print(f"{name:14s} {t:5.2f} | {s['POLY50']:7.4f} {s['P50']:6.3f} {s['R50']:6.3f} | {s['POLY75']:7.4f} | {s['FULL']:6.3f} | "
                  f"{s['FPobj']:8.1f} | {s['worst']:.3f}")
    ref = cands[0][0]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(stems), size=(a.boot, len(stems)))
    _, rP, rF = best[ref][1:]

    def boot_stats(P, F):
        T = P[idx].sum(1)                                  # (boot, 2, 3)
        def f2v(c):
            p = c[..., 0] / np.maximum(c[..., 1], 1e-9)
            r = c[..., 0] / np.maximum(c[..., 2], 1e-9)
            return 5 * p * r / np.maximum(4 * p + r, 1e-9)
        Fs = F[idx].sum(1)
        return f2v(T[:, 0]), f2v(T[:, 1]), Fs[:, 0] / np.maximum(Fs[:, 1], 1)

    r50, r75, rfu = boot_stats(rP, rF)
    print(f"\npaired bootstrap vs {ref} ({a.boot} page resamples): mean diff [90% interval] and P(candidate better)")
    report = {"pages": stems, "best": {}, "vs_ref": {}}
    for name, _, _ in cands:
        t, s, P, F = best[name]
        report["best"][name] = {"thr": t, **{k: float(v) for k, v in s.items()}}
        if name == ref:
            continue
        c50, c75, cfu = boot_stats(P, F)
        out = {}
        for lab, d in (("POLY50", c50 - r50), ("POLY75", c75 - r75), ("FULL", cfu - rfu)):
            lo, hi = np.percentile(d, [5, 95])
            out[lab] = {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_better": float((d > 0).mean())}
        report["vs_ref"][name] = out
        print(f"  {name:14s} " + " | ".join(f"{k} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] P={v['p_better']:.2f}" for k, v in out.items()))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
