"""Attribute every FIRE post-processing error on live pages to model vs post-processing (F278, AGENTS.md §0.15).

For each page with model scores (``openstroke scores`` npz, several allowed) the current decoder runs twice — with and without
main/branch smoothing — and errors are split by cause, in pt of pipe length (fittings in counts):

  FN  model_miss   GT pipe not covered even by the raw picked strokes (prob >= thr) decoded alone
      post_loss    covered by the raw picked strokes but lost by post-processing
  FP  model        predicted pipe off GT whose strokes the model picked (line score >= thr)
      hysteresis   predicted pipe off GT added by low-score auto-accept (line score < thr)
  CLS model_ok_post_flip   model's line class right, smoothing flipped it wrong   (post-processing bug)
      model_wrong_fixed    model wrong, smoothing fixed it
      model_wrong_kept     model wrong, smoothing left it wrong
  FIT extra_on_fp / extra_on_true, missing, wrong_type

    py -3.12 tools/fire_error_groups.py --scores val_scores.npz train_subset.npz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SCORES: list = []
KEYS = ("gt_len", "fn_model_miss", "fn_post_loss", "pred_len", "fp_model", "fp_hysteresis",
        "cls_model_ok_post_flip", "cls_model_wrong_fixed", "cls_model_wrong_kept", "cls_ok",
        "fit_gt", "fit_pred", "fit_extra_on_fp", "fit_extra_on_true", "fit_missing", "fit_wrong_type", "neg_fp")


def _init(paths: list[str], skip: tuple[str, ...] = ()) -> None:
    _SCORES[:] = [np.load(p, allow_pickle=True) for p in paths]
    if skip:   # ablation: drop smoothing steps (ring, parallel, bridge, chain, shape)
        import functools

        import openstroke.line_decoder as ld

        ld._smooth_fire_topology = functools.partial(ld._smooth_fire_topology, skip=frozenset(skip))


def _arr(lines: list) -> np.ndarray:
    return np.array([[*ln["vertices"][0], *ln["vertices"][1]] for ln in lines], float).reshape(-1, 4)


def _cover(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Covered fraction of each ``src`` segment by collinear ``ref`` segments (AI_Takeoff tolerances)."""
    from openstroke.line_decoder import _collinear_covered_length

    out = np.zeros(len(src))
    if not len(ref):
        return out
    for i, s in enumerate(src):
        L = float(np.hypot(s[2] - s[0], s[3] - s[1]))
        out[i] = _collinear_covered_length(s[None], ref) / max(L, 1e-9)
    return out


def _page(job: tuple[str, str, float]) -> tuple[str, dict | None, list]:
    stem, path, thr = job
    from scipy.spatial import cKDTree

    import openstroke.line_decoder as ld
    from openstroke.relabel import page_segments_of

    sc = next((z for z in reversed(_SCORES) if stem in z.files), None)
    if sc is None:
        return stem, None, []
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in ("segments", "shape_offsets", "label", "length")}
        attrs = {k: z[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in z.files}
    segs = page_segments_of(d)
    y = d["label"].astype(np.int64)
    L = d["length"].astype(float)
    n = len(y)
    idx = sc[f"{stem}__index"]
    prob = np.zeros(n)
    prob[idx] = sc[stem]
    cp = np.zeros((n, 3))
    cp[:, 0] = 1.0
    cp[idx] = sc[f"{stem}__cls_prob"]
    tc = attrs.get("type_code")
    names = ("other", "main", "branch")
    fin = ld.decode_fire_network(segs, prob, cp, L, thr=thr, class_names=names, attrs=attrs)
    c = dict.fromkeys(KEYS, 0.0)
    if not (y > 0).any():
        c["neg_fp"] = float(sum(ln["length"] for ln in fin["lines"]))
        return stem, c, []
    raw = ld.decode_fire_network(segs, prob, cp, L, thr=thr, class_names=names, attrs=attrs, smooth_topo=False)
    picked = ld.decode_lines(segs, (prob >= thr).astype(float), 0.5, type_code=tc)["lines"]
    gt = ld.decode_lines(segs, (y > 0).astype(float), 0.5, type_code=tc)
    gm = _arr(ld.decode_lines(segs, (y == 1).astype(float), 0.5, type_code=tc)["lines"])
    gb = _arr(ld.decode_lines(segs, (y == 2).astype(float), 0.5, type_code=tc)["lines"])
    G, P, K = _arr(gt["lines"]), _arr(fin["lines"]), _arr(picked)
    Lg = np.hypot(G[:, 2] - G[:, 0], G[:, 3] - G[:, 1])
    Lp = np.hypot(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    cov_fin, cov_pick = _cover(G, P), _cover(G, K)
    c["gt_len"] = float(Lg.sum())
    c["fn_model_miss"] = float((Lg * np.clip(1 - cov_pick, 0, 1)).sum())
    c["fn_post_loss"] = float((Lg * np.clip(cov_pick - cov_fin, 0, 1)).sum())
    pg = _cover(P, G)
    sc_line = np.array([ln["score"] for ln in fin["lines"]])
    c["pred_len"] = float(Lp.sum())
    off = Lp * np.clip(1 - pg, 0, 1)
    c["fp_model"] = float(off[sc_line >= thr].sum())
    c["fp_hysteresis"] = float(off[sc_line < thr].sum())
    cm, cb = _cover(P, gm), _cover(P, gb)
    truth = np.where(cm >= 0.5, "main", np.where(cb >= 0.5, "branch", ""))
    events = []
    for i, (lf, lr) in enumerate(zip(fin["lines"], raw["lines"])):
        t = truth[i]
        if not t:
            continue
        ok_r, ok_f = lr["pipe_class"] == t, lf["pipe_class"] == t
        k = ("cls_ok" if ok_f else "cls_model_ok_post_flip") if ok_r else ("cls_model_wrong_fixed" if ok_f else "cls_model_wrong_kept")
        c[k] += float(Lp[i])
        if k == "cls_model_ok_post_flip":
            events.append(("flip", lf["vertices"], round(float(Lp[i]), 1)))
    pf, gf = fin["fittings"], gt["fittings"]
    c["fit_gt"], c["fit_pred"] = len(gf), len(pf)
    Pf = np.array([f["point"] for f in pf], float).reshape(-1, 2)
    Gf = np.array([f["point"] for f in gf], float).reshape(-1, 2)
    up: dict[int, int] = {}
    if len(Pf) and len(Gf):
        dd, jj = cKDTree(Gf).query(Pf, distance_upper_bound=4.0)
        used: set[int] = set()
        for dv, i, j in sorted((float(dv), i, int(j)) for i, (dv, j) in enumerate(zip(dd, jj)) if np.isfinite(dv)):
            if i not in up and j not in used:
                up[i] = j
                used.add(j)
    fp_pts = []
    for i in range(len(P)):
        if pg[i] < 0.5:
            fp_pts += [P[i, :2], P[i, 2:]]
    fpt = cKDTree(np.array(fp_pts)) if fp_pts else None
    for i, f in enumerate(pf):
        if i in up:
            if f["shape_name"] != gf[up[i]]["shape_name"]:
                c["fit_wrong_type"] += 1
                events.append(("wrong_type", f["point"], f"{gf[up[i]]['shape_name']}->{f['shape_name']}"))
            continue
        on_fp = fpt is not None and fpt.query(f["point"], distance_upper_bound=2.5)[0] < np.inf
        c["fit_extra_on_fp" if on_fp else "fit_extra_on_true"] += 1
        if not on_fp:
            events.append(("extra_on_true", f["point"], f["shape_name"]))
    c["fit_missing"] = float(len(gf) - len(up))
    return stem, c, events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/fire_3cls_v5")
    ap.add_argument("--thr", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--events", type=int, default=0, help="print up to N post-processing events per page")
    ap.add_argument("--skip", nargs="*", default=[], help="smoothing steps to switch off: ring parallel bridge chain shape")
    ap.add_argument("--summary", action="store_true", help="cohort totals only")
    args = ap.parse_args()
    man = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    split = {r["stem"]: r["split"] for r in man["records"]}
    jobs = [(s, str(args.data / f"{s}.npz"), args.thr) for s in split]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=([str(p) for p in args.scores], tuple(args.skip))) as ex:
        rows = [r for r in ex.map(_page, jobs, chunksize=2) if r[1] is not None]
    for name, keep in (("Train", "train"), ("Val", "val"), ("ALL", None)):
        rs = [c for s, c, _ in rows if keep is None or split[s] == keep]
        if not rs:
            continue
        t = {k: sum(c[k] for c in rs) for k in KEYS}
        pos = sum(1 for c in rs if c["gt_len"] > 0)
        cls_tot = max(t["cls_ok"] + t["cls_model_ok_post_flip"] + t["cls_model_wrong_fixed"] + t["cls_model_wrong_kept"], 1e-9)
        print(f"== {name}: {pos} pos pages, {len(rs) - pos} neg pages")
        print(f"  FN  {t['fn_model_miss'] + t['fn_post_loss']:8.0f} pt of {t['gt_len']:.0f}: model_miss {t['fn_model_miss']:.0f}, post_loss {t['fn_post_loss']:.0f}")
        print(f"  FP  {t['fp_model'] + t['fp_hysteresis']:8.0f} pt of {t['pred_len']:.0f}: model {t['fp_model']:.0f}, hysteresis {t['fp_hysteresis']:.0f} | neg pages FP {t['neg_fp']:.0f} pt")
        print(f"  CLS of {cls_tot:.0f} pt: model_ok_post_flip {t['cls_model_ok_post_flip']:.0f} ({100 * t['cls_model_ok_post_flip'] / cls_tot:.2f}%), "
              f"model_wrong_fixed {t['cls_model_wrong_fixed']:.0f}, model_wrong_kept {t['cls_model_wrong_kept']:.0f} ({100 * t['cls_model_wrong_kept'] / cls_tot:.2f}%)")
        print(f"  FIT gt {t['fit_gt']:.0f} pred {t['fit_pred']:.0f}: extra_on_fp {t['fit_extra_on_fp']:.0f}, extra_on_true {t['fit_extra_on_true']:.0f}, "
              f"missing {t['fit_missing']:.0f}, wrong_type {t['fit_wrong_type']:.0f}")
    print("\nper page (pt / counts): FNpost FPhyst flip kept | fit extra_true wrong_type missing")
    for s, c, ev in sorted(rows, key=lambda r: -(r[1]["fn_post_loss"] + r[1]["fp_hysteresis"] + r[1]["cls_model_ok_post_flip"] + 20 * r[1]["fit_extra_on_true"])):
        if c["gt_len"] <= 0:
            if c["neg_fp"] > 0:
                print(f"  {split[s]:5s} {s:36s} NEG fp {c['neg_fp']:.0f} pt")
            continue
        print(f"  {split[s]:5s} {s:36s} {c['fn_post_loss']:6.0f} {c['fp_hysteresis']:6.0f} {c['cls_model_ok_post_flip']:6.0f} {c['cls_model_wrong_kept']:6.0f} | "
              f"{c['fit_extra_on_true']:3.0f} {c['fit_wrong_type']:3.0f} {c['fit_missing']:3.0f}")
        for e in ev[: args.events]:
            print("       ", e)


if __name__ == "__main__":
    main()
