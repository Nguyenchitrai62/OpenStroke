"""Page triage for the Viewer pages of e12 (user 2026-11-23: keep pages with many pipe objects, drop pages that are both sparse and noisy).

Per page, from the labels and the strokes only (no model run):
  objects          Viewer objects of the 6 classes
  label_pt         stroke length labelled pipe in e12 (length-weighted, the training target)
  label_share      label_pt / all stroke length of the page
  on_stroke        share of the polygons' boundary (sampled every STEP pt) within TOL pt of a stroke: low = polygons drawn off the
                   drawing (sloppy or shifted labels), i.e. noise in the stroke target
  off_objects      objects whose own boundary is < 0.5 on strokes
With saved model scores (val pages) also the model's F2 against the labels and the length it adds / misses.
Verdict (fixed before looking at the review): drop when objects < MIN_OBJ and on_stroke < MIN_ON, review when one of the two fails,
keep otherwise; rank = objects * on_stroke (pages with many well-drawn objects first).

    py -3.12 tools/viewer_page_quality.py <out.csv> [data dir e12] [score pack] [scores.npz] [thr]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from make_relabel_package import CLASSES, general

STEP, TOL = 2.0, 1.5
MIN_OBJ, MIN_ON = 30, 0.6


def boundary_points(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points every STEP pt along a closed polygon -> (points, edge-owner index unused)."""
    w = np.r_[v, v[:1]]
    pts = []
    for a, b in zip(w[:-1], w[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / STEP)))
        t = (np.arange(n) + 0.5) / n
        pts.append(a + t[:, None] * (b - a))
    return np.concatenate(pts), None


def page_quality(npz: Path, objs: list[dict]) -> dict:
    import shapely
    with np.load(npz) as z:
        seg, y, L = z["segments"].astype(float), z["label"] > 0, z["length"].astype(float)
    lines = shapely.linestrings(seg.reshape(-1, 2, 2))
    tree = shapely.STRtree(lines)
    on, off_objects, tot = 0, 0, 0
    for o in objs:
        v = np.asarray(o["vertices"], float)
        p, _ = boundary_points(v)
        hit = np.zeros(len(p), bool)
        idx = tree.query(shapely.points(p), predicate="dwithin", distance=TOL)
        hit[np.unique(idx[0])] = True
        on += int(hit.sum())
        tot += len(p)
        off_objects += int(hit.mean() < 0.5)
    return {"objects": len(objs), "label_pt": round(float(L[y].sum())), "label_share": round(float(L[y].sum() / max(L.sum(), 1e-9)), 4),
            "on_stroke": round(on / max(tot, 1), 3), "off_objects": off_objects}


def main(out, data="datasets/e12", pack="datasets/score_pack_e8_all", scores="runs_colab/e114/fold0/val_scores.npz", thr="0.3"):
    data, pack = Path(data), Path(pack)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    recs = [r for r in man["records"] if r.get("status") == "ok" and r["stem"].startswith("vw_")]
    sc = np.load(scores) if scores and Path(scores).exists() else None
    rows = []
    for k, r in enumerate(recs, 1):
        st = r["stem"]
        objs = [o for o in json.loads((pack / "gt" / f"{st}.json").read_text(encoding="utf-8"))
                if general(o.get("shape_name")) in CLASSES and len(o.get("vertices") or []) >= 3]
        q = page_quality(data / r["npz"], objs)
        row = {"stem": st, "split": r.get("split"), "pdf": r["filename"], "page": int(r["page_number"]), **q}
        if sc is not None and st in sc.files:
            from review_to_aitakeoff import disagreement_objects
            _, m = disagreement_objects(data / r["npz"], sc, st, float(thr))
            row.update({"model_f2": round(m["f2"], 3), "model_added_pt": round(m["added_pt"]), "model_missed_pt": round(m["missed_pt"])})
        bad_n, bad_on = q["objects"] < MIN_OBJ, q["on_stroke"] < MIN_ON
        row["verdict"] = "drop" if bad_n and bad_on else ("review" if bad_n or bad_on else "keep")
        row["rank"] = round(q["objects"] * q["on_stroke"], 1)
        rows.append(row)
        print(f"[{k}/{len(recs)}] {st} {row['verdict']} obj {q['objects']} on {q['on_stroke']}", flush=True)
    rows.sort(key=lambda r: -r["rank"])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter(r["verdict"] for r in rows), "->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
