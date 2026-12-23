"""Build `datasets/e13_v13_missing_labels` from the frozen `datasets/e13_v12_obj7_verified` + the reviewed `decisions.json`.

Only cases a person marked `yes` become labels, with the class that person chose. `outline` (a real object, wrong outline) and `no` add
nothing and are kept in the changelog. The parent dataset is only read. Cases with `@L` are existing labels whose class was in doubt: `yes`
gives the label the chosen class, `no` keeps it.

For every added object: its polygon goes to the end of the page's wall objects in `gt/<stem>.json`, and the strokes that draw it get
`label`, `ocls`, `oinst`, `octr` (and `pc_*`):
  - unlabelled strokes that `object_strokes` (the rule that built the existing labels) and `assign_objects` give to the new object;
  - labelled strokes that lie on the new outline but less than half on the outline of the object they belonged to, as long as that
    object keeps at least one stroke.

    py -3.12 research/dataset_history/e13_v13_missing_labels/build_e13_v13.py --auto     # every page, check, zip
    py -3.12 research/dataset_history/e13_v13_missing_labels/build_e13_v13.py --out DIR --decisions FILE --no-zip   # trial
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import shapely
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC = ROOT / "datasets" / "e13_v12_obj7_verified"
HERE = Path(__file__).resolve().parent
NAME = "e13_v13_missing_labels"
DUP_IOU = 0.5


def wall_indices(objs: list[dict]) -> list[int]:
    """Positions in the gt list that `oinst` counts (everything but the side-wall outlets)."""
    from openstroke.objects import MIENG_GIO_CLS, class_of

    return [i for i, o in enumerate(objs) if 1 <= class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS and len(o.get("vertices") or []) >= 3]


def _on_outline(segs, polys: list, tol: float = 1.2) -> np.ndarray:
    """(shape, polygon) share of each shape's length within ``tol`` pt of the polygon's outline."""
    n = len(segs.shape_offsets) - 1
    ln = np.hypot(*(segs.seg[:, 2:] - segs.seg[:, :2]).T)
    tot = np.maximum(np.bincount(segs.owner, ln, n), 1e-9)
    lines = shapely.linestrings(segs.seg.reshape(-1, 2, 2))
    tree, out = shapely.STRtree(lines), np.zeros((n, len(polys)), np.float32)
    for j, p in enumerate(polys):
        band = p.exterior.buffer(tol)
        hit = tree.query(band, predicate="intersects")
        out[:, j] = np.bincount(segs.owner[hit], shapely.length(shapely.intersection(lines[hit], band)), n) / tot
    return out


def build_page(job: tuple) -> dict:
    from openstroke.objects import assign_objects
    from openstroke.relabel import STYLE_KEYS, object_strokes, page_segments_of

    stem, adds, names, out, relabel = job
    out = Path(out)
    objs = json.loads((SRC / "gt" / f"{stem}.json").read_text(encoding="utf-8"))
    ids = wall_indices(objs)
    wall = [objs[i] for i in ids]
    rest = [o for i, o in enumerate(objs) if i not in set(ids)]
    with np.load(SRC / f"{stem}.npz", allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    for i, c in relabel.items():
        wall[i] = {**wall[i], "shape_name": c, "shape_name_before_review": wall[i]["shape_name"]}
    taken = [Polygon(o["vertices"]).buffer(0) for o in wall]
    new, skipped = [], []
    for a in adds:
        p = Polygon(a["xy"]).buffer(0)
        dup = max((q.intersection(p).area / max(q.union(p).area, 1e-9) for q in taken if q.intersects(p)), default=0.0)
        if dup >= DUP_IOU:
            skipped.append(a["id"])
            continue
        taken.append(p)
        new.append((a, p))
    n0 = len(wall)
    every = wall + [{"shape_name": a["class"], "vertices": a["xy"], "source": f"review:{a['id']}"} for a, _ in new]
    geo = [{"shape_name": "Duct", "vertices": o["vertices"]} for o in every]
    segs, length = page_segments_of(d), d["length"].astype(np.float64)
    y, oi, oc, ct = d["label"].astype(bool), d["oinst"].astype(np.int32), d["ocls"].copy(), d["octr"].copy()
    y0 = y.copy()
    for i, c in relabel.items():
        oc[y & (oi == i)] = names.index(c)
    if relabel and "pc_shape" in d:
        d["pc_cls"] = d["pc_cls"].copy()
        for i, c in relabel.items():
            d["pc_cls"][(d["pc_inst"] == i) & (d["pc_cls"] > 0)] = names.index(c)
    n_moved, no_stroke = 0, []
    if new:
        lab = object_strokes("hvac", geo, segs, {k: d[k] for k in (*STYLE_KEYS, "op_counts")}, length) & ~y
        inst = assign_objects(segs, geo, lab, by_edge=True)[1]
        near = np.zeros(len(y), bool)
        on_new = _on_outline(segs, [p for _, p in new])
        near = y & (on_new.max(1) >= 0.5)
        old = np.unique(oi[near & (oi >= 0)])
        on_old = _on_outline(segs, [taken[i] for i in old]) if len(old) else np.zeros((len(y), 0))
        at = {int(o): j for j, o in enumerate(old)}
        left = Counter(oi[y & (oi >= 0)].tolist())
        for j, (a, p) in enumerate(new):
            g, c = n0 + j, names.index(a["class"])
            mine = np.flatnonzero(lab & (inst == g)).tolist()
            for s in np.flatnonzero(near & (on_new.argmax(1) == j)).tolist():
                o = int(oi[s])
                if 0 <= o < n0 and on_old[s, at[o]] < 0.5 and left[o] > 1:
                    left[o] -= 1
                    n_moved += 1
                    mine.append(s)
            if not mine:
                no_stroke.append(a["id"])
                continue
            y[mine], oi[mine], oc[mine] = True, g, c
            ct[mine] = np.asarray(shapely.centroid(p).coords[0], np.float32)
        if "pc_shape" in d:
            sh = d["pc_shape"].astype(np.int64)
            chg = (d["pc_inst"] != oi[sh]) | (d["label"][sh].astype(bool) != y[sh])
            for k, v in (("pc_inst", oi), ("pc_cls", oc), ("pc_fg", y)):
                d[k] = d[k].copy()
                d[k][chg] = v[sh[chg]].astype(d[k].dtype)
    d.update(label=y.astype(d["label"].dtype), oinst=oi.astype(d["oinst"].dtype), ocls=oc.astype(d["ocls"].dtype), octr=ct)
    np.savez_compressed(out / f"{stem}.npz", **d)
    (out / "gt" / f"{stem}.json").write_text(json.dumps(every + rest, ensure_ascii=False), encoding="utf-8")
    return {"stem": stem, "relabelled": {str(i): c for i, c in relabel.items()}, "added": [a["id"] for a, _ in new], "duplicates_skipped": skipped, "objects_before": n0, "objects_after": len(every),
            "strokes_added": int((y & ~y0).sum()), "strokes_moved_from_neighbour": n_moved, "added_without_own_stroke": no_stroke}


def check_page(job: tuple) -> list[str]:
    """gt <-> npz, and nothing changed beyond what the review allows."""
    from openstroke.poly_brep import map_gt_poly_name

    stem, names, out, relabel = job
    out, bad = Path(out), []
    old_gt = json.loads((SRC / "gt" / f"{stem}.json").read_text(encoding="utf-8"))
    gt = json.loads((out / "gt" / f"{stem}.json").read_text(encoding="utf-8"))
    ids, old_ids = wall_indices(gt), wall_indices(old_gt)
    want = [{**old_gt[i], "shape_name": relabel[n], "shape_name_before_review": old_gt[i]["shape_name"]} if n in relabel else old_gt[i] for n, i in enumerate(old_ids)]
    if want != [gt[i] for i in ids[: len(old_ids)]]:
        bad.append("an existing label changed")
    with np.load(SRC / f"{stem}.npz", allow_pickle=True) as a, np.load(out / f"{stem}.npz", allow_pickle=True) as b:
        targets = {"label", "ocls", "oinst", "octr", "pc_inst", "pc_cls", "pc_fg"}
        if set(a.files) != set(b.files):
            bad.append("array list changed")
        for k in a.files:
            if k not in targets and not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"):
                bad.append(f"input array {k} changed")
        y, oi, oc, y0, oi0, oc0 = b["label"].astype(bool), b["oinst"], b["ocls"], a["label"].astype(bool), a["oinst"], a["ocls"]
        if (y0 & ~y).any():
            bad.append("a labelled stroke lost its label")
        same = oi == oi0
        exp = oc0.copy()
        for n, c in relabel.items():
            exp[y0 & (oi0 == n)] = names.index(c)
        if not np.array_equal(oc[same], exp[same]) or (oi[~same] < len(old_ids)).any():
            bad.append("a stroke changed outside the added objects")
        if set(np.unique(oi0[oi0 >= 0]).tolist()) - set(np.unique(oi[oi >= 0]).tolist()):
            bad.append("an existing object lost all its strokes")
        if len(oi) and int(oi.max()) >= len(ids):
            bad.append("oinst out of range")
        for g in np.unique(oi[(oi >= len(old_ids))]).tolist():
            want = map_gt_poly_name(gt[ids[g]]["shape_name"], names)[0]
            if not (oc[oi == g] == want).all():
                bad.append(f"class of object {g} differs between gt and npz")
        if "pc_shape" in b.files:
            ch = b["pc_inst"] != a["pc_inst"]
            sh = b["pc_shape"].astype(np.int64)
            if not np.array_equal(b["pc_inst"][ch], oi[sh[ch]]) or not np.array_equal(b["pc_cls"][ch], oc[sh[ch]]):
                bad.append("piece targets differ from stroke targets")
    return [f"{stem}: {m}" for m in bad]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "datasets" / NAME))
    ap.add_argument("--decisions", default=str(HERE / "decisions.json"))
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--auto", action="store_true", help="also apply auto_decisions.json (clear cases the user left to the agent)")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first (datasets are never overwritten)")
    manifest = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["obj_class_names"]
    cases = {q["id"]: (p["stem"], p["split"], q) for p in json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["pages"] for q in p["cases"]}
    listed = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    cases.update({q["id"]: (p["stem"], "old", q) for p in listed.get("relabel", []) for q in p["cases"]})
    person = json.loads(Path(a.decisions).read_text(encoding="utf-8"))["items"]
    auto = json.loads((HERE / "auto_decisions.json").read_text(encoding="utf-8"))["items"] if a.auto else {}
    items = {**auto, **person}  # a person's decision always wins
    unknown = [i for i in items if i not in cases]
    if unknown:
        raise SystemExit(f"decisions for unknown cases: {unknown[:5]}")
    adds: dict[str, list[dict]] = {}
    relabel: dict[str, dict[int, str]] = {}
    for i, v in sorted(items.items()):
        if "@L" in i:
            if v["choice"] == "yes" and v["class"] != cases[i][2]["was"]:
                relabel.setdefault(cases[i][0], {})[int(i.split("@L")[1])] = v["class"]
        elif v["choice"] == "yes":
            adds.setdefault(cases[i][0], []).append({"id": i, "class": v["class"], "xy": cases[i][2]["xy"]})
    stems = sorted(r["stem"] for r in manifest["records"] if (SRC / f"{r['stem']}.npz").is_file())
    (out / "gt").mkdir(parents=True)
    for s in stems:
        if s not in adds and s not in relabel:
            shutil.copy2(SRC / f"{s}.npz", out / f"{s}.npz")
            shutil.copy2(SRC / "gt" / f"{s}.json", out / "gt" / f"{s}.json")
    with ProcessPoolExecutor(a.workers) as ex:
        log = list(ex.map(build_page, [(s, adds.get(s, []), names, str(out), relabel.get(s, {})) for s in stems if s in adds or s in relabel]))
        bad = [m for r in ex.map(check_page, [(s, names, str(out), relabel.get(s, {})) for s in stems if s in adds or s in relabel]) for m in r]
    for f in ("folds.json", "folds_gt20.json"):
        shutil.copy2(SRC / f, out / f)
    manifest.update(schema_version="openstroke.e13_v13.v1", parent_dataset="datasets/e13_v12_obj7_verified")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    count = {sp: dict(Counter(v["choice"] for i, v in items.items() if cases[i][1] == sp)) for sp in ("val", "train", "old")}
    total = {sp: sum(c[1] == sp for c in cases.values()) for sp in ("val", "train", "old")}
    change = {"version": NAME, "parent": "datasets/e13_v12_obj7_verified", "cases": total, "decisions": count, "decided_by": {"person": len(person), "agent": len(set(auto) - set(person))}, "pages_changed": len(log),
              "labels_with_new_class": sum(len(v) for v in relabel.values()), "objects_added": sum(len(r["added"]) for r in log), "class_changed_by_reviewer": sum("@L" not in i and v["choice"] == "yes" and v["class"] != cases[i][2].get("was", cases[i][2]["cls"]) for i, v in items.items()),
              "strokes_added": sum(r["strokes_added"] for r in log), "strokes_moved_from_neighbour": sum(r["strokes_moved_from_neighbour"] for r in log),
              "added_without_own_stroke": sum(len(r["added_without_own_stroke"]) for r in log), "duplicates_skipped": sum(len(r["duplicates_skipped"]) for r in log),
              "mismatches": bad, "pages": log}
    trial = a.no_zip
    (out if trial else HERE).joinpath("changelog.json").write_text(json.dumps(change, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in change.items() if k != "pages"}, ensure_ascii=False, indent=1))
    if bad:
        return 1
    if not trial:
        dst = ROOT / "datasets" / f"openstroke_hvac_{NAME}_data.zip"
        if dst.exists():
            raise SystemExit(f"{dst} exists; move it away first")
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(q for q in out.rglob("*") if q.is_file()):
                z.write(p, f"{NAME}/{p.relative_to(out).as_posix()}")
        with zipfile.ZipFile(dst) as z:
            assert z.testzip() is None
        print(dst, f"{dst.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
