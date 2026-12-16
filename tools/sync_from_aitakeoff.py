"""Read the reviewed labels back from AI_Takeoff into per-stroke training targets (user 2026-11-23: review and fix in AI_Takeoff, the
dataset must be true / false per vector stroke).

The review ground truth (tools/review_to_aitakeoff.py --view strokes) holds every true stroke as an open polyline named by its class.
In AI_Takeoff the user can
  - delete a line object            -> those strokes become false;
  - rename a line object's class    -> its strokes get that class;
  - draw a polygon / box with a class name around missing ducts -> the free strokes inside become true, chosen with the same rule
    as the relabel kit (tools/relabel_kit.select_strokes: >= 80 % of the stroke inside, dominant line styles, hatch dropped).
Line objects are matched back to the page's shapes by their exact segment end points, so nothing is guessed.
Object ids: shapes that keep an object from the previous target keep it; strokes added by one AI_Takeoff object form one new object.

Writes <out>/<stem>/relabel_strokes.npz (label, oinst, ocls as e12) + info.json, and <out>/sync_report.csv (per page: true length
before / after, line objects not matched). Read only on AI_Takeoff (HTTP GET).

    py -3.12 tools/sync_from_aitakeoff.py <review.csv> <out dir> [--url http://127.0.0.1:8001] [--prev datasets/relabel_gemini]
        [--data datasets/e12]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from make_relabel_package import general  # noqa: E402
from relabel_kit import CLASSES, TO_IDX, FROM_IDX, select_strokes  # noqa: E402


def key(x0, y0, x1, y1):
    a, b = (round(float(x0), 2), round(float(y0), 2)), (round(float(x1), 2), round(float(y1), 2))
    return (a, b) if a <= b else (b, a)


def segment_index(seg: np.ndarray, off: np.ndarray) -> dict:
    owner = np.repeat(np.arange(len(off) - 1), np.diff(off))
    idx = {}
    for (x0, y0, x1, y1), s in zip(seg.tolist(), owner.tolist()):
        idx.setdefault(key(x0, y0, x1, y1), set()).add(s)
    return idx


def sync_page(z, prev: dict, objects: list[dict]) -> tuple[dict, dict]:
    n = len(z["length"])
    seg, off = z["segments"].astype(float), z["shape_offsets"].astype(np.int64)
    idx = segment_index(seg, off)
    label = np.zeros(n, np.uint8)
    oinst = np.full(n, -1, np.int32)
    ocls = np.zeros(n, np.int8)
    nxt = int(prev["oinst"].max()) + 1 if len(prev["oinst"]) else 0
    unmatched, polys = 0, []
    for o in objects:
        name = general(o.get("shape_name"))
        if name not in CLASSES:
            continue
        v = o.get("vertices") or []
        is_line = o.get("kind") == "line" or str(o.get("draw_mode", "")).lower() in ("polyline", "line", "segment")
        if not is_line:
            if len(v) >= 3:
                polys.append((name, np.asarray(v, float)))
            continue
        shapes = set()
        for a, b in zip(v[:-1], v[1:]):
            hit = idx.get(key(a[0], a[1], b[0], b[1]))
            if hit:
                # the same segment drawn twice (CAD duplicates): keep the copy that was true before, as the review drew it
                was = {s for s in hit if prev["label"][s] > 0}
                if "object" in o and o["object"] is not None:   # duplicates owned by two objects: the one this line was exported for
                    was = {s for s in was if int(prev["oinst"][s]) == int(o["object"])} or was
                shapes |= was or hit
            else:
                unmatched += 1
        sh = np.fromiter(shapes, np.int64) if shapes else np.zeros(0, np.int64)
        if not len(sh):
            continue
        label[sh] = 1
        ocls[sh] = TO_IDX[name]
        had = prev["oinst"][sh]
        if (had >= 0).any():
            oinst[sh] = np.where(had >= 0, had, int(np.bincount(had[had >= 0]).argmax()))
        else:
            oinst[sh] = nxt
            nxt += 1
    added = 0
    for name, v in polys:   # boxes drawn in AI_Takeoff around missing ducts
        keep, _ = select_strokes(z, v, label == 0)
        if len(keep):
            label[keep], ocls[keep], oinst[keep] = 1, TO_IDX[name], nxt
            nxt += 1
            added += 1
    L = z["length"].astype(float)
    return ({"label": label, "oinst": oinst, "ocls": ocls},
            {"true_pt_before": round(float(L[prev["label"] > 0].sum())), "true_pt_after": round(float(L[label > 0].sum())),
             "unmatched_segments": unmatched, "polygons_added": added, "objects_after": int(len(np.unique(oinst[oinst >= 0])))})


def _same(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 0.011))


def sync_objects(z, prev: dict, exported: list[dict], current: list[dict], oinst_is_index: bool = False) -> tuple[dict, dict]:
    """Review as objects (default; user 2026-11-23: label objects as usual, smart draw R, the strokes are derived).

    - an object still exactly as exported (same review_id, same vertices) keeps the true strokes it stood for: the previous target's
      true strokes nearest to its outline (openstroke.objects.assign_objects, by_edge), with the class it has now (renames count);
    - an edited or new object (smart draw R, a box, moved corners) gets the strokes of the v3 rule used for the hand-made GT
      (openstroke.relabel.object_strokes: >= half the stroke within 2 pt of an edge, <= 20 deg off it, inside, no hatch / fill),
      among the strokes not already kept;
    - a deleted object takes its strokes with it."""
    from openstroke.objects import assign_objects
    from openstroke.relabel import object_strokes, page_segments_of, STYLE_KEYS
    n = len(z["length"])
    segs = page_segments_of(z)
    length = z["length"].astype(np.float64)
    attrs = {k: z[k] for k in (*STYLE_KEYS, "op_counts")}
    geo = lambda objs: [{"shape_name": "Duct", "vertices": o["vertices"]} for o in objs]   # the helpers only need outlines
    exp = [o for o in exported if len(o.get("vertices") or []) >= 3]
    by_id = {o["review_id"]: o for o in exp}
    cur = [o for o in current if general(o.get("shape_name")) in CLASSES and len(o.get("vertices") or []) >= 3]
    unchanged = {}            # exported index -> current index
    for ci, o in enumerate(cur):
        e = by_id.get(o.get("review_id"))
        if e is not None and _same(e["vertices"], o["vertices"]):
            unchanged[exp.index(e)] = ci
    label = np.zeros(n, np.uint8)
    oinst = np.full(n, -1, np.int32)
    ocls = np.zeros(n, np.int8)
    prev_true = prev["label"] > 0
    if exp and prev_true.any():
        # relabel pages: exported object i is relabel object i (relabel_kit save numbers oinst in the same order) -> exact sets;
        # Viewer pages: their oinst follow another list, so the true strokes go to the nearest exported outline
        inst_e = prev["oinst"] if oinst_is_index else assign_objects(segs, geo(exp), prev_true, by_edge=True)[1]
        for ei, ci in unchanged.items():
            m = prev_true & (inst_e == ei)
            label[m], oinst[m], ocls[m] = 1, ci, TO_IDX[general(cur[ci]["shape_name"])]
    new = [ci for ci in range(len(cur)) if ci not in set(unchanged.values())]
    if new:
        # the v3 rule is a page rule (a style must carry >= 10 % of the GT's length, groups the GT does not need are dropped), so it
        # runs on every object of the page; only the strokes nearest to an edited / new outline are taken from it
        lab = object_strokes("hvac", geo(cur), segs, attrs, length) & (label == 0)
        _, inst_n, _ = assign_objects(segs, geo(cur), lab, by_edge=True)
        for ci in new:
            m = lab & (inst_n == ci)
            label[m], oinst[m], ocls[m] = 1, ci, TO_IDX[general(cur[ci]["shape_name"])]
        # an exported object whose corners were moved also keeps its own old strokes that are still inside its new outline (the v3
        # rule only sees walls on the outline; a fitting's inner arc is not on it)
        if exp and prev_true.any():
            import shapely
            seg = segs.seg
            mid = (seg[:, :2] + seg[:, 2:]) / 2
            sl = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
            tot = np.bincount(segs.owner, weights=sl, minlength=n)
            for ci in new:
                e = by_id.get(cur[ci].get("review_id"))
                if e is None:
                    continue
                poly = shapely.make_valid(shapely.Polygon(np.asarray(cur[ci]["vertices"], float))).buffer(1.0)
                ins = np.bincount(segs.owner, weights=sl * shapely.contains_xy(poly, mid[:, 0], mid[:, 1]), minlength=n)
                m = prev_true & (inst_e == exp.index(e)) & (label == 0) & (ins >= 0.5 * np.maximum(tot, 1e-9))
                label[m], oinst[m], ocls[m] = 1, ci, TO_IDX[general(cur[ci]["shape_name"])]
    return ({"label": label, "oinst": oinst, "ocls": ocls},
            {"true_pt_before": round(float(length[prev_true].sum())), "true_pt_after": round(float(length[label > 0].sum())),
             "objects_unchanged": len(unchanged), "objects_new_or_edited": len(new),
             "objects_deleted": len(exp) - len(unchanged), "objects_after": len(cur)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review_csv")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--prev", default="datasets/relabel_gemini")
    ap.add_argument("--data", default="datasets/e12")
    ap.add_argument("--exported", help="the exported/ folder of the review_to_aitakeoff.py run (objects view); default next to review.csv")
    a = ap.parse_args()
    import requests
    out, data = Path(a.out), Path(a.data)
    man = {r["stem"]: r for r in json.loads((data / "manifest.json").read_text(encoding="utf-8"))["records"]}
    rows = list(csv.DictReader(open(a.review_csv, encoding="utf-8-sig")))
    gts, report = {}, []
    for r in rows:
        st, doc, pg = r["stem"], int(r["document_id"]), int(r["page"])
        if doc not in gts:
            g = requests.get(f"{a.url}/api/ground-truths/current", params={"document_id": doc, "mode": "hvac"}, timeout=120).json()
            gts[doc] = {int(p["page_number"]): p.get("objects") or [] for p in (g.get("ground_truth") or {}).get("pages") or []}
        objects = gts[doc].get(pg)
        if objects is None:
            report.append({"stem": st, "error": "no ground truth page in AI_Takeoff"})
            continue
        z = np.load(data / man[st]["npz"])
        pf = Path(a.prev) / st / "relabel_strokes.npz"
        prev = dict(np.load(pf)) if pf.exists() else {"label": z["label"], "oinst": z["oinst"], "ocls": z["ocls"]}
        ex_dir = Path(a.exported) if a.exported else Path(a.review_csv).parent / "exported"
        ex = ex_dir / f"{st}.json"
        if ex.exists():
            exd = json.loads(ex.read_text(encoding="utf-8"))
            arrs, info = sync_objects(z, prev, exd["objects"], objects, bool(exd.get("oinst_is_index")) and pf.exists())
        else:
            arrs, info = sync_page(z, prev, objects)
        d = out / st
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "relabel_strokes.npz", **arrs)
        (d / "info.json").write_text(json.dumps({"stem": st, "pdf": man[st]["filename"], "page_number": pg, "document_id": doc,
                                                 "source": "AI_Takeoff review"}, ensure_ascii=False), encoding="utf-8")
        report.append({"stem": st, "document_id": doc, "page": pg, "prev": "relabel" if pf.exists() else "viewer_v1", **info})
        print(st, info, flush=True)
    keys = list(dict.fromkeys(k for r in report for k in r))
    with (out / "sync_report.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(report)
    print(f"{len(report)} pages -> {out}")


if __name__ == "__main__":
    main()
