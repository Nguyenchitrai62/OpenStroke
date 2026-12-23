"""Review of objects a model finds where the dataset has no label (F371): a person decides, nothing is added by the code.

``cases`` lists every model object that no label covers (IoU < 0.5 with every label and < 15 % of its area on labels), from saved scores only
(no model run). On Val pages the objects of a second model with the old post-processing are listed too, so that new Val labels do not only
come from the model under test. ``serve`` opens the review page; every decision is written to disk at once. The dataset itself is only
changed by ``research/dataset_history/e13_v13_missing_labels/build_e13_v13.py``.

    py -3.12 tools/review_missing_labels.py cases --scores runs/e191.../fold0/all_scores.npz --val-scores F:/.../e180.../fold0/all_scores.npz
    py -3.12 tools/review_missing_labels.py prefill
    py -3.12 tools/review_missing_labels.py serve

``prefill`` replaces the model's class on cases nobody decided yet when the drawing clearly shows another one (``tools/taper_class.py``), and
lists existing labels with the same contradiction under ``relabel``, to be confirmed one by one. ``was`` keeps the class before.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "datasets" / "e13_v12_obj7_verified"
HIST = ROOT / "research" / "dataset_history" / "e13_v13_missing_labels"
CASES = HIST / "cases.json"
DECISIONS = HIST / "decisions.json"
HTML = ROOT / "tools" / "review_missing_labels.html"
REVIEW = HIST / "review.json"  # the short list that needs a person; without it the page shows every case
HTML_REVIEW = ROOT / "tools" / "review_doubts.html"
CHOICES = ("yes", "outline", "no")
SURE_P = 0.8
TOUCH_PT = 1.0


def _labels(stem: str, names: list[str]):
    from openstroke.poly_brep import csr_to_polygons, load_gt_polygons

    g = load_gt_polygons(DATA / "gt" / f"{stem}.json", names)
    pairs = [(p, int(c)) for p, c in zip(csr_to_polygons(g["gt_poly_xy"], g["gt_poly_off"]), g["gt_poly_cls"]) if p is not None and c > 0]
    out = np.empty(len(pairs), dtype=object)
    out[:] = [p for p, _ in pairs]
    return out, [c for _, c in pairs]


def _uncovered(objs: list[dict], labels: np.ndarray) -> list[tuple[dict, object, int]]:
    """The objects no label covers -> (object, polygon, number of labels it touches)."""
    import shapely
    from shapely.geometry import Polygon

    keep = [(o, p) for o, p in ((o, Polygon(o["vertices"]).buffer(0)) for o in objs) if p.geom_type == "Polygon" and p.area > 0]
    if not keep:
        return []
    polys = np.empty(len(keep), dtype=object)
    polys[:] = [p for _, p in keep]
    area = shapely.area(polys)
    iou, cov, near = np.zeros(len(polys)), np.zeros(len(polys)), np.zeros(len(polys), int)
    if len(labels):
        tree = shapely.STRtree(labels)
        a, b = tree.query(polys, predicate="intersects")
        ia = shapely.area(shapely.intersection(polys[a], labels[b]))
        np.maximum.at(iou, a, ia / (area[a] + shapely.area(labels)[b] - ia))
        np.add.at(cov, a, ia / area[a])
        near = np.bincount(tree.query(polys, predicate="dwithin", distance=TOUCH_PT)[0], minlength=len(polys))
    return [(o, p, int(near[i])) for i, (o, p) in enumerate(keep) if iou[i] < 0.5 and cov[i] < 0.15]


def _post_objects(job: tuple) -> tuple[str, list[dict]]:
    """Second model on one page: its saved stroke scores through the old post-processing."""
    from openstroke.hvac_micro import load_micro_suite, predict_micro_hvac
    from openstroke.poly_brep import map_gt_poly_name
    from openstroke.relabel import page_segments_of

    stem, scores, names = job
    with np.load(DATA / f"{stem}.npz", allow_pickle=True) as z:
        d = {c: z[c] for c in ("segments", "shape_offsets", "length", "op_counts", "width", "type_code", "fill_opacity", "stroke_rgb") if c in z.files}
    q = np.zeros(len(d["length"]))
    with np.load(scores) as s:
        q[s[f"{stem}__index"].astype(int)] = s[stem].astype(float)
    suite = load_micro_suite(ROOT / "models" / "hvac_micro_suite.joblib")
    objs = predict_micro_hvac(page_segments_of(d), q, d["op_counts"][:, 1] > 0, suite, thr=0.5, length=d["length"].astype(float), attrs=d)[0]
    out = []
    for o in objs:
        c, _ = map_gt_poly_name(str(o.get("shape_name") or ""), names)
        if c > 0 and len(o.get("vertices") or []) >= 3:
            out.append({"class_id": int(c), "vertices": np.asarray(o["vertices"], float).tolist(), "p_cls": None})
    return stem, out


def _signature(poly, cls: int) -> str:
    """Same shape at any place and rotation on a page: class, sorted side lengths and area, rounded."""
    c = np.asarray(poly.simplify(0.3).exterior.coords)
    side = np.sort(np.hypot(*np.diff(c, axis=0).T))
    return f"{cls}:{'/'.join(str(int(round(v * 2))) for v in side)}:{round(float(np.log(poly.area)) * 20)}"


def make_cases(a) -> int:
    import shapely
    from concurrent.futures import ProcessPoolExecutor

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["obj_class_names"]
    if CASES.exists() and not a.force:
        raise SystemExit(f"{CASES} exists; --force to rebuild (decisions refer to its ids)")
    rec = {r["stem"]: r for r in manifest["records"] if (DATA / f"{r['stem']}.npz").is_file()}
    second: dict[str, list[dict]] = {}
    if a.val_scores:
        val = [s for s, r in rec.items() if r.get("split") == "val"]
        with ProcessPoolExecutor(5) as ex:
            second = dict(ex.map(_post_objects, [(s, a.val_scores, names) for s in val]))
    pages, total = [], 0
    with np.load(a.scores) as s:
        for stem in sorted(rec):
            labels, _ = _labels(stem, names)
            rows = [(o, p, t, "model") for o, p, t in _uncovered(json.loads(bytes(s[f"{stem}__v68_objs"]).decode()), labels)]
            first = np.empty(len(rows), dtype=object)
            first[:] = [r[1] for r in rows]
            for o, p, t in _uncovered(second.get(stem, []), labels):
                if len(first) and (shapely.area(shapely.intersection(first, p)) > 0.3 * min(p.area, 1e18)).any():
                    continue
                rows.append((o, p, t, "second"))
            items = []
            for o, p, t, src in rows:
                pc = o.get("p_cls")
                # 0 = joins a label and the model is sure, 1 = joins a label, 2 = stands alone
                tier = 2 if t == 0 else (0 if pc is not None and pc >= SURE_P else 1)
                c = int(o["class_id"])
                items.append({"cls": names[c], "p": None if pc is None else round(float(pc), 3), "touch": t, "tier": tier, "src": src,
                              "sig": _signature(p, c), "xy": np.round(np.asarray(p.exterior.coords)[:-1], 2).tolist()})
            items.sort(key=lambda q: (q["tier"], -(q["p"] or 0), q["xy"][0]))
            for i, q in enumerate(items):
                q["id"] = f"{stem}#{i + 1:03d}"
            total += len(items)
            if items:
                pages.append({"stem": stem, "split": rec[stem].get("split", "train"), "file": rec[stem].get("filename") or stem,
                              "page": rec[stem].get("page_number"), "cases": items})
    HIST.mkdir(parents=True, exist_ok=True)
    out = {"dataset": DATA.name, "scores": Path(a.scores).as_posix(), "val_second_scores": a.val_scores and Path(a.val_scores).as_posix(),
           "rule": "IoU < 0.5 with every label and < 15 % of the area on labels", "classes": names[1:], "pages": pages}
    CASES.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for sp in ("val", "train"):
        it = [q for p in pages if p["split"] == sp for q in p["cases"]]
        print(sp, "pages", sum(p["split"] == sp for p in pages), "cases", len(it), "by tier", [sum(q["tier"] == t for q in it) for t in range(3)],
              "from the second model", sum(q["src"] == "second" for q in it))
    print("total", total, "->", CASES, f"{CASES.stat().st_size / 1e6:.1f} MB")
    return 0


def _suggest_page(job: tuple) -> tuple[str, dict, list[dict]]:
    import shapely
    from shapely.geometry import Polygon

    from tools.taper_class import suggest_class

    stem, cases, names, eye = job
    with np.load(DATA / f"{stem}.npz", allow_pickle=True) as z:
        seg = z["segments"].reshape(-1, 2, 2).astype(float)
    seg = seg[np.hypot(*(seg[:, 1] - seg[:, 0]).T) > 0.5]
    tree = shapely.STRtree(shapely.linestrings(seg))
    labels, cls = _labels(stem, names)
    ltree = shapely.STRtree(labels)

    def ask(c: str, p) -> str:
        near = [labels[j] for j in ltree.query(p.buffer(2)) if labels[j].intersection(p).area < 0.5 * p.area]
        return suggest_class(c, p, seg[tree.query(p.buffer(max(3, 0.125 * p.length)))], near)

    got = {q["id"]: eye.get(q["id"]) or ask(q.get("was", q["cls"]), Polygon(q["xy"]).buffer(0)) for q in cases}
    old = []
    for i, (p, c) in enumerate(zip(labels, cls)):
        new = ask(names[c], p)
        if new != names[c]:
            old.append({"id": f"{stem}@L{i}", "cls": new, "was": names[c], "p": None, "touch": 1, "tier": 0, "src": "label",
                        "sig": f"{names[c]}>{_signature(p, names.index(new))}", "xy": np.round(np.asarray(p.exterior.coords)[:-1], 2).tolist()})
    return stem, got, old


def prefill(a) -> int:
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    d = json.loads(CASES.read_text(encoding="utf-8"))
    done = json.loads(Path(a.decisions).read_text(encoding="utf-8"))["items"] if Path(a.decisions).exists() else {}
    names, eye = ["other", *d["classes"]], d.get("by_eye", {})
    if a.by_eye:
        eye = d["by_eye"] = {**eye, **json.loads(Path(a.by_eye).read_text(encoding="utf-8"))}
    rec = {r["stem"]: r for r in json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["records"] if (DATA / f"{r['stem']}.npz").is_file()}
    pages = {p["stem"]: p for p in d["pages"]}
    order = sorted(rec, key=lambda s: -(DATA / f"{s}.npz").stat().st_size)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(_suggest_page, [(s, [q for q in pages.get(s, {"cases": []})["cases"] if q["id"] not in done], names, eye) for s in order]))
    changed, relabel = Counter(), []
    kept_old = {q["id"]: q for p in d.get("relabel", []) for q in p["cases"] if q["id"] in done}
    for stem, got, old in res:
        for q in pages.get(stem, {"cases": []})["cases"]:
            if q["id"] in got:
                was = q.pop("was", q["cls"])
                q["cls"] = got[q["id"]]
                if q["cls"] != was:
                    q["was"] = was
                    changed[was, q["cls"]] += 1
                q["sig"] = f"{names.index(q['cls'])}:{q['sig'].split(':', 1)[1]}"
        old = [kept_old.get(q["id"], q) for q in old]
        if old:
            old.sort(key=lambda q: (q["was"], q["cls"], q["sig"]))
            relabel.append({"stem": stem, "split": "old", "file": rec[stem].get("filename") or stem, "page": rec[stem].get("page_number"), "cases": old})
    d["relabel"] = relabel
    tmp = CASES.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, CASES)
    print("pending cases with a new class:", sum(changed.values()), dict(changed))
    print("existing labels to confirm:", sum(len(p["cases"]) for p in relabel), dict(Counter((q["was"], q["cls"]) for p in relabel for q in p["cases"])))
    return 0


class Store:
    """Decisions on disk, written whole and swapped in, so a stop never leaves half a file."""

    def __init__(self, path: Path, ids: dict[str, dict], classes: list[str]):
        self.path, self.ids, self.classes, self.lock = path, ids, set(classes), threading.Lock()
        self.items: dict[str, dict] = json.loads(path.read_text(encoding="utf-8"))["items"] if path.exists() else {}

    def update(self, changes: dict, current: bool = True) -> int:
        clean = {}
        for i, v in changes.items():
            if i not in self.ids:
                raise ValueError(f"unknown id {i}")
            if v is None:
                clean[i] = None
                continue
            if v.get("choice") not in CHOICES or v.get("class") not in self.classes:
                raise ValueError(f"bad decision for {i}")
            if not current and self.ids[i].get("was") == v["class"]:
                v = {**v, "class": self.ids[i]["cls"]}  # a tab opened before ``prefill`` still sends the model's class
            clean[i] = {"choice": v["choice"], "class": v["class"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self.lock:
            new = dict(self.items)
            for i, v in clean.items():
                if v is None:
                    new.pop(i, None)
                else:
                    new[i] = v
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"dataset": DATA.name, "items": dict(sorted(new.items()))}, ensure_ascii=False, indent=1), encoding="utf-8")
            for k in range(20):  # Windows: another program may hold the file for a moment
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    if k == 19:
                        raise
                    time.sleep(0.1)
            self.items = new
            return len(new)


@lru_cache(maxsize=6)
def _page_data(stem: str, names: tuple[str, ...]):
    with np.load(DATA / f"{stem}.npz", allow_pickle=True) as z:
        seg = z["segments"].astype(np.float32)
    polys, cls = _labels(stem, list(names))
    return seg, [(np.round(np.asarray(p.exterior.coords)[:-1], 2), names[c]) for p, c in zip(polys, cls)]


def _crop(stem: str, xy: list, names: tuple[str, ...]) -> dict:
    """What is drawn around one case, enough for its card and for zooming out a little."""
    seg, labels = _page_data(stem, names)
    lo, hi = np.min(xy, 0), np.max(xy, 0)
    m = max(90.0, 2.5 * float((hi - lo).max()))
    lo, hi = lo - m, hi + m
    a, b = np.minimum(seg[:, :2], seg[:, 2:]), np.maximum(seg[:, :2], seg[:, 2:])
    keep = ((a <= hi) & (b >= lo)).all(1)
    return {"seg": [round(float(v), 2) for v in seg[keep].ravel()],
            "labels": [{"cls": c, "xy": p.tolist()} for p, c in labels if (p.min(0) <= hi).all() and (p.max(0) >= lo).all()]}


def make_handler(store: Store, stems: set[str], names: list[str], port: int):
    crop_lock = threading.Lock()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self._json({"error": "host"}, 403)
            path = self.path.split("?")[0]
            if path in ("/", "/all"):
                page = HTML_REVIEW if path == "/" and REVIEW.exists() else HTML
                return self._send(page.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/index":
                return self._json({"cases": json.loads(CASES.read_text(encoding="utf-8")), "decisions": store.items,
                                   "review": json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else None})
            kind, _, stem = path.removeprefix("/api/").partition("/")
            case = store.ids.get(unquote(stem)) if kind == "crop" else None
            if case:
                with crop_lock:
                    return self._json(_crop(re.split("[#@]", unquote(stem))[0], case["xy"], tuple(names)))
            if stem in stems and kind == "segments":
                with np.load(DATA / f"{stem}.npz", allow_pickle=True) as z:
                    return self._send(z["segments"].astype("<f4").tobytes(), "application/octet-stream")
            if stem in stems and kind == "labels":
                polys, cls = _labels(stem, names)
                return self._json([{"cls": names[c], "xy": np.round(np.asarray(p.exterior.coords)[:-1], 2).tolist()} for p, c in zip(polys, cls)])
            return self._json({"error": "not found"}, 404)

        def do_POST(self):
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "refused"}, 403)
            if self.path != "/api/decide":
                return self._json({"error": "not found"}, 404)
            try:
                n = store.update(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))), self.headers.get("X-Review") == "2")
            except (ValueError, AttributeError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
            except OSError as e:
                return self._json({"error": str(e)}, 500)
            return self._json({"saved": n})

    return H


def serve(a) -> int:
    d = json.loads(CASES.read_text(encoding="utf-8"))
    pages = d["pages"] + d.get("relabel", [])
    store = Store(Path(a.decisions), {q["id"]: q for p in pages for q in p["cases"]}, d["classes"])
    ThreadingHTTPServer.allow_reuse_address = False  # Windows would let two servers share the port, each with its own copy of the decisions
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store, {p["stem"] for p in pages}, ["other", *d["classes"]], a.port))
    except OSError:
        url = f"http://127.0.0.1:{a.port}/"
        print(f"Port {a.port} is in use: the review page is probably running already at {url} (or pass --port)", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return 1
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{url}  ({len(store.items)}/{len(store.ids)} decided, saved in {store.path})", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cases")
    c.add_argument("--scores", required=True)
    c.add_argument("--val-scores", default="")
    c.add_argument("--force", action="store_true")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--decisions", default=str(DECISIONS))
    s.add_argument("--no-browser", action="store_true")
    f = sub.add_parser("prefill")
    f.add_argument("--decisions", default=str(DECISIONS))
    f.add_argument("--by-eye", default="", help="JSON {case id: class} read from the picture by a person or agent")
    a = ap.parse_args()
    return {"cases": make_cases, "prefill": prefill, "serve": serve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
