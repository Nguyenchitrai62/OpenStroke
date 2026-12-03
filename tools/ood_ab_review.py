"""A/B review of two HVAC models on unlabelled drawings: show only where their app output differs, let a person judge (F299).

There is no ground truth on unseen drawings, and the user's verdict ("E169 @0.5 is clearly better in use") comes from looking at them.
This turns that look into numbers. Both models run exactly as in the app (TTA x1, ``faces_first_hybrid``); objects of A and B are matched
(same merged class, polygon IoU >= 0.5); every unmatched object is a *disagreement*. ``review`` writes one HTML page with a crop per
disagreement (A red, B blue, the drawing in grey) and four buttons per crop:

  A đúng (A's object is a real duct object B misses) / B đúng / cả hai sai / không rõ

The page saves the choices as JSON (button "Tải kết quả"). ``score`` reads that JSON and prints, per page and in total: objects only A has
that are right (A's gains) and wrong (A's false objects), the same for B, and the net preference. Disagreements are usually a few dozen per
page, so judging a page takes minutes.

    py -3.12 tools/ood_ab_review.py review --a e169=F:/.../best_deploy.pt@0.5 --b e166=F:/.../best_deploy.pt@0.7 --out runs_ood/ab_e169_e166
    py -3.12 tools/ood_ab_review.py score runs_ood/ab_e169_e166/decisions.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAD = 40.0
MAX_PER_PAGE = 60


def _parse(spec: str):
    name, rest = spec.split("=", 1)
    path, _, thr = rest.rpartition("@")
    return name, path, float(thr)


def _objects(pred, payload, thr, clf):
    from openstroke.hvac_faces import faces_first_hybrid

    out = pred.predict_payload(payload, mode=pred.default_mode, tta=1)
    info = out["info"]
    segs, attrs = info["segments"], info["attrs"]
    prob = np.asarray(out["prob"], np.float64)
    L = np.asarray(info["length"], np.float64)
    ops = np.asarray(attrs["op_counts"])
    objs, _, _ = faces_first_hybrid(segs, prob, ops[:, 1] > 0, L, *clf, out.get("group_objects"), thr=thr, attrs=attrs)
    return objs, segs


def _polys(objs):
    from shapely.geometry import Polygon

    from openstroke.obb.object_score import merge6_any
    from openstroke.objects import base6

    out = []
    for i, o in enumerate(objs):
        b = base6(o.get("shape_name") or "")
        v = o.get("vertices") or []
        if b is None or len(v) < 3:
            continue
        pg = Polygon(np.asarray(v, float)).buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda q: q.area)
        if pg.geom_type == "Polygon" and pg.area > 0:
            out.append((i, merge6_any(b), pg, str(o.get("shape_name"))))
    return out


def disagreements(objs_a, objs_b, iou=0.5):
    """-> (only_a, only_b): lists of (polygon, class name) not matched by the other model (same merged class, IoU >= iou, greedy)."""
    import shapely

    pa, pb = _polys(objs_a), _polys(objs_b)
    used_a, used_b = set(), set()
    if pa and pb:
        tr = shapely.STRtree([p[2] for p in pb])
        pairs = []
        for ia, (_, ca, ga, _) in enumerate(pa):
            for ib in tr.query(ga, predicate="intersects"):
                ib = int(ib)
                if pb[ib][1] != ca:
                    continue
                inter = ga.intersection(pb[ib][2]).area
                v = inter / max(ga.area + pb[ib][2].area - inter, 1e-9)
                if v >= iou:
                    pairs.append((v, ia, ib))
        for _, ia, ib in sorted(pairs, reverse=True):
            if ia not in used_a and ib not in used_b:
                used_a.add(ia)
                used_b.add(ib)
    only_a = [(p[2], p[3]) for k, p in enumerate(pa) if k not in used_a]
    only_b = [(p[2], p[3]) for k, p in enumerate(pb) if k not in used_b]
    return only_a, only_b


def _crop_png(segs, box, polys_a, polys_b, focus) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    x0, y0, x1, y1 = box
    s = segs.seg
    m = ~((np.maximum(s[:, 0], s[:, 2]) < x0) | (np.minimum(s[:, 0], s[:, 2]) > x1) |
          (np.maximum(s[:, 1], s[:, 3]) < y0) | (np.minimum(s[:, 1], s[:, 3]) > y1))
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    fig = plt.figure(figsize=(4.2, 4.2 * h / w if h < 2 * w else 8.4), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(LineCollection(s[m].reshape(-1, 2, 2), colors="#9a9a9a", linewidths=0.5))
    for pg, col, lw in [(p, "#d62728", 1.4) for p in polys_a] + [(p, "#1f77b4", 1.4) for p in polys_b]:
        xs, ys = pg.exterior.xy
        ax.plot(xs, ys, color=col, lw=lw, alpha=0.85)
    xs, ys = focus.exterior.xy
    ax.fill(xs, ys, color="#ffd400", alpha=0.25)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


HTML_HEAD = """<!doctype html><html><head><meta charset="utf-8"><title>A/B review</title><style>
body{font-family:sans-serif;margin:16px} .card{display:inline-block;vertical-align:top;margin:6px;padding:6px;border:1px solid #ccc;width:470px}
.card img{width:460px} .b{margin:3px 4px 0 0} .sel{background:#222;color:#fff} h2{margin-top:28px}
</style></head><body>
<h1>So sánh A (đỏ) với B (xanh)</h1><p>Mỗi ô là một object chỉ một bản vẽ ra (vùng vàng). Chọn: A đúng = object đỏ là ống thật mà B bỏ sót;
B đúng = object xanh là ống thật mà A bỏ sót; cả hai sai = object vàng không phải ống; không rõ.</p>
<button onclick="dl()">Tải kết quả (decisions.json)</button> <span id="cnt"></span>
"""
HTML_TAIL = """<script>
const D={};function pick(id,v,el){D[id]=v;for(const b of el.parentNode.querySelectorAll('button'))b.classList.remove('sel');el.classList.add('sel');
document.getElementById('cnt').textContent=Object.keys(D).length+' / '+document.querySelectorAll('.card').length+' đã chọn';}
function dl(){const meta=JSON.parse(document.getElementById('meta').textContent);meta.decisions=D;
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(meta,null,1)],{type:'application/json'}));
a.download='decisions.json';a.click();}
</script></body></html>"""


def review(a) -> int:
    from openstroke.hvac_faces import load_classifier
    from openstroke.infer import Predictor
    from openstroke.sources import load_payload

    na, pa_path, ta = _parse(a.a)
    nb, pb_path, tb = _parse(a.b)
    clf = load_classifier(a.clf)
    files = sorted(Path(a.cache).glob("*.json"))
    if a.pages:
        want = set(a.pages.split(","))
        files = [f for f in files if f.stem in want]
    preds = {na: Predictor(pa_path, threads=a.threads, workers=1), nb: Predictor(pb_path, threads=a.threads, workers=1)}
    a.out.mkdir(parents=True, exist_ok=True)
    html = [HTML_HEAD]
    meta = {"a": a.a, "b": a.b, "items": {}}
    for f in files:
        t0 = time.time()
        payload = load_payload(f)
        oa, segs = _objects(preds[na], payload, ta, clf)
        ob, _ = _objects(preds[nb], payload, tb, clf)
        only_a, only_b = disagreements(oa, ob)
        pa_all = [p[2] for p in _polys(oa)]
        pb_all = [p[2] for p in _polys(ob)]
        items = [("A", pg, nm) for pg, nm in only_a] + [("B", pg, nm) for pg, nm in only_b]
        items.sort(key=lambda it: -it[1].area)
        print(f"{f.stem[:46]:46s} A {len(oa)} / B {len(ob)} objects, only A {len(only_a)}, only B {len(only_b)}  [{time.time() - t0:.0f}s]", flush=True)
        if not items:
            continue
        html.append(f"<h2>{f.stem} — chỉ A: {len(only_a)}, chỉ B: {len(only_b)}</h2>")
        import shapely
        tra, trb = shapely.STRtree(pa_all) if pa_all else None, shapely.STRtree(pb_all) if pb_all else None
        for k, (side, pg, nm) in enumerate(items[:MAX_PER_PAGE]):
            x0, y0, x1, y1 = pg.bounds
            side_len = max(x1 - x0, y1 - y0) + 2 * PAD
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            box = (cx - side_len / 2, cy - side_len / 2, cx + side_len / 2, cy + side_len / 2)
            from shapely.geometry import box as sbox
            win = sbox(*box)
            near_a = [pa_all[i] for i in tra.query(win, predicate="intersects")] if tra is not None else []
            near_b = [pb_all[i] for i in trb.query(win, predicate="intersects")] if trb is not None else []
            png = _crop_png(segs, box, near_a, near_b, pg)
            (a.out / "crops").mkdir(exist_ok=True)
            (a.out / "crops" / f"{f.stem}_{k:02d}_{side}.png").write_bytes(base64.b64decode(png))
            iid = f"{f.stem}#{k}"
            meta["items"][iid] = {"page": f.stem, "side": side, "class": nm, "area": float(pg.area)}
            owner = f"chỉ {na} (A)" if side == "A" else f"chỉ {nb} (B)"
            html.append(f'<div class="card"><img src="data:image/png;base64,{png}"><div>{owner}: {nm}</div><div>'
                        + "".join(f'<button class="b" onclick="pick(\'{iid}\',\'{v}\',this)">{lab}</button>'
                                  for v, lab in (("A", "A đúng"), ("B", "B đúng"), ("none", "cả hai sai"), ("unsure", "không rõ")))
                        + "</div></div>")
    html.append(f'<script id="meta" type="application/json">{json.dumps(meta, ensure_ascii=False)}</script>')
    html.append(HTML_TAIL)
    out = a.out / "review.html"
    out.write_text("\n".join(html), encoding="utf-8")
    print(f"review -> {out} ({len(meta['items'])} disagreements)")
    return 0


def score(a) -> int:
    d = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    items, dec = d["items"], d.get("decisions", {})
    tally: dict = {}
    for iid, it in items.items():
        v = dec.get(iid)
        if v is None:
            continue
        t = tally.setdefault(it["page"], {"A_gain": 0, "A_false": 0, "B_gain": 0, "B_false": 0, "unsure": 0})
        if v == "unsure":
            t["unsure"] += 1
        elif it["side"] == "A":
            t["A_gain" if v == "A" else "A_false"] += 1
        else:
            t["B_gain" if v == "B" else "B_false"] += 1
    tot = {k: sum(t[k] for t in tally.values()) for k in ("A_gain", "A_false", "B_gain", "B_false", "unsure")}
    print(f"A = {d['a']}\nB = {d['b']}\njudged {sum(tot.values())} / {len(items)}")
    for pg, t in tally.items():
        print(f"  {pg[:46]:46s} A +{t['A_gain']} / -{t['A_false']}   B +{t['B_gain']} / -{t['B_false']}   unsure {t['unsure']}")
    net = (tot["A_gain"] - tot["A_false"]) - (tot["B_gain"] - tot["B_false"])
    print(f"total: A right {tot['A_gain']} wrong {tot['A_false']} | B right {tot['B_gain']} wrong {tot['B_false']} | "
          f"net (A - B) {net:+d} objects")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review")
    r.add_argument("--a", required=True, help="name=path.pt@thr")
    r.add_argument("--b", required=True, help="name=path.pt@thr")
    r.add_argument("--cache", default=str(ROOT / "datasets" / "ood_hvac_payloads"))
    r.add_argument("--pages", default=None)
    r.add_argument("--clf", type=Path, default=ROOT / "models" / "hvac_faces.joblib")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("decisions")
    a = ap.parse_args()
    return review(a) if a.cmd == "review" else score(a)


if __name__ == "__main__":
    raise SystemExit(main())
