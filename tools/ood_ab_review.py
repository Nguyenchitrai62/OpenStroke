"""A/B review of two HVAC models on unlabelled drawings: show only where their app output differs, let a person judge (F299).

There is no ground truth on unseen drawings, and the user's verdict ("E169 @0.5 is clearly better in use") comes from looking at them.
This turns that look into numbers. Both models run exactly as in the app (TTA x1, ``faces_first_hybrid``); objects of A and B are matched
(same merged class, polygon IoU >= 0.5); unmatched objects are disagreements, grouped by place into questions (at most 25 per page). Each
question shows the same spot twice, side by side (the two models in random order, unnamed; objects green, the differing area in an
orange dashed box) with three buttons: left better / right better / same. The page saves the answers as JSON ("Tải kết quả"); ``score``
prints how often each model was judged better (user 2026-12-04: the first per-object layout was too hard to read).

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


def _panel_png(segs, box, polys, own) -> str:
    """One model's result in ``box``: the drawing in grey, its objects green, the objects only this model draws orange (``own``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    x0, y0, x1, y1 = box
    s = segs.seg
    m = ~((np.maximum(s[:, 0], s[:, 2]) < x0) | (np.minimum(s[:, 0], s[:, 2]) > x1) |
          (np.maximum(s[:, 1], s[:, 3]) < y0) | (np.minimum(s[:, 1], s[:, 3]) > y1))
    fig = plt.figure(figsize=(4.0, 4.0), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(LineCollection(s[m].reshape(-1, 2, 2), colors="#8c8c8c", linewidths=0.5))
    for pg in polys:
        xs, ys = pg.exterior.xy
        ax.fill(xs, ys, color="#2ca02c", alpha=0.25, lw=0)
        ax.plot(xs, ys, color="#1b6e1b", lw=1.0)
    for pg in own:
        xs, ys = pg.exterior.xy
        ax.fill(xs, ys, color="#ff7f0e", alpha=0.55, lw=0)
        ax.plot(xs, ys, color="#c45500", lw=1.6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


HTML_HEAD = """<!doctype html><html><head><meta charset="utf-8"><title>So sánh hai model</title><style>
body{font-family:sans-serif;margin:16px;max-width:1000px} .card{margin:14px 0;padding:10px;border:1px solid #ccc}
.card img{width:440px;border:1px solid #ddd;margin-right:10px} .b{margin:8px 8px 0 0;padding:8px 14px;font-size:15px}
.sel{background:#222;color:#fff} .n{color:#666}
</style></head><body>
<h1>Bản nào vẽ đúng hơn?</h1>
<p>Mỗi câu có <b>hai ảnh của cùng một chỗ</b> trên bản vẽ: ảnh trái và ảnh phải là kết quả của hai model khác nhau
(đã xáo ngẫu nhiên, không cho biết model nào). <b style="color:#1b6e1b">Xanh lá</b> = object cả hai model đều vẽ.
<b style="color:#e06a00">Cam</b> = object chỉ model của ảnh đó vẽ ra. Câu hỏi: phần màu cam có đúng là ống / phụ kiện thật không?
Nếu cam ở ảnh trái là ống thật (ảnh phải bỏ sót) → bấm "Ảnh trái đúng hơn". Nếu cam là rác (mảnh vụn, ký hiệu, vạch kẻ) → bấm ảnh bên kia.</p>
<button onclick="dl()">Tải kết quả</button> <span id="cnt"></span>
"""
HTML_TAIL = """<script>
const D={};function pick(id,v,el){D[id]=v;for(const b of el.parentNode.querySelectorAll('button'))b.classList.remove('sel');el.classList.add('sel');
document.getElementById('cnt').textContent=Object.keys(D).length+' / '+document.querySelectorAll('.card').length+' câu đã chọn';}
function dl(){const meta=JSON.parse(document.getElementById('meta').textContent);meta.decisions=D;
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(meta,null,1)],{type:'application/json'}));
a.download='decisions.json';a.click();}
</script></body></html>"""


def _clusters(polys, pad=12.0, cap=25):
    """Group nearby disagreement polygons into regions (one question each), largest first."""
    from shapely.ops import unary_union

    if not polys:
        return []
    u = unary_union([p.buffer(pad) for p in polys])
    geoms = list(u.geoms) if hasattr(u, "geoms") else [u]
    out = []
    for g in geoms:
        inside = [p for p in polys if p.intersects(g)]
        out.append((sum(p.area for p in inside), g.bounds))
    out.sort(key=lambda t: -t[0])
    return [b for _, b in out[:cap]]


def review(a) -> int:
    import shapely
    from shapely.geometry import box as sbox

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
    rng = np.random.default_rng(0)
    html = [HTML_HEAD]
    meta = {"a": a.a, "b": a.b, "items": {}}
    q = 0
    for f in files:
        t0 = time.time()
        payload = load_payload(f)
        oa, segs = _objects(preds[na], payload, ta, clf)
        ob, _ = _objects(preds[nb], payload, tb, clf)
        only_a, only_b = disagreements(oa, ob)
        pa_all = [p[2] for p in _polys(oa)]
        pb_all = [p[2] for p in _polys(ob)]
        regions = _clusters([pg for pg, _ in only_a] + [pg for pg, _ in only_b])
        print(f"{f.stem[:46]:46s} A {len(oa)} / B {len(ob)} objects, only A {len(only_a)}, only B {len(only_b)}, "
              f"{len(regions)} questions  [{time.time() - t0:.0f}s]", flush=True)
        tra = shapely.STRtree(pa_all) if pa_all else None
        trb = shapely.STRtree(pb_all) if pb_all else None
        oa_only = [pg for pg, _ in only_a]
        ob_only = [pg for pg, _ in only_b]
        for k, (x0, y0, x1, y1) in enumerate(regions):
            side = max(x1 - x0, y1 - y0, 60.0) * 1.6
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            win = sbox(*box)
            near_a = [pa_all[i] for i in tra.query(win, predicate="intersects")] if tra is not None else []
            near_b = [pb_all[i] for i in trb.query(win, predicate="intersects")] if trb is not None else []
            own_a = [pg for pg in oa_only if pg.intersects(win)]
            own_b = [pg for pg in ob_only if pg.intersects(win)]
            img_a = _panel_png(segs, box, near_a, own_a)
            img_b = _panel_png(segs, box, near_b, own_b)
            left = "A" if rng.random() < 0.5 else "B"
            l_img, r_img = (img_a, img_b) if left == "A" else (img_b, img_a)
            q += 1
            iid = f"{f.stem}#{k}"
            meta["items"][iid] = {"page": f.stem, "left": left}
            html.append(f'<div class="card"><div class="n">Câu {q} — {f.stem}</div>'
                        f'<img src="data:image/png;base64,{l_img}"><img src="data:image/png;base64,{r_img}"><div>'
                        + "".join(f'<button class="b" onclick="pick(\'{iid}\',\'{v}\',this)">{lab}</button>'
                                  for v, lab in (("left", "Ảnh trái đúng hơn"), ("right", "Ảnh phải đúng hơn"), ("same", "Như nhau / không rõ")))
                        + "</div></div>")
    html.append(f'<script id="meta" type="application/json">{json.dumps(meta, ensure_ascii=False)}</script>')
    html.append(HTML_TAIL)
    out = a.out / "review.html"
    out.write_text("\n".join(html), encoding="utf-8")
    print(f"review -> {out} ({q} questions)")
    return 0


def score(a) -> int:
    d = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    items, dec = d["items"], d.get("decisions", {})
    tally: dict = {}
    for iid, it in items.items():
        v = dec.get(iid)
        if v is None:
            continue
        t = tally.setdefault(it["page"], {"A": 0, "B": 0, "same": 0})
        if v == "same":
            t["same"] += 1
        else:
            win = it["left"] if v == "left" else ("B" if it["left"] == "A" else "A")
            t[win] += 1
    tot = {k: sum(t[k] for t in tally.values()) for k in ("A", "B", "same")}
    print(f"A = {d['a']}\nB = {d['b']}\nanswered {sum(tot.values())} / {len(items)}")
    for pg, t in tally.items():
        print(f"  {pg[:46]:46s} A better {t['A']:3d} | B better {t['B']:3d} | same {t['same']:3d}")
    n = tot["A"] + tot["B"]
    print(f"total: A better {tot['A']} | B better {tot['B']} | same {tot['same']}"
          + (f" | A wins {tot['A'] / n:.0%} of the decided questions" if n else ""))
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
