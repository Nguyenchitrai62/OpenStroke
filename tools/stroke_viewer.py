"""Stroke viewer for the relabel review (user 2026-11-23: the AI_Takeoff polygons do not sit on the strokes; a tab that shows the page's
strokes with the true ones in another colour).

Exports, per page, the page's segments (float32 x0 y0 x1 y1) and two per-segment class codes (0 = false, 1..6 = Duct, Elbow,
Elbow vuông, Reducer, Chân rẽ, Tee): the new target (relabel_strokes.npz, or the AI_Takeoff sync when given) and the old Viewer one
(e12). viewer.html draws them on a canvas: wheel zoom, drag pan, toggle the colours, new / old labels, page list.

    py -3.12 tools/stroke_viewer.py [--review datasets/review_objects] [--relabel datasets/relabel_gemini] [--all]
Pages: reviewed.txt of the review dir (``--all``: every e12 Viewer page with a relabel). Served with the review-index server:
http://localhost:8770/review_objects/viewer/viewer.html
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4, 7: 5, 8: 5, 9: 6}   # HVAC_CLASSES index -> viewer class


def seg_codes(label, ocls, off) -> np.ndarray:
    c = np.zeros(len(label), np.uint8)
    t = label > 0
    c[t] = [CODE.get(int(k), 1) for k in ocls[t]]
    return np.repeat(c, np.diff(off))


HTML = r"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Xem nét được gán</title><style>
html,body{margin:0;height:100%;font-family:system-ui,sans-serif;background:#1e1e1e;color:#ddd}
#bar{position:fixed;top:0;left:0;right:0;display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:8px 12px;background:#2b2b2b;z-index:2}
#bar select{max-width:420px} #bar label{white-space:nowrap} .sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 3px 0 8px}
canvas{display:block;position:fixed;top:0;left:0} a{color:#8ab4f8}
</style></head><body>
<div id="bar"><select id="page"></select>
<label><input type="checkbox" id="color" checked> Tô màu nét true</label>
<label><input type="radio" name="src" value="new" checked> Nhãn mới</label><label><input type="radio" name="src" value="old"> Nhãn cũ (Viewer)</label>
<label><input type="radio" name="bg" value="dark" checked> nền tối</label><label><input type="radio" name="bg" value="light"> nền sáng</label>
<span id="legend"></span><span id="info"></span><a id="ait" target="_blank">mở trong AI_Takeoff</a></div>
<canvas id="cv"></canvas>
<script>
const CLS=["","Duct","Elbow","Elbow vuông","Reducer","Chân rẽ","Tee"];
const COL=["","#00e676","#ff9100","#e040fb","#448aff","#ffd600","#ff1744"];
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');let pages=[],seg=null,cNew=null,cOld=null,view={s:1,x:0,y:0},cur=null;
document.getElementById('legend').innerHTML=CLS.slice(1).map((c,i)=>`<span class="sw" style="background:${COL[i+1]}"></span>${c}`).join('');
function size(){cv.width=innerWidth*devicePixelRatio;cv.height=innerHeight*devicePixelRatio;cv.style.width=innerWidth+'px';cv.style.height=innerHeight+'px';draw();}
async function load(i){cur=pages[i];const b=await (await fetch(cur.stem+'.bin')).arrayBuffer();const n=cur.n;
 seg=new Float32Array(b,0,n*4);cNew=new Uint8Array(b,n*16,n);cOld=new Uint8Array(b,n*17,n);
 const [x0,y0,x1,y1]=cur.bbox;const s=Math.min(innerWidth/(x1-x0),(innerHeight-50)/(y1-y0))*0.95;view={s:s,x:(innerWidth-(x1-x0)*s)/2-x0*s,y:50+((innerHeight-50)-(y1-y0)*s)/2-y0*s};
 document.getElementById('ait').href=cur.ait;document.getElementById('info').textContent=`${cur.pdf} — trang ${cur.page} · bản vẽ ${cur.doc}`;draw();}
function draw(){if(!seg)return;const dpr=devicePixelRatio,light=document.querySelector('input[name=bg]:checked').value==='light';
 ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle=light?'#fff':'#1e1e1e';ctx.fillRect(0,0,cv.width,cv.height);
 ctx.setTransform(view.s*dpr,0,0,view.s*dpr,view.x*dpr,view.y*dpr);
 const code=document.querySelector('input[name=src]:checked').value==='new'?cNew:cOld,colored=document.getElementById('color').checked,n=cur.n;
 const paths=Array.from({length:7},()=>new Path2D());
 for(let i=0;i<n;i++){const k=colored?code[i]:0,p=paths[k];p.moveTo(seg[4*i],seg[4*i+1]);p.lineTo(seg[4*i+2],seg[4*i+3]);}
 ctx.lineWidth=0.6/view.s;ctx.strokeStyle=light?'rgba(80,80,80,.55)':'rgba(170,170,170,.45)';ctx.stroke(paths[0]);
 ctx.lineWidth=Math.max(1.6/view.s,0.4);for(let k=1;k<7;k++){ctx.strokeStyle=COL[k];ctx.stroke(paths[k]);}}
cv.addEventListener('wheel',e=>{e.preventDefault();const f=Math.exp(-e.deltaY*0.0015);view.x=e.clientX-(e.clientX-view.x)*f;view.y=e.clientY-(e.clientY-view.y)*f;view.s*=f;draw();},{passive:false});
let drag=null;cv.addEventListener('mousedown',e=>drag=[e.clientX,e.clientY]);addEventListener('mouseup',()=>drag=null);
addEventListener('mousemove',e=>{if(!drag)return;view.x+=e.clientX-drag[0];view.y+=e.clientY-drag[1];drag=[e.clientX,e.clientY];draw();});
document.querySelectorAll('input').forEach(el=>el.addEventListener('change',draw));addEventListener('resize',size);
fetch('pages.json').then(r=>r.json()).then(p=>{pages=p;const s=document.getElementById('page');
 s.innerHTML=p.map((x,i)=>`<option value="${i}">${x.split} · ${x.pdf} — trang ${x.page} (${x.objects} object)</option>`).join('');
 s.onchange=()=>load(+s.value);const q=new URLSearchParams(location.search).get('stem');const i=Math.max(0,p.findIndex(x=>x.stem===q));s.value=i;size();load(i);});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default="datasets/review_objects")
    ap.add_argument("--relabel", default="datasets/relabel_gemini")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    rev, rel = Path(a.review), Path(a.relabel)
    out = rev / "viewer"
    out.mkdir(parents=True, exist_ok=True)
    man = {r["stem"]: r for r in json.loads((ROOT / "datasets/e12/manifest.json").read_text(encoding="utf-8"))["records"]}
    rows = {r["stem"]: r for r in csv.DictReader(open(rev / "review.csv", encoding="utf-8-sig"))}
    if a.all:
        stems = sorted(p.parent.name for p in rel.glob("vw_*/relabel_strokes.npz"))
    else:
        stems = [s.strip() for s in (rev / "reviewed.txt").read_text(encoding="utf-8").split() if s.strip()]
    pages = []
    for st in stems:
        z = np.load(ROOT / "datasets/e12" / man[st]["npz"])
        off = z["shape_offsets"].astype(np.int64)
        seg = z["segments"].astype(np.float32)
        t = np.load(rel / st / "relabel_strokes.npz")
        new = seg_codes(t["label"], t["ocls"], off)
        old = seg_codes(z["label"], z["ocls"], off)
        with open(out / f"{st}.bin", "wb") as fh:
            fh.write(seg.tobytes())
            fh.write(new.tobytes())
            fh.write(old.tobytes())
        m = (new > 0) | (old > 0)
        s2 = seg[m] if m.any() else seg
        r = rows.get(st, {})
        pages.append({"stem": st, "n": int(len(seg)), "split": man[st].get("split"), "pdf": man[st]["filename"], "page": int(man[st]["page_number"]),
                      "doc": r.get("document_id", ""), "ait": f"{a.url}/viewer.html?document={r.get('document_id', '')}&mode=hvac",
                      "objects": int(len(np.unique(t["oinst"][t["oinst"] >= 0]))),
                      "bbox": [float(s2[:, [0, 2]].min()) - 20, float(s2[:, [1, 3]].min()) - 20, float(s2[:, [0, 2]].max()) + 20,
                               float(s2[:, [1, 3]].max()) + 20]})
    (out / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    (out / "viewer.html").write_text(HTML, encoding="utf-8")
    print(f"{len(pages)} pages -> {out / 'viewer.html'}")


if __name__ == "__main__":
    main()
