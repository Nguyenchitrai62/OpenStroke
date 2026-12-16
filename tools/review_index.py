"""One overview page of the relabelled + reviewed Viewer pages (user 2026-11-23: see the results without opening every drawing).

Per reviewed page: the before / after picture (tools/relabel_diff.py: green kept, blue added, red removed), the counts, Claude's note
(claude_review.md row) and a link that opens the drawing in the local AI_Takeoff (the page number is shown; the viewer opens page 1).
Writes <review dir>/index.html with paths relative to it.

    py -3.12 tools/review_index.py [--review datasets/review_objects] [--relabel datasets/relabel_gemini] [--url http://127.0.0.1:8001]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def notes(md: Path) -> dict:
    out = {}
    if md.exists():
        for ln in md.read_text(encoding="utf-8").splitlines():
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(c) >= 5 and c[0].startswith("vw_"):
                out[c[0].split()[0]] = {"gemini": c[2], "claude": c[3], "check": c[4]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default="datasets/review_objects")
    ap.add_argument("--relabel", default="datasets/relabel_gemini")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    a = ap.parse_args()
    rev, rel = Path(a.review), Path(a.relabel)
    reviewed = [s.split("#")[0].strip() for s in (rev / "reviewed.txt").read_text(encoding="utf-8").splitlines()]
    reviewed = [s for s in reviewed if s]
    rows = {r["stem"]: r for r in csv.DictReader(open(rev / "review.csv", encoding="utf-8-sig"))}
    nt = notes(rev / "claude_review.md")
    cards = []
    for st in reviewed:
        d = rel / st
        if not (d / "diff.png").exists():
            subprocess.run([sys.executable, str(HERE / "relabel_diff.py"), str(d)], capture_output=True)
        r = rows.get(st, {})
        rl = json.loads((d / "relabel.json").read_text(encoding="utf-8")) if (d / "relabel.json").exists() else {}
        n_obj = sum(len(p["objects"]) for p in rl.get("pages", []))
        img = os.path.relpath(d / "diff.png", rev).replace("\\", "/")
        link = f"{a.url}/viewer.html?document={r.get('document_id', '')}&mode=hvac"
        n = nt.get(st, {})
        cards.append(f"""<section><h2>{html.escape(r.get('pdf', st))} — trang {r.get('page', '')}
<small>({html.escape(st)}, {html.escape(r.get('split', ''))}, {n_obj} object)</small></h2>
<p><a href="viewer/viewer.html?stem={st}" target="_blank"><b>Xem nét được gán (tô màu nét true)</b></a> ·
<a href="{link}" target="_blank">Mở trong AI_Takeoff để sửa: bản vẽ {r.get('document_id', '')}, chọn trang {r.get('page', '')}</a></p>
<p><b>Gemini:</b> {html.escape(n.get('gemini', ''))}<br><b>Claude:</b> {html.escape(n.get('claude', ''))}<br>
<b>Nên soi lại:</b> {html.escape(n.get('check', ''))}</p>
<a href="{img}" target="_blank"><img src="{img}" loading="lazy"></a></section>""")
    page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Review nhãn Viewer</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#f7f7f7;color:#222}} section{{background:#fff;border:1px solid #ddd;
border-radius:8px;padding:12px 16px;margin:0 0 18px}} h2{{font-size:17px;margin:0 0 6px}} small{{color:#666;font-weight:normal}}
img{{width:100%;height:auto;border:1px solid #eee}} .legend span{{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:4px;color:#fff}}
</style></head><body><h1>Review nhãn Viewer sau Gemini + Claude ({len(cards)} trang)</h1>
<p class="legend"><span style="background:#00b34d">giữ</span><span style="background:#1a66ff">Gemini thêm</span>
<span style="background:#ff1a33">Gemini xoá</span> — nhãn cũ (Viewer) so với nhãn mới. Sửa trong AI_Takeoff, thư mục Dataset › Chờ review.</p>
{''.join(cards)}</body></html>"""
    (rev / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(cards)} pages -> {rev / 'index.html'}")


if __name__ == "__main__":
    main()
