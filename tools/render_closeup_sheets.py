"""Stage 2: Render razor-sharp 3x3 close-up real-PDF contact sheets (600x600 px per flagged object!)
for ALL Priority-1 anomalies across all 201 HVAC pages.

Runs under AI_Takeoff's Python (`F:/Source_code/AI_Takeoff/BE/.venv/Scripts/python.exe`) with 12 workers.
Each panel shows:
  - Full real-PDF artwork (ALL CAD text MFD/VCD/VAV/UP/DN + interior lines/arcs)
  - Flagged target object in BRIGHT RED outline (NO text box covering its interior!)
  - Neighboring GT objects in crisp class colors + short class tags
  - Clear banner header `[slot] sid=<1-based> cur=<Class> | <flag reason>`

Writes:
  - `datasets/closeup_audit/sheets/sheet_NNNN.png`
  - `datasets/closeup_audit/sheets_manifest.json` (exact mapping sheet_id -> 9 items with stem, id, sid, cur, reasons)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz
import shapely
from shapely.geometry import Polygon
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"f:\Source_code\OpenStroke")
PACK = ROOT / "datasets" / "score_pack_v8_clean"
STAGED = ROOT / "datasets" / "aitakeoff_sync" / "staged_pdfs" / "hvac"
AUDIT_DIR = ROOT / "datasets" / "closeup_audit"
SHEETS_DIR = AUDIT_DIR / "sheets"

STYLE = {
    "Duct": ((56, 189, 248, 62), (2, 132, 199, 230), "D"),
    "Elbow": ((251, 191, 36, 75), (217, 119, 6, 235), "E"),
    "Elbow vuông": ((249, 115, 22, 85), (194, 65, 12, 240), "EV"),
    "Concentric Reducer": ((192, 132, 252, 80), (126, 34, 206, 240), "CRd"),
    "Concentric Reducer vuông tròn": ((168, 85, 247, 92), (107, 33, 168, 245), "CRdVT"),
    "Eccentric Reducer": ((251, 146, 60, 80), (194, 65, 12, 240), "ERd"),
    "Eccentric Reducer vuông tròn": ((234, 88, 12, 92), (154, 52, 18, 245), "ERdVT"),
    "Chân rẽ": ((132, 204, 22, 75), (77, 124, 15, 235), "CR"),
    "Chân rẽ vuông tròn": ((22, 163, 74, 88), (21, 128, 61, 245), "CRVT"),
    "Tee": ((236, 72, 153, 88), (190, 24, 93, 240), "Tee"),
}


def _style_of(nm: str):
    if nm in STYLE:
        return STYLE[nm]
    if nm.startswith("Elbow vuông"):
        return STYLE["Elbow vuông"]
    if nm.startswith("Elbow"):
        return STYLE["Elbow"]
    if nm.startswith("Concentric"):
        return STYLE["Concentric Reducer vuông tròn" if "vuông tròn" in nm else "Concentric Reducer"]
    if nm.startswith("Eccentric"):
        return STYLE["Eccentric Reducer vuông tròn" if "vuông tròn" in nm else "Eccentric Reducer"]
    if nm.startswith("Chân rẽ"):
        return STYLE["Chân rẽ vuông tròn" if "vuông tròn" in nm else "Chân rẽ"]
    if nm.startswith("Tee"):
        return STYLE["Tee"]
    return ((148, 163, 184, 65), (71, 85, 105, 220), nm[:4])


def _font(size: int):
    for fp in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_one_sheet(job: tuple[int, list[dict[str, Any]], str]) -> dict[str, Any]:
    sheet_id, items, sheets_dir_str = job
    sheets_dir = Path(sheets_dir_str)
    panel_w, panel_h = 560, 560
    hdr_h = 44
    cell_w, cell_h = panel_w, panel_h + hdr_h
    canvas = Image.new("RGB", (cell_w * 3, cell_h * 3), (248, 250, 252))
    cdraw = ImageDraw.Draw(canvas)
    hfont = _font(15)
    tfont = _font(13)

    # Group items by stem so each PDF is opened at most once per sheet!
    docs: dict[str, tuple[fitz.Document, list[dict], list[Polygon]]] = {}
    try:
        for slot, it in enumerate(items[:9]):
            stem = it["stem"]
            if stem not in docs:
                doc = fitz.open(str(STAGED / f"{stem}.pdf"))
                objs = json.loads((PACK / "gt" / f"{stem}.json").read_text(encoding="utf-8"))
                polys = [shapely.make_valid(Polygon(o["vertices"])) for o in objs]
                docs[stem] = (doc, objs, polys)
            doc, objs, polys = docs[stem]
            page = doc[0]
            is_add = it.get("kind") == "add"
            oid = int(it["id"])
            if is_add:
                t_verts = it.get("vertices") or []
                if len(t_verts) < 3:
                    continue
                p_tgt = shapely.make_valid(Polygon(t_verts))
            else:
                if oid < 0 or oid >= len(objs):
                    continue
                p_tgt = polys[oid]
                t_verts = objs[oid]["vertices"]
            b = p_tgt.bounds
            bw, bh = b[2] - b[0], b[3] - b[1]
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            half = max(22.0, min(140.0, 1.35 * max(bw, bh)))
            pr = page.rect
            clip = fitz.Rect(
                max(pr.x0, cx - half),
                max(pr.y0, cy - half),
                min(pr.x1, cx + half),
                min(pr.y1, cy + half),
            )
            scale = min(14.0, panel_w / max(clip.width, clip.height, 1.0))
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
            base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("RGBA")
            ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)
            cbox = shapely.box(clip.x0, clip.y0, clip.x1, clip.y1)

            nb_labels = []
            for j, oj in enumerate(objs):
                if (not is_add and j == oid) or not polys[j].intersects(cbox):
                    continue
                pts = [((x - clip.x0) * scale, (y - clip.y0) * scale) for x, y in oj["vertices"]]
                fc, ec, tag = _style_of(oj["shape_name"])
                draw.polygon(pts, fill=fc, outline=ec)
                draw.line(pts + [pts[0]], fill=ec, width=2)
                rp = polys[j].representative_point()
                if clip.x0 <= rp.x <= clip.x1 and clip.y0 <= rp.y <= clip.y1 and polys[j].area >= 4.0:
                    nb_labels.append(((rp.x - clip.x0) * scale, (rp.y - clip.y0) * scale, tag))

            # Draw target object LAST: bright EMERALD GREEN for proposed ADD, bright RED for existing GT audit
            t_pts = [((x - clip.x0) * scale, (y - clip.y0) * scale) for x, y in t_verts]
            if is_add:
                draw.polygon(t_pts, fill=(16, 185, 129, 60), outline=(5, 150, 105, 255))
                draw.line(t_pts + [t_pts[0]], fill=(5, 150, 105, 255), width=4)
            else:
                draw.polygon(t_pts, fill=(239, 68, 68, 55), outline=(220, 38, 38, 255))
                draw.line(t_pts + [t_pts[0]], fill=(220, 38, 38, 255), width=4)

            comp = Image.alpha_composite(base, ov).convert("RGB")
            td = ImageDraw.Draw(comp)
            for lx, ly, tag in nb_labels:
                bb = td.textbbox((lx, ly), tag, font=tfont, anchor="mm")
                td.rectangle([bb[0] - 2, bb[1] - 1, bb[2] + 2, bb[3] + 1], fill=(255, 255, 255))
                td.text((lx, ly), tag, fill=(15, 23, 42), font=tfont, anchor="mm")

            # Letterbox into panel_w x panel_h
            panel = Image.new("RGB", (panel_w, panel_h), (255, 255, 255))
            ox = (panel_w - comp.width) // 2
            oy = (panel_h - comp.height) // 2
            panel.paste(comp, (ox, oy))

            gx, gy = (slot % 3) * cell_w, (slot // 3) * cell_h
            # Header bar
            cdraw.rectangle([gx, gy, gx + cell_w - 1, gy + hdr_h - 1], fill=(30, 41, 59))
            short_st = stem[-16:] if len(stem) > 16 else stem
            r_short = it["reasons"][0][:34]
            hdr1 = f"[{slot + 1}] {short_st} #{it['id']} cur={it['cur']}"
            hdr2 = f"    {r_short}"
            cdraw.text((gx + 6, gy + 3), hdr1, fill=(255, 255, 255), font=hfont)
            cdraw.text((gx + 6, gy + 23), hdr2, fill=(253, 224, 71), font=tfont)
            canvas.paste(panel, (gx, gy + hdr_h))
            cdraw.rectangle([gx, gy, gx + cell_w - 1, gy + cell_h - 1], outline=(100, 116, 139), width=2)
    finally:
        for doc, _, _ in docs.values():
            doc.close()

    out_png = sheets_dir / f"sheet_{sheet_id:04d}.png"
    canvas.save(str(out_png), optimize=True)
    return {
        "sheet_id": sheet_id,
        "file": str(out_png),
        "items": [
            {
                "slot": idx + 1,
                "kind": it.get("kind", "gt"),
                "stem": it["stem"],
                "id": it["id"],
                "sid": it["sid"],
                "cur": it["cur"],
                "pred_class": it.get("pred_class", ""),
                "vertices": it.get("vertices") if it.get("kind") == "add" else None,
                "reasons": it["reasons"],
            }
            for idx, it in enumerate(items[:9])
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=str(AUDIT_DIR))
    ap.add_argument("--max-prio", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-tags", nargs="*", default=[], help="Optional anomaly prefixes to skip")
    args = ap.parse_args()

    audit_dir = Path(args.audit_dir)
    sheets_dir = audit_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    anoms = json.loads((audit_dir / "anomalies.json").read_text(encoding="utf-8"))
    skip_t = tuple(args.skip_tags or [])
    sel = [
        a for a in anoms
        if a["prio"] <= args.max_prio
        and (not skip_t or not all(r.startswith(skip_t) for r in a["reasons"]))
    ]
    # Sort by priority (Val13 + user cases first), then stem so same-page objects sit on the same sheet!
    prio_stems = {"vw_fcdf240ef63c_p0004", "vw_0b52e76afb2b_p0001"}
    sel.sort(key=lambda a: (
        0 if (a["stem"] in prio_stems or a["split"] == "val") else 1,
        a["stem"],
        a["id"],
    ))

    jobs = [(i + 1, sel[i * 9 : (i + 1) * 9], str(sheets_dir)) for i in range((len(sel) + 8) // 9)]
    print(f"[render_closeup] Rendering {len(sel)} anomalies into {len(jobs)} 3x3 sheets -> {sheets_dir} (workers={args.workers})...", flush=True)
    t0 = time.perf_counter()
    manifest = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done, res in enumerate(ex.map(_render_one_sheet, jobs), 1):
            manifest.append(res)
            if done % 30 == 0 or done == len(jobs):
                print(f"  [sheets] {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    (audit_dir / "sheets_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {audit_dir / 'sheets_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
