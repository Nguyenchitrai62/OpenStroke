"""Render razor-sharp real-PDF + #ID:Class visual inspection sheets for ALL 201 HVAC pages.

Runs under AI_Takeoff's Python (`F:/Source_code/AI_Takeoff/BE/.venv/Scripts/python.exe`) so PyMuPDF (`fitz`)
renders the exact PDF artwork (including ALL CAD text: MFD, VCD, FD, VAV, FCU, UP, DN, SAD, D250!)
and overlays every current GT polygon with its exact `#id:Class` tag — giving vision agents the exact
same view a human sees inside AI_Takeoff Web!

For each page `<stem>`, writes to `datasets/visual_qa_sheets/<stem>/`:
  - `overview.png`: full-page HVAC region overview showing zone grid (Z1..Zk) & missing branches
  - `z1.png` .. `zK.png`: high-res zoomed crops covering 100% of active HVAC objects with readable `#id:Class`
  - `meta.json`: zone bounding boxes (in PDF pt coordinates), object count, class counts, per-zone object IDs
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF (runs in AI_Takeoff's venv, never imported by openstroke package)
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"f:\Source_code\OpenStroke")
GT_DIR = ROOT / "datasets" / "score_pack_v8_clean" / "gt"
PAGES_JSON = ROOT / "datasets" / "score_pack_v8_clean" / "pages.json"
STAGED_DIR = ROOT / "datasets" / "aitakeoff_sync" / "staged_pdfs" / "hvac"
OUT_ROOT = ROOT / "datasets" / "visual_qa_sheets"

# High-contrast RGBA fill + solid outline colors matching AI_Takeoff Web conventions
STYLE: dict[str, tuple[tuple[int, int, int, int], tuple[int, int, int, int], str]] = {
    "Duct": ((56, 189, 248, 72), (2, 132, 199, 235), "D"),
    "Elbow": ((251, 191, 36, 85), (217, 119, 6, 240), "E"),
    "Elbow vuông": ((249, 115, 22, 92), (194, 65, 12, 245), "EV"),
    "Concentric Reducer": ((192, 132, 252, 88), (126, 34, 206, 245), "CRd"),
    "Concentric Reducer vuông tròn": ((168, 85, 247, 102), (107, 33, 168, 250), "CRdVT"),
    "Eccentric Reducer": ((251, 146, 60, 88), (194, 65, 12, 245), "ERd"),
    "Eccentric Reducer vuông tròn": ((234, 88, 12, 102), (154, 52, 18, 250), "ERdVT"),
    "Reducer vuông tròn": ((168, 85, 247, 102), (107, 33, 168, 250), "RdVT"),
    "Chân rẽ": ((132, 204, 22, 85), (77, 124, 15, 240), "CR"),
    "Chân rẽ vuông tròn": ((22, 163, 74, 100), (21, 128, 61, 250), "CRVT"),
    "Tee": ((236, 72, 153, 95), (190, 24, 93, 245), "Tee"),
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
    return ((148, 163, 184, 70), (71, 85, 105, 220), nm[:4])


def _get_font(size: int):
    for fp in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_crop(
    page: fitz.Page,
    objs: list[dict[str, Any]],
    clip_rect: fitz.Rect,
    target_max_px: int,
    draw_ids: bool = True,
    zones_overlay: list[tuple[str, fitz.Rect]] | None = None,
) -> Image.Image:
    w_pt = max(clip_rect.width, 1.0)
    h_pt = max(clip_rect.height, 1.0)
    scale = min(6.0, max(0.5, target_max_px / max(w_pt, h_pt)))
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat, clip=clip_rect, alpha=False)
    base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x0_c, y0_c = clip_rect.x0, clip_rect.y0

    # Draw polygons intersecting clip_rect
    vis_labels: list[tuple[float, float, str, tuple[int, int, int, int]]] = []
    for idx, o in enumerate(objs):
        vs = o.get("vertices") or []
        if len(vs) < 3:
            continue
        xs = [float(p[0]) for p in vs]
        ys = [float(p[1]) for p in vs]
        if max(xs) < clip_rect.x0 or min(xs) > clip_rect.x1 or max(ys) < clip_rect.y0 or min(ys) > clip_rect.y1:
            continue
        pts_px = [((x - x0_c) * scale, (y - y0_c) * scale) for x, y in zip(xs, ys)]
        fill_c, edge_c, tag = _style_of(str(o.get("shape_name") or ""))
        draw.polygon(pts_px, fill=fill_c, outline=edge_c)
        # Thicker 2px outline
        draw.line(pts_px + [pts_px[0]], fill=edge_c, width=2)
        if draw_ids:
            # Place label at bbox center clamped into crop
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            if clip_rect.x0 <= cx <= clip_rect.x1 and clip_rect.y0 <= cy <= clip_rect.y1:
                vis_labels.append(((cx - x0_c) * scale, (cy - y0_c) * scale, f"{idx}:{tag}", edge_c))

    if zones_overlay:
        zfont = _get_font(28)
        for zname, zr in zones_overlay:
            rx0, ry0 = (zr.x0 - x0_c) * scale, (zr.y0 - y0_c) * scale
            rx1, ry1 = (zr.x1 - x0_c) * scale, (zr.y1 - y0_c) * scale
            draw.rectangle([rx0, ry0, rx1, ry1], outline=(220, 38, 38, 220), width=3)
            draw.rectangle([rx0 + 2, ry0 + 2, rx0 + 58, ry0 + 38], fill=(220, 38, 38, 210))
            draw.text((rx0 + 8, ry0 + 4), zname, fill=(255, 255, 255, 255), font=zfont)

    out = Image.alpha_composite(base, overlay)
    if draw_ids and vis_labels:
        tdraw = ImageDraw.Draw(out)
        fsize = 11 if len(vis_labels) > 120 else (12 if len(vis_labels) > 50 else 13)
        font = _get_font(fsize)
        for px, py, txt, ec in vis_labels:
            bbox = tdraw.textbbox((px, py), txt, font=font, anchor="mm")
            pad = 1
            tdraw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=(255, 255, 255, 205))
            tdraw.text((px, py), txt, fill=(15, 23, 42, 255), font=font, anchor="mm")

    return out.convert("RGB")


def render_one_page(task: dict[str, Any]) -> dict[str, Any]:
    stem = task["stem"]
    pdf_path = STAGED_DIR / f"{stem}.pdf"
    gt_path = GT_DIR / f"{stem}.json"
    out_dir = OUT_ROOT / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    objs = json.loads(gt_path.read_text(encoding="utf-8"))
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[0]
        pr = page.rect  # display top-left coordinates matching GT!

        # Compute bounding box of all HVAC objects (+ margin) so we don't waste pixels on title blocks/margins
        xs_all, ys_all = [], []
        obj_centers = []
        for idx, o in enumerate(objs):
            vs = o.get("vertices") or []
            if len(vs) < 3:
                continue
            xs = [float(p[0]) for p in vs]
            ys = [float(p[1]) for p in vs]
            xs_all.extend((min(xs), max(xs)))
            ys_all.extend((min(ys), max(ys)))
            obj_centers.append((idx, 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))))

        if xs_all:
            pad_x = max(40.0, 0.04 * (max(xs_all) - min(xs_all)))
            pad_y = max(40.0, 0.04 * (max(ys_all) - min(ys_all)))
            hvac_rect = fitz.Rect(
                max(pr.x0, min(xs_all) - pad_x),
                max(pr.y0, min(ys_all) - pad_y),
                min(pr.x1, max(xs_all) + pad_x),
                min(pr.y1, max(ys_all) + pad_y),
            )
        else:
            hvac_rect = fitz.Rect(pr)

        # Choose tile grid (2x2 for <=250 objs, 3x2 for 251..650, 3x3 for >650) with 8% overlap so nothing splits blindly
        n_obj = len(objs)
        if n_obj <= 120:
            cols, rows = 2, 1 if hvac_rect.width > 1.4 * hvac_rect.height else 2
        elif n_obj <= 320:
            cols, rows = 2, 2
        elif n_obj <= 700:
            cols, rows = 3, 2
        else:
            cols, rows = 3, 3

        tw = hvac_rect.width / cols
        th = hvac_rect.height / rows
        ov_x = 0.08 * tw
        ov_y = 0.08 * th

        zones_meta = []
        zones_overlay = []
        z_idx = 0
        for r_i in range(rows):
            for c_i in range(cols):
                zx0 = max(pr.x0, hvac_rect.x0 + c_i * tw - ov_x)
                zy0 = max(pr.y0, hvac_rect.y0 + r_i * th - ov_y)
                zx1 = min(pr.x1, hvac_rect.x0 + (c_i + 1) * tw + ov_x)
                zy1 = min(pr.y1, hvac_rect.y0 + (r_i + 1) * th + ov_y)
                zr = fitz.Rect(zx0, zy0, zx1, zy1)
                ids_in = [idx for idx, cx, cy in obj_centers if zx0 <= cx <= zx1 and zy0 <= cy <= zy1]
                if not ids_in and n_obj > 0:
                    continue
                z_idx += 1
                zname = f"Z{z_idx}"
                zones_overlay.append((zname, zr))
                z_img = _render_crop(page, objs, zr, target_max_px=1550, draw_ids=True)
                z_path = out_dir / f"z{z_idx}.png"
                z_img.save(str(z_path), optimize=True)
                zones_meta.append({
                    "zone": zname,
                    "file": str(z_path),
                    "rect_pt": [round(zx0, 1), round(zy0, 1), round(zx1, 1), round(zy1, 1)],
                    "n_objs": len(ids_in),
                })

        # Render full-page overview (showing whole page so missing outer branches are immediately visible!)
        ov_img = _render_crop(page, objs, pr, target_max_px=1650, draw_ids=False, zones_overlay=zones_overlay)
        ov_path = out_dir / "overview.png"
        ov_img.save(str(ov_path), optimize=True)

        meta = {
            "stem": stem,
            "split": task["split"],
            "page_pt": [round(pr.width, 1), round(pr.height, 1)],
            "n_objs": n_obj,
            "overview": str(ov_path),
            "zones": zones_meta,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"stem": stem, "n_objs": n_obj, "n_zones": len(zones_meta)}
    finally:
        doc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    stems_f = set(args.stems or [])
    tasks = [
        {"stem": p["stem"], "split": str(p.get("split") or "train")}
        for p in pages
        if (not stems_f or p["stem"] in stems_f)
        and (not args.skip_existing or not (OUT_ROOT / p["stem"] / "meta.json").is_file())
    ]
    print(f"[render_visual_qa] Rendering {len(tasks)} pages with {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(render_one_page, tasks):
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [render] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
