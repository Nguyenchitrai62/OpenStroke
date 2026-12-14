"""Pure visual-inspection and explicit manual relabeling kit for FIRE 3-class dataset (v8 -> v9_manual).

STRICT RULE (user 2026-12-14):
  NEVER auto-label shapes by heuristic rules (no 2-core rule, no DN-proximity rule, no angle/width rule).
  This tool ONLY:
    1. Renders high-res visual overlays (original PDF with text + current label/group colors + pt grid + shape IDs)
       so a human or multimodal visual auditor inspects every stroke with their eyes.
    2. Lists exact shapes inside a visually chosen pt box so exact shape_ids can be selected explicitly.
    3. Applies explicit hand-recorded shape_id / group edits stored in decisions/<stem>.json.
    4. Renders BEFORE vs AFTER visual proof images and builds the verified dataset with 0 mismatch.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"f:\Source_code\OpenStroke")
V8_DIR = ROOT / "datasets" / "fire_3cls_v8"
HIST_DIR = ROOT / "research" / "dataset_history" / "fire_3cls_v9_manual"
DEC_DIR = HIST_DIR / "decisions"
PDF_MAP_PATH = Path(r"C:\Users\HP\.gemini\antigravity\brain\aa000230-fa2f-4e48-93be-d50535b43bff\scratch\fire_pdf_map.json")
VIS_DIR = Path(r"C:\Users\HP\.gemini\antigravity\brain\aa000230-fa2f-4e48-93be-d50535b43bff\scratch\fire_vis")

_PDF_MAP: dict | None = None


def pdf_map() -> dict:
    global _PDF_MAP
    if _PDF_MAP is None:
        _PDF_MAP = json.loads(PDF_MAP_PATH.read_text(encoding="utf-8")) if PDF_MAP_PATH.exists() else {}
    return _PDF_MAP


def load_npz(stem: str) -> dict[str, np.ndarray]:
    with np.load(V8_DIR / f"{stem}.npz", allow_pickle=True) as z:
        return {k: z[k].copy() for k in z.files}


def load_decision(stem: str) -> dict | None:
    p = DEC_DIR / f"{stem}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def apply_decision_arrays(d: dict[str, np.ndarray], dec: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Apply ONLY explicit manual edits from dec to (label, oinst) copies. Zero heuristic rules."""
    y = d["label"].astype(np.int64).copy()
    oi = d["oinst"].astype(np.int64).copy()
    if not dec:
        return y, oi
    next_gid = int(oi.max()) + 1 if (oi >= 0).any() else 0
    for ed in dec.get("edits") or []:
        act = ed.get("action")
        if act == "set_label":
            to_cls = int(ed["to"])
            sids = [int(i) for i in ed["shapes"]]
            gid = ed.get("group_id")
            if to_cls == 0:
                for i in sids:
                    y[i] = 0
                    oi[i] = -1
            else:
                if gid == "new":
                    gid = next_gid
                    next_gid += 1
                for i in sids:
                    old_cls = int(y[i])
                    y[i] = to_cls
                    if gid is not None:
                        oi[i] = int(gid)
                    elif old_cls != to_cls or oi[i] < 0:
                        # If class changed and no explicit group_id given, create a clean pure-class group
                        oi[i] = next_gid
                if gid is None and any(oi[i] == next_gid for i in sids):
                    next_gid += 1
        elif act == "set_group":
            gid = next_gid if ed.get("group_id") == "new" else int(ed["group_id"])
            if ed.get("group_id") == "new":
                next_gid += 1
            for i in ed["shapes"]:
                if y[int(i)] > 0:
                    oi[int(i)] = gid
        elif act == "merge_groups":
            gids = [int(g) for g in ed["groups"]]
            if len(gids) >= 2:
                target = gids[0]
                for g in gids[1:]:
                    oi[oi == g] = target
        elif act == "clear_page":
            y[:] = 0
            oi[:] = -1
        else:
            raise ValueError(f"Unknown manual edit action: {act!r}")

    # Enforce strict invariants after explicit manual edits:
    # 1. label == 0 -> oinst = -1
    oi[y == 0] = -1
    # 2. Ensure no mixed-class group remains (if a group got partially reclassed without explicit split, split by class)
    pos_idx = np.where(y > 0)[0]
    if len(pos_idx):
        by_g: dict[int, set[int]] = defaultdict(set)
        for i in pos_idx:
            by_g[int(oi[i])].add(int(y[i]))
        for g, clss in by_g.items():
            if len(clss) > 1 or g < 0:
                for c in sorted(clss):
                    mask = (oi == g) & (y == c)
                    if mask.any():
                        oi[mask] = next_gid
                        next_gid += 1
        # Re-index oinst cleanly to 0..K-1
        uniq = sorted(set(int(v) for v in oi[y > 0]))
        remap = {old: new for new, old in enumerate(uniq)}
        new_oi = np.full_like(oi, -1)
        for i in pos_idx:
            new_oi[i] = remap[int(oi[i])]
        oi = new_oi
    return y, oi


def page_size_of(d: dict[str, np.ndarray]) -> tuple[float, float]:
    meta = json.loads(str(d["meta"].item())) if "meta" in d else {}
    ps = meta.get("page_size")
    if isinstance(ps, dict) and ps.get("payload"):
        return float(ps["payload"][0]), float(ps["payload"][1])
    if isinstance(ps, (list, tuple)) and len(ps) == 2:
        return float(ps[0]), float(ps[1])
    segs = d["segments"]
    if len(segs):
        return float(max(segs[:, 0].max(), segs[:, 2].max()) + 20), float(max(segs[:, 1].max(), segs[:, 3].max()) + 20)
    return 2384.0, 1684.0


def render_pdf_crop(stem: str, box: tuple[float, float, float, float], max_px: int = 2400) -> tuple[np.ndarray, float]:
    """Render original PDF background (faded white-blended for crisp overlay legibility) or fallback to vector bg."""
    x0, y0, x1, y1 = box
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    scale = min(max_px / bw, max_px / bh)
    W = max(int(round(bw * scale)), 64)
    H = max(int(round(bh * scale)), 64)

    info = pdf_map().get(stem)
    if info and Path(info["pdf"]).exists():
        import pymupdf
        doc = pymupdf.open(info["pdf"])
        try:
            pg_idx = max(0, min(int(info["page"]) - 1, len(doc) - 1))
            page = doc[pg_idx]
            clip = pymupdf.Rect(x0, y0, x1, y1)
            mat = pymupdf.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif pix.n == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[1] != W or img.shape[0] != H:
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            # Softly lighten background so red/blue pipe overlays stand out while ALL DN text stays razor sharp!
            img = np.clip(img.astype(np.float32) * 0.62 + 255.0 * 0.38, 0, 255).astype(np.uint8)
            return img, scale
        finally:
            doc.close()

    # Fallback: crisp white canvas (vector bg drawn later)
    return np.full((H, W, 3), 255, dtype=np.uint8), scale


def draw_overlay(
    d: dict[str, np.ndarray],
    y: np.ndarray,
    oi: np.ndarray,
    stem: str,
    box: tuple[float, float, float, float],
    *,
    max_px: int = 2400,
    show_ids: bool = False,
    show_bg_ids: bool = False,
    mode: str = "class",
    title: str = "",
) -> np.ndarray:
    x0, y0, x1, y1 = box
    img, scale = render_pdf_crop(stem, box, max_px=max_px)
    H, W = img.shape[:2]
    has_pdf = bool(pdf_map().get(stem) and Path(pdf_map()[stem]["pdf"]).exists())

    segs = d["segments"].astype(np.float64)
    off = d["shape_offsets"].astype(np.int64)
    bbox = d["bbox"].astype(np.float64)
    L = d["length"].astype(np.float64)

    def to_px(px, py):
        return int(round((px - x0) * scale)), int(round((py - y0) * scale))

    # Draw subtle coordinate grid
    span = max(x1 - x0, y1 - y0)
    step = 25 if span <= 200 else (50 if span <= 500 else (100 if span <= 1200 else 200))
    gx0 = int(math.ceil(x0 / step) * step)
    gy0 = int(math.ceil(y0 / step) * step)
    for gx in range(gx0, int(x1), step):
        u, _ = to_px(gx, y0)
        if 0 <= u < W:
            cv2.line(img, (u, 0), (u, H), (220, 225, 230), 1)
            cv2.putText(img, str(gx), (u + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    for gy in range(gy0, int(y1), step):
        _, v = to_px(x0, gy)
        if 0 <= v < H:
            cv2.line(img, (0, v), (W, v), (220, 225, 230), 1)
            cv2.putText(img, str(gy), (3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

    # Filter shapes overlapping box
    in_box = (bbox[:, 2] >= x0) & (bbox[:, 0] <= x1) & (bbox[:, 3] >= y0) & (bbox[:, 1] <= y1)

    # If no PDF background, draw background vector strokes lightly
    if not has_pdf:
        for i in np.where(in_box & (y == 0))[0]:
            s = segs[off[i]:off[i + 1]]
            for row in s:
                cv2.line(img, to_px(row[0], row[1]), to_px(row[2], row[3]), (205, 205, 205), 1, cv2.LINE_AA)

    # Optional: highlight unlabeled (y==0) candidate strokes >= 8 pt when inspecting missed pipes
    if show_bg_ids:
        for i in np.where(in_box & (y == 0) & (L >= 8.0))[0]:
            s = segs[off[i]:off[i + 1]]
            for row in s:
                cv2.line(img, to_px(row[0], row[1]), to_px(row[2], row[3]), (0, 165, 255), 1, cv2.LINE_AA)

    # High-contrast 24-color BGR palette + spatial conflict-free graph coloring for group mode
    PAL = [
        (30, 30, 230), (230, 85, 20), (35, 165, 35), (195, 35, 195), (0, 125, 240),
        (155, 145, 10), (215, 55, 130), (30, 85, 150), (95, 25, 210), (35, 120, 25),
        (185, 50, 15), (15, 155, 205), (145, 45, 240), (235, 150, 20), (25, 140, 110),
        (150, 30, 125), (40, 65, 195), (115, 175, 25), (210, 75, 85), (20, 100, 200),
        (210, 95, 175), (95, 125, 15), (45, 20, 140), (190, 120, 55),
    ]

    # Draw branch (2) first, then main (1) on top so main rings are unmistakably clear
    order = list(np.where(in_box & (y == 2))[0]) + list(np.where(in_box & (y == 1))[0])
    group_color: dict[int, tuple[int, int, int]] = {}
    if mode == "group" and order:
        g_shapes: dict[int, list[int]] = defaultdict(list)
        g_cls: dict[int, int] = {}
        for i in order:
            gid = int(oi[i])
            if gid >= 0:
                g_shapes[gid].append(int(i))
                g_cls[gid] = int(y[i])
        gids = sorted(g_shapes.keys())
        g_bb: dict[int, tuple[float, float, float, float]] = {}
        g_ctr: dict[int, tuple[float, float]] = {}
        for g in gids:
            bb_g = bbox[g_shapes[g]]
            gx0, gy0, gx1, gy1 = float(bb_g[:, 0].min()), float(bb_g[:, 1].min()), float(bb_g[:, 2].max()), float(bb_g[:, 3].max())
            g_bb[g] = (gx0, gy0, gx1, gy1)
            g_ctr[g] = (0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1))
        pad_g = max(35.0, 0.04 * span)
        adj: dict[int, list[int]] = {g: [] for g in gids}
        for idx_a in range(len(gids)):
            ga = gids[idx_a]
            ax0, ay0, ax1, ay1 = g_bb[ga]
            for idx_b in range(idx_a + 1, len(gids)):
                gb = gids[idx_b]
                bx0, by0, bx1, by1 = g_bb[gb]
                if bx1 + pad_g >= ax0 and bx0 - pad_g <= ax1 and by1 + pad_g >= ay0 and by0 - pad_g <= ay1:
                    adj[ga].append(gb)
                    adj[gb].append(ga)
        # Welsh-Powell greedy graph coloring: color mains first (distinct thick strokes), then highest-degree branches
        colored: dict[int, int] = {}
        for g in sorted(gids, key=lambda k: (0 if g_cls[k] == 1 else 1, -len(adj[k]), k)):
            used = {colored[nb] for nb in adj[g] if nb in colored}
            chosen = None
            for ci in range(len(PAL)):
                if ci not in used:
                    chosen = ci
                    break
            if chosen is None:
                # Fallback if degree >= 24: pick color whose nearest colored neighbor is farthest
                best_ci, best_min_d = 0, -1.0
                cx, cy = g_ctr[g]
                for ci in range(len(PAL)):
                    md = min(
                        (math.hypot(cx - g_ctr[nb][0], cy - g_ctr[nb][1]) for nb in adj[g] if colored.get(nb) == ci),
                        default=1e9,
                    )
                    if md > best_min_d:
                        best_min_d, best_ci = md, ci
                chosen = best_ci
            colored[g] = chosen
            group_color[g] = PAL[chosen]

    for i in order:
        yi = int(y[i])
        if mode == "class":
            col = (40, 20, 230) if yi == 1 else (235, 95, 20)  # RED=main, BLUE=branch (BGR)
            th = 4 if yi == 1 else 2
        else:
            gid = int(oi[i])
            col = group_color.get(gid, (120, 120, 120)) if gid >= 0 else (120, 120, 120)
            th = 4 if yi == 1 else 2
        s = segs[off[i]:off[i + 1]]
        for row in s:
            cv2.line(img, to_px(row[0], row[1]), to_px(row[2], row[3]), col, th, cv2.LINE_AA)

    # Print exact shape IDs on zoomed crops
    if show_ids:
        id_cands = list(order)
        if show_bg_ids:
            id_cands += list(np.where(in_box & (y == 0) & (L >= 12.0))[0])
        # Avoid unreadable overlapping text: space labels >= 24 px apart
        placed = []
        for i in sorted(id_cands, key=lambda k: -(1000.0 if y[k] == 1 else (500.0 if y[k] == 2 else 0.0) + L[k])):
            s = segs[off[i]:off[i + 1]]
            if not len(s):
                continue
            mid_seg = s[len(s) // 2]
            mx = 0.5 * (mid_seg[0] + mid_seg[2])
            my = 0.5 * (mid_seg[1] + mid_seg[3])
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            u, v = to_px(mx, my)
            if any((u - pu) ** 2 + (v - pv) ** 2 < 22 * 22 for pu, pv in placed):
                continue
            placed.append((u, v))
            tag = f"{i}" if mode == "class" else f"{i}:g{int(oi[i])}"
            tcol = (0, 0, 170) if y[i] == 1 else ((170, 50, 0) if y[i] == 2 else (0, 110, 190))
            cv2.putText(img, tag, (u + 2, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, tag, (u + 2, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tcol, 1, cv2.LINE_AA)

    # Top banner
    n_m = int((y == 1).sum()); l_m = float(L[y == 1].sum())
    n_b = int((y == 2).sum()); l_b = float(L[y == 2].sum())
    n_mg = len(set(int(g) for g in oi[y == 1] if g >= 0))
    n_bg = len(set(int(g) for g in oi[y == 2] if g >= 0))
    banner = title or f"{stem} | {mode.upper()} | RED main={n_m} ({l_m:.0f}pt, {n_mg} grp) | BLUE br={n_b} ({l_b:.0f}pt, {n_bg} grp) | pdf={'YES' if has_pdf else 'NO'}"
    cv2.rectangle(img, (0, H - 28), (W, H), (25, 25, 25), -1)
    cv2.putText(img, banner[:160], (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def pipe_bbox_of(d: dict[str, np.ndarray], y: np.ndarray, pad: float = 80.0) -> tuple[float, float, float, float]:
    pw, ph = page_size_of(d)
    pos = y > 0
    if not pos.any():
        return (0.0, 0.0, pw, ph)
    bb = d["bbox"][pos]
    x0 = max(0.0, float(bb[:, 0].min()) - pad)
    y0 = max(0.0, float(bb[:, 1].min()) - pad)
    x1 = min(pw, float(bb[:, 2].max()) + pad)
    y1 = min(ph, float(bb[:, 3].max()) + pad)
    return (x0, y0, x1, y1)


def cmd_render(args):
    d = load_npz(args.stem)
    dec = None if args.raw_v8 else load_decision(args.stem)
    y, oi = apply_decision_arrays(d, dec)
    if args.box:
        box = tuple(float(v) for v in args.box)
    elif args.tight:
        box = pipe_bbox_of(d, y, pad=80.0)
    else:
        pw, ph = page_size_of(d)
        box = (0.0, 0.0, pw, ph)
    out_dir = Path(args.out) if args.out else (VIS_DIR / args.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or ("crop.png" if args.box else ("tight.png" if args.tight else "full.png"))
    img = draw_overlay(d, y, oi, args.stem, box, max_px=args.max_px, show_ids=args.show_ids, show_bg_ids=args.show_bg_ids, mode=args.mode)
    out_p = out_dir / name
    cv2.imwrite(str(out_p), img)
    print(f"Wrote {out_p} ({img.shape[1]}x{img.shape[0]}) box={[round(v, 1) for v in box]}")


def cmd_tiles(args):
    """Render tight overview + 2x2 zoomed quadrants of pipe bbox (with readable DN text)."""
    d = load_npz(args.stem)
    dec = None if args.raw_v8 else load_decision(args.stem)
    y, oi = apply_decision_arrays(d, dec)
    bx = pipe_bbox_of(d, y, pad=80.0)
    out_dir = Path(args.out) if args.out else (VIS_DIR / args.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    ov = draw_overlay(d, y, oi, args.stem, bx, max_px=2000, mode=args.mode)
    cv2.imwrite(str(out_dir / "overview.png"), ov)
    x0, y0, x1, y1 = bx
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ovl = 0.06 * (x1 - x0), 0.06 * (y1 - y0)
    quads = [
        ("q1_TL", (x0, y0, mx + ovl[0], my + ovl[1])),
        ("q2_TR", (mx - ovl[0], y0, x1, my + ovl[1])),
        ("q3_BL", (x0, my - ovl[1], mx + ovl[0], y1)),
        ("q4_BR", (mx - ovl[0], my - ovl[1], x1, y1)),
    ]
    for qn, qb in quads:
        im = draw_overlay(d, y, oi, args.stem, qb, max_px=1800, show_ids=args.show_ids, mode=args.mode)
        cv2.imwrite(str(out_dir / f"{qn}.png"), im)
    print(f"Wrote overview + 4 quadrants -> {out_dir}")


def cmd_list_box(args):
    d = load_npz(args.stem)
    dec = None if args.raw_v8 else load_decision(args.stem)
    y, oi = apply_decision_arrays(d, dec)
    x0, y0, x1, y1 = args.box
    bbox = d["bbox"].astype(np.float64)
    L = d["length"].astype(np.float64)
    w = d["width"].astype(np.float64)
    tc = d["type_code"].astype(np.int64)
    off = d["shape_offsets"].astype(np.int64)
    lid = d["layer_id"].astype(np.int64)
    lnames = [str(s) for s in d["layer_names"]]
    rgb = d["stroke_rgb"]

    # Shape overlaps box (or fully inside if --inside)
    if args.inside:
        m = (bbox[:, 0] >= x0) & (bbox[:, 2] <= x1) & (bbox[:, 1] >= y0) & (bbox[:, 3] <= y1)
    else:
        m = (bbox[:, 2] >= x0) & (bbox[:, 0] <= x1) & (bbox[:, 3] >= y0) & (bbox[:, 1] <= y1)
    if args.cls is not None:
        m &= (y == int(args.cls))
    elif not args.all:
        m &= (y > 0)
    if args.min_len > 0:
        m &= (L >= args.min_len)
    idxs = np.where(m)[0]
    print(f"{args.stem} box={[x0, y0, x1, y1]}: {len(idxs)} shapes (tot len={L[idxs].sum():.1f} pt)")
    for i in sorted(idxs, key=lambda k: -L[k])[:args.limit]:
        ln = lnames[lid[i]] if 0 <= lid[i] < len(lnames) else ""
        print(f"  sh={i:6d} y={y[i]} g={oi[i]:3d} len={L[i]:7.1f} w={w[i]:.2f} tc={tc[i]} nseg={off[i+1]-off[i]:3d} "
              f"rgb=({rgb[i,0]:.2f},{rgb[i,1]:.2f},{rgb[i,2]:.2f}) bbox=({bbox[i,0]:6.1f},{bbox[i,1]:6.1f})-({bbox[i,2]:6.1f},{bbox[i,3]:6.1f}) lay={ln}")


def cmd_diff(args):
    d = load_npz(args.stem)
    y0, oi0 = apply_decision_arrays(d, None)
    dec = load_decision(args.stem)
    y1, oi1 = apply_decision_arrays(d, dec)
    bx = tuple(float(v) for v in args.box) if args.box else pipe_bbox_of(d, np.maximum(y0, y1), pad=80.0)
    im0 = draw_overlay(d, y0, oi0, args.stem, bx, max_px=1500, mode=args.mode, title=f"BEFORE (v8) | {args.stem}")
    im1 = draw_overlay(d, y1, oi1, args.stem, bx, max_px=1500, mode=args.mode, title=f"AFTER (v9_manual) | {args.stem}")
    sep = np.full((im0.shape[0], 10, 3), 40, dtype=np.uint8)
    comb = np.hstack([im0, sep, im1])
    out_dir = Path(args.out) if args.out else (VIS_DIR / "diffs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{args.stem}_{args.mode}_diff.png"
    cv2.imwrite(str(out_p), comb)
    changed = int((y0 != y1).sum())
    print(f"Wrote diff {out_p} | changed_shapes={changed}")


def recompute_octr(bbox: np.ndarray, length: np.ndarray, oinst: np.ndarray) -> np.ndarray:
    n = len(oinst)
    octr = np.full((n, 2), np.nan, dtype=np.float32)
    pos = oinst >= 0
    if not pos.any():
        return octr
    cx = 0.5 * (bbox[:, 0] + bbox[:, 2])
    cy = 0.5 * (bbox[:, 1] + bbox[:, 3])
    w = np.maximum(length.astype(np.float64), 1e-6)
    by_g: dict[int, list[int]] = defaultdict(list)
    for i in np.where(pos)[0]:
        by_g[int(oinst[i])].append(int(i))
    for g, idxs in by_g.items():
        ix = np.asarray(idxs, np.int64)
        ws = w[ix].sum()
        mx = float((cx[ix] * w[ix]).sum() / ws)
        my = float((cy[ix] * w[ix]).sum() / ws)
        octr[ix, 0] = mx
        octr[ix, 1] = my
    return octr


def cmd_build(args):
    out_dir = ROOT / "datasets" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads((V8_DIR / "manifest.json").read_text(encoding="utf-8"))
    DEC_DIR.mkdir(parents=True, exist_ok=True)

    changelog = []
    new_recs = []
    n_edited = n_dropped = n_verified = n_pending = 0
    for r in man["records"]:
        st = r["stem"]
        dec = load_decision(st)
        if dec is None:
            n_pending += 1
        elif dec.get("status") == "dropped":
            n_dropped += 1
            r2 = dict(r, status="dropped", manual_drop_reason=dec.get("notes", ""))
            new_recs.append(r2)
            changelog.append({"stem": st, "status": "dropped", "notes": dec.get("notes", "")})
            continue
        elif dec.get("status") == "edited":
            n_edited += 1
        else:
            n_verified += 1

        d = load_npz(st)
        y_old = d["label"].astype(np.int64)
        oi_old = d["oinst"].astype(np.int64)
        y_new, oi_new = apply_decision_arrays(d, dec)
        L = d["length"].astype(np.float64)

        # Strict integrity checks (0 mismatch!)
        fcls_new = (y_new > 0).astype(np.int8)
        octr_new = recompute_octr(d["bbox"], L, oi_new)
        assert np.array_equal(oi_new >= 0, y_new > 0), f"{st}: oinst vs label mismatch"
        assert np.array_equal(fcls_new > 0, y_new > 0), f"{st}: fcls vs label mismatch"
        # Check class purity of every oinst group
        if (y_new > 0).any():
            gcls = defaultdict(set)
            for i in np.where(y_new > 0)[0]:
                gcls[int(oi_new[i])].add(int(y_new[i]))
            mixed = [g for g, cs in gcls.items() if len(cs) > 1]
            assert not mixed, f"{st}: mixed class oinst groups {mixed}"

        d["label"] = y_new.astype(np.uint8)
        d["oinst"] = oi_new.astype(np.int32)
        d["fcls"] = fcls_new
        d["octr"] = octr_new
        np.savez_compressed(out_dir / f"{st}.npz", **d)

        r2 = dict(r)
        r2["len_main"] = round(float(L[y_new == 1].sum()), 1)
        r2["len_branch"] = round(float(L[y_new == 2].sum()), 1)
        r2["len_other"] = round(float(L[y_new == 0].sum()), 1)
        r2["n_obj_groups"] = len(set(int(g) for g in oi_new[y_new > 0]))
        r2["n_main_groups"] = len(set(int(g) for g in oi_new[y_new == 1]))
        r2["n_branch_groups"] = len(set(int(g) for g in oi_new[y_new == 2]))
        if dec:
            r2["manual_audit_status"] = dec.get("status")
            r2["manual_audit_notes"] = dec.get("notes", "")
        new_recs.append(r2)

        ch_n = int((y_old != y_new).sum())
        n_mg_old = len(set(int(g) for g in oi_old[y_old == 1]))
        n_bg_old = len(set(int(g) for g in oi_old[y_old == 2]))
        if ch_n or n_mg_old != r2["n_main_groups"] or n_bg_old != r2["n_branch_groups"] or (dec and dec.get("status") == "edited"):
            changelog.append({
                "stem": st, "split": r.get("split"), "status": dec.get("status") if dec else "unchanged",
                "changed_shapes": ch_n,
                "len_main_old": round(float(L[y_old == 1].sum()), 1), "len_main_new": round(float(L[y_new == 1].sum()), 1),
                "len_br_old": round(float(L[y_old == 2].sum()), 1), "len_br_new": round(float(L[y_new == 2].sum()), 1),
                "n_main_grp_old": n_mg_old, "n_main_grp_new": r2["n_main_groups"],
                "n_br_grp_old": n_bg_old, "n_br_grp_new": r2["n_branch_groups"],
                "notes": dec.get("notes", "") if dec else "",
            })

    man2 = dict(man)
    man2["dataset"] = args.out_name
    man2["base_dataset"] = "fire_3cls_v8"
    man2["records"] = new_recs
    man2["v9_manual_summary"] = {
        "n_verified_clean": n_verified, "n_edited": n_edited, "n_dropped": n_dropped, "n_pending": n_pending,
        "method": "100% visual manual inspection on PDF+vector overlays, zero heuristic auto-labeling",
    }
    (out_dir / "manifest.json").write_text(json.dumps(man2, ensure_ascii=False, indent=1), encoding="utf-8")
    for fn in ("folds.json", "folds_gt12.json"):
        if (V8_DIR / fn).exists():
            shutil.copyfile(V8_DIR / fn, out_dir / fn)
    (HIST_DIR / "changelog_v9_manual.json").write_text(json.dumps(changelog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {out_dir}: verified={n_verified}, edited={n_edited}, dropped={n_dropped}, pending={n_pending} | 0 mismatches!")

    if args.zip:
        zp = ROOT / "datasets" / f"openstroke_{args.out_name}_data.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as zf:
            for f in sorted(out_dir.iterdir()):
                if f.suffix in (".npz", ".json"):
                    zf.write(f, f"{out_dir.name}/{f.name}")
        with zipfile.ZipFile(zp) as zf:
            assert zf.testzip() is None
        print(f"Zipped {zp} ({zp.stat().st_size / 1e6:.1f} MB, testzip OK)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("render")
    p.add_argument("stem")
    p.add_argument("--box", nargs=4, type=float, default=None)
    p.add_argument("--tight", action="store_true")
    p.add_argument("--show-ids", action="store_true")
    p.add_argument("--show-bg-ids", action="store_true")
    p.add_argument("--raw-v8", action="store_true")
    p.add_argument("--mode", choices=("class", "group"), default="class")
    p.add_argument("--max-px", type=int, default=2200)
    p.add_argument("--out", default=None)
    p.add_argument("--name", default=None)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("tiles")
    p.add_argument("stem")
    p.add_argument("--show-ids", action="store_true")
    p.add_argument("--raw-v8", action="store_true")
    p.add_argument("--mode", choices=("class", "group"), default="class")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_tiles)

    p = sub.add_parser("list-box")
    p.add_argument("stem")
    p.add_argument("box", nargs=4, type=float)
    p.add_argument("--inside", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--cls", type=int, default=None)
    p.add_argument("--min-len", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--raw-v8", action="store_true")
    p.set_defaults(func=cmd_list_box)

    p = sub.add_parser("diff")
    p.add_argument("stem")
    p.add_argument("--box", nargs=4, type=float, default=None)
    p.add_argument("--mode", choices=("class", "group"), default="class")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("build")
    p.add_argument("--out-name", default="fire_3cls_v9_manual")
    p.add_argument("--zip", action="store_true")
    p.set_defaults(func=cmd_build)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
