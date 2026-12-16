"""Pure visual-inspection and explicit manual relabeling kit for PLUMBING dataset (v6 + v7 -> plumbing_v8_manual).

STRICT RULE (user 2026-12-14 & 2026-12-16):
  NEVER auto-label shapes by heuristic rules.
  This tool ONLY:
    1. Renders razor-sharp visual overlays on top of the original PDF (preserving every CW/HW/DR/VENT/DN text
       and title block) showing:
         - mode=label: y=1 labeled pipes in BOLD RED; unlabeled y=0 strokes in the SAME labeled layers in
           BRIGHT CYAN; unlabeled y=0 strokes in suspected pipe-named layers in BRIGHT ORANGE; all other bg faded.
         - mode=group: oinst item groups in conflict-free 24-color palette.
    2. Prints exact layer & shape breakdown (`info`, `list-box`) so a visual auditor inspects with their own eyes.
    3. Applies ONLY explicit hand-recorded decisions stored in decisions/<stem>.json (`verified_clean`, `edited`, `dropped`).
    4. Renders BEFORE vs AFTER visual proof images and builds datasets/plumbing_v8_manual with 0 mismatch.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"f:\Source_code\OpenStroke")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V6_DIR = ROOT / "datasets" / "plumbing_v6"
V7_DIR = ROOT / "datasets" / "plumbing_v7"
F9_DIR = ROOT / "datasets" / "fire_3cls_v9_manual"
E13_DIR = ROOT / "datasets" / "e13_v10_verified"
OUT_DIR = ROOT / "datasets" / "plumbing_v8_manual"
HIST_DIR = ROOT / "research" / "dataset_history" / "plumbing_v8_manual"
DEC_DIR = HIST_DIR / "decisions"
SCRATCH = Path(r"C:\Users\HP\.gemini\antigravity\brain\aa000230-fa2f-4e48-93be-d50535b43bff\scratch")
PDF_MAP_PATH = SCRATCH / "plumbing_pdf_map.json"
VIS_DIR = SCRATCH / "plumbing_vis"

PIPE_HINT_KWS = (
    "pipe", "ong", "cw", "hw", "san", "waste", "vent", "storm", "drain",
    "cap", "thoat", "nuoc", "plumb", "p-", "p_", "ws", "dw", "sw", "rw", "ww",
    "ctn", "tn-", "cn-", "pb-", "cwp", "hwp", "wwp", "svp", "stp", "rwp",
)
NONPIPE_HINT_KWS = (
    "text", "txt", "dim", "grid", "axis", "wall", "tuong", "door", "cua", "furn", "arch",
    "stru", "col", "beam", "hatch", "hach", "note", "ghi", "chu", "title", "frame", "khung",
    "truc", "equip", "fixt", "thiet", "sanitary", "sanytary", "valve", "van", "sym", "block",
    "anno", "leader", "fire", "elec", "hvac", "gio", "gas", "wipeout", "cloud", "cloude",
    "glaz", "window", "slab", "open", "arrow", "rev", "fitting", "coupling", "iden", "prop-line",
)

_PDF_MAP: dict | None = None


def pdf_map() -> dict:
    global _PDF_MAP
    if _PDF_MAP is None:
        _PDF_MAP = json.loads(PDF_MAP_PATH.read_text(encoding="utf-8")) if PDF_MAP_PATH.exists() else {}
    return _PDF_MAP


def resolve_npz_path(stem: str, base: str | None = None) -> tuple[Path, str]:
    if base == "v6":
        p = V6_DIR / f"{stem}.npz"
        if p.exists():
            return p, "v6"
    elif base == "v7":
        p = V7_DIR / f"{stem}.npz"
        if p.exists():
            return p, "v7"
    elif base == "fire_v9":
        p = F9_DIR / f"{stem}.npz"
        if p.exists():
            return p, "fire_v9"
    elif base == "e13_v10":
        p = E13_DIR / f"{stem}.npz"
        if p.exists():
            return p, "e13_v10"
    p7 = V7_DIR / f"{stem}.npz"
    if p7.exists():
        return p7, "v7"
    p6 = V6_DIR / f"{stem}.npz"
    if p6.exists():
        return p6, "v6"
    raise FileNotFoundError(f"Stem {stem!r} (base={base!r}) not found in plumbing_v6/v7/fire_v9/e13_v10")


def load_npz(stem: str, base: str | None = None) -> tuple[dict[str, np.ndarray], str]:
    p, ver = resolve_npz_path(stem, base=base)
    with np.load(p, allow_pickle=True) as z:
        return {k: z[k].copy() for k in z.files}, ver


def load_decision(stem: str) -> dict | None:
    p = DEC_DIR / f"{stem}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_decision(stem: str, dec: dict) -> Path:
    DEC_DIR.mkdir(parents=True, exist_ok=True)
    p = DEC_DIR / f"{stem}.json"
    p.write_text(json.dumps(dec, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _box_mask(d: dict[str, np.ndarray], box: list[float] | tuple[float, float, float, float] | None) -> np.ndarray:
    bb = d["bbox"].astype(np.float64)
    if box is None:
        return np.ones(len(bb), dtype=bool)
    x0, y0, x1, y1 = [float(v) for v in box]
    cx = 0.5 * (bb[:, 0] + bb[:, 2])
    cy = 0.5 * (bb[:, 1] + bb[:, 3])
    return (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)


def apply_decision_arrays(d: dict[str, np.ndarray], dec: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Apply ONLY explicit manual edits from dec to (label, oinst) copies. Zero heuristic rules."""
    y = d["label"].astype(np.int64).copy()
    oi = d["oinst"].astype(np.int64).copy() if "oinst" in d else np.full(len(y), -1, dtype=np.int64)
    if not dec:
        return y, oi

    ln = [str(x) for x in d["layer_names"].tolist()] if "layer_names" in d else []
    li = d["layer_id"].astype(np.int64) if "layer_id" in d else np.full(len(y), -1, dtype=np.int64)
    name_to_lids: dict[str, list[int]] = defaultdict(list)
    for idx_l, nm in enumerate(ln):
        name_to_lids[nm].append(idx_l)

    next_gid = int(oi.max()) + 1 if (oi >= 0).any() else 0
    need_regroup = False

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
                    y[i] = 1
                    if gid is not None:
                        oi[i] = int(gid)
                    elif oi[i] < 0:
                        oi[i] = next_gid
                if gid is None and any(oi[i] == next_gid for i in sids):
                    next_gid += 1
                need_regroup = True
        elif act == "set_layer_label":
            to_cls = int(ed["to"])
            target_lids = set()
            for nm in ed.get("layers") or []:
                target_lids.update(name_to_lids.get(str(nm), []))
            for lid in ed.get("layer_ids") or []:
                target_lids.add(int(lid))
            m = np.isin(li, list(target_lids)) & _box_mask(d, ed.get("box"))
            if ed.get("exclude_box"):
                m &= ~_box_mask(d, ed["exclude_box"])
            if ed.get("min_len") is not None:
                m &= d["length"].astype(np.float64) >= float(ed["min_len"])
            if ed.get("max_len") is not None:
                m &= d["length"].astype(np.float64) <= float(ed["max_len"])
            if to_cls == 0:
                y[m] = 0
                oi[m] = -1
            else:
                y[m] = 1
                need_regroup = True
        elif act == "set_box_label":
            to_cls = int(ed["to"])
            m = _box_mask(d, ed["box"])
            if to_cls == 0:
                y[m] = 0
                oi[m] = -1
            else:
                y[m] = 1
                need_regroup = True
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
            need_regroup = False
        elif act == "regroup_oinst":
            need_regroup = True
        else:
            raise ValueError(f"Unknown manual edit action: {act!r}")

    if need_regroup and (y > 0).any() and not dec.get("keep_raw_oinst"):
        from openstroke.obj_groups import stroke_networks

        seg = np.asarray(d["segments"], dtype=np.float64)
        off = np.asarray(d["shape_offsets"], dtype=np.int64)
        own = np.repeat(np.arange(len(y), dtype=np.int64), np.diff(off))
        attrs = {k: d[k] for k in ("stroke_rgb", "fill_rgb", "width", "type_code") if k in d}
        # If every remaining positive shape already carries a valid non-negative oinst (e.g. pure to=0 cleanup
        # on a line_cls-separated v7 page), keep distinct old groups separated while splitting any disconnected pieces!
        pos_m = y > 0
        if (oi[pos_m] >= 0).all() and not any(
            ed.get("action") in ("set_label", "set_layer_label", "set_box_label") and int(ed.get("to", 0)) > 0
            for ed in (dec.get("edits") or [])
        ) and not dec.get("force_flat_regroup"):
            keep_cls = np.where(pos_m, oi + 1, 0).astype(np.int64)
            oi = stroke_networks(seg, own, keep_cls, attrs=attrs, same_cls_direct_touch=True).astype(np.int64)
        else:
            keep_bin = pos_m.astype(np.int64)
            oi = stroke_networks(seg, own, keep_bin, attrs=attrs).astype(np.int64)

    oi[y == 0] = -1
    pos_idx = np.where(y > 0)[0]
    if len(pos_idx):
        # Fill any stray -1 positive shape cleanly
        bad = pos_idx[oi[pos_idx] < 0]
        if len(bad):
            nxt = int(oi.max()) + 1 if (oi >= 0).any() else 0
            for i in bad:
                oi[i] = nxt
                nxt += 1
        uniq = sorted(set(int(v) for v in oi[pos_idx]))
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


def render_pdf_crop(stem: str, box: tuple[float, float, float, float], max_px: int = 2200) -> tuple[np.ndarray, float, bool]:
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
            img = np.clip(img.astype(np.float32) * 0.58 + 255.0 * 0.42, 0, 255).astype(np.uint8)
            return img, scale, True
        finally:
            doc.close()

    return np.full((H, W, 3), 255, dtype=np.uint8), scale, False


def _draw_segs(img: np.ndarray, segs: np.ndarray, off: np.ndarray, indices: np.ndarray,
               x0: float, y0: float, scale: float, color: tuple[int, int, int], thickness: int) -> None:
    if len(indices) == 0:
        return
    # Fast vectorized coordinate conversion + OpenCV polylines/lines
    for i in indices.tolist():
        s = segs[off[i]:off[i + 1]]
        if not len(s):
            continue
        p0x = np.rint((s[:, 0] - x0) * scale).astype(np.int32)
        p0y = np.rint((s[:, 1] - y0) * scale).astype(np.int32)
        p1x = np.rint((s[:, 2] - x0) * scale).astype(np.int32)
        p1y = np.rint((s[:, 3] - y0) * scale).astype(np.int32)
        for a, b, c, e in zip(p0x.tolist(), p0y.tolist(), p1x.tolist(), p1y.tolist()):
            cv2.line(img, (a, b), (c, e), color, thickness, cv2.LINE_AA)


def draw_overlay(
    d: dict[str, np.ndarray],
    y: np.ndarray,
    oi: np.ndarray,
    stem: str,
    box: tuple[float, float, float, float],
    *,
    max_px: int = 2200,
    mode: str = "label",
    title: str = "",
) -> np.ndarray:
    x0, y0, x1, y1 = box
    img, scale, has_pdf = render_pdf_crop(stem, box, max_px=max_px)
    H, W = img.shape[:2]

    segs = d["segments"].astype(np.float64)
    off = d["shape_offsets"].astype(np.int64)
    bbox = d["bbox"].astype(np.float64)
    L = d["length"].astype(np.float64)
    li = d["layer_id"].astype(np.int64) if "layer_id" in d else np.full(len(y), -1, dtype=np.int64)
    ln = [str(x) for x in d["layer_names"].tolist()] if "layer_names" in d else []

    # Coordinate grid in pt
    span = max(x1 - x0, y1 - y0)
    step = 25 if span <= 200 else (50 if span <= 500 else (100 if span <= 1200 else 200))
    gx0 = int(math.ceil(x0 / step) * step)
    gy0 = int(math.ceil(y0 / step) * step)
    for gx in range(gx0, int(x1), step):
        u = int(round((gx - x0) * scale))
        if 0 <= u < W:
            cv2.line(img, (u, 0), (u, H), (225, 228, 232), 1)
            cv2.putText(img, str(gx), (u + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    for gy in range(gy0, int(y1), step):
        v = int(round((gy - y0) * scale))
        if 0 <= v < H:
            cv2.line(img, (0, v), (W, v), (225, 228, 232), 1)
            cv2.putText(img, str(gy), (3, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)

    in_box = (bbox[:, 2] >= x0) & (bbox[:, 0] <= x1) & (bbox[:, 3] >= y0) & (bbox[:, 1] <= y1)

    if not has_pdf:
        _draw_segs(img, segs, off, np.where(in_box & (y == 0))[0], x0, y0, scale, (205, 205, 205), 1)

    if mode == "label":
        # Highlight unlabeled (y==0) strokes in SAME labeled layers (CYAN) and unlabeled pipe-named layers (ORANGE)
        # so missed pipes JUMP OUT to the visual auditor immediately!
        fg_lids = set(int(i) for i in np.unique(li[y > 0]) if 0 <= int(i) < len(ln))
        pipe_other_lids = set()
        for ii, nm in enumerate(ln):
            if ii in fg_lids:
                continue
            low = nm.lower()
            if any(k in low for k in PIPE_HINT_KWS) and not any(b in low for b in NONPIPE_HINT_KWS):
                pipe_other_lids.add(ii)
        if pipe_other_lids:
            m_or = in_box & (y == 0) & np.isin(li, list(pipe_other_lids)) & (L >= 2.0)
            _draw_segs(img, segs, off, np.where(m_or)[0], x0, y0, scale, (0, 145, 255), 2)  # BGR orange
        if fg_lids:
            m_cy = in_box & (y == 0) & np.isin(li, list(fg_lids)) & (L >= 1.5)
            _draw_segs(img, segs, off, np.where(m_cy)[0], x0, y0, scale, (220, 185, 0), 2)  # BGR cyan-blue
        # Draw labeled y==1 in bold RED on top
        _draw_segs(img, segs, off, np.where(in_box & (y > 0))[0], x0, y0, scale, (20, 20, 235), 2)
    else:
        PAL = [
            (30, 30, 230), (230, 85, 20), (35, 165, 35), (195, 35, 195), (0, 125, 240),
            (155, 145, 10), (215, 55, 130), (30, 85, 150), (95, 25, 210), (35, 120, 25),
            (185, 50, 15), (15, 155, 205), (145, 45, 240), (235, 150, 20), (25, 140, 110),
            (150, 30, 125), (40, 65, 195), (115, 175, 25), (210, 75, 85), (20, 100, 200),
            (210, 95, 175), (95, 125, 15), (45, 20, 140), (190, 120, 55),
        ]
        pos_in = np.where(in_box & (y > 0))[0]
        by_g: dict[int, list[int]] = defaultdict(list)
        for i in pos_in.tolist():
            by_g[int(oi[i])].append(i)
        for gid, idxs in by_g.items():
            col = PAL[abs(gid) % len(PAL)]
            _draw_segs(img, segs, off, np.array(idxs, dtype=np.int64), x0, y0, scale, col, 2)

    # Top legend banner
    bar_h = 34
    out = np.full((H + bar_h, W, 3), 24, dtype=np.uint8)
    out[bar_h:, :] = img
    fg_n = int((y > 0).sum())
    fg_L = float(L[y > 0].sum())
    n_g = len(set(int(v) for v in oi[y > 0] if v >= 0)) if fg_n else 0
    hdr = title or f"{stem} | mode={mode} | RED=y1({fg_n}sh,{fg_L:.0f}pt,{n_g}grp) | CYAN=unlab_same_layer | ORANGE=unlab_pipe_layer | pdf={int(has_pdf)}"
    cv2.putText(out, hdr[:170], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 250), 1, cv2.LINE_AA)
    return out


def cmd_info(args) -> None:
    d, ver = load_npz(args.stem, base=args.base)
    dec = load_decision(args.stem) if args.apply else None
    y, oi = apply_decision_arrays(d, dec)
    L = d["length"].astype(np.float64)
    tc = d["type_code"]
    li = d["layer_id"].astype(np.int64)
    ln = [str(x) for x in d["layer_names"].tolist()]
    bb = d["bbox"].astype(np.float64)
    pw, ph = page_size_of(d)
    fg = y > 0
    print(f"=== {args.stem} (base={ver}, size={pw:.0f}x{ph:.0f}, N={len(y)}, fg={int(fg.sum())} sh / {L[fg].sum():.1f} pt, tc2={100*L[fg&(tc==2)].sum()/max(L[fg].sum(),1):.1f}%) ===")
    if fg.any():
        x0, y0 = float(np.percentile(bb[fg, 0], 1)), float(np.percentile(bb[fg, 1], 1))
        x1, y1 = float(np.percentile(bb[fg, 2], 99)), float(np.percentile(bb[fg, 3], 99))
        print(f"  FG plan bbox (p1..p99): [{x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}]")
        in_p = (bb[:, 2] >= x0 - 10) & (bb[:, 0] <= x1 + 10) & (bb[:, 3] >= y0 - 10) & (bb[:, 1] <= y1 + 10)
        vals, cnts = np.unique(oi[fg], return_counts=True)
        print(f"  oinst groups: {len(vals)} (singletons={int((cnts==1).sum())})")
    else:
        in_p = np.ones(len(y), dtype=bool)
        print("  NEGATIVE PAGE (0 fg shapes)")

    print("  --- LABELED LAYERS (sorted by fg_pt) ---")
    fg_lids = set(int(i) for i in np.unique(li[fg]) if 0 <= int(i) < len(ln))
    rows = []
    for ii in fg_lids:
        m_f = fg & (li == ii); m_b = (~fg) & (li == ii); m_bp = m_b & in_p
        rows.append((float(L[m_f].sum()), ii, ln[ii], int(m_f.sum()), float(L[m_b].sum()), float(L[m_bp].sum()), int((tc[m_f] == 2).sum())))
    for fl, ii, nm, fn_, bl, bpl, n2 in sorted(rows, reverse=True):
        print(f"    [{ii:3d}] {nm:48s} | fg={fl:7.0f}pt ({fn_:4d}sh, tc2={n2:3d}) | bg_tot={bl:7.0f}pt | bg_inPlan={bpl:7.0f}pt")

    print("  --- TOP UNLABELED LAYERS (bg_inPlan >= 200pt, sorted by bg_inPlan) ---")
    urows = []
    for ii in np.unique(li[~fg]):
        ii = int(ii)
        if ii < 0 or ii >= len(ln) or ii in fg_lids:
            continue
        m_bp = (~fg) & in_p & (li == ii)
        bpl = float(L[m_bp].sum())
        if bpl >= 200.0:
            low = ln[ii].lower()
            hint = "*" if (any(k in low for k in PIPE_HINT_KWS) and not any(b in low for b in NONPIPE_HINT_KWS)) else " "
            urows.append((bpl, hint, ii, ln[ii], int(m_bp.sum()), float(L[(~fg) & (li == ii)].sum())))
    for bpl, hint, ii, nm, cnt, bl in sorted(urows, reverse=True)[:20]:
        print(f"   {hint}[{ii:3d}] {nm:48s} | bg_inPlan={bpl:7.0f}pt ({cnt:4d}sh) | bg_tot={bl:7.0f}pt")


def cmd_render(args) -> None:
    d, ver = load_npz(args.stem, base=args.base)
    dec = load_decision(args.stem) if args.apply else None
    y, oi = apply_decision_arrays(d, dec)
    pw, ph = page_size_of(d)
    box = tuple(args.box) if args.box else (0.0, 0.0, pw, ph)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out) if args.out else (VIS_DIR / f"{args.stem}_{ver}_{args.mode}.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img = draw_overlay(d, y, oi, args.stem, box, max_px=args.max_px, mode=args.mode)
    cv2.imwrite(str(out_p), img)
    print(f"Wrote {out_p} ({img.shape[1]}x{img.shape[0]})")


def cmd_list_box(args) -> None:
    d, ver = load_npz(args.stem, base=args.base)
    dec = load_decision(args.stem) if args.apply else None
    y, oi = apply_decision_arrays(d, dec)
    m = _box_mask(d, args.box)
    if args.only == "fg":
        m &= y > 0
    elif args.only == "bg":
        m &= y == 0
    L = d["length"].astype(np.float64)
    li = d["layer_id"].astype(np.int64)
    ln = [str(x) for x in d["layer_names"].tolist()]
    tc = d["type_code"]
    rgb = np.where((tc == 2)[:, None], d["fill_rgb"], d["stroke_rgb"])
    idxs = np.where(m)[0]
    print(f"Box {args.box} ({args.only}): {len(idxs)} shapes, total_L={L[idxs].sum():.1f}pt")
    by_lay = defaultdict(list)
    for i in idxs.tolist():
        nm = ln[li[i]] if 0 <= li[i] < len(ln) else "?"
        by_lay[(nm, int(y[i]), int(tc[i]))].append(i)
    for (nm, cls_, tc_), sids in sorted(by_lay.items(), key=lambda kv: -L[kv[1]].sum())[:25]:
        print(f"  y={cls_} tc={tc_} | {nm:42s} | n={len(sids):4d} L={L[sids].sum():7.1f}pt | sample_ids={sids[:10]}")


def cmd_render_diff(args) -> None:
    dec = load_decision(args.stem)
    if not dec:
        raise FileNotFoundError(f"No decision file found for {args.stem}")
    base_ver = dec.get("base_dataset") or args.base
    base_stem = dec.get("base_stem") or args.stem
    # Load original v7 (or base) for BEFORE
    d_bef, ver_bef = load_npz(args.stem, base="v7")
    y_bef = d_bef["label"].astype(np.int64)
    oi_bef = d_bef["oinst"].astype(np.int64) if "oinst" in d_bef else np.full(len(y_bef), -1, dtype=np.int64)
    # Load target base + apply decision for AFTER
    d_aft, ver_aft = load_npz(base_stem, base=base_ver)
    y_aft, oi_aft = apply_decision_arrays(d_aft, dec)

    pw, ph = page_size_of(d_aft)
    box = tuple(args.box) if args.box else (0.0, 0.0, pw, ph)
    im_bef = draw_overlay(d_bef, y_bef, oi_bef, args.stem, box, max_px=args.max_px, mode=args.mode,
                          title=f"BEFORE ({ver_bef} {args.stem}) | y1={int((y_bef>0).sum())}sh {d_bef['length'][y_bef>0].sum():.0f}pt")
    im_aft = draw_overlay(d_aft, y_aft, oi_aft, base_stem, box, max_px=args.max_px, mode=args.mode,
                          title=f"AFTER ({ver_aft} {base_stem}, {dec.get('status')}) | y1={int((y_aft>0).sum())}sh {d_aft['length'][y_aft>0].sum():.0f}pt")
    if im_bef.shape != im_aft.shape:
        im_aft = cv2.resize(im_aft, (im_bef.shape[1], im_bef.shape[0]))
    sep = np.full((im_bef.shape[0], 8, 3), (40, 200, 255), dtype=np.uint8)
    comb = np.hstack([im_bef, sep, im_aft])
    out_p = Path(args.out) if args.out else (VIS_DIR / "diffs" / f"{args.stem}_{args.mode}_diff.jpg")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), comb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Wrote diff {out_p} ({comb.shape[1]}x{comb.shape[0]})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_i = sub.add_parser("info")
    p_i.add_argument("stem")
    p_i.add_argument("--base", choices=("v6", "v7"), default=None)
    p_i.add_argument("--apply", action="store_true")

    p_r = sub.add_parser("render")
    p_r.add_argument("stem")
    p_r.add_argument("--base", choices=("v6", "v7"), default=None)
    p_r.add_argument("--mode", choices=("label", "group"), default="label")
    p_r.add_argument("--box", type=float, nargs=4, default=None)
    p_r.add_argument("--max-px", type=int, default=2200)
    p_r.add_argument("--apply", action="store_true")
    p_r.add_argument("--out", default=None)

    p_l = sub.add_parser("list-box")
    p_l.add_argument("stem")
    p_l.add_argument("box", type=float, nargs=4)
    p_l.add_argument("--base", choices=("v6", "v7"), default=None)
    p_l.add_argument("--only", choices=("all", "fg", "bg"), default="all")
    p_l.add_argument("--apply", action="store_true")

    p_d = sub.add_parser("render-diff")
    p_d.add_argument("stem")
    p_d.add_argument("--base", choices=("v6", "v7"), default=None)
    p_d.add_argument("--mode", choices=("label", "group"), default="label")
    p_d.add_argument("--box", type=float, nargs=4, default=None)
    p_d.add_argument("--max-px", type=int, default=1400)
    p_d.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "info":
        cmd_info(args)
    elif args.cmd == "render":
        cmd_render(args)
    elif args.cmd == "list-box":
        cmd_list_box(args)
    elif args.cmd == "render-diff":
        cmd_render_diff(args)


if __name__ == "__main__":
    main()
