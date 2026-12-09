"""Blind out-of-distribution check for HVAC stroke models on PDFs that are in no train / val split (F279).

The model never reads PDF layers (``no_layers``); the layers are used here only as a *proxy ground truth* for scoring:
a JSON map ``{"<pdf stem>": {"duct": [regex, ...], "ignore": [regex, ...]}}`` (``--layer-map``) says which layers hold
ducts / fittings. Every other layer is background. Reported per page and model setting:

  - ``picked``      share of the page's ink length the model selects (threshold ``--thr``, default each checkpoint's own)
  - ``duct_R``      share of duct-layer length selected (proxy recall)
  - ``bg_FP``       background length selected, in pt and as a share of all selected length (proxy false positives)
  - top background layers by selected length (where the false positives come from)

Usage (Python 3.12 of this repo; PDF extraction runs in AI_Takeoff's venv like the app)::

    py -3.12 tools/eval_ood_hvac.py --model e155=F:/.../best_deploy.pt --model e163=F:/.../last_deploy.pt \
        --model e163_r0=F:/.../last_deploy.pt:ribbon=0 --out runs_ood/2026-12-01

``name=path[:ribbon=0|1]`` overrides the ribbon canonicalizer for that entry (default: the checkpoint's own setting).

``--stress`` rewrites each page before inference (label-free invariance probes, the same layer proxy scores them):

  - ``ribbon``: every straight stroke on a duct layer is redrawn as an AutoCAD triangulated wide-polyline ribbon
    (``type='fs'``, 0.6-1.2 pt). A representation-invariant model keeps ``duct_R``.
  - ``heavy``: every background stroke is drawn 2x heavier than the heaviest duct stroke. A model that does not rely on
    'thickest pen = duct' keeps ``bg_FP`` low.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXTRACTOR = os.environ.get("OPENSTROKE_EXTRACTOR_PYTHON", r"F:\Source_code\AI_Takeoff\BE\.venv\Scripts\python.exe")
DL = Path(r"F:\Downloads")
#: default blind set: HVAC PDFs never used for training / validation (AGENTS.md §0.15 cohort 3 + cohort 4 cases)
DEFAULT_PAGES = [
    (DL / "PDF da ghep (2).pdf", 1),
    (DL / "0875-MVAC-CT2-300.pdf", 1),
    (DL / "20. 9062_M-ACB1----304.1 (DUCTING LAYOUT PLAN – APT BASEMENT 1 ).pdf", 1),
    (DL / "2D.pdf", 1),
    (DL / "MB TH4.pdf", 1),
    (DL / "M-MH-2000~2005 - ACMV LAYOUT PLAN_LEVEL 1-LEVEL 5-2001.2.pdf", 1),
]


def stem_of(pdf: Path, page: int) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", pdf.stem).strip("_")[:48]
    return f"{s}_p{page:03d}"


def extract(pdf: Path, page: int, cache: Path) -> Path:
    out = cache / f"{stem_of(pdf, page)}.json"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run([EXTRACTOR, str(ROOT / "tools" / "extract_payload.py"), "page", str(pdf), str(page), str(out)],
                       check=True, capture_output=True)
    return out


def parse_model(spec: str) -> tuple[str, str, bool | None]:
    name, rest = spec.split("=", 1)
    ribbon = None
    m = re.search(r":ribbon=([01])$", rest)
    if m:
        ribbon = m.group(1) == "1"
        rest = rest[: m.start()]
    return name, rest, ribbon


def stress_payload(payload: dict, mode: str, duct_re, ign_re, seed: int = 0) -> dict:
    """F279 / F309 invariance probes (see module doc)."""
    from openstroke.data import dash_split_line, triangulated_ribbon

    rng = np.random.default_rng(seed)
    shapes = [dict(s) for s in payload["shapes"]]

    def kind(s):
        lay = str(s.get("layer") or "")
        if any(rx.search(lay) for rx in duct_re):
            return "duct"
        if any(rx.search(lay) for rx in ign_re):
            return "ignore"
        return "bg"

    if mode == "ribbon":
        for s in shapes:
            items = s.get("items") or []
            if kind(s) != "duct" or s.get("type") != "s" or not items or any(it[0] != "l" for it in items):
                continue
            if any(np.hypot(items[k][1][0] - items[k - 1][2][0], items[k][1][1] - items[k - 1][2][1]) > 0.05
                   for k in range(1, len(items))):
                continue   # not one continuous polyline
            v = [items[0][1]] + [it[2] for it in items]
            segs = triangulated_ribbon(np.asarray(v, np.float64), 0.5 * float(rng.uniform(0.6, 1.2)))
            col = list(s.get("color") or [0, 0, 0])
            s.update(type="fs", width=0.0, fill=col, color=col, items=[["l", [a[0], a[1]], [a[2], a[3]]] for a in segs])
    elif mode in ("dash", "micro_dash"):
        # F309: explode straight duct walls into CAD dashes (4.0/2.0 pt) or micro-dashes (0.36/0.18 pt like NOXH1)
        # while keeping curved elbows/arcs solid — directly probes mixed dashed-duct + solid-elbow generalization.
        d_len, g_len = (0.36, 0.18) if mode == "micro_dash" else (4.0, 2.0)
        new_shapes = []
        seq_next = max((int(s.get("seqno") or 0) for s in shapes), default=0) + 1
        for s in shapes:
            items = s.get("items") or []
            if kind(s) != "duct" or s.get("type") != "s" or len(items) != 1 or items[0][0] != "l":
                new_shapes.append(s)
                continue
            a = np.asarray(items[0][1], dtype=np.float64)
            b = np.asarray(items[0][2], dtype=np.float64)
            L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            if L < max(10.0, 3.0 * (d_len + g_len)):
                new_shapes.append(s)
                continue
            segs = dash_split_line(a, b, d_len, g_len, phase=float(rng.uniform(0.0, d_len + g_len)), max_dashes=160)
            if len(segs) < 2:
                new_shapes.append(s)
                continue
            for seg in segs:
                child = dict(s)
                child["items"] = [["l", [float(seg[0]), float(seg[1])], [float(seg[2]), float(seg[3])]]]
                child["dashes"] = "[] 0"
                child["closePath"] = False
                child["seqno"] = seq_next
                seq_next += 1
                new_shapes.append(child)
        shapes = new_shapes
    elif mode == "heavy":
        dw = [float(s.get("width") or 0) for s in shapes if kind(s) == "duct" and s.get("type") in ("s", "fs")]
        heavy = 2.0 * max(max(dw) if dw else 0.5, 0.25)
        for s in shapes:
            if kind(s) == "bg" and s.get("type") == "s":
                s["width"] = heavy
    return {**payload, "shapes": shapes}


def layer_rules(layer_map: dict, stem: str):
    for key, rules in layer_map.items():
        if key.lower() in stem.lower():
            return [re.compile(r, re.I) for r in rules.get("duct", [])], [re.compile(r, re.I) for r in rules.get("ignore", [])]
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=path[.pt][:ribbon=0|1] (repeat)")
    ap.add_argument("--pdf", action="append", default=None, help="path.pdf[:page] (repeat; default = built-in blind set)")
    ap.add_argument("--thr", default="ckpt", help="selection threshold: 'ckpt' = each checkpoint's own val-selected threshold "
                    "(F286: a fixed 0.65 over-counts the false positives of a confident model such as E166, threshold 0.95), or a number")
    ap.add_argument("--layer-map", type=Path, default=ROOT / "tools" / "ood_hvac_layers.json")
    ap.add_argument("--cache", type=Path, default=ROOT / "datasets" / "ood_hvac_payloads")
    ap.add_argument("--out", type=Path, default=ROOT / "runs_ood" / time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--stress", choices=("none", "ribbon", "heavy", "dash", "micro_dash"), default="none")
    a = ap.parse_args()

    from openstroke.geometry import canonicalize_shapes
    from openstroke.infer import Predictor
    from openstroke.sources import load_payload

    pages = DEFAULT_PAGES if not a.pdf else [
        (Path(p.rsplit(":", 1)[0]), int(p.rsplit(":", 1)[1])) if re.search(r":\d+$", p) else (Path(p), 1) for p in a.pdf]
    layer_map = json.loads(a.layer_map.read_text(encoding="utf-8")) if a.layer_map.exists() else {}
    a.out.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for pdf, pg in pages:
        if not pdf.exists():
            print(f"skip (missing) {pdf}", flush=True)
            continue
        payloads[stem_of(pdf, pg)] = extract(pdf, pg, a.cache)

    rows = []
    for spec in a.model:
        name, path, ribbon = parse_model(spec)
        pred = Predictor(path, threads=a.threads, workers=1)
        if ribbon is not None:
            pred.ribbon_canon = ribbon
        thr = float(pred.threshold) if str(a.thr) == "ckpt" else float(a.thr)
        print(f"{name}: threshold {thr:.2f} ({'checkpoint' if str(a.thr) == 'ckpt' else 'fixed'})", flush=True)
        for stem, pfile in payloads.items():
            payload = load_payload(pfile)
            duct_re, ign_re = layer_rules(layer_map, stem)
            if a.stress != "none":
                if duct_re is None:
                    continue
                payload = stress_payload(payload, a.stress, duct_re, ign_re)
            t = time.time()
            out = pred.predict_payload(payload, mode=pred.default_mode, tta=1)
            p = np.asarray(out["prob"], np.float32)
            L = np.asarray(out["info"]["length"], np.float64)
            shapes = canonicalize_shapes(payload["shapes"])
            layers = np.array([str(s.get("layer") or "") for s in shapes])
            np.savez_compressed(a.out / f"{stem}__{name}{'' if a.stress == 'none' else '__' + a.stress}.npz", prob=p, length=L)
            sel = p >= thr
            r = {"page": stem, "model": name, "thr": thr, "ribbon": pred.ribbon_canon, "stress": a.stress, "sec": round(time.time() - t, 1),
                 "picked": float(L[sel].sum() / max(L.sum(), 1e-9)), "picked_pt": float(L[sel].sum())}
            if duct_re is not None:
                uniq, inv = np.unique(layers, return_inverse=True)
                is_duct = np.array([any(rx.search(u) for rx in duct_re) for u in uniq])[inv]
                is_ign = np.array([any(rx.search(u) for rx in ign_re) for u in uniq])[inv]
                bg = ~is_duct & ~is_ign
                r["duct_R"] = float(L[sel & is_duct].sum() / max(L[is_duct].sum(), 1e-9))
                r["bg_FP_pt"] = float(L[sel & bg].sum())
                r["bg_FP_share"] = float(L[sel & bg].sum() / max(L[sel & ~is_ign].sum(), 1e-9))
                cand = sel & bg
            else:
                cand = sel
            if cand.any():
                uniq, inv = np.unique(layers[cand], return_inverse=True)
                tot = np.bincount(inv, weights=L[cand])
                o = np.argsort(-tot)[: a.top]
                r["top_layers"] = [(str(uniq[i]), round(float(tot[i]))) for i in o]
            rows.append(r)
            extra = (f" duct_R={r['duct_R']:.3f} bg_FP={r['bg_FP_pt']:,.0f}pt ({r['bg_FP_share']:.1%})" if "duct_R" in r else "")
            print(f"{name:10s} ribbon={int(pred.ribbon_canon)} {stem:42s} picked={r['picked']:6.1%}{extra}  [{r['sec']}s]", flush=True)
            for ln, v in r.get("top_layers", [])[:3]:
                print(f"{'':14s}{v:>10,} pt  {ln[:80]}", flush=True)
    rep_f = a.out / f"report_{'_'.join(parse_model(m)[0] for m in a.model)}_{a.stress}.json"
    (rep_f).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nreport -> {rep_f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
