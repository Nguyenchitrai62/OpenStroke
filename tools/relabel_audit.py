"""Audit relabelled pages (Claude review, 2026-11-24) for two Gemini mistakes seen in review:
1. duct-named layers left out of duct_layers (their strokes are dropped by relabel_kit save);
2. compact axis-aligned boxes Gemini added as ducts (FCU bodies, grilles, diffusers: not labelled in the hand GT).

    py -3.12 tools/relabel_audit.py [<relabel dir>] [stem ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"(^|[-_ |$])(SAD|RAD|EAD|FAD|OAD|PAD|KED|KAD|SED|MAD|TED|SMOKE|DUCT|ACONSUPP|ACONRETN|MEVSEXHA|MEVSFRES|FITTING)([-_ $]|$)", re.I)
BAD = re.compile(r"TXT|TEXT|ANNO|DIM|TAG|LEAD|GRIL|INSUL|FLEX|Ong-mem|HATCH|SYM", re.I)


def boxes(st, z):
    seg, off = z["segments"], z["shape_offsets"].astype(np.int64)
    out = []
    for l in st["log"]:
        if l[0] != "add":
            continue
        ob = st["objects"].get(str(l[1]))
        if not ob or ob.get("removed") or ob["cls"] not in ("Duct", "Reducer"):
            continue
        sh = np.asarray(ob["shapes"], np.int64)
        b = z["bbox"][sh]
        w, h = b[:, 2].max() - b[:, 0].min(), b[:, 3].max() - b[:, 1].min()
        if not (max(w, h) < 40 and min(w, h) > 6 and max(w, h) / min(w, h) < 4):
            continue
        s = np.concatenate([seg[off[i]:off[i + 1]] for i in sh]).reshape(-1, 4)
        if np.all((np.abs(s[:, 2] - s[:, 0]) < 0.3) | (np.abs(s[:, 3] - s[:, 1]) < 0.3)):
            out.append(str(l[1]))
    return out


def main(rel=str(ROOT / "datasets/relabel_gemini"), *stems):
    rel = Path(rel)
    files = [rel / s / "relabel_state.json" for s in stems] if stems else sorted(rel.glob("vw_*/relabel_state.json"))
    for f in files:
        st = json.loads(f.read_text(encoding="utf-8"))
        dl = set(st.get("duct_layers") or [])
        if not dl or not (f.parent / "relabel_strokes.npz").exists():
            continue
        z = np.load(ROOT / "datasets/e12" / f"{st['stem']}.npz", allow_pickle=True)
        names, lid, L, old = list(z["layer_names"]), z["layer_id"], z["length"].astype(float), z["label"] > 0
        tot = np.bincount(lid, weights=L, minlength=len(names))
        lab = np.bincount(lid, weights=L * old, minlength=len(names))
        miss = [f"{i}={n} ({tot[i]:.0f} pt, viewer {lab[i]:.0f})" for i, n in enumerate(map(str, names))
                if i not in dl and PAT.search(n) and not BAD.search(n) and tot[i] > 300]
        bx = boxes(st, z)
        if miss or bx:
            print(st["stem"], "| layers", sorted(dl), "| missing:", "; ".join(miss) or "-", "| added boxes:", len(bx), " ".join(bx))


if __name__ == "__main__":
    main(*sys.argv[1:])
