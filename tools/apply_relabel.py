"""Training dataset from the stroke-level relabels (user 2026-11-23: the training data is true / false per vector stroke, not boxes).

Copies e12 to <out> (hard links where nothing changes) and, for every page folder in <relabel dir> holding relabel_strokes.npz
(tools/relabel_kit.py save), replaces the page's per-shape targets with the relabel ones:
  label  1 = the shape belongs to an air duct object, 0 = not      (the stroke model's target)
  oinst  object index of the shape (-1 none), ocls its class (openstroke.objects.HVAC_CLASSES), octr the object's centre (NaN none)
The piece arrays (pc_*) of a relabelled page are dropped: they were cut from the old labels (the loader skips pieces when absent).
Pages listed in --drop (one stem per line, '#' comments) get status "dropped" in the manifest, so no split reads them.
The manifest records which pages were relabelled / dropped; folds are unchanged (same PDFs on the same side).

    py -3.12 tools/apply_relabel.py <e12 dir> <relabel dir> <out dir> [--drop drop.txt] [--zip out.zip]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np


def object_centres(bbox: np.ndarray, oinst: np.ndarray) -> np.ndarray:
    c = np.full((len(oinst), 2), np.nan, np.float32)
    for k in np.unique(oinst[oinst >= 0]):
        m = oinst == k
        b = bbox[m]
        c[m] = [(b[:, 0].min() + b[:, 2].max()) / 2, (b[:, 1].min() + b[:, 3].max()) / 2]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("relabel")
    ap.add_argument("out")
    ap.add_argument("--drop")
    ap.add_argument("--zip")
    a = ap.parse_args()
    src, rel, out = Path(a.src), Path(a.relabel), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    drop = set()
    if a.drop:
        drop = {ln.split("#")[0].strip() for ln in Path(a.drop).read_text(encoding="utf-8").splitlines()} - {""}
    done, dropped = [], []
    for r in man["records"]:
        if r.get("status") != "ok":
            continue
        st, f = r["stem"], r["npz"]
        dst = out / f
        if dst.exists():
            dst.unlink()
        if st in drop:
            r["status"] = "dropped"
            r["dropped_by"] = "review 2026-11-23 (sparse / noisy labels)"
            dropped.append(st)
            continue
        rs = rel / st / "relabel_strokes.npz"
        if not rs.exists():
            try:
                os.link(src / f, dst)
            except OSError:
                shutil.copy2(src / f, dst)
            continue
        with np.load(src / f) as z:
            d = {k: z[k] for k in z.files if not k.startswith("pc_")}
        with np.load(rs) as z:
            new = {k: z[k] for k in z.files}
        if len(new["label"]) != len(d["label"]):
            raise SystemExit(f"{st}: relabel has {len(new['label'])} shapes, page has {len(d['label'])}")
        old_pt = float(d["length"][d["label"] > 0].sum())
        d["label"] = new["label"].astype(d["label"].dtype)
        d["oinst"] = new["oinst"].astype(d["oinst"].dtype)
        d["ocls"] = new["ocls"].astype(d["ocls"].dtype)
        d["octr"] = object_centres(d["bbox"], d["oinst"]).astype(d["octr"].dtype)
        np.savez_compressed(dst, **d)
        new_pt = float(d["length"][d["label"] > 0].sum())
        r["relabel"] = {"source": str((rel / st).as_posix()), "objects": int(len(np.unique(d["oinst"][d["oinst"] >= 0]))),
                        "true_pt_before": round(old_pt), "true_pt_after": round(new_pt)}
        done.append(st)
        print(f"{st}: true length {old_pt:,.0f} -> {new_pt:,.0f} pt, {r['relabel']['objects']} objects", flush=True)
    man["relabel"] = {"tool": "tools/apply_relabel.py", "from": str(src), "relabelled": done, "dropped": sorted(dropped)}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for f in src.glob("folds*.json"):
        shutil.copy2(f, out / f.name)
    print(f"{len(done)} pages relabelled, {len(dropped)} dropped -> {out}")
    if a.zip:
        with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_STORED) as zf:
            for f in sorted(out.iterdir()):
                zf.write(f, f"{out.name}/{f.name}")
        print(f"{a.zip}: {Path(a.zip).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
