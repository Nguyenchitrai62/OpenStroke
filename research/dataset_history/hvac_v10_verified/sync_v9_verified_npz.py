import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(r"F:\Source_code\OpenStroke")
sys.path.insert(0, str(ROOT))
from openstroke.objects import HVAC_CLASSES, HVAC_TO_OBJ8, MIENG_GIO_CLS, class_of as hvac_class_of

P_V9 = ROOT / "datasets" / "e13_v9_verified"
P_SP = ROOT / "datasets" / "score_pack_v10_verified"
ZIP_OUT = ROOT / "datasets" / "openstroke_hvac_v9_verified_data.zip"

def get_cur_wall(gt_path: Path) -> list[dict]:
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    objs = raw.get("objects", raw) if isinstance(raw, dict) else raw
    return [
        o for o in objs
        if 1 <= hvac_class_of(str(o.get("shape_name") or "")) < MIENG_GIO_CLS
        and len(o.get("vertices") or []) >= 3
    ]

def sync_dir(npz_dir: Path, gt_dir: Path, label: str) -> tuple[int, int, int, Counter]:
    pages_changed = 0
    objs_changed = 0
    strokes_changed = 0
    pairs = Counter()
    obj8_changed = 0
    pc_changed = 0

    npzs = sorted(p for p in npz_dir.glob("*.npz") if not p.name.startswith("faces_"))
    for npzf in npzs:
        gtf = gt_dir / f"{npzf.stem}.json"
        if not gtf.exists():
            continue
        cur_wall = get_cur_wall(gtf)
        with np.load(npzf, allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}
        ocls = arrays["ocls"].astype(np.int8).copy()
        oinst = arrays["oinst"].astype(np.int32)
        new_ocls = ocls.copy()
        p_obj_chg = 0
        for ci, o in enumerate(cur_wall):
            want = int(hvac_class_of(str(o.get("shape_name") or "")))
            m = oinst == ci
            if not m.any():
                continue
            cur_vals = ocls[m]
            if not np.all(cur_vals == want):
                old_maj = int(np.bincount(np.maximum(cur_vals, 0).astype(np.int64)).argmax())
                pairs[(old_maj, want)] += 1
                if int(HVAC_TO_OBJ8[old_maj]) != int(HVAC_TO_OBJ8[want]):
                    obj8_changed += 1
                new_ocls[m] = want
                p_obj_chg += 1

        # Also check pc_cls/pc_inst if present & aligned with cur_wall length
        pc_chg_here = 0
        if "pc_cls" in arrays and "pc_inst" in arrays:
            pc_cls = arrays["pc_cls"].copy()
            pc_inst = arrays["pc_inst"].astype(np.int64)
            valid_p = (pc_inst >= 0) & (pc_inst < len(cur_wall))
            if valid_p.any():
                # Only update pieces whose shape belongs to the same oinst & whose pc_cls matched old ocls
                new_pc = pc_cls.copy()
                for ci, o in enumerate(cur_wall):
                    want = int(hvac_class_of(str(o.get("shape_name") or "")))
                    mp = pc_inst == ci
                    if mp.any() and not np.all(pc_cls[mp] == want):
                        # verify piece shape oinst agrees with ci
                        if "pc_shape" in arrays:
                            sh = arrays["pc_shape"][mp].astype(np.int64)
                            if np.all(oinst[sh] == ci):
                                new_pc[mp] = want
                                pc_chg_here += int((pc_cls[mp] != want).sum())
                if pc_chg_here:
                    arrays["pc_cls"] = new_pc
                    pc_changed += pc_chg_here

        n_str_chg = int((new_ocls != ocls).sum())
        if n_str_chg > 0 or pc_chg_here > 0:
            arrays["ocls"] = new_ocls
            tmp = npzf.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(npzf)
            pages_changed += 1
            objs_changed += p_obj_chg
            strokes_changed += n_str_chg

    print(f"[{label}] Updated {pages_changed}/{len(npzs)} pages | {objs_changed} objects ({obj8_changed} changed OBJ8!) | {strokes_changed} strokes | {pc_changed} pieces")
    for (o, n), cnt in pairs.most_common(12):
        print(f"    {o} ({HVAC_CLASSES[o]}) -> {n} ({HVAC_CLASSES[n]}): {cnt} objs")
    return pages_changed, objs_changed, strokes_changed, pairs

def verify_dir(npz_dir: Path, gt_dir: Path, label: str) -> int:
    mm_objs, mm_pages = 0, 0
    npzs = sorted(p for p in npz_dir.glob("*.npz") if not p.name.startswith("faces_"))
    for npzf in npzs:
        cur_wall = get_cur_wall(gt_dir / f"{npzf.stem}.json")
        with np.load(npzf, allow_pickle=True) as z:
            ocls = z["ocls"].astype(np.int64)
            oinst = z["oinst"].astype(np.int64)
        pm = 0
        for ci, o in enumerate(cur_wall):
            want = int(hvac_class_of(str(o.get("shape_name") or "")))
            m = oinst == ci
            if m.any() and not np.all(ocls[m] == want):
                pm += 1
        if pm:
            mm_pages += 1
            mm_objs += pm
    print(f"[VERIFY {label}] Checked {len(npzs)} pages -> mismatches: {mm_objs} objects across {mm_pages} pages")
    return mm_objs

t0 = time.perf_counter()
sync_dir(P_V9, P_V9 / "gt", "e13_v9_verified")
sync_dir(P_SP / "npz", P_SP / "gt", "score_pack_v10_verified/npz")

m1 = verify_dir(P_V9, P_V9 / "gt", "e13_v9_verified")
m2 = verify_dir(P_SP / "npz", P_SP / "gt", "score_pack_v10_verified/npz")
assert m1 == 0 and m2 == 0, f"Remaining mismatches: {m1}, {m2}"

# Rebuild ZIP cleanly with exact same layout as f2360f7b (406 files)
t_zip = time.perf_counter()
tmp_zip = ZIP_OUT.with_suffix(".tmp.zip")
meta_files = ["folds.json", "folds_gt20.json", "manifest.json", "v10_verified_changelog.json"]
npz_files = sorted(p for p in P_V9.glob("*.npz") if not p.name.startswith("faces_"))
gt_files = sorted((P_V9 / "gt").glob("*.json"))

with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    for mf in meta_files:
        p = P_V9 / mf
        assert p.exists(), f"Missing metadata file {p}"
        zf.write(p, arcname=f"e13_v9_verified/{mf}")
    for p in npz_files:
        zf.write(p, arcname=f"e13_v9_verified/{p.name}")
    for p in gt_files:
        zf.write(p, arcname=f"e13_v9_verified/gt/{p.name}")

with zipfile.ZipFile(tmp_zip, "r") as zf:
    bad = zf.testzip()
    assert bad is None, f"Corrupt zip entry: {bad}"
    n_entries = len(zf.namelist())

tmp_zip.replace(ZIP_OUT)
print(f"\n[ZIP REBUILT OK] {ZIP_OUT}")
print(f"  entries={n_entries} | size={ZIP_OUT.stat().st_size / 1e6:.2f} MB | testzip=None | zip_time={time.perf_counter()-t_zip:.1f}s | total={time.perf_counter()-t0:.1f}s")
