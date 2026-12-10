"""Build `datasets/fire_3cls_v7` (+ `datasets/openstroke_fire3_v7_data.zip`) from the frozen `datasets/fire_3cls_v6` (F317).

Why: the FIRE model misses every main pipe of the GRP-B7 basement test sheets (GRP-B7-FIRE [12] / [13]). Those mains are
drawn as stroked black 2.82 pt lines (dashed: ~35 pt on / ~32 pt off; or dense short dashes; or solid), while the 5 audited
train pages of the same project (34.-TCB-Q9-FIRE__GRP-B7-FIRE.pdf p29/49/54/65/68) only draw mains as filled black ribbons,
and the whole v6 set has ~0.1 % of main length in long-gap dash runs (none in Val).

What changes (v6 stays untouched; every rule is deterministic CAD geometry, no model prediction is read):
  1. +12 train pages of the same source PDF (sha256 ce21fed8...): p11, p14, p15, p16, p17 (long-dash main), p20 (dense
     short-dash main), p21-p26 (solid thick stroked main ring). p12 / p13 are the two `_test_FIRE` sheets (100 % endpoint
     identical) and are NOT added; every added page shares <= 3 % endpoints with them and 0 with any Val page.
     Label rule `TCB-Q9 v7` (same conventions as the audited `TCB-Q9 v2` pages, hydrant policy A_strict_v3):
       main   (1) black stroked width 2.5-3.0 pt (the drawing's main pen; fire layer is black, architecture is grey);
       branch (2) black stroked 0.84 pt straight open polylines (no curve / rect / quad items), length >= 15 pt, in a
                  touch-connected component (1.2 pt; 2.5 pt to the 2.82 pt main; collinear main dash gaps <= 40 pt bridged
                  for connectivity only) that reaches a main, OR a run >= 100 pt carrying >= 3 sprinkler-head circles;
       other  (0) everything else (sprinkler heads, sidewall symbols, short drops < 15 pt, legend / table frames, text).
     Every page was checked visually (contact sheets in the session); remaining ambiguity: 0.84 pt runs around ramps /
     stair shafts and the run to the pump room are kept as branch (black 0.84 pt is the sprinkler pipe pen on this sheet).
     Agreement of the branch rule with the audited labels of the 5 existing pages (their main as seed): P 0.707 / R 0.912;
     the P gap is the audited pages labelling sprinkler drops / some room runs `other`, and p65 / p68 missing a main (2.).
  2. Missing main on 2 audited train pages: p65 and p68 draw the mirrored right-wing main as a filled black ribbon with the
     exact length of the labelled left-wing main (8916 pt / 7223 pt) but left it `other`. Rule: a filled black ribbon whose
     length is within 0.5 % of a labelled main ribbon on the same page becomes main (1 shape per page).
  3. Fields: new pages are written by `openstroke.infer.payload_npz(canonicalize=False)` (verified field-identical to the
     v6 npz of p49), `ocls = 0`, `oinst = -1`, `octr = nan`, `fcls = (label > 0)` (the LAN-page convention of v6).
  4. folds.json: the 12 pages join the existing tcb_q9 group (fold -1); Val (fold 0) is byte-identical to v6.

Usage (Python 3.12 + the AI_Takeoff venv for PDF extraction):
    py -3.12 research/dataset_history/fire_3cls_v7/build_fire3_v7.py [--src datasets/fire_3cls_v6] [--dst datasets/fire_3cls_v7]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SRC_PDF = Path(r"F:\Source_code\_TONG_HOP_BAN_VE_TRAINING\FIRE\02_OBJECT\34.-TCB-Q9-FIRE__GRP-B7-FIRE.pdf")
SHA = "ce21fed89b5644338aa82d219bd497ccc7a7f3412c5ed38fd999c7f39dee0ea1"
EXTRACTOR_PY = Path(r"F:\Source_code\AI_Takeoff\BE\.venv\Scripts\python.exe")
NEW_PAGES = (11, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26)
TEST_PAGES = (12, 13)                 # GRP-B7-FIRE [12] / [13] in _test_FIRE: never in train
MIRROR_FIX = ("lan_tcb_q9_ce21fed8_p065", "lan_tcb_q9_ce21fed8_p068")
RULE = ("TCB-Q9 v7: black stroked 2.5-3.0 pt (dashed / dense-dash / solid) -> 1 main; black 0.84 pt straight open "
        "polylines >= 15 pt connected to main (or >= 100 pt runs with >= 3 sprinkler heads) -> 2 branch")
STYLE = {1: "long_dash_main", 14: "long_dash_main", 15: "long_dash_main", 16: "long_dash_main", 17: "long_dash_main",
         20: "short_dash_main", 21: "solid_stroked_main", 22: "solid_stroked_main", 23: "solid_stroked_main",
         24: "solid_stroked_main", 25: "solid_stroked_main", 26: "solid_stroked_main"}
STYLE[11] = "long_dash_main"

# ----------------------------------------------------------------------------------------------- label rule (TCB-Q9 v7)
TOL, MIN_L, GAP_MAIN, TOL_MAIN, SPK_RUN, SPK_MIN = 1.2, 15.0, 40.0, 2.5, 100.0, 3


def _seg_points(seg: np.ndarray, step: float = 1.0):
    d = seg[:, 2:4] - seg[:, :2]
    L = np.hypot(d[:, 0], d[:, 1])
    k = np.maximum(1, np.ceil(L / step)).astype(int)
    idx = np.repeat(np.arange(len(seg)), k + 1)
    t = np.concatenate([np.linspace(0, 1, kk + 1) for kk in k])
    return seg[idx, :2] + d[idx] * t[:, None], idx


def label_page(q) -> np.ndarray:
    n = len(q["length"])
    L = q["length"].astype(float)
    w = np.nan_to_num(q["width"], nan=-1)
    rgb = np.nan_to_num(q["stroke_rgb"], nan=1)
    tc, op, cl = q["type_code"], q["op_counts"], q["close_path"]
    seg = q["segments"].astype(float)
    off = q["shape_offsets"]
    own = np.repeat(np.arange(n), np.diff(off))
    black = rgb.max(1) < 0.1
    main = black & (w >= 2.5) & (w <= 3.0) & (tc == 0)
    cand = (black & (np.abs(w - 0.84) < 0.02) & (tc == 0) & (op[:, 1] == 0) & (op[:, 2] == 0) & (op[:, 3] == 0)
            & (cl == 0) & (L >= MIN_L))
    node = main | cand
    sm = node[own]
    P, pi = _seg_points(seg[sm])
    ps = own[sm][pi]
    mi = np.flatnonzero(main[own])
    ms, mo = seg[mi], own[mi]
    if len(ms) > 1:     # connectivity-only bridges across collinear dashed-main gaps
        E = np.vstack([ms[:, :2], ms[:, 2:4]])
        eo = np.r_[mo, mo]
        dv = ms[:, 2:4] - ms[:, :2]
        u = dv / (np.hypot(dv[:, 0], dv[:, 1]) + 1e-9)[:, None]
        uu = np.r_[u, u]
        pr = cKDTree(E).query_pairs(GAP_MAIN, output_type="ndarray")
        if len(pr):
            i, j = pr[:, 0], pr[:, 1]
            v = E[j] - E[i]
            perp = np.abs(v[:, 0] * uu[i, 1] - v[:, 1] * uu[i, 0])
            col = (np.abs((uu[i] * uu[j]).sum(1)) > 0.996) & (perp < 1.0) & (eo[i] != eo[j])
            br = np.c_[E[i[col]], E[j[col]]]
            if len(br):
                Pb, pb = _seg_points(br)
                P = np.vstack([P, Pb])
                ps = np.r_[ps, eo[i[col]][pb]]
    par = np.arange(n)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    pairs = cKDTree(P).query_pairs(TOL, output_type="ndarray")
    mainpt = main[ps]
    if mainpt.any() and (~mainpt).any():   # the main pen is 2.82 pt wide: branch ends stop 1.4-2.5 pt off its centre line
        ia, ib = np.flatnonzero(mainpt), np.flatnonzero(~mainpt)
        nb = cKDTree(P[ia]).query_ball_point(P[ib], TOL_MAIN)
        extra = np.array([(ib[k], ia[js[0]]) for k, js in enumerate(nb) if js], dtype=np.int64).reshape(-1, 2)
        pairs = np.vstack([pairs, extra])
    a, b = ps[pairs[:, 0]], ps[pairs[:, 1]]
    m = a != b
    for x, y in zip(a[m], b[m]):
        rx, ry = find(x), find(y)
        if rx != ry:
            par[rx] = ry
    roots = np.array([find(i) for i in range(n)])
    main_roots = set(roots[main].tolist())
    spk = black & (np.abs(w - 0.84) < 0.02) & (op[:, 1] > 0) & (L < 40)
    comp_len = np.bincount(roots[cand], L[cand], minlength=n)
    nspk = np.zeros(n)
    si = np.flatnonzero(spk)
    if len(si) and cand.any():
        cpos = np.flatnonzero(cand[ps])
        ctr = 0.5 * (q["bbox"][si, :2] + q["bbox"][si, 2:4])
        d, k = cKDTree(P[cpos]).query(ctr, distance_upper_bound=1.5)
        ok = np.isfinite(d)
        np.add.at(nspk, roots[ps[cpos[k[ok]]]], 1)
    spk_roots = set(np.flatnonzero((comp_len >= SPK_RUN) & (nspk >= SPK_MIN)).tolist())
    br = cand & np.isin(roots, list(main_roots | spk_roots)) & ~main
    lab = np.zeros(n, np.uint8)
    lab[br] = 2
    lab[main] = 1
    return lab


# ------------------------------------------------------------------------------------------------------------ helpers
def _endpoints(seg: np.ndarray) -> set:
    return set(map(tuple, np.round(np.vstack([seg[:, :2], seg[:, 2:4]]), 1).tolist()))


def _overlap(a: set, b: set) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def mirror_main_fix(z: dict) -> tuple[np.ndarray, list[int]]:
    y = z["label"].copy()
    fb = (z["type_code"] >= 1) & (np.nan_to_num(z["fill_rgb"], nan=1).max(1) < 0.1)
    L = z["length"].astype(float)
    mains = L[fb & (y == 1)]
    fixed = []
    for i in np.flatnonzero(fb & (y == 0) & (L >= 100)):
        if len(mains) and np.min(np.abs(mains - L[i]) / mains) <= 0.005:
            y[i] = 1
            fixed.append(int(i))
    return y, fixed


def extract_page(page: int, out: Path) -> None:
    subprocess.run([str(EXTRACTOR_PY), str(ROOT / "tools" / "extract_payload.py"), "page", str(SRC_PDF), str(page), str(out)],
                   check=True, capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "datasets/fire_3cls_v6")
    ap.add_argument("--dst", type=Path, default=ROOT / "datasets/fire_3cls_v7")
    ap.add_argument("--zip", type=Path, default=ROOT / "datasets/openstroke_fire3_v7_data.zip")
    args = ap.parse_args()
    from openstroke.infer import payload_npz
    from openstroke.sources import load_payload

    t0 = time.time()
    assert hashlib.sha256(SRC_PDF.read_bytes()).hexdigest() == SHA, "source PDF changed"
    if args.dst.exists():
        shutil.rmtree(args.dst)
    shutil.copytree(args.src, args.dst)
    man = json.loads((args.src / "manifest.json").read_text(encoding="utf-8"))
    folds = json.loads((args.src / "folds.json").read_text(encoding="utf-8"))
    log: dict = {"base": args.src.name, "rule": RULE, "mirror_fix": {}, "new_pages": {}}

    # 2. missing mirrored main on p65 / p68
    for st in MIRROR_FIX:
        p = args.dst / f"{st}.npz"
        z = dict(np.load(p, allow_pickle=True))
        y, fixed = mirror_main_fix(z)
        assert len(fixed) == 1, (st, fixed)
        z["label"] = y
        z["fcls"] = (y > 0).astype(np.int8)
        np.savez_compressed(p, **z)
        rec = next(r for r in man["records"] if r["stem"] == st)
        rec["len_main"] = round(float(z["length"][y == 1].sum()), 1)
        rec.setdefault("v7_changes", []).append({"rule": "V7_2_mirror_main_ribbon", "shapes": fixed,
                                                  "length": round(float(z["length"][fixed].sum()), 1)})
        log["mirror_fix"][st] = {"shapes": fixed, "length_pt": round(float(z["length"][fixed].sum()), 1)}

    # 1. new pages
    val_eps = {}
    for r in man["records"]:
        if r.get("split") == "val":
            with np.load(args.src / r["npz"], allow_pickle=True) as q:
                val_eps[r["stem"]] = _endpoints(q["segments"])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        test_eps = {}
        for tp in TEST_PAGES:
            extract_page(tp, td / f"t{tp}.json.gz")
            payload_npz(load_payload(str(td / f"t{tp}.json.gz")), td / f"t{tp}.npz", "fire", f"t{tp}", compress=True, canonicalize=False)
            with np.load(td / f"t{tp}.npz") as q:
                test_eps[tp] = _endpoints(q["segments"])
        for pg in NEW_PAGES:
            st = f"lan_tcb_q9_ce21fed8_p{pg:03d}"
            extract_page(pg, td / f"{st}.json.gz")
            payload_npz(load_payload(str(td / f"{st}.json.gz")), td / f"{st}.npz", "fire", st, compress=True, canonicalize=False)
            z = dict(np.load(td / f"{st}.npz", allow_pickle=True))
            eps = _endpoints(z["segments"])
            ov_test = max(_overlap(eps, e) for e in test_eps.values())
            ov_val = max(_overlap(eps, e) for e in val_eps.values())
            assert ov_test < 0.10 and ov_val < 0.02, (st, ov_test, ov_val)
            y = label_page(z)
            n = len(y)
            meta = {"stem": st, "mode": "fire", "document_sha256": SHA, "page_number": pg, "source": "lan_fire_rule_v7",
                    "kind": "pos", "project": "tcb_q9", "filename": SRC_PDF.name, "split": "train",
                    "page_width": 2384.0, "page_height": 1684.0, "label_schema": "fire_3cls_v4",
                    "classes": ["other", "main", "branch"], "bucket": "dense_bsmt_podium_tower", "rule": RULE,
                    "main_style": STYLE[pg]}
            z.update(meta=np.array(json.dumps(meta, ensure_ascii=False)), label=y, ocls=np.zeros(n, np.int8),
                     oinst=np.full(n, -1, np.int32), octr=np.full((n, 2), np.nan, np.float32), fcls=(y > 0).astype(np.int8))
            for k in ("true_frac", "seg_inside", "qa_suspicious_other", "gt_class", "gt_coverage"):
                z.pop(k, None)
            np.savez_compressed(args.dst / f"{st}.npz", **z)
            L = z["length"].astype(float)
            stats = {"n_shapes": n, "main_length_pt": round(float(L[y == 1].sum()), 1),
                     "branch_length_pt": round(float(L[y == 2].sum()), 1), "other_length_pt": round(float(L[y == 0].sum()), 1),
                     "n_main": int((y == 1).sum()), "n_branch": int((y == 2).sum())}
            man["records"].append({"stem": st, "npz": f"{st}.npz", "mode": "fire", "status": "ok", "source": "lan_fire_rule_v7",
                                   "kind": "pos", "project": "tcb_q9", "bucket": "dense_bsmt_podium_tower", "pdf": SRC_PDF.name,
                                   "filename": SRC_PDF.name, "page": pg, "page_number": pg, "document_sha256": SHA,
                                   "split": "train", "n_shapes": n, "len_main": stats["main_length_pt"],
                                   "len_branch": stats["branch_length_pt"], "len_other": stats["other_length_pt"],
                                   "w_main": 2.82, "w_branch": 0.84, "val_fg_ov": round(ov_val, 4), "test_ov": round(ov_test, 4),
                                   "audit_notes": RULE, "main_style": STYLE[pg], "stats": stats, "v7_added": True})
            man["physical_pages"].append({"document_sha256": SHA, "filename": SRC_PDF.name, "mode": "fire", "page_number": pg,
                                          "gt_variants": [st]})
            log["new_pages"][st] = {**stats, "main_style": STYLE[pg], "test_overlap": round(ov_test, 4),
                                    "val_overlap": round(ov_val, 4)}

    grp = next(g for g in folds["groups"] if g.get("sha256") == SHA)
    grp["pages"] = sorted(set(grp["pages"]) | set(NEW_PAGES))
    assert grp["fold"] == -1
    folds["note"] += " | v7 (F317): +12 tcb_q9 train pages with stroked dashed / solid mains; p65/p68 mirrored main fixed."
    (args.dst / "folds.json").write_text(json.dumps(folds, ensure_ascii=False, indent=1), encoding="utf-8")
    man.update(dataset=args.dst.name, base_dataset=args.src.name, created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               n_pages=len(man["records"]), n_train=sum(r["split"] == "train" for r in man["records"]),
               n_train_pos=sum(r["split"] == "train" and r.get("kind") == "pos" for r in man["records"]),
               n_val=sum(r["split"] == "val" for r in man["records"]))
    man["sources"]["lan_fire_rule_v7"] = len(NEW_PAGES)
    man["v7_summary"] = {"new_train_pages": list(log["new_pages"]), "excluded_test_pages": list(TEST_PAGES),
                         "mirror_main_fix": log["mirror_fix"], "rule": RULE}
    (args.dst / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    # verify: label <-> fcls on every page, Val untouched, LAN fields
    bad = 0
    for r in man["records"]:
        with np.load(args.dst / r["npz"], allow_pickle=True) as q:
            bad += int(((q["label"] > 0).astype(np.int8) != q["fcls"]).sum())
            if r["split"] == "val":
                with np.load(args.src / r["npz"], allow_pickle=True) as q0:
                    assert all(np.array_equal(q[k], q0[k], equal_nan=q[k].dtype.kind == "f") for k in q0.files), r["stem"]
    assert bad == 0, bad
    log["verify"] = {"label_fcls_mismatch": bad, "val_identical": True, "n_pages": man["n_pages"], "n_train": man["n_train"]}
    if args.zip:
        if args.zip.exists():
            args.zip.unlink()
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(args.dst.iterdir()):
                zf.write(f, f"{args.dst.name}/{f.name}")
        with zipfile.ZipFile(args.zip) as zf:
            assert zf.testzip() is None
        log["zip"] = {"path": str(args.zip.relative_to(ROOT)), "bytes": args.zip.stat().st_size}
    (Path(__file__).parent / "changelog_v7.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(log["verify"]), log.get("zip"), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
