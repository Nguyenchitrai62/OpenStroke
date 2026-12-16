"""Step 3: Zero-leakage Val guard, strict low-noise quality filter, and cross-source dedup for `plumbing_v7`.

Reads:
  - Frozen `datasets/plumbing_v6` (39 Val pages + 195 Train pages)
  - Extracted Data Studio #38 `Line vector` pages (`datasets/viewer_plumbing38_20261215/extracted/`)

Pipeline (strictly deterministic, 0 GPU):
  1. Strict Val-39 anti-leakage guard (project text + Val layer prefixes + Val-only rare layers + ep_ov >= 0.20).
  2. Strict low-noise quality gate on ALL Val-safe web pages (8 workers, using finalized F346+ per-lineK
     `stroke_networks(..., same_cls_direct_touch=True)` BEFORE dedup so noisy copies never shadow clean twins
     or replace clean `plumbing_v6` Train pages):
       - `nonpipe_layer`: non-pipe layer contamination (>= 1.5% length or count, or >= 20 shapes; excludes CAD color
         tokens like `LIGHT_RED`/`LIGHT_BLUE` and `Repair` flat layers)
       - `shx_or_hatch`: inline SHX text letters / symbol curbs / ladder-hatched micro-ticks in isolated small groups
         (excludes clean curved pipe elbows with 0 singletons)
       - `tiny_sing`: remaining unmerged tiny singletons (<= 4.5 pt) after L=0 & round-dot ● fixes
       - `sparse_stub`: nearly-empty / balcony-stub-only pages (fg_L < 1000 pt, or fg_L < 2500 & mean_grp_L < 60 pt)
       - `high_frag`: severe fragmentation / symbol scatter (g_per_1k >= 12.0, or sing_frac >= 0.45 on >= 12 groups,
         or sing_per_1k >= 6.0)
       - `half_labeled_2d`: long straight (L >= 20 pt, nseg <= 2) same-layer same-pen unlabeled pipes within 60 pt
         of labeled 2D pipes (excludes separate 3D isometric panels, inline "PWG" text, valves, and floor drains)
  3. Internal deduplication among clean Val-safe web pages (`all_ov >= 0.85 & pos_ov >= 0.65`, preferring `completed`,
     lower `g_per_1k`, and higher `fg_L`).
  4. Cross-source deduplication against `plumbing_v6` Train (`all_ov >= 0.70 & pos_ov >= 0.65`), preserving every
     `plumbing_v6` Train page not covered by a clean web page (including all 25 audited clean negatives).

Usage:
    py -3.12 research/dataset_history/plumbing_v7/audit_dedup_v7.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

V6_DIR = ROOT / "datasets" / "plumbing_v6"
EXT_DIR = ROOT / "datasets" / "viewer_plumbing38_20261215" / "extracted"
OUT_PLAN = ROOT / "datasets" / "viewer_plumbing38_20261215" / "audit_plan_v7.json"
OUT_SUM = Path(__file__).parent / "audit_summary_v7.json"

_DFOLD = str.maketrans({"đ": "d", "Đ": "D"})


def fold_txt(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or "").translate(_DFOLD))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).casefold().strip()


# Explicit Val-project text & layer tokens derived strictly from plumbing_v6 Val-39 audit
VAL_TEXT_RULES: dict[str, list[str]] = {
    "chicland_dn": [r"\bchic[\s\-]*land\b"],
    "nobu_dn": [r"\bnobu\b", r"\bnbdn\b", r"1077[\s\-]*nobu"],
    "parkcity_hn": [r"\bpark[\s\-]*city\b", r"\bparkcity\b"],
    "sheraton_dn": [r"\bsheraton\b"],
    "shilla_dn": [r"\bshilla\b"],
    "tay_do": [r"\btay\s+do\b", r"\bhikn[\-\s]*ch\b"],
    "whitex_factory": [r"\bwhitex\b"],
}

VAL_LAYER_PREFIXES: dict[str, list[str]] = {
    "chicland_dn": ["186_bd_xref", "186_bd_06"],
    "nobu_dn": ["nbdn", "1077-nobu", "co - 1013", "00.rfr.logo"],
    "parkcity_hn": [
        "cpg-me-", "cpg-ps-", "logo_rsp", "rlp025", "rlp026", "rlp061",
        "rlp223", "rlp280", "rlp314", "rlp315", "rlp335", "rlp920",
    ],
    "sheraton_dn": ["xr-mockup", "xr-hy-mockup", "xr-boh", "xr-hotel", "z-ttbk-a1l-bd"],
    "shilla_dn": ["x-frame a1-vcc", "h-txt25-cw", "h-n-cwatr-cn lanh", "x-plan - hotel_"],
    "tay_do": ["cdc -text khung", "cdc--text", "cdc-lkt", "cdc- cot"],
    "whitex_factory": ["me_water sewew", "me-thoatnuocban", "pipe-w.supply"],
}

# Non-pipe layer detection (avoids CAD color words like LIGHT_RED / LIGHT_BLUE and flat Repair layers)
PIPE_OVERRIDE_PAT = re.compile(
    r"(pipe|ong|plumb|water|nuoc|drain|thoat|cap\s*nuoc|waste|soil|vent|sanivent|storm|sewer|"
    r"condens|chilled|cold|hot|\bcw\b|\bhw\b|\bhwr\b|\bdw\b|\bsw\b|\bwp\b|\bsp\b|\brw\b|\bvp\b|\bctn\b|"
    r"recovered_hwr|recovered_cw|recovered_hw|recovered_rp|recovered_sw|recovered_dw|repair|defpoints|^0$)",
    re.I,
)
HARD_NONPIPE_PAT = re.compile(
    r"(text|txt|ghi\s*chu|chu\s*thich|note|annot|\bdim\b|dim_|_dim|-dim|kich\s*thuoc|truc|grid|axis|khung|frame|border|title|"
    r"logo|hatch|thiet\s*bi|equip|fixture|\bfire\b|fire\s*fight|pccc|chua\s*chay|sprink|hvac|duct|thong\s*gio|"
    r"framing|struct|ket\s*cau|column|beam|furn|noi\s*that|stair|cau\s*thang|elec|lighting|chieu\s*sang|"
    r"symbol|ky\s*hieu|legend|callout|leader|viewport|vport|curb|tree)",
    re.I,
)
SOFT_NONPIPE_PAT = re.compile(r"(sanitary|lavabo|wc|wall|tuong|arch|kien\s*truc|door|cua|window|slab|site)", re.I)


def is_nonpipe_layer(lname: str) -> bool:
    f = fold_txt(lname)
    if not f or f == "0" or f.startswith("repair"):
        return False
    if HARD_NONPIPE_PAT.search(f):
        return True
    if PIPE_OVERRIDE_PAT.search(f):
        return False
    return bool(SOFT_NONPIPE_PAT.search(f))


def npz_fps(npz_path: Path, min_len: float = 20.0) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[str]]:
    with np.load(npz_path, allow_pickle=True) as z:
        seg = z["segments"].astype(np.float64)
        off = z["shape_offsets"].astype(np.int64)
        L = z["length"].astype(np.float64)
        lab = z["label"] > 0
        lnames = {fold_txt(str(x)) for x in z["layer_names"]} - {"", "0"}
    keep = np.flatnonzero((L >= min_len) & (np.diff(off) > 0))
    if len(keep):
        a = seg[off[keep], :2]
        b = seg[off[keep + 1] - 1, 2:4]
        all_fp = {tuple(p) for p in np.round(np.r_[a, b]).astype(np.int64).tolist()}
    else:
        all_fp = set()
    pkeep = np.flatnonzero(lab & (L >= 5.0) & (np.diff(off) > 0))
    if len(pkeep):
        pa = seg[off[pkeep], :2]
        pb = seg[off[pkeep + 1] - 1, 2:4]
        pos_fp = {tuple(p) for p in np.round(np.r_[pa, pb]).astype(np.int64).tolist()}
    else:
        pos_fp = set()
    return all_fp, pos_fp, lnames


def fp_overlap(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    m = min(len(a), len(b))
    if m < 10:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = sum(1 for x in a if x in b)
    return inter / m


def _score_web_page_quality(job: tuple[str, str, str, int]) -> dict:
    """Compute F346+ grouping stats and 6 objective label-noise signals for one extracted web page."""
    stem, status, pdf_file, page_num = job
    from scipy.spatial import cKDTree
    from openstroke.obj_groups import stroke_networks

    npz_p = EXT_DIR / f"{stem}.npz"
    with np.load(npz_p, allow_pickle=True) as z:
        lc = np.asarray(z["line_cls"], np.uint8)
        seg = np.asarray(z["segments"], np.float64)
        off = np.asarray(z["shape_offsets"], np.int64)
        L = np.asarray(z["length"], np.float64)
        lid = np.asarray(z["layer_id"], np.int64)
        lnames = [str(x) for x in z["layer_names"]]
        attrs = {k: z[k] for k in ("type_code", "stroke_rgb", "fill_rgb", "width")}

    n = len(lc)
    fg = lc > 0
    n_fg = int(fg.sum())
    fg_L = float(L[fg].sum()) if n_fg else 0.0
    nseg_sh = np.diff(off)
    own = np.repeat(np.arange(n, dtype=np.int64), nseg_sh)

    # Finalized F346+ grouping per lineK (with same_cls_direct_touch=True)
    inst = np.full(n, -1, np.int64)
    g_off = 0
    for cid in np.unique(lc[fg]).tolist():
        sub = stroke_networks(seg, own, (lc == cid).astype(np.int64), attrs=attrs, same_cls_direct_touch=True)
        m_sub = sub >= 0
        if m_sub.any():
            inst[m_sub] = sub[m_sub] + g_off
            g_off = int(inst[m_sub].max()) + 1

    n_grp = int(inst[fg].max()) + 1 if n_fg else 0
    g_cnt = np.bincount(inst[fg], minlength=n_grp) if n_grp else np.zeros(0, np.int64)
    g_len = np.bincount(inst[fg], weights=L[fg], minlength=n_grp) if n_grp else np.zeros(0, np.float64)
    n_sing = int((g_cnt == 1).sum())
    sing_frac = n_sing / max(n_grp, 1)
    g_per_1k = n_grp / max(fg_L / 1000.0, 1e-6)
    sing_per_1k = n_sing / max(fg_L / 1000.0, 1e-6)
    mean_grp_L = fg_L / max(n_grp, 1)

    fg_idx = np.flatnonzero(fg)

    # 1. Non-pipe layer contamination
    np_flags = np.array([is_nonpipe_layer(nm) for nm in lnames], dtype=bool)
    fg_np = np_flags[lid[fg_idx]] if len(lnames) else np.zeros(n_fg, dtype=bool)
    nonpipe_cnt = int(fg_np.sum())
    nonpipe_cnt_frac = nonpipe_cnt / max(n_fg, 1)
    nonpipe_L_frac = float(L[fg_idx[fg_np]].sum()) / max(fg_L, 1e-6) if nonpipe_cnt else 0.0
    np_hits: dict[str, int] = {}
    if nonpipe_cnt:
        ul, uc = np.unique(lid[fg_idx[fg_np]], return_counts=True)
        for u_i, c_i in zip(ul.tolist(), uc.tolist()):
            np_hits[lnames[u_i]] = int(c_i)

    # 2. Tiny singletons & small-group SHX / micro-symbol / ladder-hatch clusters
    fg_L_arr = L[fg_idx]
    fg_g = inst[fg_idx]
    in_small_grp = g_len[fg_g] < 15.0 if n_grp else np.zeros(n_fg, dtype=bool)
    tiny_sing = (g_cnt[fg_g] == 1) & (fg_L_arr <= 4.5) & (fg_L_arr > 1e-6) if n_grp else np.zeros(n_fg, dtype=bool)
    tiny_sing_cnt = int(tiny_sing.sum())
    tiny_sing_frac = tiny_sing_cnt / max(n_fg, 1)

    fg_sm = fg[own]
    sf = seg[fg_sm]
    of_loc = np.searchsorted(fg_idx, own[fg_sm])
    if len(sf):
        x0s = np.minimum(sf[:, 0], sf[:, 2])
        x1s = np.maximum(sf[:, 0], sf[:, 2])
        y0s = np.minimum(sf[:, 1], sf[:, 3])
        y1s = np.maximum(sf[:, 1], sf[:, 3])
        min_x = np.full(n_fg, np.inf); np.minimum.at(min_x, of_loc, x0s)
        max_x = np.full(n_fg, -np.inf); np.maximum.at(max_x, of_loc, x1s)
        min_y = np.full(n_fg, np.inf); np.minimum.at(min_y, of_loc, y0s)
        max_y = np.full(n_fg, -np.inf); np.maximum.at(max_y, of_loc, y1s)
        diag = np.hypot(max_x - min_x, max_y - min_y)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
    else:
        diag = np.zeros(n_fg); cx = np.zeros(n_fg); cy = np.zeros(n_fg)

    micro_m = in_small_grp & (diag > 0.05) & (diag <= 4.5) & (fg_L_arr <= 15.0)
    micro_idx = np.flatnonzero(micro_m)
    shx_sg_cnt = 0
    shx_sg_grps = 0
    if len(micro_idx) >= 5:
        pts_m = np.column_stack([cx[micro_idx], cy[micro_idx]])
        nbrs = cKDTree(pts_m).query_ball_point(pts_m, r=8.0)
        in_cl = [micro_idx[i] for i, nb in enumerate(nbrs) if len(nb) >= 5]
        shx_sg_cnt = len(in_cl)
        if in_cl:
            shx_sg_grps = int(len(np.unique(fg_g[in_cl])))

    # 3. Nearby same-pen missed 2D pipes (L >= 20 pt, nseg <= 2, within 60 pt of labeled 2D pipes)
    near_miss_L = 0.0
    near_miss_ratio = 0.0
    worst_miss_layer = ""
    if n_fg >= 15 and len(sf):
        fg_mids = 0.5 * (sf[:, :2] + sf[:, 2:4])
        if len(fg_mids) > 25000:
            fg_mids = fg_mids[:: len(fg_mids) // 25000 + 1]
        fg_tree = cKDTree(fg_mids)

        tc_all = np.asarray(attrs["type_code"], np.int64)
        srgb = np.nan_to_num(np.asarray(attrs["stroke_rgb"], np.float64), nan=-1.0)
        frgb = np.nan_to_num(np.asarray(attrs["fill_rgb"], np.float64), nan=-1.0)
        rgb_all = np.where((tc_all >= 1)[:, None], np.where(frgb >= 0, frgb, srgb), srgb)
        w_all = np.round(np.nan_to_num(np.asarray(attrs["width"], np.float64), nan=0.0) * 10.0).astype(np.int64)
        rq = np.round(rgb_all * 10.0).astype(np.int64)

        ul_fg = np.unique(lid[fg_idx])
        best_r = 0.0
        tot_lab_l = 0.0
        tot_miss_l = 0.0
        for u_l in ul_fg.tolist():
            nm = lnames[u_l] if u_l < len(lnames) else ""
            f_nm = fold_txt(nm)
            if not f_nm or f_nm == "0" or f_nm.startswith("repair") or is_nonpipe_layer(nm):
                continue
            m_l_fg = fg & (lid == u_l)
            l_fg_len = float(L[m_l_fg].sum())
            if int(m_l_fg.sum()) < 15 or l_fg_len < 200.0:
                continue
            idx_lfg = np.flatnonzero(m_l_fg)
            pen_len: dict[tuple, float] = {}
            for ii in idx_lfg.tolist():
                pk = (int(tc_all[ii]), int(rq[ii, 0]), int(rq[ii, 1]), int(rq[ii, 2]), int(w_all[ii]))
                pen_len[pk] = pen_len.get(pk, 0.0) + float(L[ii])
            dom_pens = {pk for pk, pl in pen_len.items() if pl >= max(50.0, 0.15 * l_fg_len)}
            if not dom_pens:
                continue
            cand_bg = np.flatnonzero((~fg) & (lid == u_l) & (L >= 20.0) & (nseg_sh >= 1) & (nseg_sh <= 2))
            if not len(cand_bg):
                tot_lab_l += l_fg_len
                continue
            match_bg = [
                ii
                for ii in cand_bg.tolist()
                if (int(tc_all[ii]), int(rq[ii, 0]), int(rq[ii, 1]), int(rq[ii, 2]), int(w_all[ii])) in dom_pens
            ]
            miss_l = 0.0
            if match_bg:
                m_arr = np.asarray(match_bg, np.int64)
                s0s = seg[off[m_arr]]
                bmids = 0.5 * (s0s[:, :2] + s0s[:, 2:4])
                dd_b, _ = fg_tree.query(bmids, k=1, distance_upper_bound=60.0)
                near = np.isfinite(dd_b)
                if near.any():
                    miss_l = float(L[m_arr[near]].sum())
            tot_lab_l += l_fg_len
            tot_miss_l += miss_l
            r_l = miss_l / max(l_fg_len + miss_l, 1e-6)
            if miss_l >= 300.0 and r_l > best_r:
                best_r = r_l
                worst_miss_layer = f"{nm}({miss_l:.0f}/{l_fg_len:.0f}pt)"
        near_miss_L = tot_miss_l
        near_miss_ratio = tot_miss_l / max(tot_lab_l + tot_miss_l, 1e-6) if tot_lab_l > 0 else 0.0

    # Evaluate the 6 calibrated low-noise quality rules
    reasons: list[str] = []
    if nonpipe_L_frac >= 0.015 or nonpipe_cnt_frac >= 0.015 or nonpipe_cnt >= 20:
        reasons.append(f"nonpipe_layer({nonpipe_cnt}sh,{nonpipe_L_frac:.1%})")
    if (shx_sg_grps >= 15 and (n_sing >= 15 or sing_frac >= 0.25)) or shx_sg_grps >= 40:
        reasons.append(f"shx_or_hatch({shx_sg_grps}g,{shx_sg_cnt}sh)")
    if tiny_sing_cnt >= 20 or (tiny_sing_cnt >= 10 and tiny_sing_frac >= 0.04):
        reasons.append(f"tiny_sing({tiny_sing_cnt}sh,{tiny_sing_frac:.1%})")
    if fg_L < 1000.0 or (n_fg < 15 and fg_L < 2000.0) or (fg_L < 2500.0 and mean_grp_L < 60.0):
        reasons.append(f"sparse_stub(fg={n_fg},L={fg_L:.0f},mGL={mean_grp_L:.0f})")
    if g_per_1k >= 12.0 or (n_grp >= 12 and sing_frac >= 0.45) or sing_per_1k >= 6.0:
        reasons.append(f"high_frag(g/1k={g_per_1k:.1f},s={n_sing}/{n_grp})")
    if near_miss_ratio >= 0.10 and near_miss_L >= 300.0:
        reasons.append(f"half_labeled_2d({near_miss_ratio:.0%},{near_miss_L:.0f}pt)")

    return {
        "stem": stem,
        "status": status,
        "file": pdf_file,
        "page": page_num,
        "n_fg": n_fg,
        "fg_L": round(fg_L, 1),
        "n_grp": n_grp,
        "n_sing": n_sing,
        "sing_frac": round(sing_frac, 4),
        "g_per_1k": round(g_per_1k, 2),
        "sing_per_1k": round(sing_per_1k, 2),
        "mean_grp_L": round(mean_grp_L, 1),
        "nonpipe_cnt": nonpipe_cnt,
        "nonpipe_L_frac": round(nonpipe_L_frac, 4),
        "np_hits": np_hits,
        "tiny_sing_cnt": tiny_sing_cnt,
        "shx_sg_grps": shx_sg_grps,
        "shx_sg_cnt": shx_sg_cnt,
        "near_miss_L": round(near_miss_L, 1),
        "near_miss_ratio": round(near_miss_ratio, 4),
        "worst_miss_layer": worst_miss_layer,
        "drop_reasons": reasons,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    man6 = json.loads((V6_DIR / "manifest.json").read_text(encoding="utf-8"))
    val6_recs = [r for r in man6["records"] if r.get("split") == "val"]
    trn6_recs = [r for r in man6["records"] if r.get("split") != "val"]
    print(f"[v6] Loaded {len(val6_recs)} Val + {len(trn6_recs)} Train records", flush=True)

    # Compute fingerprints and Val-only layer sets
    val_fps: dict[str, tuple[set, set, str]] = {}
    val_proj_layers: dict[str, set[str]] = defaultdict(set)
    trn_layers_all: set[str] = set()
    trn_fps: dict[str, tuple[set, set, dict]] = {}

    for r in trn6_recs:
        afp, pfp, lns = npz_fps(V6_DIR / r["npz"])
        trn_fps[r["stem"]] = (afp, pfp, r)
        trn_layers_all |= lns

    for r in val6_recs:
        afp, pfp, lns = npz_fps(V6_DIR / r["npz"])
        val_fps[r["stem"]] = (afp, pfp, r["project"])
        val_proj_layers[r["project"]] |= lns

    val_only_layers: dict[str, set[str]] = {
        proj: {ln for ln in lns if ln not in trn_layers_all and len(ln) >= 5}
        for proj, lns in val_proj_layers.items()
    }
    print(f"[v6] Built fingerprints in {time.time() - t0:.1f}s", flush=True)

    # Load all extracted Data Studio #38 pages
    idx_sum = json.loads((EXT_DIR / "index_summary.json").read_text(encoding="utf-8"))
    ds_pages = [p for p in idx_sum["pages"] if p.get("parity_ok")]
    print(f"[ds] Loaded {len(ds_pages)} parity-OK extracted pages (mismatches={len(idx_sum['parity_mismatches'])})", flush=True)

    ds_fps: dict[str, tuple[set, set, set[str]]] = {}
    for p in ds_pages:
        st = p["stem"]
        afp, pfp, lns = npz_fps(EXT_DIR / f"{st}.npz")
        ds_fps[st] = (afp, pfp, lns)
    print(f"[ds] Computed fingerprints for {len(ds_fps)} pages in {time.time() - t0:.1f}s", flush=True)

    # 1. STRICT VAL-39 ANTI-LEAKAGE CHECK
    val_leaks = []
    near_val = []
    ds_safe = []

    for p in ds_pages:
        st = p["stem"]
        afp, pfp, lns = ds_fps[st]
        txt_all = fold_txt((p.get("title_text") or "") + " " + (p.get("page_text_sample") or ""))
        reasons = []

        for proj, pats in VAL_TEXT_RULES.items():
            for pat in pats:
                if re.search(pat, txt_all):
                    reasons.append(f"text:{proj}:{pat}")
                    break

        for proj, prefs in VAL_LAYER_PREFIXES.items():
            hits = [pr for pr in prefs if any(pr in ln for ln in lns)]
            if hits:
                reasons.append(f"layer_prefix:{proj}:{hits[:3]}")

        best_vo = (0, "")
        for proj, vo in val_only_layers.items():
            ov_n = len(lns & vo)
            if ov_n > best_vo[0]:
                best_vo = (ov_n, proj)
        if best_vo[0] >= 4:
            reasons.append(f"val_only_layers:{best_vo[1]}:{best_vo[0]}")

        best_ep = (0.0, "", "")
        for vst, (vafp, vpfp, vproj) in val_fps.items():
            ov = fp_overlap(afp, vafp)
            if ov > best_ep[0]:
                best_ep = (ov, vst, vproj)
        if best_ep[0] >= 0.20:
            reasons.append(f"ep_ov:{best_ep[2]}:{best_ep[1]}:{best_ep[0]:.3f}")

        if reasons:
            val_leaks.append({
                "stem": st,
                "file": p["file"],
                "page": p["page"],
                "status": p["status"],
                "reasons": reasons,
                "max_val_ep_ov": round(best_ep[0], 4),
            })
        else:
            p["_max_val_ep_ov"] = round(best_ep[0], 4)
            ds_safe.append(p)
            if best_ep[0] >= 0.08 or best_vo[0] >= 2:
                near_val.append({
                    "stem": st,
                    "file": p["file"],
                    "page": p["page"],
                    "max_val_ep_ov": round(best_ep[0], 4),
                    "best_val_stem": best_ep[1],
                    "best_val_proj": best_ep[2],
                    "val_only_layers": best_vo,
                    "title_text": (p.get("title_text") or "")[:140],
                })

    print(
        f"[val-guard] Dropped {len(val_leaks)} Val-leak pages -> {len(ds_safe)} Val-safe web pages (near-miss={len(near_val)})",
        flush=True,
    )

    # 2. STRICT LOW-NOISE QUALITY GATE ON ALL VAL-SAFE WEB PAGES (BEFORE DEDUP!)
    t_q = time.time()
    q_jobs = [(p["stem"], p["status"], p["file"], int(p["page"])) for p in ds_safe]
    print(f"[quality] Scoring {len(q_jobs)} Val-safe web pages with F346+ grouping & 6 noise checks (workers={args.workers})...", flush=True)
    q_by_st: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_score_web_page_quality, q_jobs, chunksize=4), 1):
            q_by_st[res["stem"]] = res
            if i % 200 == 0 or i == len(q_jobs):
                print(f"  [quality {i}/{len(q_jobs)}] elapsed={time.time() - t_q:.1f}s", flush=True)

    ds_clean_pool = []
    noisy_web_dropped = []
    noise_rule_counts = Counter()
    for p in ds_safe:
        qr = q_by_st[p["stem"]]
        if qr["drop_reasons"]:
            noisy_web_dropped.append(qr)
            for tag in qr["drop_reasons"]:
                noise_rule_counts[tag.split("(")[0]] += 1
        else:
            p["_quality"] = qr
            ds_clean_pool.append(p)

    print(
        f"[quality] Kept {len(ds_clean_pool)} / {len(ds_safe)} clean Val-safe web pages "
        f"(dropped {len(noisy_web_dropped)} noisy/sparse/fragmented pages: {dict(noise_rule_counts.most_common())})",
        flush=True,
    )

    # 3. INTERNAL DEDUP AMONG CLEAN VAL-SAFE WEB PAGES
    # Priority: completed > submitted, lower g_per_1k, higher fg_L, deterministic stem
    ds_clean_sorted = sorted(
        ds_clean_pool,
        key=lambda p: (
            0 if p["status"] == "completed" else 1,
            float(p["_quality"]["g_per_1k"]),
            -float(p["_quality"]["fg_L"]),
            p["stem"],
        ),
    )
    kept_ds = []
    kept_ds_fps: list[tuple[str, set, set, int]] = []
    internal_dups = []
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

    def _sample_pts(fp: set, k: int = 80) -> list[tuple[int, int]]:
        if not fp:
            return []
        s = sorted(fp)
        step = max(1, len(s) // k)
        return s[::step][:k]

    for p in ds_clean_sorted:
        st = p["stem"]
        afp, pfp, _ = ds_fps[st]
        cand_hits = Counter()
        for pt in _sample_pts(afp, 80):
            for idx_k in buckets.get(pt, ()):
                cand_hits[idx_k] += 1
        dup_of = None
        for idx_k, _ in cand_hits.most_common(12):
            kst, kafp, kpfp, _ = kept_ds_fps[idx_k]
            aov = fp_overlap(afp, kafp)
            if aov >= 0.85:
                pov = fp_overlap(pfp, kpfp)
                if pov >= 0.65:
                    dup_of = (kst, round(aov, 4), round(pov, 4))
                    break
        if dup_of is not None:
            internal_dups.append({
                "stem": st,
                "file": p["file"],
                "page": p["page"],
                "status": p["status"],
                "dup_of": dup_of[0],
                "all_ov": dup_of[1],
                "pos_ov": dup_of[2],
            })
        else:
            my_idx = len(kept_ds_fps)
            kept_ds.append(p)
            kept_ds_fps.append((st, afp, pfp, int(p["n_shapes"])))
            for pt in _sample_pts(afp, 80):
                buckets[pt].append(my_idx)

    print(f"[dedup-ds] Dropped {len(internal_dups)} internal duplicates -> {len(kept_ds)} unique clean web pages", flush=True)

    # 4. CROSS-SOURCE DEDUP AGAINST plumbing_v6 TRAIN (only clean kept_ds replaces v6 Train twins!)
    v6_trn_keep = []
    v6_trn_replaced = []

    for r in trn6_recs:
        st = r["stem"]
        afp, pfp, _ = trn_fps[st]
        if r["source"] == "lan200_negative":
            v6_trn_keep.append(r)
            continue
        cand_hits = Counter()
        for pt in _sample_pts(afp, 80):
            for idx_k in buckets.get(pt, ()):
                cand_hits[idx_k] += 1
        best_match = None
        for idx_k, _ in cand_hits.most_common(12):
            kst, kafp, kpfp, _ = kept_ds_fps[idx_k]
            aov = fp_overlap(afp, kafp)
            pov = fp_overlap(pfp, kpfp)
            if aov >= 0.70 and pov >= 0.65:
                if best_match is None or pov > best_match[2]:
                    best_match = (kst, round(aov, 4), round(pov, 4))
        if best_match is not None:
            v6_trn_replaced.append({
                "v6_stem": st,
                "v6_source": r["source"],
                "v6_project": r["project"],
                "v6_file": r["filename"],
                "replaced_by_ds": best_match[0],
                "all_ov": best_match[1],
                "pos_ov": best_match[2],
            })
        else:
            v6_trn_keep.append(r)

    print(
        f"[dedup-v6] plumbing_v6 Train: kept {len(v6_trn_keep)} / {len(trn6_recs)} "
        f"(replaced {len(v6_trn_replaced)} twins covered by clean native Line vector: "
        f"{dict(Counter(x['v6_source'] for x in v6_trn_replaced))})",
        flush=True,
    )

    by_leak_reason = Counter()
    for x in val_leaks:
        for r in x["reasons"]:
            by_leak_reason[r.split(":")[0] + ":" + r.split(":")[1]] += 1

    max_kept_val_ov = max((p.get("_max_val_ep_ov", 0.0) for p in kept_ds), default=0.0)
    kept_q = [p["_quality"] for p in kept_ds]
    summary = {
        "extracted_parity_ok": len(ds_pages),
        "parity_mismatches": idx_sum["parity_mismatches"],
        "val_leaks_dropped": len(val_leaks),
        "val_leaks_by_rule": dict(by_leak_reason.most_common()),
        "val_safe_web_pages": len(ds_safe),
        "near_val_count": len(near_val),
        "max_kept_ds_to_val_ep_ov": max_kept_val_ov,
        "noisy_web_dropped": len(noisy_web_dropped),
        "noisy_web_by_rule": dict(noise_rule_counts.most_common()),
        "clean_web_before_dedup": len(ds_clean_pool),
        "internal_dups_dropped": len(internal_dups),
        "kept_ds_pages": len(kept_ds),
        "kept_ds_by_status": dict(Counter(p["status"] for p in kept_ds)),
        "kept_ds_total_groups": sum(q["n_grp"] for q in kept_q),
        "kept_ds_total_singletons": sum(q["n_sing"] for q in kept_q),
        "kept_ds_median_g_per_1k": round(float(np.median([q["g_per_1k"] for q in kept_q])), 2) if kept_q else 0.0,
        "kept_ds_median_sing_frac": round(float(np.median([q["sing_frac"] for q in kept_q])), 3) if kept_q else 0.0,
        "v6_val_frozen": len(val6_recs),
        "v6_trn_kept": len(v6_trn_keep),
        "v6_trn_kept_by_source": dict(Counter(r["source"] for r in v6_trn_keep)),
        "v6_trn_replaced": len(v6_trn_replaced),
        "v6_trn_replaced_by_source": dict(Counter(x["v6_source"] for x in v6_trn_replaced)),
        "total_v7_pages": len(val6_recs) + len(v6_trn_keep) + len(kept_ds),
        "total_v7_train": len(v6_trn_keep) + len(kept_ds),
        "total_v7_val": len(val6_recs),
    }

    quality_thresholds = {
        "nonpipe_layer": "nonpipe_L_frac >= 0.015 or nonpipe_cnt_frac >= 0.015 or nonpipe_cnt >= 20",
        "shx_or_hatch": "(shx_sg_grps >= 15 and (n_sing >= 15 or sing_frac >= 0.25)) or shx_sg_grps >= 40",
        "tiny_sing": "tiny_sing_cnt >= 20 or (tiny_sing_cnt >= 10 and tiny_sing_frac >= 0.04)",
        "sparse_stub": "fg_L < 1000 or (n_fg < 15 and fg_L < 2000) or (fg_L < 2500 and mean_grp_L < 60)",
        "high_frag": "g_per_1k >= 12.0 or (n_grp >= 12 and sing_frac >= 0.45) or sing_per_1k >= 6.0",
        "half_labeled_2d": "near_miss_ratio >= 0.10 and near_miss_L >= 300",
    }

    plan = {
        "summary": summary,
        "quality_thresholds": quality_thresholds,
        "val_leaks": val_leaks,
        "near_val": near_val,
        "noisy_web_dropped": noisy_web_dropped,
        "internal_dups": internal_dups,
        "v6_trn_replaced": v6_trn_replaced,
        "kept_ds_stems": [p["stem"] for p in kept_ds],
        "kept_v6_trn_stems": [r["stem"] for r in v6_trn_keep],
        "frozen_v6_val_stems": [r["stem"] for r in val6_recs],
    }
    OUT_PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_SUM.write_text(
        json.dumps(
            {
                "summary": summary,
                "quality_thresholds": quality_thresholds,
                "near_val": near_val[:50],
                "noisy_web_dropped": [
                    {
                        "stem": x["stem"],
                        "file": x["file"],
                        "page": x["page"],
                        "status": x["status"],
                        "n_fg": x["n_fg"],
                        "fg_L": x["fg_L"],
                        "n_grp": x["n_grp"],
                        "n_sing": x["n_sing"],
                        "g_per_1k": x["g_per_1k"],
                        "drop_reasons": x["drop_reasons"],
                    }
                    for x in noisy_web_dropped
                ],
                "v6_trn_replaced": v6_trn_replaced,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== AUDIT SUMMARY (LOW-NOISE CLEAN FILTER) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
