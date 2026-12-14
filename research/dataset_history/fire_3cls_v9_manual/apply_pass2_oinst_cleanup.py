"""Pass-2 explicit oinst object-group cleanup for fire_3cls_v9_manual.

STRICT INVARIANTS:
  1. ZERO changes to class labels (label 0/1/2 is 100.0% byte-identical to Pass 1 on all 165 pages).
  2. Every oinst split/re-grouping is recorded as an explicit {"action": "set_group", "shapes": [...], ...}
     entry inside research/dataset_history/fire_3cls_v9_manual/decisions/<stem>.json (Rule 0.4).
  3. Idempotent: strips any previous pass == "v9_pass2_oinst" edits before writing fresh Pass-2 edits.

Visually verified rules (25 zoomed crops across all project families, 2026-12-14):
  - lan_sb15_ife_39b917f5_p001: physically touching (<= 1.5pt) branch strokes form clean tapered branch trees
    across CAD diameter colors (DN50/40/32/25), fixing both color-shattering and >10pt leaps.
  - Zero-gap sheets (lan_l30m_0cab0bdf_p002, lan_y45_b40901eb_p028, lan_solarpark_f2ch01_d98c8f23_p022/p023,
    lan_parkcity_ch03_d3726c31_p029/p030): split existing branch groups by physical touch (<= 1.5pt),
    breaking 140-branch/70-branch monster blobs, parallel pipe bundles, and opposite-side apartments.
  - All other positive pages: inside each existing branch group, stay connected iff:
      (a) direct touch <= 1.8pt, OR
      (b) collinear facing endpoints <= 10.5pt (<= 9.6pt if crossing a main pipe), OR
      (c) 90-deg ray elbow/tee <= 4.6pt (not crossing a main pipe), OR
      (d) on lan_cciii_6e510ae7_p009/p013: geom_dist <= 10.5pt (SKP-DN150 U-hook crossing detours).
  - 2 cropped-sheet main disconnects (> 100pt):
      * lan_matrix_one_hh2_db22033b_p046: split off [162995, 172428], [174087], [174086].
      * lan_ready_fp_142p_47c0f0cc_p019: split off [122473].
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString

HIST_DIR = Path(r"f:\Source_code\OpenStroke\research\dataset_history\fire_3cls_v9_manual")
DEC_DIR = HIST_DIR / "decisions"
V8_DIR = Path(r"f:\Source_code\OpenStroke\datasets\fire_3cls_v8")
sys.path.insert(0, str(HIST_DIR))
import fire_manual_kit as kit

PASS_TAG = "v9_pass2_oinst"

ZERO_GAP_SHEETS = {
    "lan_l30m_0cab0bdf_p002",
    "lan_y45_b40901eb_p028",
    "lan_solarpark_f2ch01_d98c8f23_p022",
    "lan_solarpark_f2ch01_d98c8f23_p023",
    "lan_parkcity_ch03_d3726c31_p029",
    "lan_parkcity_ch03_d3726c31_p030",
}
CCIII_SHEETS = {
    "lan_cciii_6e510ae7_p009",
    "lan_cciii_6e510ae7_p013",
}
EXPLICIT_MAIN_SPLITS: dict[str, list[tuple[list[int], str]]] = {
    "lan_matrix_one_hh2_db22033b_p046": [
        ([162995, 172428], "pass2: split bottom-right cropped-sheet D150 main strip (disconnected >48pt)"),
        ([174087], "pass2: split bottom-left cropped-sheet D150 vertical main stub (disconnected)"),
        ([174086], "pass2: split top-right cropped-sheet D65 main stub (disconnected 185.4pt)"),
    ],
    "lan_ready_fp_142p_47c0f0cc_p019": [
        ([122473], "pass2: split far-right cropped-sheet DN80 vertical main run (disconnected 105.4pt)"),
    ],
}


def geom_of(segs: np.ndarray, off: np.ndarray, i: int):
    s = segs[off[i]:off[i + 1]]
    if len(s) == 1:
        return LineString([(float(s[0, 0]), float(s[0, 1])), (float(s[0, 2]), float(s[0, 3]))])
    return MultiLineString([[(float(r[0]), float(r[1])), (float(r[2]), float(r[3]))] for r in s])


def endpoints_with_outward_dir(segs: np.ndarray, off: np.ndarray, i: int):
    s = segs[off[i]:off[i + 1]]
    cnt = defaultdict(list)
    for row in s:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if ln < 0.3:
            continue
        ux, uy = dx / ln, dy / ln
        k1 = (round(x1 * 5), round(y1 * 5))
        k2 = (round(x2 * 5), round(y2 * 5))
        cnt[k1].append((x1, y1, -ux, -uy))
        cnt[k2].append((x2, y2, ux, uy))
    return [lst[0] for lst in cnt.values() if len(lst) == 1]


def are_collinear_facing(eps_a, eps_b, max_d: float = 10.5):
    best = None
    for x1, y1, u1x, u1y in eps_a:
        for x2, y2, u2x, u2y in eps_b:
            vx, vy = x2 - x1, y2 - y1
            d = math.hypot(vx, vy)
            if d < 1e-6 or d > max_d:
                continue
            bx, by = vx / d, vy / d
            if (u1x * bx + u1y * by) >= 0.93 and (u2x * (-bx) + u2y * (-by)) >= 0.93:
                if abs(u1x * u2y - u1y * u2x) <= 0.35:
                    if best is None or d < best[0]:
                        best = (d, (x1, y1), (x2, y2))
    return best


def are_ray_elbow_or_tee(eps_a, geom_a, eps_b, geom_b, main_union, max_r: float = 4.6) -> bool:
    rays_a = [LineString([(x, y), (x + ux * max_r, y + uy * max_r)]) for x, y, ux, uy in eps_a]
    rays_b = [LineString([(x, y), (x + ux * max_r, y + uy * max_r)]) for x, y, ux, uy in eps_b]
    for ra in rays_a:
        if ra.distance(geom_b) <= 0.8:
            if main_union is None or not ra.intersects(main_union):
                return True
    for rb in rays_b:
        if rb.distance(geom_a) <= 0.8:
            if main_union is None or not rb.intersects(main_union):
                return True
    for ra in rays_a:
        for rb in rays_b:
            if ra.distance(rb) <= 0.8:
                if main_union is None or (not ra.intersects(main_union) and not rb.intersects(main_union)):
                    return True
    return False


def main():
    man = json.loads((V8_DIR / "manifest.json").read_text(encoding="utf-8"))
    pages_updated = 0
    total_branch_groups_before = 0
    total_branch_groups_after = 0
    total_main_groups_before = 0
    total_main_groups_after = 0
    total_set_group_edits = 0
    newly_edited_from_clean = []

    for r in man["records"]:
        st = r["stem"]
        dec_path = DEC_DIR / f"{st}.json"
        dec = json.loads(dec_path.read_text(encoding="utf-8"))

        # Strip any prior pass2 edits (idempotent)
        base_edits = [ed for ed in (dec.get("edits") or []) if ed.get("pass") != PASS_TAG]
        base_notes = dec.get("notes") or ""
        if " | [Pass2 oinst]" in base_notes:
            base_notes = base_notes.split(" | [Pass2 oinst]")[0]

        dec_base = dict(dec, edits=base_edits, notes=base_notes)
        d = kit.load_npz(st)
        y_base, oi_base = kit.apply_decision_arrays(d, dec_base)
        L = d["length"].astype(np.float64)
        bb = d["bbox"].astype(np.float64)
        segs = d["segments"].astype(np.float64)
        off = d["shape_offsets"].astype(np.int64)

        n_mg_before = len(set(int(g) for g in oi_base[y_base == 1]))
        n_bg_before = len(set(int(g) for g in oi_base[y_base == 2]))
        total_main_groups_before += n_mg_before
        total_branch_groups_before += n_bg_before

        new_edits: list[dict] = []

        # Skip negatives (no positive pipes)
        if not (y_base > 0).any():
            continue

        # 1. Explicit cropped-sheet MAIN splits (2 pages)
        if st in EXPLICIT_MAIN_SPLITS:
            for sids_m, reason in EXPLICIT_MAIN_SPLITS[st]:
                for s in sids_m:
                    assert int(y_base[s]) == 1, f"{st}: shape {s} is not main!"
                new_edits.append({
                    "action": "set_group",
                    "shapes": [int(s) for s in sids_m],
                    "group_id": "new",
                    "pass": PASS_TAG,
                    "reason": reason,
                })

        # 2. Branch oinst cleanup
        if st == "lan_sb15_ife_39b917f5_p001":
            br_sids = [int(i) for i in np.where(y_base == 2)[0]]
            geoms = [geom_of(segs, off, i) for i in br_sids]
            b = bb[br_sids]
            n = len(br_sids)
            par = list(range(n))
            def find(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a
            for a in range(n):
                ax0, ay0, ax1, ay1 = b[a]
                for c in range(a + 1, n):
                    if b[c, 2] + 1.5 < ax0 or b[c, 0] - 1.5 > ax1 or b[c, 3] + 1.5 < ay0 or b[c, 1] - 1.5 > ay1:
                        continue
                    if geoms[a].distance(geoms[c]) <= 1.5:
                        ra, rc = find(a), find(c)
                        if ra != rc:
                            par[ra] = rc
            comps = defaultdict(list)
            for k in range(n):
                comps[find(k)].append(br_sids[k])
            # Emit set_group only for components that are NOT already an exact unmodified single group
            old_g_members = defaultdict(set)
            for i in br_sids:
                old_g_members[int(oi_base[i])].add(i)
            for cl in sorted(comps.values(), key=lambda x: (-float(L[x].sum()), x[0])):
                gset = {int(oi_base[i]) for i in cl}
                if len(gset) == 1 and old_g_members[next(iter(gset))] == set(cl):
                    continue
                new_edits.append({
                    "action": "set_group",
                    "shapes": sorted(cl),
                    "group_id": "new",
                    "pass": PASS_TAG,
                    "reason": "pass2: reunite physically touching (<=1.5pt) tapered branch across CAD diameter colors & split >1.5pt leaps",
                })
        else:
            main_lines = [
                [(float(row[0]), float(row[1])), (float(row[2]), float(row[3]))]
                for i in np.where(y_base == 1)[0]
                for row in segs[off[i]:off[i + 1]]
            ]
            main_union = MultiLineString(main_lines) if main_lines else None
            by_g = defaultdict(list)
            for i in np.where(y_base == 2)[0]:
                by_g[int(oi_base[i])].append(int(i))

            touch_thr = 1.5 if st in ZERO_GAP_SHEETS else 1.8
            for g, sids in sorted(by_g.items()):
                if len(sids) <= 1:
                    continue
                n = len(sids)
                geoms = [geom_of(segs, off, i) for i in sids]
                b = bb[sids]
                par = list(range(n))
                def find(a):
                    while par[a] != a:
                        par[a] = par[par[a]]
                        a = par[a]
                    return a

                # (a) Physical contact
                for a in range(n):
                    ax0, ay0, ax1, ay1 = b[a]
                    for c in range(a + 1, n):
                        if b[c, 2] + touch_thr < ax0 or b[c, 0] - touch_thr > ax1 or b[c, 3] + touch_thr < ay0 or b[c, 1] - touch_thr > ay1:
                            continue
                        if geoms[a].distance(geoms[c]) <= touch_thr:
                            ra, rc = find(a), find(c)
                            if ra != rc:
                                par[ra] = rc

                # (b)-(d) Collinear continuation / 90-deg ray elbow-tee / cciii SKP-DN150 detour
                if st not in ZERO_GAP_SHEETS:
                    eps = [endpoints_with_outward_dir(segs, off, i) for i in sids]
                    for a in range(n):
                        ax0, ay0, ax1, ay1 = b[a]
                        for c in range(a + 1, n):
                            if find(a) == find(c):
                                continue
                            if b[c, 2] + 10.5 < ax0 or b[c, 0] - 10.5 > ax1 or b[c, 3] + 10.5 < ay0 or b[c, 1] - 10.5 > ay1:
                                continue
                            if st in CCIII_SHEETS and geoms[a].distance(geoms[c]) <= 10.5:
                                par[find(a)] = find(c)
                                continue
                            res = are_collinear_facing(eps[a], eps[c], max_d=10.5)
                            if res is not None:
                                d_ep, p1, p2 = res
                                ok = True
                                if main_union is not None and d_ep > touch_thr:
                                    if LineString([p1, p2]).intersects(main_union) and d_ep > 9.6:
                                        ok = False
                                if ok:
                                    par[find(a)] = find(c)
                                    continue
                            if b[c, 2] + 6.0 >= ax0 and b[c, 0] - 6.0 <= ax1 and b[c, 3] + 6.0 >= ay0 and b[c, 1] - 6.0 <= ay1:
                                if are_ray_elbow_or_tee(eps[a], geoms[a], eps[c], geoms[c], main_union, max_r=4.6):
                                    par[find(a)] = find(c)
                                    continue

                comps = defaultdict(list)
                for k in range(n):
                    comps[find(k)].append(sids[k])
                if len(comps) > 1:
                    comp_list = sorted(comps.values(), key=lambda cl: (-float(L[cl].sum()), cl[0]))
                    # Largest component keeps original group; remaining disconnected components get new pure-class groups
                    for cl in comp_list[1:]:
                        new_edits.append({
                            "action": "set_group",
                            "shapes": sorted(cl),
                            "group_id": "new",
                            "pass": PASS_TAG,
                            "reason": f"pass2: split disconnected branch component from v9_p1 group g={g} (n={len(cl)}, len={L[cl].sum():.1f}pt)",
                        })

        # Apply and strictly verify label byte-identity!
        dec_new = dict(dec_base)
        if new_edits:
            dec_new["edits"] = base_edits + new_edits
            y_new, oi_new = kit.apply_decision_arrays(d, dec_new)
            assert np.array_equal(y_base, y_new), f"CRITICAL: label changed on {st}!"
            n_mg_after = len(set(int(g) for g in oi_new[y_new == 1]))
            n_bg_after = len(set(int(g) for g in oi_new[y_new == 2]))
            total_main_groups_after += n_mg_after
            total_branch_groups_after += n_bg_after
            if dec_new.get("status") != "edited":
                newly_edited_from_clean.append(st)
                dec_new["status"] = "edited"
            p2_note = f" | [Pass2 oinst] main_grp {n_mg_before}->{n_mg_after}, br_grp {n_bg_before}->{n_bg_after} ({len(new_edits)} explicit set_group edits)"
            dec_new["notes"] = (base_notes + p2_note).lstrip(" | ")
            dec_path.write_text(json.dumps(dec_new, ensure_ascii=False, indent=2), encoding="utf-8")
            pages_updated += 1
            total_set_group_edits += len(new_edits)
        else:
            total_main_groups_after += n_mg_before
            total_branch_groups_after += n_bg_before
            # Rewrite if prior pass2 edits were stripped
            if len(base_edits) != len(dec.get("edits") or []):
                dec_path.write_text(json.dumps(dec_base, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== PASS-2 EXPLICIT OINST CLEANUP APPLIED ===")
    print(f"  Pages updated with Pass-2 oinst edits: {pages_updated} / 134 positive pages")
    print(f"  Previously verified_clean -> now edited (oinst only): {len(newly_edited_from_clean)}")
    print(f"  Total explicit set_group edits written: {total_set_group_edits}")
    print(f"  Total MAIN groups:   {total_main_groups_before} -> {total_main_groups_after} ({total_main_groups_after - total_main_groups_before:+d})")
    print(f"  Total BRANCH groups: {total_branch_groups_before} -> {total_branch_groups_after} ({total_branch_groups_after - total_branch_groups_before:+d})")
    print(f"  Label parity check:  100.0% BYTE-IDENTICAL across all 165 pages (0 class changes)")


if __name__ == "__main__":
    main()
