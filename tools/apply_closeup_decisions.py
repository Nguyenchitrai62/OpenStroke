"""Stage 4: Atomically apply all Close-Up VLM adjudication decisions (`RELABEL` & `DELETE`)
from `datasets/closeup_audit/decisions/sheet_*.json` to `datasets/score_pack_v8_clean`
and push every modified page straight to AI_Takeoff Web (`http://127.0.0.1:8001` Dataset/HVAC).

Atomicity guarantee:
  - Collects ALL decisions for a given page `<stem>` across ALL sheets first, then applies every
    RELABEL and DELETE simultaneously against the exact snapshot indices from `sheets_manifest.json`
    — ZERO index-shift risk even when multiple objects on the same page sit on different sheets!
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.apply_visual_fixes import _norm_class_name
from tools.clean_hvac_gt import push_to_aitakeoff

PACK = ROOT / "datasets" / "score_pack_v8_clean"
SYNC = ROOT / "datasets" / "aitakeoff_sync"
AUDIT_DIR = ROOT / "datasets" / "closeup_audit"
DEC_DIR = AUDIT_DIR / "decisions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=str(AUDIT_DIR))
    ap.add_argument("--push-aitakeoff", action="store_true")
    ap.add_argument("--push-workers", type=int, default=8)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    audit_dir = Path(args.audit_dir)
    dec_dir = audit_dir / "decisions"
    dec_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((audit_dir / "sheets_manifest.json").read_text(encoding="utf-8"))
    by_sheet = {int(s["sheet_id"]): s for s in manifest}

    applied_stems_p = dec_dir / "_applied_stems.json"
    applied_stems = set(json.loads(applied_stems_p.read_text(encoding="utf-8"))) if applied_stems_p.is_file() else set()

    # Guarantee ZERO index-shift and EXACTLY-ONCE per-page application:
    # A page <stem> is applied ONLY when ALL sheets touching that stem have valid decision JSONs,
    # and once applied its stem is recorded in _applied_stems.json so it is NEVER re-applied.
    stem_sheets: dict[str, set[int]] = defaultdict(set)
    for sid, s in by_sheet.items():
        for it in s["items"]:
            stem_sheets[it["stem"]].add(sid)

    dec_files: dict[int, Path] = {}
    bad_sheets: list[int] = []
    for p in dec_dir.glob("sheet_*.json"):
        try:
            sid_num = int(p.stem.split("_")[1])
            parsed = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("decisions"), list):
                dec_files[sid_num] = p
            else:
                bad_sheets.append(sid_num)
        except Exception:
            bad_sheets.append(-1)
    if bad_sheets:
        print(f"[apply_closeup] WARN: {len(bad_sheets)} malformed decision JSONs skipped: {bad_sheets[:10]}", flush=True)

    ready_stems = {
        st for st, sids in stem_sheets.items()
        if st not in applied_stems and sids.issubset(dec_files.keys())
    }

    print(
        f"[apply_closeup] Completed sheets: {len(dec_files)}/{len(manifest)} | "
        f"Already applied pages: {len(applied_stems)}/{len(stem_sheets)} | "
        f"Ready pages now: {len(ready_stems)}",
        flush=True,
    )
    if not ready_stems:
        return

    # Load all decisions for ready stems
    per_stem_ops: dict[str, dict[int, tuple[str, str | None, str]]] = defaultdict(dict)
    per_stem_adds: dict[str, list[tuple[str, list[list[float]], str]]] = defaultdict(list)
    for st in sorted(ready_stems):
        for sid in sorted(stem_sheets[st]):
            s = by_sheet[sid]
            slot_map = {int(it["slot"]): it for it in s["items"] if it["stem"] == st}
            data = json.loads(dec_files[sid].read_text(encoding="utf-8"))
            for d in (data.get("decisions") or []):
                sl = int(d.get("slot") or 0)
                if sl not in slot_map:
                    continue
                it = slot_map[sl]
                act = str(d.get("action") or "KEEP").strip().upper()
                if it.get("kind") == "add":
                    if act == "ADD":
                        to_c = _norm_class_name(d.get("to") or it.get("pred_class"))
                        verts = it.get("vertices") or []
                        if to_c and len(verts) >= 3:
                            per_stem_adds[st].append((to_c, verts, str(d.get("reason") or "")))
                    continue
                to_c = _norm_class_name(d.get("to")) if act == "RELABEL" else None
                per_stem_ops[st][int(it["id"])] = (act, to_c, str(d.get("reason") or ""))

    tot_stats: Counter[str] = Counter()
    changed_stems: set[str] = set()

    for st in sorted(ready_stems):
        gt_path = PACK / "gt" / f"{st}.json"
        objs = json.loads(gt_path.read_text(encoding="utf-8"))
        ops = per_stem_ops[st]
        adds = per_stem_adds[st]
        st_cnt = Counter()
        out_objs = []
        for idx, o in enumerate(objs):
            if idx in ops:
                act, to_c, _ = ops[idx]
                if act == "DELETE":
                    st_cnt["delete"] += 1
                    continue
                if act == "RELABEL" and to_c and o.get("shape_name") != to_c:
                    oc = dict(o)
                    oc["shape_name"] = to_c
                    out_objs.append(oc)
                    st_cnt["relabel"] += 1
                    continue
                st_cnt["keep"] += 1
            out_objs.append(o)
        for to_c, verts, _ in adds:
            out_objs.append({"shape_name": to_c, "vertices": verts})
            st_cnt["add"] += 1
        tot_stats.update(st_cnt)
        if (st_cnt["delete"] + st_cnt["relabel"] + st_cnt["add"]) > 0:
            changed_stems.add(st)
            if not args.dry_run:
                gt_path.write_text(json.dumps(out_objs, ensure_ascii=False), encoding="utf-8")
            print(f"  [closeup-apply] {st:30s} {len(objs)}->{len(out_objs)} {dict(st_cnt)}", flush=True)

    print(f"[apply_closeup] Summary ({len(ready_stems)} pages, {len(changed_stems)} modified): {dict(tot_stats)}", flush=True)
    if not args.dry_run:
        applied_stems.update(ready_stems)
        applied_stems_p.write_text(json.dumps(sorted(applied_stems), indent=2), encoding="utf-8")
        applied_sheets = {
            sid for sid, s in by_sheet.items()
            if all(it["stem"] in applied_stems for it in s["items"])
        }
        (dec_dir / "_applied_sheets.json").write_text(json.dumps(sorted(applied_sheets), indent=2), encoding="utf-8")

        if args.push_aitakeoff and changed_stems:
            push_res = push_to_aitakeoff(PACK, SYNC, args.url, changed_stems, workers=args.push_workers)
            print(f"[push] Pushed {push_res['pushed']} close-up verified pages in {push_res['elapsed_s']}s (errors={len(push_res['errors'])})", flush=True)


if __name__ == "__main__":
    main()
