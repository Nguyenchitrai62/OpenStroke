"""Relabel queue for Antigravity's Gemini (user 2026-11-23): up to N conversations at once, no new one while the Gemini five-hour quota is
below a floor (running ones finish), resume once it is back, until every page of the list is relabelled.

Pages: the given stems, else the e12 Viewer pages, val first, then train pages with >= --min-objects objects (Viewer labels), most
objects first, minus the triage drops (<pkg>/triage.json verdict "drop") and HYDRAULIC drawings. Each page runs through
tools/agy_relabel.run (relabel kit, no model output shown). Results go to <relabel dir>/relabel_runs.json (shared with agy_relabel).
"Running" = a conversation database written in the last ACTIVE_S seconds, so conversations started by another driver count too.

    py -3.12 tools/agy_queue.py [--relabel datasets/relabel_gemini] [--parallel 5] [--floor 0.20] [--min-objects 200]
        [--model MODEL_PLACEHOLDER_M318] [--triage datasets/relabel_viewer_all/triage.json] [stem ...]
MODEL_PLACEHOLDER_M318 = "Gemini 3.8 Flash (High)" in Antigravity's model list (GetUserStatus).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agy  # noqa: E402
import agy_relabel  # noqa: E402

ROOT = HERE.parent
ACTIVE_S = 240
_lock = threading.Lock()


def quota() -> dict:
    """Gemini five-hour / weekly remaining fractions from the running language server (read only)."""
    h = agy.hub()
    d = requests.post(f"http://127.0.0.1:{h['httpPort']}/exa.language_server_pb.LanguageServerService/RetrieveUserQuotaSummary",
                      headers={"x-codeium-csrf-token": h["csrfToken"], "Content-Type": "application/json",
                               "Connect-Protocol-Version": "1"}, data="{}", timeout=30).json()
    out = {}

    def walk(x, group=""):
        if isinstance(x, dict):
            g = x.get("displayName", group) if "Models" in str(x.get("displayName", "")) else group
            if "remainingFraction" in x and "Gemini" in g:
                name = "five_hour" if "Five" in str(x.get("displayName")) else "weekly" if "Weekly" in str(x.get("displayName")) else None
                if name:
                    out[name] = (float(x["remainingFraction"]), x.get("resetTime"))
            for v in x.values():
                walk(v, g)
        elif isinstance(x, list):
            for v in x:
                walk(v, group)
    walk(d)
    return out


def running() -> int:
    now = time.time()
    return sum(now - p.stat().st_mtime < ACTIVE_S for p in (agy.HOME / "conversations").glob("*.db"))


def page_list(a) -> list[str]:
    man = json.loads((ROOT / "datasets/e12/manifest.json").read_text(encoding="utf-8"))
    q = {r["stem"]: r for r in csv.DictReader(open(ROOT / "datasets/review_viewer/page_quality.csv", encoding="utf-8-sig"))}
    tri = json.loads(Path(a.triage).read_text(encoding="utf-8")) if Path(a.triage).exists() else {}
    recs = [r for r in man["records"] if r.get("status") == "ok" and r["stem"].startswith("vw_")]
    val = [r["stem"] for r in recs if r.get("split") == "val"]
    train = [r for r in recs if r.get("split") == "train" and int(q[r["stem"]]["objects"]) >= a.min_objects
             and tri.get(r["stem"], {}).get("verdict") != "drop" and not re.search("HYDRAULIC", r["filename"], re.I)]
    train.sort(key=lambda r: -int(q[r["stem"]]["objects"]))
    return val + [r["stem"] for r in train]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--relabel", default=str(ROOT / "datasets/relabel_gemini"))
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--floor", type=float, default=0.20)
    ap.add_argument("--weekly-floor", type=float, default=0.15,
                    help="no new page while the Gemini weekly quota is below this (keeps a reserve for fixes)")
    ap.add_argument("--min-objects", type=int, default=200)
    ap.add_argument("--model", default="MODEL_PLACEHOLDER_M318")
    ap.add_argument("--wait", type=float, default=3 * 3600)
    ap.add_argument("--triage", default=str(ROOT / "datasets/relabel_viewer_all/triage.json"))
    a = ap.parse_args()
    rel = Path(a.relabel)
    runs_f = rel / "relabel_runs.json"
    stems = a.stems or page_list(a)
    info_src = {p.parent.name: p for p in (ROOT / "datasets/relabel_viewer_all").glob("vw_*/info.json")}

    def results() -> dict:
        return json.loads(runs_f.read_text(encoding="utf-8")) if runs_f.exists() else {}

    review = ROOT / "datasets/review_objects"
    reviewed = set()            # pages Claude reviewed or published: never relabelled again (the user may be editing them)
    for f in ("reviewed.txt", "published.txt"):
        if (review / f).exists():
            reviewed |= set((review / f).read_text(encoding="utf-8").split())

    def done(s) -> bool:
        if s in reviewed:
            return True
        r = results().get(s, {})   # a run that timed out may have saved midway: not done until it finishes without an error
        return (rel / s / "relabel_strokes.npz").exists() and r.get("saved") is not False and not r.get("error")

    def needs_post(s) -> bool:   # relabelled before the layer step: still needs its duct layers + collar restore
        f = rel / s / "relabel_state.json"
        return done(s) and f.exists() and not json.loads(f.read_text(encoding="utf-8")).get("duct_layers")

    def work(s):
        d = rel / s
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "info.json").exists():
            (d / "info.json").write_bytes(info_src[s].read_bytes())
        prev = results().get(s, {})
        live = prev.get("conversation") if prev.get("error") in ("bad json", "timeout") else None
        if live:                  # a conversation that stopped writing long ago will not answer any more: start afresh
            db = agy.HOME / "conversations" / f"{live}.db"
            if not db.exists() or time.time() - db.stat().st_mtime > 900:
                live = None
        def started(cid):
            with _lock:
                res = results()
                res[s] = {"conversation": cid, "error": "timeout", "running_since": time.strftime("%H:%M")}
                runs_f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        if done(s):               # post-processing only (needs_post)
            r = {k: v for k, v in prev.items() if k != "error"} | {"saved": True}
        else:
            r = agy_relabel.run(rel, s, a.model, a.wait, live, on_start=started)
        d = rel / s
        if (d / "relabel_state.json").exists() and not r.get("error"):
            st = json.loads((d / "relabel_state.json").read_text(encoding="utf-8"))
            if not st.get("duct_layers"):          # pages started before the layer step: a short layer conversation
                import agy_layers
                r["layer_run"] = agy_layers.run(d, a.model, 1200)
            kit = [sys.executable, str(HERE / "relabel_kit.py")]
            st = json.loads((d / "relabel_state.json").read_text(encoding="utf-8"))
            if st.get("duct_layers"):              # GT convention: branch collars are Chân rẽ (Gemini sometimes removes them)
                import subprocess
                out = subprocess.run(kit + ["restoreclass", str(d), "Chân rẽ", "Elbow"], capture_output=True, text=True, encoding="utf-8")
                r["restored"] = out.stdout.strip().splitlines()[-1:] 
                subprocess.run(kit + ["save", str(d)], capture_output=True)
        with _lock:
            res = results()
            res[s] = r
            runs_f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{time.strftime('%H:%M')} done {s}: {r.get('error') or ('saved ' + str(r.get('objects')))} "
              f"+{r.get('added', '')} -{r.get('removed', '')} {r.get('minutes', '')} min", flush=True)

    todo = [s for s in stems if not done(s) or needs_post(s)]
    print(f"{len(stems)} pages in the list, {len(todo)} to do; parallel {a.parallel}, quota floor {a.floor:.0%}", flush=True)
    threads: dict[str, threading.Thread] = {}
    waiting_note = 0.0
    while todo or any(t.is_alive() for t in threads.values()):
        for s in [s for s, t in threads.items() if not t.is_alive()]:
            threads.pop(s)
        for s in list(todo):      # our own conversations still running (a restart): watch them again at once, whatever the slots
            r = results().get(s, {})
            db = agy.HOME / "conversations" / f"{r.get('conversation')}.db"
            if r.get("error") in ("timeout", "bad json") and db.exists() and time.time() - db.stat().st_mtime < 900:
                todo.remove(s)
                threads[s] = threading.Thread(target=work, args=(s,), daemon=True)
                threads[s].start()
                print(f"{time.strftime('%H:%M')} watch {s} again (its conversation is still running)", flush=True)
        if todo and running() < a.parallel and sum(t.is_alive() for t in threads.values()) < a.parallel:
            try:
                q = quota()
            except Exception as e:
                q = {}
                print("quota read failed:", type(e).__name__, flush=True)
            five = q.get("five_hour", (1.0, None))
            week = q.get("weekly", (1.0, None))
            if week[0] < a.weekly_floor:
                if time.time() - waiting_note > 1800:
                    print(f"{time.strftime('%H:%M')} Gemini weekly quota {week[0]:.0%} < {a.weekly_floor:.0%}: no new page until it "
                          f"resets ({week[1]})", flush=True)
                    waiting_note = time.time()
            elif five[0] < a.floor:
                if time.time() - waiting_note > 1800:
                    print(f"{time.strftime('%H:%M')} Gemini 5h quota {five[0]:.0%} < {a.floor:.0%}: no new page until it resets "
                          f"({five[1]})", flush=True)
                    waiting_note = time.time()
            else:
                # a page another driver (e.g. the user's own Antigravity swarm) edited in the last 15 min is left for later
                def busy(s):
                    f = rel / s / "relabel_state.json"
                    if not f.exists() or time.time() - f.stat().st_mtime > 900:
                        return False
                    cid = results().get(s, {}).get("conversation")      # our own live conversation: adopt it, not busy
                    db = agy.HOME / "conversations" / f"{cid}.db"
                    return not (cid and db.exists() and time.time() - db.stat().st_mtime < 900)
                free = [s for s in todo if not busy(s)]
                if not free:
                    time.sleep(60)
                    continue
                s = free[0]
                todo.remove(s)
                t = threading.Thread(target=work, args=(s,), daemon=True)
                threads[s] = t
                t.start()
                print(f"{time.strftime('%H:%M')} start {s} (5h quota {five[0]:.0%}, {len(todo)} left in the queue)", flush=True)
                time.sleep(90)          # let its conversation database appear before counting again
                continue
        time.sleep(60)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
