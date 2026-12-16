"""Page triage of the Viewer pages by Antigravity's Gemini agent (user 2026-11-23: Gemini Flash, drop sparse + noisy pages, keep pages with
many pipe objects). Input: a package from tools/make_relabel_package.py (one folder per page with viewer_labels.png, model_errors.png
when there is one, info.json). Each page gets its own headless conversation (tools/agy.py); the agent opens the pictures and answers with
one JSON object between <<<J and J>>>. Answers go to <out> (JSON, one entry per stem, written after every page, resumable).

Antigravity must run with the agent allowed to read files without asking (permission preset Turbo), otherwise each conversation stops
at its first read_file waiting for approval in the app (the script reports it and moves on).

    py -3.12 tools/agy_triage.py <package dir> <out.json> [--model flash] [--parallel 3] [--wait 300] [stem ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agy  # noqa: E402

PROMPT = """You review the labels of one page of an HVAC (air-conditioning / ventilation) floor plan. Work only from the files below (absolute Windows paths,
they exist: open them directly with your file viewer, do not search the disk); do not edit or create any file.

1. Open {labels}. It shows every vector stroke of the page in grey and the current labels as coloured polygons: Duct green #00C853,
   Elbow orange, Elbow vuong (square elbow) magenta, Reducer blue, Chan re (branch takeoff) yellow, Tee red.
{errors_line}
2. Judge:
   - is_hvac_duct_plan: is this a floor plan with air ducts (double-line duct runs)? Plumbing / fire / electrical / architecture-only
     pages are not.
   - duct_runs_visible: roughly how many separate duct runs (double-line ducts) you can see on the page (0, 1-5, 6-20, >20).
   - completeness: percentage (0-100) of the visible duct length that is covered by a label polygon.
   - wrong_objects: how many polygons cover something that is not a duct or duct fitting (equipment such as FCU / AHU / fan, diffusers,
     grilles, flexible duct, pipes, walls, text, symbols).
   - noise: low / medium / high, how messy the labels are (wrong, overlapping or misplaced polygons).
   - verdict: "keep" (labels mostly complete and right), "relabel" (worth fixing: many ducts, labels incomplete or partly wrong) or
     "drop" (few duct objects and noisy, or not an HVAC duct plan).
   - reason: one short sentence.
3. Answer with exactly one JSON object between the markers <<<J and J>>>, keys: is_hvac_duct_plan, duct_runs_visible, completeness,
   wrong_objects, noise, verdict, reason.
"""
ERRORS = """   Then open {errors}. It shows a model's output against those labels: green = both agree it is duct, red = the model calls it duct
   but there is no label (often a missing label), blue = labelled but the model does not pick it (often a wrong label)."""


def ask(pkg: Path, stem: str, model: str, wait: float) -> dict:
    d = pkg / stem
    errors = d / "model_errors.png"
    prompt = PROMPT.format(labels=str((d / "viewer_labels.png").resolve()),
                           errors_line=ERRORS.format(errors=str(errors.resolve())) if errors.exists() else "")
    h = agy.hub()
    env = dict(agy.os.environ, ANTIGRAVITY_LS_ADDRESS=f"127.0.0.1:{h['httpPort']}", ANTIGRAVITY_CSRF_TOKEN=h["csrfToken"])
    out = subprocess.run([str(agy.EXE), "agentapi", "new-conversation", f"--model={model}", f"--title=triage {stem}", prompt],
                         env=env, capture_output=True, text=True, encoding="utf-8")
    try:
        cid = json.loads(out.stdout)["response"]["newConversation"]["conversationId"]
    except Exception:
        return {"error": f"start failed: {out.stdout[:200]} {out.stderr[:200]}"}
    t0, waiting_since = time.time(), None
    while time.time() - t0 < wait:
        time.sleep(5)
        r = agy.reply(cid, "J")
        if r is not None:
            try:
                return {"conversation": cid, **json.loads(r)}
            except json.JSONDecodeError:
                return {"conversation": cid, "error": "bad json", "raw": r[:500]}
        steps = agy.db_steps(cid)
        if steps and steps[-1][2] == 9:            # step waiting for a user decision in the app
            waiting_since = waiting_since or time.time()
            if time.time() - waiting_since > 40:
                return {"conversation": cid, "error": "waiting for approval in Antigravity (turn on Turbo / allow file reads)"}
        else:
            waiting_since = None
    return {"conversation": cid, "error": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("out")
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--model", default="flash")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--wait", type=float, default=300)
    a = ap.parse_args()
    pkg, out = Path(a.pkg), Path(a.out)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    stems = a.stems or sorted(p.name for p in pkg.iterdir() if (p / "viewer_labels.png").exists())
    todo = [s for s in stems if "verdict" not in res.get(s, {})]
    print(f"{len(todo)} pages to ask ({len(stems) - len(todo)} done)", flush=True)

    def one(s):
        return s, ask(pkg, s, a.model, a.wait)

    with ThreadPoolExecutor(a.parallel) as ex:
        for k, (s, r) in enumerate(ex.map(one, todo), 1):
            res[s] = r
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{k}/{len(todo)}] {s}: {r.get('verdict') or r.get('error')} {r.get('completeness', '')} {r.get('reason', '')}", flush=True)


if __name__ == "__main__":
    main()
