"""Relabel Viewer pages with Antigravity's Gemini agent through tools/relabel_kit.py (user 2026-11-23: Gemini relabels, Claude reviews,
then the user reviews in AI_Takeoff). One headless conversation per page (tools/agy.py), the page starts from its Viewer labels
(``relabel_kit init``), the agent edits only through the kit, so every object is a set of real strokes. No model output is shown to
the agent: labels of evaluation pages must not lean on the model being evaluated.

Result per page: <page>/relabel.json + relabel_strokes.npz (kit ``save``) and the agent's summary in <out> (JSON per stem, resumable).

    py -3.12 tools/agy_relabel.py <package dir> <out.json> [--model flash] [--parallel 3] [--wait 2400] stem [stem ...]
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

PROMPT = r"""You relabel the air ducts on one page of an HVAC floor plan. The labels are training data for a model that labels each vector
stroke, so they must be exact. You only edit through the kit below (it is a Python script; run it in the terminal). Do not edit, create
or delete any other file.

Page folder: {d}
Kit: py -3.12 "{kit}" <command> "{d}" ...
  show [x0 y0 x1 y1]          picture of the whole page or of a box (pt) -> prints the path of view.png; open it to look.
                              Grey = unlabelled strokes, coloured = labelled objects with their id. Grid lines are in pt.
  list [x0 y0 x1 y1]          objects: id, class, bbox [x0,y0,x1,y1], length
  add <Class> x0,y0 x1,y1     axis box in pt (or >= 3 points x,y for a polygon): makes ONE object from the unlabelled strokes that lie
                              inside it (strokes of minor line styles are dropped). Add --dry first to see how many strokes it takes.
  remove <id> [<id> ...]      delete objects;   cls <id> <Class>   change the class
  layers                      table of the page's PDF layers: id, strokes, length, length already labelled, name
  ductlayers <id>,<id>,...    choose the layers that hold the air duct walls (see step 0)
  note "<text>"               write down something you are not sure about;   save   write the result (do this at the end)
Classes (exact spelling): Duct, Elbow, "Elbow vuông", Reducer, "Chân rẽ", Tee.

The page already holds the old labels (they are incomplete and partly wrong). Goal: every air duct and duct fitting of the page is
labelled, nothing else is.
Rules:
- A duct is drawn as two parallel walls (double line), often with a size text (e.g. 600x300) next to it. Duct = a straight run between
  fittings or ends; split a long run at each fitting or size change into separate Duct objects. Elbow = curved bend, "Elbow vuông" =
  square bend, Reducer = transition between sizes, "Chân rẽ" = branch takeoff from a duct, Tee = three-way junction.
- "Chân rẽ" follows the hand-made ground truth: EVERY branch collar / takeoff / spigot where a branch duct, a flexible duct or a
  diffuser neck leaves a duct is a "Chân rẽ" object (they are many and small). Keep existing Chân rẽ objects and add missing ones;
  do not remove them as "flex collars".
- Never label: equipment (FCU, AHU, fan, VAV, plenum boxes), diffusers / grilles / louvers, flexible ducts, pipes (single lines or
  pipes with valves), walls, columns, furniture, hatch / tile / basket-weave patterns, text, dimension lines, symbols, the title block.
  Patterns of crossing lines are NOT ducts even when they form bands.
- Before adding or removing, zoom in (show with a box about 200-400 pt wide) so you can see whether it really is a double-line duct.
- Keep each add box tight around one duct piece (both walls inside, little else) and check with --dry that the stroke count is sensible.
- Remove old objects that are not ducts (equipment, diffusers, patterns). Fix wrong classes. Leave correct old objects alone.
- If unsure, do not label it; write a note.
Step 0 (PDF layers, used only for labelling): run `layers`, pick the layers that draw air duct walls and duct fittings (supply /
return / exhaust / fresh / outside / kitchen air ducts, e.g. names with DUCT, SAD, RAD, EAD, OAD, SED, MAD, ACONSUPP, ACONRETN,
MEVSEXHA, FITTING) and NOT insulation, grilles / diffusers, equipment, flexible duct, pipes / water, architecture, structure, grid,
text / annotation / dimension, title block. Run `ductlayers` with their ids, then `show`: unlabelled strokes on those layers are drawn
in cyan. If the cyan lines are not duct walls, change the choice. After this, `add` only takes strokes of those layers and `save` drops
strokes of other layers from every object.
Then work systematically: show the whole page, go over it box by box (e.g. a grid of 4x4 boxes over the drawing area), label the cyan
duct runs that are missing, remove wrong objects, then save.
When done, answer with one JSON object between the markers <<<J and J>>>:
{{"saved": true/false, "duct_layers": [ids], "objects": <count after save>, "added": n, "removed": n, "reclassified": n, "page_is_hvac_duct_plan": true/false,
  "confidence": "low/medium/high", "notes": "short"}}
"""


def run(pkg: Path, stem: str, model: str, wait: float, cid: str | None = None, on_start=None) -> dict:
    """Start the page's conversation, or keep polling ``cid`` when an earlier run stopped watching a live one."""
    d = (pkg / stem).resolve()
    kit = (HERE / "relabel_kit.py").resolve()
    if cid:
        return poll(d, cid, wait)
    if not (d / "relabel_state.json").exists():
        subprocess.run([sys.executable, str(kit), "init", str(d)], check=True, capture_output=True)
    h = agy.hub()
    env = dict(agy.os.environ, ANTIGRAVITY_LS_ADDRESS=f"127.0.0.1:{h['httpPort']}", ANTIGRAVITY_CSRF_TOKEN=h["csrfToken"])
    out = subprocess.run([str(agy.EXE), "agentapi", "new-conversation", f"--model={model}", f"--title=relabel {stem}",
                          PROMPT.format(d=str(d), kit=str(kit))], env=env, capture_output=True, text=True, encoding="utf-8")
    try:
        cid = json.loads(out.stdout)["response"]["newConversation"]["conversationId"]
    except Exception:
        return {"error": f"start failed: {out.stdout[:200]} {out.stderr[:200]}"}
    if on_start:                  # lets a queue record the conversation at once, so a restart adopts it instead of starting another
        on_start(cid)
    return poll(d, cid, wait)


def poll(d: Path, cid: str, wait: float) -> dict:
    t0, waiting_since = time.time(), None
    while time.time() - t0 < wait:
        time.sleep(10)
        r = agy.reply(cid, "J")
        if r is not None:
            try:
                res = json.loads(r)
            except json.JSONDecodeError:
                res = {"error": "bad json", "raw": r[:500]}
            return {"conversation": cid, "minutes": round((time.time() - t0) / 60, 1), "relabel_json": (d / "relabel.json").exists(), **res}
        steps = agy.db_steps(cid)
        if steps and steps[-1][2] == 9:
            waiting_since = waiting_since or time.time()
            if time.time() - waiting_since > 120:
                return {"conversation": cid, "error": "waiting for approval in Antigravity"}
        else:
            waiting_since = None
    return {"conversation": cid, "error": "timeout", "relabel_json": (d / "relabel.json").exists()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("out")
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--model", default="flash")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--wait", type=float, default=2400)
    a = ap.parse_args()
    pkg, out = Path(a.pkg), Path(a.out)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    todo = [s for s in a.stems if not res.get(s, {}).get("saved")]
    print(f"{len(todo)} pages to relabel", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        def one(s):
            prev = res.get(s, {})
            live = prev.get("conversation") if prev.get("error") in ("bad json", "timeout") else None
            return s, run(pkg, s, a.model, a.wait, live)

        for k, (s, r) in enumerate(ex.map(one, todo), 1):
            res[s] = r
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{k}/{len(todo)}] {s}: {r.get('error') or ('saved ' + str(r.get('objects')))} "
                  f"+{r.get('added', '')} -{r.get('removed', '')} {r.get('minutes', '')} min {r.get('notes', '')}", flush=True)


if __name__ == "__main__":
    main()
