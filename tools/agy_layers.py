"""Duct layers for pages relabelled before the layer step existed (user 2026-11-23: use the PDF layers to label exactly; training never
sees layers). One short Gemini conversation per page: read the layer table, choose the duct wall layers, check them in the picture,
set them with the kit. Then ``relabel_kit save`` drops every labelled stroke that is not on those layers.

    py -3.12 tools/agy_layers.py <relabel dir> <stem> [<stem> ...] [--model MODEL_PLACEHOLDER_M318] [--parallel 3]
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

PROMPT = r"""One page of an HVAC floor plan is being labelled stroke by stroke. Your only job: choose which PDF layers draw the AIR DUCT
WALLS and duct fittings. Use only the kit below (a Python script; run it in the terminal); do not edit any file.

Kit: py -3.12 "{kit}" <command> "{d}"
  layers                 table: id, strokes, length, length currently labelled as duct, layer name
  ductlayers <id>,<id>   set the duct layers
  show [x0 y0 x1 y1]     picture -> prints the path of view.png (open it): labelled objects coloured, unlabelled strokes on the chosen
                         duct layers in cyan, other strokes grey

Choose layers of supply / return / exhaust / fresh / outside / kitchen air ducts and their fittings (names often contain DUCT, SAD,
RAD, EAD, OAD, SED, MAD, ACONSUPP, ACONRETN, MEVSEXHA, MEVSFRES, FITTING). Do NOT choose insulation, grilles / diffusers / louvers,
equipment (FCU, AHU, fans), flexible duct, pipes or water, architecture (walls, floor, glazing), structure, grid, text / annotation /
dimension, title block. The "labelled" column helps: duct layers usually carry most of the labelled length.
Steps: run layers, run ductlayers with your choice, run show and look at the picture (zoom with a box if needed) to check that the
cyan / coloured lines are duct walls; adjust if not. Then answer with one JSON object between <<<J and J>>>:
{{"duct_layers": [ids], "names": ["..."], "confidence": "low/medium/high", "notes": "short"}}
"""


def run(d: Path, model: str, wait: float) -> dict:
    kit = (HERE / "relabel_kit.py").resolve()
    h = agy.hub()
    env = dict(agy.os.environ, ANTIGRAVITY_LS_ADDRESS=f"127.0.0.1:{h['httpPort']}", ANTIGRAVITY_CSRF_TOKEN=h["csrfToken"])
    out = subprocess.run([str(agy.EXE), "agentapi", "new-conversation", f"--model={model}", f"--title=layers {d.name}",
                          PROMPT.format(d=str(d.resolve()), kit=str(kit))], env=env, capture_output=True, text=True, encoding="utf-8")
    try:
        cid = json.loads(out.stdout)["response"]["newConversation"]["conversationId"]
    except Exception:
        return {"error": f"start failed: {out.stdout[:200]}"}
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(10)
        r = agy.reply(cid, "J")
        if r is not None:
            try:
                return {"conversation": cid, **json.loads(r)}
            except json.JSONDecodeError:
                return {"conversation": cid, "error": "bad json"}
    return {"conversation": cid, "error": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("relabel")
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--model", default="MODEL_PLACEHOLDER_M318")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--wait", type=float, default=1200)
    a = ap.parse_args()
    rel = Path(a.relabel)
    out_f = rel / "layer_runs.json"
    res = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    todo = [s for s in a.stems if not res.get(s, {}).get("duct_layers")]

    def one(s):
        return s, run(rel / s, a.model, a.wait)

    with ThreadPoolExecutor(a.parallel) as ex:
        for s, r in ex.map(one, todo):
            res[s] = r
            out_f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            st = json.loads((rel / s / "relabel_state.json").read_text(encoding="utf-8"))
            print(f"{s}: reply {r.get('duct_layers') or r.get('error')} | state {st.get('duct_layers')} | {r.get('notes', '')}", flush=True)


if __name__ == "__main__":
    main()
