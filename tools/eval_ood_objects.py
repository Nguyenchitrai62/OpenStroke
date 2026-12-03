"""Blind OOD check at the OBJECT level, after the app's own post-processing (F297; user 2026-12-03: the stroke-level layer proxy of
``tools/eval_ood_hvac.py`` does not reflect what the app shows).

Per page and ``name=checkpoint@threshold``: the model runs exactly as in ``app/hvac_app.py`` (``Predictor.predict_payload``, TTA x1), the
strokes >= threshold go through ``hvac_faces.faces_first_hybrid`` with ``models/hvac_faces.joblib`` and the model's own same-object groups,
and every object gets its member shapes (``objects.assign_objects(by_edge=True)``, as the app). PDF layers are never read by the model;
here they are only a proxy ground truth (``tools/ood_hvac_layers.json``), at object level:

  - ``obj``       objects the app would draw
  - ``duct_obj``  objects whose member length is >= 50 % on duct layers
  - ``fp_obj``    objects whose member length is >= 50 % on background layers (objects the user sees on parking stripes, grilles...)
  - ``fp_pt``     member length of the ``fp_obj`` objects
  - ``duct_R``    share of duct-layer length that ends up inside some object (proxy object recall)

Pages without a layer rule report counts only.

    py -3.12 tools/eval_ood_objects.py --model e166=F:/.../best_deploy.pt@0.70 --model e169=F:/.../last_deploy.pt@0.50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_ood_hvac import layer_rules  # noqa: E402


def parse(spec: str):
    name, rest = spec.split("=", 1)
    path, _, thr = rest.rpartition("@")
    return name, path, float(thr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=path.pt@threshold (repeat)")
    ap.add_argument("--cache", type=Path, default=ROOT / "datasets" / "ood_hvac_payloads", help="extracted page payloads (*.json)")
    ap.add_argument("--pages", default=None, help="comma-separated page stems (default: every payload in --cache)")
    ap.add_argument("--layer-map", type=Path, default=ROOT / "tools" / "ood_hvac_layers.json")
    ap.add_argument("--clf", type=Path, default=ROOT / "models" / "hvac_faces.joblib")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "runs_ood" / ("objects_" + time.strftime("%Y%m%d_%H%M")))
    a = ap.parse_args()

    from openstroke.geometry import canonicalize_shapes
    from openstroke.hvac_faces import faces_first_hybrid, load_classifier
    from openstroke.infer import Predictor
    from openstroke.objects import assign_objects
    from openstroke.sources import load_payload

    clf = load_classifier(a.clf)
    layer_map = json.loads(a.layer_map.read_text(encoding="utf-8"))
    files = sorted(a.cache.glob("*.json"))
    if a.pages:
        want = set(a.pages.split(","))
        files = [f for f in files if f.stem in want]
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.model:
        name, path, thr = parse(spec)
        pred = Predictor(path, threads=a.threads, workers=1)
        print(f"== {name}: {path} @ {thr:.2f}", flush=True)
        for f in files:
            t0 = time.time()
            try:
                payload = load_payload(f)
                out = pred.predict_payload(payload, mode=pred.default_mode, tta=1)
                info = out["info"]
                segs, attrs = info["segments"], info["attrs"]
                prob = np.asarray(out["prob"], np.float64)
                L = np.asarray(info["length"], np.float64)
                ops = np.asarray(attrs["op_counts"])
                objects, _, _ = faces_first_hybrid(segs, prob, ops[:, 1] > 0, L, *clf, out.get("group_objects"), thr=thr, attrs=attrs)
                _, inst, _ = assign_objects(segs, objects, prob >= thr, by_edge=True)
            except Exception as e:   # one bad page must not stop the comparison (eval_ood_hvac died silently on 2D.pdf)
                print(f"   {f.stem}: FAILED {type(e).__name__}: {e}", flush=True)
                continue
            r = {"page": f.stem, "model": name, "thr": thr, "obj": len(objects), "sec": round(time.time() - t0, 1)}
            duct_re, ign_re = layer_rules(layer_map, f.stem)
            if duct_re is not None:
                shapes = canonicalize_shapes(payload["shapes"])
                layers = np.array([str(s.get("layer") or "") for s in shapes])
                if len(layers) != len(L):
                    layers = np.asarray(attrs["layer_names"])[np.asarray(attrs["layer_id"])] if "layer_names" in attrs else layers[: len(L)]
                uniq, inv = np.unique(layers, return_inverse=True)
                is_duct = np.array([any(rx.search(u) for rx in duct_re) for u in uniq])[inv]
                is_ign = np.array([any(rx.search(u) for rx in ign_re) for u in uniq])[inv]
                bg = ~is_duct & ~is_ign
                n_o = len(objects)
                m = inst >= 0
                Lo = np.bincount(inst[m], weights=L[m], minlength=n_o)
                Ld = np.bincount(inst[m], weights=(L * is_duct)[m], minlength=n_o)
                Lb = np.bincount(inst[m], weights=(L * bg)[m], minlength=n_o)
                ok = Lo > 0
                duct_o = ok & (Ld >= 0.5 * Lo)
                fp_o = ok & (Lb >= 0.5 * Lo)
                r.update(duct_obj=int(duct_o.sum()), fp_obj=int(fp_o.sum()), fp_pt=float(Lb[fp_o].sum()),
                         duct_R=float(L[m & is_duct].sum() / max(L[is_duct].sum(), 1e-9)))
                fp_sh = m & bg & np.isin(inst, np.flatnonzero(fp_o))
                if fp_sh.any():
                    u2, i2 = np.unique(layers[fp_sh], return_inverse=True)
                    tot = np.bincount(i2, weights=L[fp_sh])
                    r["top_fp_layers"] = [(str(u2[k]), round(float(tot[k]))) for k in np.argsort(-tot)[:3]]
            rows.append(r)
            extra = (f" duct_obj={r['duct_obj']:4d} fp_obj={r['fp_obj']:4d} fp={r['fp_pt']:8,.0f}pt duct_R={r['duct_R']:.3f}"
                     if "duct_obj" in r else "")
            print(f"   {f.stem[:46]:46s} obj={r['obj']:5d}{extra}  [{r['sec']}s]", flush=True)
            for ln, v in r.get("top_fp_layers", []):
                print(f"{'':10s}{v:>9,} pt  {ln[:70]}", flush=True)
    rep = a.out / "report.json"
    rep.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report -> {rep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
