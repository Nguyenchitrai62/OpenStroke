"""Command line: ``py -3.12 -m openstroke <command>``.

Commands:
  build-e0   GT + payload -> datasets/e0/*.npz + manifest.json (reads AI_Takeoff read-only)
  qa-e0      manifest.json -> research/E0_QA.md
  folds-propose  draft datasets/e0/folds_proposal.json (the user confirms it; AGENTS.md 3.4)
  baseline-layer E1.1 layer-selection ceiling (numpy, local)
  baseline-gbdt  E1.3 gradient boosting on hand features (needs scikit-learn; Colab)
  train      model v1 cross-validation (needs torch)
  bench      time one training step + peak GPU memory for batch / window choices
  pack       zip E0 data (npz + manifest + folds) for Colab
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .sources import DEFAULT_AI_TAKEOFF_BE


_KV = re.compile(r"^([A-Za-z_][\w-]*)=(.*)$")
_FALSE = ("false", "0", "no", "off")
_TRUE = ("true", "1", "yes", "on")
#: key=value names whose boolean form is a ``--no-...`` / ``--...`` switch
_SWITCHES = {"layer-pool": ("--no-layer-pool", None), "exist-ok": (None, "--exist-ok"), "viewer": (None, "--viewer")}


def yolo_args(argv: list[str]) -> list[str]:
    """YOLO / OpenOBB style ``key=value`` -> ``--key value``, so both spellings work:

    ``openstroke train data=e0 epochs=30 layer_pool=false`` == ``openstroke train --data e0 --epochs 30 --no-layer-pool``
    """

    out: list[str] = []
    for tok in argv:
        m = _KV.match(tok)
        if not m or tok.startswith("-"):
            out.append(tok)
            continue
        key, val = m.group(1).replace("_", "-"), m.group(2)
        low = val.lower()
        if key in _SWITCHES:
            off, on = _SWITCHES[key]
            flag = off if low in _FALSE else on if low in _TRUE else None
            if flag is None and low not in _FALSE + _TRUE:
                raise SystemExit(f"{key}={val}: expected true or false")
            if flag:
                out.append(flag)
            continue
        out += [f"--{key}", val]
    return out


def main(argv: list[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in[:1] == ["obb"]:  # version B (docs/OPENSTROKE8.md): the OpenOBB-based detector with vectors, its own YOLO-style CLI
        from .obb.cli import main as obb_main

        return obb_main(args_in[1:]) or 0
    ap = argparse.ArgumentParser(prog="openstroke")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-e0", help="build the E0 dataset")
    b.add_argument("--ai-takeoff-be", type=Path, default=DEFAULT_AI_TAKEOFF_BE)
    b.add_argument("--out", type=Path, default=Path("datasets/e0"))
    b.add_argument("--only", nargs="*", help="stems or document ids to build (debug); the manifest then lists only these")
    b.add_argument("--payloads", type=Path, nargs="*", default=[Path("datasets/payloads")],
                   help="extra payload folders (tools/make_payloads.py) used when AI_Takeoff has no cached page")
    g = sub.add_parser("build-graph", help="shape link graph (endpoint / dash gap / tee) of every page -> <stem>.graph.*.npz")
    g.add_argument("--data", type=Path, default=Path("datasets/e2"))
    ps = sub.add_parser("build-pseudo", help="pages labelled from AI_Takeoff pipeline output (pseudo labels)")
    ps.add_argument("--ai-takeoff-be", type=Path, default=DEFAULT_AI_TAKEOFF_BE)
    ps.add_argument("--pages", type=Path, default=Path("datasets/pseudo_pages.json"))
    ps.add_argument("--out", type=Path, default=Path("datasets/pseudo1"))
    ps.add_argument("--payloads", type=Path, nargs="*", default=[Path("datasets/payloads")])
    ul = sub.add_parser("build-unlabeled", help="npz for unlabeled pages (tools/make_unlabeled.py payloads), pretraining only")
    ul.add_argument("--payloads", type=Path, default=Path("datasets/unlabeled/payloads"))
    ul.add_argument("--out", type=Path, default=Path("datasets/unlabeled"))
    rl = sub.add_parser("relabel-v3", help="copy a dataset with labels v3 (strokes that make up a GT object)")
    rl.add_argument("data", type=Path)
    rl.add_argument("out", type=Path)
    rl.add_argument("--ai-takeoff-be", type=Path, default=Path(r"F:\Source_code\AI_Takeoff\BE"))
    rl.add_argument("--workers", type=int, default=4)
    ob = sub.add_parser("build-objects", help="E62: copy a dataset with the HVAC object class / index / centre of every pipe shape")
    ob.add_argument("data", type=Path)
    ob.add_argument("out", type=Path)
    ob.add_argument("--ai-takeoff-be", type=Path, default=Path(r"F:\Source_code\AI_Takeoff\BE"))
    ob.add_argument("--workers", type=int, default=3)
    ac = sub.add_parser("add-classes", help="OpenStroke29: copy a stroke dataset with the HVAC class of every labelled stroke (from GT object JSONs)")
    ac.add_argument("--data", type=Path, required=True, help="source dataset (e.g. e8)")
    ac.add_argument("--objects", type=Path, required=True, help="folder of <stem>.json GT objects (gt/ of the 203-page score pack)")
    ac.add_argument("--out", type=Path, required=True)
    ac.add_argument("--general", default="true", help="the 6 classes Duct / Elbow / Elbow vuông / Reducer / Chân rẽ / Tee (default); false: all GT names")
    mg = sub.add_parser("merge-data", help="merge dataset folders (e.g. e2 + pseudo1) into one")
    mg.add_argument("--parts", type=Path, nargs="+", required=True)
    mg.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("qa-e0", help="write the E0 QA report")
    q.add_argument("--manifest", type=Path, default=Path("datasets/e0/manifest.json"))
    q.add_argument("--out", type=Path, default=Path("research/E0_QA.md"))
    f = sub.add_parser("folds-propose", help="draft a fold file grouped by PDF")
    f.add_argument("--data", type=Path, default=Path("datasets/e0"))
    f.add_argument("--k", type=int, default=5)
    f.add_argument("--out", type=Path, default=Path("datasets/e0/folds_proposal.json"))
    bl = sub.add_parser("baseline-layer", help="E1.1 layer-selection ceiling")
    bl.add_argument("--data", type=Path, default=Path("datasets/e0"))
    bl.add_argument("--folds", type=Path, default=Path("datasets/e0/folds_proposal.json"))
    bl.add_argument("--out", type=Path, default=Path("runs/e1_layer_ceiling.json"))
    bg = sub.add_parser("baseline-gbdt", help="E1.3 gradient boosting baseline")
    bg.add_argument("--data", type=Path, default=Path("datasets/e0"))
    bg.add_argument("--folds", type=Path, default=Path("datasets/e0/folds.json"))
    bg.add_argument("--out", type=Path, default=Path("runs/e1_gbdt"))
    bg.add_argument("--cache", type=Path, default=None)
    bg.add_argument("--max-train", type=int, default=3_000_000)
    tr = sub.add_parser("train", help="train model v1 (cross-validation by PDF)")
    from .train import add_args

    add_args(tr)
    pr = sub.add_parser("predict", help="raw vector inference on payload .json/.json.gz files or folders (OpenOBB-style, no mode needed)")
    pr.add_argument("--model", required=True, help="checkpoint .pt (training or stripped deploy checkpoint)")
    pr.add_argument("--source", required=True, help="payload .json/.json.gz file, folder, or glob")
    pr.add_argument("--tta", type=int, default=1, help="dihedral TTA views (1 = fastest, 8 = val protocol)")
    pr.add_argument("--batch", type=int, default=None, help="windows per GPU batch (default: 4 on CUDA, 1 on CPU)")
    pr.add_argument("--device", default="auto", help="auto | cpu | cuda | 0")
    pr.add_argument("--threads", type=int, default=None)
    pr.add_argument("--compile", default="false", help="torch.compile mode on GPU (true | false | reduce-overhead ...)")
    pr.add_argument("--include-groups", default="true", help="run GroupClsHead cluster outputs when available")
    pr.add_argument("--include-edges", default="true", help="return same-object edge probabilities when available")
    pr.add_argument("--save", default="false", help="save raw .npz predictions per page")
    pr.add_argument("--save-json", default="false", help="save raw .json predictions per page")
    pr.add_argument("--project", default="runs/predict")
    pr.add_argument("--name", default="predict")
    pr.add_argument("--exist-ok", action="store_true")
    pr.add_argument("--verbose", default="true")
    st = sub.add_parser("strip", help="create a lightweight deploy checkpoint (EMA weights only, no paths/args, optional fp16)")
    st.add_argument("--model", required=True, help="source training checkpoint .pt")
    st.add_argument("--out", default=None, help="output path (default: <stem>_deploy.pt)")
    st.add_argument("--half", default="false", help="store float weights in fp16 (~50% smaller file)")
    pf = sub.add_parser("profile", help="measure preprocess / model inference latency (OpenOBB-style)")
    pf.add_argument("--model", required=True, help="checkpoint .pt")
    pf.add_argument("--source", default=None, help="optional payload .json/.json.gz file (default: synthetic 50k CAD shapes)")
    pf.add_argument("--shapes", type=int, default=50000, help="synthetic CAD shape count when --source is omitted")
    pf.add_argument("--tta", type=int, default=1)
    pf.add_argument("--batch", type=int, default=None)
    pf.add_argument("--device", default="auto")
    pf.add_argument("--threads", type=int, default=None)
    pf.add_argument("--compile", default="false")
    pf.add_argument("--include-groups", default="true")
    bn = sub.add_parser("bench", help="time a training step and peak GPU memory (synthetic data)")
    bn.add_argument("--model", default="openstroke2")
    bn.add_argument("--batch", default="4", help="comma-separated, e.g. 4,8,16")
    bn.add_argument("--window", default="65536", help="comma-separated")
    bn.add_argument("--iters", type=int, default=5)
    bn.add_argument("--device", default="auto")
    bn.add_argument("--dims", default="64,96,128,192,256")
    bn.add_argument("--enc-depths", default="2,2,2,4,2")
    bn.add_argument("--dec-depths", default="1,1,1,1")
    bn.add_argument("--patch", type=int, default=1024)
    bn.add_argument("--data", type=Path, default=None,
                    help="real pages (e.g. /content/dataset_local/e2): time CPU vs GPU batch building and each model step")
    ca = sub.add_parser("calibrate", help="pick a run's post-processing parameters on its val scores -> <run>/postprocess.json")
    ca.add_argument("run", type=Path)
    ca.add_argument("--data", type=Path, default=Path("datasets/e3"))
    ca.add_argument("--objects", type=Path, default=None, help="HVAC logic output, <objects>/<stem>/<run>_union0.1.json; without it HVAC keeps the defaults")
    sc = sub.add_parser("scores", help="raw stroke probabilities of a run's best.pt on every GT page of a dataset -> all_scores.npz")
    sc.add_argument("--model", type=Path, required=True)
    sc.add_argument("--data", type=Path, required=True)
    sc.add_argument("--out", type=Path, default=None)
    sc.add_argument("--folds", type=Path, default=None, help="default: the run's own fold file inside data")
    sc.add_argument("--cache", type=Path, default=None, help="default: <data>/../cache (the run's feature cache)")
    sc.add_argument("--tta", type=int, default=None, help="default: the run's final-val TTA")
    sc.add_argument("--batch", type=int, default=None)
    sc.add_argument("--device", default="auto")
    sc.add_argument("--limit", type=int, default=None, help="first N pages only (GT pages come first)")
    sc.add_argument("--viewer", action="store_true", help="also the Viewer pages (partial labels); default: the GT pages only")
    sc.add_argument("--split", default="all", help="all | val (only the run's val pages) | train")
    pilot = sub.add_parser("e133", help="prepare, train, and evaluate the OpenStroke35 E133 pilot")
    pilot.add_argument("--data", type=Path, default=Path("/content/os34/e12"), help="unpacked original e12")
    pilot.add_argument("--drive", type=Path, default=Path("/content/drive/MyDrive"))
    pilot.add_argument("--project", type=Path, default=None, help="default: <drive>/Train/OpenStroke35")
    pilot.add_argument("--name", default="e133_regions_pred")
    pilot.add_argument("--epochs", type=int, default=10)
    pk = sub.add_parser("pack", help="zip E0 data for Colab")
    pk.add_argument("--data", type=Path, default=Path("datasets/e0"))
    pk.add_argument("--folds", type=Path, default=Path("datasets/e0/folds_proposal.json"))
    pk.add_argument("--out", type=Path, default=Path("datasets/openstroke_e0_colab.zip"))
    pk.add_argument("--extra-folds", type=Path, nargs="*", default=[], help="more fold files, zipped under their names")
    argv = list(sys.argv[1:] if argv is None else argv)
    conv = argv[:1] + yolo_args(argv[1:])
    args = ap.parse_args(conv)
    if args.cmd == "train":   # which options the command line really set (the rest may come from the checkpoint)
        opts = tr._option_string_actions
        args._explicit = sorted({opts[t.split("=", 1)[0]].dest for t in conv[1:] if t.startswith("--") and t.split("=", 1)[0] in opts})
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "build-e0":
        from .build import build_all

        m = build_all(args.ai_takeoff_be, args.out, only=set(args.only) if args.only else None,
                      log=lambda s: print(s, flush=True), payload_dirs=tuple(args.payloads))
        ok = sum(r["status"] == "ok" for r in m["records"])
        print(f"wrote {args.out / 'manifest.json'}: {ok}/{len(m['records'])} GT pages ok, "
              f"{len(m['physical_pages'])} physical pages")
        return 0 if ok == len(m["records"]) else 1
    if args.cmd == "scores":
        from .score_all import score_all

        score_all(args.model, args.data, args.out, args.folds, args.cache, args.tta, args.batch, args.device, args.limit, args.viewer, args.split,
                  log=lambda s: print(s, flush=True))
        return 0
    if args.cmd == "calibrate":
        from .calibrate import calibrate

        calibrate(args.run, args.data, args.objects, log=lambda s: print(s, flush=True))
        return 0
    if args.cmd == "qa-e0":
        from .qa import write_report

        write_report(args.manifest, args.out)
        print(f"wrote {args.out}")
        return 0
    if args.cmd == "folds-propose":
        import json

        from .folds import propose

        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        args.out.write_text(json.dumps(propose(manifest, args.k), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.out} (status: proposal)")
        return 0
    if args.cmd == "build-pseudo":
        from .build import build_pseudo

        m = build_pseudo(args.ai_takeoff_be, args.pages, args.out, log=lambda s: print(s, flush=True),
                         payload_dirs=tuple(args.payloads))
        ok = sum(r["status"] == "ok" for r in m["records"])
        print(f"wrote {args.out / 'manifest.json'}: {ok}/{len(m['records'])} pseudo pages ok")
        return 0
    if args.cmd == "build-unlabeled":
        from .build import build_unlabeled

        m = build_unlabeled(args.payloads, args.out, log=lambda s: print(s, flush=True))
        ok = sum(r["status"] == "ok" for r in m["records"])
        print(f"wrote {args.out / 'manifest.json'}: {ok}/{len(m['records'])} unlabeled pages ok")
        return 0
    if args.cmd == "relabel-v3":
        from .relabel import relabel_dataset

        relabel_dataset(args.data, args.out, args.ai_takeoff_be, args.workers, log=lambda x: print(x, flush=True))
        return 0
    if args.cmd == "build-objects":
        from .objects import object_dataset

        object_dataset(args.data, args.out, args.ai_takeoff_be, args.workers, log=lambda x: print(x, flush=True))
        return 0
    if args.cmd == "add-classes":
        from .objects import add_classes

        add_classes(args.data, args.objects, args.out, log=lambda x: print(x, flush=True),
                    general=str(args.general).lower() in ("1", "true", "yes"))
        return 0
    if args.cmd == "merge-data":
        from .build import merge_datasets

        m = merge_datasets(list(args.parts), args.out, log=lambda s: print(s, flush=True))
        print(f"wrote {args.out / 'manifest.json'}: {len(m['records'])} records")
        return 0
    if args.cmd == "build-graph":
        import json as _json
        import time as _time

        from .graph import GRAPH_VERSION, load_or_build

        recs = [r for r in _json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["records"] if r["status"] == "ok"]
        for i, r in enumerate(recs, 1):
            t0 = _time.time()
            lg = r.get("mode") == "plumbing"
            e, k = load_or_build(args.data / r["npz"], long_gap=lg)
            vtag = GRAPH_VERSION + ("p1" if lg else "")
            print(f"[{i}/{len(recs)}] {r['stem']} {len(e)} links ({vtag}) {_time.time() - t0:.1f}s", flush=True)
        return 0
    if args.cmd == "baseline-layer":
        import json

        from .baseline import layer_ceiling
        from .folds import load, resolve

        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        entries, warn = resolve(manifest, load(args.folds))
        for w in warn:
            print("WARNING:", w)
        res = layer_ceiling(args.data, [s for s, _, _ in entries])
        modes = {s: m for s, _, m in entries}
        for p in res["pages"]:
            print(f"{p['stem']} {modes[p['stem']]}: layers {p['chosen_layers']}/{p['layers']} R {p['recall']:.3f} "
                  f"P {p['precision']:.3f} F2 {p['f2']:.3f}")
        print(f"ALL: R {res['all']['recall']:.3f} P {res['all']['precision']:.3f} F2 {res['all']['f2']:.3f}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0
    if args.cmd == "baseline-gbdt":
        from .baseline import gbdt

        gbdt(args.data, args.folds, args.out, cache=args.cache, max_train=args.max_train)
        return 0
    if args.cmd == "e133":
        from .matched_proposals import run_pilot

        return run_pilot(args.data, args.drive, args.project, args.name, args.epochs)
    if args.cmd == "train":
        from .train import main_train

        return main_train(args)
    if args.cmd == "predict":
        from .infer import OpenStroke

        _b = lambda v: str(v).strip().lower() in ("1", "true", "yes", "on")  # noqa: E731
        comp = args.compile if str(args.compile).strip().lower() not in ("0", "false", "no", "off", "") else False
        m = OpenStroke(args.model, device=args.device, batch=args.batch, threads=args.threads, compile=comp)
        m.predict(
            args.source,
            tta=args.tta,
            include_groups=_b(args.include_groups),
            include_edges=_b(args.include_edges),
            save=_b(args.save),
            save_json=_b(args.save_json),
            project=args.project,
            name=args.name,
            exist_ok=bool(args.exist_ok),
            verbose=_b(args.verbose),
        )
        return 0
    if args.cmd == "strip":
        from .strip import strip

        half = str(args.half).strip().lower() in ("1", "true", "yes", "on")
        strip(args.model, out=args.out, half=half)
        return 0
    if args.cmd == "profile":
        import numpy as np

        from .infer import OpenStroke

        _b = lambda v: str(v).strip().lower() in ("1", "true", "yes", "on")  # noqa: E731
        comp = args.compile if str(args.compile).strip().lower() not in ("0", "false", "no", "off", "") else False
        m = OpenStroke(args.model, device=args.device, batch=args.batch, threads=args.threads, compile=comp)
        m.info(verbose=True)
        w_ms = m.warmup()
        print(f"warmup: {w_ms:.1f}ms")
        if args.source:
            src = args.source
        else:
            rng = np.random.default_rng(0)
            n = int(args.shapes)
            x0, y0 = rng.uniform(0, 2000, n), rng.uniform(0, 1400, n)
            dx, dy = rng.uniform(-25, 25, n), rng.uniform(-25, 25, n)
            src = {
                "shapes": [
                    {"items": [["l", [float(a), float(b)], [float(a + c), float(b + d)]]], "type": "s",
                     "color": [0.0, 0.0, 0.0], "width": 0.35, "layer": "0"}
                    for a, b, c, d in zip(x0, y0, dx, dy)
                ],
                "document_metadata": {"page_width": 2000.0, "page_height": 1400.0},
            }
        m.predict(src, tta=args.tta, include_groups=_b(args.include_groups), verbose=True)
        return 0
    if args.cmd == "bench":
        from .bench import bench, bench_real

        ints = lambda v: [int(x) for x in str(v).split(",")]  # noqa: E731
        if args.data:
            bench_real(args.data, [m.strip() for m in args.model.split(",")], batch=ints(args.batch)[0],
                       window=ints(args.window)[0], iters=args.iters, device=args.device)
            return 0
        cfg = {} if args.model == "openstroke1" else dict(dims=ints(args.dims), enc_depths=ints(args.enc_depths),
                                                          dec_depths=ints(args.dec_depths), patch=args.patch)
        bench(args.model, ints(args.batch), ints(args.window), iters=args.iters, device=args.device, **cfg)
        return 0
    if args.cmd == "pack":
        from .pack import pack

        out = pack(args.data, args.folds, args.out, extra_folds=args.extra_folds)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
