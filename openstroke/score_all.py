"""Raw stroke probabilities of a trained model on every GT page of a dataset (train and val), for tuning post-processing locally (F149).

    openstroke scores model=runs/e114/fold0/best.pt data=/content/os28/e8            -> <model dir>/all_scores.npz

The npz has the layout of ``val_scores.npz`` (``<stem>`` float16 probabilities of the page's kept tokens, ``<stem>__index`` their
shape ids) plus ``__meta`` (JSON: each page's fold and split as the run saw it, the run's val fold, threshold, TTA). Same windows,
stride as the run's final val. Train pages were seen by the model: their
scores are optimistic and serve only to fit post-processing; conclusions stay on the val pages.
"""
from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def score_all(model: Path, data: Path, out: Path | None = None, folds: Path | None = None, cache: Path | None = None,
              tta: int | None = None, batch: int | None = None, device: str = "auto", limit: int | None = None, viewer: bool = False,
              split: str = "all", log=print, *, stroke_dtype=np.float16) -> Path:
    """Each page is saved to ``<out>.parts/<stem>.npz`` as soon as it is scored (a stopped run continues from there; parts of another
    TTA are rescored) and the parts are joined into ``out`` at the end. Only the fully labelled GT pages by default; ``viewer=True`` adds the
    Viewer pages (partial "Labels V1" labels), after the GT pages. ``limit``: first N pages only."""
    import torch

    from .data import load_page
    from .engine.trainer import predict_page
    from .folds import load as load_folds, resolve
    from .models import canonical_arch, from_config, load_weights

    ck = torch.load(model, map_location="cpu", weights_only=False)
    a = ck.get("args") or {}
    run_folds = Path(a["folds"]).name if a.get("folds") else "folds.json"
    folds = Path(folds) if folds else data / run_folds
    entries, _ = resolve(json.loads((data / "manifest.json").read_text(encoding="utf-8")), load_folds(folds))
    modes = str(a.get("modes", "all"))
    if modes not in ("all", "both"):
        keep = {m.strip() for m in modes.split(",") if m.strip()}
        entries = [e for e in entries if e[2] in keep]
    cache = Path(cache) if cache else data.parent / "cache"
    from . import gpu

    dev = gpu.resolve_device(device)
    gpu.configure(dev, train=False)
    amp_dtype = gpu.amp_dtype(dev) if a.get("amp", True) else None   # bf16 where native, fp16 (inf / NaN -> fp32) on Turing
    m = from_config(ck["config"], weights_follow=True)
    from .ribbon import resolve as _ribbon_resolve, set_enabled as _ribbon_set

    _ribbon_set(_ribbon_resolve(ck["config"]))   # F279: read pages exactly as the checkpoint was trained
    load_weights(m, (ck.get("ema") or {}).get("module") or ck["model"])   # best.pt: EMA weights; last.pt: its "ema" entry (the scored ones)
    m.to(dev).eval().requires_grad_(False)
    tta = int(tta or ck.get("tta") or 1)
    batch = int(batch or a.get("val_batch") or 2)
    window = int(a.get("window", 65536))
    no_layers = bool(a.get("no_layers", False))
    graph = (bool(a.get("relations", 0)) or canonical_arch(a.get("arch")) == "openstroke4" or bool(ck["config"].get("rel_attn", 0))
             or bool(ck["config"].get("edge_head")))
    if ck["config"].get("continuation"):
        graph = "continuation"
    elif ck["config"].get("facing_edges"):
        graph = "facing"
    elif ck["config"].get("contact_links"):   # OpenStroke53 (F289)
        graph = "contact"
    out = Path(out) if out else Path(model).with_name("all_scores.npz")
    fold_arg = str(a.get("fold", "0"))
    val_folds = ({int(f) for _, f, _ in entries if f >= 0} if fold_arg == "all" else {int(x) for x in fold_arg.split(",")})
    val_fold = sorted(val_folds)[0] if len(val_folds) == 1 else None
    arrays, meta = {}, {"model": str(model), "data": str(data), "folds": folds.name, "val_fold": val_fold,
                        "threshold": ck.get("threshold"), "tta": tta, "window": window, "pages": {}}
    if ck["config"].get("obj_class_names"):
        meta["obj_class_names"] = list(ck["config"]["obj_class_names"])
    entries = sorted((e for e in entries if viewer or not e[0].startswith("vw_")), key=lambda e: e[0].startswith("vw_"))
    if split != "all":   # only the run's val pages (or only its train pages)
        entries = [e for e in entries if (e[1] in val_folds) == (split == "val")]
    entries = entries[:limit]
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    from .engine.poly_pool import PolyPool, keep_links

    t0 = time.time()
    pool = PolyPool()
    reader, writer = ThreadPoolExecutor(1), ThreadPoolExecutor(1)   # the next page is read, and finished ones written, behind the model
    writes = []

    def read(k):
        stem, _, mode = entries[k]
        if k >= len(entries) or (parts / f"{stem}.npz").exists():
            return None
        q = load_page(data, stem, mode, cache, graph=graph, no_layers=no_layers, pieces=getattr(m, "piece", None) is not None)
        q.npz_path = str(data / f"{stem}.npz")
        return q

    def write(f, **kw):
        tmp = f.with_name(f.name + ".tmp.npz")
        np.savez(tmp, **kw)
        tmp.replace(f)

    def settle(n_left: int) -> None:
        """Finish pages in order until ``n_left`` wait for their polygons."""
        while len(waiting) > n_left:
            i, stem, split_, p, sc, op, h, e, job, extra, t1 = waiting.popleft()
            if job is not None or use_poly_v68:
                objs = pool.finish(job, m, p, sc, op, h, e, dev)["objects"]
                arrays[f"{stem}__v68_objs"] = extra["v68_objs"] = np.frombuffer(json.dumps(objs, ensure_ascii=False).encode("utf-8"), np.uint8)
            writes.append(writer.submit(write, parts / f"{stem}.npz", score=arrays[stem], index=p.index, tta=tta, graph=str(graph), **extra))
            log(f"[{i + 1}/{len(entries)}] {stem} {split_} {len(p)} shapes ({time.time() - t0:.0f}s)")

    waiting: deque = deque()
    ahead = None
    for i, (stem, fold, mode) in enumerate(entries):
        page_split = "val" if fold in val_folds else "train"
        f = parts / f"{stem}.npz"
        use_group = getattr(m, "group_head", None) is not None
        use_edge = (
            getattr(m, "edge_mlp", None) is not None
            or getattr(m, "obj_refiner_v61", None) is not None
            or getattr(m, "obj_refiner_v62", None) is not None
            or getattr(m, "obj_refiner_v63", None) is not None
            or getattr(m, "obj_refiner_v64", None) is not None
            or getattr(m, "obj_refiner_v65", None) is not None
            or getattr(m, "obj_refiner_v66", None) is not None
            or getattr(m, "obj_refiner_v67", None) is not None
        )
        use_obj_v67 = getattr(m, "obj_refiner_v67", None) is not None and int(getattr(m, "obj_classes", 0)) >= 2
        use_poly_v68 = (
            getattr(m, "poly_head_v68", None) is not None
            or getattr(m, "poly_head_v69", None) is not None
        )
        use_cls = int(getattr(m, "stroke_classes", 1)) > 1
        if f.exists():
            with np.load(f) as z:
                cls_ok = (not use_cls) or ("cls_prob" in z.files)
                edge_ok = (not use_edge) or ("eij" in z.files and "elog" in z.files)
                grp_ok = (not use_group) or ("ginst" in z.files and "gcids" in z.files and "gcprobs" in z.files)
                oprob_ok = (not use_obj_v67) or ("oprob" in z.files)
                p68_ok = (not use_poly_v68) or ("v68_objs" in z.files)
                if (z["score"].dtype == stroke_dtype and int(z["tta"]) == tta and cls_ok and edge_ok and grp_ok and oprob_ok and p68_ok
                        and ("graph" not in z.files and graph != "continuation"
                             or "graph" in z.files and str(z["graph"]) == str(graph))):
                    arrays[stem], arrays[f"{stem}__index"] = z["score"], z["index"]
                    for opt_k in ("oprob", "eij", "elog", "cls_prob", "ginst", "gcids", "gcprobs", "v68_objs"):
                        if opt_k in z.files:
                            arrays[f"{stem}__{opt_k}"] = z[opt_k]
                    meta["pages"][stem] = {"fold": int(fold), "split": page_split, "mode": mode, "shapes": int(len(z["index"]))}
                    continue
        p = ahead[1].result() if ahead is not None and ahead[0] == i else None
        if p is None:
            p = load_page(data, stem, mode, cache, graph=graph, no_layers=no_layers, pieces=getattr(m, "piece", None) is not None)
            p.npz_path = str(data / f"{stem}.npz")
        ahead = (i + 1, reader.submit(read, i + 1)) if i + 1 < len(entries) else None
        t1 = time.time()
        pc_out = [] if (getattr(m, "obj_mlp", None) is not None or use_obj_v67) else None
        e_out = [] if use_edge else None
        g_out = [] if use_group else None
        c_out = [] if use_cls else None
        h_out = [] if use_poly_v68 else None
        with torch.no_grad():
            sc = predict_page(m, p, window, dev, batch, tta, amp_dtype, obj_out=pc_out, edge_out=e_out,
                              group_out=g_out, cls_out=c_out, h_out=h_out)
        arrays[stem] = sc.astype(stroke_dtype)
        arrays[f"{stem}__index"] = p.index
        extra = {}
        if pc_out:   # OpenStroke29 / OpenStroke67: per-stroke class probabilities, same pass and views as the stroke scores
            if use_obj_v67:
                arrays[f"{stem}__oprob"] = extra["oprob"] = pc_out[0].astype(np.float16)
            else:
                from .objects import N_CLASSES
                c = min(int(pc_out[0].shape[1]), N_CLASSES)
                op = np.zeros((len(pc_out[0]), N_CLASSES), np.float16)
                op[:, :c] = pc_out[0][:, :c].astype(np.float16)
                arrays[f"{stem}__oprob"] = extra["oprob"] = op
        if e_out:   # OpenStroke30 / F169: same-object logit per linked stroke pair (payload shape ids)
            e_k, z_k = keep_links(sc, *e_out[0])   # the file keeps the links of candidate strokes; everything below uses all of them
            arrays[f"{stem}__eij"] = extra["eij"] = p.index[e_k].astype(np.int32)
            arrays[f"{stem}__elog"] = extra["elog"] = z_k.astype(np.float16)
        if c_out:   # OpenStroke46: multi-class FIRE stroke probabilities (other, main, branch)
            arrays[f"{stem}__cls_prob"] = extra["cls_prob"] = c_out[0].astype(np.float16)
        if g_out:   # OpenStroke41+: GroupClsHead cluster ids & 8-class probabilities for LIVE HVAC postproc
            from .stroke_groups import stroke_instances

            thr_g = float(ck.get("threshold") or 0.5)
            inst_g = stroke_instances(sc, thr_g, e_out[0][0], e_out[0][1]) if (e_out and len(e_out[0][0])) else np.where(sc >= thr_g, np.arange(len(sc), dtype=np.int64), -1)
            cids_g, cprobs_g = m.group_head.classify_page_clusters(
                g_out[0][0], p, sc, thr_g, e_out[0] if e_out else None, inst_g, dev,
            )
            arrays[f"{stem}__ginst"] = extra["ginst"] = inst_g.astype(np.int32)
            arrays[f"{stem}__gcids"] = extra["gcids"] = cids_g.astype(np.int32)
            arrays[f"{stem}__gcprobs"] = extra["gcprobs"] = cprobs_g.astype(np.float16)
        meta["pages"][stem] = {"fold": int(fold), "split": page_split, "mode": mode, "shapes": int(len(p))}
        esc = e_out[0] if e_out else None
        waiting.append((i, stem, page_split, p, sc, pc_out[0] if pc_out else None, h_out[0] if h_out else None, esc,
                        pool.submit(m, p, sc, esc) if use_poly_v68 else None, extra, t1))
        settle(2 * pool.workers if use_poly_v68 and pool.workers > 1 else 0)
    settle(0)
    for w in writes:
        w.result()
    reader.shutdown()
    writer.shutdown()
    pool.close()
    arrays["__meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)
    np.savez_compressed(out, **arrays)
    log(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(entries)} pages, TTA x{tta}, {time.time() - t0:.0f}s)")
    return out


def read_meta(z) -> dict:
    return json.loads(bytes(np.asarray(z["__meta"], np.uint8)).decode("utf-8"))
