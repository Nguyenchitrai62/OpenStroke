"""Decode an OpenStroke model run (directory or multi-part Google Drive ZIPs) and publish it into AI_Takeoff's integrated OpenStroke Debug viewer.

Stores pre-computed RAW strokes (quantized uint16 + prob + class + GT mask), RAW ``same_obj``
clusters (``mobj``), Post-processing outputs (FIRE/PLUMBING lines+fittings, HVAC polygons +
``micro_stages``), and exact length-weighted metrics in AI_Takeoff via:
  - ``PUT /api/openstroke-debug/runs/{run_id}/pages/{stem}`` (pre-gzipped)
  - ``PUT /api/openstroke-debug/runs/{run_id}`` (manifest + summary)

Or directly into ``<data_dir>/openstroke_reviews/<run_id>/`` with ``--direct-data-dir`` when the
local server has not yet restarted. Never modifies AI_Takeoff SQLite, ``jobs``, ``user_pages``,
or ``ground_truths``.

Examples:
    # Publish multi-part FIRE ZIPs from Downloads directly to local AI_Takeoff:
    py -3.12 tools/publish_openstroke_review.py ^
        --run "F:\\Downloads\\e183_os63_line_fire3_v9_manual-*.zip" ^
        --mode fire --url http://127.0.0.1:8001

    # Publish multi-part HVAC ZIPs (including micro_2m post-processing & micro_stages):
    py -3.12 tools/publish_openstroke_review.py ^
        --run "F:\\Downloads\\e183_os63_poly_hvac_v10-*.zip" ^
        --mode hvac --url http://127.0.0.1:8001

    # Publish an extracted PLUMBING v7 run folder:
    py -3.12 tools/publish_openstroke_review.py ^
        --run "F:\\Downloads\\e184_os63_line_plumbing_v7" ^
        --mode plumbing --dataset datasets/plumbing_v7 --url http://127.0.0.1:8001
"""
from __future__ import annotations

import argparse
import base64
import glob
import gzip
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openstroke.relabel import page_segments_of  # noqa: E402

DEFAULT_DATASETS: dict[str, Path] = {
    "hvac": ROOT / "datasets" / "e13_v10_verified",
    "fire": ROOT / "datasets" / "fire_3cls_v9_manual",
    "plumbing": ROOT / "datasets" / "plumbing_v7",
}

DEFAULT_CLASS_NAMES: dict[str, list[str]] = {
    "hvac": ["other", "hvac"],
    "fire": ["other", "main", "branch"],
    "plumbing": ["other", "plumbing"],
}

ATTR_KEYS = (
    "layer_id",
    "layer_names",
    "type_code",
    "stroke_rgb",
    "fill_rgb",
    "width",
    "stroke_opacity",
    "fill_opacity",
    "close_path",
    "even_odd",
    "dashed",
    "seqno",
    "op_counts",
    "bbox",
)

SCHEMA_RUN = "openstroke-review/1"
SCHEMA_PAGE = "openstroke-review-page/1"


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_run_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip()).strip("._-")
    if not cleaned:
        cleaned = "openstroke_run"
    return cleaned[:96]


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Run Source Reader (supports extracted dir, single .zip, or multi-part .zips)
# ---------------------------------------------------------------------------

class RunSource:
    """Unified streaming reader over an OpenStroke run directory or multi-part ZIP archive(s)."""

    def __init__(self, inputs: list[str]) -> None:
        self.dirs: list[Path] = []
        self.zips: list[Path] = []
        for spec in inputs:
            expanded = glob.glob(spec)
            targets = [Path(p) for p in sorted(expanded)] if expanded else [Path(spec)]
            for p in targets:
                if p.is_dir():
                    self.dirs.append(p)
                elif p.is_file() and p.suffix.lower() == ".zip":
                    self.zips.append(p)
                else:
                    raise FileNotFoundError(f"Run input not found or unsupported: {p}")
        if not self.dirs and not self.zips:
            raise ValueError("No valid run directories or .zip files found.")

        self.args: dict[str, Any] = {}
        self.summary: dict[str, Any] = {}
        self.fold_result: dict[str, Any] = {}
        # stem -> ("dir", Path) | ("zip", Path, member_name)
        self.parts_map: dict[str, tuple[Any, ...]] = {}
        # fallback monolith npz: ("dir", Path) | ("zip", Path, member_name)
        self.all_scores_loc: tuple[Any, ...] | None = None
        self.val_scores_loc: tuple[Any, ...] | None = None
        self._monolith_cache: dict[str, dict[str, np.ndarray]] | None = None
        self.inferred_name: str = ""
        self._scan()

    def _scan(self) -> None:
        for d in self.dirs:
            if not self.inferred_name:
                self.inferred_name = d.name
            for fname, attr in (("args.json", "args"), ("summary.json", "summary")):
                fp = d / fname
                if fp.is_file() and not getattr(self, attr):
                    setattr(self, attr, json.loads(fp.read_text(encoding="utf-8")))
            fr = d / "fold0" / "result.json"
            if fr.is_file() and not self.fold_result:
                self.fold_result = json.loads(fr.read_text(encoding="utf-8"))
            parts_dir = d / "all_scores.npz.parts"
            if parts_dir.is_dir():
                for f in sorted(parts_dir.glob("*.npz")):
                    self.parts_map.setdefault(f.stem, ("dir", f))
            if (d / "all_scores.npz").is_file() and self.all_scores_loc is None:
                self.all_scores_loc = ("dir", d / "all_scores.npz")
            if (d / "val_scores.npz").is_file() and self.val_scores_loc is None:
                self.val_scores_loc = ("dir", d / "val_scores.npz")

        for zp in self.zips:
            with zipfile.ZipFile(zp) as zf:
                for member in zf.namelist():
                    if member.endswith("/"):
                        continue
                    norm = member.replace("\\", "/")
                    if not self.inferred_name and "/" in norm:
                        self.inferred_name = norm.split("/", 1)[0]
                    if norm.endswith("/args.json") or norm == "args.json":
                        if not self.args:
                            self.args = json.loads(zf.read(member).decode("utf-8"))
                    elif norm.endswith("/summary.json") or norm == "summary.json":
                        if not self.summary:
                            self.summary = json.loads(zf.read(member).decode("utf-8"))
                    elif norm.endswith("/fold0/result.json") or norm == "fold0/result.json":
                        if not self.fold_result:
                            self.fold_result = json.loads(zf.read(member).decode("utf-8"))
                    elif "/all_scores.npz.parts/" in norm and norm.endswith(".npz"):
                        stem = Path(norm).stem
                        self.parts_map.setdefault(stem, ("zip", zp, member))
                    elif (norm.endswith("/all_scores.npz") or norm == "all_scores.npz") and self.all_scores_loc is None:
                        self.all_scores_loc = ("zip", zp, member)
                    elif (norm.endswith("/val_scores.npz") or norm == "val_scores.npz") and self.val_scores_loc is None:
                        self.val_scores_loc = ("zip", zp, member)

        if not self.inferred_name:
            first = self.zips[0].stem if self.zips else self.dirs[0].name
            self.inferred_name = re.sub(r"-\d{8}T\d{6}Z-\d+-\d+$", "", first)

    def _load_monolith_once(self) -> dict[str, dict[str, np.ndarray]]:
        if self._monolith_cache is not None:
            return self._monolith_cache
        loc = self.all_scores_loc or self.val_scores_loc
        out: dict[str, dict[str, np.ndarray]] = {}
        if loc is None:
            self._monolith_cache = out
            return out
        print(f"[source] Loading monolithic score archive {loc[1].name}...", flush=True)
        if loc[0] == "dir":
            zf_npz = np.load(loc[1], allow_pickle=False)
        else:
            with zipfile.ZipFile(loc[1]) as zf:
                raw = zf.read(loc[2])
            zf_npz = np.load(io.BytesIO(raw), allow_pickle=False)
        with zf_npz as z:
            for k in z.files:
                if k == "__meta":
                    continue
                if "__" in k:
                    stem, sub = k.rsplit("__", 1)
                    if sub in ("index", "cls_prob", "eij", "elog", "oprob", "ginst", "gcids", "gcprobs"):
                        out.setdefault(stem, {})[sub] = z[k]
                        continue
                out.setdefault(k, {})["score"] = z[k]
        self._monolith_cache = out
        return out

    def available_stems(self) -> list[str]:
        if self.parts_map:
            return sorted(self.parts_map.keys())
        return sorted(self._load_monolith_once().keys())

    def load_page_scores(self, stem: str) -> dict[str, np.ndarray] | None:
        loc = self.parts_map.get(stem)
        if loc is not None:
            if loc[0] == "dir":
                with np.load(loc[1], allow_pickle=False) as z:
                    return {k: z[k] for k in z.files}
            with zipfile.ZipFile(loc[1]) as zf:
                raw = zf.read(loc[2])
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        mono = self._load_monolith_once()
        return mono.get(stem)

    def infer_mode(self) -> str:
        text = " ".join(
            str(x or "")
            for x in (
                self.args.get("model"),
                self.args.get("data"),
                self.args.get("name"),
                self.inferred_name,
            )
        ).lower()
        if "plumb" in text:
            return "plumbing"
        if "fire" in text:
            return "fire"
        if "hvac" in text or "e13" in text or "poly" in text:
            return "hvac"
        return "hvac"

    def infer_dataset_dir(self, mode: str) -> Path:
        raw_data = str(self.args.get("data") or "").strip()
        if raw_data:
            base = Path(raw_data.replace("\\", "/")).name
            cand = ROOT / "datasets" / base
            if cand.is_dir() and (cand / "manifest.json").is_file():
                return cand
        return DEFAULT_DATASETS[mode]

    def infer_threshold(self, mode: str) -> float:
        # F346: 3-class FIRE models run cleanest at 0.50 (argmax) to avoid low-thr FP on negatives.
        if mode == "fire":
            return 0.50
        thr = self.fold_result.get("threshold")
        if thr is not None:
            try:
                val = float(thr)
                if 0.05 <= val <= 0.95:
                    return round(val, 2)
            except (TypeError, ValueError):
                pass
        return 0.50

    def infer_tta(self) -> int:
        if self.parts_map:
            sample = next(iter(self.parts_map.keys()))
            sc = self.load_page_scores(sample)
            if sc and "tta" in sc:
                try:
                    return max(1, int(np.asarray(sc["tta"]).item()))
                except Exception:
                    pass
        try:
            return max(1, int(self.fold_result.get("tta") or 1))
        except Exception:
            return 1


# ---------------------------------------------------------------------------
# Page decoding: RAW + same_obj RAW + Post-processing + Metrics
# ---------------------------------------------------------------------------

def _load_sync_doc_map(mode: str, sync_dir: Path) -> dict[str, dict[str, Any]]:
    idx_path = sync_dir / f"{mode}_index.json"
    if not idx_path.is_file():
        return {}
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        return {str(row["stem"]): row for row in (data.get("pages") or []) if row.get("stem")}
    except Exception:
        return {}


def _load_gt_snapshot(mode: str, ds_dir: Path, stem: str, sync_dir: Path) -> list[dict[str, Any]] | None:
    """Optional compact GT snapshot stored inside page payload as fallback if doc is absent in SQLite."""
    exp = sync_dir / "exported" / mode / f"{stem}.json"
    if exp.is_file():
        try:
            data = json.loads(exp.read_text(encoding="utf-8"))
            if isinstance(data.get("objects"), list):
                return data["objects"]
        except Exception:
            pass
    gt_p = ds_dir / "gt" / f"{stem}.json"
    if gt_p.is_file():
        try:
            raw = json.loads(gt_p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [
                    {
                        "shape_name": o.get("shape_name") or "Duct",
                        "kind": "line" if o.get("shape_name") == "Duct" else "fitting",
                        "closed": True,
                        "vertices": o.get("vertices") or [],
                    }
                    for o in raw
                    if len(o.get("vertices") or []) >= 3
                ]
            if isinstance(raw, dict):
                objs = []
                for ln in raw.get("lines") or []:
                    if len(ln.get("vertices") or []) >= 2:
                        objs.append({
                            "shape_name": ln.get("shape_name") or "Line",
                            "kind": "line",
                            "closed": False,
                            "vertices": ln["vertices"],
                        })
                for ft in raw.get("fittings") or []:
                    pt = ft.get("point")
                    if pt and len(pt) >= 2:
                        objs.append({
                            "shape_name": ft.get("shape_name") or "Elbow",
                            "kind": "fitting",
                            "point_geometry": True,
                            "closed": False,
                            "vertices": [[float(pt[0]), float(pt[1])]],
                        })
                return objs
        except Exception:
            pass
    return None


def _stroke_metrics(prob: np.ndarray, gt_mask: np.ndarray, length: np.ndarray, thr: float) -> dict[str, float]:
    pred = prob >= thr
    gt_on = gt_mask > 0
    tp = float(length[pred & gt_on].sum())
    fp = float(length[pred & ~gt_on].sum())
    fn = float(length[~pred & gt_on].sum())
    n_gt = int(gt_on.sum())
    n_pred = int(pred.sum())
    p = tp / (tp + fp) if (tp + fp) > 1e-9 else (1.0 if n_gt == 0 and n_pred == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 1e-9 else (1.0 if n_gt == 0 and n_pred == 0 else 0.0)
    f2 = (5.0 * p * r) / (4.0 * p + r) if (4.0 * p + r) > 1e-9 else 0.0
    return {
        "thr": round(float(thr), 3),
        "stroke_p": round(p, 4),
        "stroke_r": round(r, 4),
        "stroke_f2": round(f2, 4),
        "tp_pt": round(tp, 1),
        "fp_pt": round(fp, 1),
        "fn_pt": round(fn, 1),
        "n_sel": n_pred,
        "n_gt": n_gt,
    }


def _round_micro_trace(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep compact micro_stages trace suitable for browser inspection."""
    if not trace:
        return None

    def _slim_list(items: list[dict[str, Any]], keep_keys: tuple[str, ...]) -> list[dict[str, Any]]:
        out = []
        for it in items or []:
            row = {k: it[k] for k in keep_keys if k in it}
            if "vertices" in it and "v" not in row:
                vs = it["vertices"] or []
                row["v"] = [[round(float(x), 1), round(float(y), 1)] for x, y in vs]
            elif "v" in row and isinstance(row["v"], list):
                row["v"] = [[round(float(x), 1), round(float(y), 1)] for x, y in row["v"]]
            out.append(row)
        return out

    slim: dict[str, Any] = {"counts": trace.get("counts") or {}}
    if "m3" in trace and isinstance(trace["m3"], dict):
        slim["m3"] = {"dropped": _slim_list(trace["m3"].get("dropped") or [], ("shape_name", "p_fg", "v"))}
    if "m4" in trace and isinstance(trace["m4"], dict):
        slim["m4"] = {"suppressed": _slim_list(trace["m4"].get("suppressed") or [], ("shape_name", "p_fg", "reason", "v"))}
    if "m6" in trace and isinstance(trace["m6"], dict):
        slim["m6"] = {"rejected": _slim_list(trace["m6"].get("rejected") or [], ("shape_name", "p_fg", "v"))}
    if "m5" in trace and isinstance(trace["m5"], dict):
        slim["m5"] = {"relabeled": _slim_list(trace["m5"].get("relabeled") or [], ("from", "to", "shape_name", "v"))}
    return slim


def build_page_payload(
    *,
    stem: str,
    mode: str,
    rec: dict[str, Any],
    ds_dir: Path,
    sc_data: dict[str, np.ndarray],
    thr: float,
    class_names: list[str],
    sync_row: dict[str, Any] | None,
    sync_dir: Path,
    run_post: bool,
    hvac_micro_suite: Any,
    hvac_faces_clf: Any,
    hvac_engine: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (page_payload_dict, manifest_page_summary_dict) for one page."""
    npz_path = ds_dir / str(rec.get("npz") or f"{stem}.npz")
    with np.load(npz_path, allow_pickle=False) as z:
        n = int(len(z["length"]))
        length = z["length"].astype(np.float64)
        gt_label = z["label"].astype(np.uint8)
        segs = page_segments_of(z)
        attrs: dict[str, Any] = {k: z[k] for k in ATTR_KEYS if k in z.files}
        page_meta = json.loads(str(z["meta"].item())) if "meta" in z.files else {}

    ps = page_meta.get("page_size")
    if ps and len(ps) == 2:
        w, h = float(ps[0]), float(ps[1])
    elif len(segs.seg):
        w = float(np.max(segs.seg[:, [0, 2]]))
        h = float(np.max(segs.seg[:, [1, 3]]))
    else:
        w, h = 1000.0, 1000.0

    # Scatter scores to full payload shape order [0..n-1]
    raw_score = np.asarray(sc_data["score"], dtype=np.float32)
    idx = np.asarray(sc_data["index"], dtype=np.int64) if "index" in sc_data else np.arange(len(raw_score), dtype=np.int64)
    prob = np.zeros(n, dtype=np.float32)
    valid = (idx >= 0) & (idx < n)
    prob[idx[valid]] = np.clip(raw_score[valid], 0.0, 1.0)

    cls_prob_full: np.ndarray | None = None
    fgcls_b64: str | None = None
    eff_cnames = list(class_names)
    if "cls_prob" in sc_data:
        raw_cp = np.asarray(sc_data["cls_prob"], dtype=np.float32)
        if raw_cp.ndim == 2 and raw_cp.shape[1] >= 2:
            c = int(raw_cp.shape[1])
            cls_prob_full = np.zeros((n, c), dtype=np.float32)
            cls_prob_full[:, 0] = 1.0
            cls_prob_full[idx[valid]] = raw_cp[valid]
            if len(eff_cnames) != c:
                eff_cnames = ["other"] + [f"class_{k}" for k in range(1, c)]
            fg_cls = (1 + np.argmax(cls_prob_full[:, 1:], axis=1)).astype(np.uint8)
            fgcls_b64 = b64(fg_cls)

    edges: tuple[np.ndarray, np.ndarray] | None = None
    if "eij" in sc_data and "elog" in sc_data and len(sc_data["eij"]):
        eij = np.asarray(sc_data["eij"], dtype=np.int32)
        elog = np.asarray(sc_data["elog"], dtype=np.float32)
        if len(eij) == len(elog):
            edges = (eij, elog)

    # Quantize segments to uint16 matching hvac_app.py & FE/js/openstroke-debug.js
    xy = segs.seg.reshape(-1, 2)
    lo = xy.min(axis=0) if len(xy) else np.zeros(2, dtype=np.float64)
    span = np.maximum((xy.max(axis=0) - lo) if len(xy) else np.ones(2, dtype=np.float64), 1e-6)
    q = np.round((xy - lo) / span * 65535.0).astype(np.uint16)

    # Pure RAW same_obj clusters (zero heuristic post-processing)
    mobj_extra: dict[str, Any] = {}
    raw_clusters = 0
    if edges is not None:
        from openstroke.obj_groups import color_groups, group_objects_from_edges

        grp = group_objects_from_edges(
            prob,
            edges,
            length,
            thr=thr,
            cls_prob=cls_prob_full,
            edge_logits=True,
        )
        cids = grp.get("cluster_ids") if grp is not None else None
        if grp is not None and cids is not None and len(cids):
            inst_id = np.asarray(grp["instance_id"], dtype=np.int32)
            raw_clusters = int(len(cids))
            mobj_extra["mobj"] = b64(inst_id)
            mobj_extra["mobj_n"] = raw_clusters
            mobj_extra["mobj_col"] = b64(color_groups(inst_id, segs))
            ccls = grp.get("cluster_cls")
            if ccls is not None and len(ccls):
                mobj_extra["mobj_cls"] = b64(np.asarray(ccls, dtype=np.uint8))

    # Post-processing (matching hvac_app.py)
    post_dict: dict[str, Any] | None = None
    post_objects_n = 0
    if run_post:
        if mode in ("fire", "plumbing"):
            from openstroke.line_decoder import decode_fire_network

            dec = decode_fire_network(
                segs,
                prob,
                cls_prob_full,
                length,
                thr=thr,
                class_names=eff_cnames,
                mode=mode,
                attrs=attrs,
            )
            lines_out = [
                {
                    "c": ln["pipe_class"],
                    "name": ln["shape_name"],
                    "len": round(float(ln["length"]), 1),
                    "score": round(float(ln["score"]), 3),
                    "n": len(ln["members"]),
                    "v": [[round(float(x), 1), round(float(y), 1)] for x, y in ln["vertices"]],
                }
                for ln in dec["lines"]
            ]
            fittings_out = [
                {
                    "c": ft["shape_name"],
                    "pipe": ft.get("pipe_class") or "pipe",
                    "xy": [round(float(ft["point"][0]), 1), round(float(ft["point"][1]), 1)],
                }
                for ft in dec["fittings"]
            ]
            post_objects_n = len(lines_out)
            post_dict = {
                "kind": "line",
                "system": mode,
                "engine": f"{mode}_lines",
                "thr": round(float(thr), 3),
                "objects": len(lines_out),
                "fittings_count": len(fittings_out),
                "counts": dec["counts"],
                "lengths": {k: round(float(v), 1) for k, v in (dec.get("lengths") or {}).items()},
                "lines": lines_out,
                "fittings": fittings_out,
                "polys": [],
                "micro_stages": None,
            }
        elif mode == "hvac":
            from openstroke.objects import HVAC_CLASSES, class_of

            prob_post = prob
            if edges is not None:
                from openstroke.obj_groups import promote_dash_chains

                p_up, lifted = promote_dash_chains(
                    prob, edges, segs, length, attrs, thr=thr, edge_logits=True
                )
                if lifted.any():
                    prob_post = p_up

            ops = np.asarray(attrs.get("op_counts")) if "op_counts" in attrs else np.zeros((n, 3), dtype=np.int32)
            micro_trace: dict[str, Any] | None = None
            objects: list[dict[str, Any]] = []
            used_engine = hvac_engine
            if hvac_engine in ("micro_2m", "micro_4m") and hvac_micro_suite is not None:
                from openstroke.hvac_micro import predict_micro_hvac

                micro_trace = {}
                objects, _, _ = predict_micro_hvac(
                    segs,
                    prob_post,
                    ops[:, 1] > 0,
                    hvac_micro_suite,
                    engine=hvac_engine,
                    thr=thr,
                    length=length,
                    attrs=attrs,
                    trace_out=micro_trace,
                )
            elif hvac_faces_clf is not None:
                from openstroke.hvac_faces import faces_first_hybrid

                used_engine = "faces_hybrid"
                objects, _, _ = faces_first_hybrid(
                    segs,
                    prob_post,
                    ops[:, 1] > 0,
                    length,
                    *hvac_faces_clf,
                    None,
                    thr=thr,
                    attrs=attrs,
                )

            counts: dict[str, int] = {}
            polys: list[dict[str, Any]] = []
            for o in objects:
                k = class_of(o.get("shape_name"))
                cname = HVAC_CLASSES[k] if k else f"khác: {o.get('shape_name')}"
                counts[cname] = counts.get(cname, 0) + 1
                v = o.get("vertices") or []
                if len(v) >= 3:
                    polys.append({
                        "c": HVAC_CLASSES[k] if k else "khác",
                        "name": o.get("shape_name"),
                        "score": round(float(o["score"]), 3) if o.get("score") is not None else None,
                        "v": [[round(float(x), 1), round(float(y), 1)] for x, y in v],
                    })
            post_objects_n = len(polys)
            post_dict = {
                "kind": "poly",
                "system": "hvac",
                "engine": used_engine,
                "thr": round(float(thr), 3),
                "objects": len(polys),
                "fittings_count": 0,
                "counts": counts,
                "lines": [],
                "fittings": [],
                "polys": polys,
                "micro_stages": _round_micro_trace(micro_trace),
            }

    metrics = _stroke_metrics(prob, gt_label, length, thr)
    metrics["raw_clusters"] = raw_clusters
    metrics["post_objects"] = post_objects_n

    split = str(rec.get("split") or "train").lower()
    kind = str(rec.get("kind") or "pos").lower()
    doc_id = int(sync_row["document_id"]) if (sync_row and sync_row.get("document_id")) else None
    page_number = 1 if doc_id is not None else int(rec.get("page_number") or rec.get("page") or 1)
    filename = str(
        (sync_row or {}).get("display_filename")
        or rec.get("filename")
        or rec.get("pdf")
        or stem
    )

    page_payload: dict[str, Any] = {
        "schema": SCHEMA_PAGE,
        "stem": stem,
        "mode": mode,
        "split": split,
        "kind": kind,
        "document_id": doc_id,
        "page_number": page_number,
        "filename": filename,
        "w": round(w, 2),
        "h": round(h, 2),
        "n": n,
        "m": int(len(segs.seg)),
        "lo": [round(float(lo[0]), 4), round(float(lo[1]), 4)],
        "span": [round(float(span[0]), 4), round(float(span[1]), 4)],
        "seg": b64(q),
        "off": b64(segs.shape_offsets.astype(np.int32)),
        "prob": b64(np.round(prob * 255.0).astype(np.uint8)),
        "len": b64(length.astype(np.float32)),
        "gt": b64(gt_label),
        "class_names": eff_cnames,
        **({"fgcls": fgcls_b64} if fgcls_b64 is not None else {}),
        **mobj_extra,
        "post": post_dict,
        "metrics": metrics,
    }
    if doc_id is None:
        snap = _load_gt_snapshot(mode, ds_dir, stem, sync_dir)
        if snap is not None:
            page_payload["gt_objects"] = snap

    summary_entry: dict[str, Any] = {
        "stem": stem,
        "split": split,
        "kind": kind,
        "document_id": doc_id,
        "page_number": page_number,
        "filename": filename,
        "n_shapes": n,
        "stroke_p": metrics["stroke_p"],
        "stroke_r": metrics["stroke_r"],
        "stroke_f2": metrics["stroke_f2"],
        "tp_pt": metrics["tp_pt"],
        "fp_pt": metrics["fp_pt"],
        "fn_pt": metrics["fn_pt"],
        "raw_clusters": raw_clusters,
        "post_objects": post_objects_n,
    }
    return page_payload, summary_entry


def _aggregate_metrics(entries: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, float] | None:
        if not subset:
            return None
        tp = sum(float(e.get("tp_pt") or 0.0) for e in subset)
        fp = sum(float(e.get("fp_pt") or 0.0) for e in subset)
        fn = sum(float(e.get("fn_pt") or 0.0) for e in subset)
        p = tp / (tp + fp) if (tp + fp) > 1e-9 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 1e-9 else 1.0
        f2 = (5.0 * p * r) / (4.0 * p + r) if (4.0 * p + r) > 1e-9 else 0.0
        return {"p": round(p, 4), "r": round(r, 4), "f2": round(f2, 4), "pages": len(subset)}

    val_pos = [e for e in entries if e["split"] == "val" and not e["kind"].startswith("neg")]
    trn_pos = [e for e in entries if e["split"] != "val" and not e["kind"].startswith("neg")]
    negs = [e for e in entries if e["kind"].startswith("neg")]
    out: dict[str, Any] = {}
    vp = _agg(val_pos)
    tp = _agg(trn_pos)
    if vp:
        out["val_stroke_f2"] = vp["f2"]
        out["val_stroke_p"] = vp["p"]
        out["val_stroke_r"] = vp["r"]
        out["val_pos_pages"] = vp["pages"]
    if tp:
        out["train_stroke_f2"] = tp["f2"]
        out["train_stroke_p"] = tp["p"]
        out["train_stroke_r"] = tp["r"]
        out["train_pos_pages"] = tp["pages"]
    if negs:
        out["neg_pages"] = len(negs)
        out["neg_clean_pages"] = sum(1 for e in negs if float(e.get("fp_pt") or 0.0) <= 1.0)
        out["neg_fp_pt_total"] = round(sum(float(e.get("fp_pt") or 0.0) for e in negs), 1)
    return out


# ---------------------------------------------------------------------------
# Delivery: HTTP API (primary) or Direct Data-Dir Writer (fallback)
# ---------------------------------------------------------------------------

class HttpPublisher:
    def __init__(self, base_url: str, token: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.s = requests.Session()
        self.s.trust_env = False
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"

    def check(self) -> None:
        r = self.s.get(f"{self.base_url}/api/openstroke-debug/runs", timeout=15)
        if r.status_code == 404:
            raise RuntimeError(
                f"{self.base_url}/api/openstroke-debug/runs returned 404 — "
                "restart AI_Takeoff server to load the new router, or pass --direct-data-dir."
            )
        r.raise_for_status()

    def put_page_gz(self, run_id: str, stem: str, gz_bytes: bytes) -> None:
        r = self.s.put(
            f"{self.base_url}/api/openstroke-debug/runs/{run_id}/pages/{stem}",
            data=gz_bytes,
            headers={"Content-Type": "application/gzip"},
            timeout=120,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"PUT page {stem}: {r.status_code} {r.text[:300]}")

    def put_manifest(self, run_id: str, manifest: dict[str, Any]) -> None:
        r = self.s.put(
            f"{self.base_url}/api/openstroke-debug/runs/{run_id}",
            json=manifest,
            timeout=120,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"PUT manifest {run_id}: {r.status_code} {r.text[:300]}")


class DirectDirPublisher:
    """Writes identical schema directly to <data_dir>/openstroke_reviews/<run_id>/."""

    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir.resolve() / "openstroke_reviews"
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write_atomic(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, path)

    def check(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def put_page_gz(self, run_id: str, stem: str, gz_bytes: bytes) -> None:
        self._write_atomic(self.root / run_id / "pages" / f"{stem}.json.gz", gz_bytes)

    def put_manifest(self, run_id: str, manifest: dict[str, Any]) -> None:
        now = utc_now()
        mpath = self.root / run_id / "manifest.json"
        created_at = now
        if mpath.is_file():
            try:
                old = json.loads(mpath.read_text(encoding="utf-8"))
                created_at = str(old.get("created_at") or now)
            except Exception:
                pass
        full = {
            "schema": SCHEMA_RUN,
            "run_id": run_id,
            **manifest,
            "created_at": created_at,
            "updated_at": now,
        }
        self._write_atomic(mpath, _json_bytes(full))


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Decode OpenStroke model outputs (dir or multi-part ZIPs) and update AI_Takeoff OpenStroke Debug."
    )
    ap.add_argument("--run", nargs="+", required=True, help="Run directory, .zip file(s), or glob pattern")
    ap.add_argument("--mode", default="", choices=("", "hvac", "fire", "plumbing"), help="System mode (auto-detected if empty)")
    ap.add_argument("--dataset", default="", help="Dataset directory (auto-detected from args.json or default if empty)")
    ap.add_argument("--run-id", default="", help="Target run_id in AI_Takeoff (defaults to run folder name)")
    ap.add_argument("--label", default="", help="Display label in OpenStroke Debug UI")
    ap.add_argument("--thr", type=float, default=-1.0, help="Threshold override (default: from fold0/result.json or 0.50)")
    ap.add_argument("--split", default="all", choices=("all", "val", "train"), help="Publish all, val-only, or train-only pages")
    ap.add_argument("--hvac-engine", default="micro_2m", choices=("micro_2m", "micro_4m", "faces_hybrid"), help="HVAC post-processing engine")
    ap.add_argument("--no-post", action="store_true", help="Skip post-processing (RAW + same_obj only)")
    ap.add_argument("--url", default="http://127.0.0.1:8001", help="AI_Takeoff base URL")
    ap.add_argument("--token", default="", help="Optional AI_Takeoff Bearer token")
    ap.add_argument(
        "--direct-data-dir",
        default="",
        help="Write directly into <data_dir>/openstroke_reviews/<run_id>/ instead of HTTP PUT",
    )
    ap.add_argument("--sync-dir", default=str(ROOT / "datasets" / "aitakeoff_sync"), help="Directory with <mode>_index.json")
    ap.add_argument("--limit", type=int, default=0, help="Publish at most N pages (for smoke tests)")
    ap.add_argument("--stems", nargs="*", help="Only publish specific stems")
    ap.add_argument("--notes", default="", help="Optional notes saved on manifest")
    args = ap.parse_args()

    t_start = time.perf_counter()
    source = RunSource(args.run)
    mode = args.mode or source.infer_mode()
    ds_dir = Path(args.dataset).resolve() if args.dataset else source.infer_dataset_dir(mode)
    if not (ds_dir / "manifest.json").is_file():
        raise SystemExit(f"[ERROR] Dataset manifest not found at {ds_dir / 'manifest.json'}")

    run_id = sanitize_run_id(args.run_id or source.inferred_name)
    label = args.label or source.inferred_name
    thr = args.thr if args.thr >= 0.0 else source.infer_threshold(mode)
    tta = source.infer_tta()
    model_arch = str(source.args.get("model") or "")
    class_names = list(DEFAULT_CLASS_NAMES.get(mode, ["other", mode]))

    publisher: HttpPublisher | DirectDirPublisher = (
        DirectDirPublisher(Path(args.direct_data_dir))
        if args.direct_data_dir
        else HttpPublisher(args.url, token=args.token)
    )
    publisher.check()

    # Load dataset manifest & resolve val split
    man = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    rec_by_stem = {r["stem"]: dict(r) for r in man["records"] if r.get("status") == "ok"}
    val_from_fold = set(source.fold_result.get("val") or [])
    for st, r in rec_by_stem.items():
        if not r.get("split") and val_from_fold:
            r["split"] = "val" if st in val_from_fold else "train"

    available = source.available_stems()
    stems_filter = set(args.stems or [])
    stems = [
        st
        for st in available
        if st in rec_by_stem
        and (not stems_filter or st in stems_filter)
        and (args.split == "all" or str(rec_by_stem[st].get("split") or "train").lower() == args.split)
    ]
    # Sort: Val pos -> Val neg -> Train pos -> Train neg -> stem
    stems.sort(
        key=lambda st: (
            0 if str(rec_by_stem[st].get("split") or "") == "val" else 1,
            1 if str(rec_by_stem[st].get("kind") or "pos").startswith("neg") else 0,
            st,
        )
    )
    if args.limit > 0:
        stems = stems[: args.limit]
    if not stems:
        raise SystemExit("[ERROR] No matching stems found between run scores and dataset manifest.")

    sync_dir = Path(args.sync_dir)
    sync_map = _load_sync_doc_map(mode, sync_dir)

    # Load HVAC auxiliary post-processing models once if needed
    hvac_micro_suite = None
    hvac_faces_clf = None
    post_engine = ""
    if not args.no_post:
        if mode in ("fire", "plumbing"):
            post_engine = f"{mode}_lines"
        elif mode == "hvac":
            micro_p = ROOT / "models" / "hvac_micro_suite.joblib"
            faces_p = ROOT / "models" / "hvac_faces.joblib"
            if args.hvac_engine in ("micro_2m", "micro_4m") and micro_p.is_file():
                from openstroke.hvac_micro import load_micro_suite

                print(f"[hvac] Loading {micro_p.name}...", flush=True)
                hvac_micro_suite = load_micro_suite(micro_p)
                post_engine = args.hvac_engine
            elif faces_p.is_file():
                from openstroke.hvac_faces import load_classifier

                print(f"[hvac] Loading {faces_p.name}...", flush=True)
                hvac_faces_clf = load_classifier(faces_p)
                post_engine = "faces_hybrid"

    print(
        f"[publish] run_id={run_id} mode={mode} dataset={ds_dir.name} pages={len(stems)} "
        f"thr={thr:.2f} tta={tta} post={post_engine or 'off'} "
        f"target={'direct:' + args.direct_data_dir if args.direct_data_dir else args.url}",
        flush=True,
    )

    page_summaries: list[dict[str, Any]] = []
    total_gz_bytes = 0
    matched_docs = 0

    for idx_i, stem in enumerate(stems, 1):
        sc_data = source.load_page_scores(stem)
        if not sc_data or "score" not in sc_data:
            continue
        payload, summary_entry = build_page_payload(
            stem=stem,
            mode=mode,
            rec=rec_by_stem[stem],
            ds_dir=ds_dir,
            sc_data=sc_data,
            thr=thr,
            class_names=class_names,
            sync_row=sync_map.get(stem),
            sync_dir=sync_dir,
            run_post=not args.no_post,
            hvac_micro_suite=hvac_micro_suite,
            hvac_faces_clf=hvac_faces_clf,
            hvac_engine=args.hvac_engine,
        )
        gz = gzip.compress(_json_bytes(payload), compresslevel=6, mtime=0)
        publisher.put_page_gz(run_id, stem, gz)
        total_gz_bytes += len(gz)
        if summary_entry.get("document_id") is not None:
            matched_docs += 1
        page_summaries.append(summary_entry)

        if idx_i % 10 == 0 or idx_i == len(stems):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [{idx_i:3d}/{len(stems)}] {stem:34s} "
                f"F2={summary_entry['stroke_f2']:.3f} obj={summary_entry['post_objects']:3d} "
                f"gz={len(gz)/1024:.0f}KB total={total_gz_bytes/1e6:.1f}MB ({elapsed:.1f}s)",
                flush=True,
            )

    summary_metrics = _aggregate_metrics(page_summaries)
    if source.fold_result.get("val_at_threshold"):
        vt = source.fold_result["val_at_threshold"]
        summary_metrics["fold_val_f2_tta"] = round(float(vt.get("f2") or 0.0), 4)

    manifest_body = {
        "label": label,
        "mode": mode,
        "model_arch": model_arch,
        "dataset_name": ds_dir.name,
        "default_threshold": round(float(thr), 3),
        "tta": tta,
        "class_names": class_names,
        "post_system": mode if not args.no_post else "none",
        "post_engine": post_engine,
        "summary_metrics": summary_metrics,
        "notes": args.notes or f"Published from {source.inferred_name} ({matched_docs}/{len(page_summaries)} linked to AI_Takeoff docs)",
        "pages": page_summaries,
    }
    publisher.put_manifest(run_id, manifest_body)

    print(
        f"\n[DONE] Published {run_id}: {len(page_summaries)} pages "
        f"({matched_docs} linked to AI_Takeoff docs), "
        f"{total_gz_bytes/1e6:.1f} MB gzip in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    print(json.dumps(summary_metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
