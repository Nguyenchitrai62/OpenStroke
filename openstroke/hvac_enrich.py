"""Downstream HVAC enrichment & FE-contract parity layer (0 PDF layers required).

After OpenStroke produces geometric HVAC polygons (``Duct``, ``Elbow``, ``Elbow vuông``,
``Concentric/Eccentric Reducer [+ vuông tròn]``, ``Chân rẽ [+ vuông tròn]``, ``Tee``,
``Miệng gió``), this module runs **all** downstream AI_Takeoff / ``extract_hvac`` stages:

  1. ``build_hvac_topology``: Connected-component ``pipe_id`` + ``connectors`` + integer ``id``.
  2. ``enrich_hvac_with_extract_hvac`` (when ``extract_hvac`` is installed, e.g. AI_Takeoff BE /
     ``hawee``): exact ``calibrate_pipe_dimensions`` (DN + ``scale_k``), ``assign_ei_via_seed_lines``,
     ``infer_dn_from_topology_links``, ``add_text_fittings`` (all 12 text fittings: ``VCD``, ``PBD``,
     ``NRD``, ``MD``, ``VAV``, ``FD``, ``FSD``, ``MFD``, ``CSD``, ``PRD``, ``OBD``, ``C/W VD``),
     ``name_round_elbows_by_angle`` (``Elbow 90``, ``Elbow 45``, ...), ``add_inner_dampers`` (``Miệng gió``),
     ``merge_hvac_symbols`` (``Soft Pipe`` noise filter), ``map_detected_objects`` (``normalized_objects``),
     ``build_text_result`` (``text_result``), and ``build_graph`` (``graph``).
  3. ``enrich_hvac_standalone``: PyMuPDF-free, ``extract_hvac``-free standalone equivalent for the
     OpenStroke Viewer & detached inference servers.
"""
from __future__ import annotations

import copy
import math
import re
from statistics import median
from typing import Any, Iterable, Sequence

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

PIPE_SIZED_TEXT_FITTINGS = (
    "VCD", "PBD", "NRD", "MD", "VAV",
    "FD", "FSD", "MFD", "CSD", "PRD",
)
TEXT_SIZED_TEXT_FITTINGS = ("OBD", "C/W VD")
ALL_TEXT_FITTING_NAMES = PIPE_SIZED_TEXT_FITTINGS + TEXT_SIZED_TEXT_FITTINGS

LENGTH_BASED_SHAPES = frozenset({
    "Duct", "Pipe", "Line", "Cable", "Ống nước ngưng", "Ống đồng",
})

_TO_INTERNAL_NAME = {
    "Duct": "Pipe",
    "Chân rẽ": "Saddle",
    "Chân rẽ vuông tròn": "Saddle.c",
    "Concentric Reducer vuông tròn": "Concentric Reducer.c",
    "Eccentric Reducer vuông tròn": "Eccentric Reducer.c",
    "Reducer vuông tròn": "Concentric Reducer.c",
}
_TO_PUBLIC_NAME = {
    "Pipe": "Duct",
    "Pipe.s": "Duct",
    "Pipe.c": "Duct",
    "Saddle": "Chân rẽ",
    "Saddle.c": "Chân rẽ vuông tròn",
    "Concentric Reducer.s": "Concentric Reducer",
    "Concentric Reducer.c": "Concentric Reducer vuông tròn",
    "Eccentric Reducer.s": "Eccentric Reducer",
    "Eccentric Reducer.c": "Eccentric Reducer vuông tròn",
}


def _is_damper_name(name: Any) -> bool:
    s = str(name or "").strip()
    return s.startswith(("Miệng gió", "Volume Control Damper"))


def _is_text_fitting_name(name: Any) -> bool:
    return str(name or "").strip().upper() in {n.upper() for n in ALL_TEXT_FITTING_NAMES}


def _poly_of(obj: dict[str, Any]) -> Polygon | None:
    v = obj.get("vertices") or []
    if len(v) < 3:
        return None
    try:
        g = Polygon(np.asarray(v, dtype=np.float64))
        if not g.is_valid:
            g = shapely.make_valid(g)
        if g.geom_type in ("MultiPolygon", "GeometryCollection"):
            ps = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0]
            g = max(ps, key=lambda p: p.area) if ps else Polygon()
        return g if g.geom_type == "Polygon" and not g.is_empty and g.area > 0 else None
    except Exception:
        return None


def build_hvac_topology(
    objects: list[dict[str, Any]],
    *,
    link_tol: float = 0.5,
) -> list[dict[str, Any]]:
    """Assign integer ``id``, connected-component ``pipe_id``, and ``connectors`` across HVAC objects.

    Base duct & fitting objects sharing proximity ``<= link_tol`` pt are linked in ``connectors`` and
    receive one connected-component ``pipe_id``.  ``Miệng gió`` objects do not bridge ducts; each
    inherits the ``pipe_id``, ``DN``, ``EI``, and ``system_type`` of its smallest covering ``Duct``.
    Text fittings (``VCD``, ``MFD``, ...) keep ``connectors = []`` and share one fresh ``pipe_id``.
    """
    out = [copy.deepcopy(o) for o in objects]
    if not out:
        return out

    base_idx: list[int] = []
    damper_idx: list[int] = []
    text_idx: list[int] = []
    for i, o in enumerate(out):
        o["id"] = i + 1
        o.setdefault("DN", list(o.get("dn") or []))
        o.setdefault("EI", list(o.get("ei") or []))
        o.setdefault("connectors", [])
        o.setdefault("layer", str(o.get("layer") or ""))
        if o.get("text_fitting") is not None or _is_text_fitting_name(o.get("shape_name")):
            text_idx.append(i)
        elif _is_damper_name(o.get("shape_name")):
            damper_idx.append(i)
        else:
            base_idx.append(i)

    polys: list[Polygon] = []
    poly_owners: list[int] = []
    for i in base_idx:
        g = _poly_of(out[i])
        if g is not None:
            polys.append(g)
            poly_owners.append(i)

    max_pipe_id = 0
    if polys:
        p_arr = np.asarray(polys, dtype=object)
        tree = shapely.STRtree(p_arr)
        ti, tj = tree.query(shapely.buffer(p_arr, float(link_tol), quad_segs=2), predicate="intersects")
        mk = ti != tj
        ti, tj = ti[mk], tj[mk]
        # Exact distance <= link_tol check (buffer corners can extend by sqrt(2)*tol)
        n_b = len(polys)
        adj: list[list[int]] = [[] for _ in range(n_b)]
        e_u, e_v = [], []
        for a, b in zip(ti.tolist(), tj.tolist()):
            if a >= b:
                continue
            if float(polys[a].distance(polys[b])) <= float(link_tol):
                adj[a].append(b)
                adj[b].append(a)
                e_u.extend((a, b))
                e_v.extend((b, a))
        if e_u:
            _, lab = connected_components(
                coo_matrix((np.ones(len(e_u), dtype=np.int8), (e_u, e_v)), shape=(n_b, n_b)),
                directed=False,
            )
        else:
            lab = np.arange(n_b, dtype=np.int64)
        for k, oi in enumerate(poly_owners):
            pid = int(lab[k]) + 1
            out[oi]["pipe_id"] = pid
            out[oi]["connectors"] = [out[poly_owners[nb]]["id"] for nb in adj[k]]
            if pid > max_pipe_id:
                max_pipe_id = pid
        for i in base_idx:
            if out[i].get("pipe_id") is None:
                max_pipe_id += 1
                out[i]["pipe_id"] = max_pipe_id

    if damper_idx:
        duct_entries = [
            (i, _poly_of(out[i]))
            for i in base_idx
            if str(out[i].get("shape_name") or "").strip() in ("Duct", "Pipe", "Pipe.s", "Pipe.c")
        ]
        duct_entries = [(i, g) for i, g in duct_entries if g is not None]
        dtree = shapely.STRtree(np.asarray([g for _, g in duct_entries], dtype=object)) if duct_entries else None
        for i in damper_idx:
            g = _poly_of(out[i])
            host = None
            if g is not None and dtree is not None:
                cands = [duct_entries[int(h)] for h in dtree.query(g, predicate="intersects")]
                covering = [
                    (di, dg) for di, dg in cands if dg.buffer(0.25).covers(g)
                ]
                if covering:
                    host = min(covering, key=lambda x: x[1].area)[0]
                elif cands:
                    host = max(cands, key=lambda x: x[1].intersection(g).area)[0]
            if host is not None:
                out[i]["pipe_id"] = out[host].get("pipe_id")
                if not out[i]["DN"]:
                    out[i]["DN"] = list(out[host].get("DN") or [])
                if not out[i]["EI"]:
                    out[i]["EI"] = list(out[host].get("EI") or [])
                if out[host].get("system_type"):
                    out[i]["system_type"] = out[host]["system_type"]
                if out[host].get("layer") and not out[i]["layer"]:
                    out[i]["layer"] = out[host]["layer"]
            if out[i].get("pipe_id") is None:
                max_pipe_id += 1
                out[i]["pipe_id"] = max_pipe_id
            out[i]["connectors"] = []

    if text_idx:
        tf_pid = max_pipe_id + 1
        for i in text_idx:
            out[i]["pipe_id"] = tf_pid
            out[i]["connectors"] = []

    return out


# ---------------------------------------------------------------------------
# Standalone fallback helpers (zero extract_hvac, zero PyMuPDF dependency)
# ---------------------------------------------------------------------------

_DIM_RECT_RE = re.compile(r"(?<!\d)(\d{2,4})\s*[xX×\*]\s*(\d{2,4})(?!\d)")
_DIM_ROUND_RE = re.compile(r"(?:^|[^A-Za-z0-9])(?:D|DN|Ø|∅|Φ)\s*(\d{2,4})(?!\d)", re.IGNORECASE)


def _normalize_rect_dim(text: str) -> str | None:
    m = _DIM_RECT_RE.search(str(text or ""))
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if not (50 <= a <= 6000 and 50 <= b <= 6000):
        return None
    return f"{a}x{b}"


def _normalize_round_dim(text: str) -> str | None:
    m = _DIM_ROUND_RE.search(str(text or ""))
    if not m:
        return None
    d = int(m.group(1))
    if not (50 <= d <= 3000):
        return None
    return f"Ø{d}"


def _norm_fitting_key(v: Any) -> str:
    return re.sub(r"\s+", "", str(v or "")).casefold()


def _embedded_fitting_pattern(names: Iterable[str]) -> re.Pattern | None:
    alts = []
    for n in names:
        chars = [re.escape(ch) for ch in n if not ch.isspace()]
        if chars:
            alts.append(r"\s*".join(chars))
    if not alts:
        return None
    alts.sort(key=len, reverse=True)
    return re.compile(r"(?<![^\W_])(?:" + "|".join(alts) + r")(?![^\W_])", re.IGNORECASE)


def _looks_like_note(text: str, matches: list[re.Match], max_words: int = 4, max_word_len: int = 7) -> bool:
    rem = list(text)
    for m in matches:
        for idx in range(m.start(), m.end()):
            rem[idx] = " "
    words = [w for w in re.findall(r"[^\W\d_]+", "".join(rem)) if len(w) >= 2]
    if len(words) > max_words:
        return True
    return any(len(w) > max_word_len for w in words)


def _label_quantity(text: str) -> int | None:
    for m in re.finditer(r"(?<![^\W_])(\d+)\s*[x×]\s*(?=[^\W\d_])", text, re.IGNORECASE):
        if not re.search(r"[x×]\s*$", text[:m.start()], re.IGNORECASE):
            q = int(m.group(1))
            if q > 0:
                return q
    for m in re.finditer(r"(?<![^\W_])[x×]\s*(\d+)(?![^\W_])", text, re.IGNORECASE):
        if not re.search(r"\d\s*$", text[:m.start()]):
            q = int(m.group(1))
            if q > 0:
                return q
    return None


def _sub_box(pts: list[list[float]], text: str, start: int, end: int) -> list[list[float]]:
    n = len(text)
    if n <= 0 or (start <= 0 and end >= n):
        return pts
    (x0, y0), _, (x1, y1), _ = pts
    if x1 - x0 >= y1 - y0:
        w = x1 - x0
        return [[x0 + w * start / n, y0], [x0 + w * end / n, y0], [x0 + w * end / n, y1], [x0 + w * start / n, y1]]
    h = y1 - y0
    return [[x0, y1 - h * end / n], [x1, y1 - h * end / n], [x1, y1 - h * start / n], [x0, y1 - h * start / n]]


def _measure_round_elbow_angle_standalone(vertices: Sequence[Sequence[float]]) -> int | None:
    """Measure bending angle (15..180 deg) from sharp corner faces of an Elbow polygon."""
    pts = [(float(p[0]), float(p[1])) for p in (vertices or []) if len(p) >= 2]
    n = len(pts)
    if n < 4:
        return None
    norms: list[tuple[float, float]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_cur = pts[i]
        p_next = pts[(i + 1) % n]
        p_next2 = pts[(i + 2) % n]
        # Sharp corners at BOTH ends of edge i -> (i+1)%n indicate a port mouth face
        def _turn(a, b, c):
            v1 = (b[0] - a[0], b[1] - a[1])
            v2 = (c[0] - b[0], c[1] - b[1])
            dn = math.hypot(*v1) * math.hypot(*v2)
            if dn <= 1e-9:
                return 0.0
            return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / dn))))
        if _turn(p_prev, p_cur, p_next) >= 60.0 and _turn(p_cur, p_next, p_next2) >= 60.0:
            dx, dy = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            el = math.hypot(dx, dy)
            if el > 1e-6:
                # Outward normal assuming polygon orientation via signed area later;
                # note angle between two outward normals is invariant to overall CW/CCW sign flip
                norms.append((dy / el, -dx / el))
    if len(norms) == 2:
        dot = max(-1.0, min(1.0, norms[0][0] * norms[1][0] + norms[0][1] * norms[1][1]))
        ang = 180.0 - math.degrees(math.acos(dot))
        for std in (15, 30, 45, 60, 75, 90):
            if abs(ang - std) <= 5.0:
                return std
        if ang >= 10.0:
            return int(round(ang))
    return None


def _extract_text_fittings_standalone(
    objects: list[dict[str, Any]],
    text_data: dict[str, Any] | None,
    *,
    dimension_text_data: dict[str, Any] | None = None,
    max_distance: float = 10.0,
) -> list[dict[str, Any]]:
    """Standalone zero-extract_hvac extraction of all 12 HVAC text fittings."""
    if not isinstance(text_data, dict):
        return []
    rec_texts = text_data.get("rec_texts") or []
    rec_boxes = text_data.get("rec_boxes") or []
    specs = {_norm_fitting_key(n): (n, "pipe") for n in PIPE_SIZED_TEXT_FITTINGS}
    specs.update({_norm_fitting_key(n): (n, "text") for n in TEXT_SIZED_TEXT_FITTINGS})
    pat = _embedded_fitting_pattern(ALL_TEXT_FITTING_NAMES)

    labels = []
    same_dims = []
    for idx, raw in enumerate(rec_texts):
        if idx >= len(rec_boxes):
            continue
        b = rec_boxes[idx]
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            continue
        x0, x1 = sorted((float(b[0]), float(b[2])))
        y0, y1 = sorted((float(b[1]), float(b[3])))
        if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
            continue
        pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        poly = Polygon(pts)
        raw_s = str(raw or "").strip()
        spec = specs.get(_norm_fitting_key(raw_s))
        if spec is not None:
            labels.append({
                "name": spec[0], "src": spec[1], "raw": str(raw), "matched": raw_s,
                "pts": pts, "poly": poly, "area": float(poly.area), "idx": idx, "qty": None,
            })
        elif pat is not None:
            ms = list(pat.finditer(raw_s))
            if ms and not _looks_like_note(raw_s, ms):
                q = _label_quantity(raw_s)
                for m in ms:
                    sp = specs.get(_norm_fitting_key(m.group(0)))
                    if sp is None:
                        continue
                    spts = _sub_box(pts, raw_s, m.start(), m.end())
                    spoly = Polygon(spts)
                    if not spoly.is_empty and spoly.area > 0:
                        labels.append({
                            "name": sp[0], "src": sp[1], "raw": str(raw), "matched": m.group(0),
                            "pts": spts, "poly": spoly, "area": float(spoly.area), "idx": idx, "qty": q,
                        })
        dim = _normalize_rect_dim(raw_s) or _normalize_round_dim(raw_s)
        if dim is not None:
            same_dims.append({"DN": [dim], "poly": poly, "idx": idx, "raw": raw_s})

    # Deduplicate + tiny-area noise filter
    uniq, seen = [], set()
    for lb in labels:
        k = (lb["name"], tuple((round(p[0], 6), round(p[1], 6)) for p in lb["pts"]))
        if k not in seen:
            seen.add(k)
            uniq.append(lb)
    by_name: dict[str, list[dict]] = {}
    for lb in uniq:
        by_name.setdefault(lb["name"], []).append(lb)
    kept_labels = []
    for nm, grp in by_name.items():
        if len(grp) >= 3:
            cut = 0.25 * float(median(x["area"] for x in grp))
            kept_labels.extend(x for x in grp if x["area"] >= cut)
        else:
            kept_labels.extend(grp)
    kept_labels.sort(key=lambda x: x["idx"])
    if not kept_labels:
        return []

    dims = same_dims
    if isinstance(dimension_text_data, dict) and dimension_text_data is not text_data:
        dims = []
        dtexts = dimension_text_data.get("rec_texts") or []
        dboxes = dimension_text_data.get("rec_boxes") or []
        for idx, raw in enumerate(dtexts):
            if idx >= len(dboxes):
                continue
            b = dboxes[idx]
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            x0, x1 = sorted((float(b[0]), float(b[2])))
            y0, y1 = sorted((float(b[1]), float(b[3])))
            if x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
                continue
            d = _normalize_rect_dim(str(raw)) or _normalize_round_dim(str(raw))
            if d is not None:
                dims.append({"DN": [d], "poly": Polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), "idx": idx, "raw": str(raw)})

    sized_ducts = []
    for o in objects:
        if str(o.get("shape_name") or "").strip() not in ("Duct", "Pipe"):
            continue
        dn = list(o.get("DN") or o.get("dn") or [])
        g = _poly_of(o)
        if dn and g is not None:
            sized_ducts.append((g, dn))

    out_tf = []
    for lb in kept_labels:
        dn: list[str] = []
        if lb["src"] == "pipe" and sized_ducts:
            best = min(((lb["poly"].distance(dg), k, dn_v) for k, (dg, dn_v) in enumerate(sized_ducts)), key=lambda x: (x[0], x[1]))
            if best[0] < max_distance:
                dn = list(best[2])
        elif lb["src"] == "text" and dims:
            best = min(((lb["poly"].distance(d["poly"]), d["idx"], d["DN"]) for d in dims), key=lambda x: (x[0], x[1]))
            if best[0] < max_distance:
                dn = list(best[2])
        tf = {
            "shape_name": lb["name"],
            "vertices": lb["pts"],
            "layer": "",
            "connectors": [],
            "DN": dn,
            "EI": [],
            "system_type": "ong_gio",
            "text_fitting": {"text": lb["raw"], "matched_text": lb["matched"], "text_index": lb["idx"]},
        }
        if lb["qty"] is not None:
            tf["quantity"] = lb["qty"]
        out_tf.append(tf)
    return out_tf


def enrich_hvac_standalone(
    objects: list[dict[str, Any]],
    *,
    text_data: dict[str, Any] | None = None,
    dimension_text_data: dict[str, Any] | None = None,
    max_text_fitting_distance: float = 10.0,
) -> list[dict[str, Any]]:
    """Standalone downstream HVAC enrichment (0 external SDKs): topology, elbow angles, 12 text fittings."""
    work = build_hvac_topology(objects)
    for o in work:
        if str(o.get("shape_name") or "").strip() == "Elbow":
            ang = _measure_round_elbow_angle_standalone(o.get("vertices") or [])
            if ang is not None:
                o["shape_name"] = f"Elbow {ang}"
    if text_data is not None:
        tfs = _extract_text_fittings_standalone(
            work, text_data, dimension_text_data=dimension_text_data, max_distance=max_text_fitting_distance,
        )
        if tfs:
            work.extend(tfs)
            work = build_hvac_topology(work)
    return work


# ---------------------------------------------------------------------------
# Full extract_hvac parity wrapper (AI_Takeoff BE / hawee worker)
# ---------------------------------------------------------------------------

def enrich_hvac_with_extract_hvac(
    objects: list[dict[str, Any]],
    drawings: list[dict[str, Any]],
    *,
    ocr: dict[str, Any] | None = None,
    vector_text: dict[str, Any] | None = None,
    symbol_detections: list[dict[str, Any]] | None = None,
    page_width: float | None = None,
    page_height: float | None = None,
    page_number: int = 1,
    graph_id: str | None = None,
    axis_id: str | None = None,
    document_id: str | None = None,
    path_file: str = "page.pdf",
    page_count: int = 1,
    config_overrides: dict[str, Any] | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """Run ``extract_hvac`` downstream calibration, DN/EI propagation, 12 text fittings, elbow angles,
    ``Miệng gió`` dampers, symbol noise merge, ``normalized_objects``, ``text_result``, and ``graph``
    on OpenStroke-predicted polygons — preserving 100% FE parity while replacing layer+duct detection.
    """
    from extract_duct.hvac.detect_pipeline_full.config import Config
    from extract_duct.hvac.detect_pipeline_full.layer_objects import (
        _parse_seed_line_segments,
        assign_ei_via_seed_lines,
        normalize_dimension_ocr_data,
        normalize_ei_ocr_data,
    )
    from extract_duct.hvac.detect_pipeline_full.relationships import (
        infer_dn_from_topology_links,
        name_round_elbows_by_angle,
    )
    from extract_hvac.contracts import ObjectMappingInput, PageContext, SymbolMergeInput
    from extract_hvac.detect_pipeline_full.dimension_calibration import (
        _dimension_entries,
        calibrate_pipe_dimensions,
        page_scale,
    )
    from extract_hvac.detect_pipeline_full.inner_dampers import add_inner_dampers
    from extract_hvac.detect_pipeline_full.text_fittings import add_text_fittings
    from extract_hvac.mapping import map_detected_objects, publish_detected_objects
    from extract_hvac.symbols import merge_hvac_symbols
    from extract_hvac.takeoff.graph import build_graph
    from extract_hvac.takeoff.page import installed_version, page_scale_k
    from extract_hvac.takeoff.text import build_text_result

    cfg = Config()
    if config_overrides:
        for k, v in config_overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    base_objs: list[dict[str, Any]] = []
    saved_dampers: list[dict[str, Any]] = []
    for raw_o in objects or ():
        o = copy.deepcopy(raw_o)
        sn = str(o.get("shape_name") or "").strip()
        if _is_text_fitting_name(sn) or o.get("text_fitting") is not None:
            continue
        if _is_damper_name(sn):
            saved_dampers.append(o)
            continue
        o["shape_name"] = _TO_INTERNAL_NAME.get(sn, sn)
        o.setdefault("layer", "__OPENSTROKE__")
        base_objs.append(o)

    work = build_hvac_topology(base_objs)

    dn_ready = False
    line_segs = None
    endpoint_to_segs = None
    raw_ocr = copy.deepcopy(ocr) if isinstance(ocr, dict) else None
    raw_vec = copy.deepcopy(vector_text) if isinstance(vector_text, dict) else None
    if raw_ocr is not None or raw_vec is not None:
        direct_src = raw_ocr if raw_ocr is not None else raw_vec
        vec_src = raw_vec if raw_vec is not None else direct_src
        line_segs, endpoint_to_segs = _parse_seed_line_segments(drawings)
        cal = calibrate_pipe_dimensions(
            work,
            drawings,
            normalize_dimension_ocr_data(copy.deepcopy(vec_src)),
            direct_assignment_data=normalize_dimension_ocr_data(copy.deepcopy(direct_src)),
            round_vector_text_data=copy.deepcopy(vec_src),
            round_direct_assignment_data=copy.deepcopy(direct_src),
            config=cfg,
            line_segs=line_segs,
            endpoint_to_segs=endpoint_to_segs,
        )
        dn_ready = bool(cal.get("success"))
    if raw_ocr is not None:
        assign_ei_via_seed_lines(
            work, drawings, normalize_ei_ocr_data(copy.deepcopy(raw_ocr)),
            line_segs=line_segs, endpoint_to_segs=endpoint_to_segs,
        )
    if dn_ready:
        infer_dn_from_topology_links(work, config=cfg)

    tf_src = raw_ocr if raw_ocr is not None else raw_vec
    dim_src = raw_vec if raw_vec is not None else tf_src
    if isinstance(tf_src, dict):
        add_text_fittings(
            work,
            tf_src,
            getattr(cfg, "PIPE_SIZED_TEXT_FITTING_NAMES", []),
            getattr(cfg, "TEXT_SIZED_TEXT_FITTING_NAMES", []),
            dimension_text_data=dim_src,
            noise_area_ratio=getattr(cfg, "TEXT_FITTING_NOISE_AREA_RATIO", 0.25),
            noise_min_samples=getattr(cfg, "TEXT_FITTING_NOISE_MIN_SAMPLES", 3),
            max_dimension_source_distance=getattr(cfg, "TEXT_FITTING_MAX_DIMENSION_SOURCE_DISTANCE", 20.0),
            match_inside_labels=getattr(cfg, "TEXT_FITTING_MATCH_INSIDE_LABELS", True),
            note_max_words=getattr(cfg, "TEXT_FITTING_NOTE_MAX_WORDS", 4),
            note_max_word_length=getattr(cfg, "TEXT_FITTING_NOTE_MAX_WORD_LENGTH", 7),
        )

    for o in work:
        sn = str(o.get("shape_name") or "").strip()
        o["shape_name"] = _TO_PUBLIC_NAME.get(sn, sn)
        o.setdefault("system_type", "ong_gio")

    name_round_elbows_by_angle(work, config=cfg)

    size_labels = (
        [entry["center"] for entry in _dimension_entries(normalize_dimension_ocr_data(copy.deepcopy(dim_src)))]
        if isinstance(dim_src, dict)
        else []
    )
    # 1) Add dampers saved by OpenStroke (filtered against size_labels & nested dedup) + closed single-rect candidates
    add_inner_dampers(work, saved_dampers, drawings, cfg, size_labels=size_labels)

    if symbol_detections:
        merged = merge_hvac_symbols(
            SymbolMergeInput(detected_shapes=work, detections=list(symbol_detections), config_overrides=dict(config_overrides or {}))
        )
        work = merged.detected_shapes

    for o in work:
        if str(o.get("layer") or "") == "__OPENSTROKE__":
            o["layer"] = ""

    w_pg = float(page_width or 0.0) or 1.0
    h_pg = float(page_height or 0.0) or 1.0
    page_ctx = PageContext(page_number=page_number, page_width=w_pg, page_height=h_pg, graph_id=graph_id, axis_id=axis_id)
    mapped = map_detected_objects(ObjectMappingInput(detected_shapes=work, page=page_ctx))
    published = publish_detected_objects(work, debug=debug)
    scale = page_scale(work)
    provider_outputs = {
        "ocr": ocr,
        "vector_text": vector_text,
        "symbol_detections": list(symbol_detections or []),
    }
    raw_out = {
        "status": "processed",
        "skip_reason": None,
        "page_number": page_number,
        "page_width": page_width,
        "page_height": page_height,
        "selected_ong_gio_layers": [],
        "selected_ong_nuoc_layers": [],
        "detected_shapes": published,
        "water_pipe_detected_shapes": [],
        "normalized_objects": mapped.objects,
        "scale": scale,
        "scale_k": page_scale_k({"scale": scale}),
        "provider_outputs": provider_outputs,
        "symbol_detection_count": len(symbol_detections or []),
        "diagnostics": {"drawing_count": len(drawings), "detected_shape_count": len(published), "no_layers": True},
    }
    raw_out["text_result"] = build_text_result(raw_out, page_number, installed_version())
    if document_id is not None and mapped.objects:
        raw_out["graph"] = build_graph(
            mapped.objects,
            page={"page_number": page_number, "page_width": page_width, "page_height": page_height,
                  "graph_id": graph_id or "g1", "axis_id": axis_id or "a1"},
            document={"document_id": document_id, "path_file": path_file, "page_count": page_count, "type_file": "pdf"},
        )
    else:
        raw_out["graph"] = []
    return raw_out


__all__ = [
    "ALL_TEXT_FITTING_NAMES",
    "PIPE_SIZED_TEXT_FITTINGS",
    "TEXT_SIZED_TEXT_FITTINGS",
    "build_hvac_topology",
    "enrich_hvac_standalone",
    "enrich_hvac_with_extract_hvac",
]
