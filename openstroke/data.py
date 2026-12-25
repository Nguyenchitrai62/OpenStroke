"""Training data: E0 pages -> serialized tokens -> random windows (augmented) -> batches with U-Net levels.

A page keeps only shapes with geometry, sorted by z-order of their centres. A training sample is a window
of ``window`` consecutive tokens of that order (a compact patch of the sheet). ``collate`` builds, per
window and per level, everything the models need on the CPU side (numpy), so the GPU only gathers:

- level 0: the tokens; level l >= 1: grid cells of ``LEVEL_CELLS[l]`` pt (Point Transformer V3 grid
  pooling via z-code shifts), each with its parent index from the level below and its mean position;
- per level, four serialization orders (z, z-transposed, Hilbert, Hilbert-transposed) as permutations.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import os

import numpy as np

from .objects import OFFSET_SCALE
from .features import FEATURE_NAMES, FEATURE_VERSION, N_FEATURES, SHAPE_POINTS, page_tokens, page_tokens_from_arrays, shape_points
from .layernames import MAX_TOKENS, layer_table
from .ribbon import canonicalize_triangulated_ribbons
from .serialize import ORDERS, codes, quantize, zorder

DATA_VERSION = f"{FEATURE_VERSION}p{SHAPE_POINTS}r1"
#: Grid cell (pt) of each pooled level. Level 0 is the shapes themselves (1 pt quantization).
LEVEL_CELLS = (1, 2, 8, 32, 128)
#: drawing flows; AI_Takeoff always knows which one a page is run in (LEDGER F14)
MODES = ("fire", "hvac", "plumbing")

_I = {n: i for i, n in enumerate(FEATURE_NAMES)}
DIR_COS, DIR_SIN = _I["dir_cos2"], _I["dir_sin2"]
#: features that are log1p(a length in pt): they follow a scale augmentation
LOG_LENGTH_FEATURES = [_I[k] for k in ("log_len", "log_bbox_w", "log_bbox_h", "log_bbox_diag", "nn_dist_log")]
LOG_WIDTH = _I["log_width"]  # log1p(10 * width)
STROKE = [_I["stroke_r"], _I["stroke_g"], _I["stroke_b"]]
FILL = [_I["fill_r"], _I["fill_g"], _I["fill_b"]]
HAS_STROKE, HAS_FILL = _I["has_stroke"], _I["has_fill"]
TYPE_COLS = [_I["type_s"], _I["type_f"], _I["type_fs"]]


def style_ids(x: np.ndarray) -> np.ndarray:
    """Page-local style group of each shape, like AI_Takeoff's synthetic ``layer_1`` (shape_color_R_G_B_width_W):
    stroke colour, fill colour, width and kind, from the raw (un-normalised) features."""

    n = len(x)
    if not n:
        return np.zeros(0, np.int64)
    sf = np.round(x[:, STROKE + FILL], 3)
    lw = np.round(x[:, LOG_WIDTH], 3)
    hsf = x[:, [HAS_STROKE, HAS_FILL]]
    tc = x[:, TYPE_COLS]
    sf_i = np.rint(sf * 1000.0).astype(np.int64)
    lw_i = np.rint(lw * 1000.0).astype(np.int64)
    if (
        int(sf_i.min()) >= 0 and int(sf_i.max()) <= 1000
        and int(lw_i.min()) >= 0 and int(lw_i.max()) <= 50000
        and np.all((hsf == 0.0) | (hsf == 1.0))
        and np.all((tc == 0.0) | (tc == 1.0))
    ):
        # Fast exact lexicographic packing into a single int64 via order-preserving stroke/fill RGB IDs (~1.6x faster than void(18))
        ks = ((sf_i[:, 0] << 20) | (sf_i[:, 1] << 10) | sf_i[:, 2]).astype(np.uint32)
        kf = ((sf_i[:, 3] << 20) | (sf_i[:, 4] << 10) | sf_i[:, 5]).astype(np.uint32)
        if ks.min() == ks.max():
            si = np.zeros(n, dtype=np.int64)
            ns = 1
        else:
            us, si = np.unique(ks, return_inverse=True)
            ns = len(us)
        if kf.min() == kf.max():
            fi = np.zeros(n, dtype=np.int64)
            nf = 1
        else:
            uf, fi = np.unique(kf, return_inverse=True)
            nf = len(uf)
        if ns < (1 << 20) and nf < (1 << 20):
            hsf_b = (hsf[:, 0].astype(np.int64) << 1) | hsf[:, 1].astype(np.int64)
            tc_b = (tc[:, 0].astype(np.int64) << 2) | (tc[:, 1].astype(np.int64) << 1) | tc[:, 2].astype(np.int64)
            key64 = (si.astype(np.int64) << 41) | (fi.astype(np.int64) << 21) | (hsf_b << 19) | (lw_i << 3) | tc_b
            _, inv = np.unique(key64, return_inverse=True)
            return inv.reshape(-1).astype(np.int64)
    if (
        int(sf_i.min()) >= -10000 and int(sf_i.max()) <= 50000
        and int(lw_i.min()) >= -10000 and int(lw_i.max()) <= 50000
        and np.all((hsf == 0.0) | (hsf == 1.0))
        and np.all((tc == 0.0) | (tc == 1.0))
    ):
        # Fallback for negative / >1.0 RGB values: exact lexicographic 18-byte big-endian unsigned view
        packed = np.empty((n, 9), dtype=">u2")
        packed[:, :6] = (sf_i + 10000).astype(np.uint16)
        packed[:, 6] = ((hsf[:, 0].astype(np.uint16) << 1) | hsf[:, 1].astype(np.uint16))
        packed[:, 7] = (lw_i + 10000).astype(np.uint16)
        packed[:, 8] = ((tc[:, 0].astype(np.uint16) << 2) | (tc[:, 1].astype(np.uint16) << 1) | tc[:, 2].astype(np.uint16))
        view = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1] * 2))).ravel()
        _, inv = np.unique(view, return_inverse=True)
        return inv.reshape(-1).astype(np.int64)
    key = np.concatenate([sf, hsf, lw[:, None], tc], axis=1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.int64)


@dataclass
class Page:
    stem: str
    mode: str
    x: np.ndarray  # (n, F) float32
    xy: np.ndarray  # (n, 2) float32 centres, pt
    pts: np.ndarray  # (n, P, 2) float16, shape points relative to the centre
    layer: np.ndarray  # (n,) int64
    label: np.ndarray  # (n,) uint8
    length: np.ndarray  # (n,) float32
    index: np.ndarray  # (n,) int64: position in the payload's shape list
    ltab: np.ndarray | None = None  # (n_layers, MAX_TOKENS) hashed tokens of each layer name (layernames.py)
    style: np.ndarray | None = None  # (n,) int64 style group: colour + fill + width + type (AI_Takeoff "layer_1")
    edges: np.ndarray | None = None  # (E, 2) int64 linked token positions (graph.py: endpoint / dash gap / tee)
    ekind: np.ndarray | None = None  # (E,) int64 kind bits of each link (1 endpoint, 2 gap, 4 tee, 8 facing)
    ylayer: np.ndarray | None = None  # (n,) float32: 1 if the shape's layer is a pipe layer of the page (layer head, E24)
    lw: np.ndarray | None = None  # (n,) float32 loss weight of each shape (E36 ``coincide``: 0 for coincident true shapes)
    ocls: np.ndarray | None = None  # (n,) int64 HVAC object class of the shape (objects.HVAC_CLASSES, 0 none; E62)
    octr: np.ndarray | None = None  # (n, 2) float64 centre of that object, pt, page frame (NaN none)
    oinst: np.ndarray | None = None  # (n,) int64 GT object index of the shape (-1 none; OpenStroke30 closure / edge losses)
    pieces: dict | None = None  # OpenStroke34: pieces of the candidate shapes (attach_pieces), sorted by their shape's position
    pair_teacher: np.ndarray | None = None  # training-only probabilities in page token order (E132)
    mseg: dict | None = None  # OpenStroke66 (F361): compact exact CAD segments for multi-segment stroked shapes (explode_aug)
    poly68: dict | None = None  # OpenStroke68 (F365): cached closed-polygon B-Rep graph (bdry_pos/int_pos in page positions)
    gt_poly68: dict | None = None  # OpenStroke68 (F365): verified closed GT polygons for live Val POLY50/POLY75 evaluation
    npz_path: str | None = None  # OpenStroke68 (F365): source .npz path for full-page live Val B-Rep proposal evaluation

    def __post_init__(self):
        if self.style is None:
            self.style = style_ids(self.x)
        if self.ylayer is None:
            self.ylayer = layer_targets(self.layer, self.label, self.length)

    def __len__(self) -> int:
        return len(self.x)


def layer_targets(layer: np.ndarray, label: np.ndarray, length: np.ndarray, share: float = 0.5) -> np.ndarray:
    """Per shape: 1 when its layer has >= ``share`` of its length true on this page (the oracle of
    ``research/probes/layer_probe.py``), else 0."""

    lid = np.asarray(layer, np.int64)
    if not len(lid):
        return np.zeros(0, np.float32)
    L = np.asarray(length, np.float64)
    tot = np.bincount(lid, weights=L)
    tru = np.bincount(lid, weights=L * (np.asarray(label) > 0), minlength=len(tot))
    return (tru >= share * np.maximum(tot, 1e-9)).astype(np.float32)[lid]


def coincident_weights(page: Page, share: float = 0.2) -> np.ndarray:
    """E36 (LEDGER F41): loss weight 0 for a true shape whose (layer, style) group is mostly background on this page (< ``share``
    of the group's length true): a wall / grid / text stroke that only lies under a pipe line. The label rule makes it true by
    geometry, not by how it is drawn; the post-processing recovers it from the predicted pipe strokes. Every other shape 1."""

    g = np.unique(np.c_[page.layer, page.style], axis=0, return_inverse=True)[1].ravel()
    L = page.length.astype(np.float64)
    y = page.label > 0
    frac = (np.bincount(g, weights=L * y) / np.maximum(np.bincount(g, weights=L), 1e-9))[g]
    return np.where(y & (frac < share), 0.0, 1.0).astype(np.float32)


def viewer_isolated_weights(page: Page, max_duct_diag: float = 30.0, pad: float = 2.0) -> np.ndarray:
    """OpenStroke42 (F235): on Viewer Labels V1 train pages (``vw_*`` only; never GT or val), assign loss weight 0 (ignore)
    to strokes of 0-neighbor isolated fittings (``ocls != 1``) or small isolated boxes (bbox diagonal <= ``max_duct_diag`` pt).

    GT5 has 0.0% isolated fittings vs Viewer V1's 10% floating grille/diffuser boxes labeled ``Chân rẽ``; ignoring those noisy
    isolated boxes during training stops the model from scoring floating diffusers/grilles at p=0.96-1.00 on unseen OOD PDFs.
    """
    import shapely

    n = len(page)
    w = np.ones(n, dtype=np.float32)
    if n == 0 or not str(page.stem).startswith("vw_") or page.oinst is None or page.ocls is None:
        return w
    valid = (page.label > 0) & (page.oinst >= 0)
    if not valid.any():
        return w
    idx = np.flatnonzero(valid)
    ord_i = np.argsort(page.oinst[idx], kind="stable")
    idx_s = idx[ord_i]
    oi_s = page.oinst[idx_s]
    chg = np.flatnonzero(oi_s[1:] != oi_s[:-1]) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(oi_s)]

    # Compute exact 2D bounding boxes from each stroke's 16 sampled points
    pts_abs = page.xy[idx_s, None, :].astype(np.float64) + page.pts[idx_s].astype(np.float64)
    s_x0 = pts_abs[..., 0].min(axis=1)
    s_y0 = pts_abs[..., 1].min(axis=1)
    s_x1 = pts_abs[..., 0].max(axis=1)
    s_y1 = pts_abs[..., 1].max(axis=1)

    boxes = []
    diags = []
    clss = []
    slices = []
    for a, b in zip(starts.tolist(), ends.tolist()):
        x0, y0 = float(s_x0[a:b].min()), float(s_y0[a:b].min())
        x1, y1 = float(s_x1[a:b].max()), float(s_y1[a:b].max())
        boxes.append(shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        diags.append(float(np.hypot(x1 - x0, y1 - y0)))
        clss.append(int(page.ocls[idx_s[a]]))
        slices.append((a, b))
    if not boxes:
        return w
    arr = np.asarray(boxes, dtype=object)
    tree = shapely.STRtree(arr)
    ti, tj = tree.query(arr, predicate="intersects")
    has_nb = np.zeros(len(boxes), dtype=bool)
    if len(ti):
        has_nb[ti[ti != tj]] = True
    for k_i, (a, b) in enumerate(slices):
        if not has_nb[k_i] and (clss[k_i] != 1 or diags[k_i] <= max_duct_diag):
            w[idx_s[a:b]] = 0.0
    return w


def attach_graph(page: Page, npz: Path, n_shapes: int, cache: Path | None = None, *, facing: bool = False,
                 contact: bool = False) -> Page:
    """Link graph of the page (built once by ``openstroke build-graph``, or now) as token positions."""

    from .graph import load_or_build, to_positions

    e, k = load_or_build(npz, cache, facing=facing, contact=contact)
    page.edges, page.ekind = to_positions(e, k, page.index, n_shapes)
    return page


def attach_objects(page: Page, raw, *, pieces: bool = True) -> Page:
    """E62: object class and centre of each shape, when the npz has them (``objects.object_dataset``). OpenStroke34: pieces too."""

    keys = raw.files if hasattr(raw, "files") else raw
    if "ocls" in keys:
        page.ocls = raw["ocls"][page.index].astype(np.int64)
        page.octr = (raw["octr"][page.index].astype(np.float64) if "octr" in keys
                     else np.full((len(page.index), 2), np.nan, dtype=np.float64))
        if "oinst" in keys:
            page.oinst = raw["oinst"][page.index].astype(np.int64)
    return attach_pieces(page, raw) if pieces else page


#: OpenStroke34: window entries holding one row per piece (kept whole by drop / reorder, like the tables)
PIECE_KEYS = ("ppos", "ppts", "plen", "pcur", "pfg", "pcls", "pinst", "pid", "pedges", "pekind")
PIECE_FEATS = 22   # piece_features: 16 normalised points, log length, curved, doubled-angle direction (2), offset to its shape (2)


def attach_pieces(page: Page, raw) -> Page:
    """OpenStroke34 (F187): the pieces of the npz (tools/make_e12.py; payload shape index -> page position), sorted by position; pieces of
    shapes the page drops are dropped, links remapped; ``pid`` = the piece's row in the npz (for saving outputs)."""
    if "pc_shape" not in raw:
        return page
    n = len(raw["shape_offsets"]) - 1
    inv = np.full(n, -1, np.int64)
    inv[page.index] = np.arange(len(page.index))
    pos = inv[raw["pc_shape"].astype(np.int64)]
    keep = np.flatnonzero(pos >= 0)
    order = keep[np.argsort(pos[keep], kind="stable")]
    new = np.full(len(pos), -1, np.int64)
    new[order] = np.arange(len(order))
    e = raw["pc_edges"].astype(np.int64).reshape(-1, 2)
    kind = raw["pc_ekind"].astype(np.int64) if "pc_ekind" in raw else np.ones(len(e), np.int64)   # 1 touch, 2 facing
    e = new[e]
    ok = (e >= 0).all(1)
    e, kind = e[ok], kind[ok]
    page.pieces = {"ppos": pos[order], "ppts": raw["pc_pts"][order].astype(np.float32), "plen": raw["pc_len"][order].astype(np.float32),
                   "pcur": raw["pc_cur"][order].astype(np.float32), "pfg": raw["pc_fg"][order].astype(np.float32),
                   "pcls": raw["pc_cls"][order].astype(np.int64), "pinst": raw["pc_inst"][order].astype(np.int64),
                   "pid": order.astype(np.int64), "pedges": e, "pekind": kind}
    return page


def window_pieces(page: Page, start: int, stop: int) -> dict:
    """Pieces whose shape lies in positions [start, stop), links between them as window-local piece indices."""
    pc = page.pieces
    if pc is None:
        return {}
    a, b = np.searchsorted(pc["ppos"], [start, stop], side="left")
    out = {k: pc[k][a:b].copy() for k in PIECE_KEYS if k not in ("pedges", "pekind")}
    e = pc["pedges"]
    m = (e >= a).all(1) & (e < b).all(1)
    out["pedges"] = e[m] - a
    out["pekind"] = pc["pekind"][m]
    return out


def piece_features(pts: np.ndarray, length: np.ndarray, curved: np.ndarray, shape_xy: np.ndarray) -> np.ndarray:
    """(P, PIECE_FEATS): the piece's points about its centre / its length (16), log length, curved, doubled-angle direction of its chord,
    offset of its centre from its shape's centre (/ 50 pt, clipped)."""
    c = pts.mean(1)
    s = np.maximum(length, 1e-3)[:, None, None]
    rel = ((pts - c[:, None]) / s).reshape(len(pts), pts.shape[1] * 2)
    d = pts[:, -1] - pts[:, 0]
    ang = np.arctan2(d[:, 1], d[:, 0])
    off = np.clip((c - shape_xy) / 50.0, -5, 5)
    return np.c_[rel, np.log1p(length)[:, None] / 3.0, curved[:, None], np.cos(2 * ang)[:, None], np.sin(2 * ang)[:, None], off].astype(np.float32)


def piece_batch(windows: list[dict], pos: np.ndarray) -> dict:
    """OpenStroke34: the pieces of a batch. ``pos``: (B, N) page position of each batch token (-1 padding). Pieces whose shape is not a
    token of the batch (dropped by augmentation, swapped away) are left out. -> pc_tok (B, P) token index (-1 pad), pc_feat, pc_c (centre,
    window frame / 100), pc_fg, pc_cls, pc_inst, pc_len, pc_id (npz row), pc_mask, pc_e (B, E, 2) local piece links, pc_emask."""
    B = len(windows)
    per = []
    for b, w in enumerate(windows):
        if "ppos" not in w or not len(w["ppos"]) or not len(w["pos"]):
            per.append(None)
            continue
        lo, hi = int(w["pos"].min()), int(w["pos"].max())
        tok = np.full(hi - lo + 1, -1, np.int64)
        row = pos[b]
        ok = (row >= lo) & (row <= hi)
        tok[row[ok] - lo] = np.flatnonzero(ok)
        xyi = np.full(hi - lo + 1, -1, np.int64)
        xyi[w["pos"] - lo] = np.arange(len(w["pos"]))
        pp = w["ppos"]
        inside = (pp >= lo) & (pp <= hi)
        t = np.where(inside, tok[np.clip(pp - lo, 0, hi - lo)], -1)
        r = np.where(inside, xyi[np.clip(pp - lo, 0, hi - lo)], -1)
        keep = (t >= 0) & (r >= 0)
        remap = np.full(len(pp), -1, np.int64)
        remap[keep] = np.arange(int(keep.sum()))
        e = remap[w["pedges"]] if len(w["pedges"]) else np.zeros((0, 2), np.int64)
        ek = w.get("pekind", np.ones(len(e), np.int64))
        if len(e):
            ok_e = (e >= 0).all(1)
            e, ek = e[ok_e], ek[ok_e]
        xy = w["xy"]
        centre = (xy.min(0) + xy.max(0)) / 2
        pts = w["ppts"][keep]
        per.append({"tok": t[keep], "feat": piece_features(pts, w["plen"][keep], w["pcur"][keep], xy[r[keep]]),
                    "c": ((pts.mean(1) - centre) / 100.0).astype(np.float32), "fg": w["pfg"][keep], "cls": w["pcls"][keep],
                    "inst": w["pinst"][keep], "len": w["plen"][keep], "id": w["pid"][keep], "e": e, "ek": ek})
    P = max([1] + [len(q["tok"]) for q in per if q is not None])
    E = max([1] + [len(q["e"]) for q in per if q is not None])
    out = {"pc_tok": np.full((B, P), -1, np.int64), "pc_feat": np.zeros((B, P, PIECE_FEATS), np.float32), "pc_c": np.zeros((B, P, 2), np.float32),
           "pc_fg": np.zeros((B, P), np.float32), "pc_cls": np.full((B, P), -1, np.int64), "pc_inst": np.full((B, P), -1, np.int64),
           "pc_len": np.zeros((B, P), np.float32), "pc_id": np.full((B, P), -1, np.int64), "pc_mask": np.zeros((B, P), bool),
           "pc_e": np.zeros((B, E, 2), np.int64), "pc_emask": np.zeros((B, E), bool), "pc_ek": np.zeros((B, E), np.int64)}
    for b, q in enumerate(per):
        if q is None:
            continue
        k = len(q["tok"])
        out["pc_tok"][b, :k] = q["tok"]
        out["pc_feat"][b, :k] = q["feat"]
        out["pc_c"][b, :k] = q["c"]
        out["pc_fg"][b, :k] = q["fg"]
        out["pc_cls"][b, :k] = q["cls"]
        out["pc_inst"][b, :k] = q["inst"]
        out["pc_len"][b, :k] = q["len"]
        out["pc_id"][b, :k] = q["id"]
        out["pc_mask"][b, :k] = True
        out["pc_e"][b, :len(q["e"])] = q["e"]
        out["pc_emask"][b, :len(q["e"])] = True
        out["pc_ek"][b, :len(q["e"])] = q["ek"]
    return out


def page_from_arrays(raw, stem: str, mode: str | None = None, graph: bool | str = False, no_layers: bool = False,
                     *, pieces: bool = True) -> Page:
    """In-memory equivalent of ``page_from_npz`` (avoids writing/reading temporary ``.npz`` & graph cache on inference).
    Runs independent C++/NumPy feature extraction, arc-length resampling, and link graph concurrently for large pages."""
    orig_length = np.asarray(raw["length"], dtype=np.float32)
    canon, _ = canonicalize_triangulated_ribbons(raw)
    n_shapes = len(canon["shape_offsets"]) - 1
    facing = graph in ("continuation", "facing")
    if n_shapes >= 4096:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=3 if graph else 2) as ex:
            f_tok = ex.submit(page_tokens_from_arrays, canon, mode, no_layers)
            f_pts = ex.submit(shape_points, canon["segments"], canon["shape_offsets"])
            f_grp = None
            if graph:
                from .graph import shape_graph_from_arrays

                f_grp = ex.submit(shape_graph_from_arrays, canon, facing=facing, contact=graph == "contact")
            t = f_tok.result()
            pts = f_pts.result()
            eg = f_grp.result() if f_grp is not None else None
    else:
        t = page_tokens_from_arrays(canon, mode, no_layers=no_layers)
        pts = shape_points(canon["segments"], canon["shape_offsets"])
        eg = None
        if graph:
            from .graph import shape_graph_from_arrays

            eg = shape_graph_from_arrays(canon, facing=facing, contact=graph == "contact")
    idx = np.flatnonzero(t.keep)
    if len(idx):
        idx = idx[np.argsort(zorder(quantize(t.xy[idx].astype(np.float64))), kind="stable")]
    # Preserve original raw shape lengths in Page.length for exact metric continuity across dataset versions (F270)
    page = Page(stem, t.mode, t.x[idx], t.xy[idx], pts[idx].astype(np.float16), t.layer[idx], t.label[idx],
                orig_length[idx], idx, layer_table(np.array([""]) if no_layers else raw["layer_names"]))
    attach_objects(page, raw, pieces=pieces)
    if eg is not None:
        from .graph import to_positions

        page.edges, page.ekind = to_positions(eg[0], eg[1], page.index, n_shapes)
    return page


def page_from_npz(npz: Path, stem: str, mode: str, graph: bool | str = False, graph_cache: Path | None = None,
                  no_layers: bool = False, *, pieces: bool = True) -> Page:
    """Shapes with geometry, features and arc samples, in z-order of their centres (train, val and inference)."""

    with np.load(npz) as raw:
        orig_length = np.asarray(raw["length"], dtype=np.float32)
        canon, _ = canonicalize_triangulated_ribbons(raw)
        t = page_tokens_from_arrays(canon, mode, no_layers=no_layers)
        pts = shape_points(canon["segments"], canon["shape_offsets"])
        idx = np.flatnonzero(t.keep)
        if len(idx):
            idx = idx[np.argsort(zorder(quantize(t.xy[idx].astype(np.float64))), kind="stable")]
        page = Page(stem, mode, t.x[idx], t.xy[idx], pts[idx].astype(np.float16), t.layer[idx], t.label[idx],
                    orig_length[idx], idx, layer_table(np.array([""]) if no_layers else raw["layer_names"]))
        attach_objects(page, raw, pieces=pieces)
        n_shapes = len(canon["shape_offsets"]) - 1
    return attach_graph(page, npz, n_shapes, graph_cache, facing=graph in ("continuation", "facing"),
                        contact=graph == "contact") if graph else page


def page_cache_name(stem: str, no_layers: bool = False) -> str:
    """Feature cache file of a page; F279: pages read with the ribbon canonicalizer off get their own name."""
    from .ribbon import cache_tag

    tag = cache_tag()
    return f"{stem}.{DATA_VERSION}{tag}{'.nl' if no_layers else ''}.npz"


def attach_multi_segments(page: Page, raw, *, max_nseg: int = 32) -> Page:
    """OpenStroke66 (F361): attach exact CAD segments of multi-segment stroked shapes (``2 <= nseg <= max_nseg``)
    in page token order so ``explode_polylines_window`` breaks AutoCAD polylines into bit-exact Revit ``nseg = 1``
    line segments with 0.000 pt corner error and zero dataset rebuild."""
    keys = raw.files if hasattr(raw, "files") else raw
    if not len(page) or "segments" not in keys or "shape_offsets" not in keys or "type_code" not in keys:
        return page
    off = np.asarray(raw["shape_offsets"], dtype=np.int64)
    tc = np.asarray(raw["type_code"])
    pidx = np.asarray(page.index, dtype=np.int64)
    nseg = off[pidx + 1] - off[pidx]
    is_m = (tc[pidx] == 0) & (nseg >= 2) & (nseg <= int(max_nseg))
    m_pos = np.flatnonzero(is_m).astype(np.int32)
    if not len(m_pos):
        page.mseg = {"ms_pos": m_pos, "ms_off": np.zeros(1, dtype=np.int32), "ms_seg": np.zeros((0, 4), dtype=np.float32)}
        return page
    m_raw = pidx[m_pos]
    m_cnt = nseg[m_pos].astype(np.int64)
    ms_off = np.empty(len(m_pos) + 1, dtype=np.int32)
    ms_off[0] = 0
    np.cumsum(m_cnt, out=ms_off[1:])
    tot = int(ms_off[-1])
    starts = off[m_raw]
    seg_idx = np.repeat(starts - ms_off[:-1].astype(np.int64), m_cnt) + np.arange(tot, dtype=np.int64)
    ms_seg = np.asarray(raw["segments"][seg_idx], dtype=np.float32)
    page.mseg = {"ms_pos": m_pos, "ms_off": ms_off, "ms_seg": ms_seg}
    return page


def window_mseg(page: Page, start: int, stop: int) -> dict:
    """Slice exact multi-segment table for positions ``[start, stop)`` in O(log K)."""
    ms = page.mseg
    if ms is None or not len(ms["ms_pos"]):
        return {}
    a = int(np.searchsorted(ms["ms_pos"], start, side="left"))
    b = int(np.searchsorted(ms["ms_pos"], stop, side="left"))
    if a >= b:
        return {}
    s0, s1 = int(ms["ms_off"][a]), int(ms["ms_off"][b])
    return {
        "ms_pos": ms["ms_pos"][a:b],
        "ms_off": (ms["ms_off"][a : b + 1] - s0).astype(np.int32),
        "ms_seg": ms["ms_seg"][s0:s1],
    }


def attach_poly68(
    page: Page,
    npz: Path,
    gt_path: Path | None,
    cache: Path | None,
    obj_class_names: list[str] | tuple[str, ...],
    *,
    n_shapes: int | None = None,
    load_train_cache: bool = True,
    poly_ver: int = 68,
) -> Page:
    """OpenStroke68/69-Poly (F365/F367): attach cached closed-polygon B-Rep graph (remapped to page token positions)
    and verified GT closed polygons for live Val ``POLY50``/``POLY75`` evaluation."""
    from .poly_brep import load_gt_polygons, load_or_build_poly68_cache

    page.npz_path = str(npz)
    if gt_path is not None and Path(gt_path).is_file():
        page.gt_poly68 = load_gt_polygons(gt_path, obj_class_names)
    if not load_train_cache or gt_path is None or not Path(gt_path).is_file():
        return page
    if int(poly_ver) >= 69:
        from .poly_brep_v69 import load_or_build_poly69_cache

        pc = load_or_build_poly69_cache(npz, gt_path, cache, obj_class_names)
    else:
        pc = load_or_build_poly68_cache(npz, gt_path, cache, obj_class_names)
    if pc is None or not len(pc.get("poly_geo", ())):
        return page

    # Map original .npz shape indices -> page token positions 0..len(page)-1
    n_sh = int(n_shapes) if n_shapes is not None else (int(page.index.max()) + 1 if len(page.index) else 0)
    if n_sh <= 0:
        return page
    inv = np.full(n_sh, -1, dtype=np.int32)
    valid_idx = page.index < n_sh
    inv[page.index[valid_idx]] = np.flatnonzero(valid_idx).astype(np.int32)

    bs0 = pc["bdry_s"].astype(np.int64)
    bok = (bs0 >= 0) & (bs0 < n_sh)
    bpos = np.full(len(bs0), -1, dtype=np.int32)
    bpos[bok] = inv[bs0[bok]]
    bm = bpos >= 0

    is0 = pc["int_s"].astype(np.int64)
    iok = (is0 >= 0) & (is0 < n_sh)
    ipos = np.full(len(is0), -1, dtype=np.int32)
    ipos[iok] = inv[is0[iok]]
    im = ipos >= 0

    page.poly68 = {
        "poly_geo": np.asarray(pc["poly_geo"], dtype=np.float32),
        "poly_roi_xy": np.asarray(pc["poly_roi_world"], dtype=np.float32),
        "poly_center": np.asarray(pc["poly_center_world"], dtype=np.float32),
        "bdry_p": pc["bdry_p"][bm].astype(np.int32),
        "bdry_pos": bpos[bm].astype(np.int64),
        "bdry_w": pc["bdry_w"][bm].astype(np.float32),
        **({"bdry_m": pc["bdry_m"][bm].astype(np.uint8)} if "bdry_m" in pc else {}),   # v69 candidate edges
        "int_p": pc["int_p"][im].astype(np.int32),
        "int_pos": ipos[im].astype(np.int64),
        "int_w": pc["int_w"][im].astype(np.float32),
        "adj_ij": pc["adj_ij"].astype(np.int32),
        "adj_feat": pc["adj_feat"].astype(np.float32),
        "ov_ij": pc["ov_ij"].astype(np.int32),
        "ov_feat": pc["ov_feat"].astype(np.float32),
        "y_cls": pc["y_cls"].astype(np.int16),
        "y_iou": pc["y_iou"].astype(np.float32),
        "y_ov": pc["y_ov"].astype(np.int8),
    }
    return page


def _set_poly_log_m(geo: np.ndarray, M: int) -> None:
    if len(geo) == 0:
        return
    val = np.float32(np.log1p(M) / 7.0)
    if geo.shape[1] == 28:
        geo[:, 17] = val
    elif geo.shape[1] >= 76:
        geo[:, 75] = val


def _empty_poly68(geo_dim: int | None = None, ov_dim: int | None = None) -> dict[str, np.ndarray]:
    from .poly_brep import POLY_ADJ_DIM, POLY_GEO_DIM, POLY_OV_DIM, POLY_ROI_N

    gd = int(geo_dim) if geo_dim else POLY_GEO_DIM
    od = int(ov_dim) if ov_dim else POLY_OV_DIM
    return {
        "poly_geo": np.zeros((0, gd), dtype=np.float32),
        "poly_roi_xy": np.zeros((0, POLY_ROI_N, 2), dtype=np.float32),
        "poly_center": np.zeros((0, 2), dtype=np.float32),
        "bdry_p": np.zeros(0, dtype=np.int32),
        "bdry_pos": np.zeros(0, dtype=np.int64),
        "bdry_w": np.zeros(0, dtype=np.float32),
        **({"bdry_m": np.zeros(0, dtype=np.uint8)} if gd >= 76 else {}),
        "int_p": np.zeros(0, dtype=np.int32),
        "int_pos": np.zeros(0, dtype=np.int64),
        "int_w": np.zeros(0, dtype=np.float32),
        "adj_ij": np.zeros((0, 2), dtype=np.int32),
        "adj_feat": np.zeros((0, POLY_ADJ_DIM), dtype=np.float32),
        "ov_ij": np.zeros((0, 2), dtype=np.int32),
        "ov_feat": np.zeros((0, od), dtype=np.float32),
        "y_cls": np.zeros(0, dtype=np.int16),
        "y_iou": np.zeros(0, dtype=np.float32),
        "y_ov": np.zeros(0, dtype=np.int8),
    }


def _empty_poly_like(p68: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    if p68 is not None and "poly_geo" in p68 and "ov_feat" in p68:
        return _empty_poly68(p68["poly_geo"].shape[1], p68["ov_feat"].shape[1])
    return _empty_poly68()


def _subset_poly68(p68: dict[str, np.ndarray] | None, keep_p: np.ndarray) -> dict[str, np.ndarray]:
    """Slice ``poly68`` to integer polygon indices ``keep_p`` and remap all incidence / adjacency / overlap indices."""
    if p68 is None or len(keep_p) == 0 or len(p68["poly_geo"]) == 0:
        return _empty_poly_like(p68)
    M_all = len(p68["poly_geo"])
    kp = np.asarray(keep_p, dtype=np.int64)
    M = len(kp)
    o2n = np.full(M_all, -1, dtype=np.int32)
    o2n[kp] = np.arange(M, dtype=np.int32)

    bp = o2n[p68["bdry_p"]]
    bm = bp >= 0
    ip = o2n[p68["int_p"]]
    im = ip >= 0

    a0 = p68["adj_ij"]
    if len(a0):
        an = o2n[a0]
        am = (an[:, 0] >= 0) & (an[:, 1] >= 0)
        adj_ij, adj_f = an[am], p68["adj_feat"][am].copy()
    else:
        adj_ij, adj_f = a0.copy(), p68["adj_feat"].copy()

    o0 = p68["ov_ij"]
    if len(o0):
        on = o2n[o0]
        om = (on[:, 0] >= 0) & (on[:, 1] >= 0)
        ov_ij, ov_f, y_ov = on[om], p68["ov_feat"][om].copy(), p68["y_ov"][om].copy()
    else:
        ov_ij, ov_f, y_ov = o0.copy(), p68["ov_feat"].copy(), p68["y_ov"].copy()

    geo = p68["poly_geo"][kp].copy()
    _set_poly_log_m(geo, M)
    return {
        "poly_geo": geo,
        "poly_roi_xy": p68["poly_roi_xy"][kp].copy(),
        "poly_center": p68["poly_center"][kp].copy(),
        "bdry_p": bp[bm],
        "bdry_pos": p68["bdry_pos"][bm].astype(np.int64, copy=True),
        "bdry_w": p68["bdry_w"][bm].copy(),
        **({"bdry_m": p68["bdry_m"][bm].copy()} if "bdry_m" in p68 else {}),
        "int_p": ip[im],
        "int_pos": p68["int_pos"][im].astype(np.int64, copy=True),
        "int_w": p68["int_w"][im].copy(),
        "adj_ij": adj_ij,
        "adj_feat": adj_f,
        "ov_ij": ov_ij,
        "ov_feat": ov_f,
        "y_cls": p68["y_cls"][kp].copy(),
        "y_iou": p68["y_iou"][kp].copy(),
        "y_ov": y_ov,
    }


def _transform_poly68_geo(
    p68: dict[str, np.ndarray] | None,
    *,
    fliplr: bool = False,
    rot90_k: int = 0,
    theta: float = 0.0,
    scale: float = 1.0,
    pivot: np.ndarray | None = None,
    shift: np.ndarray | None = None,
) -> None:
    """In-place exact affine update of ``poly68['poly_roi_xy']``, ``poly_center``, and scale columns of ``poly_geo``."""
    if p68 is None or not len(p68["poly_geo"]):
        return
    roi = p68["poly_roi_xy"]
    ctr = p68["poly_center"]
    if pivot is not None:
        pv = np.asarray(pivot, dtype=np.float32)
        roi -= pv[None, None, :]
        ctr -= pv[None, :]
    if fliplr:
        roi[..., 0] = -roi[..., 0]
        ctr[:, 0] = -ctr[:, 0]
    k = int(rot90_k) & 3
    if k == 2:
        roi *= -1.0
        ctr *= -1.0
    elif k == 1:
        r0 = roi[..., 0].copy(); roi[..., 0] = -roi[..., 1]; roi[..., 1] = r0
        c0 = ctr[:, 0].copy(); ctr[:, 0] = -ctr[:, 1]; ctr[:, 1] = c0
    elif k == 3:
        r0 = roi[..., 0].copy(); roi[..., 0] = roi[..., 1]; roi[..., 1] = -r0
        c0 = ctr[:, 0].copy(); ctr[:, 0] = ctr[:, 1]; ctr[:, 1] = -c0
    if abs(theta) > 1e-7:
        c, s = float(np.cos(theta)), float(np.sin(theta))
        r0 = roi[..., 0].copy()
        roi[..., 0] = (r0 * c - roi[..., 1] * s).astype(roi.dtype, copy=False)
        roi[..., 1] = (r0 * s + roi[..., 1] * c).astype(roi.dtype, copy=False)
        c0 = ctr[:, 0].copy()
        ctr[:, 0] = (c0 * c - ctr[:, 1] * s).astype(ctr.dtype, copy=False)
        ctr[:, 1] = (c0 * s + ctr[:, 1] * c).astype(ctr.dtype, copy=False)
    if pivot is not None:
        pv = np.asarray(pivot, dtype=np.float32)
        roi += pv[None, None, :]
        ctr += pv[None, :]
    if shift is not None:
        sh = np.asarray(shift, dtype=np.float32)
        roi += sh[None, None, :]
        ctr += sh[None, :]
    sf = float(scale)
    if abs(sf - 1.0) > 1e-6:
        roi *= sf
        ctr *= sf
        geo = p68["poly_geo"]
        if geo.shape[1] == 28:
            lsf = float(np.log(max(sf, 1e-3)))
            geo[:, 0] = np.maximum(0.0, geo[:, 0] + (2.0 * lsf) / 10.0)
            geo[:, 1] = np.maximum(0.0, geo[:, 1] + lsf / 6.0)
            geo[:, 2] = np.maximum(0.0, geo[:, 2] + lsf / 5.0)
            geo[:, 3] = np.maximum(0.0, geo[:, 3] + lsf / 6.0)
        elif geo.shape[1] >= 76:
            # Exact log1p(expm1(x) * sf**exp) update on the 6 absolute scale columns of FEATURES_63
            s_eff = max(sf, 1e-3)
            for col_i, exp_p in ((0, 2.0), (1, 1.0), (2, 1.0), (8, 1.0), (11, 1.0), (49, 1.0)):
                v0 = np.expm1(np.clip(geo[:, col_i], 0.0, 20.0))
                geo[:, col_i] = np.log1p(np.maximum(0.0, v0 * (s_eff ** exp_p))).astype(np.float32)


def _bdry_m(p68: dict[str, np.ndarray]) -> np.ndarray:
    m = p68.get("bdry_m")
    return m if m is not None else np.zeros(len(p68["bdry_p"]), dtype=np.uint8)


def _map_poly68_pos(p68: dict[str, np.ndarray], new_pos_of: np.ndarray) -> None:
    """Move the stroke positions of a pasted window to ``new_pos_of[old]`` in place; incidences whose stroke was not pasted
    (``-1``) are dropped from EVERY parallel column (``bdry_m`` included)."""
    p68["bdry_m"] = _bdry_m(p68)
    for posk, cols in (("bdry_pos", ("bdry_p", "bdry_w", "bdry_m")), ("int_pos", ("int_p", "int_w"))):
        old = p68[posk]
        ok = (old >= 0) & (old < len(new_pos_of))
        new = np.full(len(old), -1, dtype=np.int64)
        new[ok] = new_pos_of[old[ok]]
        keep = new >= 0
        p68[posk] = new[keep]
        for c in cols:
            p68[c] = p68[c][keep]


def _concat_poly68(
    a: dict[str, np.ndarray] | None,
    b: dict[str, np.ndarray] | None,
    *,
    max_polys: int = 512,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    ma = len(a["poly_geo"]) if (a is not None) else 0
    mb = len(b["poly_geo"]) if (b is not None) else 0
    if ma == 0 and mb == 0:
        return _empty_poly_like(a if a is not None else b)
    if ma == 0:
        out = {k: v.copy() for k, v in b.items()}
    elif mb == 0:
        out = {k: v.copy() for k, v in a.items()}
    else:
        out = {
            "poly_geo": np.concatenate([a["poly_geo"], b["poly_geo"]], axis=0),
            "poly_roi_xy": np.concatenate([a["poly_roi_xy"], b["poly_roi_xy"]], axis=0),
            "poly_center": np.concatenate([a["poly_center"], b["poly_center"]], axis=0),
            "bdry_p": np.concatenate([a["bdry_p"], b["bdry_p"] + ma], axis=0),
            "bdry_pos": np.concatenate([a["bdry_pos"], b["bdry_pos"]], axis=0),
            "bdry_w": np.concatenate([a["bdry_w"], b["bdry_w"]], axis=0),
            **({"bdry_m": np.concatenate([_bdry_m(a), _bdry_m(b)], axis=0)} if ("bdry_m" in a or "bdry_m" in b) else {}),
            "int_p": np.concatenate([a["int_p"], b["int_p"] + ma], axis=0),
            "int_pos": np.concatenate([a["int_pos"], b["int_pos"]], axis=0),
            "int_w": np.concatenate([a["int_w"], b["int_w"]], axis=0),
            "adj_ij": np.concatenate([a["adj_ij"], b["adj_ij"] + ma], axis=0),
            "adj_feat": np.concatenate([a["adj_feat"], b["adj_feat"]], axis=0),
            "ov_ij": np.concatenate([a["ov_ij"], b["ov_ij"] + ma], axis=0),
            "ov_feat": np.concatenate([a["ov_feat"], b["ov_feat"]], axis=0),
            "y_cls": np.concatenate([a["y_cls"], b["y_cls"]], axis=0),
            "y_iou": np.concatenate([a["y_iou"], b["y_iou"]], axis=0),
            "y_ov": np.concatenate([a["y_ov"], b["y_ov"]], axis=0),
        }
    M = len(out["poly_geo"])
    if max_polys > 0 and M > max_polys:
        yc = out["y_cls"]
        pos_i = np.flatnonzero(yc > 0)
        neg_i = np.flatnonzero(yc <= 0)
        pcap = max(1, int(round(0.68 * max_polys)))
        ps = rng.choice(pos_i, size=pcap, replace=False) if (rng is not None and len(pos_i) > pcap) else pos_i[:pcap]
        rem = max_polys - len(ps)
        ns = rng.choice(neg_i, size=min(rem, len(neg_i)), replace=False) if (rng is not None and len(neg_i) > rem) else neg_i[:rem]
        out = _subset_poly68(out, np.sort(np.concatenate([ps, ns])))
    else:
        _set_poly_log_m(out["poly_geo"], M)
    return out


def _expand_poly68_pos(
    p68: dict[str, np.ndarray] | None,
    rep_old_pos: np.ndarray,
    base_pos: int,
    starts_c: np.ndarray,
    cnt_arr: np.ndarray,
) -> None:
    """When ``explode_polylines_window`` or ``dashize_window`` splits parent stroke ``old_pos`` into ``c`` children,
    expand each boundary/interior incidence into its children with weight ``w / c`` in O(E) (< 0.1 ms)."""
    if p68 is None or not len(p68["poly_geo"]) or not len(rep_old_pos):
        return
    p_map = {int(op): j for j, op in enumerate(rep_old_pos.tolist())}
    for pk, posk, wk in (("bdry_p", "bdry_pos", "bdry_w"), ("int_p", "int_pos", "int_w")):
        pos_a = p68[posk]
        if not len(pos_a):
            continue
        hit = np.fromiter((p_map.get(int(v), -1) for v in pos_a.tolist()), dtype=np.int32, count=len(pos_a))
        hm = hit >= 0
        if not hm.any():
            continue
        keep_p = p68[pk][~hm]
        keep_pos = pos_a[~hm]
        keep_w = p68[wk][~hm]
        h_idx = np.flatnonzero(hm)
        h_r = hit[h_idx]
        c_rep = cnt_arr[h_r]
        exp_p = np.repeat(p68[pk][h_idx], c_rep)
        exp_w = np.repeat(p68[wk][h_idx] / np.maximum(c_rep.astype(np.float32), 1.0), c_rep)
        tot_e = int(c_rep.sum())
        starts_e = np.repeat(starts_c[h_r], c_rep)
        grp_off = np.zeros(len(c_rep), dtype=np.int64)
        if len(c_rep) > 1:
            grp_off[1:] = np.cumsum(c_rep[:-1])
        local_k = np.arange(tot_e, dtype=np.int64) - np.repeat(grp_off, c_rep)
        exp_pos = (int(base_pos) + starts_e + local_k).astype(np.int64)
        if pk == "bdry_p" and "bdry_m" in p68:
            p68["bdry_m"] = np.concatenate([p68["bdry_m"][~hm], np.repeat(p68["bdry_m"][h_idx], c_rep)])
        p68[pk] = np.concatenate([keep_p, exp_p])
        p68[posk] = np.concatenate([keep_pos, exp_pos])
        p68[wk] = np.concatenate([keep_w, exp_w])


def _remap_poly68_absorbed_pos(p68: dict[str, np.ndarray] | None, old_pos: list[int], new_pos: list[int]) -> None:
    """Remap absorbed ribbon segment positions -> keeper position in ``poly68``."""
    if p68 is None or not len(p68["poly_geo"]) or not old_pos:
        return
    mp = dict(zip(old_pos, new_pos))
    for posk in ("bdry_pos", "int_pos"):
        arr = p68[posk]
        if len(arr):
            p68[posk] = np.fromiter((mp.get(int(v), int(v)) for v in arr.tolist()), dtype=np.int64, count=len(arr))


def window_poly68(page: Page, start: int, stop: int, *, max_polys: int = 512) -> dict:
    """Slice ``page.poly68`` into positions ``[start, stop)`` in < 0.3 ms."""
    pc = page.poly68
    if pc is None or not len(pc["poly_geo"]):
        return {}
    M_all = len(pc["poly_geo"])
    if start == 0 and stop >= len(page) and M_all <= max_polys:
        return {"poly68": {k: v.copy() for k, v in pc.items()}}
    bp = pc["bdry_p"]
    bpos = pc["bdry_pos"]
    bw = pc["bdry_w"]
    in_w = (bpos >= start) & (bpos < stop)
    w_cov = np.bincount(bp[in_w], weights=bw[in_w], minlength=M_all) if in_w.any() else np.zeros(M_all)
    keep_p = np.flatnonzero(w_cov >= 0.45)
    if not len(keep_p):
        return {"poly68": _empty_poly_like(pc)}
    if max_polys > 0 and len(keep_p) > max_polys:
        yc = pc["y_cls"][keep_p]
        pos_l = np.flatnonzero(yc > 0)
        neg_l = np.flatnonzero(yc <= 0)
        pcap = max(1, int(round(0.68 * max_polys)))
        ps = pos_l[:pcap]
        rem = max_polys - len(ps)
        sel_orig = set(keep_p[ps].tolist())
        ov_part = set()
        for a_i, b_i in pc["ov_ij"].tolist():
            if a_i in sel_orig:
                ov_part.add(b_i)
            if b_i in sel_orig:
                ov_part.add(a_i)
        hard_n = np.array([i for i in neg_l.tolist() if int(keep_p[i]) in ov_part], dtype=np.int64)
        soft_n = np.array([i for i in neg_l.tolist() if int(keep_p[i]) not in ov_part], dtype=np.int64)
        if len(hard_n) >= rem:
            ns = hard_n[:rem]
        else:
            ns = np.concatenate([hard_n, soft_n[: max(0, rem - len(hard_n))]])
        keep_p = keep_p[np.sort(np.concatenate([ps, ns]))]
    return {"poly68": _subset_poly68(pc, keep_p)}


def poly68_batch(per: list[tuple[list[dict], dict]], centres: list[np.ndarray], n0: int) -> dict[str, np.ndarray]:
    """Collate variable-size closed-polygon B-Rep graphs across batch ``B`` with exact centered RoI alignment."""
    from .poly_brep import POLY_ADJ_DIM, POLY_GEO_DIM, POLY_OV_DIM, POLY_ROI_N

    geos, rois, bidxs = [], [], []
    bps, bss, bws, bms = [], [], [], []
    ips, iss, iws = [], [], []
    adjs, adjfs = [], []
    ovs, ovfs, yovs = [], [], []
    yclss, yious = [], []
    p_off = 0

    # Preserve exact geo_dim (28 vs 76) and ov_dim (14 vs 20) even if all windows in this batch have 0 polygons
    gd = POLY_GEO_DIM
    od = POLY_OV_DIM
    for (_, w) in per:
        p0 = w.get("poly68")
        if p0 is not None and "poly_geo" in p0 and "ov_feat" in p0:
            gd = int(p0["poly_geo"].shape[1])
            od = int(p0["ov_feat"].shape[1])
            break

    for b_i, ((_, w), ctr) in enumerate(zip(per, centres)):
        p68 = w.get("poly68")
        if p68 is None or not len(p68["poly_geo"]) or not len(w["pos"]):
            continue
        pos = w["pos"]
        lo, hi = int(pos.min()), int(pos.max())
        span = hi - lo + 1
        if span <= max(len(pos) * 4, 262144):
            p2tok = np.full(span, -1, dtype=np.int32)
            p2tok[pos - lo] = np.arange(len(pos), dtype=np.int32)
            bp0, bpos0, bw0 = p68["bdry_p"], p68["bdry_pos"], p68["bdry_w"]
            in_b = (bpos0 >= lo) & (bpos0 <= hi)
            btok = np.full(len(bpos0), -1, dtype=np.int32)
            btok[in_b] = p2tok[bpos0[in_b] - lo]
            ip0, ipos0, iw0 = p68["int_p"], p68["int_pos"], p68["int_w"]
            in_i = (ipos0 >= lo) & (ipos0 <= hi)
            itok = np.full(len(ipos0), -1, dtype=np.int32)
            itok[in_i] = p2tok[ipos0[in_i] - lo]
        else:
            mp = {int(v): ti for ti, v in enumerate(pos.tolist())}
            bp0, bpos0, bw0 = p68["bdry_p"], p68["bdry_pos"], p68["bdry_w"]
            btok = np.fromiter((mp.get(int(v), -1) for v in bpos0.tolist()), dtype=np.int32, count=len(bpos0))
            ip0, ipos0, iw0 = p68["int_p"], p68["int_pos"], p68["int_w"]
            itok = np.fromiter((mp.get(int(v), -1) for v in ipos0.tolist()), dtype=np.int32, count=len(ipos0))

        M0 = len(p68["poly_geo"])
        bm = btok >= 0
        w_cov = np.bincount(bp0[bm], weights=bw0[bm], minlength=M0) if bm.any() else np.zeros(M0)
        keep_p = np.flatnonzero(w_cov >= 0.35)
        if not len(keep_p):
            continue
        M = len(keep_p)
        o2n = np.full(M0, -1, dtype=np.int64)
        o2n[keep_p] = np.arange(M, dtype=np.int64)

        bp_n = o2n[bp0]
        b_ok = (bp_n >= 0) & bm
        if b_ok.any():
            bp_k = bp_n[b_ok]
            bw_k = bw0[b_ok].copy()
            ws = np.maximum(np.bincount(bp_k, weights=bw_k, minlength=M), 1e-6)
            bw_k = (bw_k / ws[bp_k]).astype(np.float32)
            bps.append(bp_k + p_off)
            bss.append(btok[b_ok].astype(np.int64) + b_i * n0)
            bws.append(bw_k)
            bms.append(_bdry_m(p68)[b_ok])

        ip_n = o2n[ip0]
        i_ok = (ip_n >= 0) & (itok >= 0)
        if i_ok.any():
            ip_k = ip_n[i_ok]
            iw_k = iw0[i_ok].copy()
            wsi = np.maximum(np.bincount(ip_k, weights=iw_k, minlength=M), 1e-6)
            iw_k = (iw_k / wsi[ip_k]).astype(np.float32)
            ips.append(ip_k + p_off)
            iss.append(itok[i_ok].astype(np.int64) + b_i * n0)
            iws.append(iw_k)

        a0 = p68["adj_ij"]
        if len(a0):
            an = o2n[a0]
            am = (an[:, 0] >= 0) & (an[:, 1] >= 0)
            if am.any():
                adjs.append(an[am] + p_off)
                adjfs.append(p68["adj_feat"][am])

        o0 = p68["ov_ij"]
        if len(o0):
            on = o2n[o0]
            om = (on[:, 0] >= 0) & (on[:, 1] >= 0)
            if om.any():
                ovs.append(on[om] + p_off)
                ovfs.append(p68["ov_feat"][om])
                yovs.append(p68["y_ov"][om].astype(np.int64))

        geo = p68["poly_geo"][keep_p].astype(np.float32, copy=True)
        _set_poly_log_m(geo, M)
        roi_c = (p68["poly_roi_xy"][keep_p].astype(np.float64) - ctr[None, None, :]).astype(np.float32)
        geos.append(geo)
        rois.append(roi_c)
        bidxs.append(np.full(M, b_i, dtype=np.int64))
        yclss.append(p68["y_cls"][keep_p].astype(np.int64))
        yious.append(p68["y_iou"][keep_p].astype(np.float32))
        p_off += M

    return {
        "p68_geo": np.concatenate(geos, axis=0) if geos else np.zeros((0, gd), np.float32),
        "p68_roi": np.concatenate(rois, axis=0) if rois else np.zeros((0, POLY_ROI_N, 2), np.float32),
        "p68_bidx": np.concatenate(bidxs, axis=0) if bidxs else np.zeros(0, np.int64),
        "p68_bdry_p": np.concatenate(bps, axis=0) if bps else np.zeros(0, np.int64),
        "p68_bdry_s": np.concatenate(bss, axis=0) if bss else np.zeros(0, np.int64),
        "p68_bdry_w": np.concatenate(bws, axis=0) if bws else np.zeros(0, np.float32),
        "p68_bdry_m": np.concatenate(bms, axis=0) if bms else np.zeros(0, np.uint8),
        "p68_int_p": np.concatenate(ips, axis=0) if ips else np.zeros(0, np.int64),
        "p68_int_s": np.concatenate(iss, axis=0) if iss else np.zeros(0, np.int64),
        "p68_int_w": np.concatenate(iws, axis=0) if iws else np.zeros(0, np.float32),
        "p68_adj_ij": np.concatenate(adjs, axis=0) if adjs else np.zeros((0, 2), np.int64),
        "p68_adj_f": np.concatenate(adjfs, axis=0) if adjfs else np.zeros((0, POLY_ADJ_DIM), np.float32),
        "p68_ov_ij": np.concatenate(ovs, axis=0) if ovs else np.zeros((0, 2), np.int64),
        "p68_ov_f": np.concatenate(ovfs, axis=0) if ovfs else np.zeros((0, od), np.float32),
        "p68_y_cls": np.concatenate(yclss, axis=0) if yclss else np.zeros(0, np.int64),
        "p68_y_iou": np.concatenate(yious, axis=0) if yious else np.zeros(0, np.float32),
        "p68_y_ov": np.concatenate(yovs, axis=0) if yovs else np.zeros(0, np.int64),
    }


def load_page(data: Path, stem: str, mode: str, cache: Path, graph: bool | str = False, no_layers: bool = False,
              *, pieces: bool = True, attach_mseg: bool = False,
              poly68_classes: list[str] | tuple[str, ...] | None = None,
              poly68_train_cache: bool = True, poly_ver: int = 68) -> Page:
    f = Path(cache) / page_cache_name(stem, no_layers)
    npz = Path(data) / f"{stem}.npz"
    gt_p = Path(data) / "gt" / f"{stem}.json"
    if f.exists():
        import zipfile

        try:
            with np.load(f) as z, np.load(npz) as raw:
                page = Page(stem, mode, z["x"], z["xy"], z["pts"], z["layer"], z["label"], z["length"], z["index"],
                            layer_table(np.array([""]) if no_layers else raw["layer_names"]))
                attach_objects(page, raw, pieces=pieces)
                if attach_mseg:
                    attach_multi_segments(page, raw)
                n_shapes = len(raw["shape_offsets"]) - 1
            if poly68_classes:
                attach_poly68(page, npz, gt_p, cache, poly68_classes, n_shapes=n_shapes, load_train_cache=poly68_train_cache, poly_ver=poly_ver)
            return attach_graph(page, npz, n_shapes, cache, facing=graph in ("continuation", "facing"),
                                contact=graph == "contact") if graph else page
        except (EOFError, OSError, ValueError, KeyError, zipfile.BadZipFile):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
    page = page_from_npz(npz, stem, mode, graph=graph, graph_cache=cache, no_layers=no_layers, pieces=pieces)
    if attach_mseg or poly68_classes:
        with np.load(npz) as raw:
            if attach_mseg:
                attach_multi_segments(page, raw)
            n_shapes = len(raw["shape_offsets"]) - 1
        if poly68_classes:
            attach_poly68(page, npz, gt_p, cache, poly68_classes, n_shapes=n_shapes, load_train_cache=poly68_train_cache, poly_ver=poly_ver)
    Path(cache).mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz")  # atomic: runs sharing a cache must not read a half file
    np.savez(tmp, x=page.x, xy=page.xy, pts=page.pts, layer=page.layer, label=page.label, length=page.length,
             index=page.index)
    os.replace(tmp, f)
    return page


@dataclass
class Augment:
    fliplr: float = 0.5
    rot90: bool = True
    scale: float = 0.2  # log-uniform zoom in [1/(1+s), 1+s]
    color: float = 0.5  # probability of permuting the RGB channels of stroke and fill (same permutation)
    gray: float = 0.1  # probability of turning colours to gray
    #: probability of re-drawing the window's styles: every distinct colour (stroke or fill) -> a random colour,
    #: every distinct width -> width x log-uniform [1/2, 2]. Groups stay groups, absolute style is lost (LEDGER F12)
    restyle: float = 0.0
    #: E30 ``order``: new colours keep the ORDER of the old ones' lightness (black stays darker than gray: gray strokes are 4x less
    #: often pipe, LEDGER F39) and one shared width factor keeps the order of widths; ``free``: the original fully random restyle;
    #: ``robust`` (F228): mixes order-preserving, independent per-group width resampling (including 0.00pt hairline), flat uniform width,
    #: random colours, and uniform pure-black monochrome to prevent OOD failures like 0875-MVAC-CT2-300.
    restyle_mode: str = "free"
    drop_tokens: float = 0.1  # drop up to this fraction of the window's shapes
    name_drop: float = 0.0  # probability of hiding every layer name of the window (H15: no reliance on names)
    #: OpenStroke32 (H137): probability of swapping a square region of the window for a region of another train page centred on one
    #: of its GT objects (region_swap); 0 = off
    paste: float = 0.0
    #: "region" (region_swap, E123) | "fg" (fg_swap: the window's background + another page's GT objects, E124) | "both" (one of them per window)
    paste_mode: str = "region"
    #: OpenStroke42 (F235): probability of dropping 60-95% of background shapes (simulates architecture-stripped sparse CAD drawings)
    sparse_bg: float = 0.0
    #: OpenStroke42 (F235): probability of injecting same-style isolated hard-negative boxes / X-diffusers / louver grilles (label=0)
    neg_boxes: float = 0.0
    #: F271: probability of continuous non-orthogonal rotation theta in [-45, +45] deg (paired with rot90 covers full 360 deg
    #: for 45-deg wing plans & tilted factories while updating xy, pts, dir_cos2/sin2, and rotated bbox geometry exactly)
    rot_free: float = 0.0
    #: F279: probability of redrawing 25-60 % of the window's stroke styles as real triangulated wide-polyline ribbons (label-blind)
    ribbon_aug: float = 0.0
    #: F279: probability of making 1-2 random stroke styles the heaviest pen of the window (label-blind)
    heavy_pen: float = 0.0
    #: OpenStroke54 (F291): probability of injecting 1-3 synthetic parking-stall rows (label 0) drawn in a duct's own style, with
    #: their contact / draw-order links (E166-E168 picked parking stripes on unseen drawings)
    neg_parking: float = 0.0
    #: OpenStroke58-Line (F305): probability of injecting same-pipe-style CAD dimension chains (with extension bars & 45-deg ticks)
    #: and repeated parallel table/frame grids (label 0) — targets the top 64% FP source on FIRE drawings!
    neg_dims: float = 0.0
    #: OpenStroke59-Poly (F309 / H197): probability of exploding straight strokes into real CAD dashed / micro-dashed
    #: chains (standard 1.8-8.5 pt dashes AND 0.30-1.40 pt micro-dashes like LTSCALE-small drawings), covering mixed
    #: dashed-duct + solid-elbow runs while remaining balanced with dashed background strokes (zero label shortcut).
    dash_aug: float = 0.0
    #: OpenStroke66-Poly (F361 / H204): probability of exploding multi-segment CAD polylines (nseg > 1) into exact
    #: individual Revit-style single-segment line tokens (nseg = 1), label-blind across FG & BG + un-flanged sub-mode.
    explode_aug: float = 0.0
    #: OpenStroke66-Poly (F361 / H204): when scale zoom s > 1.25, probability of spatially cropping the window to ~1/s
    #: before scaling so BOTH vector coordinates (pt) AND ImageBranch CNN rasters (px) truly see 1/4"=1'-0" wide ducts.
    spatial_zoom: float = 0.0
    #: OpenStroke66-Poly (F361 / H204): probability of duplicating 30-70% of stroked shapes in 1-3 random styles with
    #: tiny 0.02-0.20 pt offset (simulates jittered Revit 3D->2D top+bottom edge projections, label-blind).
    dup_aug: float = 0.0
    #: OpenStroke67-Poly (F363 / H205): probability of label-blind pale thin gray rendering (0.16-0.38 pt, gray 0.45-0.78)
    #: + enables bidirectional dark-heavy-BG `heavy_pen` & stronger multi-class `unflange_p=0.50` in `explode_aug`.
    pale_fg: float = 0.0


def _page_ctx_6d(page: Page, sl: slice) -> np.ndarray:
    """6D strictly dihedral- & rotation-invariant whole-page spatial context descriptor for a window slice."""
    n_page = max(len(page), 1)
    n_win = max(sl.stop - sl.start, 0)
    span = getattr(page, "_p_span_cache", None)
    if span is None:
        if len(page.xy):
            dx = float(page.xy[:, 0].max() - page.xy[:, 0].min())
            dy = float(page.xy[:, 1].max() - page.xy[:, 1].min())
        else:
            dx = dy = 0.0
        span = (max(dx, dy), min(dx, dy))
        page._p_span_cache = span
    p_max, p_min = span
    if n_win > 0:
        wxy = page.xy[sl]
        wdx = float(wxy[:, 0].max() - wxy[:, 0].min())
        wdy = float(wxy[:, 1].max() - wxy[:, 1].min())
        w_max, w_min = max(wdx, wdy), min(wdx, wdy)
    else:
        w_max = w_min = 0.0
    p_diag = float(np.hypot(p_max, p_min))
    return np.array([
        np.log1p(n_page) / 12.0,
        n_win / n_page,
        min(w_max / max(p_max, 1.0), 1.5),
        min(w_min / max(p_min, 1.0), 1.5),
        p_min / max(p_max, 1.0),
        np.log1p(p_diag) / 8.0,
    ], dtype=np.float32)


def window(page: Page, start: int, n: int) -> dict:
    sl = slice(start, min(start + n, len(page)))
    return {"x": page.x[sl].copy(), "xy": page.xy[sl].astype(np.float64), "pts": page.pts[sl].astype(np.float32),
            "layer": page.layer[sl], "label": page.label[sl], "length": page.length[sl],
            "ylayer": page.ylayer[sl], "pos": np.arange(sl.start, sl.stop),
            "lw": page.lw[sl] if page.lw is not None else np.ones(sl.stop - sl.start, np.float32),
            "mode": np.full(sl.stop - sl.start, MODES.index(page.mode) if page.mode in MODES else 0, np.int64),
            "ltab": page.ltab if page.ltab is not None else np.zeros((1, MAX_TOKENS), np.int64),
            "page_ctx": _page_ctx_6d(page, sl),
            "style": page.style[sl], **window_edges(page, sl.start, sl.stop),
            **({"pair_teacher": page.pair_teacher[sl]} if page.pair_teacher is not None else {}),
            **({"ocls": page.ocls[sl], "octr": page.octr[sl].copy()} if page.ocls is not None else {}),
            **({"oinst": page.oinst[sl]} if page.oinst is not None else {}),
            **window_pieces(page, sl.start, sl.stop),
            **window_mseg(page, sl.start, sl.stop),
            **window_poly68(page, sl.start, sl.stop)}


def _sort_edges(page: Page) -> None:
    """Lazily sort & pack compact (int32, uint8) edges once per page so every window slice is O(log E + K) instead of O(E)."""
    e = page.edges
    if getattr(page, "_edge_src", None) is e and getattr(page, "_ek_src", None) is page.ekind:
        return
    e32 = np.ascontiguousarray(e, dtype=np.int32)
    ek = page.ekind
    ek_c = np.ascontiguousarray(ek, dtype=np.uint8) if (len(ek) and int(ek.max()) <= 255 and int(ek.min()) >= 0) else np.ascontiguousarray(ek, dtype=np.int32)
    e0 = e32[:, 0]
    if len(e0) > 1 and not bool((e0[:-1] <= e0[1:]).all()):
        ord_e = np.argsort(e0, kind="quicksort")
        e32 = np.ascontiguousarray(e32[ord_e])
        ek_c = np.ascontiguousarray(ek_c[ord_e])
    page._edge_src = e
    page._ek_src = ek
    page._e_sorted = e32
    page._ek_sorted = ek_c
    page._e0_sorted = e32[:, 0]


def pack_edges(page: Page) -> Page:
    """Keep only the compact links (9 bytes a link instead of 24). Training calls it before the data workers start: done in a worker, every
    worker kept its own copy of the links of every page it had seen, up to 11 GB more for 201 pages and 4 workers in the first epoch (F385)."""
    if page.edges is not None and len(page.edges):
        _sort_edges(page)
        page.edges, page.ekind = page._edge_src, page._ek_src = page._e_sorted, page._ek_sorted
    return page


def page_bytes(page: Page) -> int:
    """RAM of the page's arrays."""
    size = lambda v: v.nbytes if isinstance(v, np.ndarray) else sum(map(size, v.values())) if isinstance(v, dict) else 0  # noqa: E731
    return sum(size(v) for k, v in vars(page).items() if not k.startswith("_"))


def window_edges(page: Page, start: int, stop: int) -> dict:
    """Links with both ends in [start, stop), as page positions (survive token drop / reorder; collate maps them)."""

    if page.edges is None:
        return {}
    e = page.edges
    if not len(e):
        return {"edges": e, "ekind": page.ekind}
    _sort_edges(page)
    e_s = page._e_sorted
    ek_s = page._ek_sorted
    e0_s = page._e0_sorted
    lo = int(np.searchsorted(e0_s, start, side="left"))
    hi = int(np.searchsorted(e0_s, stop, side="left"))
    if lo >= hi:
        return {"edges": np.zeros((0, 2), dtype=e_s.dtype), "ekind": np.zeros(0, dtype=ek_s.dtype)}
    sub_e = e_s[lo:hi]
    m2 = (sub_e[:, 1] >= start) & (sub_e[:, 1] < stop)
    if m2.all():
        return {"edges": sub_e.copy(), "ekind": ek_s[lo:hi].copy()}
    return {"edges": sub_e[m2], "ekind": ek_s[lo:hi][m2]}


#: window entries that are not one row per shape (kept whole by drop / reorder)
WINDOW_TABLES = ("ltab", "page_ctx", "edges", "ekind", "ppos", "ppts", "plen", "pcur", "pfg", "pcls", "pinst", "pid", "pedges", "pekind", "ms_pos", "ms_off", "ms_seg", "poly68")




#: OpenStroke32: side of the swapped square as a share of the window's longer extent (uniform in this range)
PASTE_SIDE = (0.2, 0.5)
#: window entries holding one row per shape that a region swap concatenates (the rest are tables, kept from the host)
ROW_KEYS = ("x", "xy", "pts", "layer", "label", "length", "ylayer", "pos", "lw", "mode", "style", "ocls", "octr", "oinst")


def region_swap(host: dict, donor: dict, rng: np.random.Generator, side: tuple = PASTE_SIDE, cap: int | None = None) -> dict:
    """OpenStroke32 (H137, F183): copy-paste of GT objects across drawings (Ghiasi et al., Simple Copy-Paste, CVPR 2021) for vector pages.
    A square of the host window (side ``side`` x its longer extent, random place) loses its shapes; the square of the donor window of the
    same size centred on a random TRUE donor shape is moved there (translation only), with its labels, object classes / centres, GT object
    ids (offset past the host's), links between kept donor shapes and per-shape style. Objects and background of one drawing then sit
    next to another drawing's, so the model cannot lean on what it memorised of a page (train pages F2 0.993 vs unseen 0.933, F182).
    The image branch draws each window from its own vectors, so image, vectors and labels change together (AGENTS 0.4). Shapes keep their
    page-level / neighbourhood features from their own page. ``cap``: at most this many shapes (host shapes dropped at random)."""

    hxy, dxy = host["xy"], donor["xy"]
    tru = np.flatnonzero(donor["label"] > 0)
    if len(hxy) < 2 or not len(tru):
        return host
    lo, hi = hxy.min(0), hxy.max(0)
    s = float(rng.uniform(*side)) * float(np.max(hi - lo))
    if s <= 0:
        return host
    hc = lo + rng.random(2) * np.maximum(hi - lo, 0)                     # centre of the host square
    dc = dxy[int(rng.choice(tru))]                                       # centre of the donor square: on a GT object's stroke
    keep_h = ~(np.abs(hxy - hc) <= s / 2).all(1)
    take_d = (np.abs(dxy - dc) <= s / 2).all(1)
    if not take_d.any():
        return host
    shift = hc - dc
    d_idx = np.flatnonzero(take_d)
    n_h = int(keep_h.sum())
    new_pos = (int(host["pos"].max()) + 1 if len(host["pos"]) else 0) + np.arange(len(d_idx))
    out = {}
    for k in ROW_KEYS:
        if k not in host:
            continue
        a = host[k][keep_h]
        if k not in donor:
            b = np.zeros((len(d_idx),) + host[k].shape[1:], host[k].dtype)
            if k == "oinst":
                b -= 1
        else:
            b = donor[k][d_idx].copy()
            if k in ("xy", "octr"):
                b = b + shift
            elif k == "pos":
                b = new_pos
            elif k == "layer":
                # F235: under no_layers=True both host and donor have layer=0 everywhere; never offset to 1 (was a 100% label leak into LayerPool!)
                if (len(host[k]) and int(host[k].max()) > 0) or (len(b) and int(b.max()) > 0):
                    b = b + (int(host[k].max()) + 1 if len(host[k]) else 0)
                else:
                    b = np.zeros_like(b)
            elif k == "style":
                b = b + (int(host[k].max()) + 1 if len(host[k]) else 0)
            elif k == "oinst":
                b = np.where(b >= 0, b + (int(host[k].max()) + 1 if len(host[k]) else 0), -1)
            elif k == "mode":
                b = np.full(len(d_idx), host[k][0] if len(host[k]) else 0, host[k].dtype)
        out[k] = np.concatenate([a, b.astype(a.dtype)])
    for k, v in host.items():
        if k not in out and k not in ("edges", "ekind"):
            out[k] = v
    if "edges" in host:
        e, ek = host["edges"], host["ekind"]
        alive = np.zeros(int(host["pos"].max()) + 1 if len(host["pos"]) else 1, bool)
        alive[host["pos"][keep_h]] = True
        hm = alive[e[:, 0]] & alive[e[:, 1]] if len(e) else np.zeros(0, bool)
        de = donor.get("edges", np.zeros((0, 2), np.int64))
        dk = donor.get("ekind", np.zeros(0, np.int64))
        if len(de):
            dmap = np.full(int(donor["pos"].max()) + 1, -1, np.int64)
            dmap[donor["pos"][d_idx]] = new_pos
            de = dmap[de]
            dm = (de >= 0).all(1)
            de, dk = de[dm], dk[dm]
        out["edges"] = np.concatenate([e[hm], de.reshape(-1, 2)]).astype(np.int64)
        out["ekind"] = np.concatenate([ek[hm], dk]).astype(np.int64)
    if host.get("poly68") is not None or donor.get("poly68") is not None:
        hp = host.get("poly68")
        if hp is not None and len(hp["poly_geo"]):
            h_ctr = hp["poly_center"].astype(np.float64)
            hp_keep = np.flatnonzero(~(np.abs(h_ctr - hc) <= s / 2).all(1))
            hp_sub = _subset_poly68(hp, hp_keep)
        else:
            hp_sub = _empty_poly_like(hp if hp is not None else donor.get("poly68"))
        dp = donor.get("poly68")
        if dp is not None and len(dp["poly_geo"]):
            d_ctr = dp["poly_center"].astype(np.float64)
            dp_keep = np.flatnonzero((np.abs(d_ctr - dc) <= s / 2).all(1))
            dp_sub = _subset_poly68(dp, dp_keep)
            if len(dp_sub["poly_geo"]):
                _transform_poly68_geo(dp_sub, shift=shift)
                dmap_p = np.full(int(donor["pos"].max()) + 1, -1, dtype=np.int64)
                dmap_p[donor["pos"][d_idx]] = new_pos
                _map_poly68_pos(dp_sub, dmap_p)
        else:
            dp_sub = _empty_poly_like(dp if dp is not None else host.get("poly68"))
        out["poly68"] = _concat_poly68(hp_sub, dp_sub, rng=rng)
    if cap is not None and len(out["x"]) > cap:                          # drop host shapes at random to stay inside the window
        n = len(out["x"])
        drop = rng.choice(n_h, size=min(n - cap, n_h), replace=False)
        if n - cap > n_h:                                                # still too many: donor shapes go too
            drop = np.r_[drop, n_h + rng.choice(n - n_h, size=n - cap - n_h, replace=False)]
        keep = np.ones(n, bool)
        keep[drop] = False
        out = {k: (v[keep] if k in ROW_KEYS else v) for k, v in out.items()}
    return out


FG_SHIFT = 0.25   # fg_swap: the donor's objects land at the host window's centre +- this share of its extent


def _rot90_arrays(k: int, xy: np.ndarray, pts: np.ndarray, x: np.ndarray,
                  oc: np.ndarray | None = None, pp: np.ndarray | None = None) -> None:
    """Exact in-place k*90-deg CCW rotation of window arrays in ONE pass (avoids up to 3x copies of pts)."""
    k &= 3
    if k == 0:
        return
    if k == 2:
        xy *= -1.0
        pts *= -1.0
        if oc is not None:
            oc *= -1.0
        if pp is not None:
            pp *= -1.0
        return
    if k == 1:
        x0 = xy[:, 0].copy(); xy[:, 0] = -xy[:, 1]; xy[:, 1] = x0
        p0 = pts[..., 0].copy(); pts[..., 0] = -pts[..., 1]; pts[..., 1] = p0
        if oc is not None:
            o0 = oc[:, 0].copy(); oc[:, 0] = -oc[:, 1]; oc[:, 1] = o0
        if pp is not None:
            pp0 = pp[..., 0].copy(); pp[..., 0] = -pp[..., 1]; pp[..., 1] = pp0
    else:  # k == 3
        x0 = xy[:, 0].copy(); xy[:, 0] = xy[:, 1]; xy[:, 1] = -x0
        p0 = pts[..., 0].copy(); pts[..., 0] = pts[..., 1]; pts[..., 1] = -p0
        if oc is not None:
            o0 = oc[:, 0].copy(); oc[:, 0] = oc[:, 1]; oc[:, 1] = -o0
        if pp is not None:
            pp0 = pp[..., 0].copy(); pp[..., 0] = pp[..., 1]; pp[..., 1] = -pp0
    x[:, DIR_COS] = -x[:, DIR_COS]
    x[:, DIR_SIN] = -x[:, DIR_SIN]


_LOG_LEN_I = _I["log_len"]
_LOG_BW_I = _I["log_bbox_w"]
_LOG_BH_I = _I["log_bbox_h"]
_LOG_BD_I = _I["log_bbox_diag"]
_ELONG_I = _I["elong"]
_FILL_R_I = _I["fill_ratio"]


def _rot_angle_arrays(theta: float, xy: np.ndarray, pts: np.ndarray, x: np.ndarray,
                      oc: np.ndarray | None = None, pp: np.ndarray | None = None) -> None:
    """Exact in-place continuous CCW rotation by ``theta`` radians of window arrays and all 7 angle-dependent features
    (``dir_cos2``, ``dir_sin2``, ``log_bbox_w``, ``log_bbox_h``, ``log_bbox_diag``, ``elong``, ``fill_ratio``)."""
    if not len(xy) or abs(theta) < 1e-7:
        return
    c, s = float(np.cos(theta)), float(np.sin(theta))
    c2, s2 = float(np.cos(2.0 * theta)), float(np.sin(2.0 * theta))

    # Pre-rotation pts extent vs true bbox diag gives exact per-shape endpoint sampling factor (e.g. 16/15 on straight lines)
    p64 = pts.astype(np.float64, copy=False)
    w0 = p64[..., 0].max(axis=1) - p64[..., 0].min(axis=1)
    h0 = p64[..., 1].max(axis=1) - p64[..., 1].min(axis=1)
    d0 = np.hypot(w0, h0)
    diag_orig = np.expm1(np.clip(x[:, _LOG_BD_I].astype(np.float64), 0.0, 12.0))
    has_ext = d0 > 1e-4
    sf = np.where(has_ext, diag_orig / np.maximum(d0, 1e-6), 1.0)

    # Rotate 2D coordinates (xy, pts, optional oc/pp)
    x0 = xy[:, 0].copy()
    xy[:, 0] = x0 * c - xy[:, 1] * s
    xy[:, 1] = x0 * s + xy[:, 1] * c
    px0 = pts[..., 0].copy()
    pts[..., 0] = (px0 * c - pts[..., 1] * s).astype(pts.dtype, copy=False)
    pts[..., 1] = (px0 * s + pts[..., 1] * c).astype(pts.dtype, copy=False)
    if oc is not None:
        ox0 = oc[:, 0].copy()
        oc[:, 0] = ox0 * c - oc[:, 1] * s
        oc[:, 1] = ox0 * s + oc[:, 1] * c
    if pp is not None:
        ppx0 = pp[..., 0].copy()
        pp[..., 0] = (ppx0 * c - pp[..., 1] * s).astype(pp.dtype, copy=False)
        pp[..., 1] = (ppx0 * s + pp[..., 1] * c).astype(pp.dtype, copy=False)

    # Rotate doubled-angle orientation vector by 2*theta
    dc = x[:, DIR_COS].astype(np.float64)
    ds = x[:, DIR_SIN].astype(np.float64)
    x[:, DIR_COS] = (dc * c2 - ds * s2).astype(x.dtype)
    x[:, DIR_SIN] = (dc * s2 + ds * c2).astype(x.dtype)

    # Recompute axis-aligned rotated bbox features from rotated pts scaled by exact sf
    if has_ext.any():
        pr = pts.astype(np.float64, copy=False)
        wr = (pr[..., 0].max(axis=1) - pr[..., 0].min(axis=1)) * sf
        hr = (pr[..., 1].max(axis=1) - pr[..., 1].min(axis=1)) * sf
        dr = np.hypot(wr, hr)
        L = np.expm1(np.clip(x[:, _LOG_LEN_I].astype(np.float64), 0.0, 12.0))
        x[has_ext, _LOG_BW_I] = np.log1p(wr[has_ext]).astype(x.dtype)
        x[has_ext, _LOG_BH_I] = np.log1p(hr[has_ext]).astype(x.dtype)
        x[has_ext, _LOG_BD_I] = np.log1p(dr[has_ext]).astype(x.dtype)
        x[has_ext, _ELONG_I] = (np.minimum(wr[has_ext], hr[has_ext]) / np.maximum(np.maximum(wr[has_ext], hr[has_ext]), 1e-6)).astype(x.dtype)
        x[has_ext, _FILL_R_I] = (L[has_ext] / np.maximum(dr[has_ext], 1e-6) / 10.0).astype(x.dtype)


def _turn_rows(w: dict, idx: np.ndarray, k: int, flip: bool, centre: np.ndarray) -> dict:
    """Rows ``idx`` of a window turned k x 90 degrees (and mirrored) about ``centre``, the way ``augment`` turns a whole window."""
    out = {}
    for key in ROW_KEYS:
        if key in w:
            out[key] = w[key][idx].copy()
    xy = out["xy"] - centre
    oc = out["octr"] - centre if "octr" in out else None
    pts, x = out["pts"], out["x"]
    if flip:
        xy[:, 0] = -xy[:, 0]
        pts[..., 0] = -pts[..., 0]
        x[:, DIR_SIN] = -x[:, DIR_SIN]
        if oc is not None:
            oc[:, 0] = -oc[:, 0]
    _rot90_arrays(k, xy, pts, x, oc=oc)
    out["xy"] = xy + centre
    if oc is not None:
        out["octr"] = oc + centre
    return out


def fg_swap(host: dict, donor: dict, rng: np.random.Generator, cap: int | None = None) -> dict:
    """OpenStroke32 (H138, user 2026-11-18: GT objects of one page on the background of another): the host window keeps only its OTHER
    shapes; every TRUE shape of the donor window (its GT objects, links between them, object classes / centres / ids) is turned by a random
    k x 90 degrees, mirrored at random and moved so that its centre lands near the host window's centre (+- FG_SHIFT of the extent). The
    model then meets each drawing's pipes on a background it was never drawn on. Shapes keep their own page's neighbourhood features.
    ``cap``: at most this many shapes (host shapes dropped at random)."""

    tru = np.flatnonzero(donor["label"] > 0)
    oth = np.flatnonzero(host["label"] == 0)
    if not len(tru) or len(oth) < 2:
        return host
    dxy = donor["xy"][tru]
    dc = (dxy.min(0) + dxy.max(0)) / 2
    k_rot = int(rng.integers(0, 4))
    do_flip = bool(rng.random() < 0.5)
    d = _turn_rows(donor, tru, k_rot, do_flip, dc)
    hxy = host["xy"][oth]
    lo, hi = hxy.min(0), hxy.max(0)
    target = (lo + hi) / 2 + (rng.random(2) * 2 - 1) * FG_SHIFT * (hi - lo)
    shift = target - dc
    d["xy"] = d["xy"] + shift
    if "octr" in d:
        d["octr"] = d["octr"] + shift
    keep_h = host["label"] == 0
    n_h = int(keep_h.sum())
    new_pos = (int(host["pos"].max()) + 1 if len(host["pos"]) else 0) + np.arange(len(tru))
    out = {}
    for k in ROW_KEYS:
        if k not in host:
            continue
        a = host[k][keep_h]
        if k not in d:
            b = np.zeros((len(tru),) + host[k].shape[1:], host[k].dtype)
            if k == "oinst":
                b -= 1
        else:
            b = d[k]
            if k == "pos":
                b = new_pos
            elif k == "layer":
                # F235: under no_layers=True both host and donor have layer=0 everywhere; never offset to 1 (was a 100% label leak into LayerPool!)
                if (len(host[k]) and int(host[k].max()) > 0) or (len(b) and int(b.max()) > 0):
                    b = b + (int(host[k].max()) + 1 if len(host[k]) else 0)
                else:
                    b = np.zeros_like(b)
            elif k == "style":
                b = b + (int(host[k].max()) + 1 if len(host[k]) else 0)
            elif k == "oinst":
                b = np.where(b >= 0, b + (int(host[k].max()) + 1 if len(host[k]) else 0), -1)
            elif k == "mode":
                b = np.full(len(tru), host[k][0] if len(host[k]) else 0, host[k].dtype)
        out[k] = np.concatenate([a, np.asarray(b).astype(a.dtype)])
    for k, v in host.items():
        if k not in out and k not in ("edges", "ekind"):
            out[k] = v
    if "edges" in host:
        e, ek = host["edges"], host["ekind"]
        alive = np.zeros(int(host["pos"].max()) + 1 if len(host["pos"]) else 1, bool)
        alive[host["pos"][keep_h]] = True
        hm = alive[e[:, 0]] & alive[e[:, 1]] if len(e) else np.zeros(0, bool)
        de = donor.get("edges", np.zeros((0, 2), np.int64))
        dk = donor.get("ekind", np.zeros(0, np.int64))
        if len(de):
            dmap = np.full(int(donor["pos"].max()) + 1, -1, np.int64)
            dmap[donor["pos"][tru]] = new_pos
            de = dmap[de]
            dm = (de >= 0).all(1)
            de, dk = de[dm], dk[dm]
        out["edges"] = np.concatenate([e[hm], de.reshape(-1, 2)]).astype(np.int64)
        out["ekind"] = np.concatenate([ek[hm], dk]).astype(np.int64)
    if host.get("poly68") is not None or donor.get("poly68") is not None:
        hp = host.get("poly68")
        if hp is not None and len(hp["poly_geo"]):
            # Host background faces that still have their outline: the host's labelled strokes are gone, and with them the
            # pieces and unlabelled faces those strokes drew
            hw = np.bincount(hp["bdry_p"], weights=hp["bdry_w"], minlength=len(hp["poly_geo"])) if len(hp["bdry_p"]) else np.zeros(len(hp["poly_geo"]))
            here = np.isin(hp["bdry_pos"], host["pos"][keep_h])
            hk = np.bincount(hp["bdry_p"][here], weights=hp["bdry_w"][here], minlength=len(hw)) if here.any() else np.zeros(len(hw))
            hp_sub = _subset_poly68(hp, np.flatnonzero((hp["y_cls"] == 0) & (hk >= 0.6 * hw)))
        else:
            hp_sub = _empty_poly_like(hp if hp is not None else donor.get("poly68"))
        dp = donor.get("poly68")
        if dp is not None and len(dp["poly_geo"]):
            dp_sub = {k: v.copy() for k, v in dp.items()}
            _transform_poly68_geo(dp_sub, fliplr=do_flip, rot90_k=k_rot, pivot=dc, shift=shift)
            dmap_p = np.full(int(donor["pos"].max()) + 1, -1, dtype=np.int64)
            dmap_p[donor["pos"][tru]] = new_pos
            _map_poly68_pos(dp_sub, dmap_p)
            M_d = len(dp_sub["poly_geo"])
            wc = np.bincount(dp_sub["bdry_p"], weights=dp_sub["bdry_w"], minlength=M_d) if len(dp_sub["bdry_p"]) else np.zeros(M_d)
            dp_sub = _subset_poly68(dp_sub, np.flatnonzero(wc >= 0.45))
        else:
            dp_sub = _empty_poly_like(dp if dp is not None else host.get("poly68"))
        out["poly68"] = _concat_poly68(hp_sub, dp_sub, rng=rng)
    if cap is not None and len(out["x"]) > cap:
        n = len(out["x"])
        drop = rng.choice(n_h, size=min(n - cap, n_h), replace=False)
        if n - cap > n_h:                                                # still too many: donor shapes go too
            drop = np.r_[drop, n_h + rng.choice(n - n_h, size=n - cap - n_h, replace=False)]
        keep = np.ones(n, bool)
        keep[drop] = False
        out = {k: (v[keep] if k in ROW_KEYS else v) for k, v in out.items()}
    return out


_STROKE_SL = slice(STROKE[0], STROKE[-1] + 1)
_FILL_SL = slice(FILL[0], FILL[-1] + 1)


def _unique_rgb4(seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 18x faster replacement for ``np.unique(np.round(seen, 4), axis=0, return_inverse=True)`` via 1D uint64 packing."""
    r = np.round(seen, 4)
    if not len(r):
        return r.reshape(0, 3), np.zeros(0, np.int64)
    qi = np.rint(r * 10000.0).astype(np.int64)
    if int(qi.min()) >= -10000 and int(qi.max()) <= 50000:
        p = (
            ((qi[:, 0] + 10000).astype(np.uint64) << np.uint64(32))
            | ((qi[:, 1] + 10000).astype(np.uint64) << np.uint64(16))
            | (qi[:, 2] + 10000).astype(np.uint64)
        )
        up, inv = np.unique(p, return_inverse=True)
        c0 = ((up >> np.uint64(32)).astype(np.int64) - 10000) * 1e-4
        c1 = (((up >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.int64) - 10000) * 1e-4
        c2 = ((up & np.uint64(0xFFFF)).astype(np.int64) - 10000) * 1e-4
        return np.stack([c0, c1, c2], axis=1).astype(seen.dtype), inv.reshape(-1)
    uniq, inv = np.unique(r, axis=0, return_inverse=True)
    return uniq, inv.reshape(-1)


def lightness(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=rgb.dtype)


def restyle_order(x: np.ndarray, rng: np.random.Generator) -> None:
    """In place, like ``restyle`` but relative style survives: distinct colours get new random tints whose lightness keeps the
    old lightness order (sorted fresh lightness values in [0.02, 0.9] assigned by rank), widths share one random factor."""

    cols = [(_STROKE_SL, x[:, HAS_STROKE] > 0.5), (_FILL_SL, x[:, HAS_FILL] > 0.5)]
    seen = np.concatenate([x[m, c] for c, m in cols])
    if len(seen):
        uniq, inv = _unique_rgb4(seen)
        order = np.argsort(lightness(uniq), kind="stable")
        new_l = np.sort(rng.uniform(0.02, 0.9, len(uniq)))
        tint = rng.normal(0, 0.08, (len(uniq), 3))
        tint -= lightness(tint)[:, None]  # zero-lightness tint: the lightness stays the drawn value
        new = np.empty((len(uniq), 3))
        new[order] = new_l[:, None] + tint
        new = np.clip(new, 0, 1).astype(x.dtype)[inv]
        k = 0
        for c, m in cols:
            n = int(m.sum())
            if n:
                x[m, c] = new[k:k + n]
            k += n
    f = float(np.exp(rng.uniform(-np.log(2.0), np.log(2.0))))
    x[:, LOG_WIDTH] = np.log1p(np.expm1(x[:, LOG_WIDTH]) * f).astype(x.dtype)


def restyle(x: np.ndarray, rng: np.random.Generator) -> None:
    """In place: one random colour per distinct colour of the window (shared by stroke and fill, so a red stroke
    and a red fill stay equal) and one random factor per distinct width. Shapes that shared a style still share
    one; which colour or width an office uses for pipes no longer helps (style_probe: 33-51 % of the true length
    of folds 3 / 4 has a style never seen in train)."""
    cols = [(_STROKE_SL, x[:, HAS_STROKE] > 0.5), (_FILL_SL, x[:, HAS_FILL] > 0.5)]
    seen = np.concatenate([x[m, c] for c, m in cols])
    if len(seen):
        uniq, inv = _unique_rgb4(seen)
        new = rng.random((len(uniq), 3)).astype(x.dtype)[inv]
        k = 0
        for c, m in cols:
            n = int(m.sum())
            if n:
                x[m, c] = new[k:k + n]
            k += n
    w = np.expm1(x[:, LOG_WIDTH])
    uniq, inv = np.unique(np.round(w, 4), return_inverse=True)
    f = np.exp(rng.uniform(-np.log(2.0), np.log(2.0), len(uniq)))
    x[:, LOG_WIDTH] = np.log1p(w * f[inv.reshape(-1)]).astype(x.dtype)


def restyle_robust(x: np.ndarray, rng: np.random.Generator, *, flat_p: float = 0.12) -> None:
    """In place (F228 / F241 / F250 / F273): OOD-robust style augmentation breaking hairline (0.00pt), all-black,
    and monochrome equal-width shortcuts while preserving relative CAD line-weight hierarchy (``flat_p=0.12`` +
    monotonic dominant-style merge for 2D ``region`` / HVAC, never inverting thick < thin) or enforcing frequent
    equal-width invariance (``flat_p=0.45`` via ``restyle_mode='line'/'fire'`` for 1D pipe networks)."""

    if not len(x):
        return
    hs = x[:, HAS_STROKE] > 0.5
    collapsed_w = False
    collapsed_c = False
    used_flat_w = False
    is_pipe_mode = flat_p > 0.20 + 1e-9
    # 1) Width branch first (groups by ORIGINAL (stroke_rgb, log_width) before colour changes)
    if hs.any():
        hairline_p = 0.18 if not is_pipe_mode else 0.15
        order_cut = max(0.0, 1.0 - hairline_p - flat_p)
        uw = float(rng.random())
        w_span = np.log(2.5) if is_pipe_mode else np.log(2.0)
        if uw < order_cut:
            # Order-preserving global width scale (strong duct > furniture / thick > thin relative weight hierarchy)
            f = float(np.exp(rng.uniform(-w_span, w_span)))
            x[hs, LOG_WIDTH] = np.log1p(np.expm1(x[hs, LOG_WIDTH]) * f).astype(x.dtype)
            # Dominant-style width/colour merge: simulates impure single-pen monochrome CAD drawings where ducts/pipes
            # share exact width+colour with the dominant background pen (e.g. NOCOLOR HVAC / Whitex, F270/F271/F273).
            # In 2D region mode, strictly monotonic (only snaps thicker groups DOWN to dom_lw, never inverting thick < thin!).
            dom_merge_p = 0.55 if is_pipe_mode else 0.12
            if rng.random() < dom_merge_p:
                idx = np.flatnonzero(hs)
                wq = np.rint(np.clip(x[idx, LOG_WIDTH], 0.0, 10.0) * 100.0).astype(np.int64)
                uw_v, inv_w, cnt_w = np.unique(wq, return_inverse=True, return_counts=True)
                if len(uw_v) >= 2:
                    dom_i = int(np.argmax(cnt_w))
                    dom_mask = inv_w == dom_i
                    dom_idx0 = int(idx[dom_mask][0])
                    dom_lw = float(x[dom_idx0, LOG_WIDTH])
                    if is_pipe_mode:
                        others = np.array([g for g in range(len(uw_v)) if g != dom_i], dtype=np.int64)
                    else:
                        others = np.array([g for g in range(len(uw_v)) if g != dom_i and uw_v[g] > uw_v[dom_i]], dtype=np.int64)
                    if len(others):
                        k_m = max(1, int(round(len(others) * float(rng.uniform(0.35, 0.80)))))
                        picked = rng.choice(others, size=min(k_m, len(others)), replace=False)
                        snap = np.isin(inv_w, picked)
                        if snap.any():
                            x[idx[snap], LOG_WIDTH] = np.float32(dom_lw)
                            if rng.random() < (0.75 if is_pipe_mode else 0.55):
                                x[idx[snap], _STROKE_SL] = x[dom_idx0, _STROKE_SL]
                                collapsed_c = True
                            collapsed_w = True
        elif uw < order_cut + hairline_p:
            # Hairline (0.00pt) invariance on random (colour, width) groups, while remaining groups keep relative order
            idx = np.flatnonzero(hs)
            rgb_q = np.rint(np.clip(x[idx, _STROKE_SL], 0.0, 1.0) * 1000.0).astype(np.uint64)
            lw_q = np.rint(np.clip(x[idx, LOG_WIDTH], 0.0, 10.0) * 1000.0).astype(np.uint64)
            packed = (rgb_q[:, 0] << np.uint64(34)) | (rgb_q[:, 1] << np.uint64(24)) | (rgb_q[:, 2] << np.uint64(14)) | lw_q
            uniq, inv = np.unique(packed, return_inverse=True)
            k = len(uniq)
            f = float(np.exp(rng.uniform(-w_span, w_span)))
            scaled = np.log1p(np.expm1(x[idx, LOG_WIDTH]) * f).astype(x.dtype)
            hairline_g = rng.random(k) < 0.25
            x[idx, LOG_WIDTH] = np.where(hairline_g[inv.reshape(-1)], np.float32(0.0), scaled).astype(x.dtype)
            if hairline_g.any():
                collapsed_w = True
        else:
            # Flat uniform width across all stroked shapes (forces network to use topology/DN/symbols when wM == wB)
            if is_pipe_mode:
                flat_w = 0.0 if rng.random() < 0.35 else float(np.exp(rng.uniform(np.log(0.12), np.log(2.20))))
            else:
                flat_w = 0.0 if rng.random() < 0.45 else float(np.exp(rng.uniform(np.log(0.12), np.log(0.96))))
            x[hs, LOG_WIDTH] = np.float32(np.log1p(flat_w * 10.0))
            collapsed_w = True
            used_flat_w = True

    # 2) Colour / lightness branch (stress joint monochrome equal-width on flat_w: 65% in 1D line mode, 55% in 2D region mode)
    uc = float(rng.random())
    if is_pipe_mode and used_flat_w:
        c_ord_cut, c_rnd_cut = 0.175, 0.35
    elif used_flat_w:
        c_ord_cut, c_rnd_cut = 0.225, 0.45
    else:
        c_ord_cut, c_rnd_cut = 0.40, 0.75
    cols = [(_STROKE_SL, hs), (_FILL_SL, x[:, HAS_FILL] > 0.5)]
    if uc < c_ord_cut:
        # Order-preserving lightness tints
        seen = np.concatenate([x[m, c] for c, m in cols])
        if len(seen):
            uniq, inv = _unique_rgb4(seen)
            order = np.argsort(lightness(uniq), kind="stable")
            new_l = np.sort(rng.uniform(0.02, 0.9, len(uniq)))
            tint = rng.normal(0, 0.08, (len(uniq), 3))
            tint -= lightness(tint)[:, None]
            new = np.empty((len(uniq), 3))
            new[order] = new_l[:, None] + tint
            new = np.clip(new, 0, 1).astype(x.dtype)[inv]
            k = 0
            for c, m in cols:
                n = int(m.sum())
                if n:
                    x[m, c] = new[k:k + n]
                k += n
    elif uc < c_rnd_cut:
        # Independent random colour per colour group (breaks darker == duct shortcut)
        seen = np.concatenate([x[m, c] for c, m in cols])
        if len(seen):
            uniq, inv = _unique_rgb4(seen)
            new = rng.random((len(uniq), 3)).astype(x.dtype)[inv]
            k = 0
            for c, m in cols:
                n = int(m.sum())
                if n:
                    x[m, c] = new[k:k + n]
                k += n
    else:
        # Uniform pure-black monochrome on all visible strokes (lightness < 0.92 keeps white wipeouts white)
        collapsed_c = True
        for c, m in cols:
            if m.any():
                idx = np.flatnonzero(m)
                vis = idx[lightness(x[idx, c]) < 0.92]
                if len(vis):
                    x[vis, c] = 0.0

    # 2b) Label-blind AutoCAD wide-polyline `s -> fs` style invariance (1D pipe mode only, p=0.30):
    # AutoCAD/Foxit often exports wide polylines as `type='fs', width=0.0, has_fill=1, fill_rgb=stroke_rgb`
    # (e.g. Shilla DN, Whitex Factory, FIRE mains). Randomly converting 25%–50% of stroked visual cohorts
    # (label-blind across both foreground & background) breaks the catastrophic `type_fs => y=0` shortcut
    # even on datasets where natural `type_fs` pipes are rare in train.
    if is_pipe_mode and rng.random() < 0.12:
        cand_s = hs & (x[:, TYPE_COLS[0]] > 0.5) & (x[:, HAS_FILL] < 0.5)
        if cand_s.any():
            idx_s = np.flatnonzero(cand_s)
            sid_s = style_ids(x[idx_s])
            n_g = int(sid_s.max()) + 1
            frac = float(rng.uniform(0.25, 0.50))
            k_pick = max(1, min(int(round(n_g * frac)), n_g))
            chosen = rng.choice(n_g, size=k_pick, replace=False)
            sel = idx_s[np.isin(sid_s, chosen)]
            if len(sel):
                x[sel, TYPE_COLS[0]] = np.float32(0.0)
                x[sel, TYPE_COLS[2]] = np.float32(1.0)
                x[sel, HAS_FILL] = np.float32(1.0)
                x[sel, _FILL_SL] = x[sel, _STROKE_SL]
                x[sel, _I["fill_opacity"]] = np.float32(1.0)
                x[sel, LOG_WIDTH] = np.float32(0.0)
                # On half of s->fs windows, simulate the double-sided AutoCAD wide-polyline outline
                # (2x perimeter, 2x segments, higher fill_ratio ~ 0.35-0.45, sparse same-style neighbours)
                if rng.random() < 0.5:
                    L0 = np.expm1(np.clip(x[sel, _I["log_len"]].astype(np.float64), 0.0, 12.0))
                    ns0 = np.expm1(np.clip(x[sel, _I["log_nseg"]].astype(np.float64), 0.0, 10.0))
                    x[sel, _I["log_len"]] = np.log1p(L0 * 2.0).astype(x.dtype)
                    x[sel, _I["fill_ratio"]] = np.minimum(x[sel, _I["fill_ratio"]] * np.float32(2.5), np.float32(1.5))
                    x[sel, _I["log_nseg"]] = np.log1p(ns0 * 2.0 + 2.0).astype(x.dtype)
                    x[sel, _I["nb50_same_style"]] = (
                        x[sel, _I["nb50_same_style"]] * np.float32(rng.uniform(0.0, 0.25))
                    ).astype(x.dtype)
                collapsed_w = True

    # 3) Close style-frequency shortcut leak (F253): whenever widths or colours collapse, recompute
    # style_shape_share / style_len_share from the post-restyle styles so the model cannot cheat via pre-restyle
    # CAD layer-style frequencies on monochrome / equal-width windows; also cyclically shift seqno_rank in fire mode.
    if collapsed_w or collapsed_c:
        sid = style_ids(x)
        ns = int(sid.max()) + 1
        L_w = np.expm1(np.clip(x[:, _I["log_len"]].astype(np.float64), 0.0, 12.0))
        scnt = np.bincount(sid, minlength=ns).astype(np.float64)
        slen = np.bincount(sid, weights=L_w, minlength=ns)
        x[:, _I["style_shape_share"]] = (scnt[sid] / max(len(x), 1)).astype(x.dtype)
        x[:, _I["style_len_share"]] = (slen[sid] / max(float(L_w.sum()), 1e-6)).astype(x.dtype)
        if hs.any() and len(np.unique(sid[hs])) == 1:
            x[hs, _I["nb50_same_style"]] = np.maximum(x[hs, _I["nb50_same_style"]], np.float32(0.85))
    if is_pipe_mode:
        x[:, _I["seqno_rank"]] = ((x[:, _I["seqno_rank"]].astype(np.float64) + float(rng.random())) % 1.0).astype(x.dtype)


def _fill_nb_features_fast(
    new_x: np.ndarray,
    out: dict,
    q_xy: np.ndarray,
    q_layer: np.ndarray | int,
    q_style: np.ndarray | None,
) -> None:
    """Exact bit-for-bit cKDTree neighbourhood features (10pt / 50pt / nn_dist) for newly injected/exploded shapes.

    Uses a 2D occupancy grid (cell=50 pt, 3x3 halo) to filter the 65k-point window down to ONLY points within <=50 pt
    of any query point before building ``cKDTree(..., balanced_tree=False)``, with an automatic exact full-window
    fallback for any rare query point whose nearest neighbour lies beyond 50 pt.
    """
    from scipy.spatial import cKDTree

    n_tot = len(out["xy"])
    n_q = len(q_xy)
    if n_tot <= 1 or n_q == 0:
        return
    all_xy = out["xy"].astype(np.float64, copy=False)
    q64 = np.asarray(q_xy, dtype=np.float64)
    radius = 50.0
    lo = q64.min(axis=0) - radius
    hi = q64.max(axis=0) + radius
    in_b = (all_xy[:, 0] >= lo[0]) & (all_xy[:, 0] <= hi[0]) & (all_xy[:, 1] >= lo[1]) & (all_xy[:, 1] <= hi[1])
    cand_idx = np.flatnonzero(in_b)
    if len(cand_idx) > 4096:
        cell = radius * 1.001
        nx = int(max(float(hi[0] - lo[0]), 1.0) / cell) + 3
        ny = int(max(float(hi[1] - lo[1]), 1.0) / cell) + 3
        if nx <= 512 and ny <= 512:
            inv_c = 1.0 / cell
            qx = np.clip(((q64[:, 0] - lo[0]) * inv_c).astype(np.int32), 0, nx - 1)
            qy = np.clip(((q64[:, 1] - lo[1]) * inv_c).astype(np.int32), 0, ny - 1)
            occ = np.zeros((ny + 2, nx + 2), dtype=bool)
            occ[qy + 1, qx + 1] = True
            ox = occ[:, :-2] | occ[:, 1:-1] | occ[:, 2:]
            dil = ox[:-2, :] | ox[1:-1, :] | ox[2:, :]
            cx = np.clip(((all_xy[cand_idx, 0] - lo[0]) * inv_c).astype(np.int32), 0, nx - 1)
            cy = np.clip(((all_xy[cand_idx, 1] - lo[1]) * inv_c).astype(np.int32), 0, ny - 1)
            cand_idx = cand_idx[dil[cy, cx]]

    if len(cand_idx) < 2:
        sub_tree = cKDTree(all_xy, balanced_tree=False)
        cand_map = None
        k_q = min(17, n_tot)
    else:
        sub_tree = cKDTree(all_xy[cand_idx], balanced_tree=False)
        cand_map = cand_idx
        k_q = min(17, len(cand_idx))

    nb10 = np.maximum(np.asarray(sub_tree.query_ball_point(q64, r=10.0, return_length=True), dtype=np.float64) - 1.0, 0.0)
    dq, jq = sub_tree.query(q64, k=k_q)
    if k_q == 1:
        dq, jq = dq[:, None], jq[:, None]
    if cand_map is not None:
        jq = cand_map[jq]
    nn = dq[:, 1].copy() if k_q > 1 else np.full(n_q, np.inf, dtype=np.float64)
    # Exact fallback if any query point's nearest neighbor was outside the 50pt grid halo
    if cand_map is not None and len(cand_map) < n_tot:
        need_full = (~np.isfinite(nn)) | (nn > radius)
        if need_full.any():
            full_tree = cKDTree(all_xy, balanced_tree=False)
            d_f, _ = full_tree.query(q64[need_full], k=2)
            nn[need_full] = d_f[:, 1]
    jj = jq[:, 1:] if k_q > 1 else np.zeros((n_q, 0), dtype=np.int64)
    within = dq[:, 1:] <= radius if k_q > 1 else np.zeros((n_q, 0), dtype=bool)
    cnt = within.sum(axis=1)
    safe = np.maximum(cnt, 1)
    all_layer = out["layer"]
    all_len = out["length"].astype(np.float64)
    if jj.shape[1]:
        ql = q_layer[:, None] if isinstance(q_layer, np.ndarray) else q_layer
        same_l = ((all_layer[jj] == ql) & within).sum(axis=1) / safe
        if q_style is not None and "style" in out:
            same_s = ((out["style"][jj] == q_style[:, None]) & within).sum(axis=1) / safe
        else:
            same_s = np.zeros(n_q, dtype=np.float64)
        nb_len = (np.log1p(all_len[jj]) * within).sum(axis=1) / safe
    else:
        same_l = np.zeros(n_q, dtype=np.float64)
        same_s = np.zeros(n_q, dtype=np.float64)
        nb_len = np.zeros(n_q, dtype=np.float64)
    new_x[:, _I["nb10_log"]] = np.log1p(nb10).astype(new_x.dtype)
    new_x[:, _I["nb50_log"]] = np.log1p(cnt).astype(new_x.dtype)
    new_x[:, _I["nb50_same_layer"]] = same_l.astype(new_x.dtype)
    new_x[:, _I["nb50_same_style"]] = same_s.astype(new_x.dtype)
    new_x[:, _I["nb50_mean_log_len"]] = nb_len.astype(new_x.dtype)
    new_x[:, _I["nn_dist_log"]] = np.log1p(nn).astype(new_x.dtype)


def _synth_shape_row(
    segs: np.ndarray,
    rgb: np.ndarray,
    log_w: float,
    close_path: bool,
    n_pts: int,
    *,
    has_fill: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact (x_row (F,), xy (2,), pts (P, 2), length) for one synthetic straight-segment CAD shape matching features.py."""
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    sl = np.hypot(dx, dy)
    L = float(sl.sum())
    pts_all = segs.reshape(-1, 2)
    x0, y0 = float(pts_all[:, 0].min()), float(pts_all[:, 1].min())
    x1, y1 = float(pts_all[:, 0].max()), float(pts_all[:, 1].max())
    bw, bh = x1 - x0, y1 - y0
    diag = float(np.hypot(bw, bh))
    xy = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float64)

    # Resample n_pts points at equal arc-length steps along segs, relative to xy
    if L > 1e-9:
        cum = np.concatenate([[0.0], np.cumsum(sl)])
        targets = np.linspace(0.0, L, n_pts)
        idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(segs) - 1)
        seg_l = np.maximum(sl[idx], 1e-9)
        frac = np.clip((targets - cum[idx]) / seg_l, 0.0, 1.0)
        abs_p = segs[idx, :2] + (segs[idx, 2:] - segs[idx, :2]) * frac[:, None]
        pts = (abs_p - xy[None, :]).astype(np.float32)
    else:
        pts = np.zeros((n_pts, 2), dtype=np.float32)

    ang = np.arctan2(dy, dx)
    c2 = float(np.sum(sl * np.cos(2.0 * ang)))
    s2 = float(np.sum(sl * np.sin(2.0 * ang)))
    mag = float(np.hypot(c2, s2))
    Ls = max(L, 1e-9)
    dir_cos2 = c2 / mag if mag > 1e-12 else 0.0
    dir_sin2 = s2 / mag if mag > 1e-12 else 0.0
    coh = mag / Ls
    nseg = len(segs)
    closed_ends = float(nseg > 0 and np.hypot(segs[0, 0] - segs[-1, 2], segs[0, 1] - segs[-1, 3]) < 1e-3)

    row = np.zeros(N_FEATURES, dtype=np.float32)
    row[_I["log_len"]] = np.log1p(L)
    row[_I["log_bbox_w"]] = np.log1p(bw)
    row[_I["log_bbox_h"]] = np.log1p(bh)
    row[_I["log_bbox_diag"]] = np.log1p(diag)
    row[_I["elong"]] = min(bw, bh) / max(max(bw, bh), 1e-6)
    row[_I["fill_ratio"]] = L / max(diag, 1e-6) / 10.0
    row[_I["dir_cos2"]] = dir_cos2
    row[_I["dir_sin2"]] = dir_sin2
    row[_I["dir_coherence"]] = coh
    row[_I["log_nseg"]] = np.log1p(nseg)
    row[_I["frac_l"]] = 1.0
    row[_I["closed_ends"]] = closed_ends
    if has_fill:
        row[_I["type_fs"]] = 1.0
        row[FILL] = rgb
        row[HAS_FILL] = 1.0
    else:
        row[_I["type_s"]] = 1.0
    row[_I["log_width"]] = float(log_w)
    row[STROKE] = rgb
    row[HAS_STROKE] = 1.0
    row[_I["stroke_opacity"]] = 1.0
    row[_I["fill_opacity"]] = 1.0
    row[_I["close_path"]] = float(close_path)
    return row, xy, pts, L


def inject_neg_boxes(w: dict, rng: np.random.Generator) -> dict:
    """OpenStroke44 v3 (F241): inject 6 realistic same-style hard-negative OOD CAD symbol/furniture families
    (``label=0``) into a training window with **zero feature-shortcut leaks** under ``feature_drop=layer_stats``:
      - 0: Double-walled concentric 4-line box (``op=[4,0,0,0]``, ``closePath=False``, 0.25-0.8 pt wall offset — 0875 EAD);
      - 1: Aligned row of 3-6 floating single-wall squares/rectangles (VNG-2 [12] chair/desk rows & floating grilles);
      - 2: Clustered office-desk / cubicle bay (2x2 or 2x3 touching rectangles 12-28 x 8-16 pt — VNG-2 [12] VD T1_dwg);
      - 3: Standalone FCU / equipment box (outer box + X-cross or internal louver slats / partitions);
      - 4: Adjacent sidewall grille + 5-segment zigzag airflow shaft (``op=[5,0,0,0]``) + solid filled triangle arrowhead
           (``type_fs``, ``has_fill=1`` — exact 0875 EAG/FAG/SAG symbol placed close to a real duct);
      - 5: Solid filled narrow bar / double-strip grille or framed louver fin cluster.
    Recomputes all 6 cKDTree neighbourhood ``context`` features and adds local ``g3`` graph edges."""
    from scipy.spatial import cKDTree

    tru = np.flatnonzero(w["label"] > 0)
    if len(tru) < 4 or not len(w["x"]):
        return w
    tru_xy = w["xy"][tru]
    tree = cKDTree(tru_xy)
    n_pts = w["pts"].shape[1]

    # Pre-sample styled true duct indices (prefer stroked shapes)
    tru_st = tru[w["x"][tru, HAS_STROKE] > 0.5]
    style_pool = tru_st if len(tru_st) else tru
    has_style_arr = "style" in w and len(w["style"]) == len(w["x"])

    rows_x, rows_xy, rows_pts, rows_len, rows_style = [], [], [], [], []
    local_edges: list[tuple[int, int]] = []
    n_added = 0

    def _rot(pts2: np.ndarray, theta: float) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        return np.stack([pts2[:, 0] * c - pts2[:, 1] * s, pts2[:, 0] * s + pts2[:, 1] * c], axis=1)

    def _append_shape(
        segs_arr: np.ndarray,
        rgb: np.ndarray,
        log_w: float,
        close_p: bool,
        ref_row: np.ndarray,
        ref_st: int,
        *,
        has_fill: bool = False,
    ) -> None:
        nonlocal n_added
        rx, rxy, rpts, rl = _synth_shape_row(segs_arr, rgb, log_w, close_p, n_pts, has_fill=has_fill)
        # Copy donor style page-stats & jittered seqno_rank so there is ZERO feature shortcut under feature_drop=layer_stats
        rx[_I["style_shape_share"]] = ref_row[_I["style_shape_share"]]
        rx[_I["style_len_share"]] = ref_row[_I["style_len_share"]]
        rx[_I["seqno_rank"]] = float(np.clip(float(ref_row[_I["seqno_rank"]]) + rng.uniform(-0.05, 0.05), 0.0, 1.0))
        rows_x.append(rx); rows_xy.append(rxy); rows_pts.append(rpts); rows_len.append(rl); rows_style.append(ref_st)
        n_added += 1

    n_boxes = int(rng.integers(8, 20))
    for bi in range(n_boxes):
        ref = int(rng.choice(style_pool))
        ref_row = w["x"][ref]
        ref_st = int(w["style"][ref]) if has_style_arr else 0
        rgb = ref_row[STROKE].copy()
        log_w = float(ref_row[LOG_WIDTH])
        anchor = tru_xy[int(rng.integers(0, len(tru_xy)))]

        kind = bi % 7 if bi < 7 else int(rng.integers(0, 7))
        pad = 0.0
        sh_w = sh_l = ar_l = 0.0
        row_n = cols_n = rows_n = 1
        gap_r = 0.0
        n_ticks = 0
        tick_len = tick_sp = 0.0

        if kind == 0:
            # Double-wall concentric box (0875 EAD)
            bw = float(rng.uniform(5.5, 22.0))
            bh = bw * float(rng.uniform(0.65, 1.0)) if rng.random() < 0.65 else bw
            pad = float(rng.uniform(0.25, max(0.80, 0.12 * min(bw, bh))))
            half_d = 0.5 * float(np.hypot(bw + 2.0 * pad, bh + 2.0 * pad))
            offset_r = half_d + float(rng.uniform(8.0, 55.0))
            min_clear = half_d + 4.0
        elif kind == 1:
            # Aligned row of 3-6 floating single-wall squares/rectangles (VNG-2 chair/desk rows; 50% at 0.5x thinner width)
            row_n = int(rng.integers(3, 7))
            bw = float(rng.uniform(5.0, 12.0))
            bh = bw * float(rng.uniform(0.70, 1.25))
            gap_r = float(rng.uniform(2.0, 7.0))
            tot_w = row_n * bw + (row_n - 1) * gap_r
            half_d = 0.5 * float(np.hypot(tot_w, bh))
            offset_r = half_d + float(rng.uniform(10.0, 60.0))
            min_clear = half_d + 4.0
            if log_w > 0.2 and rng.random() < 0.50:
                log_w = float(np.log1p(np.expm1(log_w) * float(rng.uniform(0.40, 0.60))))
        elif kind == 2:
            # Clustered office-desk / workstation row (2x2 up to 2x5 touching rectangles, span up to 140pt — VNG-2 VD T1_dwg;
            # 60% drawn at ~0.5x thinner width than ducts, 40% at same width so model rejects both thin & equal-weight desk grids)
            cols_n = int(rng.integers(2, 6))
            rows_n = 2
            bw = float(rng.uniform(12.0, 26.0))
            bh = float(rng.uniform(8.0, 15.0))
            half_d = 0.5 * float(np.hypot(cols_n * bw, rows_n * bh))
            offset_r = half_d + float(rng.uniform(12.0, 65.0))
            min_clear = half_d + 4.0
            if log_w > 0.2 and rng.random() < 0.60:
                log_w = float(np.log1p(np.expm1(log_w) * float(rng.uniform(0.40, 0.60))))
        elif kind == 3:
            # Standalone FCU / diffuser / louver box (X-cross or framed multi-slat)
            bw = float(rng.uniform(8.0, 32.0))
            bh = bw * float(rng.uniform(0.55, 1.0))
            half_d = 0.5 * float(np.hypot(bw, bh))
            offset_r = half_d + float(rng.uniform(8.0, 55.0))
            min_clear = half_d + 4.0
        elif kind == 4:
            # Unambiguous airflow grille symbol (50% open louver rails, 50% ultra-thin closed louver bar bshort=0.35-1.1pt
            # matching 0875 EAG 0.4x6.5pt bars without ever overlapping VIAS TOWER Chân rẽ 2.7-4.3pt!) + 5-seg zigzag + filled triangle
            sh_w = float(rng.uniform(0.35, 1.05))
            sh_l = float(rng.uniform(5.0, 14.0))
            ar_l = float(rng.uniform(3.5, 7.5))
            bw, bh = sh_l, sh_w * 2.4 + ar_l
            half_d = max(0.5 * sh_l, sh_w * 1.4 + ar_l)
            offset_r = half_d + float(rng.uniform(3.5, 16.0))
            min_clear = half_d + 2.5
        elif kind == 5:
            # Solid filled narrow bar / double-strip grille or adjacent louver fins
            bw = float(rng.uniform(8.0, 22.0))
            bh = float(rng.uniform(2.0, 10.0))
            half_d = 0.5 * float(np.hypot(bw, bh))
            offset_r = half_d + float(rng.uniform(4.0, 25.0))
            min_clear = half_d + 2.5
        else:
            # OpenStroke46 (H174) Family 6: Titleblock / BORDER-HATCH closely-spaced parallel ticks (fixes doc000200 965pt FP!)
            n_ticks = int(rng.integers(10, 32))
            tick_len = float(rng.uniform(3.5, 10.0))
            tick_sp = float(rng.uniform(1.2, 3.0))
            bw = n_ticks * tick_sp
            bh = tick_len
            half_d = 0.5 * float(np.hypot(bw, bh))
            offset_r = half_d + float(rng.uniform(10.0, 65.0))
            min_clear = half_d + 4.0

        placed = None
        for _ in range(5):
            ang_p = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = anchor + offset_r * np.array([np.cos(ang_p), np.sin(ang_p)])
            d_nn, _ = tree.query(cand)
            if float(d_nn) >= min_clear:
                placed = cand
                break
        if placed is None:
            continue

        theta = float(rng.choice([0.0, 0.5 * np.pi])) if rng.random() < 0.85 else float(rng.uniform(0.0, np.pi))
        hx, hy = 0.5 * bw, 0.5 * bh
        corners = _rot(np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64), theta) + placed
        wall_segs = [np.r_[corners[k], corners[(k + 1) % 4]] for k in range(4)]

        start_i = n_added
        if kind == 0:
            # Double-walled concentric 4-line box (op=[4,0,0,0], closePath=False)
            hx2, hy2 = hx + pad, hy + pad
            c2 = _rot(np.array([[-hx2, -hy2], [hx2, -hy2], [hx2, hy2], [-hx2, hy2]], dtype=np.float64), theta) + placed
            w2 = [np.r_[c2[k], c2[(k + 1) % 4]] for k in range(4)]
            _append_shape(np.stack(wall_segs, axis=0), rgb, log_w, False, ref_row, ref_st)
            _append_shape(np.stack(w2, axis=0), rgb, log_w, False, ref_row, ref_st)
            local_edges.append((start_i, start_i + 1))
        elif kind == 1:
            # Aligned row of 3-6 floating single-wall squares/rectangles
            step = bw + gap_r
            x_start = -0.5 * (row_n - 1) * step
            as_poly = bool(rng.random() < 0.5)
            for ri in range(row_n):
                cx_r = x_start + ri * step
                rc = _rot(np.array([[cx_r - hx, -hy], [cx_r + hx, -hy], [cx_r + hx, hy], [cx_r - hx, hy]], dtype=np.float64), theta) + placed
                rws = [np.r_[rc[k], rc[(k + 1) % 4]] for k in range(4)]
                s0 = n_added
                if as_poly:
                    _append_shape(np.stack(rws, axis=0), rgb, log_w, False, ref_row, ref_st)
                else:
                    for s_arr in rws:
                        _append_shape(s_arr[None, :], rgb, log_w, False, ref_row, ref_st)
                    for k in range(4):
                        local_edges.append((s0 + k, s0 + (k + 1) % 4))
        elif kind == 2:
            # Clustered office-desk / cubicle bay (2x2 or 2x3 touching rectangles)
            x_off = -0.5 * cols_n * bw
            y_off = -0.5 * rows_n * bh
            cell_starts = []
            for rr in range(rows_n):
                for cc in range(cols_n):
                    x0c, x1c = x_off + cc * bw, x_off + (cc + 1) * bw
                    y0c, y1c = y_off + rr * bh, y_off + (rr + 1) * bh
                    rc = _rot(np.array([[x0c, y0c], [x1c, y0c], [x1c, y1c], [x0c, y1c]], dtype=np.float64), theta) + placed
                    rws = np.stack([np.r_[rc[k], rc[(k + 1) % 4]] for k in range(4)], axis=0)
                    cell_starts.append(n_added)
                    _append_shape(rws, rgb, log_w, False, ref_row, ref_st)
            for rr in range(rows_n):
                for cc in range(cols_n):
                    idx_c = rr * cols_n + cc
                    if cc + 1 < cols_n:
                        local_edges.append((cell_starts[idx_c], cell_starts[idx_c + 1]))
                    if rr + 1 < rows_n:
                        local_edges.append((cell_starts[idx_c], cell_starts[idx_c + cols_n]))
        elif kind == 3:
            # Standalone FCU / diffuser / louver box (X-cross OR framed multi-slat louver)
            if rng.random() < 0.5:
                if rng.random() < 0.5:
                    _append_shape(np.stack(wall_segs, axis=0), rgb, log_w, False, ref_row, ref_st)
                    for d_seg in (np.r_[corners[0], corners[2]], np.r_[corners[1], corners[3]]):
                        _append_shape(d_seg[None, :], rgb, log_w, False, ref_row, ref_st)
                        local_edges.append((start_i, n_added - 1))
                else:
                    for s_arr in wall_segs:
                        _append_shape(s_arr[None, :], rgb, log_w, False, ref_row, ref_st)
                    for k in range(4):
                        local_edges.append((start_i + k, start_i + (k + 1) % 4))
                    for d_seg in (np.r_[corners[0], corners[2]], np.r_[corners[1], corners[3]]):
                        _append_shape(d_seg[None, :], rgb, log_w, False, ref_row, ref_st)
                        local_edges.append((start_i, n_added - 1))
                        local_edges.append((start_i + 2, n_added - 1))
            else:
                for s_arr in wall_segs:
                    _append_shape(s_arr[None, :], rgb, log_w, False, ref_row, ref_st)
                for k in range(4):
                    local_edges.append((start_i + k, start_i + (k + 1) % 4))
                n_slats = int(rng.integers(3, 7))
                for yv in np.linspace(-hy * 0.7, hy * 0.7, n_slats):
                    p01 = _rot(np.array([[-hx, yv], [hx, yv]], dtype=np.float64), theta) + placed
                    _append_shape(np.r_[p01[0], p01[1]][None, :], rgb, log_w, False, ref_row, ref_st)
                    local_edges.append((start_i + 1, n_added - 1))
                    local_edges.append((start_i + 3, n_added - 1))
        elif kind == 4:
            # OpenStroke46 v5 (H174): 50% ultra-thin closed louver bar (bshort=0.35-1.05pt, blong=5-14pt, exact 0875 EAG geometry,
            # safely separated from VIAS TOWER Chân rẽ 2.7-4.3pt) / 50% open double louver rail lines
            # + 5-segment zigzag shaft (op=[5,0,0,0]) + filled triangle arrowhead (type_fs, has_fill=1)
            h_l = 0.5 * sh_l
            closed_bar = bool(rng.random() < 0.5)
            if closed_bar:
                h_w = 0.5 * sh_w
                lc = _rot(np.array([[-h_w, -h_l], [h_w, -h_l], [h_w, h_l], [-h_w, h_l]], dtype=np.float64), theta) + placed
                lws = np.stack([np.r_[lc[k], lc[(k + 1) % 4]] for k in range(4)], axis=0)
                _append_shape(lws, rgb, log_w, True, ref_row, ref_st)
                bar_idx = start_i
            else:
                for off_x in (-sh_w * 0.5, sh_w * 0.5):
                    p01 = _rot(np.array([[off_x, -h_l], [off_x, h_l]], dtype=np.float64), theta) + placed
                    _append_shape(np.r_[p01[0], p01[1]][None, :], rgb, log_w, False, ref_row, ref_st)
                local_edges.append((start_i, start_i + 1))
                bar_idx = start_i + 1
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            bx = sgn * (sh_w * 1.2)
            z_len = ar_l * 0.72
            z_amp = max(0.7, ar_l * 0.14)
            # 5-segment zigzag polyline (exact CAD airflow arrow shaft on 0875 EAG!)
            z_pts = np.array([
                [bx, 0.0],
                [bx + sgn * 0.25 * z_len, 0.0],
                [bx + sgn * 0.42 * z_len, z_amp],
                [bx + sgn * 0.58 * z_len, -z_amp],
                [bx + sgn * 0.75 * z_len, 0.0],
                [bx + sgn * z_len, 0.0],
            ], dtype=np.float64)
            z_rot = _rot(z_pts, theta) + placed
            z_segs = np.stack([np.r_[z_rot[k], z_rot[k + 1]] for k in range(5)], axis=0)
            zig_idx = n_added
            _append_shape(z_segs, rgb, log_w, False, ref_row, ref_st)
            # Solid filled triangle arrowhead (3-segment closed polygon, type_fs, has_fill=True)
            tip_x = bx + sgn * ar_l
            base_ax = bx + sgn * z_len
            aw = max(0.8, ar_l * 0.22)
            tri_pts = _rot(np.array([[tip_x, 0.0], [base_ax, aw], [base_ax, -aw]], dtype=np.float64), theta) + placed
            tri_segs = np.stack([np.r_[tri_pts[0], tri_pts[1]], np.r_[tri_pts[1], tri_pts[2]], np.r_[tri_pts[2], tri_pts[0]]], axis=0)
            tri_idx = n_added
            _append_shape(tri_segs, rgb, log_w, True, ref_row, ref_st, has_fill=True)
            local_edges.append((bar_idx, zig_idx))
            local_edges.append((zig_idx, tri_idx))
        elif kind == 5:
            # Solid filled narrow bar / double-strip grille OR louver fin cluster
            if rng.random() < 0.5:
                bar_h = min(bh, float(rng.uniform(0.9, 2.5)))
                bhy = 0.5 * bar_h
                bc = _rot(np.array([[-hx, -bhy], [hx, -bhy], [hx, bhy], [-hx, bhy]], dtype=np.float64), theta) + placed
                bws = np.stack([np.r_[bc[k], bc[(k + 1) % 4]] for k in range(4)], axis=0)
                _append_shape(bws, rgb, log_w, True, ref_row, ref_st, has_fill=True)
            else:
                n_slats = int(rng.integers(4, 8))
                ys = np.linspace(-hy, hy, n_slats)
                slat_segs = []
                for yv in ys:
                    p01 = _rot(np.array([[-hx, yv], [hx, yv]], dtype=np.float64), theta) + placed
                    slat_segs.append(np.r_[p01[0], p01[1]])
                if rng.random() < 0.5:
                    slat_segs = wall_segs + slat_segs
                for s_arr in slat_segs:
                    _append_shape(s_arr[None, :], rgb, log_w, False, ref_row, ref_st)
                for k in range(start_i, n_added - 1):
                    local_edges.append((k, k + 1))
        else:
            # Family 6 (H174): Titleblock BORDER-HATCH parallel ticks (optional border rail + 10-32 parallel hatch segments)
            slant = 0.5 * tick_len if rng.random() < 0.6 else 0.0
            xs = np.linspace(-hx, hx, n_ticks)
            if rng.random() < 0.5:
                for yv in (-hy, hy):
                    r01 = _rot(np.array([[-hx, yv], [hx, yv]], dtype=np.float64), theta) + placed
                    _append_shape(np.r_[r01[0], r01[1]][None, :], rgb, log_w, False, ref_row, ref_st)
            for xv in xs:
                p01 = _rot(np.array([[xv - slant * 0.5, -hy], [xv + slant * 0.5, hy]], dtype=np.float64), theta) + placed
                _append_shape(np.r_[p01[0], p01[1]][None, :], rgb, log_w, False, ref_row, ref_st)
            for k in range(start_i, n_added - 1):
                local_edges.append((k, k + 1))

    if n_added == 0:
        return w

    new_x = np.stack(rows_x, axis=0).astype(w["x"].dtype)
    new_xy = np.stack(rows_xy, axis=0).astype(w["xy"].dtype)
    new_pts = np.stack(rows_pts, axis=0).astype(w["pts"].dtype)
    new_len = np.asarray(rows_len, dtype=w["length"].dtype)
    base_pos = int(w["pos"].max()) + 1 if len(w["pos"]) else 0
    new_pos = base_pos + np.arange(n_added, dtype=w["pos"].dtype)

    out = dict(w)
    out["xy"] = np.concatenate([w["xy"], new_xy], axis=0)
    out["pts"] = np.concatenate([w["pts"], new_pts], axis=0)
    out["length"] = np.concatenate([w["length"], new_len], axis=0)
    out["pos"] = np.concatenate([w["pos"], new_pos], axis=0)
    out["label"] = np.concatenate([w["label"], np.zeros(n_added, dtype=w["label"].dtype)], axis=0)
    out["layer"] = np.concatenate([w["layer"], np.zeros(n_added, dtype=w["layer"].dtype)], axis=0)
    if "ylayer" in w:
        out["ylayer"] = np.concatenate([w["ylayer"], np.zeros(n_added, dtype=w["ylayer"].dtype)], axis=0)
    if "lw" in w:
        out["lw"] = np.concatenate([w["lw"], np.ones(n_added, dtype=w["lw"].dtype)], axis=0)
    if "mode" in w:
        mval = w["mode"][0] if len(w["mode"]) else 0
        out["mode"] = np.concatenate([w["mode"], np.full(n_added, mval, dtype=w["mode"].dtype)], axis=0)
    if has_style_arr:
        new_st = np.asarray(rows_style, dtype=w["style"].dtype)
        out["style"] = np.concatenate([w["style"], new_st], axis=0)
    else:
        new_st = np.zeros(n_added, dtype=np.int64)
    if "ocls" in w:
        out["ocls"] = np.concatenate([w["ocls"], np.zeros(n_added, dtype=w["ocls"].dtype)], axis=0)
    if "octr" in w:
        out["octr"] = np.concatenate([w["octr"], np.full((n_added, 2), np.nan, dtype=w["octr"].dtype)], axis=0)
    if "oinst" in w:
        out["oinst"] = np.concatenate([w["oinst"], np.full(n_added, -1, dtype=w["oinst"].dtype)], axis=0)
    if "pair_teacher" in w:
        out["pair_teacher"] = np.concatenate([w["pair_teacher"], np.full(n_added, -1.0, dtype=w["pair_teacher"].dtype)], axis=0)

    # Recompute exact cKDTree neighbourhood context features (features.py:193-217) for injected shapes ONLY (<2ms)
    _fill_nb_features_fast(new_x, out, new_xy, 0, new_st if has_style_arr else None)

    out["x"] = np.concatenate([w["x"], new_x], axis=0)
    if "edges" in w and local_edges:
        ne = np.asarray([[base_pos + a, base_pos + b] for a, b in local_edges], dtype=np.int64)
        nk = np.ones(len(ne), dtype=np.int64)
        out["edges"] = np.concatenate([w["edges"], ne], axis=0)
        out["ekind"] = np.concatenate([w["ekind"], nk], axis=0)
    return out


def inject_parking_rows(w: dict, rng: np.random.Generator) -> dict:
    """OpenStroke54 (F291): 1-3 synthetic parking-stall rows (``label=0``) placed clear of the window's GT ducts.

    A row = 4-12 parallel stall lines (25-120 pt, spacing 12-60 pt, 90 deg or 60 / 45 deg to the row) on an optional base line, single or
    back to back. 60 % of rows copy a duct's exact colour and width (so the pen cannot tell them apart), 40 % are 0.4-0.6x thinner.
    Links as the graph builders would make them: stall-base tee (kind 4) + contact (16), consecutive stalls draw order (32),
    back-to-back stalls end to end (1) + contact (16). Neighbourhood ``context`` features are recomputed as in ``inject_neg_boxes``."""
    from scipy.spatial import cKDTree

    tru = np.flatnonzero(w["label"] > 0)
    if len(tru) < 4 or not len(w["x"]):
        return w
    tru_xy = w["xy"][tru]
    tree = cKDTree(tru_xy)
    n_pts = w["pts"].shape[1]
    tru_st = tru[w["x"][tru, HAS_STROKE] > 0.5]
    style_pool = tru_st if len(tru_st) else tru
    has_style_arr = "style" in w and len(w["style"]) == len(w["x"])
    rows_x, rows_xy, rows_pts, rows_len, rows_style = [], [], [], [], []
    links: list[tuple[int, int, int]] = []

    def _add(seg: np.ndarray, rgb, log_w, ref_row, ref_st) -> int:
        rx, rxy, rpts, rl = _synth_shape_row(seg[None, :], rgb, log_w, False, n_pts)
        rx[_I["style_shape_share"]] = ref_row[_I["style_shape_share"]]
        rx[_I["style_len_share"]] = ref_row[_I["style_len_share"]]
        rx[_I["seqno_rank"]] = float(np.clip(float(ref_row[_I["seqno_rank"]]) + rng.uniform(-0.05, 0.05), 0.0, 1.0))
        rows_x.append(rx); rows_xy.append(rxy); rows_pts.append(rpts); rows_len.append(rl); rows_style.append(ref_st)
        return len(rows_x) - 1

    for _ in range(int(rng.integers(1, 4))):
        ref = int(rng.choice(style_pool))
        ref_row = w["x"][ref]
        ref_st = int(w["style"][ref]) if has_style_arr else 0
        rgb = ref_row[STROKE].copy()
        log_w = float(ref_row[LOG_WIDTH])
        if log_w > 0.2 and rng.random() < 0.40:
            log_w = float(np.log1p(np.expm1(log_w) * float(rng.uniform(0.40, 0.60))))
        n = int(rng.integers(4, 13))
        L = float(rng.uniform(25.0, 120.0))
        sp = float(rng.uniform(12.0, 60.0))
        tilt = 0.5 * np.pi if rng.random() < 0.7 else float(rng.choice([np.pi / 3, np.pi / 4]))
        mode = rng.choice(["base", "double", "bare"], p=[0.5, 0.3, 0.2])
        span = (n - 1) * sp
        half_d = 0.5 * float(np.hypot(span + L, 2.0 * L if mode == "double" else L))
        anchor = tru_xy[int(rng.integers(0, len(tru_xy)))]
        placed = None
        for _try in range(6):
            ang_p = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = anchor + (half_d + float(rng.uniform(10.0, 80.0))) * np.array([np.cos(ang_p), np.sin(ang_p)])
            if float(tree.query(cand)[0]) >= half_d + 6.0:
                placed = cand
                break
        if placed is None:
            continue
        theta = float(rng.choice([0.0, 0.5 * np.pi])) if rng.random() < 0.8 else float(rng.uniform(0.0, np.pi))
        c, s_ = np.cos(theta), np.sin(theta)
        rot = lambda q: np.stack([q[:, 0] * c - q[:, 1] * s_, q[:, 0] * s_ + q[:, 1] * c], axis=1) + placed
        d = np.array([np.cos(tilt), np.sin(tilt)])
        base_i = None
        if mode != "bare":
            b = rot(np.array([[-0.5 * span - 4.0, 0.0], [0.5 * span + 4.0, 0.0]]))
            base_i = _add(np.r_[b[0], b[1]], rgb, log_w, ref_row, ref_st)
        sides = (1.0, -1.0) if mode == "double" else (1.0,)
        prev = {}
        for k in range(n):
            x0 = -0.5 * span + k * sp
            for sgn in sides:
                q = rot(np.array([[x0, 0.0], [x0 + sgn * L * d[0], sgn * L * d[1]]]))
                i = _add(np.r_[q[0], q[1]], rgb, log_w, ref_row, ref_st)
                if base_i is not None:
                    links.append((base_i, i, 4 | 16))
                if sgn in prev:
                    links.append((prev[sgn], i, 32))
                prev[sgn] = i
            if mode == "double":
                links.append((len(rows_x) - 2, len(rows_x) - 1, 1 | 16))
    n_added = len(rows_x)
    if n_added == 0:
        return w
    new_x = np.stack(rows_x, axis=0).astype(w["x"].dtype)
    new_xy = np.stack(rows_xy, axis=0).astype(w["xy"].dtype)
    new_pts = np.stack(rows_pts, axis=0).astype(w["pts"].dtype)
    new_len = np.asarray(rows_len, dtype=w["length"].dtype)
    base_pos = int(w["pos"].max()) + 1 if len(w["pos"]) else 0
    out = dict(w)
    out["xy"] = np.concatenate([w["xy"], new_xy], axis=0)
    out["pts"] = np.concatenate([w["pts"], new_pts], axis=0)
    out["length"] = np.concatenate([w["length"], new_len], axis=0)
    out["pos"] = np.concatenate([w["pos"], base_pos + np.arange(n_added, dtype=w["pos"].dtype)], axis=0)
    out["label"] = np.concatenate([w["label"], np.zeros(n_added, dtype=w["label"].dtype)], axis=0)
    out["layer"] = np.concatenate([w["layer"], np.zeros(n_added, dtype=w["layer"].dtype)], axis=0)
    for key, fill in (("ylayer", 0), ("lw", 1), ("ocls", 0), ("oinst", -1), ("pair_teacher", -1.0)):
        if key in w:
            out[key] = np.concatenate([w[key], np.full(n_added, fill, dtype=w[key].dtype)], axis=0)
    if "mode" in w:
        out["mode"] = np.concatenate([w["mode"], np.full(n_added, w["mode"][0] if len(w["mode"]) else 0, dtype=w["mode"].dtype)], axis=0)
    if "octr" in w:
        out["octr"] = np.concatenate([w["octr"], np.full((n_added, 2), np.nan, dtype=w["octr"].dtype)], axis=0)
    new_st = np.asarray(rows_style, dtype=w["style"].dtype if has_style_arr else np.int64)
    if has_style_arr:
        out["style"] = np.concatenate([w["style"], new_st], axis=0)
    _fill_nb_features_fast(new_x, out, new_xy, 0, new_st if has_style_arr else None)
    out["x"] = np.concatenate([w["x"], new_x], axis=0)
    if "edges" in w and links:
        ne = np.asarray([[base_pos + a, base_pos + b] for a, b, _ in links], dtype=np.int64)
        nk = np.asarray([k for _, _, k in links], dtype=np.int64)
        out["edges"] = np.concatenate([w["edges"], ne], axis=0)
        out["ekind"] = np.concatenate([w["ekind"], nk], axis=0)
    return out


def inject_neg_dims_and_frames(w: dict, rng: np.random.Generator) -> dict:
    """OpenStroke58-Line (F305): inject synthetic same-pipe-style CAD dimension chains & repeated table/frame
    grids (``label=0``) placed clear of GT pipes, with realistic graph links and recomputed cKDTree context.

    Directly targets the #1 FIRE FP failure mode (64% of Val13 FP: ``IFE-DIM`` / ``KT-Dim`` dim chains and
    repeated ``layer '0'`` parallel frame/table lines drawn in the exact same pen as fire pipes):
      - Family A (2-4 CAD dimension chains): 2-5 collinear dimension spans (20-110 pt) + perpendicular
        extension bars (8-26 pt) + 45-deg architectural tick slashes (3.0-6.5 pt) at every joint.
      - Family B (1-2 repeated table / frame grids): 4-10 identical-length parallel rails (60-260 pt,
        spacing 12-42 pt) bounded by 2 perpendicular edge bars (exact congruent CAD template cohorts!).
    70% copy a real positive pipe's exact ``(rgb, log_width)`` so pen alone cannot reject them; 30% use thin pens.
    """
    from scipy.spatial import cKDTree

    tru = np.flatnonzero(w["label"] > 0)
    if len(tru) < 4 or not len(w["x"]):
        return w
    tru_xy = w["xy"][tru]
    tree = cKDTree(tru_xy)
    n_pts = w["pts"].shape[1]
    tru_st = tru[w["x"][tru, HAS_STROKE] > 0.5]
    style_pool = tru_st if len(tru_st) else tru
    has_style_arr = "style" in w and len(w["style"]) == len(w["x"])

    rows_x, rows_xy, rows_pts, rows_len, rows_style = [], [], [], [], []
    links: list[tuple[int, int, int]] = []

    def _add(seg: np.ndarray, rgb, log_w, ref_row, ref_st) -> int:
        rx, rxy, rpts, rl = _synth_shape_row(seg[None, :], rgb, log_w, False, n_pts)
        rx[_I["style_shape_share"]] = ref_row[_I["style_shape_share"]]
        rx[_I["style_len_share"]] = ref_row[_I["style_len_share"]]
        rx[_I["seqno_rank"]] = float(np.clip(float(ref_row[_I["seqno_rank"]]) + rng.uniform(-0.05, 0.05), 0.0, 1.0))
        rows_x.append(rx); rows_xy.append(rxy); rows_pts.append(rpts); rows_len.append(rl); rows_style.append(ref_st)
        return len(rows_x) - 1

    # Family A: 2-4 CAD dimension chains (collinear dim spans + extension lines + 45-deg tick slashes)
    for _ in range(int(rng.integers(2, 5))):
        ref = int(rng.choice(style_pool))
        ref_row = w["x"][ref]
        ref_st = int(w["style"][ref]) if has_style_arr else 0
        rgb = ref_row[STROKE].copy()
        log_w = float(ref_row[LOG_WIDTH])
        if log_w > 0.15 and rng.random() < 0.30:
            log_w = float(np.log1p(np.expm1(log_w) * float(rng.uniform(0.35, 0.65))))
        n_sp = int(rng.integers(2, 6))
        spans = rng.uniform(18.0, 95.0, size=n_sp)
        tot_l = float(spans.sum())
        ext_l = float(rng.uniform(8.0, 26.0))
        tick_h = float(rng.uniform(1.8, 3.8))
        half_d = 0.5 * float(np.hypot(tot_l, ext_l + 2.0 * tick_h))
        anchor = tru_xy[int(rng.integers(0, len(tru_xy)))]
        placed = None
        for _try in range(6):
            ang_p = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = anchor + (half_d + float(rng.uniform(8.0, 75.0))) * np.array([np.cos(ang_p), np.sin(ang_p)])
            if float(tree.query(cand)[0]) >= half_d + 5.0:
                placed = cand
                break
        if placed is None:
            continue
        theta = float(rng.choice([0.0, 0.5 * np.pi])) if rng.random() < 0.85 else float(rng.uniform(0.0, np.pi))
        c, s_ = np.cos(theta), np.sin(theta)
        rot = lambda q: np.stack([q[:, 0] * c - q[:, 1] * s_, q[:, 0] * s_ + q[:, 1] * c], axis=1) + placed
        xs = np.concatenate([[0.0], np.cumsum(spans)]) - 0.5 * tot_l
        ext_sgn = 1.0 if rng.random() < 0.5 else -1.0
        ext_ids = []
        tick_ids = []
        for k, xk in enumerate(xs):
            e_pts = rot(np.array([[xk, -ext_sgn * 2.5], [xk, ext_sgn * ext_l]]))
            ei = _add(np.r_[e_pts[0], e_pts[1]], rgb, log_w, ref_row, ref_st)
            ext_ids.append(ei)
            t_pts = rot(np.array([[xk - tick_h, -tick_h], [xk + tick_h, tick_h]]))
            ti = _add(np.r_[t_pts[0], t_pts[1]], rgb, log_w, ref_row, ref_st)
            tick_ids.append(ti)
            links.append((ei, ti, 4 | 16))
            if k > 0:
                links.append((ext_ids[k - 1], ei, 32))
                links.append((tick_ids[k - 1], ti, 32))
        prev_d = None
        for k in range(n_sp):
            d_pts = rot(np.array([[xs[k], 0.0], [xs[k + 1], 0.0]]))
            di = _add(np.r_[d_pts[0], d_pts[1]], rgb, log_w, ref_row, ref_st)
            links.append((di, ext_ids[k], 4 | 16))
            links.append((di, ext_ids[k + 1], 4 | 16))
            links.append((di, tick_ids[k], 4 | 16))
            links.append((di, tick_ids[k + 1], 4 | 16))
            if prev_d is not None:
                links.append((prev_d, di, 1 | 16 | 32))
            prev_d = di

    # Family B: 1-2 repeated parallel table / titleblock frame grids (identical-length rows + 2 vertical rails)
    for _ in range(int(rng.integers(1, 3))):
        ref = int(rng.choice(style_pool))
        ref_row = w["x"][ref]
        ref_st = int(w["style"][ref]) if has_style_arr else 0
        rgb = ref_row[STROKE].copy()
        log_w = float(ref_row[LOG_WIDTH])
        if log_w > 0.15 and rng.random() < 0.30:
            log_w = float(np.log1p(np.expm1(log_w) * float(rng.uniform(0.35, 0.65))))
        n_rows = int(rng.integers(4, 11))
        row_l = float(rng.uniform(55.0, 240.0))
        sp = float(rng.uniform(10.0, 38.0))
        tot_h = (n_rows - 1) * sp
        half_d = 0.5 * float(np.hypot(row_l, tot_h))
        anchor = tru_xy[int(rng.integers(0, len(tru_xy)))]
        placed = None
        for _try in range(6):
            ang_p = float(rng.uniform(0.0, 2.0 * np.pi))
            cand = anchor + (half_d + float(rng.uniform(10.0, 85.0))) * np.array([np.cos(ang_p), np.sin(ang_p)])
            if float(tree.query(cand)[0]) >= half_d + 6.0:
                placed = cand
                break
        if placed is None:
            continue
        theta = float(rng.choice([0.0, 0.5 * np.pi])) if rng.random() < 0.9 else float(rng.uniform(0.0, np.pi))
        c, s_ = np.cos(theta), np.sin(theta)
        rot = lambda q: np.stack([q[:, 0] * c - q[:, 1] * s_, q[:, 0] * s_ + q[:, 1] * c], axis=1) + placed
        r_left = rot(np.array([[-0.5 * row_l, -0.5 * tot_h], [-0.5 * row_l, 0.5 * tot_h]]))
        r_right = rot(np.array([[0.5 * row_l, -0.5 * tot_h], [0.5 * row_l, 0.5 * tot_h]]))
        il = _add(np.r_[r_left[0], r_left[1]], rgb, log_w, ref_row, ref_st)
        ir = _add(np.r_[r_right[0], r_right[1]], rgb, log_w, ref_row, ref_st)
        prev_r = None
        for k in range(n_rows):
            yk = -0.5 * tot_h + k * sp
            rp = rot(np.array([[-0.5 * row_l, yk], [0.5 * row_l, yk]]))
            ri = _add(np.r_[rp[0], rp[1]], rgb, log_w, ref_row, ref_st)
            k_end = (1 | 16) if k in (0, n_rows - 1) else (4 | 16)
            links.append((ri, il, k_end))
            links.append((ri, ir, k_end))
            if prev_r is not None:
                links.append((prev_r, ri, 32))
            prev_r = ri

    # Family C (OpenStroke60-Line, F308): 1 orthogonal structural column-grid / axis-grid matrix (220-880 pt)
    # drawn in a real pipe's exact pen (label=0, crossing over/near the plan with kind=4|16 grid crossings and
    # kind=32 parallel links, 0 pipe endpoints) — directly targets doc000164's 5x14 structural gridline FP!
    if rng.random() < 0.65:
        ref = int(rng.choice(style_pool))
        ref_row = w["x"][ref]
        ref_st = int(w["style"][ref]) if has_style_arr else 0
        rgb = ref_row[STROKE].copy()
        log_w = float(ref_row[LOG_WIDTH])
        n_h = int(rng.integers(3, 7))
        n_v = int(rng.integers(5, 13))
        gw = float(rng.uniform(220.0, 860.0))
        gh = float(rng.uniform(180.0, 560.0))
        # Center near the pipe cloud (simulating real building column grids running across the floor plan!)
        center = tru_xy.mean(axis=0) + rng.uniform(-80.0, 80.0, size=2)
        theta = float(rng.choice([0.0, 0.5 * np.pi])) if rng.random() < 0.92 else float(rng.uniform(0.0, np.pi))
        c, s_ = np.cos(theta), np.sin(theta)
        rot = lambda q: np.stack([q[:, 0] * c - q[:, 1] * s_, q[:, 0] * s_ + q[:, 1] * c], axis=1) + center
        # Non-uniform architectural bay spacings (like real column grids: e.g. 19pt, 46pt, 60pt, 168pt bays)
        hs_raw = np.cumsum(rng.uniform(0.4, 1.8, size=n_h))
        hs_y = (hs_raw / max(float(hs_raw[-1]), 1e-6) - 0.5) * gh
        vs_raw = np.cumsum(rng.uniform(0.3, 1.8, size=n_v))
        vs_x = (vs_raw / max(float(vs_raw[-1]), 1e-6) - 0.5) * gw
        # Slightly extend past outer intersections like CAD structural axis lines
        over_x, over_y = float(rng.uniform(8.0, 28.0)), float(rng.uniform(8.0, 28.0))
        h_ids = []
        for k, yk in enumerate(hs_y):
            hp = rot(np.array([[-0.5 * gw - over_x, yk], [0.5 * gw + over_x, yk]]))
            hi = _add(np.r_[hp[0], hp[1]], rgb, log_w, ref_row, ref_st)
            if k > 0:
                links.append((h_ids[-1], hi, 32))
            h_ids.append(hi)
        v_ids = []
        for k, xk in enumerate(vs_x):
            vp = rot(np.array([[xk, -0.5 * gh - over_y], [xk, 0.5 * gh + over_y]]))
            vi = _add(np.r_[vp[0], vp[1]], rgb, log_w, ref_row, ref_st)
            if k > 0:
                links.append((v_ids[-1], vi, 32))
            for hi in h_ids:
                links.append((vi, hi, 4 | 16))
            v_ids.append(vi)

    n_added = len(rows_x)
    if n_added == 0:
        return w
    new_x = np.stack(rows_x, axis=0).astype(w["x"].dtype)
    new_xy = np.stack(rows_xy, axis=0).astype(w["xy"].dtype)
    new_pts = np.stack(rows_pts, axis=0).astype(w["pts"].dtype)
    new_len = np.asarray(rows_len, dtype=w["length"].dtype)
    base_pos = int(w["pos"].max()) + 1 if len(w["pos"]) else 0
    out = dict(w)
    out["xy"] = np.concatenate([w["xy"], new_xy], axis=0)
    out["pts"] = np.concatenate([w["pts"], new_pts], axis=0)
    out["length"] = np.concatenate([w["length"], new_len], axis=0)
    out["pos"] = np.concatenate([w["pos"], base_pos + np.arange(n_added, dtype=w["pos"].dtype)], axis=0)
    out["label"] = np.concatenate([w["label"], np.zeros(n_added, dtype=w["label"].dtype)], axis=0)
    out["layer"] = np.concatenate([w["layer"], np.zeros(n_added, dtype=w["layer"].dtype)], axis=0)
    for key, fill in (("ylayer", 0), ("lw", 1), ("ocls", 0), ("oinst", -1), ("pair_teacher", -1.0)):
        if key in w:
            out[key] = np.concatenate([w[key], np.full(n_added, fill, dtype=w[key].dtype)], axis=0)
    if "mode" in w:
        out["mode"] = np.concatenate([w["mode"], np.full(n_added, w["mode"][0] if len(w["mode"]) else 0, dtype=w["mode"].dtype)], axis=0)
    if "octr" in w:
        out["octr"] = np.concatenate([w["octr"], np.full((n_added, 2), np.nan, dtype=w["octr"].dtype)], axis=0)
    new_st = np.asarray(rows_style, dtype=w["style"].dtype if has_style_arr else np.int64)
    if has_style_arr:
        out["style"] = np.concatenate([w["style"], new_st], axis=0)
    _fill_nb_features_fast(new_x, out, new_xy, 0, new_st if has_style_arr else None)
    out["x"] = np.concatenate([w["x"], new_x], axis=0)
    if "edges" in w and links:
        ne = np.asarray([[base_pos + a, base_pos + b] for a, b, _ in links], dtype=np.int64)
        nk = np.asarray([k for _, _, k in links], dtype=np.int64)
        out["edges"] = np.concatenate([w["edges"], ne], axis=0)
        out["ekind"] = np.concatenate([w["ekind"], nk], axis=0)
    return out


#: F279: columns ``_synth_shape_row`` computes from the new geometry (everything else -- draw order, page / style / neighbour
#: context -- stays the shape's own)
_RIBBON_COLS = np.array(sorted({_I[k] for k in (
    "log_len", "log_bbox_w", "log_bbox_h", "log_bbox_diag", "elong", "fill_ratio", "dir_cos2", "dir_sin2", "dir_coherence",
    "log_nseg", "frac_l", "frac_c", "frac_re", "frac_qu", "closed_ends", "type_s", "type_f", "type_fs", "log_width",
    "stroke_r", "stroke_g", "stroke_b", "has_stroke", "fill_r", "fill_g", "fill_b", "has_fill", "stroke_opacity",
    "fill_opacity", "close_path", "dashed")}), dtype=np.int64)


def _end_with_corner_xy(s0x: float, s0y: float, s1x: float, s1y: float, s2x: float, s2y: float, step: float):
    ex, ey = s1x - s2x, s1y - s2y
    ne = math.hypot(ex, ey)
    dx, dy = s0x - s1x, s0y - s1y
    if ne < 1e-9:
        u = 0.0
        ux = uy = 0.0
    else:
        ux, uy = ex / ne, ey / ne
        den = 2.0 * (step - (dx * ux + dy * uy))
        u = (step * step - (dx * dx + dy * dy)) / den if abs(den) > 1e-9 else 0.0
        if u < 0.0:
            u = 0.0
        elif u > step:
            u = step
    cx, cy = s1x + ux * u, s1y + uy * u
    rx, ry = s0x - cx, s0y - cy
    nr = math.hypot(rx, ry)
    if nr < 1e-9:
        return (s0x, s0y), (cx, cy)
    sc = (nr + 0.5 * step) / nr
    return (cx + rx * sc, cy + ry * sc), (cx, cy)


def _polyline_vertices(p: np.ndarray, arc_len: float | None = None, tol_deg: float = 3.0) -> np.ndarray:
    """Corner vertices of a stroke known only by its ``SHAPE_POINTS`` arc-length samples (features.shape_points samples at
    (k + 0.5) / P): drops repeated and collinear samples, puts the two ends back half a step out and the corners back where
    the samples cut them."""
    pts_l = p.tolist() if isinstance(p, np.ndarray) else p
    x0, y0 = float(pts_l[0][0]), float(pts_l[0][1])
    keep = [(x0, y0)]
    lx, ly = x0, y0
    for qx, qy in pts_l[1:]:
        qx, qy = float(qx), float(qy)
        if math.hypot(qx - lx, qy - ly) > 1e-3:
            keep.append((qx, qy))
            lx, ly = qx, qy
    nk = len(keep)
    if nk < 2:
        return np.asarray(keep, dtype=np.float64)
    step = (
        (float(arc_len) / len(pts_l))
        if arc_len
        else float(np.median([math.hypot(keep[i + 1][0] - keep[i][0], keep[i + 1][1] - keep[i][1]) for i in range(nk - 1)]))
    )
    if nk >= 3:
        h0, h1 = _end_with_corner_xy(keep[0][0], keep[0][1], keep[1][0], keep[1][1], keep[2][0], keep[2][1], step)
        t0, t1 = _end_with_corner_xy(keep[-1][0], keep[-1][1], keep[-2][0], keep[-2][1], keep[-3][0], keep[-3][1], step)
        keep = [h0, h1, *keep[1:-1], t1, t0]
    else:
        dx, dy = keep[1][0] - keep[0][0], keep[1][1] - keep[0][1]
        n = max(math.hypot(dx, dy), 1e-9)
        hs = 0.5 * step / n
        keep = [(keep[0][0] - dx * hs, keep[0][1] - dy * hs), (keep[1][0] + dx * hs, keep[1][1] + dy * hs)]
    v = [keep[0]]
    cos_t = math.cos(math.radians(tol_deg))
    vx, vy = keep[0]
    for i in range(1, len(keep) - 1):
        kx, ky = keep[i]
        nx, ny = keep[i + 1]
        ax, ay = kx - vx, ky - vy
        bx, by = nx - kx, ny - ky
        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
        if na < 1e-9 or nb < 1e-9 or (ax * bx + ay * by) / (na * nb) < cos_t:
            v.append((kx, ky))
            vx, vy = kx, ky
    v.append(keep[-1])
    i = 1
    lim = 1.02 * step
    while i < len(v) - 2:
        a0x, a0y = v[i - 1]
        a1x, a1y = v[i]
        b0x, b0y = v[i + 1]
        b1x, b1y = v[i + 2]
        lc = math.hypot(b0x - a1x, b0y - a1y)
        if lc <= lim:
            dax, day = a1x - a0x, a1y - a0y
            dbx, dby = b1x - b0x, b1y - b0y
            la, lb = math.hypot(dax, day), math.hypot(dbx, dby)
            den = dax * dby - day * dbx
            if abs(den) > 0.05 * la * lb:
                t = ((b0x - a0x) * dby - (b0y - a0y) * dbx) / den
                qx, qy = a0x + t * dax, a0y + t * day
                if math.hypot(qx - a1x, qy - a1y) <= 1.2 * lc and math.hypot(qx - b0x, qy - b0y) <= 1.2 * lc:
                    v[i:i + 2] = [(qx, qy)]
        i += 1
    return np.asarray(v, dtype=np.float64)


def _end_with_corner(s0: np.ndarray, s1: np.ndarray, s2: np.ndarray, step: float) -> list:
    h0, h1 = _end_with_corner_xy(float(s0[0]), float(s0[1]), float(s1[0]), float(s1[1]), float(s2[0]), float(s2[1]), step)
    return [np.asarray(h0, dtype=np.float64), np.asarray(h1, dtype=np.float64)]


def _restore_corners(v: np.ndarray, step: float) -> np.ndarray:
    """A corner between two samples shows up as a chamfer no longer than one sample step; put the corner back at the
    intersection of the two sides."""
    pts = [(float(p[0]), float(p[1])) for p in v]
    i = 1
    lim = 1.02 * step
    while i < len(pts) - 2:
        a0x, a0y = pts[i - 1]
        a1x, a1y = pts[i]
        b0x, b0y = pts[i + 1]
        b1x, b1y = pts[i + 2]
        lc = math.hypot(b0x - a1x, b0y - a1y)
        if lc <= lim:
            dax, day = a1x - a0x, a1y - a0y
            dbx, dby = b1x - b0x, b1y - b0y
            la, lb = math.hypot(dax, day), math.hypot(dbx, dby)
            den = dax * dby - day * dbx
            if abs(den) > 0.05 * la * lb:
                t = ((b0x - a0x) * dby - (b0y - a0y) * dbx) / den
                qx, qy = a0x + t * dax, a0y + t * day
                if math.hypot(qx - a1x, qy - a1y) <= 1.2 * lc and math.hypot(qx - b0x, qy - b0y) <= 1.2 * lc:
                    pts[i:i + 2] = [(qx, qy)]
        i += 1
    return np.asarray(pts, dtype=np.float64)


def triangulated_ribbon(vertices: np.ndarray, half_width: float) -> np.ndarray:
    """(6 * (V-1), 4) segments of an AutoCAD wide polyline as PDF exporters write it (F270 doc): every polyline segment becomes a
    quad split by its diagonal into two closed 3-segment triangles."""
    if len(vertices) < 2:
        return np.zeros((0, 4), dtype=np.float64)
    a = vertices[:-1]
    b = vertices[1:]
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    ok = n >= 1e-6
    if not ok.any():
        return np.zeros((0, 4), dtype=np.float64)
    if not ok.all():
        a, b, d, n = a[ok], b[ok], d[ok], n[ok]
    s = half_width / n
    ox, oy = -d[:, 1] * s, d[:, 0] * s
    alx, aly = a[:, 0] + ox, a[:, 1] + oy
    arx, ary = a[:, 0] - ox, a[:, 1] - oy
    blx, bly = b[:, 0] + ox, b[:, 1] + oy
    brx, bry = b[:, 0] - ox, b[:, 1] - oy
    out = np.empty((len(a), 6, 4), dtype=np.float64)
    out[:, 0, 0], out[:, 0, 1], out[:, 0, 2], out[:, 0, 3] = alx, aly, arx, ary
    out[:, 1, 0], out[:, 1, 1], out[:, 1, 2], out[:, 1, 3] = arx, ary, blx, bly
    out[:, 2, 0], out[:, 2, 1], out[:, 2, 2], out[:, 2, 3] = blx, bly, alx, aly
    out[:, 3, 0], out[:, 3, 1], out[:, 3, 2], out[:, 3, 3] = arx, ary, brx, bry
    out[:, 4, 0], out[:, 4, 1], out[:, 4, 2], out[:, 4, 3] = brx, bry, blx, bly
    out[:, 5, 0], out[:, 5, 1], out[:, 5, 2], out[:, 5, 3] = blx, bly, arx, ary
    return out.reshape(-1, 4)


def _ribbon_rows_ragged(seg_list: list[np.ndarray], rgb: np.ndarray, n_pts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``_synth_shape_row(..., log_w=0, close_path=False, has_fill=True)`` + ``shape_points`` for ragged segment counts."""
    n = len(seg_list)
    counts = np.fromiter((len(s) for s in seg_list), dtype=np.int64, count=n)
    off = np.empty(n + 1, dtype=np.int64)
    off[0] = 0
    np.cumsum(counts, out=off[1:])
    all_s = np.concatenate(seg_list, axis=0)
    dx = all_s[:, 2] - all_s[:, 0]
    dy = all_s[:, 3] - all_s[:, 1]
    sl = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    starts = off[:-1]
    ends = off[1:] - 1
    L = np.add.reduceat(sl, starts)
    c2 = np.add.reduceat(sl * np.cos(2.0 * ang), starts)
    s2 = np.add.reduceat(sl * np.sin(2.0 * ang), starts)
    lox = np.minimum.reduceat(np.minimum(all_s[:, 0], all_s[:, 2]), starts)
    hix = np.maximum.reduceat(np.maximum(all_s[:, 0], all_s[:, 2]), starts)
    loy = np.minimum.reduceat(np.minimum(all_s[:, 1], all_s[:, 3]), starts)
    hiy = np.maximum.reduceat(np.maximum(all_s[:, 1], all_s[:, 3]), starts)
    bw = hix - lox
    bh = hiy - loy
    diag = np.hypot(bw, bh)
    xy = np.stack([(lox + hix) * 0.5, (loy + hiy) * 0.5], axis=1)
    mag = np.hypot(c2, s2)
    ok = mag > 1e-12
    rows = np.zeros((n, N_FEATURES), dtype=np.float32)
    rows[:, _I["log_len"]] = np.log1p(L)
    rows[:, _I["log_bbox_w"]] = np.log1p(bw)
    rows[:, _I["log_bbox_h"]] = np.log1p(bh)
    rows[:, _I["log_bbox_diag"]] = np.log1p(diag)
    rows[:, _I["elong"]] = np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-6)
    rows[:, _I["fill_ratio"]] = L / np.maximum(diag, 1e-6) / 10.0
    rows[:, _I["dir_cos2"]] = np.where(ok, c2 / np.where(ok, mag, 1.0), 0.0)
    rows[:, _I["dir_sin2"]] = np.where(ok, s2 / np.where(ok, mag, 1.0), 0.0)
    rows[:, _I["dir_coherence"]] = mag / np.maximum(L, 1e-9)
    rows[:, _I["log_nseg"]] = np.log1p(counts)
    rows[:, _I["frac_l"]] = 1.0
    rows[:, _I["closed_ends"]] = (np.hypot(all_s[starts, 0] - all_s[ends, 2], all_s[starts, 1] - all_s[ends, 3]) < 1e-3).astype(np.float32)
    rows[:, _I["type_fs"]] = 1.0
    rows[:, FILL] = rgb
    rows[:, HAS_FILL] = 1.0
    rows[:, STROKE] = rgb
    rows[:, HAS_STROKE] = 1.0
    rows[:, _I["stroke_opacity"]] = 1.0
    rows[:, _I["fill_opacity"]] = 1.0
    pts = shape_points(all_s.astype(np.float32), off, n_pts)
    return rows, xy, pts


def _ribbon_rows_batch(segs: np.ndarray, rgb: np.ndarray, n_pts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``_synth_shape_row(..., log_w=0, close_path=False, has_fill=True)`` for N shapes of M segments each
    (``segs`` (N, M, 4)); returns (rows (N, F), xy (N, 2), pts (N, P, 2)) with the pipeline's own point sampler."""
    n, m = segs.shape[:2]
    dx = segs[..., 2] - segs[..., 0]
    dy = segs[..., 3] - segs[..., 1]
    sl = np.hypot(dx, dy)
    L = sl.sum(1)
    p_all = segs.reshape(n, -1, 2)
    lo, hi = p_all.min(1), p_all.max(1)
    bw, bh = hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]
    diag = np.hypot(bw, bh)
    xy = (lo + hi) * 0.5
    ang = np.arctan2(dy, dx)
    c2, s2 = (sl * np.cos(2 * ang)).sum(1), (sl * np.sin(2 * ang)).sum(1)
    mag = np.hypot(c2, s2)
    ok = mag > 1e-12
    rows = np.zeros((n, N_FEATURES), np.float32)
    rows[:, _I["log_len"]] = np.log1p(L)
    rows[:, _I["log_bbox_w"]] = np.log1p(bw)
    rows[:, _I["log_bbox_h"]] = np.log1p(bh)
    rows[:, _I["log_bbox_diag"]] = np.log1p(diag)
    rows[:, _I["elong"]] = np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-6)
    rows[:, _I["fill_ratio"]] = L / np.maximum(diag, 1e-6) / 10.0
    rows[:, _I["dir_cos2"]] = np.where(ok, c2 / np.where(ok, mag, 1.0), 0.0)
    rows[:, _I["dir_sin2"]] = np.where(ok, s2 / np.where(ok, mag, 1.0), 0.0)
    rows[:, _I["dir_coherence"]] = mag / np.maximum(L, 1e-9)
    rows[:, _I["log_nseg"]] = np.log1p(m)
    rows[:, _I["frac_l"]] = 1.0
    rows[:, _I["closed_ends"]] = (np.hypot(segs[:, 0, 0] - segs[:, -1, 2], segs[:, 0, 1] - segs[:, -1, 3]) < 1e-3).astype(np.float32)
    rows[:, _I["type_fs"]] = 1.0
    rows[:, FILL] = rgb
    rows[:, HAS_FILL] = 1.0
    rows[:, STROKE] = rgb
    rows[:, HAS_STROKE] = 1.0
    rows[:, _I["stroke_opacity"]] = 1.0
    rows[:, _I["fill_opacity"]] = 1.0
    off = np.arange(n + 1, dtype=np.int64) * m
    pts = shape_points(segs.reshape(-1, 4).astype(np.float32), off, n_pts)
    return rows, xy, pts


def _refresh_style_shares(x: np.ndarray) -> None:
    """Recompute ``style_shape_share`` and ``style_len_share`` in-place after token count / style changes."""
    if len(x) == 0:
        return
    s2 = style_ids(x)
    ns = int(s2.max()) + 1
    L_w = np.expm1(np.clip(x[:, _I["log_len"]].astype(np.float64), 0.0, 12.0))
    scnt = np.bincount(s2, minlength=ns).astype(np.float64)
    slen = np.bincount(s2, weights=L_w, minlength=ns)
    x[:, _I["style_shape_share"]] = (scnt[s2] / max(len(x), 1)).astype(x.dtype)
    x[:, _I["style_len_share"]] = (slen[s2] / max(float(L_w.sum()), 1e-6)).astype(x.dtype)


def _pts_to_segments_fallback(xy_i: np.ndarray, pts_i: np.ndarray) -> np.ndarray:
    """Fallback corner-preserving polyline segmentation from 16 sampled points when exact ``ms_seg`` is unavailable."""
    ap = xy_i[None, :].astype(np.float64) + pts_i.astype(np.float64)
    keep = [0]
    n_p = len(ap)
    for k in range(1, n_p - 1):
        v0 = ap[k] - ap[keep[-1]]
        v1 = ap[k + 1] - ap[k]
        l0 = float(np.hypot(v0[0], v0[1]))
        l1 = float(np.hypot(v1[0], v1[1]))
        if l0 < 1e-4 or l1 < 1e-4:
            continue
        cross = abs(v0[0] * v1[1] - v0[1] * v1[0]) / (l0 * l1)
        dot = (v0[0] * v1[0] + v0[1] * v1[1]) / (l0 * l1)
        if cross > 0.12 or dot < 0.0:
            keep.append(k)
    if keep[-1] != n_p - 1:
        keep.append(n_p - 1)
    if len(keep) < 2:
        return np.zeros((0, 4), dtype=np.float64)
    v = ap[keep]
    segs = np.concatenate([v[:-1], v[1:]], axis=1)
    sl = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[sl > 1e-4]


def _unflange_nseg1_objects(w: dict, rng: np.random.Generator, drop_rate: float) -> dict:
    """OpenStroke67-Poly (F363): drop short straight end-cap flanges on already-`nseg=1` 4-stroke foreground objects
    (Ducts, Reducers, Chân rẽ, and 2-arc+2-cap curved Elbows) so GPU facing-parallel & concentric-arc links train
    on un-flanged ducts across ALL training pages, even pages whose CAD already stored `nseg=1` lines."""
    if "oinst" not in w or "ocls" not in w or "label" not in w or len(w["x"]) < 4:
        return w
    oi = w["oinst"]
    oc = w["ocls"]
    y = w["label"]
    fg = (y > 0) & (oi >= 0) & (oc >= 1)
    if int(fg.sum()) < 4:
        return w
    x = w["x"]
    L = w["length"].astype(np.float64)
    fc = x[:, _I["frac_c"]] > 0.25
    fg_idx = np.flatnonzero(fg)
    oi_fg = oi[fg_idx]
    u_o, inv_o, cnt_o = np.unique(oi_fg, return_inverse=True, return_counts=True)
    four_o = np.flatnonzero(cnt_o == 4)
    if not len(four_o):
        return w
    # Group 4-stroke object rows via sort on inv_o (vectorized O(N log N))
    order = np.argsort(inv_o, kind="mergesort")
    sorted_idx = fg_idx[order]
    sorted_inv = inv_o[order]
    starts = np.searchsorted(sorted_inv, four_o, side="left")
    keep = np.ones(len(x), dtype=bool)
    dropped_any = False
    for st in starts.tolist():
        rows = sorted_idx[st : st + 4]
        is_c = fc[rows]
        if int(is_c.sum()) == 2:
            # 2 concentric curved arcs + 2 straight end caps -> drop straight end caps
            cands = rows[~is_c]
        else:
            rl = L[rows]
            mx_l = float(rl.max())
            short_m = (rl <= 0.72 * mx_l) & (~is_c)
            if int(short_m.sum()) != 2:
                continue
            cands = rows[short_m]
        for r_drop in cands.tolist():
            if rng.random() < drop_rate:
                keep[r_drop] = False
                dropped_any = True
    if not dropped_any or int(keep.sum()) < 2:
        return w
    n_orig = len(x)
    out = dict(w)
    for k, v in w.items():
        if isinstance(v, np.ndarray) and len(v) == n_orig and k not in ("edges", "ekind", "ltab", "page_ctx", "ms_pos", "ms_off", "ms_seg"):
            out[k] = v[keep]
    if "edges" in w and len(w["edges"]):
        alive_pos = out["pos"]
        e_cur = w["edges"]
        m_e = np.isin(e_cur[:, 0], alive_pos) & np.isin(e_cur[:, 1], alive_pos)
        out["edges"] = e_cur[m_e]
        out["ekind"] = w["ekind"][m_e]
    return out


def explode_polylines_window(
    w: dict,
    rng: np.random.Generator,
    *,
    max_tokens: int = 65536,
    unflange_p: float = 0.35,
) -> dict:
    """OpenStroke66-Poly (F361 / H204): explode multi-segment CAD polylines (``nseg > 1``) into exact individual
    Revit-style single-segment line tokens (``nseg = 1``), strictly preserving labels, ``oinst`` / ``ocls`` / ``octr``,
    exact 16-pt geometry, 47D features, neighborhood statistics, and internal + external graph links.

    Two label-blind modes (zero label shortcut):
      - Mode A (55 %): whole-window Revit mode exploding 85-100 % of ALL multi-segment stroked shapes (FG & BG);
        in 35 % of Mode-A windows, also drops 40-80 % of internal short transverse flange ticks between adjacent FG
        ducts (exact ``drop_tokens``-style removal, 0 invented labels) to simulate long un-flanged Revit duct runs.
      - Mode B (45 %): style-selective mode exploding 80-100 % of multi-segment shapes in 40-80 % of visual styles.
    """
    x = w["x"]
    xy = w["xy"]
    pts = w["pts"]
    n_orig = len(x)
    if n_orig < 4:
        return w

    type_s = x[:, _I["type_s"]] > 0.5
    nseg_approx = np.expm1(np.clip(x[:, _I["log_nseg"]].astype(np.float64), 0.0, 10.0))
    is_multi = type_s & (nseg_approx >= 1.5) & (nseg_approx <= 32.5)
    cand_rows = np.flatnonzero(is_multi)
    if not len(cand_rows):
        if unflange_p >= 0.45 and rng.random() < unflange_p:
            return _unflange_nseg1_objects(w, rng, float(rng.uniform(0.50, 0.90)))
        return w

    # Lookup exact CAD segments attached by load_page(..., attach_mseg=True) via page position w["pos"]
    ms_pos = w.get("ms_pos")
    ms_off = w.get("ms_off")
    ms_seg = w.get("ms_seg")
    has_ms = ms_pos is not None and len(ms_pos) > 0 and ms_off is not None and ms_seg is not None
    row_to_ms = np.full(n_orig, -1, dtype=np.int32)
    if has_ms:
        pos = w["pos"]
        idx_m = np.searchsorted(ms_pos, pos[cand_rows])
        ok = (idx_m < len(ms_pos)) & (ms_pos[np.minimum(idx_m, len(ms_pos) - 1)] == pos[cand_rows])
        row_to_ms[cand_rows[ok]] = idx_m[ok].astype(np.int32)

    # Select which multi-segment rows to explode (strictly label-blind)
    mode_full = bool(rng.random() < 0.55)
    if mode_full:
        p_exp = float(rng.uniform(0.85, 1.0))
        picked = cand_rows[rng.random(len(cand_rows)) < p_exp]
    else:
        sid = style_ids(x)
        c_sids = np.unique(sid[cand_rows])
        if len(c_sids) == 1:
            sel_sids = c_sids
        else:
            k_s = max(1, int(round(len(c_sids) * float(rng.uniform(0.40, 0.80)))))
            sel_sids = rng.choice(c_sids, size=min(k_s, len(c_sids)), replace=False)
        in_sel = np.isin(sid[cand_rows], sel_sids)
        p_exp = float(rng.uniform(0.80, 1.0))
        picked = cand_rows[in_sel & (rng.random(len(cand_rows)) < p_exp)]
    if not len(picked):
        return w

    # Enforce token budget (never push a window above max(n_orig, max_tokens)):
    # On full 65,536-token windows (common on dense 100K+ pages), spatially crop to ~36K coherent local tokens first
    # so we always have ~29K headroom to explode BOTH FG and BG polylines cleanly without punching random holes!
    cap = max(int(max_tokens), 1)
    if n_orig > int(0.62 * cap) and n_orig > 4096:
        xy_c = xy.astype(np.float64)
        fg_all = np.flatnonzero(w["label"] > 0)
        anc = xy_c[int(rng.choice(fg_all))] if len(fg_all) else xy_c[int(rng.integers(0, n_orig))]
        d2_anc = (xy_c[:, 0] - anc[0]) ** 2 + (xy_c[:, 1] - anc[1]) ** 2
        target_k = int(0.55 * cap)
        kth = int(np.argpartition(d2_anc, target_k)[target_k])
        r2_cut = float(d2_anc[kth])
        keep_pre = d2_anc <= r2_cut
        if int(keep_pre.sum()) > target_k:
            idx_k = np.flatnonzero(keep_pre)
            keep_pre = np.zeros(n_orig, dtype=bool)
            keep_pre[idx_k[:target_k]] = True
        w = {k: (v if k in WINDOW_TABLES else v[keep_pre]) for k, v in w.items()}
        x, xy, pts = w["x"], w["xy"], w["pts"]
        n_orig = len(x)
        type_s = x[:, _I["type_s"]] > 0.5
        nseg_approx = np.expm1(np.clip(x[:, _I["log_nseg"]].astype(np.float64), 0.0, 10.0))
        cand_rows = np.flatnonzero(type_s & (nseg_approx >= 1.5) & (nseg_approx <= 32.5))
        if not len(cand_rows):
            w.pop("ms_pos", None); w.pop("ms_off", None); w.pop("ms_seg", None)
            return w
        row_to_ms = np.full(n_orig, -1, dtype=np.int32)
        if has_ms:
            pos = w["pos"]
            idx_m = np.searchsorted(ms_pos, pos[cand_rows])
            ok = (idx_m < len(ms_pos)) & (ms_pos[np.minimum(idx_m, len(ms_pos) - 1)] == pos[cand_rows])
            row_to_ms[cand_rows[ok]] = idx_m[ok].astype(np.int32)
        if mode_full:
            picked = cand_rows[rng.random(len(cand_rows)) < p_exp]
        else:
            sid = style_ids(x)
            c_sids = np.unique(sid[cand_rows])
            k_s = max(1, int(round(len(c_sids) * float(rng.uniform(0.40, 0.80)))))
            sel_sids = c_sids if len(c_sids) == 1 else rng.choice(c_sids, size=min(k_s, len(c_sids)), replace=False)
            picked = cand_rows[np.isin(sid[cand_rows], sel_sids) & (rng.random(len(cand_rows)) < p_exp)]
        if not len(picked):
            w.pop("ms_pos", None); w.pop("ms_off", None); w.pop("ms_seg", None)
            return w

    budget_extra = max(cap - n_orig, 0)
    if budget_extra < 4:
        w.pop("ms_pos", None); w.pop("ms_off", None); w.pop("ms_seg", None)
        return w

    # Extract exact segment chunks per picked row
    seg_chunks: list[np.ndarray] = []
    rep_rows: list[int] = []
    counts: list[int] = []
    closed_loops: list[bool] = []
    est_extra = 0
    # Process FG rows and a shuffled order of BG rows interleaved fairly if budget is tight
    y_arr = w["label"]
    fg_p = picked[y_arr[picked] > 0]
    bg_p = picked[y_arr[picked] == 0]
    rng.shuffle(fg_p)
    rng.shuffle(bg_p)
    # Give FG at most half the extra budget so BG is always equally exploded (zero label shortcut!)
    fg_budget = max(budget_extra // 2, 1) if len(bg_p) else budget_extra
    ordered_batches = [(fg_p, fg_budget), (bg_p, budget_extra)]
    for batch_rows, limit in ordered_batches:
        for ri in batch_rows.tolist():
            mi = int(row_to_ms[ri])
            if mi >= 0:
                s0, s1 = int(ms_off[mi]), int(ms_off[mi + 1])
                sg = ms_seg[s0:s1].astype(np.float64, copy=False)
            else:
                sg = _pts_to_segments_fallback(xy[ri], pts[ri])
            if len(sg) < 2:
                continue
            sl = np.hypot(sg[:, 2] - sg[:, 0], sg[:, 3] - sg[:, 1])
            sg = sg[sl > 1e-4]
            if len(sg) < 2:
                continue
            add_n = len(sg) - 1
            if est_extra + add_n > limit:
                continue
            est_extra += add_n
            seg_chunks.append(sg)
            rep_rows.append(ri)
            counts.append(len(sg))
            is_cl = bool(np.hypot(sg[0, 0] - sg[-1, 2], sg[0, 1] - sg[-1, 3]) <= 0.5)
            closed_loops.append(is_cl)

    if not rep_rows:
        return w

    rep_idx = np.asarray(rep_rows, dtype=np.int64)
    cnt_arr = np.asarray(counts, dtype=np.int64)
    src_for_new = np.repeat(rep_idx, cnt_arr)
    all_segs = np.concatenate(seg_chunks, axis=0)
    tot_new = len(all_segs)
    n_pts = pts.shape[1]

    # Exact vectorized geometry, 16-pt samples, and 47D features for every child single-segment line
    p0 = all_segs[:, :2]
    p1 = all_segs[:, 2:]
    dv = p1 - p0
    sl = np.hypot(dv[:, 0], dv[:, 1])
    new_xy = (0.5 * (p0 + p1)).astype(xy.dtype)
    t_s = ((np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts) - 0.5)
    new_pts = (t_s[None, :, None] * dv[:, None, :]).astype(pts.dtype)
    bw = np.abs(dv[:, 0])
    bh = np.abs(dv[:, 1])
    diag = np.hypot(bw, bh)
    ang = np.arctan2(dv[:, 1], dv[:, 0])

    new_x = x[src_for_new].copy()
    new_x[:, _I["log_len"]] = np.log1p(sl).astype(x.dtype)
    new_x[:, _I["log_bbox_w"]] = np.log1p(bw).astype(x.dtype)
    new_x[:, _I["log_bbox_h"]] = np.log1p(bh).astype(x.dtype)
    new_x[:, _I["log_bbox_diag"]] = np.log1p(diag).astype(x.dtype)
    new_x[:, _I["elong"]] = (np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-6)).astype(x.dtype)
    new_x[:, _I["fill_ratio"]] = (sl / np.maximum(diag, 1e-6) / 10.0).astype(x.dtype)
    new_x[:, _I["dir_cos2"]] = np.cos(2.0 * ang).astype(x.dtype)
    new_x[:, _I["dir_sin2"]] = np.sin(2.0 * ang).astype(x.dtype)
    new_x[:, _I["dir_coherence"]] = 1.0
    new_x[:, _I["log_nseg"]] = np.float32(np.log1p(1.0))
    new_x[:, _I["frac_l"]] = 1.0
    new_x[:, _I["frac_c"]] = 0.0
    new_x[:, _I["frac_re"]] = 0.0
    new_x[:, _I["frac_qu"]] = 0.0
    new_x[:, _I["closed_ends"]] = 0.0
    new_x[:, _I["close_path"]] = 0.0
    child_off = np.concatenate([np.arange(c, dtype=np.float64) for c in counts])
    new_x[:, _I["seqno_rank"]] = np.clip(new_x[:, _I["seqno_rank"]].astype(np.float64) + child_off * 1e-5, 0.0, 1.0).astype(x.dtype)

    # Optional sub-mode (Mode A): drop 40-90 % of short transverse end-caps on 4-edge closed foreground polylines
    # (Ducts, Reducers, Chân rẽ: 4 segments, closed loop, two short opposite sides) -> simulates un-flanged Revit runs!
    child_keep = np.ones(tot_new, dtype=bool)
    if mode_full and unflange_p > 0.0 and "ocls" in w and rng.random() < unflange_p:
        ocls_arr = w["ocls"]
        drop_flange_rate = float(rng.uniform(0.50, 0.90)) if unflange_p >= 0.45 else float(rng.uniform(0.40, 0.80))
        all_fg_cls = unflange_p >= 0.45
        off_c = 0
        for ri, mc, is_cl in zip(rep_rows, counts, closed_loops):
            cls_ok = (int(ocls_arr[ri]) >= 1) if all_fg_cls else (int(ocls_arr[ri]) == 1)
            if is_cl and mc == 4 and cls_ok and int(y_arr[ri]) > 0:
                seg_l = sl[off_c : off_c + 4]
                mx_l = float(seg_l.max())
                short_m = seg_l <= (0.72 if all_fg_cls else 0.65) * mx_l
                if int(short_m.sum()) == 2:
                    for k_s in np.flatnonzero(short_m).tolist():
                        if rng.random() < drop_flange_rate:
                            child_keep[off_c + k_s] = False
            off_c += mc

    keep_orig = np.ones(n_orig, dtype=bool)
    keep_orig[rep_idx] = False
    base_pos = int(w["pos"].max()) + 1 if n_orig else 0
    new_pos_full = base_pos + np.arange(tot_new, dtype=w["pos"].dtype)

    # Filter dropped flange children cleanly (edges referencing dropped pos are filtered automatically by collate)
    if not child_keep.all():
        new_xy_k = new_xy[child_keep]
        new_pts_k = new_pts[child_keep]
        new_len_k = sl[child_keep].astype(w["length"].dtype)
        new_pos_k = new_pos_full[child_keep]
        new_x_k = new_x[child_keep]
        src_k = src_for_new[child_keep]
    else:
        new_xy_k, new_pts_k, new_len_k, new_pos_k, new_x_k, src_k = (
            new_xy, new_pts, sl.astype(w["length"].dtype), new_pos_full, new_x, src_for_new
        )

    out = dict(w)
    out["xy"] = np.concatenate([xy[keep_orig], new_xy_k], axis=0)
    out["pts"] = np.concatenate([pts[keep_orig], new_pts_k], axis=0)
    out["length"] = np.concatenate([w["length"][keep_orig], new_len_k], axis=0)
    out["pos"] = np.concatenate([w["pos"][keep_orig], new_pos_k], axis=0)
    for rk in ("label", "layer", "ylayer", "lw", "mode", "style", "ocls", "octr", "oinst", "pair_teacher"):
        if rk in w:
            out[rk] = np.concatenate([w[rk][keep_orig], w[rk][src_k]], axis=0)

    n_added = len(new_x_k)
    new_layer = out["layer"][len(out["layer"]) - n_added :]
    new_st = out["style"][len(out["style"]) - n_added :] if "style" in out else None
    _fill_nb_features_fast(new_x_k, out, new_xy_k, new_layer, new_st)
    out["x"] = np.concatenate([x[keep_orig], new_x_k], axis=0)
    _refresh_style_shares(out["x"])
    if w.get("poly68") is not None:
        starts_p68 = np.zeros(len(rep_idx), dtype=np.int64)
        if len(rep_idx) > 1:
            starts_p68[1:] = np.cumsum(cnt_arr[:-1])
        out["poly68"] = {k: v.copy() for k, v in w["poly68"].items()}
        _expand_poly68_pos(out["poly68"], w["pos"][rep_idx], base_pos, starts_p68, cnt_arr)

    # Remap external edges onto closest child segment + emit exact internal endpoint-touch chain edges
    if "edges" in w:
        e_old = w["edges"]
        k_old = w["ekind"]
        n_rep = len(rep_idx)
        starts_c = np.zeros(n_rep, dtype=np.int64)
        if n_rep > 1:
            starts_c[1:] = np.cumsum(cnt_arr[:-1])

        old_pos = w["pos"]
        p_min = int(old_pos.min())
        p_span = int(old_pos.max()) - p_min + 1
        use_dense = p_span <= max(len(old_pos) * 4, 262144)

        if len(e_old):
            if use_dense:
                p2row = np.full(p_span, -1, dtype=np.int32)
                p2row[old_pos - p_min] = np.arange(n_orig, dtype=np.int32)
                p2rep = np.full(p_span, -1, dtype=np.int32)
                p2rep[old_pos[rep_idx] - p_min] = np.arange(n_rep, dtype=np.int32)
                valid_e = (e_old[:, 0] >= p_min) & (e_old[:, 0] < p_min + p_span) & (e_old[:, 1] >= p_min) & (e_old[:, 1] < p_min + p_span)
                e_cur = np.asarray(e_old[valid_e] if not valid_e.all() else e_old, dtype=np.int64).copy()
                k_cur = np.asarray(k_old[valid_e] if not valid_e.all() else k_old, dtype=np.int64).copy()
                off0 = (e_cur[:, 0] - p_min).astype(np.int32, copy=False)
                off1 = (e_cur[:, 1] - p_min).astype(np.int32, copy=False)
                r0, r1 = p2rep[off0], p2rep[off1]
                row0, row1 = p2row[off0], p2row[off1]
            else:
                pos_to_row = {int(pv): ri for ri, pv in enumerate(old_pos)}
                pos_to_rep = {int(old_pos[ri]): j for j, ri in enumerate(rep_idx)}
                e_cur = np.array(e_old, dtype=np.int64, copy=True)
                k_cur = np.array(k_old, dtype=np.int64, copy=True)
                r0 = np.array([pos_to_rep.get(int(v), -1) for v in e_cur[:, 0]], dtype=np.int32)
                r1 = np.array([pos_to_rep.get(int(v), -1) for v in e_cur[:, 1]], dtype=np.int32)
                row0 = np.array([pos_to_row.get(int(v), -1) for v in e_cur[:, 0]], dtype=np.int32)
                row1 = np.array([pos_to_row.get(int(v), -1) for v in e_cur[:, 1]], dtype=np.int32)

            # Vectorized nearest child midpoint lookup grouped by child segment count (<=32, < 1 ms for 200K edges)
            for col_e, r_col, other_row in ((0, r0, row1), (1, r1, row0)):
                mm = (r_col >= 0) & (other_row >= 0)
                if not mm.any():
                    continue
                e_ids = np.flatnonzero(mm)
                r_ids = r_col[e_ids]
                oxy = xy[other_row[e_ids]].astype(np.float64)
                mc_e = cnt_arr[r_ids]
                best_pos = np.empty(len(e_ids), dtype=np.int64)
                for mc_v in np.unique(mc_e).tolist():
                    sub = mc_e == mc_v
                    sub_r = r_ids[sub]
                    sc_sub = starts_c[sub_r]
                    cidx = sc_sub[:, None] + np.arange(mc_v, dtype=np.int64)[None, :]
                    cxy = new_xy[cidx].astype(np.float64)
                    d2 = ((cxy - oxy[sub, None, :]) ** 2).sum(axis=2)
                    best_pos[sub] = base_pos + sc_sub + np.argmin(d2, axis=1)
                e_cur[e_ids, col_e] = best_pos
                k_cur[e_ids] |= 16

            alive = (row0 >= 0) & (row1 >= 0) & (e_cur[:, 0] != e_cur[:, 1])
            if not alive.all():
                e_cur, k_cur = e_cur[alive], k_cur[alive]
        else:
            e_cur = np.zeros((0, 2), dtype=np.int64)
            k_cur = np.zeros(0, dtype=np.int64)

        # Internal touching polyline links (kind = 1 | 16 | 32 = endpoint + contact + draw_order)
        add_e = []
        add_k = []
        chain_kind = np.int64(1 | 16 | 32)
        for sc, mc, is_cl in zip(starts_c.tolist(), counts, closed_loops):
            if mc >= 2:
                ia = base_pos + sc + np.arange(mc - 1, dtype=np.int64)
                add_e.append(np.stack([ia, ia + 1], axis=1))
                add_k.append(np.full(mc - 1, chain_kind, dtype=np.int64))
                if is_cl and mc >= 3:
                    add_e.append(np.array([[base_pos + sc + mc - 1, base_pos + sc]], dtype=np.int64))
                    add_k.append(np.array([chain_kind], dtype=np.int64))
        if add_e:
            out["edges"] = np.concatenate([e_cur, *add_e], axis=0)
            out["ekind"] = np.concatenate([k_cur, *add_k], axis=0)
        else:
            out["edges"] = e_cur
            out["ekind"] = k_cur

    out.pop("ms_pos", None)
    out.pop("ms_off", None)
    out.pop("ms_seg", None)
    if unflange_p >= 0.45 and mode_full and rng.random() < unflange_p:
        out = _unflange_nseg1_objects(out, rng, float(rng.uniform(0.50, 0.90)))
    return out


def dup_stroke_window(w: dict, rng: np.random.Generator, *, max_tokens: int = 65536) -> dict:
    """OpenStroke66-Poly (F361): label-blind near-coincident duplicate stroke augmentation (simulates slightly jittered
    0.02-0.20 pt Revit 3D->2D top+bottom edges that survive exact <0.05 pt deduplication)."""
    x = w["x"]
    n_orig = len(x)
    room = max(int(max_tokens), n_orig) - n_orig
    if n_orig < 8 or room < 16:
        return w
    hs = x[:, HAS_STROKE] > 0.5
    if int(hs.sum()) < 4:
        return w
    sid = style_ids(x)
    s_groups = np.unique(sid[hs])
    k_g = int(rng.integers(1, min(3, len(s_groups)) + 1))
    picked_g = rng.choice(s_groups, size=k_g, replace=False)
    cand = np.flatnonzero(hs & np.isin(sid, picked_g))
    if not len(cand):
        return w
    frac = float(rng.uniform(0.30, 0.70))
    sel = cand[rng.random(len(cand)) < frac]
    if not len(sel):
        return w
    if len(sel) > room:
        sel = rng.choice(sel, size=room, replace=False)

    # Tiny random jitter 0.02-0.20 pt
    jit = rng.uniform(-0.18, 0.18, size=(len(sel), 2))
    base_pos = int(w["pos"].max()) + 1
    dup_pos = base_pos + np.arange(len(sel), dtype=w["pos"].dtype)
    dup_x = x[sel].copy()
    dup_x[:, _I["seqno_rank"]] = np.clip(dup_x[:, _I["seqno_rank"]] + 1e-5, 0.0, 1.0)
    out = dict(w)
    out["x"] = np.concatenate([x, dup_x], axis=0)
    out["xy"] = np.concatenate([w["xy"], w["xy"][sel] + jit], axis=0)
    out["pts"] = np.concatenate([w["pts"], w["pts"][sel]], axis=0)
    out["length"] = np.concatenate([w["length"], w["length"][sel]], axis=0)
    out["pos"] = np.concatenate([w["pos"], dup_pos], axis=0)
    for rk in ("label", "layer", "ylayer", "lw", "mode", "style", "ocls", "octr", "oinst", "pair_teacher"):
        if rk in w:
            out[rk] = np.concatenate([w[rk], w[rk][sel]], axis=0)
    if "edges" in w:
        new_e = np.stack([w["pos"][sel].astype(np.int64), dup_pos.astype(np.int64)], axis=1)
        new_k = np.full(len(sel), np.int64(1 | 16 | 32), dtype=np.int64)
        out["edges"] = np.concatenate([np.asarray(w["edges"], dtype=np.int64), new_e], axis=0)
        out["ekind"] = np.concatenate([np.asarray(w["ekind"], dtype=np.int64), new_k], axis=0)
    _refresh_style_shares(out["x"])
    return out


def _spatial_crop_before_zoom(w: dict, s: float, rng: np.random.Generator) -> dict:
    """OpenStroke66-Poly (F361): crop window to ~1/s linear span before multiplying by s > 1.25 so BOTH vector coords
    (pt) AND ImageBranch CNN rasters (max_px=2048) genuinely experience large-scale partial plans (e.g. 1/4\"=1'-0\")."""
    xy = w["xy"]
    n = len(xy)
    if n < 256 or s <= 1.25:
        return w
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    x1, y1 = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x, span_y = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    frac = float(np.clip(1.0 / s * rng.uniform(0.90, 1.15), 0.35, 0.85))
    cw, ch = span_x * frac, span_y * frac
    fg = np.flatnonzero(w["label"] > 0)
    if len(fg) and rng.random() < 0.85:
        anchor = xy[int(rng.choice(fg))]
    else:
        anchor = xy[int(rng.integers(0, n))]
    cx = float(anchor[0]) + float(rng.uniform(-0.25, 0.25)) * cw
    cy = float(anchor[1]) + float(rng.uniform(-0.25, 0.25)) * ch
    cx = float(np.clip(cx, x0 + 0.5 * cw, max(x0 + 0.5 * cw, x1 - 0.5 * cw)))
    cy = float(np.clip(cy, y0 + 0.5 * ch, max(y0 + 0.5 * ch, y1 - 0.5 * ch)))
    keep = (np.abs(xy[:, 0] - cx) <= 0.5 * cw) & (np.abs(xy[:, 1] - cy) <= 0.5 * ch)
    if int(keep.sum()) < min(64, n):
        return w
    # Avoid accidentally cropping away all positive strokes on a positive window
    if len(fg) and not bool((w["label"][keep] > 0).any()):
        return w
    out = {k: (v if k in WINDOW_TABLES else v[keep]) for k, v in w.items()}
    if out.get("poly68") is not None and len(out["poly68"]["poly_geo"]):
        pc = out["poly68"]["poly_center"].astype(np.float64)
        kp = np.flatnonzero((np.abs(pc[:, 0] - cx) <= 0.5 * cw + 5.0) & (np.abs(pc[:, 1] - cy) <= 0.5 * ch + 5.0))
        out["poly68"] = _subset_poly68(out["poly68"], kp)
    if "page_ctx" in out and out["page_ctx"] is not None:
        pctx = np.asarray(out["page_ctx"], dtype=np.float32).copy()
        n_win_new = int(keep.sum())
        pctx[0] = np.float32(np.log1p(max(float(n_win_new), 1.0)) / 12.0)
        pctx[1] = np.float32(1.0)
        out["page_ctx"] = pctx
    _refresh_style_shares(out["x"])
    return out


def _chain_straight_ribbons(
    w: dict,
    tgt: np.ndarray,
    ep_a: np.ndarray,
    ep_b: np.ndarray,
    hw_tgt: np.ndarray,
    sid_tgt: np.ndarray,
    rng: np.random.Generator,
    n_pts: int,
    *,
    tol: float = 1.5,
    max_chains: int = 250,
    max_segs: int = 10,
    max_chain_len: float = 2800.0,
) -> tuple[dict, np.ndarray, np.ndarray] | None:
    """F353: chain touching straight segments into realistic multi-segment AutoCAD wide-polyline ``type_fs`` (tc=2)
    ribbons (12-60 triangle segments, 200-2,800 pt), matching real CAD ``PLINE`` exports such as ``whitex`` / ``shilla``.

    Strict anti-leakage & multi-class safety lock:
      Two segments can ONLY chain when ALL FOUR match: visual style ``sid``, ``label`` (never mixes pipe/bg or
      FIRE ``main``/``branch``), ``oinst`` (never merges distinct objects/apartments), and ``ocls`` (never merges
      HVAC ``Duct``/``Elbow``). Background strokes of the same visual style chain alike (label-blind anti-shortcut).
    """
    from scipy.spatial import cKDTree

    m_cnt = len(tgt)
    if m_cnt < 4 or "ppos" in w:
        return None
    lab = w["label"]
    oinst = w.get("oinst")
    ocls = w.get("ocls")

    # Build compatibility key per straight candidate
    keys = [
        (
            int(sid_tgt[i]),
            int(lab[tgt[i]]),
            int(oinst[tgt[i]]) if oinst is not None else -1,
            int(ocls[tgt[i]]) if ocls is not None else 0,
        )
        for i in range(m_cnt)
    ]

    # Spatial touch search across all 2*M endpoints (endpoint 2*i = ep_a[i], 2*i+1 = ep_b[i])
    pts_ep = np.empty((2 * m_cnt, 2), dtype=np.float64)
    pts_ep[0::2] = ep_a
    pts_ep[1::2] = ep_b
    pairs = cKDTree(pts_ep).query_pairs(r=float(tol))
    if not pairs:
        return None

    # Keep closest compatible touching neighbor per (seg, side)
    best_nbr: list[list[tuple[float, int, int] | None]] = [[None, None] for _ in range(m_cnt)]
    for u_ep, v_ep in pairs:
        su, side_u = u_ep >> 1, u_ep & 1
        sv, side_v = v_ep >> 1, v_ep & 1
        if su == sv or keys[su] != keys[sv]:
            continue
        dist = float(np.hypot(pts_ep[u_ep, 0] - pts_ep[v_ep, 0], pts_ep[u_ep, 1] - pts_ep[v_ep, 1]))
        cur_u = best_nbr[su][side_u]
        if cur_u is None or dist < cur_u[0]:
            best_nbr[su][side_u] = (dist, sv, side_v)
        cur_v = best_nbr[sv][side_v]
        if cur_v is None or dist < cur_v[0]:
            best_nbr[sv][side_v] = (dist, su, side_u)

    seg_vec = ep_b - ep_a
    seg_len = np.hypot(seg_vec[:, 0], seg_vec[:, 1])
    seg_u = seg_vec / np.maximum(seg_len, 1e-9)[:, None]

    # Order seeds: foreground first (shuffled) + background (shuffled) so both FG & BG chains are represented
    has_nbr = [i for i in range(m_cnt) if best_nbr[i][0] is not None or best_nbr[i][1] is not None]
    if not has_nbr:
        return None
    fg_seeds = [i for i in has_nbr if lab[tgt[i]] > 0]
    bg_seeds = [i for i in has_nbr if lab[tgt[i]] == 0]
    rng.shuffle(fg_seeds)
    rng.shuffle(bg_seeds)
    fg_cap = max_chains // 2 if bg_seeds else max_chains
    seed_order = fg_seeds + bg_seeds

    used = np.zeros(m_cnt, dtype=bool)
    chains: list[list[int]] = []
    vert_list: list[np.ndarray] = []
    fg_chains = 0

    def _extend(start_seg: int, start_side: int, target_k: int, cur_len: float, cur_dir: np.ndarray,
                in_chain: set[int]) -> tuple[list[int], list[np.ndarray], float]:
        segs_out: list[int] = []
        verts_out: list[np.ndarray] = []
        cur_s, cur_side = start_seg, start_side
        d_prev = cur_dir
        tot_l = cur_len
        while len(segs_out) < target_k:
            nb = best_nbr[cur_s][cur_side]
            if nb is None:
                break
            _, nxt, nxt_entry_side = nb
            if used[nxt] or nxt in in_chain:
                break
            nxt_len = float(seg_len[nxt])
            if tot_l + nxt_len > max_chain_len:
                break
            # Direction along nxt moving AWAY from nxt_entry_side
            nxt_dir = seg_u[nxt] if nxt_entry_side == 0 else -seg_u[nxt]
            if float(d_prev[0] * nxt_dir[0] + d_prev[1] * nxt_dir[1]) < -0.85:
                break   # reject sharp 180-deg hairpin fold-back
            in_chain.add(nxt)
            segs_out.append(nxt)
            nxt_exit_side = 1 - nxt_entry_side
            verts_out.append(ep_b[nxt] if nxt_exit_side == 1 else ep_a[nxt])
            tot_l += nxt_len
            cur_s, cur_side = nxt, nxt_exit_side
            d_prev = nxt_dir
        return segs_out, verts_out, tot_l

    for seed in seed_order:
        if len(chains) >= max_chains:
            break
        if used[seed]:
            continue
        is_fg = bool(lab[tgt[seed]] > 0)
        if is_fg and fg_chains >= fg_cap and bg_seeds:
            continue
        target_k = int(rng.integers(2, max_segs + 1))
        in_ch = {seed}
        l0 = float(seg_len[seed])
        fwd_s, fwd_v, l1 = _extend(seed, 1, target_k - 1, l0, seg_u[seed], in_ch)
        rem_k = max(0, target_k - 1 - len(fwd_s))
        bwd_s, bwd_v, _ = _extend(seed, 0, rem_k, l1, -seg_u[seed], in_ch)
        ch = list(reversed(bwd_s)) + [seed] + fwd_s
        if len(ch) < 2:
            continue
        verts = list(reversed(bwd_v)) + [ep_a[seed], ep_b[seed]] + fwd_v
        for m_i in ch:
            used[m_i] = True
        chains.append(ch)
        vert_list.append(np.asarray(verts, dtype=np.float64))
        if is_fg:
            fg_chains += 1

    if not chains:
        return None

    seg_list: list[np.ndarray] = []
    valid_chains: list[list[int]] = []
    for ch, verts in zip(chains, vert_list):
        segs = triangulated_ribbon(verts, float(hw_tgt[ch[0]]))
        if len(segs):
            seg_list.append(segs)
            valid_chains.append(ch)
    if not valid_chains:
        return None

    x, xy, pts = w["x"], w["xy"], w["pts"]
    keepers = np.asarray([tgt[ch[0]] for ch in valid_chains], dtype=np.int64)
    rows_c, cxy_c, cpts_c = _ribbon_rows_ragged(seg_list, x[keepers][:, STROKE].astype(np.float32), n_pts)
    x[np.ix_(keepers, _RIBBON_COLS)] = rows_c[:, _RIBBON_COLS]
    xy[keepers] = cxy_c.astype(xy.dtype)
    pts[keepers] = cpts_c.astype(pts.dtype)
    new_len = w["length"].copy()
    new_len[keepers] = np.expm1(np.clip(rows_c[:, _I["log_len"]].astype(np.float64), 0.0, 12.0)).astype(new_len.dtype)

    n_orig = len(x)
    keep_mask = np.ones(n_orig, dtype=bool)
    pos = w["pos"]
    abs_old_pos: list[int] = []
    abs_new_pos: list[int] = []
    chained_local = np.zeros(m_cnt, dtype=bool)
    for ch in valid_chains:
        chained_local[ch] = True
        k_pos = int(pos[tgt[ch[0]]])
        for m_i in ch[1:]:
            row_i = int(tgt[m_i])
            keep_mask[row_i] = False
            abs_old_pos.append(int(pos[row_i]))
            abs_new_pos.append(k_pos)

    out = {k: (v if k in WINDOW_TABLES else v[keep_mask]) for k, v in w.items()}
    out["length"] = new_len[keep_mask]
    _refresh_style_shares(out["x"])
    if out.get("poly68") is not None and abs_old_pos:
        out["poly68"] = {k: v.copy() for k, v in out["poly68"].items()}
        _remap_poly68_absorbed_pos(out["poly68"], abs_old_pos, abs_new_pos)

    # Remap pos-based graph edges from absorbed chain segments -> keeper pos (preserving every external junction!)
    if "edges" in out and len(out["edges"]) and abs_old_pos:
        e_in = out["edges"]
        ek_in = out["ekind"]
        old_arr = np.asarray(abs_old_pos, dtype=np.int64)
        new_arr = np.asarray(abs_new_pos, dtype=np.int64)
        p_lo = int(min(int(e_in.min()), int(old_arr.min())))
        p_hi = int(max(int(e_in.max()), int(old_arr.max())))
        span = p_hi - p_lo + 1
        if span <= 4_000_000:
            rmap = np.arange(p_lo, p_hi + 1, dtype=np.int64)
            rmap[old_arr - p_lo] = new_arr
            e0 = rmap[e_in[:, 0] - p_lo]
            e1 = rmap[e_in[:, 1] - p_lo]
        else:
            mp = dict(zip(abs_old_pos, abs_new_pos))
            e0 = np.fromiter((mp.get(int(v), int(v)) for v in e_in[:, 0]), dtype=np.int64, count=len(e_in))
            e1 = np.fromiter((mp.get(int(v), int(v)) for v in e_in[:, 1]), dtype=np.int64, count=len(e_in))
        alive = e0 != e1
        e0, e1, ek = e0[alive], e1[alive], ek_in[alive]
        if len(e0):
            ea = np.minimum(e0, e1)
            eb = np.maximum(e0, e1)
            base_k = int(eb.max()) + 1
            key_e = ea * base_k + eb
            order_e = np.argsort(key_e, kind="stable")
            ks, eas, ebs, eks = key_e[order_e], ea[order_e], eb[order_e], ek[order_e]
            first = np.empty(len(ks), dtype=bool)
            first[0] = True
            first[1:] = ks[1:] != ks[:-1]
            grp_idx = np.flatnonzero(first)
            if len(grp_idx) < len(ks):
                ek_u = np.bitwise_or.reduceat(eks, grp_idx)
                out["edges"] = np.stack([eas[grp_idx], ebs[grp_idx]], axis=1)
                out["ekind"] = ek_u
            else:
                out["edges"] = np.stack([eas, ebs], axis=1)
                out["ekind"] = eks
        else:
            out["edges"] = np.zeros((0, 2), dtype=np.int64)
            out["ekind"] = np.zeros((0,), dtype=np.int64)

    # Remap old row indices -> new row indices in `out` for remaining (unchained) straight & non-straight shapes
    old_to_new = np.full(n_orig, -1, dtype=np.int64)
    old_to_new[keep_mask] = np.arange(int(keep_mask.sum()), dtype=np.int64)
    return out, old_to_new, chained_local


def ribbonize_window(w: dict, rng: np.random.Generator, *, max_shapes: int = 4000) -> dict:
    """F279 + F353 (label-blind): redraw 25-60 % of the window's straight-stroke styles as real triangulated
    wide-polyline ribbons (``type='fs'``, width 0, exact triangle geometry, 0.3-2.5 pt wide), the way AutoCAD / Foxit
    export ``PLINE`` with a global width. With 50 % probability, touching same-style / same-label / same-object
    straight segments are first chained into multi-segment bent ``type_fs`` ribbons (12-60 segs, 200-2,800 pt),
    closing the long-polyline ``tc=2`` domain gap without ever crossing class or instance boundaries."""
    x, xy, pts = w["x"], w["xy"], w["pts"]
    cand = ((x[:, TYPE_COLS[0]] > 0.5) & (x[:, HAS_STROKE] > 0.5) & (x[:, HAS_FILL] < 0.5)
            & (x[:, _I["frac_l"]] > 0.95) & (x[:, _I["log_len"]] > np.log1p(4.0)))
    idx = np.flatnonzero(cand)
    if len(idx) < 4:
        return w
    sid = style_ids(x[idx])
    groups = np.unique(sid)
    k = max(1, int(round(len(groups) * float(rng.uniform(0.25, 0.60)))))
    chosen = rng.choice(groups, size=min(k, len(groups)), replace=False)
    sel = idx[np.isin(sid, chosen)]
    if len(sel) > max_shapes:
        wts = np.expm1(np.clip(x[sel, _I["log_len"]].astype(np.float64), 0.0, 12.0))
        sel = rng.choice(sel, size=max_shapes, replace=False, p=wts / wts.sum())
    n_pts = pts.shape[1]
    sid_sel = style_ids(x[sel])
    ug, ginv = np.unique(sid_sel, return_inverse=True)
    hw_g = 0.5 * np.exp(rng.uniform(np.log(0.3), np.log(2.5), len(ug)))   # one ribbon width per style
    # fast path: straight strokes (all samples on one line: most duct walls / pipes) -> one quad, vectorized
    P = xy[sel].astype(np.float64)[:, None, :] + pts[sel].astype(np.float64)
    d = P[:, -1] - P[:, 0]
    nd = np.hypot(d[:, 0], d[:, 1])
    u = d / np.maximum(nd, 1e-9)[:, None]
    off_line = np.abs((P[..., 0] - P[:, :1, 0]) * u[:, None, 1] - (P[..., 1] - P[:, :1, 1]) * u[:, None, 0]).max(1)
    straight = (nd > 1e-6) & (off_line < 0.05)
    old_to_new: np.ndarray | None = None
    if straight.any():
        ids = np.flatnonzero(straight)
        arc = np.expm1(np.clip(x[sel[ids], _I["log_len"]].astype(np.float64), 0.0, 12.0))
        half_step = 0.5 * arc / n_pts
        a = P[ids, 0] - u[ids] * half_step[:, None]
        b = P[ids, -1] + u[ids] * half_step[:, None]
        hw_ids = hw_g[ginv[ids]]
        rem_mask = np.ones(len(ids), dtype=bool)
        if len(ids) >= 6 and rng.random() < 0.50:
            chained = _chain_straight_ribbons(w, sel[ids], a, b, hw_ids, ginv[ids], rng, n_pts)
            if chained is not None:
                w, old_to_new, chained_local = chained
                x, xy, pts = w["x"], w["xy"], w["pts"]
                rem_mask = ~chained_local
        if rem_mask.any():
            r_ids = ids[rem_mask]
            ra, rb = a[rem_mask], b[rem_mask]
            ru = u[r_ids]
            o = np.stack([-ru[:, 1], ru[:, 0]], 1) * hw_ids[rem_mask][:, None]
            al, ar, bl, br = ra + o, ra - o, rb + o, rb - o
            seg6 = np.stack([np.c_[al, ar], np.c_[ar, bl], np.c_[bl, al], np.c_[ar, br], np.c_[br, bl], np.c_[bl, ar]], 1)
            tgt = old_to_new[sel[r_ids]] if old_to_new is not None else sel[r_ids]
            rows, cxy, cpts = _ribbon_rows_batch(seg6, x[tgt][:, STROKE].astype(np.float32), n_pts)
            x[np.ix_(tgt, _RIBBON_COLS)] = rows[:, _RIBBON_COLS]
            xy[tgt] = cxy.astype(xy.dtype)
            pts[tgt] = cpts.astype(pts.dtype)
    ns_mask = ~straight
    if ns_mask.any():
        ns_ids = np.flatnonzero(ns_mask)
        ns_sel_orig = sel[ns_ids]
        ns_sel = old_to_new[ns_sel_orig] if old_to_new is not None else ns_sel_orig
        ns_hw = hw_g[ginv[ns_ids]].tolist()
        ns_arc = np.expm1(np.clip(x[ns_sel, _I["log_len"]], 0.0, 12.0)).tolist()
        ns_P = P[ns_ids].tolist()
        seg_list: list[np.ndarray] = []
        keep_tgt: list[int] = []
        for idx_k, pk, ak, hwk in zip(ns_sel.tolist(), ns_P, ns_arc, ns_hw):
            if idx_k < 0:
                continue
            v = _polyline_vertices(pk, float(ak))
            if len(v) < 2:
                continue
            segs = triangulated_ribbon(v, float(hwk))
            if len(segs):
                seg_list.append(segs)
                keep_tgt.append(idx_k)
        if seg_list:
            tgt2 = np.asarray(keep_tgt, dtype=np.int64)
            rows2, cxy2, cpts2 = _ribbon_rows_ragged(seg_list, x[tgt2][:, STROKE].astype(np.float32), n_pts)
            x[np.ix_(tgt2, _RIBBON_COLS)] = rows2[:, _RIBBON_COLS]
            xy[tgt2] = cxy2.astype(xy.dtype)
            pts[tgt2] = cpts2.astype(pts.dtype)
    return w


def dash_split_line(
    a: np.ndarray,
    b: np.ndarray,
    dash_len: float,
    gap_len: float,
    *,
    phase: float = 0.0,
    max_dashes: int = 160,
) -> np.ndarray:
    """Split a straight segment ``a -> b`` into CAD exploded dashes ``(M, 4)`` float64 ``[x0, y0, x1, y1]``.

    Used by both training-time ``dashize_window`` (F309 / H197) and inference stress-probes
    (``tools/eval_ood_hvac.py --stress dash | micro_dash``) so train and stress geometry match exactly.
    """
    d = b - a
    L = float(np.hypot(d[0], d[1]))
    pitch = float(dash_len + gap_len)
    if L < 1e-6 or dash_len <= 1e-4 or pitch <= 1e-4:
        return np.zeros((0, 4), dtype=np.float64)
    if L / pitch > max_dashes:
        # Preserve exact dash/gap ratio while keeping token count bounded on ultra-long segments
        scale = (L / max_dashes) / pitch
        dash_len = float(dash_len * scale)
        gap_len = float(gap_len * scale)
        pitch = dash_len + gap_len
    u = d / L
    t0 = float(phase % pitch)
    starts = np.arange(t0, L - 1e-4, pitch, dtype=np.float64)
    if t0 > gap_len + 0.25 * dash_len:
        # Partial leading dash before first phase boundary (realistic CAD dash phase)
        starts = np.r_[0.0, starts]
        ends = np.r_[min(t0 - gap_len, L), np.minimum(starts[1:] + dash_len, L)]
    else:
        ends = np.minimum(starts + dash_len, L)
    keep = (ends - starts) >= max(0.12, 0.20 * dash_len)
    starts, ends = starts[keep], ends[keep]
    if len(starts) < 2:
        return np.zeros((0, 4), dtype=np.float64)
    p0 = a[None, :] + starts[:, None] * u[None, :]
    p1 = a[None, :] + ends[:, None] * u[None, :]
    return np.concatenate([p0, p1], axis=1)


def dashize_window(
    w: dict,
    rng: np.random.Generator,
    *,
    max_added: int = 3600,
    max_dashes_per_shape: int = 160,
    line: bool = False,
) -> dict:
    """OpenStroke59-Poly (F309 / H197): explode a subset of straight strokes into CAD dashed / micro-dashed shape chains.

    ``line=True`` (1D pipe networks: FIRE / PLUMBING, F317): CAD pipe linetypes instead of duct walls. Long dashes
    (50 %: ``18-45 pt``, gap ``0.3-1.0x`` up to ``36 pt``, e.g. a main drawn ``35 pt`` on / ``32 pt`` off), medium dashes
    (30 %: ``4-18 pt``) and dense short dashes (20 %: ``1.5-5 pt``); no micro-dashes. Mode 1 explodes 30-85 % of the
    strokes of one pipe class (or of all classes) plus matched background strokes; with long gaps, 40 % of runs also get a
    short grey filler dash (label ``other``) in each gap, the dash-dot linetype seen on real drawings.

    Directly addresses the F309 finding where real CAD PDFs explode duct walls into either standard dashes
    (``2-8 pt``) or ultra-short ``0.30-0.40 pt`` micro-dashes (``gap = 0.18 pt``, ``width = 1.14 pt``) while keeping
    connected elbows/fittings solid.

    Three anti-shortcut sampling modes (randomly chosen per triggered window):
      - **Mode 1 (45%, mixed duct-dash + solid-fitting + matched BG dash)**: explodes 20-60% of foreground ``Duct``
        instances (``ocls == 1``, leaving Elbows/Reducers/Take-offs solid!) AND an equal-regime cohort of straight
        background strokes (``label == 0``) with the exact same ``(dash_len, gap_len)``.
      - **Mode 2 (35%, label-blind by visual style)**: explodes 15-45% of visual style groups regardless of label.
      - **Mode 3 (20%, pure-BG dashed negative)**: explodes only straight background strokes so the model never
        learns a ``dashed => duct`` shortcut and stays clean on dashed architectural/grid lines.

    Both standard CAD dashes (55%: ``dash 1.8-8.5 pt, gap 0.35-0.90x``) and micro-dashes (45%: ``dash 0.30-1.40 pt,
    gap 0.35-0.75x``) are generated with exact 47D vector features, 16-pt arc-length samples, cKDTree neighbourhood
    features, and remapped + internal collinear link-graph edges (``kind = 1|16|32`` for ``gap <= 0.5 pt`` plus
    ``2|16|32`` skip/dash bridges matching ``g5c1``).
    """
    from scipy.spatial import cKDTree

    x, xy, pts = w["x"], w["xy"], w["pts"]
    n_orig = len(x)
    if n_orig < 8 or max_added < 16:
        return w

    # Eligible straight open stroked shapes (length >= 4.0 pt)
    cand = (
        (x[:, TYPE_COLS[0]] > 0.5)
        & (x[:, HAS_STROKE] > 0.5)
        & (x[:, HAS_FILL] < 0.5)
        & (x[:, _I["frac_l"]] > 0.95)
        & (x[:, _I["closed_ends"]] < 0.5)
        & (x[:, _I["log_len"]] >= np.log1p(4.0))
    )
    cand_idx = np.flatnonzero(cand)
    if len(cand_idx) < 4:
        return w

    # Fast vectorized straightness check on the 16 arc-length samples (same test as ribbonize_window)
    n_pts = pts.shape[1]
    P = xy[cand_idx].astype(np.float64)[:, None, :] + pts[cand_idx].astype(np.float64)
    d_vec = P[:, -1] - P[:, 0]
    nd = np.hypot(d_vec[:, 0], d_vec[:, 1])
    u_vec = d_vec / np.maximum(nd, 1e-9)[:, None]
    off_line = np.abs(
        (P[..., 0] - P[:, :1, 0]) * u_vec[:, None, 1] - (P[..., 1] - P[:, :1, 1]) * u_vec[:, None, 0]
    ).max(1)
    arc_all = np.expm1(np.clip(x[cand_idx, _I["log_len"]].astype(np.float64), 0.0, 12.0))
    # Require straight single-line span consistent with arc length (excludes hairpins / zigzags)
    straight_ok = (nd >= 3.5) & (off_line < 0.08) & (arc_all <= nd * 1.15 + 1.0)
    if int(straight_ok.sum()) < 4:
        return w

    cand_idx = cand_idx[straight_ok]
    P = P[straight_ok]
    u_vec = u_vec[straight_ok]
    arc_all = arc_all[straight_ok]
    half_step = 0.5 * arc_all / float(n_pts)
    ep_a = P[:, 0] - u_vec * half_step[:, None]
    ep_b = P[:, -1] + u_vec * half_step[:, None]

    # Sample dash regime: 45% standard CAD dash, 55% micro-dash (0.28-1.35 pt like LTSCALE-small PDFs)
    is_micro = (not line) and bool(rng.random() < 0.55)
    if line:
        u_reg = float(rng.random())
        if u_reg < 0.50:
            dash_len = float(np.exp(rng.uniform(np.log(18.0), np.log(45.0))))
            gap_len = float(min(36.0, dash_len * rng.uniform(0.30, 1.00)))
        elif u_reg < 0.80:
            dash_len = float(np.exp(rng.uniform(np.log(4.0), np.log(18.0))))
            gap_len = float(dash_len * rng.uniform(0.30, 0.90))
        else:
            dash_len = float(np.exp(rng.uniform(np.log(1.5), np.log(5.0))))
            gap_len = float(dash_len * rng.uniform(0.30, 0.80))
    elif is_micro:
        dash_len = float(np.exp(rng.uniform(np.log(0.28), np.log(1.35))))
        gap_len = float(dash_len * rng.uniform(0.35, 0.75))
    else:
        dash_len = float(np.exp(rng.uniform(np.log(1.80), np.log(8.50))))
        gap_len = float(min(6.5, dash_len * rng.uniform(0.35, 0.90)))
    pitch = dash_len + gap_len

    # Select subset of candidates across 3 balanced anti-shortcut modes
    lab = w["label"]
    has_fg = bool((lab[cand_idx] > 0).any())
    has_bg = bool((lab[cand_idx] == 0).any())
    mode_u = float(rng.random())

    sel_local: np.ndarray
    if mode_u < 0.45 and has_fg:
        # Mode 1: mixed duct-dash + solid-elbow/fitting + matched straight BG dashes
        fg_loc = np.flatnonzero(lab[cand_idx] > 0)
        ocls_w = w.get("ocls")
        oinst_w = w.get("oinst")
        if line:
            # 1D pipes: one class at a time (main drawn dashed, branch solid, or the reverse), or every pipe class.
            # F335: when object labels (oinst >= 0) exist, select whole objects so augmentation never turns an object
            # half-dashed / half-solid (violating the pattern-pure object contract).
            fg_cls = np.unique(lab[cand_idx[fg_loc]])
            if len(fg_cls) > 1 and rng.random() < 0.70:
                fg_loc = fg_loc[lab[cand_idx[fg_loc]] == fg_cls[int(rng.integers(len(fg_cls)))]]
            if oinst_w is not None and (oinst_w[cand_idx[fg_loc]] >= 0).any():
                inst_loc = fg_loc[oinst_w[cand_idx[fg_loc]] >= 0]
                u_inst = np.unique(oinst_w[cand_idx[inst_loc]])
                k_inst = max(1, int(round(len(u_inst) * float(rng.uniform(0.30, 0.85)))))
                pick_inst = rng.choice(u_inst, size=min(k_inst, len(u_inst)), replace=False)
                fg_pick = inst_loc[np.isin(oinst_w[cand_idx[inst_loc]], pick_inst)]
            else:
                k_fg = max(1, int(round(len(fg_loc) * float(rng.uniform(0.30, 0.85)))))
                fg_pick = rng.choice(fg_loc, size=min(k_fg, len(fg_loc)), replace=False)
        elif ocls_w is not None and oinst_w is not None:
            # Prefer exploding Duct instances (ocls == 1) while leaving Elbows/Reducers solid!
            duct_loc = fg_loc[(ocls_w[cand_idx[fg_loc]] == 1) & (oinst_w[cand_idx[fg_loc]] >= 0)]
            if len(duct_loc) >= 2:
                u_inst = np.unique(oinst_w[cand_idx[duct_loc]])
                # F321: half of micro-dash Mode-1 runs explode 80-100% of Duct instances (whole-system micro-dash like
                # NOXH1 where l1_loo_p drops near 0 while Elbows/Reducers stay solid!), still paired 50/50 with BG dashes.
                frac_hi = float(rng.uniform(0.80, 1.00)) if (is_micro and rng.random() < 0.50) else float(rng.uniform(0.20, 0.60))
                k_inst = max(1, int(round(len(u_inst) * frac_hi)))
                pick_inst = rng.choice(u_inst, size=min(k_inst, len(u_inst)), replace=False)
                fg_pick = duct_loc[np.isin(oinst_w[cand_idx[duct_loc]], pick_inst)]
            else:
                k_fg = max(1, int(round(len(fg_loc) * float(rng.uniform(0.20, 0.55)))))
                fg_pick = rng.choice(fg_loc, size=min(k_fg, len(fg_loc)), replace=False)
        else:
            k_fg = max(1, int(round(len(fg_loc) * float(rng.uniform(0.20, 0.55)))))
            fg_pick = rng.choice(fg_loc, size=min(k_fg, len(fg_loc)), replace=False)

        # Pair with matched straight background strokes so dashed != foreground shortcut
        bg_pick = np.zeros(0, dtype=np.int64)
        if has_bg:
            bg_loc = np.flatnonzero(lab[cand_idx] == 0)
            n_bg_tgt = min(len(bg_loc), max(len(fg_pick), int(round(len(bg_loc) * float(rng.uniform(0.08, 0.25))))))
            if n_bg_tgt > 0:
                bg_pick = rng.choice(bg_loc, size=n_bg_tgt, replace=False)
        sel_groups: list[tuple[np.ndarray, int]] = [(fg_pick, max_added // 2), (bg_pick, max_added)]
        is_mode1 = True
    elif mode_u < 0.80:
        # Mode 2: strictly label-blind selection by visual style group, round-robin interleaved across chosen groups
        # so a single giant background hatch style never starves smaller pipe/duct styles under ``max_added`` (F319).
        sid = style_ids(x[cand_idx])
        groups = np.unique(sid)
        k_g = max(1, int(round(len(groups) * float(rng.uniform(0.15, 0.45)))))
        chosen_g = rng.choice(groups, size=min(k_g, len(groups)), replace=False)
        per_g = []
        for g in rng.permutation(chosen_g):
            gl = np.flatnonzero(sid == g)
            if len(gl):
                gl = gl[rng.permutation(len(gl))]
                if is_micro:
                    mod_m = arc_all[gl] <= 90.0
                    gl = np.concatenate([gl[mod_m], gl[~mod_m]])
                per_g.append(gl)
        if not per_g:
            return w
        max_gl = max(len(a) for a in per_g)
        rr = [a[k] for k in range(max_gl) for a in per_g if k < len(a)]
        sel_groups = [(np.asarray(rr, dtype=np.int64), max_added)]
        is_mode1 = False
    else:
        # Mode 3: pure background dashed negatives (architectural / grid / hidden lines)
        bg_loc = np.flatnonzero(lab[cand_idx] == 0)
        if len(bg_loc) < 2:
            return w
        sid_bg = style_ids(x[cand_idx[bg_loc]])
        groups = np.unique(sid_bg)
        k_g = max(1, int(round(len(groups) * float(rng.uniform(0.15, 0.45)))))
        chosen_g = rng.choice(groups, size=min(k_g, len(groups)), replace=False)
        sel_groups = [(bg_loc[np.isin(sid_bg, chosen_g)], max_added)]
        is_mode1 = False

    def _order_sel(arr: np.ndarray) -> np.ndarray:
        if len(arr) <= 1:
            return arr
        o = rng.permutation(len(arr))
        if is_micro:
            mod_m = arc_all[arr[o]] <= 90.0
            o = np.concatenate([o[mod_m], o[~mod_m]])
        return arr[o]

    if is_mode1 or mode_u >= 0.80:
        sel_groups = [(_order_sel(arr), cap) for arr, cap in sel_groups if len(arr)]
    if not sel_groups:
        return w

    # Build exploded dash segments under strict token budget ``max_added``
    # Optionally thicken micro-dash pen slightly (50% of micro runs) so raster image renders solid while vector is dashed
    boost_micro_w = is_micro and bool(rng.random() < 0.50)
    micro_w_log = float(np.log1p(10.0 * float(rng.uniform(0.55, 1.35)))) if boost_micro_w else 0.0

    replaced_orig: list[int] = []
    replaced_a: list[np.ndarray] = []
    replaced_b: list[np.ndarray] = []
    seg_chunks: list[np.ndarray] = []
    counts: list[int] = []
    eff_gaps: list[tuple[float, float]] = []
    tot_new = 0
    seen_loc: set[int] = set()

    for gi_idx, (arr_loc, group_cap) in enumerate(sel_groups):
        if is_mode1 and gi_idx == 1:
            # Pair Mode-1 FG dashes with balanced BG dashes (at least max_added//4 or matching FG count) without drowning FG
            cap_limit = min(max_added, tot_new + max(tot_new, max_added // 4))
        else:
            cap_limit = min(max_added, group_cap)
        for loc_v in arr_loc:
            loc = int(loc_v)
            if loc in seen_loc:
                continue
            if tot_new >= cap_limit:
                break
            L_i = float(arc_all[loc])
            if L_i < 2.2 * pitch:
                continue
            rem = cap_limit - tot_new
            if rem < 2:
                break
            cap_i = min(max_dashes_per_shape, rem)
            segs_i = dash_split_line(
                ep_a[loc], ep_b[loc], dash_len, gap_len,
                phase=float(rng.uniform(0.0, pitch)),
                max_dashes=cap_i,
            )
            m = len(segs_i)
            if m < 2:
                continue
            seen_loc.add(loc)
            d_eff = float(np.hypot(segs_i[0, 2] - segs_i[0, 0], segs_i[0, 3] - segs_i[0, 1]))
            g_eff = float(np.hypot(segs_i[1, 0] - segs_i[0, 2], segs_i[1, 1] - segs_i[0, 3]))
            replaced_orig.append(int(cand_idx[loc]))
            replaced_a.append(ep_a[loc])
            replaced_b.append(ep_b[loc])
            seg_chunks.append(segs_i)
            counts.append(m)
            eff_gaps.append((d_eff, g_eff))
            tot_new += m

    if tot_new == 0:
        return w

    rep_idx = np.asarray(replaced_orig, dtype=np.int64)
    cnt_arr = np.asarray(counts, dtype=np.int64)
    src_for_new = np.repeat(rep_idx, cnt_arr)  # (tot_new,) original row index for each dash child
    all_segs = np.concatenate(seg_chunks, axis=0)  # (tot_new, 4) float64
    tot_dash = tot_new
    # 1D dash-dot linetype: a short grey filler dash (label other) in the middle of each long gap, appended after every
    # dash child so the chain indices / edge remap below stay those of the dashes
    n_fill = 0
    if line and gap_len >= 6.0 and rng.random() < 0.40 and tot_new < max_added:
        f_len = float(min(0.45 * gap_len, rng.uniform(2.0, 6.0)))
        fill_segs, fill_src = [], []
        for segs_i, ri in zip(seg_chunks, rep_idx):
            if len(segs_i) < 2:
                continue
            e0 = segs_i[:-1, 2:4]
            s1 = segs_i[1:, 0:2]
            dvf = s1 - e0
            gl = np.hypot(dvf[:, 0], dvf[:, 1])
            ok = gl > 1.0
            if not ok.any():
                continue
            uf = dvf[ok] / gl[ok, None]
            mid = 0.5 * (e0[ok] + s1[ok])
            fs = np.concatenate([mid - uf * (0.5 * f_len), mid + uf * (0.5 * f_len)], axis=1)
            room = max_added - tot_new - sum(len(a) for a in fill_segs)
            if room <= 0:
                break
            fs = fs[:room]
            fill_segs.append(fs)
            fill_src.append(np.full(len(fs), ri, dtype=np.int64))
        if fill_segs:
            fsa = np.concatenate(fill_segs, axis=0)
            n_fill = len(fsa)
            all_segs = np.concatenate([all_segs, fsa], axis=0)
            src_for_new = np.concatenate([src_for_new, np.concatenate(fill_src)])
            tot_new += n_fill

    # Vectorized exact geometry + 16-pt samples + 47D feature update for all tot_new single-segment dashes (< 1 ms)
    p0 = all_segs[:, :2]
    p1 = all_segs[:, 2:]
    dv = p1 - p0
    sl = np.hypot(dv[:, 0], dv[:, 1])
    new_xy = (0.5 * (p0 + p1)).astype(xy.dtype)
    # 16 evenly spaced arc-length samples at (k + 0.5) / P relative to midpoint new_xy
    t_s = ((np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts) - 0.5)  # (P,)
    new_pts = (t_s[None, :, None] * dv[:, None, :]).astype(pts.dtype)
    bw = np.abs(dv[:, 0])
    bh = np.abs(dv[:, 1])
    diag = np.hypot(bw, bh)
    ang = np.arctan2(dv[:, 1], dv[:, 0])

    new_x = x[src_for_new].copy()
    new_x[:, _I["log_len"]] = np.log1p(sl).astype(x.dtype)
    new_x[:, _I["log_bbox_w"]] = np.log1p(bw).astype(x.dtype)
    new_x[:, _I["log_bbox_h"]] = np.log1p(bh).astype(x.dtype)
    new_x[:, _I["log_bbox_diag"]] = np.log1p(diag).astype(x.dtype)
    new_x[:, _I["elong"]] = (np.minimum(bw, bh) / np.maximum(np.maximum(bw, bh), 1e-6)).astype(x.dtype)
    new_x[:, _I["fill_ratio"]] = (sl / np.maximum(diag, 1e-6) / 10.0).astype(x.dtype)
    new_x[:, _I["dir_cos2"]] = np.cos(2.0 * ang).astype(x.dtype)
    new_x[:, _I["dir_sin2"]] = np.sin(2.0 * ang).astype(x.dtype)
    new_x[:, _I["dir_coherence"]] = 1.0
    new_x[:, _I["log_nseg"]] = np.float32(np.log1p(1.0))
    new_x[:, _I["frac_l"]] = 1.0
    new_x[:, _I["frac_c"]] = 0.0
    new_x[:, _I["frac_re"]] = 0.0
    new_x[:, _I["frac_qu"]] = 0.0
    new_x[:, _I["closed_ends"]] = 0.0
    new_x[:, _I["close_path"]] = 0.0
    new_x[:, _I["dashed"]] = 0.0
    keep_orig = np.ones(n_orig, dtype=bool)
    keep_orig[rep_idx] = False
    kept_x = x[keep_orig].copy() if boost_micro_w else x[keep_orig]
    if boost_micro_w:
        # F314 fix: lift LOG_WIDTH across the ENTIRE original visual style group (both exploded dashes AND
        # untouched same-style solid elbows/fittings!) BEFORE restyle_robust so they keep identical LOG_WIDTH
        # and stay 100% same_l1=True (matching real NOXH1 where 98.8% of micro-dash <-> elbow links are same_l1).
        orig_sid = style_ids(x)
        boost_sids = np.unique(orig_sid[rep_idx])
        boost_kept = np.isin(orig_sid[keep_orig], boost_sids)
        w_floor = np.float32(micro_w_log)
        new_x[:, LOG_WIDTH] = np.maximum(new_x[:, LOG_WIDTH], w_floor)
        kept_x[boost_kept, LOG_WIDTH] = np.maximum(kept_x[boost_kept, LOG_WIDTH], w_floor)
    # Monotonic tiny seqno_rank progression along each exploded chain (realistic CAD draw-order)
    child_off = np.concatenate([np.arange(c, dtype=np.float64) for c in counts] + [np.zeros(n_fill)])
    new_x[:, _I["seqno_rank"]] = np.clip(new_x[:, _I["seqno_rank"]].astype(np.float64) + child_off * 1e-5, 0.0, 1.0).astype(x.dtype)
    if n_fill:
        # filler dashes: their own thin grey pen (another entity on the drawing, not the pipe)
        fr = slice(tot_dash, tot_new)
        g = np.float32(rng.uniform(0.35, 0.65))
        new_x[tot_dash:tot_new, STROKE] = g
        new_x[fr, LOG_WIDTH] = np.float32(np.log1p(10.0 * float(rng.uniform(0.0, 0.3))))

    # Assemble updated window (drop replaced solid parents, append exploded dash children)
    base_pos = int(w["pos"].max()) + 1 if n_orig else 0
    new_pos = base_pos + np.arange(tot_new, dtype=w["pos"].dtype)
    new_len = sl.astype(w["length"].dtype)

    out = dict(w)
    out["xy"] = np.concatenate([xy[keep_orig], new_xy], axis=0)
    out["pts"] = np.concatenate([pts[keep_orig], new_pts], axis=0)
    out["length"] = np.concatenate([w["length"][keep_orig], new_len], axis=0)
    out["pos"] = np.concatenate([w["pos"][keep_orig], new_pos], axis=0)
    for rk in ("label", "layer", "ylayer", "lw", "mode", "style", "ocls", "octr", "oinst", "pair_teacher"):
        if rk in w:
            out[rk] = np.concatenate([w[rk][keep_orig], w[rk][src_for_new]], axis=0)
    if n_fill:
        tail = slice(len(out["label"]) - n_fill, None)
        out["label"] = out["label"].copy()
        out["label"][tail] = 0
        for rk, val in (("ocls", 0), ("oinst", -1), ("octr", np.nan), ("pair_teacher", 0)):
            if rk in out:
                arr = out[rk].copy()
                arr[tail] = val
                out[rk] = arr

    # Recompute exact cKDTree neighbourhood features for the new dash tokens (< 2 ms)
    new_layer = out["layer"][len(out["layer"]) - tot_new :]
    new_st = out["style"][len(out["style"]) - tot_new :] if "style" in out else None
    _fill_nb_features_fast(new_x, out, new_xy, new_layer, new_st)

    out["x"] = np.concatenate([kept_x, new_x], axis=0)
    # Refresh style_shape_share & style_len_share so non-restyled windows also have zero shortcut drift
    s_all = style_ids(out["x"])
    ns_all = int(s_all.max()) + 1
    L_all = np.expm1(np.clip(out["x"][:, _I["log_len"]].astype(np.float64), 0.0, 12.0))
    scnt_all = np.bincount(s_all, minlength=ns_all).astype(np.float64)
    slen_all = np.bincount(s_all, weights=L_all, minlength=ns_all)
    out["x"][:, _I["style_shape_share"]] = (scnt_all[s_all] / max(len(out["x"]), 1)).astype(x.dtype)
    out["x"][:, _I["style_len_share"]] = (slen_all[s_all] / max(float(L_all.sum()), 1e-6)).astype(x.dtype)
    if w.get("poly68") is not None:
        starts_p68 = np.zeros(len(rep_idx), dtype=np.int64)
        if len(rep_idx) > 1:
            starts_p68[1:] = np.cumsum(cnt_arr[:-1])
        out["poly68"] = {k: v.copy() for k, v in w["poly68"].items()}
        _expand_poly68_pos(out["poly68"], w["pos"][rep_idx], base_pos, starts_p68, cnt_arr)

    # Update link graph: remap parent-to-neighbour edges onto nearest child dash + add internal dash-chain links
    if "edges" in w:
        e_old = w["edges"]
        k_old = w["ekind"]
        n_rep = len(rep_idx)
        starts_c = np.zeros(n_rep, dtype=np.int64)
        if n_rep > 1:
            starts_c[1:] = np.cumsum(cnt_arr[:-1])

        # Fast pos -> orig_row lookup and replaced-parent lookup
        old_pos = w["pos"]
        p_min = int(old_pos.min())
        p_span = int(old_pos.max()) - p_min + 1
        use_dense = p_span <= max(len(old_pos) * 4, 262144)

        if len(e_old):
            if use_dense:
                p2row = np.full(p_span, -1, dtype=np.int32)
                p2row[old_pos - p_min] = np.arange(n_orig, dtype=np.int32)
                p2rep = np.full(p_span, -1, dtype=np.int32)
                p2rep[old_pos[rep_idx] - p_min] = np.arange(n_rep, dtype=np.int32)
                in0 = (e_old[:, 0] >= p_min) & (e_old[:, 0] < p_min + p_span)
                in1 = (e_old[:, 1] >= p_min) & (e_old[:, 1] < p_min + p_span)
                valid_e = in0 & in1
                if valid_e.all():
                    e_cur = np.array(e_old, dtype=np.int64, copy=True)
                    k_cur = np.array(k_old, dtype=np.int64, copy=True)
                else:
                    e_cur = np.asarray(e_old[valid_e], dtype=np.int64)
                    k_cur = np.asarray(k_old[valid_e], dtype=np.int64)
                off0 = (e_cur[:, 0] - p_min).astype(np.int32, copy=False)
                off1 = (e_cur[:, 1] - p_min).astype(np.int32, copy=False)
                r0 = p2rep[off0]
                r1 = p2rep[off1]
                row0 = p2row[off0]
                row1 = p2row[off1]
            else:
                pos_to_row = {int(pv): ri for ri, pv in enumerate(old_pos)}
                pos_to_rep = {int(old_pos[ri]): j for j, ri in enumerate(rep_idx)}
                e_cur = np.array(e_old, dtype=np.int64, copy=True)
                k_cur = np.array(k_old, dtype=np.int64, copy=True)
                r0 = np.array([pos_to_rep.get(int(v), -1) for v in e_cur[:, 0]], dtype=np.int32)
                r1 = np.array([pos_to_rep.get(int(v), -1) for v in e_cur[:, 1]], dtype=np.int32)
                row0 = np.array([pos_to_row.get(int(v), -1) for v in e_cur[:, 0]], dtype=np.int32)
                row1 = np.array([pos_to_row.get(int(v), -1) for v in e_cur[:, 1]], dtype=np.int32)

            rep_a_arr = np.stack(replaced_a, axis=0)
            rep_b_arr = np.stack(replaced_b, axis=0)
            rep_d_arr = rep_b_arr - rep_a_arr
            rep_l2 = np.maximum((rep_d_arr * rep_d_arr).sum(axis=1), 1e-9)

            # Project the other endpoint's midpoint onto the parent line [A, B] -> exact nearest child dash in O(1)
            m0 = (r0 >= 0) & (row1 >= 0)
            if m0.any():
                ri = r0[m0]
                other_xy = xy[row1[m0]].astype(np.float64)
                proj = ((other_xy - rep_a_arr[ri]) * rep_d_arr[ri]).sum(axis=1) / rep_l2[ri]
                ci = np.clip((proj * cnt_arr[ri]).astype(np.int64), 0, cnt_arr[ri] - 1)
                e_cur[m0, 0] = base_pos + starts_c[ri] + ci
                k_cur[m0] |= 16  # ensure physical contact bit survives tiny dash-phase offset at ends

            m1 = (r1 >= 0) & (row0 >= 0)
            if m1.any():
                ri = r1[m1]
                other_xy = xy[row0[m1]].astype(np.float64)
                proj = ((other_xy - rep_a_arr[ri]) * rep_d_arr[ri]).sum(axis=1) / rep_l2[ri]
                ci = np.clip((proj * cnt_arr[ri]).astype(np.int64), 0, cnt_arr[ri] - 1)
                e_cur[m1, 1] = base_pos + starts_c[ri] + ci
                k_cur[m1] |= 16

            # Keep only edges whose remapped endpoints both exist in out["pos"] and are distinct
            alive = (row0 >= 0) & (row1 >= 0) & (e_cur[:, 0] != e_cur[:, 1])
            if not alive.all():
                e_cur, k_cur = e_cur[alive], k_cur[alive]
        else:
            e_cur = np.zeros((0, 2), dtype=np.int64)
            k_cur = np.zeros(0, dtype=np.int64)

        # Internal collinear dash-chain edges matching exact graph.py / g5c1 semantics per exploded shape:
        #   - adjacent (c, c+1): draw_order (32) always; endpoint (1) if g_eff <= TOL (0.5 pt);
        #     gap (2) if TOL < g_eff <= GAP (8 pt) or (g_eff <= GAP_LONG (24 pt) and d_eff >= GAP_LONG_MIN_LEN (2.5 pt));
        #     contact (16) ONLY if g_eff <= CONTACT_TOL (2.5 pt) — never fabricate physical links across >24 pt gaps!
        #   - skip-1 (c, c+2): gap (2) + draw (32) (+ contact 16 only if <= CONTACT_TOL) when span in (TOL, GAP].
        from .graph import CONTACT_TOL, GAP, GAP_LONG, GAP_LONG_MIN_LEN, TOL

        add_e = []
        add_k = []
        for sc, mc, (d_eff, g_eff) in zip(starts_c, cnt_arr, eff_gaps):
            adj_kind = 32
            if g_eff <= TOL:
                adj_kind |= 1 | 16
            else:
                if g_eff <= GAP or (g_eff <= GAP_LONG and d_eff >= GAP_LONG_MIN_LEN):
                    adj_kind |= 2
                if g_eff <= CONTACT_TOL:
                    adj_kind |= 16
            if mc >= 2:
                idx_a = base_pos + sc + np.arange(mc - 1, dtype=np.int64)
                add_e.append(np.stack([idx_a, idx_a + 1], axis=1))
                add_k.append(np.full(mc - 1, np.int64(adj_kind), dtype=np.int64))
            skip_span = d_eff + 2.0 * g_eff
            if mc >= 3 and TOL < skip_span <= GAP:
                skip_kind = np.int64(34 | (16 if skip_span <= CONTACT_TOL else 0))
                idx_s = base_pos + sc + np.arange(mc - 2, dtype=np.int64)
                add_e.append(np.stack([idx_s, idx_s + 2], axis=1))
                add_k.append(np.full(mc - 2, skip_kind, dtype=np.int64))
        if add_e:
            out["edges"] = np.concatenate([e_cur, *add_e], axis=0)
            out["ekind"] = np.concatenate([k_cur, *add_k], axis=0)
        else:
            out["edges"] = e_cur
            out["ekind"] = k_cur

    return out


def heavy_pen_window(
    x: np.ndarray,
    rng: np.random.Generator,
    *,
    label: np.ndarray | None = None,
    bidir: bool = False,
) -> None:
    """F279 / F363 (in place): 1-3 random stroke styles become the heaviest pen of the window (1.15-2.5x the current
    maximum width). With ``bidir=True`` (OpenStroke67-Poly), 65% of calls specifically boost background-dominant styles
    to BOTH heavy width (`1.0-2.2 pt`) AND pure dark black (`RGB <= 0.12`), directly breaking the thick-black-pen
    shortcut observed on US renovation walls, door swings, section cuts, and keynote hexagons (`P07/P13/P14/P15`)."""
    hs = x[:, HAS_STROKE] > 0.5
    if int(hs.sum()) < 4:
        return
    idx = np.flatnonzero(hs)
    sid = style_ids(x[idx])
    groups = np.unique(sid)
    if len(groups) < 2:
        return
    w_max = float(np.expm1(np.clip(x[idx, LOG_WIDTH].astype(np.float64), 0.0, 10.0)).max()) / 10.0
    w_max = max(w_max, 0.25)

    dark_bg_mode = bool(bidir and label is not None and rng.random() < 0.65)
    chosen_pool = groups
    if dark_bg_mode:
        y_hs = label[idx] > 0
        bg_groups = []
        for g in groups:
            mg = sid == g
            if int(mg.sum()) >= 3 and float(y_hs[mg].mean()) < 0.20:
                bg_groups.append(g)
        if bg_groups:
            chosen_pool = np.asarray(bg_groups, dtype=groups.dtype)

    k_max = 3 if bidir else 2
    k = int(rng.integers(1, min(k_max, len(chosen_pool)) + 1))
    for g in rng.choice(chosen_pool, size=k, replace=False):
        sel = idx[sid == g]
        if bidir:
            new_w = max(w_max * float(rng.uniform(1.20, 2.4)), float(rng.uniform(0.95, 2.10)))
            x[sel, LOG_WIDTH] = np.float32(np.log1p(10.0 * new_w))
            if dark_bg_mode or rng.random() < 0.60:
                gray_v = float(rng.uniform(0.0, 0.12))
                x[sel, _STROKE_SL] = np.float32(gray_v)
        else:
            new_w = w_max * float(rng.uniform(1.15, 2.5))
            x[sel, LOG_WIDTH] = np.float32(np.log1p(10.0 * new_w))
    s2 = style_ids(x)
    ns = int(s2.max()) + 1
    L_w = np.expm1(np.clip(x[:, _I["log_len"]].astype(np.float64), 0.0, 12.0))
    scnt = np.bincount(s2, minlength=ns).astype(np.float64)
    slen = np.bincount(s2, weights=L_w, minlength=ns)
    x[:, _I["style_shape_share"]] = (scnt[s2] / max(len(x), 1)).astype(x.dtype)
    x[:, _I["style_len_share"]] = (slen[s2] / max(float(L_w.sum()), 1e-6)).astype(x.dtype)


def pale_fg_window(x: np.ndarray, rng: np.random.Generator) -> None:
    """OpenStroke67-Poly (F363, label-blind, in place): render ALL visible stroked paths in thin (`0.16-0.38 pt`)
    low-contrast pale/mid-gray (`RGB 0.45-0.78`), reproducing enlarged Revit roof/demolition plans (`P08`, `P15`)
    where ducts are drawn in pale thin gray indistinguishable in pen weight/darkness from the architectural underlay."""
    hs = x[:, HAS_STROKE] > 0.5
    if int(hs.sum()) < 4:
        return
    idx = np.flatnonzero(hs)
    vis = idx[lightness(x[idx, _STROKE_SL]) < 0.92]
    if not len(vis):
        return
    base_w = float(rng.uniform(0.16, 0.38))
    base_g = float(rng.uniform(0.45, 0.78))
    if rng.random() < 0.50:
        x[vis, LOG_WIDTH] = np.float32(np.log1p(10.0 * base_w))
        x[vis, _STROKE_SL] = np.float32(base_g)
    else:
        sid = style_ids(x[vis])
        ng = int(sid.max()) + 1
        gw = rng.uniform(0.16, 0.38, size=ng).astype(np.float32)
        gg = rng.uniform(0.45, 0.78, size=ng).astype(np.float32)
        x[vis, LOG_WIDTH] = np.log1p(10.0 * gw[sid]).astype(x.dtype)
        x[vis, _STROKE_SL] = gg[sid, None].astype(x.dtype)
    _refresh_style_shares(x)


def augment(w: dict, aug: Augment, rng: np.random.Generator) -> dict:
    # OpenStroke66/67 (F361 / F363): explode multi-segment CAD polylines BEFORE geometric transforms so exact ms_seg coordinates
    # match the raw page frame, then flip/rot/scale/dash/restyle compose cleanly on top of the exploded nseg=1 segments.
    if getattr(aug, "explode_aug", 0.0) > 0 and rng.random() < aug.explode_aug:
        uf_p = 0.50 if getattr(aug, "pale_fg", 0.0) > 0 else 0.35
        w = explode_polylines_window(w, rng, unflange_p=uf_p)
    else:
        w.pop("ms_pos", None)
        w.pop("ms_off", None)
        w.pop("ms_seg", None)
    x, xy, pts = w["x"], w["xy"], w["pts"]
    oc = w.get("octr")  # E62: object centres move with the shapes
    pp = w.get("ppts")  # OpenStroke34: piece points move with the shapes
    if rng.random() < aug.fliplr:
        xy[:, 0] = -xy[:, 0]
        pts[..., 0] = -pts[..., 0]
        x[:, DIR_SIN] = -x[:, DIR_SIN]
        if oc is not None:
            oc[:, 0] = -oc[:, 0]
        if pp is not None:
            pp[..., 0] = -pp[..., 0]
        _transform_poly68_geo(w.get("poly68"), fliplr=True)
    if aug.rot90:
        rk = int(rng.integers(0, 4))
        _rot90_arrays(rk, xy, pts, x, oc=oc, pp=pp)
        _transform_poly68_geo(w.get("poly68"), rot90_k=rk)
    if aug.rot_free > 0 and rng.random() < aug.rot_free:
        theta = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
        if abs(theta) < np.deg2rad(5.0):
            theta = float(np.deg2rad(45.0) * (1.0 if rng.random() < 0.5 else -1.0))
        _rot_angle_arrays(theta, xy, pts, x, oc=oc, pp=pp)
        _transform_poly68_geo(w.get("poly68"), theta=theta)
    if aug.scale > 0:
        s = float(np.exp(rng.uniform(-np.log1p(aug.scale), np.log1p(aug.scale))))
        if getattr(aug, "spatial_zoom", 0.0) > 0 and s > 1.25 and rng.random() < aug.spatial_zoom:
            w = _spatial_crop_before_zoom(w, s, rng)
            x, xy, pts = w["x"], w["xy"], w["pts"]
            oc = w.get("octr")
            pp = w.get("ppts")
        xy *= s
        pts *= s
        if oc is not None:
            oc *= s
        if pp is not None:
            pp *= s
            w["plen"] = w["plen"] * s
        _transform_poly68_geo(w.get("poly68"), scale=s)
        for j in LOG_LENGTH_FEATURES:
            x[:, j] = np.log1p(np.expm1(x[:, j]) * s)
        x[:, LOG_WIDTH] = np.log1p(np.expm1(x[:, LOG_WIDTH]) * s)
    if aug.ribbon_aug > 0 and rng.random() < aug.ribbon_aug:   # F279: before colours / widths, so restyle treats ribbons like any shape
        w = ribbonize_window(w, rng)
        x, xy, pts = w["x"], w["xy"], w["pts"]
    if getattr(aug, "dash_aug", 0.0) > 0 and rng.random() < aug.dash_aug:   # F309: before restyle so duct+elbow share restyled pens
        w = dashize_window(w, rng, line=aug.restyle_mode in ("line", "fire"))
        x, xy, pts = w["x"], w["xy"], w["pts"]
    if getattr(aug, "dup_aug", 0.0) > 0 and rng.random() < aug.dup_aug:   # F361: near-coincident Revit 3D->2D duplicate robustness
        w = dup_stroke_window(w, rng)
        x, xy, pts = w["x"], w["xy"], w["pts"]
    if rng.random() < aug.color:
        perm = rng.permutation(3)
        x[:, STROKE] = x[:, STROKE][:, perm]
        x[:, FILL] = x[:, FILL][:, perm]
    if rng.random() < aug.restyle:
        if aug.restyle_mode in ("line", "fire"):
            restyle_robust(x, rng, flat_p=0.45)
        elif aug.restyle_mode == "robust":
            restyle_robust(x, rng)
        elif aug.restyle_mode == "order":
            restyle_order(x, rng)
        else:
            restyle(x, rng)
    if getattr(aug, "pale_fg", 0.0) > 0 and rng.random() < aug.pale_fg:
        pale_fg_window(x, rng)
    elif aug.heavy_pen > 0 and rng.random() < aug.heavy_pen:   # F279/F363: after restyle (2-way dark BG when pale_fg > 0)
        heavy_pen_window(x, rng, label=w.get("label"), bidir=getattr(aug, "pale_fg", 0.0) > 0)
    if aug.restyle_mode in ("robust", "line", "fire"):
        # Universal 100% draw-order invariance across BOTH 2D region & 1D line CAD primitives
        # (breaks `seqno_rank > 0.7 => foreground` shortcut regardless of CAD/PDF exporter order)
        sq = x[:, _I["seqno_rank"]].astype(np.float64)
        if rng.random() < 0.5:
            sq = 1.0 - sq
        x[:, _I["seqno_rank"]] = ((sq + float(rng.random())) % 1.0).astype(x.dtype)
    if rng.random() < aug.gray:
        for cols in (STROKE, FILL):
            g = x[:, cols].mean(axis=1, keepdims=True)
            x[:, cols] = g
    if aug.sparse_bg > 0 and rng.random() < aug.sparse_bg:
        bg = w["label"] == 0
        if int(bg.sum()) >= 64 and bool((w["label"] > 0).any()):
            if rng.random() < 0.50 and "xy" in w and len(w["xy"]) == len(bg):
                # F356 Dual-mode spatial-zone exterior clearing: keeps 100% of pipes everywhere plus a real
                # architectural building core strip/box (20–55% of window extent), while clearing 92–100% of
                # background outside that core -> reproduces outdoor/basement perimeter plans (e.g. `p111`)
                # where pipes extend into clean white space without turning pure schematics positive.
                xy_s = w["xy"].astype(np.float64)
                x0, y0 = float(xy_s[:, 0].min()), float(xy_s[:, 1].min())
                span_x = max(float(xy_s[:, 0].max()) - x0, 1.0)
                span_y = max(float(xy_s[:, 1].max()) - y0, 1.0)
                mode_z = int(rng.integers(0, 3))
                if mode_z == 0:  # horizontal building band
                    bh = float(rng.uniform(0.22, 0.55)) * span_y
                    by = y0 + float(rng.uniform(0.0, max(span_y - bh, 0.0)))
                    in_core = (xy_s[:, 1] >= by) & (xy_s[:, 1] <= by + bh)
                elif mode_z == 1:  # vertical building band
                    bw = float(rng.uniform(0.22, 0.55)) * span_x
                    bx = x0 + float(rng.uniform(0.0, max(span_x - bw, 0.0)))
                    in_core = (xy_s[:, 0] >= bx) & (xy_s[:, 0] <= bx + bw)
                else:  # 2D building core sub-rectangle
                    bw = float(rng.uniform(0.35, 0.70)) * span_x
                    bh = float(rng.uniform(0.35, 0.70)) * span_y
                    bx = x0 + float(rng.uniform(0.0, max(span_x - bw, 0.0)))
                    by = y0 + float(rng.uniform(0.0, max(span_y - bh, 0.0)))
                    in_core = (xy_s[:, 0] >= bx) & (xy_s[:, 0] <= bx + bw) & (xy_s[:, 1] >= by) & (xy_s[:, 1] <= by + bh)
                core_keep_p = float(rng.uniform(0.55, 1.0))
                ext_keep_p = float(rng.uniform(0.0, 0.08))
                u_sp = rng.random(len(bg))
                keep = (~bg) | (in_core & (u_sp < core_keep_p)) | ((~in_core) & (u_sp < ext_keep_p))
            else:
                drop_frac = float(rng.uniform(0.60, 0.95))
                keep = (~bg) | (rng.random(len(w["label"])) >= drop_frac)
            keep_frac = float(keep.mean())
            w = {k: (v if k in WINDOW_TABLES else v[keep]) for k, v in w.items()}
            # F353/F356: keep page_ctx (n_page, n_win/n_page) and style shares physically consistent with sparse background
            # so PageGate genuinely sees sparse positive floor plans (e.g. basement stormwater / open-courtyard plans).
            if "page_ctx" in w and w["page_ctx"] is not None:
                pctx = np.asarray(w["page_ctx"], dtype=np.float32).copy()
                n_page_old = float(np.expm1(float(pctx[0]) * 12.0))
                n_win_new = int(keep.sum())
                n_page_new = max(n_page_old * keep_frac, float(n_win_new))
                pctx[0] = np.float32(np.log1p(n_page_new) / 12.0)
                pctx[1] = np.float32(min(1.0, float(n_win_new) / max(n_page_new, 1.0)))
                w["page_ctx"] = pctx
            _refresh_style_shares(w["x"])
    if aug.neg_boxes > 0 and rng.random() < aug.neg_boxes:
        w = inject_neg_boxes(w, rng)
    if getattr(aug, "neg_parking", 0.0) > 0 and rng.random() < aug.neg_parking:
        w = inject_parking_rows(w, rng)
    if getattr(aug, "neg_dims", 0.0) > 0 and rng.random() < aug.neg_dims:
        w = inject_neg_dims_and_frames(w, rng)
    if aug.drop_tokens > 0 and len(w["x"]) > 16:
        keep = rng.random(len(w["x"])) >= rng.uniform(0, aug.drop_tokens)
        w = {k: (v if k in WINDOW_TABLES else v[keep]) for k, v in w.items()}
    if aug.name_drop > 0 and "ltab" in w and rng.random() < aug.name_drop:
        w["ltab"] = np.zeros_like(w["ltab"])
    return w


def _levels(xy: np.ndarray, n_levels: int) -> list[dict]:
    """Sort a window by z-order and build the pooled levels and their orders (numpy, one window)."""

    q = quantize(xy)
    z = zorder(q)
    order = np.argsort(z, kind="stable")
    levels = []
    code = z[order]
    xy_l = xy[order]
    parent = None
    for li in range(n_levels):
        if li > 0:
            shift = 2 * int(np.log2(LEVEL_CELLS[li]))
            c = code >> shift
            new = np.concatenate([[True], c[1:] != c[:-1]])
            parent = np.cumsum(new) - 1  # level li-1 token -> level li index
            m = int(parent[-1]) + 1
            cnt = np.bincount(parent, minlength=m).astype(np.float64)
            xy_l = np.stack([np.bincount(parent, weights=xy_l[:, 0], minlength=m),
                             np.bincount(parent, weights=xy_l[:, 1], minlength=m)], axis=1) / cnt[:, None]
            code = c[new]
            code = code << shift  # keep codes in level-0 units for the next shift
        ql = quantize(xy_l, grid=float(LEVEL_CELLS[li]))
        if li == 0:
            # xy_l is already stably sorted by zorder(quantize(xy, grid=1.0)) == zorder(ql)
            p_list = [np.arange(len(xy_l), dtype=np.int64)] + [np.argsort(codes(ql, o), kind="stable") for o in ORDERS[1:]]
            perms = np.stack(p_list)
        else:
            perms = np.stack([np.argsort(codes(ql, o), kind="stable") for o in ORDERS])
        levels.append({"xy": xy_l, "perm": perms, "parent": parent})
    return levels, order


def collate(windows: list[dict], n_levels: int = len(LEVEL_CELLS), topo_mode: str | None = None):
    """-> dict of torch tensors (see module docstring). Tokens of each window are put in z-order; ``pos``
    gives each token's position in its page (for prediction). When ``topo_mode`` is set, precomputes
    ``topo_feat`` inside the DataLoader CPU worker so GPU forward never stalls on CPU graph topology."""

    import torch

    B = len(windows)
    per = []
    for w in windows:
        levels, order = _levels(w["xy"], n_levels)
        per.append((levels, {k: (v if k in WINDOW_TABLES else v[order]) for k, v in w.items()}))
    N = [max(len(p[0][li]["xy"]) for p in per) for li in range(n_levels)]
    P = windows[0]["pts"].shape[1]
    out = {
        "x": np.zeros((B, N[0], N_FEATURES), np.float32), "pts": np.zeros((B, N[0], P, 2), np.float32),
        "layer": np.zeros((B, N[0]), np.int64), "label": np.zeros((B, N[0]), np.float32),
        "length": np.zeros((B, N[0]), np.float32), "pos": np.full((B, N[0]), -1, np.int64),
        "mode": np.zeros(B, np.int64), "style": np.zeros((B, N[0]), np.int64),
        "ylayer": np.zeros((B, N[0]), np.float32), "lw": np.ones((B, N[0]), np.float32),
        "page_ctx": np.zeros((B, 6), np.float32),
    }
    if any("pair_teacher" in w for w in windows):
        out["pair_teacher"] = np.full((B, N[0]), -1.0, np.float32)
    if any("ocls" in w for w in windows):  # E62: object class and offset to the object's centre (objects.OFFSET_SCALE pt units)
        out["ocls"] = np.zeros((B, N[0]), np.int64)
        out["ooff"] = np.zeros((B, N[0], 2), np.float32)
    if any("oinst" in w for w in windows):  # OpenStroke30: GT object of each token (-1 none / padding)
        out["oinst"] = np.full((B, N[0]), -1, np.int64)
    # links of each window as local token indices (positions -> index after drop / z-order), padded
    loc = []
    for _, w in per:
        if "edges" not in w or not len(w["pos"]) or not len(w["edges"]):
            loc.append((np.zeros((0, 2), np.int64), np.zeros(0, np.int64)))
            continue
        lo, hi = int(w["pos"].min()), int(w["pos"].max())
        idx = np.full(hi - lo + 1, -1, np.int32)
        idx[w["pos"] - lo] = np.arange(len(w["pos"]), dtype=np.int32)
        e = w["edges"]
        e0, e1 = e[:, 0], e[:, 1]
        inside = (e0 >= lo) & (e0 <= hi) & (e1 >= lo) & (e1 <= hi)
        if not inside.all():
            e0, e1 = e0[inside], e1[inside]
            ek = w["ekind"][inside]
        else:
            ek = w["ekind"]
        l0 = idx[e0 - lo]
        l1 = idx[e1 - lo]
        ok = (l0 >= 0) & (l1 >= 0)
        if ok.all():
            loc.append((np.stack([l0, l1], axis=1), ek))
        else:
            loc.append((np.stack([l0[ok], l1[ok]], axis=1), ek[ok]))
    E = max(1, max(len(a) for a, _ in loc))
    out["edges"] = np.zeros((B, E, 2), np.int64)
    out["ekind"] = np.zeros((B, E), np.int64)
    out["emask"] = np.zeros((B, E), bool)
    for b, (a, k) in enumerate(loc):
        out["edges"][b, : len(a)] = a
        out["ekind"][b, : len(a)] = k
        out["emask"][b, : len(a)] = True
    # hashed name tokens of the layers present in each window (computed once; fast-path all-zero no_layers!)
    uniq = []
    layer_inv = []
    for _, w in per:
        ly = w["layer"]
        if len(ly) and int(ly.max()) == 0 and int(ly.min()) == 0:
            uniq.append(np.zeros(1, dtype=np.int64))
            layer_inv.append(None)  # out["layer"] is already zeros
        else:
            u, inv = np.unique(ly, return_inverse=True)
            uniq.append(u)
            layer_inv.append(inv.reshape(-1))
    out["ltok"] = np.zeros((B, max(max((len(u) for u in uniq), default=1), 1), MAX_TOKENS), np.int64)
    for li in range(n_levels):
        out[f"xy{li}"] = np.zeros((B, N[li], 2), np.float32)
        out[f"mask{li}"] = np.zeros((B, N[li]), bool)
        out[f"perm{li}"] = np.empty((B, len(ORDERS), N[li]), np.int64)
        if li > 0:
            out[f"parent{li}"] = np.zeros((B, N[li - 1]), np.int64)
    centres = []
    for b, (levels, w) in enumerate(per):
        n = len(w["x"])
        out["x"][b, :n] = w["x"]
        out["pts"][b, :n] = w["pts"]
        if layer_inv[b] is not None:
            out["layer"][b, :n] = layer_inv[b]
        if "style" in w:
            _, out["style"][b, :n] = np.unique(w["style"], return_inverse=True)
        if "ltab" in w and len(uniq[b]):
            tab = w["ltab"]
            ok = uniq[b] < len(tab)
            out["ltok"][b, : len(uniq[b])][ok] = tab[uniq[b][ok]]
        if "pair_teacher" in w:
            out["pair_teacher"][b, :n] = w["pair_teacher"]
        if "page_ctx" in w:
            out["page_ctx"][b] = w["page_ctx"]
        out["label"][b, :n] = w["label"]
        out["length"][b, :n] = w["length"]
        if "ylayer" in w:
            out["ylayer"][b, :n] = w["ylayer"]
        if "lw" in w:
            out["lw"][b, :n] = w["lw"]
        if "ocls" in out and "ocls" in w:
            out["ocls"][b, :n] = w["ocls"]
            out["ooff"][b, :n] = np.nan_to_num((w["octr"] - w["xy"]) / OFFSET_SCALE)
        if "oinst" in out and "oinst" in w:
            out["oinst"][b, :n] = w["oinst"]
        out["pos"][b, :n] = w["pos"]
        if n and "mode" in w:
            out["mode"][b] = int(w["mode"][0])
        centre = (levels[0]["xy"].min(axis=0) + levels[0]["xy"].max(axis=0)) / 2
        centres.append(centre)
        for li, lv in enumerate(levels):
            m = len(lv["xy"])
            out[f"xy{li}"][b, :m] = lv["xy"] - centre
            out[f"mask{li}"][b, :m] = True
            out[f"perm{li}"][b, :, :m] = lv["perm"]
            if m < N[li]:
                out[f"perm{li}"][b, :, m:] = np.arange(m, N[li], dtype=np.int64)
            if li > 0:
                out[f"parent{li}"][b, :len(lv["parent"])] = lv["parent"]
    if any("ppos" in w for _, w in per):   # OpenStroke34
        out.update(piece_batch([w for _, w in per], out["pos"]))
    if any(w.get("poly68") is not None for _, w in per):   # OpenStroke68-Poly
        out.update(poly68_batch(per, centres, N[0]))
    batch = {k: torch.from_numpy(v) for k, v in out.items()}
    if topo_mode:
        from .models.openstroke2 import compute_graph_topo
        batch["topo_feat"] = compute_graph_topo(batch, topo_mode, active_edges=loc)
    return batch


def page_cohort(mode: str, stem: str) -> str:
    """Cohort of a page for a dataset protocol (F213): its flow and where its labels come from, e.g. ``fire:gt``, ``plumbing:viewer``."""
    return f"{mode}:{'viewer' if str(stem).startswith('vw_') else 'gt'}"


def sampling_prob(sizes: np.ndarray, modes: list[str], plumbing_share: float | None = None, stems: list[str] | None = None,
                  viewer_share: float | None = None, cohort_share: dict | None = None) -> np.ndarray:
    """Page probability ~ sqrt(shapes) (small pages are still seen often). ``plumbing_share``: the PLUMBING pages
    together get exactly this share (195 pages of one project would otherwise take ~3/4 of the windows); the
    relative weights inside each part stay sqrt(shapes). ``cohort_share`` (a dataset protocol, F213): {cohort: share}; the
    cohorts present in ``pages`` share the windows in these proportions (renormalised), a page of an unlisted cohort is an error."""

    w = np.sqrt(np.asarray(sizes, np.float64))
    if cohort_share:
        if stems is None:
            raise ValueError("cohort_share needs the page stems")
        coh = np.array([page_cohort(m, s) for m, s in zip(modes, stems)])
        missing = sorted(set(coh) - set(cohort_share))
        if missing:
            raise ValueError(f"cohorts {missing} have no share in the dataset protocol {cohort_share}")
        present = {g: float(cohort_share[g]) for g in set(coh)}
        total = sum(present.values())
        w = w.copy()
        for g, share in present.items():
            k = coh == g
            w[k] *= (share / total) / w[k].sum()
        return w / w.sum()
    if plumbing_share is not None:
        pl = np.array([m == "plumbing" for m in modes])
        if pl.any() and (~pl).any():
            w = w.copy()
            w[pl] *= plumbing_share / w[pl].sum()
            w[~pl] *= (1 - plumbing_share) / w[~pl].sum()
    if viewer_share is not None and stems is not None:  # OpenStroke28: Viewer pages (vw_*) together get this share, GT pages the rest
        vw = np.array([str(s).startswith("vw_") for s in stems])
        if vw.any() and (~vw).any():
            w = w / w.sum()
            w[vw] *= viewer_share / w[vw].sum()
            w[~vw] *= (1 - viewer_share) / w[~vw].sum()
    return w / w.sum()


class WindowDataset:
    """Random training windows; item ``i`` is reproducible from (seed, epoch, i)."""

    def __init__(self, pages: list[Page], n_items: int, window_size: int, aug: Augment | None, seed: int = 0,
                 plumbing_share: float | None = None, raw: bool = False, viewer_share: float | None = None,
                 pdf_by_stem: dict[str, str] | None = None, cohort_share: dict | None = None):
        """``raw``: items are (window, augmentation seed); augmentation and batching happen on the GPU
        (``gpu_batch.build_batch``), the worker only cuts the window."""
        self.pages, self.n, self.window, self.aug, self.seed, self.raw = pages, n_items, window_size, aug, seed, raw
        try:
            import torch

            self._epoch_shared = torch.zeros(1, dtype=torch.int64).share_memory_()
        except Exception:
            self._epoch_shared = None
        self._epoch_val = 0
        sizes = np.array([len(p) for p in pages], np.float64)
        self.prob = sampling_prob(sizes, [p.mode for p in pages], plumbing_share, [p.stem for p in pages], viewer_share, cohort_share)
        self._has_pos = np.array([bool((p.label > 0).any()) for p in pages], dtype=bool)
        self._pos_idx = np.flatnonzero(self._has_pos)
        if pdf_by_stem is not None:
            has_pos = self._has_pos
            if has_pos.any() and (~has_pos).any():
                # Balance PDFs/projects equally WITHIN positive pages and WITHIN negative pages while preserving the
                # natural positive-vs-negative page mass so adding diverse negative projects never starves positive pipes.
                out_p = np.zeros_like(self.prob)
                for grp_mask in (has_pos, ~has_pos):
                    grp_mass = float(self.prob[grp_mask].sum())
                    g_idx = np.flatnonzero(grp_mask)
                    _, inv = np.unique([pdf_by_stem[pages[j].stem] for j in g_idx], return_inverse=True)
                    pm = np.bincount(inv, weights=self.prob[g_idx])
                    out_p[g_idx] = (self.prob[g_idx] / (pm[inv] * len(pm))) * grp_mass
                self.prob = out_p / out_p.sum()
            else:
                _, index = np.unique([pdf_by_stem[p.stem] for p in pages], return_inverse=True)
                pdf_mass = np.bincount(index, weights=self.prob)
                self.prob = self.prob / (pdf_mass[index] * len(pdf_mass))

    @property
    def epoch(self) -> int:
        return int(self._epoch_shared.item()) if self._epoch_shared is not None else self._epoch_val

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch_val = int(value)
        if self._epoch_shared is not None:
            self._epoch_shared.fill_(int(value))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng((self.seed, self.epoch, i))
        pi = int(rng.choice(len(self.pages), p=self.prob))
        p = self.pages[pi]
        start = int(rng.integers(0, max(len(p) - self.window, 0) + 1))
        w = window(p, start, self.window)
        # F271: Never paste positive pipes onto a pure-negative host page (riser schematics / legends / non-target
        # disciplines must stay 100% negative so global page virtual tokens learn clean whole-page rejection), and
        # draw donors strictly from other positive pages so paste steps are never wasted on empty negative donors.
        if (
            self.aug is not None
            and self.aug.paste > 0
            and self._has_pos[pi]
            and len(self._pos_idx) > 1
            and rng.random() < self.aug.paste
        ):   # OpenStroke32 + F271 negative-page purity
            donors = self._pos_idx[self._pos_idx != pi]
            dp = self.prob[donors]
            qi = int(rng.choice(donors, p=dp / dp.sum()))
            q = self.pages[qi]
            donor = window(q, int(rng.integers(0, max(len(q) - self.window, 0) + 1)), self.window)
            mode = self.aug.paste_mode if self.aug.paste_mode != "both" else ("region" if rng.random() < 0.5 else "fg")
            w = (fg_swap if mode == "fg" else region_swap)(w, donor, rng, cap=self.window)
        if self.raw:
            return w, int(rng.integers(0, 2**63 - 1))
        return augment(w, self.aug, rng) if self.aug is not None else w


def raw_items(items):
    """DataLoader collate for ``WindowDataset(raw=True)``: keep the windows as they are."""
    return items


def eval_windows(page: Page, window_size: int) -> list[int]:
    """Window starts covering the page with stride window/2 (overlaps are averaged)."""

    stride = max(window_size // 2, 1)
    starts = list(range(0, max(len(page) - window_size, 0) + 1, stride))
    if starts[-1] + window_size < len(page):
        starts.append(len(page) - window_size)
    return starts


def dihedral(w: dict, k: int) -> dict:
    """Test-time augmentation: one of the 8 flips / quarter turns, applied consistently to xy, pts, features."""

    w = {key: v.copy() for key, v in w.items()}
    aug = Augment(fliplr=1.0 if k >= 4 else 0.0, rot90=False, scale=0, color=0, gray=0, drop_tokens=0)
    rng = np.random.default_rng(0)
    w = augment(w, aug, rng)
    _rot90_arrays(k % 4, w["xy"], w["pts"], w["x"], oc=w.get("octr"), pp=w.get("ppts"))
    return w


def describe(pages: list[Page]) -> str:
    n = sum(len(p) for p in pages)
    t = sum(int((p.label > 0).sum()) for p in pages)
    return f"{len(pages)} pages, {n / 1e6:.2f}M shapes ({t / max(n, 1):.1%} true)"


def manifest_modes(data: Path) -> dict[str, str]:
    m = json.loads((Path(data) / "manifest.json").read_text(encoding="utf-8"))
    return {r["stem"]: r["mode"] for r in m["records"]}
