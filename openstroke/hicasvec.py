"""HicasVec v1 (``HVC1``) columnar reader and zero-dict E0 array builder for OpenStroke.

Supports both the standalone ``hicas_vec`` package (when installed, e.g. in ``AI_Takeoff`` or
``ai-torch-service``) and a self-contained spec-compliant NumPy fallback so ``openstroke`` keeps
its lightweight dependency list on Colab / GitHub without requiring private packages.

Key path for fast inference and dataset building:
    ``.hvc1.zst`` / ``.hvc1.gz`` / ``HicasVecPage`` -> ``hvc_to_e0_arrays()``
bypasses materializing hundreds of thousands of Python shape ``dict`` objects completely while
matching ``canonicalize_shapes`` + ``page_segments`` + ``shape_attributes`` bit-for-bit.
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .geometry import (
    BEZIER_STEPS,
    COMPOUND_SPLIT_TOL,
    STIPPLE_COMPOUND_MIN_ITEMS,
    STIPPLE_P90_CHORD_MAX,
    WHITE_COMPOUND_MIN_ITEMS,
    WHITE_RGB_MIN,
    PageSegments,
    _BEZIER_W,
    canonicalize_shapes,
    page_segments,
)

try:
    import hicas_vec as _hicas_vec
except ImportError:
    _hicas_vec = None

try:
    import zstandard as _zstd
except ImportError:
    _zstd = None

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

FORMAT_VERSION = 1
MAGIC = b"HVC1"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"

FLAG_OP_COUNTS_U32 = 0x01
FLAG_HAS_CATEGORIES = 0x02
FLAG_HAS_F64_PATCHES = 0x04
FLAG_HAS_RECT_OVERRIDES = 0x08
FLAG_HAS_EXTRA_SHAPES = 0x10
FLAG_STYLE_IDS_U32 = 0x20
FLAG_HAS_SEQNO_OVERRIDES = 0x40

OP_LINE = 1        # ["l", p0, p1] -> 2 pts
OP_LINE_CONT = 2   # ["l", cursor, p1] -> 1 pt
OP_CURVE = 3       # ["c", p0, p1, p2, p3] -> 4 pts
OP_CURVE_CONT = 4  # ["c", cursor, p1, p2, p3] -> 3 pts
OP_RECT = 5        # ["re", [x0, y0, x1, y1], orient] -> 2 pts + 1 int8

INT32_NONE = -2147483648  # -0x80000000
_MISSING = object()

HVC_SUFFIXES = (".hvc1.zst", ".hvc1.gz", ".hvc.zst", ".hvc.gz", ".hvc1", ".hvc")

_DEFAULT_DROP_SHAPE_KEYS = frozenset({"path", "items_bl", "bbox_bl"})
_COLUMN_SHAPE_KEYS = frozenset({"items", "rect", "seqno", "category"})
_KNOWN_STYLE_KEYS = (
    "layer", "layer_1", "type", "color", "fill", "width", "closePath", "even_odd",
    "dashes", "lineCap", "lineJoin", "stroke_opacity", "fill_opacity",
    "converted_from_fill", "filled_source_layer_1",
)
_KNOWN_ALL_KEYS = _COLUMN_SHAPE_KEYS | _DEFAULT_DROP_SHAPE_KEYS | frozenset(_KNOWN_STYLE_KEYS)
_TOP_KNOWN_KEYS = frozenset({"shapes", "svg", "bbox_all", "document_metadata", "rooms", "styles"})

_TYPE_CODES = {"s": 0, "f": 1, "fs": 2}
_OP_IDX = {"l": 0, "c": 1, "re": 2, "qu": 3}
_DASH_NONE = frozenset(("[] 0", "None", ""))

# Lookup tables indexed by HVC1 op code (1..5)
_PT_CONSUME = np.array([0, 2, 1, 4, 3, 2], dtype=np.int64)
_SEG_PER_OP = np.array([0, 1, 1, BEZIER_STEPS, BEZIER_STEPS, 4], dtype=np.int64)
_OP_COL = np.array([-1, 0, 0, 1, 1, 2], dtype=np.int32)


def _pad4(length: int) -> bytes:
    rem = length & 3
    return b"\x00" * (4 - rem) if rem else b""


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


def _json_loads(raw: bytes | memoryview) -> Any:
    if _orjson is not None:
        return _orjson.loads(bytes(raw) if isinstance(raw, memoryview) else raw)
    return json.loads(bytes(raw).decode("utf-8"))


def _json_dumps(obj: Any, *, sort_keys: bool = False) -> bytes:
    if _orjson is not None:
        opt = _orjson.OPT_SORT_KEYS if sort_keys else 0
        return _orjson.dumps(obj, option=opt)
    return json.dumps(obj, ensure_ascii=False, sort_keys=sort_keys, separators=(",", ":")).encode("utf-8")


def _delta_zigzag_shuffle_i32(arr: np.ndarray) -> bytes:
    n = len(arr)
    if n == 0:
        return b""
    a = np.asarray(arr, dtype=np.int32)
    au = a.view(np.uint32)
    du = np.empty(n, dtype=np.uint32)
    du[0] = au[0]
    if n > 1:
        du[1:] = au[1:] - au[:-1]
    di = du.view(np.int32)
    zz = ((di << np.int32(1)) ^ (di >> np.int32(31))).view(np.uint32)
    return np.ascontiguousarray(zz.view(np.uint8).reshape(n, 4).T).tobytes()


def _unshuffle_zigzag_prefix_i32(buf: memoryview, offset: int, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.int32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=count * 4, offset=offset)
    zz = np.ascontiguousarray(raw.reshape(4, count).T).view(np.uint32).reshape(count)
    di = ((zz >> np.uint32(1)) ^ (-(zz & np.uint32(1)).astype(np.int32)).view(np.uint32)).view(np.int32)
    return np.cumsum(di.view(np.uint32), dtype=np.uint32).view(np.int32)


def _shuffle_f32(arr: np.ndarray) -> bytes:
    n = len(arr)
    if n == 0:
        return b""
    return np.ascontiguousarray(arr.view(np.uint8).reshape(n, 4).T).tobytes()


def _unshuffle_f32(buf: memoryview, offset: int, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.float32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=count * 4, offset=offset)
    return np.ascontiguousarray(raw.reshape(4, count).T).view(np.float32).reshape(count)


def is_hicasvec_file(path: str | Path) -> bool:
    """Return True if ``path`` carries a HicasVec binary extension (excluding ``.svg.gz`` sidecars)."""
    name = Path(path).name.lower()
    if name.endswith(".svg.gz") or ".view." in name:
        return False
    return any(name.endswith(ext) for ext in HVC_SUFFIXES)


def strip_payload_suffix(name: str) -> str:
    """Remove any supported vector payload extension (``.hvc1.zst``, ``.json.gz``, ``.json``, ...)."""
    low = name.lower()
    for ext in (*HVC_SUFFIXES, ".json.gz", ".json.zst", ".json"):
        if low.endswith(ext):
            return name[: -len(ext)]
    return name


def is_hicasvec_page(obj: Any) -> bool:
    """Duck-type check accepting both ``hicas_vec.HicasVecPage`` and internal ``HVCPage``."""
    return (
        not isinstance(obj, (dict, list, tuple, str, bytes, bytearray, memoryview, Path))
        and hasattr(obj, "header")
        and hasattr(obj, "styles")
        and hasattr(obj, "op_counts")
        and hasattr(obj, "style_ids")
        and hasattr(obj, "ops")
        and hasattr(obj, "x_f32")
        and hasattr(obj, "y_f32")
        and hasattr(obj, "coords_f64")
    )


def decompress_outer(raw: bytes | bytearray | memoryview) -> bytes:
    """Decompress outer zstd or gzip framing if present; return raw inner bytes."""
    mv = memoryview(raw)
    if len(mv) >= 4 and bytes(mv[:4]) == ZSTD_MAGIC:
        if _hicas_vec is not None:
            return _hicas_vec.decompress_outer(mv)
        if _zstd is None:
            raise RuntimeError("zstandard package is required to read .zst payloads (pip install zstandard)")
        return _zstd.ZstdDecompressor().decompress(bytes(mv))
    if len(mv) >= 2 and bytes(mv[:2]) == GZIP_MAGIC:
        return gzip.decompress(mv)
    return bytes(mv)


@dataclass(slots=True)
class HVCPage:
    """Self-contained columnar representation of an HVC1 page (matches ``hicas_vec.HicasVecPage``)."""

    header: dict[str, Any]
    flags: int
    n_shapes: int
    n_ops: int
    n_pts: int
    n_rects: int
    styles: list[dict[str, Any]]
    op_counts: np.ndarray
    style_ids: np.ndarray
    seqnos: np.ndarray
    categories: np.ndarray | None
    ops: np.ndarray
    rect_orients: np.ndarray
    x_f32: np.ndarray
    y_f32: np.ndarray
    rect_override_indices: np.ndarray | None
    rect_override_values: np.ndarray | None
    f64_patch_slots: np.ndarray | None
    f64_patch_values: np.ndarray | None

    def coords_f64(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.x_f32.astype(np.float64)
        y = self.y_f32.astype(np.float64)
        if self.f64_patch_slots is not None and len(self.f64_patch_slots):
            slots = self.f64_patch_slots
            vals = self.f64_patch_values
            assert vals is not None
            even = (slots & 1) == 0
            if np.any(even):
                x[slots[even] >> 1] = vals[even]
            odd = ~even
            if np.any(odd):
                y[slots[odd] >> 1] = vals[odd]
        return x, y

    def to_legacy_dict(self, *, exact_f64: bool = True) -> dict[str, Any]:
        """Materialize the legacy ``{"shapes": [...], ...}`` dict (fallback when ``hicas_vec`` is absent)."""
        hdr = self.header
        out: dict[str, Any] = {}
        top_extras = hdr.get("top_extras")
        if isinstance(top_extras, dict):
            out.update(top_extras)
        for key in ("svg", "bbox_all", "document_metadata", "rooms"):
            if hdr.get(key) is not None:
                out[key] = hdr[key]

        ns = self.n_shapes
        if ns == 0:
            out["shapes"] = []
            return out

        x_arr, y_arr = self.coords_f64() if exact_f64 else (self.x_f32.astype(np.float64), self.y_f32.astype(np.float64))
        x_list = x_arr.tolist()
        y_list = y_arr.tolist()
        ops_bytes = self.ops.tobytes()
        ro_list = self.rect_orients.tolist()
        op_counts_list = self.op_counts.tolist()
        style_ids_list = self.style_ids.tolist()
        seqnos_list = self.seqnos.tolist()
        cats_list = self.categories.tolist() if self.categories is not None else None
        styles = self.styles

        extra_map = {int(idx): raw_items for idx, raw_items in (hdr.get("extra_shapes") or ())}
        seqno_override_map = {int(idx): raw_sq for idx, raw_sq in (hdr.get("seqno_overrides") or ())}
        rect_override_map: dict[int, list[float] | None] = {}
        if self.rect_override_indices is not None and len(self.rect_override_indices):
            for idx, rv in zip(self.rect_override_indices.tolist(), self.rect_override_values.tolist()):  # type: ignore[union-attr]
                rect_override_map[idx] = None if math.isnan(rv[0]) else rv

        shapes: list[dict[str, Any]] = [None] * ns  # type: ignore[list-item]
        oi = pi = ri = 0
        for s_idx in range(ns):
            sh = dict(styles[style_ids_list[s_idx]])
            if s_idx in seqno_override_map:
                sh["seqno"] = seqno_override_map[s_idx]
            else:
                sq = seqnos_list[s_idx]
                if sq != INT32_NONE:
                    sh["seqno"] = sq
            if cats_list is not None:
                cat = cats_list[s_idx]
                if cat != INT32_NONE:
                    sh["category"] = cat

            cnt = op_counts_list[s_idx]
            if s_idx in extra_map:
                sh["items"] = extra_map[s_idx]
                if s_idx in rect_override_map and rect_override_map[s_idx] is not None:
                    sh["rect"] = rect_override_map[s_idx]
                shapes[s_idx] = sh
                continue

            items: list[Any] = []
            items_append = items.append
            cx = cy = 0.0
            mnx = mny = 1e308
            mxx = mxy = -1e308
            has_pts = False
            for _ in range(cnt):
                op = ops_bytes[oi]
                oi += 1
                if op == OP_LINE:
                    x0, y0 = x_list[pi], y_list[pi]
                    x1, y1 = x_list[pi + 1], y_list[pi + 1]
                    pi += 2
                    items_append(["l", [x0, y0], [x1, y1]])
                    cx, cy = x1, y1
                    has_pts = True
                    mnx = min(mnx, x0, x1); mxx = max(mxx, x0, x1)
                    mny = min(mny, y0, y1); mxy = max(mxy, y0, y1)
                elif op == OP_LINE_CONT:
                    x1, y1 = x_list[pi], y_list[pi]
                    pi += 1
                    items_append(["l", [cx, cy], [x1, y1]])
                    cx, cy = x1, y1
                    has_pts = True
                    mnx = min(mnx, x1); mxx = max(mxx, x1)
                    mny = min(mny, y1); mxy = max(mxy, y1)
                elif op == OP_CURVE:
                    x0, y0 = x_list[pi], y_list[pi]
                    x1, y1 = x_list[pi + 1], y_list[pi + 1]
                    x2, y2 = x_list[pi + 2], y_list[pi + 2]
                    x3, y3 = x_list[pi + 3], y_list[pi + 3]
                    pi += 4
                    items_append(["c", [x0, y0], [x1, y1], [x2, y2], [x3, y3]])
                    cx, cy = x3, y3
                    has_pts = True
                    mnx = min(mnx, x0, x1, x2, x3); mxx = max(mxx, x0, x1, x2, x3)
                    mny = min(mny, y0, y1, y2, y3); mxy = max(mxy, y0, y1, y2, y3)
                elif op == OP_CURVE_CONT:
                    x1, y1 = x_list[pi], y_list[pi]
                    x2, y2 = x_list[pi + 1], y_list[pi + 1]
                    x3, y3 = x_list[pi + 2], y_list[pi + 2]
                    pi += 3
                    items_append(["c", [cx, cy], [x1, y1], [x2, y2], [x3, y3]])
                    cx, cy = x3, y3
                    has_pts = True
                    mnx = min(mnx, x1, x2, x3); mxx = max(mxx, x1, x2, x3)
                    mny = min(mny, y1, y2, y3); mxy = max(mxy, y1, y2, y3)
                elif op == OP_RECT:
                    x0, y0 = x_list[pi], y_list[pi]
                    x1, y1 = x_list[pi + 1], y_list[pi + 1]
                    pi += 2
                    orient = ro_list[ri]
                    ri += 1
                    items_append(["re", [x0, y0, x1, y1], orient])
                    cx, cy = x1, y1
                    has_pts = True
                    mnx = min(mnx, x0, x1); mxx = max(mxx, x0, x1)
                    mny = min(mny, y0, y1); mxy = max(mxy, y0, y1)
                else:
                    raise ValueError(f"Unknown HVC1 op code {op}")
            sh["items"] = items
            if s_idx in rect_override_map:
                rv = rect_override_map[s_idx]
                if rv is not None:
                    sh["rect"] = rv
            elif has_pts:
                sh["rect"] = [mnx, mny, mxx, mxy]
            shapes[s_idx] = sh

        out["shapes"] = shapes
        return out


def _decode_raw_fallback(raw: bytes | memoryview) -> HVCPage:
    mv = memoryview(raw)
    if len(mv) < 16:
        raise ValueError("HVC1 payload truncated (< 16 bytes)")
    magic, flags, hlen, index_bytes = struct.unpack_from("<4sIII", mv, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid HVC1 magic: {magic!r}")
    hdr = _json_loads(mv[16 : 16 + hlen])
    off = _align4(16 + hlen)
    sec1_end = off + index_bytes

    ns = int(hdr["n_shapes"])
    if flags & FLAG_OP_COUNTS_U32:
        op_counts = np.frombuffer(mv, dtype="<u4", count=ns, offset=off).copy()
        off = _align4(off + ns * 4)
    else:
        op_counts = np.frombuffer(mv, dtype="<u2", count=ns, offset=off).copy()
        off = _align4(off + ns * 2)

    if flags & FLAG_STYLE_IDS_U32:
        style_ids = np.frombuffer(mv, dtype="<u4", count=ns, offset=off).copy()
        off = _align4(off + ns * 4)
    else:
        style_ids = np.frombuffer(mv, dtype="<u2", count=ns, offset=off).copy()
        off = _align4(off + ns * 2)

    seqnos = _unshuffle_zigzag_prefix_i32(mv, off, ns)
    off += ns * 4

    categories: np.ndarray | None = None
    if flags & FLAG_HAS_CATEGORIES:
        categories = _unshuffle_zigzag_prefix_i32(mv, off, ns)
        off += ns * 4

    if off != sec1_end:
        raise ValueError(f"HVC1 Section 1 length mismatch: parsed {off} vs expected {sec1_end}")

    n_ops = int(hdr["n_ops"])
    n_pts = int(hdr["n_pts"])
    n_rects = int(hdr["n_rects"])

    ops = np.frombuffer(mv, dtype=np.uint8, count=n_ops, offset=off).copy()
    off = _align4(off + n_ops)

    rect_orients = np.frombuffer(mv, dtype=np.int8, count=n_rects, offset=off).copy()
    off = _align4(off + n_rects)

    x_f32 = _unshuffle_f32(mv, off, n_pts)
    off += n_pts * 4

    y_f32 = _unshuffle_f32(mv, off, n_pts)
    off += n_pts * 4

    rect_ov_idx: np.ndarray | None = None
    rect_ov_val: np.ndarray | None = None
    if flags & FLAG_HAS_RECT_OVERRIDES:
        n_rov = int(hdr.get("n_rect_overrides") or 0)
        rect_ov_idx = np.frombuffer(mv, dtype="<u4", count=n_rov, offset=off).copy()
        off += n_rov * 4
        rect_ov_val = np.frombuffer(mv, dtype="<f8", count=n_rov * 4, offset=off).copy().reshape(n_rov, 4)
        off += n_rov * 32

    f64_slots: np.ndarray | None = None
    f64_vals: np.ndarray | None = None
    if flags & FLAG_HAS_F64_PATCHES:
        n_fp = int(hdr.get("n_f64_patches") or 0)
        f64_slots = np.frombuffer(mv, dtype="<u4", count=n_fp, offset=off).copy()
        off += n_fp * 4
        f64_vals = np.frombuffer(mv, dtype="<f8", count=n_fp, offset=off).copy()
        off += n_fp * 8

    return HVCPage(
        header=hdr,
        flags=flags,
        n_shapes=ns,
        n_ops=n_ops,
        n_pts=n_pts,
        n_rects=n_rects,
        styles=hdr.get("styles") or [],
        op_counts=op_counts,
        style_ids=style_ids,
        seqnos=seqnos,
        categories=categories,
        ops=ops,
        rect_orients=rect_orients,
        x_f32=x_f32,
        y_f32=y_f32,
        rect_override_indices=rect_ov_idx,
        rect_override_values=rect_ov_val,
        f64_patch_slots=f64_slots,
        f64_patch_values=f64_vals,
    )


def decode_columnar(raw_or_path: bytes | bytearray | memoryview | str | Path):
    """Decode an HVC1 payload (file path or raw/zstd/gzip bytes) into a columnar ``HicasVecPage`` / ``HVCPage``."""
    raw = Path(raw_or_path).read_bytes() if isinstance(raw_or_path, (str, Path)) else raw_or_path
    if _hicas_vec is not None:
        return _hicas_vec.decode_columnar(raw)
    inner = decompress_outer(raw)
    return _decode_raw_fallback(inner)


def decode_bytes(raw: bytes | bytearray | memoryview, *, prefer_columnar: bool = True) -> Any:
    """Universal single-pass decoder for HVC1 (zstd/gzip/raw) AND JSON (zstd/gzip/raw) bytes.

    When ``prefer_columnar=True``, HVC1 payloads stay as columnar ``HicasVecPage`` / ``HVCPage``
    without creating Python shape dicts; JSON payloads decode to ``dict``.
    """
    inner = decompress_outer(raw)
    if len(inner) >= 4 and inner[:4] == MAGIC:
        page = _hicas_vec.decode_columnar(inner) if _hicas_vec is not None else _decode_raw_fallback(inner)
        return page if prefer_columnar else page.to_legacy_dict(exact_f64=True)
    return _json_loads(inner)


def _hashable(val: Any) -> Any:
    if val is _MISSING or val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return tuple(_hashable(x) for x in val)
    if isinstance(val, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in val.items()))
    return repr(val)


def encode_hvc(
    page_data: Mapping[str, Any],
    *,
    compression: str = "zstd",
    level: int | None = 3,
    include_svg: bool = False,
    include_f64_patches: bool = True,
) -> bytes:
    """Encode a page dict into HVC1 bytes (uses ``hicas_vec.encode_page`` if installed, else spec fallback).

    Pass ``compression="auto"`` to pick ``zstd`` when ``zstandard`` is installed and ``gzip`` otherwise.
    """
    comp = (compression or "none").lower()
    if comp == "auto":
        comp = "zstd" if _zstd is not None else "gzip"
    if _hicas_vec is not None:
        return _hicas_vec.encode_page(
            page_data,
            compression=comp,
            level=level,
            include_svg=include_svg,
            include_f64_patches=include_f64_patches,
        )

    shapes = page_data.get("shapes") or ()
    n_shapes = len(shapes)
    input_styles = page_data.get("styles")
    has_input_styles = isinstance(input_styles, list) and len(input_styles) > 0

    style_map: dict[Any, int] = {}
    styles: list[dict[str, Any]] = []
    op_counts = np.zeros(n_shapes, dtype=np.uint32)
    style_ids = np.zeros(n_shapes, dtype=np.uint32)
    seqnos = np.full(n_shapes, INT32_NONE, dtype=np.int32)
    categories = np.full(n_shapes, INT32_NONE, dtype=np.int32)
    has_any_category = False

    ops_buf = bytearray()
    rect_orients = bytearray()
    xs: list[float] = []
    ys: list[float] = []
    extra_shapes: list[list[Any]] = []
    seqno_overrides: list[list[Any]] = []
    rect_override_indices: list[int] = []
    rect_override_values: list[tuple[float, float, float, float]] = []

    if has_input_styles:
        for st in input_styles:
            cleaned = {k: v for k, v in st.items() if k not in _DEFAULT_DROP_SHAPE_KEYS and k not in _COLUMN_SHAPE_KEYS}
            styles.append(cleaned)
        for sid, st in enumerate(styles):
            sk = tuple(_hashable(st.get(k, _MISSING)) for k in _KNOWN_STYLE_KEYS)
            if set(st.keys()) <= _KNOWN_ALL_KEYS:
                style_map.setdefault(sk, sid)
            else:
                style_map.setdefault(("__json__", _json_dumps(st, sort_keys=True)), sid)

    for s_idx, sh in enumerate(shapes):
        sq = sh.get("seqno", _MISSING)
        if sq is not _MISSING and sq is not None:
            if type(sq) is int and -2147483647 <= sq <= 2147483647:
                seqnos[s_idx] = sq
            else:
                seqno_overrides.append([s_idx, sq])

        cat = sh.get("category", _MISSING)
        if cat is not _MISSING and cat is not None and type(cat) is int and -2147483647 <= cat <= 2147483647:
            categories[s_idx] = cat
            has_any_category = True

        if has_input_styles and "s" in sh and len(sh) <= 3:
            style_ids[s_idx] = int(sh["s"])
        else:
            has_unknown = any(k not in _KNOWN_ALL_KEYS for k in sh)
            if not has_unknown:
                skey = tuple(_hashable(sh.get(k, _MISSING)) for k in _KNOWN_STYLE_KEYS)
                sid = style_map.get(skey)
                if sid is None:
                    st_dict = {k: sh[k] for k in _KNOWN_STYLE_KEYS if k in sh and k not in _DEFAULT_DROP_SHAPE_KEYS}
                    sid = len(styles)
                    style_map[skey] = sid
                    styles.append(st_dict)
                style_ids[s_idx] = sid
            else:
                st_dict = {k: v for k, v in sh.items() if k not in _COLUMN_SHAPE_KEYS and k not in _DEFAULT_DROP_SHAPE_KEYS}
                skey_b = ("__json__", _json_dumps(st_dict, sort_keys=True))
                sid = style_map.get(skey_b)
                if sid is None:
                    sid = len(styles)
                    style_map[skey_b] = sid
                    styles.append(st_dict)
                style_ids[s_idx] = sid

        items = sh.get("items")
        orig_rect = sh.get("rect", _MISSING)
        if not items:
            if orig_rect is not _MISSING and orig_rect is not None and len(orig_rect) == 4:
                rect_override_indices.append(s_idx)
                rect_override_values.append(tuple(float(v) for v in orig_rect))  # type: ignore[arg-type]
            continue

        start_ops, start_pts, start_ro = len(ops_buf), len(xs), len(rect_orients)
        ok = True
        cx = cy = None
        mnx = mny = 1e308
        mxx = mxy = -1e308
        for it in items:
            op = it[0]
            if op == "l" and len(it) == 3:
                ax, ay = float(it[1][0]), float(it[1][1])
                bx, by = float(it[2][0]), float(it[2][1])
                if cx is not None and ax == cx and ay == cy:
                    ops_buf.append(OP_LINE_CONT)
                else:
                    ops_buf.append(OP_LINE)
                    xs.append(ax); ys.append(ay)
                    mnx = min(mnx, ax); mxx = max(mxx, ax)
                    mny = min(mny, ay); mxy = max(mxy, ay)
                xs.append(bx); ys.append(by)
                mnx = min(mnx, bx); mxx = max(mxx, bx)
                mny = min(mny, by); mxy = max(mxy, by)
                cx, cy = bx, by
            elif op == "c" and len(it) == 5:
                x0, y0 = float(it[1][0]), float(it[1][1])
                x1, y1 = float(it[2][0]), float(it[2][1])
                x2, y2 = float(it[3][0]), float(it[3][1])
                x3, y3 = float(it[4][0]), float(it[4][1])
                if cx is not None and x0 == cx and y0 == cy:
                    ops_buf.append(OP_CURVE_CONT)
                else:
                    ops_buf.append(OP_CURVE)
                    xs.append(x0); ys.append(y0)
                    mnx = min(mnx, x0); mxx = max(mxx, x0)
                    mny = min(mny, y0); mxy = max(mxy, y0)
                xs.extend((x1, x2, x3)); ys.extend((y1, y2, y3))
                mnx = min(mnx, x1, x2, x3); mxx = max(mxx, x1, x2, x3)
                mny = min(mny, y1, y2, y3); mxy = max(mxy, y1, y2, y3)
                cx, cy = x3, y3
            elif op == "re" and len(it) == 3 and len(it[1]) == 4 and type(it[2]) is int and -128 <= it[2] <= 127:
                x0, y0, x1, y1 = float(it[1][0]), float(it[1][1]), float(it[1][2]), float(it[1][3])
                ops_buf.append(OP_RECT)
                xs.extend((x0, x1)); ys.extend((y0, y1))
                rect_orients.append(it[2] & 0xFF)
                mnx = min(mnx, x0, x1); mxx = max(mxx, x0, x1)
                mny = min(mny, y0, y1); mxy = max(mxy, y0, y1)
                cx, cy = x1, y1
            else:
                ok = False
                break

        if ok:
            op_counts[s_idx] = len(ops_buf) - start_ops
            if orig_rect is _MISSING or orig_rect is None:
                rect_override_indices.append(s_idx)
                rect_override_values.append((math.nan, math.nan, math.nan, math.nan))
            else:
                rv = (float(orig_rect[0]), float(orig_rect[1]), float(orig_rect[2]), float(orig_rect[3]))
                if rv != (mnx, mny, mxx, mxy):
                    rect_override_indices.append(s_idx)
                    rect_override_values.append(rv)
        else:
            del ops_buf[start_ops:], xs[start_pts:], ys[start_pts:], rect_orients[start_ro:]
            extra_shapes.append([s_idx, items])
            if orig_rect is not _MISSING and orig_rect is not None and len(orig_rect) == 4:
                rect_override_indices.append(s_idx)
                rect_override_values.append(tuple(float(v) for v in orig_rect))  # type: ignore[arg-type]

    n_pts = len(xs)
    x64 = np.asarray(xs, dtype=np.float64)
    y64 = np.asarray(ys, dtype=np.float64)
    x32 = x64.astype(np.float32)
    y32 = y64.astype(np.float32)
    f64_slots = np.empty(0, dtype=np.uint32)
    f64_vals = np.empty(0, dtype=np.float64)
    if include_f64_patches and n_pts:
        mx = np.flatnonzero(x32.astype(np.float64) != x64)
        my = np.flatnonzero(y32.astype(np.float64) != y64)
        if len(mx) or len(my):
            f64_slots = np.concatenate((mx.astype(np.uint32) << np.uint32(1), (my.astype(np.uint32) << np.uint32(1)) | np.uint32(1)))
            f64_vals = np.concatenate((x64[mx], y64[my]))

    flags = 0
    if n_shapes and int(op_counts.max()) > 65535:
        flags |= FLAG_OP_COUNTS_U32
        op_counts_b = op_counts.astype("<u4", copy=False).tobytes()
    else:
        op_counts_b = op_counts.astype("<u2", copy=False).tobytes()
    if len(styles) > 65535:
        flags |= FLAG_STYLE_IDS_U32
        style_ids_b = style_ids.astype("<u4", copy=False).tobytes()
    else:
        style_ids_b = style_ids.astype("<u2", copy=False).tobytes()
    if has_any_category:
        flags |= FLAG_HAS_CATEGORIES
    if len(f64_slots):
        flags |= FLAG_HAS_F64_PATCHES
    if rect_override_indices:
        flags |= FLAG_HAS_RECT_OVERRIDES
    if extra_shapes:
        flags |= FLAG_HAS_EXTRA_SHAPES
    if seqno_overrides:
        flags |= FLAG_HAS_SEQNO_OVERRIDES

    sec1_parts = [op_counts_b, _pad4(len(op_counts_b)), style_ids_b, _pad4(len(style_ids_b)), _delta_zigzag_shuffle_i32(seqnos)]
    if has_any_category:
        sec1_parts.append(_delta_zigzag_shuffle_i32(categories))
    sec1 = b"".join(sec1_parts)

    ops_raw = bytes(ops_buf)
    ro_raw = bytes(rect_orients)
    sec2 = b"".join([ops_raw, _pad4(len(ops_raw)), ro_raw, _pad4(len(ro_raw)), _shuffle_f32(x32), _shuffle_f32(y32)])

    sec3_parts: list[bytes] = []
    if rect_override_indices:
        sec3_parts.append(np.asarray(rect_override_indices, dtype="<u4").tobytes())
        sec3_parts.append(np.asarray(rect_override_values, dtype="<f8").tobytes())
    if len(f64_slots):
        sec3_parts.append(f64_slots.astype("<u4", copy=False).tobytes())
        sec3_parts.append(f64_vals.astype("<f8", copy=False).tobytes())
    sec3 = b"".join(sec3_parts)

    top_extras = {k: v for k, v in page_data.items() if k not in _TOP_KNOWN_KEYS}
    header: dict[str, Any] = {
        "v": FORMAT_VERSION, "n_shapes": n_shapes, "n_ops": len(ops_raw), "n_pts": n_pts,
        "n_rects": len(ro_raw), "n_f64_patches": int(len(f64_slots)),
        "n_rect_overrides": len(rect_override_indices), "styles": styles,
    }
    for key in ("bbox_all", "document_metadata", "rooms"):
        if page_data.get(key) is not None:
            header[key] = page_data[key]
    if include_svg and "svg" in page_data:
        header["svg"] = page_data["svg"]
    if top_extras:
        header["top_extras"] = top_extras
    if extra_shapes:
        header["extra_shapes"] = extra_shapes
    if seqno_overrides:
        header["seqno_overrides"] = seqno_overrides

    hdr_b = _json_dumps(header)
    raw = b"".join([struct.pack("<4sIII", MAGIC, flags, len(hdr_b), len(sec1)), hdr_b, _pad4(len(hdr_b)), sec1, sec2, sec3])
    if comp in ("none", "raw"):
        return raw
    if comp == "zstd":
        if _zstd is None:
            raise RuntimeError("zstandard package is required for zstd compression")
        return _zstd.ZstdCompressor(level=3 if level is None else int(level)).compress(raw)
    if comp == "gzip":
        return gzip.compress(raw, compresslevel=6 if level is None else min(9, max(1, int(level))), mtime=0)
    raise ValueError(f"Unsupported HVC compression {compression!r}")


# ---------------------------------------------------------------------------
# Fast vectorized columnar HVC1 -> OpenStroke E0 arrays (0 Python shape dicts)
# ---------------------------------------------------------------------------

def _num(v: Any, default: float = math.nan) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _build_style_tables(styles: list[dict[str, Any]], style_ids: np.ndarray) -> dict[str, Any]:
    """Parse per-style attributes once on ``len(styles)`` (~50-500) instead of ``n_shapes`` (~687k)."""
    n_st = len(styles)
    layer_strs: list[str] = []
    type_code = np.full(n_st, 3, dtype=np.int8)
    stroke_rgb = np.full((n_st, 3), np.nan, dtype=np.float32)
    fill_rgb = np.full((n_st, 3), np.nan, dtype=np.float32)
    width = np.full(n_st, np.nan, dtype=np.float32)
    stroke_op = np.full(n_st, np.nan, dtype=np.float32)
    fill_op = np.full(n_st, np.nan, dtype=np.float32)
    close_path = np.zeros(n_st, dtype=np.uint8)
    even_odd = np.zeros(n_st, dtype=np.uint8)
    dashed = np.zeros(n_st, dtype=np.uint8)
    is_stroke = np.zeros(n_st, dtype=bool)
    is_white = np.zeros(n_st, dtype=bool)

    for sid, st in enumerate(styles):
        lv = st.get("layer")
        layer_strs.append("None" if lv is None else (lv if type(lv) is str else str(lv)))
        tv = st.get("type")
        type_code[sid] = _TYPE_CODES.get(tv, 3)
        is_stroke[sid] = tv == "s"

        c = st.get("color")
        if c is not None:
            lc = len(c)
            if lc >= 3:
                stroke_rgb[sid, 0] = c[0]
                stroke_rgb[sid, 1] = c[1]
                stroke_rgb[sid, 2] = c[2]
                try:
                    if min(float(c[0]), float(c[1]), float(c[2])) >= WHITE_RGB_MIN:
                        is_white[sid] = True
                except (TypeError, ValueError):
                    pass
            elif lc == 2:
                stroke_rgb[sid, 0] = c[0]
                stroke_rgb[sid, 1] = c[1]
            elif lc == 1:
                stroke_rgb[sid, 0] = c[0]

        f = st.get("fill")
        if f is not None:
            lf = len(f)
            if lf >= 3:
                fill_rgb[sid, 0] = f[0]
                fill_rgb[sid, 1] = f[1]
                fill_rgb[sid, 2] = f[2]
            elif lf == 2:
                fill_rgb[sid, 0] = f[0]
                fill_rgb[sid, 1] = f[1]
            elif lf == 1:
                fill_rgb[sid, 0] = f[0]

        wv = st.get("width")
        if wv is not None:
            width[sid] = wv if type(wv) is float or type(wv) is int else _num(wv)
        so = st.get("stroke_opacity")
        if so is not None:
            stroke_op[sid] = so if type(so) is float or type(so) is int else _num(so)
        fo = st.get("fill_opacity")
        if fo is not None:
            fill_op[sid] = fo if type(fo) is float or type(fo) is int else _num(fo)
        if st.get("closePath"):
            close_path[sid] = 1
        if st.get("even_odd"):
            even_odd[sid] = 1
        dv = st.get("dashes")
        if dv is not None and dv != "[] 0" and dv != "" and str(dv) not in _DASH_NONE:
            dashed[sid] = 1

    # Preserve exact first-appearance layer_id ordering matching openstroke.build.shape_attributes
    st_layer_id = np.zeros(n_st, dtype=np.int32)
    if len(style_ids):
        uniq_s, first_pos = np.unique(style_ids, return_index=True)
        order_s = uniq_s[np.argsort(first_pos, kind="stable")]
        layers_dict: dict[str, int] = {}
        for sid in order_s.tolist():
            st_layer_id[sid] = layers_dict.setdefault(layer_strs[sid], len(layers_dict))
        layer_names = np.array(list(layers_dict), dtype=str)
    else:
        layer_names = np.array([], dtype=str)

    return {
        "layer_id": st_layer_id,
        "layer_names": layer_names,
        "layer_strs": layer_strs,
        "type_code": type_code,
        "stroke_rgb": stroke_rgb,
        "fill_rgb": fill_rgb,
        "width": width,
        "stroke_opacity": stroke_op,
        "fill_opacity": fill_op,
        "close_path": close_path,
        "even_odd": even_odd,
        "dashed": dashed,
        "is_stroke": is_stroke,
        "is_white": is_white,
    }


def _is_stipple_ops(
    ops: np.ndarray,
    p0x: np.ndarray,
    p0y: np.ndarray,
    p1x: np.ndarray,
    p1y: np.ndarray,
    o0: int,
    o1: int,
) -> bool:
    """Exact columnar match to stipple guard in ``geometry._is_unsplittable_stipple_or_white``."""
    n_it = o1 - o0
    if n_it < STIPPLE_COMPOUND_MIN_ITEMS:
        return False
    step = max(1, n_it // 512)
    idx = np.arange(o0, o1, step, dtype=np.int64)
    if np.any(ops[idx] == OP_RECT):
        return False
    dx = p1x[idx] - p0x[idx]
    dy = p1y[idx] - p0y[idx]
    chords = dx * dx + dy * dy
    if not len(chords):
        return False
    chords.sort()
    p90_sq = float(chords[int(0.90 * (len(chords) - 1))])
    return p90_sq < (STIPPLE_P90_CHORD_MAX * STIPPLE_P90_CHORD_MAX)


def _split_one_shape_ops(
    ops_b: bytes,
    p0x: np.ndarray,
    p0y: np.ndarray,
    p1x: np.ndarray,
    p1y: np.ndarray,
    o0: int,
    o1: int,
    orig_cl: bool,
    tol2: float,
) -> list[tuple[int, int, bool]]:
    """Exact columnar match to ``geometry.canonicalize_shapes`` for one stroked compound shape."""
    groups: list[tuple[int, int, bool]] = []
    cur_start = -1
    cur_sx = cur_sy = prev_ex = prev_ey = 0.0
    for k in range(o0, o1):
        op_k = ops_b[k]
        if op_k == OP_RECT:
            if cur_start >= 0:
                dx = prev_ex - cur_sx
                dy = prev_ey - cur_sy
                is_cl = (k - cur_start) >= 3 and (dx * dx + dy * dy) <= tol2
                groups.append((cur_start, k, is_cl))
                cur_start = -1
            groups.append((k, k + 1, True))
            continue
        ax = float(p0x[k])
        ay = float(p0y[k])
        bx = float(p1x[k])
        by = float(p1y[k])
        if cur_start >= 0:
            dx = ax - prev_ex
            dy = ay - prev_ey
            if (dx * dx + dy * dy) > tol2:
                cdx = prev_ex - cur_sx
                cdy = prev_ey - cur_sy
                is_cl = (k - cur_start) >= 3 and (cdx * cdx + cdy * cdy) <= tol2
                groups.append((cur_start, k, is_cl))
                cur_start = k
                cur_sx, cur_sy = ax, ay
                prev_ex, prev_ey = bx, by
            else:
                prev_ex, prev_ey = bx, by
        else:
            cur_start = k
            cur_sx, cur_sy = ax, ay
            prev_ex, prev_ey = bx, by
        if (k + 1 - cur_start) >= 3 and (k + 1) < o1:
            cdx = prev_ex - cur_sx
            cdy = prev_ey - cur_sy
            if (cdx * cdx + cdy * cdy) <= tol2:
                groups.append((cur_start, k + 1, True))
                cur_start = -1

    if cur_start >= 0:
        cdx = prev_ex - cur_sx
        cdy = prev_ey - cur_sy
        geom_cl = (o1 - cur_start) >= 3 and (cdx * cdx + cdy * cdy) <= tol2
        is_cl = (orig_cl or geom_cl) if not groups else geom_cl
        groups.append((cur_start, o1, is_cl))
    return groups


def hvc_to_segments_and_attrs(
    page: Any,
    *,
    canonicalize: bool = True,
    tol: float = COMPOUND_SPLIT_TOL,
) -> tuple[PageSegments, dict[str, np.ndarray], np.ndarray, int]:
    """Convert an ``HicasVecPage`` / ``HVCPage`` directly into ``(PageSegments, attrs, parent_index, n_raw)``.

    Matches ``canonicalize_shapes`` + ``page_segments`` + ``shape_attributes`` bit-for-bit without
    allocating per-shape Python dicts.
    """
    n_raw = int(page.n_shapes)
    hdr = page.header
    styles = page.styles
    style_ids = np.asarray(page.style_ids, dtype=np.int64)
    op_counts_raw = np.asarray(page.op_counts, dtype=np.int64)
    ops = np.asarray(page.ops, dtype=np.uint8)
    n_ops = len(ops)

    st = _build_style_tables(styles, style_ids)

    # Empty page fast exit
    if n_raw == 0:
        segs = PageSegments(
            seg=np.zeros((0, 4), dtype=np.float64),
            owner=np.zeros(0, dtype=np.int64),
            shape_offsets=np.zeros(1, dtype=np.int64),
        )
        attrs = {
            "layer_id": np.zeros(0, dtype=np.int32),
            "layer_names": np.array([], dtype=str),
            "type_code": np.zeros(0, dtype=np.int8),
            "stroke_rgb": np.zeros((0, 3), dtype=np.float32),
            "fill_rgb": np.zeros((0, 3), dtype=np.float32),
            "width": np.zeros(0, dtype=np.float32),
            "stroke_opacity": np.zeros(0, dtype=np.float32),
            "fill_opacity": np.zeros(0, dtype=np.float32),
            "close_path": np.zeros(0, dtype=np.uint8),
            "even_odd": np.zeros(0, dtype=np.uint8),
            "dashed": np.zeros(0, dtype=np.uint8),
            "seqno": np.zeros(0, dtype=np.int64),
            "op_counts": np.zeros((0, 4), dtype=np.int32),
            "bbox": np.zeros((0, 4), dtype=np.float32),
        }
        return segs, attrs, np.zeros(0, dtype=np.int64), 0

    # 1. Exact float64 coordinates + vectorized segment extraction for all standard HVC1 ops
    x64, y64 = page.coords_f64()
    if n_ops > 0:
        if int(ops.min()) < 1 or int(ops.max()) > 5:
            raise ValueError(f"Unsupported HVC1 op codes in range [{int(ops.min())}, {int(ops.max())}]")
        pt_cnt = _PT_CONSUME[ops]
        pt_end = np.cumsum(pt_cnt)
        pt_start = pt_end - pt_cnt
        is_cont = (ops == OP_LINE_CONT) | (ops == OP_CURVE_CONT)
        p0_idx = np.where(is_cont, pt_start - 1, pt_start)
        p1_idx = pt_end - 1

        seg_cnt = _SEG_PER_OP[ops]
        op_seg_off = np.empty(n_ops + 1, dtype=np.int64)
        op_seg_off[0] = 0
        np.cumsum(seg_cnt, out=op_seg_off[1:])
        tot_seg = int(op_seg_off[-1])
        seg_fast = np.empty((tot_seg, 4), dtype=np.float64)

        m_line = (ops == OP_LINE) | (ops == OP_LINE_CONT)
        if m_line.any():
            dst = op_seg_off[:-1][m_line]
            i0 = p0_idx[m_line]
            i1 = p1_idx[m_line]
            seg_fast[dst, 0] = x64[i0]
            seg_fast[dst, 1] = y64[i0]
            seg_fast[dst, 2] = x64[i1]
            seg_fast[dst, 3] = y64[i1]

        m_curve = (ops == OP_CURVE) | (ops == OP_CURVE_CONT)
        if m_curve.any():
            c_idx = np.flatnonzero(m_curve)
            n_c = len(c_idx)
            ps = pt_start[c_idx]
            c_cont = ops[c_idx] == OP_CURVE_CONT
            c0 = np.where(c_cont, ps - 1, ps)
            c1 = np.where(c_cont, ps, ps + 1)
            c2 = np.where(c_cont, ps + 1, ps + 2)
            c3 = np.where(c_cont, ps + 2, ps + 3)
            ctrl = np.empty((n_c, 4, 2), dtype=np.float64)
            ctrl[:, 0, 0] = x64[c0]; ctrl[:, 0, 1] = y64[c0]
            ctrl[:, 1, 0] = x64[c1]; ctrl[:, 1, 1] = y64[c1]
            ctrl[:, 2, 0] = x64[c2]; ctrl[:, 2, 1] = y64[c2]
            ctrl[:, 3, 0] = x64[c3]; ctrl[:, 3, 1] = y64[c3]
            pts = np.einsum("ij,njk->nik", _BEZIER_W, ctrl)
            dst_base = op_seg_off[:-1][c_idx]
            dst_all = (dst_base[:, None] + np.arange(BEZIER_STEPS, dtype=np.int64)[None, :]).ravel()
            c_segs = np.empty((n_c, BEZIER_STEPS, 4), dtype=np.float64)
            c_segs[:, :, :2] = pts[:, :-1, :]
            c_segs[:, :, 2:] = pts[:, 1:, :]
            seg_fast[dst_all] = c_segs.reshape(-1, 4)

        m_rect = ops == OP_RECT
        if m_rect.any():
            r_idx = np.flatnonzero(m_rect)
            dst = op_seg_off[:-1][r_idx]
            i0 = pt_start[r_idx]
            i1 = i0 + 1
            rx0, ry0 = x64[i0], y64[i0]
            rx1, ry1 = x64[i1], y64[i1]
            seg_fast[dst, 0] = rx0;     seg_fast[dst, 1] = ry0;     seg_fast[dst, 2] = rx1;     seg_fast[dst, 3] = ry0
            seg_fast[dst + 1, 0] = rx1; seg_fast[dst + 1, 1] = ry0; seg_fast[dst + 1, 2] = rx1; seg_fast[dst + 1, 3] = ry1
            seg_fast[dst + 2, 0] = rx1; seg_fast[dst + 2, 1] = ry1; seg_fast[dst + 2, 2] = rx0; seg_fast[dst + 2, 3] = ry1
            seg_fast[dst + 3, 0] = rx0; seg_fast[dst + 3, 1] = ry1; seg_fast[dst + 3, 2] = rx0; seg_fast[dst + 3, 3] = ry0
    else:
        op_seg_off = np.zeros(1, dtype=np.int64)
        seg_fast = np.zeros((0, 4), dtype=np.float64)
        p0_idx = np.zeros(0, dtype=np.int64)
        p1_idx = np.zeros(0, dtype=np.int64)

    raw_op_off = np.empty(n_raw + 1, dtype=np.int64)
    raw_op_off[0] = 0
    np.cumsum(op_counts_raw, out=raw_op_off[1:])

    # 2. Vectorized pre-filter + exact columnar canonicalization for compound stroked shapes
    tol2 = float(tol) * float(tol)
    splits_map: dict[int, list[tuple[int, int, int]]] = {}  # raw_idx -> [(g_o0, g_o1, close_u8), ...]
    if canonicalize and n_ops > 0:
        cand = (op_counts_raw >= 2) & st["is_stroke"][style_ids]
        cand &= ~((op_counts_raw >= WHITE_COMPOUND_MIN_ITEMS) & st["is_white"][style_ids])
        if cand.any():
            p0x = x64[p0_idx]
            p0y = y64[p0_idx]
            p1x = x64[p1_idx]
            p1y = y64[p1_idx]
            # Fast vectorized rejection of shapes with cnt in {2, 3} that have no rect and no break > tol2
            op_is_rect = ops == OP_RECT
            op_break = np.zeros(n_ops, dtype=bool)
            if n_ops > 1:
                dx = p0x[1:] - p1x[:-1]
                dy = p0y[1:] - p1y[:-1]
                op_break[1:] = (dx * dx + dy * dy) > tol2
            # Prefix sums to query any(op_is_rect) / any(op_break) per shape in O(1)
            rect_cs = np.empty(n_ops + 1, dtype=np.int64)
            rect_cs[0] = 0
            np.cumsum(op_is_rect, out=rect_cs[1:])
            brk_cs = np.empty(n_ops + 1, dtype=np.int64)
            brk_cs[0] = 0
            np.cumsum(op_break, out=brk_cs[1:])

            cand_idx = np.flatnonzero(cand)
            c_o0 = raw_op_off[cand_idx]
            c_o1 = raw_op_off[cand_idx + 1]
            c_cnt = c_o1 - c_o0
            has_rect = (rect_cs[c_o1] - rect_cs[c_o0]) > 0
            has_brk = (brk_cs[c_o1] - brk_cs[c_o0 + 1]) > 0
            need_check = (c_cnt >= 4) | has_rect | has_brk
            check_ids = cand_idx[need_check]
            if len(check_ids):
                ops_b = ops.tobytes()
                st_close = st["close_path"]
                for s_idx in check_ids.tolist():
                    o0 = int(raw_op_off[s_idx])
                    o1 = int(raw_op_off[s_idx + 1])
                    if (o1 - o0) >= STIPPLE_COMPOUND_MIN_ITEMS and _is_stipple_ops(ops, p0x, p0y, p1x, p1y, o0, o1):
                        continue
                    orig_cl = bool(st_close[style_ids[s_idx]])
                    groups = _split_one_shape_ops(ops_b, p0x, p0y, p1x, p1y, o0, o1, orig_cl, tol2)
                    if len(groups) > 1:
                        splits_map[s_idx] = [(g0, g1, 1 if (orig_cl and cl) else 0) for g0, g1, cl in groups]

    # 3. Extra shapes (rare: 'qu' quads or non-standard items stored in header["extra_shapes"])
    extra_raw = hdr.get("extra_shapes") or ()
    extra_processed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if extra_raw:
        for raw_s_idx, raw_items in extra_raw:
            s_idx = int(raw_s_idx)
            sh = dict(styles[int(style_ids[s_idx])])
            sh["items"] = raw_items
            sub_shapes = canonicalize_shapes([sh], tol=tol) if canonicalize else [sh]
            sub_segs = page_segments(sub_shapes)
            k_sub = len(sub_shapes)
            sub_cl = np.array([1 if s.get("closePath") else 0 for s in sub_shapes], dtype=np.uint8)
            sub_oc = np.zeros((k_sub, 4), dtype=np.int32)
            for j, ss in enumerate(sub_shapes):
                for it in ss.get("items") or ():
                    if it:
                        oi = _OP_IDX.get(it[0])
                        if oi is not None:
                            sub_oc[j, oi] += 1
            extra_processed[s_idx] = (sub_segs.seg, np.diff(sub_segs.shape_offsets), sub_cl, sub_oc)

    # 4. Assemble final shape_offsets, seg, parent_index, close_path, op_counts
    if not splits_map and not extra_processed:
        n_out = n_raw
        parent_index = np.arange(n_raw, dtype=np.int64)
        out_style_ids = style_ids
        shape_offsets = op_seg_off[raw_op_off]
        seg = seg_fast
        close_path = st["close_path"][out_style_ids].copy()
        op_counts_4 = np.zeros((n_out, 4), dtype=np.int32)
        if n_ops > 0:
            owner_op = np.repeat(np.arange(n_out, dtype=np.int64), op_counts_raw)
            op_counts_4 = np.bincount(owner_op * 4 + _OP_COL[ops], minlength=n_out * 4).astype(np.int32).reshape(n_out, 4)
    elif not extra_processed:
        # Fast path when only standard HVC1 compound shapes split (ZERO segment copying!)
        split_keys = sorted(splits_map)
        parent_chunks: list[np.ndarray] = []
        op_cnt_chunks: list[np.ndarray] = []
        close_overrides: list[tuple[int, int]] = []
        prev = 0
        out_pos = 0
        for s_idx in split_keys:
            if s_idx > prev:
                r = np.arange(prev, s_idx, dtype=np.int64)
                parent_chunks.append(r)
                op_cnt_chunks.append(op_counts_raw[prev:s_idx])
                out_pos += s_idx - prev
            grp = splits_map[s_idx]
            k_g = len(grp)
            parent_chunks.append(np.full(k_g, s_idx, dtype=np.int64))
            op_cnt_chunks.append(np.array([g1 - g0 for g0, g1, _ in grp], dtype=np.int64))
            for j, (_, _, cl_u8) in enumerate(grp):
                close_overrides.append((out_pos + j, cl_u8))
            out_pos += k_g
            prev = s_idx + 1
        if prev < n_raw:
            parent_chunks.append(np.arange(prev, n_raw, dtype=np.int64))
            op_cnt_chunks.append(op_counts_raw[prev:n_raw])
        parent_index = np.concatenate(parent_chunks)
        out_op_counts = np.concatenate(op_cnt_chunks)
        n_out = len(parent_index)
        out_style_ids = style_ids[parent_index]
        close_path = st["close_path"][out_style_ids].copy()
        for pos, cl_u8 in close_overrides:
            close_path[pos] = cl_u8

        out_op_off = np.empty(n_out + 1, dtype=np.int64)
        out_op_off[0] = 0
        np.cumsum(out_op_counts, out=out_op_off[1:])
        shape_offsets = op_seg_off[out_op_off]
        seg = seg_fast
        op_counts_4 = np.zeros((n_out, 4), dtype=np.int32)
        if n_ops > 0:
            owner_op = np.repeat(np.arange(n_out, dtype=np.int64), out_op_counts)
            op_counts_4 = np.bincount(owner_op * 4 + _OP_COL[ops], minlength=n_out * 4).astype(np.int32).reshape(n_out, 4)
    else:
        # Rare splice path when page contains extra_shapes (e.g. 'qu' quads)
        special_keys = sorted(set(splits_map) | set(extra_processed))
        parent_chunks = []
        seg_chunks: list[np.ndarray] = []
        seg_cnt_chunks: list[np.ndarray] = []
        close_chunks: list[np.ndarray] = []
        oc4_chunks: list[np.ndarray] = []
        st_close = st["close_path"]

        def _oc4_for_op_slice(n_sh: int, op_cnts: np.ndarray, o_start: int, o_end: int) -> np.ndarray:
            if o_end <= o_start:
                return np.zeros((n_sh, 4), dtype=np.int32)
            ow = np.repeat(np.arange(n_sh, dtype=np.int64), op_cnts)
            return np.bincount(ow * 4 + _OP_COL[ops[o_start:o_end]], minlength=n_sh * 4).astype(np.int32).reshape(n_sh, 4)

        prev = 0
        for s_idx in special_keys:
            if s_idx > prev:
                o_a, o_b = int(raw_op_off[prev]), int(raw_op_off[s_idx])
                s_a, s_b = int(op_seg_off[o_a]), int(op_seg_off[o_b])
                parent_chunks.append(np.arange(prev, s_idx, dtype=np.int64))
                if s_b > s_a:
                    seg_chunks.append(seg_fast[s_a:s_b])
                seg_cnt_chunks.append(np.diff(op_seg_off[raw_op_off[prev : s_idx + 1]]))
                close_chunks.append(st_close[style_ids[prev:s_idx]])
                oc4_chunks.append(_oc4_for_op_slice(s_idx - prev, op_counts_raw[prev:s_idx], o_a, o_b))

            if s_idx in extra_processed:
                eseg, ecnt, ecl, eoc = extra_processed[s_idx]
                parent_chunks.append(np.full(len(ecnt), s_idx, dtype=np.int64))
                if len(eseg):
                    seg_chunks.append(eseg)
                seg_cnt_chunks.append(ecnt.astype(np.int64, copy=False))
                close_chunks.append(ecl)
                oc4_chunks.append(eoc)
            else:
                grp = splits_map[s_idx]
                o_a, o_b = grp[0][0], grp[-1][1]
                s_a, s_b = int(op_seg_off[o_a]), int(op_seg_off[o_b])
                g_op_cnts = np.array([g1 - g0 for g0, g1, _ in grp], dtype=np.int64)
                g_op_off = np.empty(len(grp) + 1, dtype=np.int64)
                g_op_off[0] = o_a
                g_op_off[1:] = o_a + np.cumsum(g_op_cnts)
                parent_chunks.append(np.full(len(grp), s_idx, dtype=np.int64))
                if s_b > s_a:
                    seg_chunks.append(seg_fast[s_a:s_b])
                seg_cnt_chunks.append(np.diff(op_seg_off[g_op_off]))
                close_chunks.append(np.array([cl for _, _, cl in grp], dtype=np.uint8))
                oc4_chunks.append(_oc4_for_op_slice(len(grp), g_op_cnts, o_a, o_b))
            prev = s_idx + 1

        if prev < n_raw:
            o_a, o_b = int(raw_op_off[prev]), int(raw_op_off[n_raw])
            s_a, s_b = int(op_seg_off[o_a]), int(op_seg_off[o_b])
            parent_chunks.append(np.arange(prev, n_raw, dtype=np.int64))
            if s_b > s_a:
                seg_chunks.append(seg_fast[s_a:s_b])
            seg_cnt_chunks.append(np.diff(op_seg_off[raw_op_off[prev : n_raw + 1]]))
            close_chunks.append(st_close[style_ids[prev:n_raw]])
            oc4_chunks.append(_oc4_for_op_slice(n_raw - prev, op_counts_raw[prev:n_raw], o_a, o_b))

        parent_index = np.concatenate(parent_chunks)
        n_out = len(parent_index)
        out_style_ids = style_ids[parent_index]
        seg = np.concatenate(seg_chunks, axis=0) if seg_chunks else np.zeros((0, 4), dtype=np.float64)
        seg_cnts = np.concatenate(seg_cnt_chunks)
        shape_offsets = np.empty(n_out + 1, dtype=np.int64)
        shape_offsets[0] = 0
        np.cumsum(seg_cnts, out=shape_offsets[1:])
        close_path = np.concatenate(close_chunks)
        op_counts_4 = np.concatenate(oc4_chunks, axis=0)

    # 5. Build PageSegments and per-shape attributes via O(1) NumPy table indexing
    nseg_out = np.diff(shape_offsets)
    owner = np.repeat(np.arange(n_out, dtype=np.int64), nseg_out)
    segs = PageSegments(seg=seg, owner=owner, shape_offsets=shape_offsets)

    raw_seqnos = np.asarray(page.seqnos, dtype=np.int64)
    seqno_raw = np.where(raw_seqnos == INT32_NONE, -1, raw_seqnos)
    for raw_s_idx, raw_sq in (hdr.get("seqno_overrides") or ()):
        if raw_sq is not None:
            seqno_raw[int(raw_s_idx)] = raw_sq if type(raw_sq) is int else int(_num(raw_sq, -1))
    seqno = seqno_raw[parent_index]

    bbox = np.full((n_out, 4), np.nan, dtype=np.float64)
    if len(seg):
        bx0 = np.minimum(seg[:, 0], seg[:, 2])
        bx1 = np.maximum(seg[:, 0], seg[:, 2])
        by0 = np.minimum(seg[:, 1], seg[:, 3])
        by1 = np.maximum(seg[:, 1], seg[:, 3])
        has = nseg_out > 0
        starts = shape_offsets[:-1][has]
        bbox[has, 0] = np.minimum.reduceat(bx0, starts)
        bbox[has, 1] = np.minimum.reduceat(by0, starts)
        bbox[has, 2] = np.maximum.reduceat(bx1, starts)
        bbox[has, 3] = np.maximum.reduceat(by1, starts)

    attrs = {
        "layer_id": st["layer_id"][out_style_ids],
        "layer_names": st["layer_names"],
        "type_code": st["type_code"][out_style_ids],
        "stroke_rgb": st["stroke_rgb"][out_style_ids],
        "fill_rgb": st["fill_rgb"][out_style_ids],
        "width": st["width"][out_style_ids],
        "stroke_opacity": st["stroke_opacity"][out_style_ids],
        "fill_opacity": st["fill_opacity"][out_style_ids],
        "close_path": close_path,
        "even_odd": st["even_odd"][out_style_ids],
        "dashed": st["dashed"][out_style_ids],
        "seqno": seqno,
        "op_counts": op_counts_4,
        "bbox": bbox.astype(np.float32),
    }
    return segs, attrs, parent_index, n_raw


def hvc_to_e0_arrays(
    page: Any,
    mode: str | None = None,
    stem: str = "page",
    *,
    canonicalize: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Direct columnar equivalent of ``openstroke.infer.payload_arrays`` (0 Python shape dicts)."""
    from .build import COORDINATE_FRAME, SCHEMA_VERSION
    from .labels import LABEL_SCHEMA

    segs, attrs, parent_index, n_raw = hvc_to_segments_and_attrs(page, canonicalize=canonicalize)
    n = len(parent_index)
    length = segs.shape_length().astype(np.float32)
    meta = page.header.get("document_metadata") or {}
    meta_dict = {
        "stem": stem,
        "mode": mode or "raw",
        "schema_version": SCHEMA_VERSION,
        "label_schema": LABEL_SCHEMA,
        "coordinate_frame": COORDINATE_FRAME,
        "source": "payload (inference, no GT)",
    }
    arrays = {
        "meta": np.array(json.dumps(meta_dict)),
        "label": np.zeros(n, np.uint8),
        "true_frac": np.zeros(n, np.float32),
        "length": length,
        "segments": segs.seg.astype(np.float32),
        "shape_offsets": segs.shape_offsets,
        "seg_inside": np.zeros(len(segs.seg), np.float32),
        "qa_suspicious_other": np.zeros(n, np.uint8),
        "gt_class": np.array([], dtype=str),
        "gt_coverage": np.zeros(0, np.float32),
        **attrs,
    }
    info = {
        "shapes": n,
        "raw_shapes": n_raw,
        "parent_index": parent_index,
        "canonicalized": bool(canonicalize and n != n_raw),
        "width": float(meta.get("page_width") or 0),
        "height": float(meta.get("page_height") or 0),
        "segments": segs,
        "length": length,
        "attrs": attrs,
    }
    return arrays, info


def hvc_shape_layers(page: Any) -> list[str]:
    """Per-shape PDF layer names from a columnar HVC1 page without dict materialization."""
    style_layers = [str(st.get("layer") or "") for st in page.styles]
    return [style_layers[int(sid)] for sid in page.style_ids.tolist()]


def hvc_visual_style(page: Any, parent_index: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Columnar match to ``openstroke.line_decoder._visual_style_from_shapes`` (0 Python shape dicts)."""
    styles = page.styles
    n_st = len(styles)
    tc_st = np.zeros(n_st, dtype=np.int8)
    srgb_st = np.full((n_st, 3), -1.0, dtype=np.float32)
    frgb_st = np.full((n_st, 3), -1.0, dtype=np.float32)
    wid_st = np.zeros(n_st, dtype=np.float32)
    for sid, st in enumerate(styles):
        t = str(st.get("type") or "s").lower()
        tc_st[sid] = 1 if t == "f" else (2 if t == "fs" else 0)
        w = st.get("width")
        if w is not None:
            try:
                wid_st[sid] = float(w)
            except (TypeError, ValueError):
                pass
        c = st.get("color")
        if isinstance(c, (list, tuple)) and len(c) >= 3:
            srgb_st[sid, 0], srgb_st[sid, 1], srgb_st[sid, 2] = float(c[0]), float(c[1]), float(c[2])
        f = st.get("fill")
        if isinstance(f, (list, tuple)) and len(f) >= 3:
            frgb_st[sid, 0], frgb_st[sid, 1], frgb_st[sid, 2] = float(f[0]), float(f[1]), float(f[2])
    sids = np.asarray(page.style_ids, dtype=np.int64)
    if parent_index is not None:
        sids = sids[parent_index]
    return {
        "type_code": tc_st[sids],
        "stroke_rgb": srgb_st[sids],
        "fill_rgb": frgb_st[sids],
        "width": wid_st[sids],
    }
