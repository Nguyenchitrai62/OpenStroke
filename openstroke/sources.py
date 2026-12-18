"""Read-only access to AI_Takeoff ground truth (SQLite) and ``split_countfire`` payloads.

Nothing here writes: the database is opened with ``mode=ro`` and payloads are only read.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_AI_TAKEOFF_BE = Path(os.environ.get("OPENSTROKE_AI_TAKEOFF_BE", r"F:\Source_code\AI_Takeoff\BE"))

#: Groups a human has reviewed. ``detected``, ``water`` and ``detection`` are debug output of the old
#: pipeline (AI_Takeoff ``evaluate.DEFAULT_GROUPS``); learning from them would copy its mistakes.
GT_GROUPS = ("primary", "reference")

_PAYLOAD_RE = re.compile(r"^page-(\d{4})\.v(\d+)\.json\.gz$")
_HVC_RE = re.compile(r"^page-(\d{4})\.hvc(\d+)\.(zst|gz)$")


def default_drawings_dir(ai_takeoff_be: str | Path = DEFAULT_AI_TAKEOFF_BE) -> Path:
    """AI_Takeoff vector cache directory (``data/drawing_data`` in current builds, fallback ``data/drawings``)."""
    base = Path(ai_takeoff_be) / "data"
    dd = base / "drawing_data"
    if dd.is_dir():
        return dd
    return base / "drawings"


@dataclass
class GTPage:
    gt_id: int
    document_id: int
    mode: str  # "fire" | "hvac"
    filename: str
    sha256: str
    page_number: int  # 1-based
    page_width: float | None
    page_height: float | None
    updated_at: str
    objects: list[dict] = field(default_factory=list)  # primary/reference only

    @property
    def page_key(self) -> tuple[str, int]:
        return (self.sha256, self.page_number)

    @property
    def stem(self) -> str:
        return f"doc{self.document_id:06d}_p{self.page_number:04d}_gt{self.gt_id}"


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def load_gt_pages(db_path: str | Path, groups: tuple[str, ...] = GT_GROUPS) -> list[GTPage]:
    """Every ground-truth page that has at least one object of ``groups``."""

    con = connect_ro(db_path)
    try:
        rows = con.execute(
            "select g.id, g.document_id, g.mode, d.filename, d.sha256, g.pages_json, g.updated_at "
            "from ground_truths g join documents d on d.id = g.document_id order by g.document_id, g.id"
        ).fetchall()
    finally:
        con.close()
    out: list[GTPage] = []
    for gt_id, doc, mode, filename, sha, pages_json, updated in rows:
        for page in json.loads(pages_json or "[]"):
            objs = [o for o in page.get("objects") or [] if o.get("group") in groups]
            if not objs:
                continue
            out.append(GTPage(gt_id=int(gt_id), document_id=int(doc), mode=str(mode).casefold(),
                              filename=filename, sha256=sha, page_number=int(page["page_number"]),
                              page_width=page.get("page_width"), page_height=page.get("page_height"),
                              updated_at=str(updated), objects=objs))
    return out


def group_by_page(pages: list[GTPage]) -> dict[tuple[str, int], list[GTPage]]:
    """Group GT pages by (document sha256, page number): one key per physical page."""

    groups: dict[tuple[str, int], list[GTPage]] = {}
    for p in pages:
        groups.setdefault(p.page_key, []).append(p)
    return groups


def latest_payload_path(drawings_dir: str | Path, document_id: int, page_number: int) -> Path | None:
    """Latest cached vector payload of a page (prefers HicasVec ``.hvcK.{zst,gz}`` over legacy ``.vK.json.gz``).

    Ignores ``.view.`` and ``.svg.gz`` sidecars.
    """
    folder = Path(drawings_dir) / f"document-{document_id:06d}"
    if not folder.is_dir():
        return None
    best_hvc: tuple[int, int, Path] | None = None
    best_json: tuple[int, Path] | None = None
    for f in folder.iterdir():
        name = f.name
        mh = _HVC_RE.match(name)
        if mh and int(mh.group(1)) == page_number:
            # Prefer highest HVC schema version, then zst over gz
            key = (int(mh.group(2)), 1 if mh.group(3) == "zst" else 0, f)
            if best_hvc is None or key[:2] > best_hvc[:2]:
                best_hvc = key
            continue
        m = _PAYLOAD_RE.match(name)
        if m and int(m.group(1)) == page_number:
            v = int(m.group(2))
            if best_json is None or v > best_json[0]:
                best_json = (v, f)
    if best_hvc is not None:
        return best_hvc[2]
    return best_json[1] if best_json else None


def payload_version(path: Path) -> int:
    mh = _HVC_RE.match(path.name)
    if mh:
        return int(mh.group(2))
    m = _PAYLOAD_RE.match(path.name)
    return int(m.group(2)) if m else -1


def load_source(path_or_bytes: str | Path | bytes | bytearray | memoryview) -> Any:
    """Fast auto-detecting loader for vector pages (HVC1 or JSON, raw / zstd / gzip).

    Returns a columnar ``HicasVecPage`` / ``HVCPage`` for HicasVec inputs (zero Python shape dicts)
    or a ``dict`` for legacy JSON inputs.
    """
    from .hicasvec import decode_bytes

    raw = Path(path_or_bytes).read_bytes() if isinstance(path_or_bytes, (str, Path)) else path_or_bytes
    return decode_bytes(raw, prefer_columnar=True)


def load_payload(path: str | Path) -> dict[str, Any]:
    """Load any vector payload (``.hvc1.zst``, ``.hvc1.gz``, ``.json.gz``, ``.json``) as a legacy page ``dict``."""
    from .hicasvec import decode_bytes

    raw = Path(path).read_bytes()
    return decode_bytes(raw, prefer_columnar=False)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
