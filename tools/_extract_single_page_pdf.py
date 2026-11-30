"""Isolated single-page PDF extractor invoked via AI_Takeoff's .venv (which provides pymupdf).

Kept strictly outside the ``openstroke`` package so the model/training package never imports PyMuPDF (AGPL).

Reads a JSON spec list:
  [{"src": "<path>", "page_number": 1, "out": "<out.pdf>", "subject": "openstroke_dataset:<sys>:<stem>"}, ...]

Groups tasks by ``src`` so multi-page LAN PDFs are read over SMB only once, extracts each requested page
with ``doc.select([page_number - 1])`` (preserving ``/Rotate``, layers/OCGs, and exact display dimensions),
stamps ``metadata["subject"]`` for a guaranteed unique ``sha256`` (preventing collisions with original
documents in AI_Takeoff), and writes a JSON summary report.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pymupdf


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_batch(spec_path: Path, report_path: Path) -> None:
    tasks = json.loads(spec_path.read_text(encoding="utf-8"))
    by_src: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_src[str(t["src"])].append(t)

    report: dict[str, dict] = {}
    total = len(tasks)
    done = 0

    for src_str, items in by_src.items():
        # Skip reading src if every requested output already exists and is non-empty
        todo = []
        for it in items:
            out_p = Path(it["out"])
            if out_p.exists() and out_p.stat().st_size > 0 and not it.get("overwrite"):
                raw = out_p.read_bytes()
                with pymupdf.open(stream=raw, filetype="pdf") as d:
                    pg = d[0]
                    report[it["stem"]] = {
                        "out": str(out_p),
                        "width": round(float(pg.rect.width), 3),
                        "height": round(float(pg.rect.height), 3),
                        "rotation": int(pg.rotation),
                        "page_count": len(d),
                        "sha256": sha256_bytes(raw),
                        "size_bytes": len(raw),
                        "cached": True,
                    }
                done += 1
            else:
                todo.append(it)
        if not todo:
            continue

        src_path = Path(src_str)
        if not src_path.is_file():
            for it in todo:
                report[it["stem"]] = {"error": f"source PDF missing: {src_str}"}
                done += 1
            continue

        src_bytes = src_path.read_bytes()
        for it in todo:
            pno = int(it["page_number"])
            out_p = Path(it["out"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                with pymupdf.open(stream=src_bytes, filetype="pdf") as doc:
                    n_pages = len(doc)
                    if pno < 1 or pno > n_pages:
                        report[it["stem"]] = {
                            "error": f"page {pno} out of range 1..{n_pages} in {src_path.name}"
                        }
                        done += 1
                        continue
                    orig_meta = dict(doc.metadata or {})
                    if n_pages > 1:
                        doc.select([pno - 1])
                    orig_meta["subject"] = str(it.get("subject") or f"openstroke_dataset:{it['stem']}")
                    doc.set_metadata(orig_meta)
                    # garbage=1 strips unreferenced pages' objects cleanly without expensive dedup
                    out_bytes = doc.tobytes(garbage=1 if n_pages > 1 else 0, deflate=False)
                tmp = out_p.with_suffix(".pdf.tmp")
                tmp.write_bytes(out_bytes)
                tmp.replace(out_p)
                with pymupdf.open(stream=out_bytes, filetype="pdf") as chk:
                    pg = chk[0]
                    report[it["stem"]] = {
                        "out": str(out_p),
                        "width": round(float(pg.rect.width), 3),
                        "height": round(float(pg.rect.height), 3),
                        "rotation": int(pg.rotation),
                        "page_count": len(chk),
                        "sha256": sha256_bytes(out_bytes),
                        "size_bytes": len(out_bytes),
                        "cached": False,
                    }
            except Exception as exc:
                report[it["stem"]] = {"error": f"{type(exc).__name__}: {exc}"}
            done += 1
            if done % 25 == 0 or done == total:
                print(f"  [extract] {done}/{total}", flush=True)

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: _extract_single_page_pdf.py <spec.json> <report.json>")
    extract_batch(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
