"""Step 1/2 reproducible extractor for Data Studio #38 (`PLUMBING_PDF` -> `Line vector`).

Runs under AI_Takeoff's `.venv` Python (which provides `pymupdf` & `pdf_etl`; the `openstroke`
package itself never imports PyMuPDF). Reads `labels_vector/Line vector.json` and the 27
SHA-256-verified PDFs downloaded from Data Studio MCP, extracts exact `pdf_etl.run_pipeline`
shapes for every positive `completed` / `submitted` page, asserts 1-to-1 stroke index parity
(`len(shapes) == drawing_count`), and writes compact resume-safe intermediate `.npz` + `.meta.json`
files (including title-block text, layer signatures, `line1..line10` multi-class masks, and
long-stroke endpoint fingerprints for strict zero-leakage Val filtering and deduplication).

Usage:
    F:\\Source_code\\AI_Takeoff\\BE\\.venv\\Scripts\\python.exe research/dataset_history/plumbing_v7/extract_viewer38_pages.py --workers 6
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from openstroke.build import shape_attributes  # noqa: E402
from openstroke.geometry import page_segments  # noqa: E402


def _slug_of_pdf(filename: str) -> str:
    s = Path(filename).stem.lower()
    s = re.sub(r"_layered$", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    s = s.replace("ctn_dev400_bosung_", "bs_")
    s = s.replace("ctn_dev_", "dev_")
    s = s.replace("ctn_04_500_", "c04_")
    s = s.replace("ctn_qc_", "qc_")
    s = s.replace("okr2711_bosung_plumbing", "okr2711")
    return s[:20].strip("_")


def _stem_of(filename: str, sha256: str, page: int) -> str:
    # Prefix `ds_` (NEVER `vw_`, which triggers legacy HVAC Viewer V1 weights in openstroke.data!)
    return f"ds_{_slug_of_pdf(filename)}_{sha256[:8]}_p{int(page):04d}"


def _endpoint_fp(segs, length: np.ndarray, min_len: float = 20.0) -> list[list[int]]:
    keep = np.flatnonzero(length >= min_len)
    if not len(keep):
        return []
    a = segs.seg[segs.shape_offsets[keep]][:, :2]
    b = segs.seg[segs.shape_offsets[keep + 1] - 1][:, 2:]
    pts = np.unique(np.round(np.r_[a, b]).astype(np.int64), axis=0)
    return pts.tolist()


def _extract_one(job: dict) -> dict:
    import pymupdf
    from pdf_etl import run_pipeline

    t0 = time.time()
    stem = job["stem"]
    out_dir = Path(job["out_dir"])
    npz_path = out_dir / f"{stem}.npz"
    meta_path = out_dir / f"{stem}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["_cached"] = True
        return meta

    pdf_path = job["pdf_path"]
    pno = int(job["page"])
    dc = int(job["drawing_count"])

    with pymupdf.open(pdf_path) as doc:
        pg = doc.load_page(pno - 1)
        w = float(pg.rect.width)
        h = float(pg.rect.height)
        rot = int(pg.rotation)
        # Extract full text and right-strip title-block text for rock-solid project identification
        full_txt = pg.get_text("text") or ""
        tb_rect = pymupdf.Rect(w * 0.72, 0.0, w, h)
        tb_txt = pg.get_text("text", clip=tb_rect) or ""

    payload = dict(run_pipeline(pdf_path=pdf_path, page_input=pno))
    shapes = payload.get("shapes") or []
    n = len(shapes)
    parity_ok = (n == dc)
    if not parity_ok:
        err = {
            "stem": stem,
            "file": job["file"],
            "page": pno,
            "status": job["status"],
            "parity_ok": False,
            "drawing_count": dc,
            "n_shapes": n,
            "elapsed": round(time.time() - t0, 2),
        }
        return err

    segs = page_segments(shapes)
    attrs = shape_attributes(shapes, segs)
    length = np.bincount(segs.owner, weights=segs.length, minlength=n).astype(np.float64)

    cls_map: dict[str, int] = job["cls_map"]
    line_cls = np.zeros(n, dtype=np.uint8)
    cls_counts: dict[str, int] = {}
    for cname, spans in (job["strokes"] or {}).items():
        cid = int(cls_map.get(cname, 1))
        cnt_c = 0
        for sp in spans:
            if isinstance(sp, list):
                a, b = int(sp[0]), int(sp[1])
            else:
                a = b = int(sp)
            if 0 <= a <= b < n:
                line_cls[a : b + 1] = cid
                cnt_c += (b - a + 1)
        if cnt_c > 0:
            cls_counts[cname] = cnt_c

    label = (line_cls > 0).astype(np.uint8)
    lab_bool = label > 0

    lnames = [str(x) for x in attrs["layer_names"]]
    pos_lid_cnt = Counter(int(x) for x in attrs["layer_id"][lab_bool].tolist())
    pos_layers = [(lnames[lid], cnt) for lid, cnt in pos_lid_cnt.most_common(12) if 0 <= lid < len(lnames)]
    # Length-weighted coverage of each positive layer
    pos_layer_cov = {}
    for lid, _ in pos_lid_cnt.most_common(10):
        m_l = attrs["layer_id"] == lid
        tot_l = float(length[m_l].sum())
        pos_l = float(length[m_l & lab_bool].sum())
        if tot_l > 0 and 0 <= lid < len(lnames):
            pos_layer_cov[lnames[lid]] = [round(pos_l, 1), round(tot_l, 1), round(pos_l / tot_l, 3)]

    fp = _endpoint_fp(segs, length, min_len=20.0)

    tmp_npz = out_dir / f"{stem}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        label=label,
        line_cls=line_cls,
        length=length.astype(np.float32),
        segments=segs.seg.astype(np.float32),
        shape_offsets=segs.shape_offsets,
        **attrs,
    )
    tmp_npz.replace(npz_path)

    norm_full = re.sub(r"\s+", " ", full_txt).strip()
    norm_tb = re.sub(r"\s+", " ", tb_txt).strip()

    meta = {
        "stem": stem,
        "file": job["file"],
        "pdf_sha256": job["pdf_sha256"],
        "page": pno,
        "status": job["status"],
        "parity_ok": True,
        "drawing_count": dc,
        "n_shapes": n,
        "strokes_labeled_json": int(job["strokes_labeled"]),
        "true_shapes": int(lab_bool.sum()),
        "true_length_pt": round(float(length[lab_bool].sum()), 1),
        "other_length_pt": round(float(length[~lab_bool].sum()), 1),
        "page_size": [round(w, 2), round(h, 2)],
        "rotation": rot,
        "line_cls_counts": cls_counts,
        "n_line_classes": len(cls_counts),
        "layer_names": lnames,
        "pos_layers": pos_layers,
        "pos_layer_cov": pos_layer_cov,
        "title_text": norm_tb[:1500],
        "page_text_sample": norm_full[:2500],
        "fp_len": len(fp),
        "fp": fp[:25000],
        "elapsed": round(time.time() - t0, 2),
    }
    tmp_meta = out_dir / f"{stem}.meta.tmp.json"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)

    del payload, shapes, segs, attrs
    gc.collect()
    meta["_cached"] = False
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "datasets" / "viewer_plumbing38_20261215")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    lv_path = args.src / "labels_vector" / "Line vector.json"
    pdf_dir = args.src / "pdfs"
    out_dir = args.src / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)

    lv = json.loads(lv_path.read_text(encoding="utf-8"))
    cls_map = {c["name"]: int(c["index"]) for c in lv["classes"]}

    jobs = []
    skipped_status = Counter()
    skipped_zero = 0
    for pg in lv["pages"]:
        st = pg.get("status")
        if st not in ("completed", "submitted"):
            skipped_status[st] += 1
            continue
        if int(pg.get("strokes_labeled") or 0) <= 0:
            skipped_zero += 1
            continue
        fn = pg["file"]
        pdf_p = pdf_dir / fn
        assert pdf_p.exists(), f"Missing PDF: {pdf_p}"
        stem = _stem_of(fn, pg["pdf_sha256"], int(pg["page"]))
        jobs.append({
            "stem": stem,
            "file": fn,
            "pdf_path": str(pdf_p),
            "pdf_sha256": pg["pdf_sha256"],
            "page": int(pg["page"]),
            "status": st,
            "drawing_count": int(pg["drawing_count"]),
            "strokes_labeled": int(pg["strokes_labeled"]),
            "strokes": pg.get("strokes") or {},
            "cls_map": cls_map,
            "out_dir": str(out_dir),
        })

    if args.limit > 0:
        jobs = jobs[: args.limit]

    # Sort largest drawing_count first so multi-core scheduling finishes evenly
    jobs.sort(key=lambda j: -j["drawing_count"])
    print(
        f"[extract] {len(jobs)} positive pages (completed+submitted) | skipped status={dict(skipped_status)}, zero_lbl={skipped_zero} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    results = []
    mismatches = []
    cached = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_extract_one, j): j["stem"] for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if res.get("_cached"):
                cached += 1
            if not res.get("parity_ok"):
                mismatches.append(res)
                print(f"  [PARITY MISMATCH] {res}", flush=True)
            if i % 50 == 0 or i == len(jobs):
                dt = time.time() - t0
                rate = i / max(dt, 1e-6)
                eta = (len(jobs) - i) / max(rate, 1e-6)
                print(
                    f"  [{i:4d}/{len(jobs)}] cached={cached} mismatches={len(mismatches)} elapsed={dt:.1f}s eta={eta:.0f}s",
                    flush=True,
                )

    results.sort(key=lambda r: r["stem"])
    # Save compact index (without full fp list; fp stays in per-page .meta.json)
    summary_rows = [{k: v for k, v in r.items() if k not in ("fp", "_cached")} for r in results]
    (out_dir / "index_summary.json").write_text(
        json.dumps(
            {
                "total": len(results),
                "parity_ok": sum(1 for r in results if r.get("parity_ok")),
                "parity_mismatches": mismatches,
                "pages": summary_rows,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"\n[DONE] extracted={len(results)}, parity_ok={sum(1 for r in results if r.get('parity_ok'))}, "
        f"mismatches={len(mismatches)}, elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
