"""The model's choice through AI_Takeoff's HVAC geometry logic, for the test app. Run with AI_Takeoff's Python: that logic and the PDF text reader
use PyMuPDF (AGPL), which the OpenStroke package never imports. No model and no HTTP call. Text comes from the PDF only, so scanned or OCR-only labels are missed.

    <python> tools/run_hvac_logic.py <payload.json.gz> <choice.json> <file.pdf> <page> <out.json>

``choice.json``: {"layers": [...], "stray": [shape indices]}, from ``openstroke.postprocess.hvac_input``; or {"selected": [shape indices],
"how": "one" | "style" | "real"} (app/hvac_app.py): only those strokes, all on one layer, on layer_1 (colour + width) or on their own PDF layer.
"""

import gzip
import json
import sys
from pathlib import Path

MASK_LAYER = "__MASK__"  # openstroke.postprocess.MASK_LAYER


def pdf_text(pdf: str, page_number: int) -> dict | None:
    """Vector text in the payload's frame: ``get_text`` answers in unrotated space, the payload in display space."""

    import fitz

    texts, boxes = [], []
    with fitz.open(pdf) as d:
        page = d[page_number - 1]
        rot = page.rotation_matrix
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    t = (span.get("text") or "").strip()
                    if t:
                        r = fitz.Rect(span["bbox"]) * rot
                        r.normalize()
                        texts.append(t)
                        boxes.append([r.x0, r.y0, r.x1, r.y1])
    return {"rec_texts": texts, "rec_boxes": boxes, "textline_orientation_angles": [0] * len(texts), "list_seqno": []} if texts else None


def _run_enrich(payload_file, objects_file, pdf, page, out_file):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from openstroke.hvac_enrich import enrich_hvac_with_extract_hvac

    raw = Path(payload_file).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    try:
        import orjson

        pay = orjson.loads(raw)
    except ImportError:
        pay = json.loads(raw)
    spec = json.loads(Path(objects_file).read_text(encoding="utf-8"))
    objs = spec["objects"] if isinstance(spec, dict) else list(spec)
    meta = pay.get("document_metadata") or {}
    text = pdf_text(pdf, int(page))
    ocr = spec.get("ocr") if isinstance(spec, dict) else None
    symbols = spec.get("symbol_detections") if isinstance(spec, dict) else None
    overrides = spec.get("config_overrides") if isinstance(spec, dict) else None
    res = enrich_hvac_with_extract_hvac(
        objs,
        list(pay["shapes"]),
        ocr=ocr,
        vector_text=text,
        symbol_detections=symbols,
        page_width=meta.get("page_width"),
        page_height=meta.get("page_height"),
        page_number=int(page),
        config_overrides=overrides,
    )
    out_objs = []
    for o in res.get("detected_shapes") or []:
        rec = {
            "shape_name": o.get("shape_name"),
            "vertices": o.get("vertices"),
            "pipe_id": o.get("pipe_id"),
            "connectors": o.get("connectors") or [],
            "DN": o.get("DN") or [],
            "EI": o.get("EI") or [],
        }
        if o.get("refined"):
            rec["refined"] = o["refined"]
        if o.get("score") is not None:
            rec["score"] = o["score"]
        if o.get("quantity") is not None:
            rec["quantity"] = o["quantity"]
        if o.get("text_fitting") is not None:
            rec["text_fitting"] = o["text_fitting"]
        out_objs.append(rec)
    Path(out_file).write_text(
        json.dumps({
            "objects": out_objs,
            "scale_k": res.get("scale_k"),
            "texts": len(text["rec_texts"]) if text else 0,
            "text_result": res.get("text_result"),
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"objects": len(out_objs), "scale_k": res.get("scale_k"), "texts": len(text["rec_texts"]) if text else 0}))


def main(*argv):
    try:
        from extract_payload import _disable_ecoqos

        _disable_ecoqos()
    except Exception:
        pass
    if argv and argv[0] == "enrich":
        return _run_enrich(*argv[1:6])
    payload_file, choice_file, pdf, page, out_file = argv[:5]
    from extract_hvac.detection import run_detection

    raw = Path(payload_file).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    try:
        import orjson

        pay = orjson.loads(raw)
    except ImportError:
        pay = json.loads(raw)
    choice = json.loads(Path(choice_file).read_text(encoding="utf-8"))
    drawings = list(pay["shapes"])
    if "selected" in choice:  # HVAC app (OpenStroke28): only the strokes the model picked, on their own layer ("real") or on one ("one")
        sel = set(int(i) for i in choice["selected"])
        how = choice.get("how")

        def lay(s):  # "one": a single layer; "style" (layer_1): one layer per stroke colour + width; "real": the PDF's own layer
            if how == "one":
                return MASK_LAYER
            if how == "style":
                c = s.get("color") or [0, 0, 0]
                return "S|" + ",".join(f"{float(v):.2f}" for v in list(c)[:3]) + f"|w{float(s.get('width') or 0):.2f}"
            return s.get("layer")
        drawings = [dict(s, layer=lay(s)) if i in sel else dict(s, layer="__OFF__") for i, s in enumerate(drawings)]
        layers = sorted({str(d.get("layer") or "") for i, d in enumerate(drawings) if i in sel})
        choice = {"layers": [n for n in layers if n and n != MASK_LAYER], "stray": []}
    for i in choice["stray"]:
        drawings[i] = dict(drawings[i], layer=MASK_LAYER)
    meta = pay.get("document_metadata") or {}
    area = float(meta.get("page_width") or 0) * float(meta.get("page_height") or 0) or None
    text = pdf_text(pdf, int(page))
    out = run_detection({"drawings": drawings, "layers": [*choice["layers"], MASK_LAYER], "page_area": area, **({"vector_text": text} if text else {})})
    objects = [{"shape_name": o.get("shape_name"), "vertices": o.get("vertices")} for o in out.detected_shapes]
    Path(out_file).write_text(json.dumps({"objects": objects, "texts": len(text["rec_texts"]) if text else 0}), encoding="utf-8")
    print(json.dumps({"objects": len(objects)}))


if __name__ == "__main__":
    main(*sys.argv[1:])
