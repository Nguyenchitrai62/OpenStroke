"""Relabel package for Viewer pages (user 2026-11-23: an outside agent relabels, Claude checks, the user reviews in AI_Takeoff).

For each page: the PDF (Viewer export chunk) and its page number, the current Viewer labels in AI_Takeoff's ground-truth import format
(``name`` + ``pages[].objects[]`` with ``shape_name`` / ``kind`` / ``group`` / ``vertices`` in display_top_left PDF points), a picture of those
labels over the page's strokes, and the model's error picture when one exists. Plus BRIEF.md: the labelling rules and the output format.

    py -3.12 tools/make_relabel_package.py <out dir> <data dir (e12)> <score pack> <viewer exports dir> [errors dir] [stem ...]
Default stems: the eight Viewer val pages of e12. Labels are read only; nothing is written to the Viewer or AI_Takeoff.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

CLASSES = ("Duct", "Elbow", "Elbow vuông", "Reducer", "Chân rẽ", "Tee")
COLOR = {"Duct": "#00C853", "Elbow": "#FF6D00", "Elbow vuông": "#D500F9", "Reducer": "#2979FF", "Chân rẽ": "#FFD600", "Tee": "#FF1744"}


def general(name: str) -> str:
    n = (name or "").strip()
    if n.startswith("Reducer") or "Reducer" in n:
        return "Reducer"
    if n.startswith("Chân rẽ"):
        return "Chân rẽ"
    if n.startswith("Elbow vuông"):
        return "Elbow vuông"
    if n.startswith("Elbow"):
        return "Elbow"
    return n


def overlay(seg: np.ndarray, objects: list[dict], title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    w = float(seg[:, [0, 2]].max() - seg[:, [0, 2]].min())
    h = float(seg[:, [1, 3]].max() - seg[:, [1, 3]].min())
    fig, ax = plt.subplots(figsize=(24, 24 * h / max(w, 1)), dpi=110)
    ax.add_collection(LineCollection(seg.reshape(-1, 2, 2), colors=[(0.5, 0.5, 0.5, 0.35)], linewidths=0.3))
    for o in objects:
        v = np.asarray(o["vertices"], float)
        if len(v) >= 3:
            ax.add_patch(Polygon(v, closed=True, fill=False, edgecolor=COLOR.get(o["shape_name"], "black"), linewidth=1.2))
    ax.set_xlim(seg[:, [0, 2]].min(), seg[:, [0, 2]].max())
    ax.set_ylim(seg[:, [1, 3]].max(), seg[:, [1, 3]].min())
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title + "  |  " + "  ".join(f"{c}: {COLOR[c]}" for c in CLASSES), fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


BRIEF = """# Gán nhãn lại trang Viewer HVAC (bản cho agent gán nhãn)

Mục tiêu: mỗi trang có **đủ mọi đối tượng ống gió** đúng 6 lớp, để dùng làm GT. Nhãn Viewer hiện tại thiếu nhiều ống (ví dụ ống chính lớn) và có chỗ
gán cả thiết bị như ống. Kiểm tra từng trang, thêm đối tượng còn thiếu, xoá đối tượng sai, sửa lớp sai.

## Quy tắc

1. Chỉ 6 lớp, đúng chính tả: `Duct`, `Elbow`, `Elbow vuông`, `Reducer`, `Chân rẽ`, `Tee`.
   - `Duct`: đoạn ống gió thẳng giữa hai phụ kiện / hai đầu; ống dài bị cắt bởi phụ kiện thành nhiều Duct.
   - `Elbow`: co cong; `Elbow vuông`: co vuông góc (có cánh hướng / góc nhọn); `Reducer`: côn thu (mọi kiểu); `Chân rẽ`: nhánh rẽ; `Tee`: chạc ba.
2. **Không** gán: thiết bị (FCU, AHU, quạt, hộp gió, VAV), miệng gió / cửa gió / louver, ống mềm, ống nước, ký hiệu, chữ, đường kích thước,
   tường / cột / nội thất, khung tên.
3. Mỗi đối tượng là một đa giác bao sát **hai vách** của đoạn ống (4 đỉnh cho Duct thẳng; nhiều đỉnh cho Elbow theo cung). Toạ độ là điểm PDF
   (pt) trong hệ hiển thị của trang (`display_top_left`: gốc góc trên trái, trục y hướng xuống), cùng hệ với file nhãn hiện tại.
4. Ống liền nhau: chia tại chỗ đổi kích thước / phụ kiện như GT hiện có; không gộp hai đoạn khác kích thước thành một Duct.
5. Nếu không chắc một nét có phải ống gió không, **đừng gán**, ghi vào `notes`.

## Đầu vào mỗi trang (`<stem>/`)

- `page.pdf` + `page_number` trong `info.json`: trang cần gán (số trang tính trong file PDF này).
- `viewer_labels.json`: nhãn hiện tại, đúng định dạng đầu ra (sửa trực tiếp trên bản sao).
- `viewer_labels.png`: nhãn hiện tại vẽ chồng lên nét (màu theo lớp).
- `model_errors.png` (nếu có): model hiện tại; **đỏ = model gọi là ống mà nhãn không có** (rất có thể là ống bị thiếu nhãn), **xanh dương = nhãn
  có mà model không chọn** (kiểm tra xem có phải thiết bị gán nhầm không).

## Đầu ra

Ghi `<stem>/relabel.json`, cùng cấu trúc `viewer_labels.json`:

```json
{"name": "relabel", "note": "...", "pages": [{"page_number": N, "objects": [
  {"shape_name": "Duct", "kind": "polygon", "group": "primary", "coordinate_system": "display_top_left",
   "vertices": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
]}], "notes": ["chỗ không chắc ..."]}
```

Không sửa `viewer_labels.json` gốc và không đổi `page_number`.
"""


def main(out, data, pack, exports, errors=None, *stems):
    out, data, pack, exports = Path(out), Path(data), Path(pack), Path(exports)
    errors = Path(errors) if errors else None
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    recs = {r["stem"]: r for r in man["records"] if r.get("status") == "ok"}
    if not stems:
        stems = [s for s, r in recs.items() if s.startswith("vw_") and r.get("split") == "val"]
    pdfs = {p.name: p for p in exports.rglob("*.pdf")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    for st in stems:
        r = recs[st]
        d = out / st
        d.mkdir(exist_ok=True)
        src = pdfs.get(r["filename"])
        if src is None:
            print(f"{st}: PDF {r['filename']} not found under {exports}")
        else:
            shutil.copy2(src, d / "page.pdf")
        objs = json.loads((pack / "gt" / f"{st}.json").read_text(encoding="utf-8"))
        objs = [{"shape_name": general(o.get("shape_name")), "kind": "polygon", "group": "primary", "coordinate_system": "display_top_left",
                 "vertices": [[round(float(x), 2), round(float(y), 2)] for x, y in o["vertices"]]}
                for o in objs if general(o.get("shape_name")) in CLASSES and len(o.get("vertices") or []) >= 3]
        payload = {"name": "viewer_v1", "note": f"Viewer labels as used in e12 ({st})", "pages": [{"page_number": int(r["page_number"]),
                                                                                                  "objects": objs}]}
        (d / "viewer_labels.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "info.json").write_text(json.dumps({"stem": st, "pdf": r["filename"], "page_number": int(r["page_number"]),
                                                 "document_sha256": r["document_sha256"]}, ensure_ascii=False, indent=1), encoding="utf-8")
        with np.load(data / r["npz"]) as z:
            seg = z["segments"]
        overlay(seg, objs, f"{st} current Viewer labels ({len(objs)} objects)", d / "viewer_labels.png")
        if errors and (errors / f"{st}.png").exists():
            shutil.copy2(errors / f"{st}.png", d / "model_errors.png")
        print(f"{st}: {len(objs)} objects, pdf {'ok' if src else 'MISSING'}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
