"""Đọc nét vector từ file PDF bằng PyMuPDF (pip install pymupdf). Toạ độ: pt, đã xoay theo trang như khi xem."""
from __future__ import annotations

import numpy as np


def _mo(path):
    import fitz  # PyMuPDF
    return fitz.open(path)


def danh_sach_layer(path: str, trang: int) -> dict[str, int]:
    """Tên layer (OCG) trên trang -> số drawing. trang tính từ 1. Dùng để chọn layer thang máng."""
    with _mo(path) as pdf:
        out: dict[str, int] = {}
        for d in pdf[trang - 1].get_drawings():
            k = d.get("layer") or ""
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def doc_doan(path: str, trang: int, layer: str | list[str] | None = None,
             mau: tuple[float, float, float] | None = None, sai_mau: float = 0.02, tra_net: bool = False,
             don_vi: str = "drawing"):
    """Đoạn thẳng N x 4 của các nét trên trang (tính từ 1), lọc theo tên layer và/hoặc màu nét (RGB 0..1).

    tra_net=True: trả (S, net), net = mã nét của từng đoạn:
      don_vi="drawing": số thứ tự drawing trong page.get_drawings() (1 drawing có thể gồm nhiều nét);
      don_vi="item": số thứ tự từng nét con (l / c / re / qu) theo thứ tự đọc, như bảng vector của Studio.
    Không lọc gì thì lấy cả trang (chỉ để thử, kết quả sẽ nhiễu)."""
    lay = {layer} if isinstance(layer, str) else set(layer or [])
    with _mo(path) as pdf:
        pg = pdf[trang - 1]
        M = pg.rotation_matrix
        if don_vi not in ("drawing", "item"):
            raise ValueError("don_vi phải là 'drawing' hoặc 'item'")
        S, net = [], []
        k_item = -1
        for di, d in enumerate(pg.get_drawings()):
            bo = bool(lay) and (d.get("layer") or "") not in lay
            if mau is not None and not bo:
                c = d.get("color")
                bo = c is None or max(abs(x - y) for x, y in zip(c[:3], mau)) > sai_mau
            if bo:                                          # vẫn đếm item để mã item giữ đúng thứ tự cả trang
                k_item += len(d["items"])
                continue
            for it in d["items"]:
                op = it[0]
                k_item += 1
                if op == "l":
                    q = [it[1], it[2]]
                elif op == "c":
                    q = [it[1], it[4]]                     # đường cong: lấy dây cung
                elif op == "re":
                    r = it[1]
                    q = [r.tl, r.tr, r.br, r.bl, r.tl]
                elif op == "qu":
                    u = it[1]
                    q = [u.ul, u.ur, u.lr, u.ll, u.ul]
                else:
                    continue
                q = [p * M for p in q]
                S.extend([q[i].x, q[i].y, q[i + 1].x, q[i + 1].y] for i in range(len(q) - 1))
                net += [di if don_vi == "drawing" else k_item] * (len(q) - 1)
    S = np.asarray(S, float).reshape(-1, 4)
    return (S, np.asarray(net, int)) if tra_net else S


def doc_chu(path: str, trang: int) -> list[tuple[float, float, str]]:
    """Chữ trên trang: (x, y tâm từ, text). Dùng cho chu.py."""
    import fitz
    with _mo(path) as pdf:
        pg = pdf[trang - 1]
        M = pg.rotation_matrix
        out = []
        for w in pg.get_text("words"):
            p = fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) * M
            out.append((p.x, p.y, w[4]))
    return out
