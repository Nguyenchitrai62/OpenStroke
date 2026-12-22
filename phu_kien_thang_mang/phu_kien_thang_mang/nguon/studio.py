"""Đọc trang đã gán nhãn trong PDF Vector AI Studio. Chỉ chạy trên máy có Studio; không gửi kèm khi đóng gói.

Thư mục Studio: biến môi trường PDF_VECTOR_AI, mặc định f:/VECTORLABELS/pdf_vector_ai.
Chỉ đọc, không ghi gì vào workspace của Studio.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

from ..hinh_hoc import doan_va_net

STUDIO = os.environ.get("PDF_VECTOR_AI", "f:/VECTORLABELS/pdf_vector_ai")


def _store():
    if STUDIO not in sys.path:
        sys.path.insert(0, STUDIO)
    from backend import store  # type: ignore
    return store


def doc_trang(doc_id: str, du_an: str = "ele", lop: int = 0) -> dict:
    """Trả về dict(doan=N x 4, net=mã nét (số dòng trong bảng vector Studio), pdf, trang từ 1).
    lop 0 = cable_tray của dự án ele."""
    store = _store()
    doc = store.load_dataset(du_an, doc_id)
    t = doc["t"]
    cls = np.asarray(t["cls"]).astype(int)
    idx = np.flatnonzero(cls == lop)
    S, net = doan_va_net(np.asarray(t["pts"], float)[idx], np.asarray(t["type"])[idx], ma=idx)
    return dict(doan=S, net=net, pdf=_tim_pdf(store, doc["source_pdf"]), trang=int(doc["page_number"]))


def _tim_pdf(store, src: str) -> str:
    p = str(store.ws_abs(src))
    if os.path.exists(p):
        return p
    ten = Path(p.replace("\\", "/"))               # nhãn cũ trỏ đường dẫn cũ: tìm theo thư mục + tên file
    hit = [h for h in glob.glob(f"{STUDIO}/workspace/pdfs/**/{ten.name}", recursive=True)
           if Path(h).parent.name.lower() == ten.parent.name.lower()]
    return hit[0] if hit else p
