"""Vẽ nút lên ảnh trang PDF để kiểm tra bằng mắt (pip install pymupdf pillow)."""
from __future__ import annotations

import numpy as np

from .ket_qua import KetQua, ten_hien

MAU = {"co": (0, 120, 255), "tee": (230, 0, 160), "chu_thap": (0, 160, 0), "con_thu": (255, 140, 0),
       "di_tren_di_duoi": (120, 0, 255), "can_xem": (220, 0, 0), "noi_thang": (150, 150, 150)}
CHU = {"co": "co", "tee": "tee", "chu_thap": "+", "con_thu": "con", "di_tren_di_duoi": "tren/duoi", "can_xem": "?"}


def ve(kq: KetQua, pdf: str, trang: int, S, out_png: str, khung=None, rong_anh: int = 1600,
       hien_noi_thang: bool = False, net=None) -> str:
    """khung: (x0, y0, x1, y1) pt; mặc định ôm hết nét thang máng.
    net: mã nét từng đoạn; có thì tô nét của phụ kiện màu xanh dương, nét dính màu cam. Vùng phụ kiện: viền xanh lá."""
    import fitz
    from PIL import Image, ImageDraw, ImageFont

    S = np.asarray(S, float).reshape(-1, 4)
    if khung is None:
        khung = (S[:, [0, 2]].min() - 30, S[:, [1, 3]].min() - 30, S[:, [0, 2]].max() + 30, S[:, [1, 3]].max() + 30)
    x0, y0, x1, y1 = khung
    sc = rong_anh / (x1 - x0)
    with fitz.open(pdf) as d:
        pg = d[trang - 1]
        pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), clip=fitz.Rect(x0, y0, x1, y1), alpha=False)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    im = Image.blend(im, Image.new("RGB", im.size, "white"), 0.6)
    dr = ImageDraw.Draw(im)
    cua_pk = {m for n in kq.nut for m in n.net}
    dinh = {m for n in kq.nut for m in n.net_dinh} - cua_pk
    T = lambda x, y: ((x - x0) * sc, (y - y0) * sc)  # noqa: E731
    for k, s in enumerate(S):
        m = None if net is None else int(net[k])
        c, w = ((0, 90, 255), 2) if m in cua_pk else ((255, 140, 0), 2) if m in dinh else ((230, 40, 40), 1)
        dr.line([T(s[0], s[1]), T(s[2], s[3])], fill=c, width=w)
    for n in kq.nut:
        if n.vung and n.loai not in ("dau_tuyen", "noi_thang"):
            dr.polygon([T(x, y) for x, y in n.vung], outline=(0, 170, 0), width=2)
    try:
        ft = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        ft = None
    for n in kq.nut:
        if n.loai == "dau_tuyen" or (n.loai == "noi_thang" and not hien_noi_thang):
            continue
        x, y = (n.x - x0) * sc, (n.y - y0) * sc
        if not (0 <= x < im.width and 0 <= y < im.height):
            continue
        c = (220, 0, 0) if n.khu_day else MAU.get(n.loai, (0, 0, 0))
        r_ = max(6, n.r * sc * 0.8)
        dr.ellipse([x - r_, y - r_, x + r_, y + r_], outline=c, width=3)
        lab = CHU.get(n.loai, "")
        if n.loai == "co" and n.goc:
            lab += f"{n.goc:.0f}"
        if n.khu_day:
            lab += "?"
        if lab:
            dr.text((x + r_ + 2, y - r_ - 2), lab, fill=c, font=ft)
    im.save(out_png)
    return out_png


def ve_o(kq: KetQua, pdf: str, trang: int, S, out_png: str, net=None, chi_loai=("co", "tee", "con_thu", "can_xem"),
         o: int = 360, cot: int = 5, toi_da: int = 60, zoom: float = 2.2) -> str:
    """Bảng ảnh phóng to: mỗi phụ kiện một ô (o x o px), ghi số thứ tự nút + loại + góc.
    zoom: khung mỗi ô = zoom x nửa kích thước vùng phụ kiện quanh nút (tối thiểu 12 pt mỗi phía)."""
    import fitz
    from PIL import Image, ImageDraw, ImageFont

    S = np.asarray(S, float).reshape(-1, 4)
    ds = [(i, n) for i, n in enumerate(kq.nut) if n.loai in chi_loai][:toi_da]
    if not ds:
        Image.new("RGB", (o, 40), "white").save(out_png)
        return out_png
    try:
        ft = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        ft = None
    cua_pk = {m for n in kq.nut for m in n.net}
    dinh = {m for n in kq.nut for m in n.net_dinh} - cua_pk
    hang = (len(ds) + cot - 1) // cot
    sheet = Image.new("RGB", (cot * (o + 6), hang * (o + 6)), (40, 40, 40))
    with fitz.open(pdf) as d:
        pg = d[trang - 1]
        for k, (i, n) in enumerate(ds):
            if n.vung:
                V = np.array(n.vung)
                h = max(12.0, zoom * float(np.abs(V - [n.x, n.y]).max()))
            else:
                h = max(12.0, 3 * n.r)
            x0, y0 = n.x - h, n.y - h
            sc = o / (2 * h)
            pix = pg.get_pixmap(matrix=fitz.Matrix(sc, sc), clip=fitz.Rect(x0, y0, n.x + h, n.y + h), alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).resize((o, o))
            im = Image.blend(im, Image.new("RGB", im.size, "white"), 0.55)
            dr = ImageDraw.Draw(im)
            T = lambda x, y: ((x - x0) * sc, (y - y0) * sc)  # noqa: E731
            gan = (np.minimum(S[:, 0], S[:, 2]) < n.x + h) & (np.maximum(S[:, 0], S[:, 2]) > x0) \
                & (np.minimum(S[:, 1], S[:, 3]) < n.y + h) & (np.maximum(S[:, 1], S[:, 3]) > y0)
            for j in np.flatnonzero(gan):
                s = S[j]
                m = None if net is None else int(net[j])
                c, w = ((0, 90, 255), 3) if m in cua_pk else ((255, 140, 0), 3) if m in dinh else ((230, 40, 40), 2)
                dr.line([T(s[0], s[1]), T(s[2], s[3])], fill=c, width=w)
            if n.vung:
                dr.polygon([T(x, y) for x, y in n.vung], outline=(0, 170, 0), width=3)
            c = (220, 0, 0) if n.khu_day else MAU.get(n.loai, (0, 0, 0))
            nhan = ("? khu dày: " if n.khu_day else "") + f"#{i} {ten_hien(n)}"
            dr.rectangle([0, 0, o, 26], fill=(255, 255, 255))
            dr.text((6, 3), nhan, fill=c, font=ft)
            sheet.paste(im, ((k % cot) * (o + 6), (k // cot) * (o + 6)))
    sheet.save(out_png)
    return out_png
