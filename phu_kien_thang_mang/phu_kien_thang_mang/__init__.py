"""Đếm phụ kiện thang máng cáp (co, tee, chữ thập, côn thu) từ nét vector của bản vẽ.

Đầu vào: các đoạn thẳng vách thang máng của MỘT trang, mảng N x 4 [x0, y0, x1, y1] (pt).
Module không tự biết nét nào là thang máng: phải lọc trước (theo layer, màu, hoặc nhãn của model).

    import phu_kien_thang_mang as pk
    S = pk.nguon.pdf.doc_doan("ban_ve.pdf", trang=3, layer="E-TRAY")
    kq = pk.dem_phu_kien(S)
    print(kq.dem())            # {'co': 11, 'tee': 4, 'con_thu': 0, 'can_xem': 2}

Muốn biết nét nào thuộc phụ kiện nào: truyền thêm mã nét của từng đoạn.

    S, net = pk.nguon.pdf.doc_doan("ban_ve.pdf", 3, layer="E-TRAY", tra_net=True)   # mã = số thứ tự drawing
    kq = pk.dem_phu_kien(S, net=net)
    kq.nut[0].vung, kq.nut[0].net      # đa giác vùng, mã nét của phụ kiện
    kq.nhan_net()                      # {mã nét: ("co", số thứ tự nút), ...}

Các bước (mỗi bước một file):
    hinh_hoc.py   ghép 2 vách song song thành dải, gom dải cùng trục
    tuyen.py      dải -> đoạn tuyến (đường tim + bề rộng)
    nut.py        tìm chỗ các đoạn gặp nhau, đếm số nhánh
    phan_loai.py  số nhánh -> tên phụ kiện (luật đã chốt với BA)
    vung.py       khoanh vùng phụ kiện, tìm nét nằm trong vùng
    chu.py        (khung) dùng text kích thước / cao độ / "2 lớp"
    nguong.py     mọi ngưỡng
"""
from __future__ import annotations

import numpy as np

from . import chu, nguon, nguong  # noqa: F401
from . import vung as _vung
from .hinh_hoc import doan_tu_net, doan_va_net, gom_dai
from .ket_qua import LOAI_DEM, KetQua, Nut, ten_hien
from .nut import tim_nut
from . import phan_loai as _pl
from .tuyen import doan_tuyen

__version__ = "0.1.0"
__all__ = ["dem_phu_kien", "doan_tu_net", "doan_va_net", "KetQua", "Nut", "LOAI_DEM", "ten_hien"]


KHONG_VUNG = ("dau_tuyen", "noi_thang")


def dem_phu_kien(S, net=None, he_so_lop: int = 1) -> KetQua:
    """S: đoạn thẳng vách thang máng N x 4 (pt).
    net: mã nét của từng đoạn (tuỳ chọn); có thì mỗi phụ kiện kèm danh sách nét của nó.
    he_so_lop: 2 nếu thang 2 lớp."""
    S = np.asarray(S, float).reshape(-1, 4)
    if net is not None:
        net = np.asarray(net, int)
        if len(net) != len(S):
            raise ValueError(f"net có {len(net)} mã, S có {len(S)} đoạn")
        dai_net = _vung.do_dai_net(S, net)
    W, nhom = gom_dai(S) if len(S) >= 2 else ([], [])
    if not nhom:
        return KetQua(rong_trang=W, he_so_lop=he_so_lop)
    R = doan_tuyen(nhom, S)
    nut, cat, so_dai = tim_nut(R)
    out = []
    for n in nut:
        loai, kieu, goc, gc = _pl.phan_loai(n)
        o = Nut(loai, kieu, round(float(n["xy"][0]), 1), round(float(n["xy"][1]), 1), len(n["huong"]),
                n["hong"], goc, [round(d, 2) for d in n["rong"]], round(n["r"], 2), gc)
        if loai not in KHONG_VUNG:
            poly = _vung.vung_nut(n)
            if poly is not None and len(poly) >= 3:
                o.vung = np.round(poly, 2).tolist()
                if net is not None:
                    o.net, o.net_dinh = _vung.net_trong_vung(S, net, poly, dai_net)
        out.append(o)
    for c in cat:
        loai, kieu, goc, gc = _pl.phan_loai_cat_qua(c)
        out.append(Nut(loai, kieu, round(float(c["xy"][0]), 1), round(float(c["xy"][1]), 1), 4, 0, goc,
                       [round(float(d), 2) for d in c["rong"]], round(float(c["r"]), 2), gc))
    _danh_dau_khu_day(out)
    return KetQua(nut=out, rong_trang=W, so_doan_tuyen=so_dai, he_so_lop=he_so_lop)


def _danh_dau_khu_day(out: list[Nut], lien=None) -> None:
    """Phụ kiện có >= KHU_DAY_SO phụ kiện khác sát bên (2,5 x tổng bán kính): khu tủ điện / bó tuyến -> cần xem.
    lien: tập cặp (id(nút), id(nút)) nối nhau trên cùng tuyến (vd tê kẹp 2 côn thu): không tính là sát bên."""
    pk = [n for n in out if n.loai in LOAI_DEM or n.loai == "can_xem"]
    if len(pk) < 3:
        return
    P = np.array([[n.x, n.y] for n in pk])
    r = np.array([n.r for n in pk])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    gan = (D <= nguong.KHU_DAY_BAN_KINH * (r[:, None] + r[None, :])) & ~np.eye(len(pk), dtype=bool)
    if lien:
        for a, na in enumerate(pk):
            for b, nb in enumerate(pk):
                if (id(na), id(nb)) in lien:
                    gan[a, b] = False
    for n, k in zip(pk, gan.sum(1)):
        if k >= nguong.KHU_DAY_SO and n.loai != "can_xem":
            n.khu_day = True
            n.ghi_chu = (n.ghi_chu + "; " if n.ghi_chu else "") + "khu dày"
