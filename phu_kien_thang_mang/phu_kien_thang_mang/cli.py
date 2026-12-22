"""Dòng lệnh.

    python -m phu_kien_thang_mang layer  ban_ve.pdf 3                      # xem tên layer trên trang 3
    python -m phu_kien_thang_mang pdf    ban_ve.pdf 3 --layer E-TRAY [--anh kiem_tra.png] [--json kq.json]
    python -m phu_kien_thang_mang studio DEV_251_300_V39_p25 [--anh ...]  # chỉ trên máy có Studio
"""
from __future__ import annotations

import argparse
import json
import sys

from . import dem_phu_kien
from .nguon import pdf as nguon_pdf


def _in(kq, args, pdf, trang, S, net):
    d = kq.dem()
    print("Phụ kiện:", ", ".join(f"{k} {v}" for k, v in d.items()))
    print("Co theo góc:", kq.dem_co_theo_goc())
    print("Chi tiết:", kq.dem_chi_tiet())
    pk_ = [n for n in kq.nut if n.loai in ("co", "tee", "con_thu")]
    print(f"Nét của phụ kiện: {sum(len(n.net) for n in pk_)}; phụ kiện có nét dính: {sum(bool(n.net_dinh) for n in pk_)}/{len(pk_)}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(kq.to_dict(), f, ensure_ascii=False, indent=1)
        print("Ghi", args.json)
    if args.anh:
        from .ve import ve
        print("Ảnh", ve(kq, pdf, trang, S, args.anh, net=net))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="phu_kien_thang_mang", description="Đếm phụ kiện thang máng cáp")
    sub = ap.add_subparsers(dest="lenh", required=True)
    a = sub.add_parser("layer", help="liệt kê layer trên trang")
    a.add_argument("pdf"); a.add_argument("trang", type=int)
    for ten in ("pdf", "studio"):
        b = sub.add_parser(ten)
        if ten == "pdf":
            b.add_argument("pdf"); b.add_argument("trang", type=int)
            b.add_argument("--layer", action="append", help="tên layer thang máng (lặp lại được)")
            b.add_argument("--mau", help="màu nét R,G,B (0..1)")
            b.add_argument("--don-vi", default="drawing", choices=["drawing", "item"], help="mã nét theo drawing hay từng nét con")
        else:
            b.add_argument("doc_id"); b.add_argument("--du-an", default="ele")
        b.add_argument("--lop", type=int, default=1, help="2 nếu thang 2 lớp")
        b.add_argument("--anh"); b.add_argument("--json")
    args = ap.parse_args(argv)

    if args.lenh == "layer":
        for k, v in nguon_pdf.danh_sach_layer(args.pdf, args.trang).items():
            print(f"{v:6d}  {k or '(không layer)'}")
        return
    if args.lenh == "pdf":
        mau = tuple(float(x) for x in args.mau.split(",")) if args.mau else None
        S, net = nguon_pdf.doc_doan(args.pdf, args.trang, layer=args.layer, mau=mau, tra_net=True, don_vi=args.don_vi)
        pdf, trang = args.pdf, args.trang
    else:
        from .nguon import studio
        r = studio.doc_trang(args.doc_id, args.du_an)
        S, net, pdf, trang = r["doan"], r["net"], r["pdf"], r["trang"]
    print(f"{len(S)} đoạn, {len(set(net.tolist()))} nét")
    kq = dem_phu_kien(S, net=net, he_so_lop=args.lop)
    _in(kq, args, pdf, trang, S, net)
