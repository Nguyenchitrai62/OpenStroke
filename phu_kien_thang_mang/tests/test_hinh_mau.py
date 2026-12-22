"""Hình mẫu vẽ tay: mỗi ca một hình, kiểm tra tên phụ kiện. Chạy: python -m pytest tests  (hoặc python tests/test_hinh_mau.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import phu_kien_thang_mang as pk  # noqa: E402

R = 10.0  # bề rộng thang (pt)


def ngang(y, x0, x1):
    return [x0, y, x1, y]


def doc(x, y0, y1):
    return [x, y0, x, y1]


def dem(S):
    return pk.dem_phu_kien(S).dem()


def test_co_vuong():
    # tuyến ngang (0..100) rẽ lên ở x=100; vách ngoài chạy tới góc, vách trong dừng sớm
    S = [ngang(-5, 0, 105), ngang(5, 0, 95), doc(105, -5, 100), doc(95, 5, 100)]
    d = dem(S)
    assert d["co"] == 1 and d["tee"] == 0, d


def test_tee_vach_mo():
    # tuyến chính ngang 0..200, nhánh đi lên tại x=100, vách trên mở 95..105
    S = [ngang(-5, 0, 200), ngang(5, 0, 95), ngang(5, 105, 200), doc(95, 5, 100), doc(105, 5, 100)]
    d = dem(S)
    assert d["tee"] == 1 and d["co"] == 0, d


def test_tee_cam_vao_hong():
    # vách trên không mở: nhánh cắm vào hông tuyến chính, vẫn là tee
    S = [ngang(-5, 0, 200), ngang(5, 0, 200), doc(95, 5, 100), doc(105, 5, 100)]
    d = dem(S)
    assert d["tee"] == 1, d


def test_chu_thap():
    # 4 nhánh đều dừng tại nút
    S = [ngang(-5, -100, -5), ngang(5, -100, -5), ngang(-5, 5, 100), ngang(5, 5, 100),
         doc(-5, -100, -5), doc(5, -100, -5), doc(-5, 5, 100), doc(5, 5, 100)]
    kq = pk.dem_phu_kien(S)
    assert kq.dem()["tee"] == 1, kq.dem()
    assert [n.kieu for n in kq.nut if n.loai == "tee"] == ["tee_chu_thap"], kq.dem_chi_tiet()


def test_di_tren_di_duoi():
    # tuyến ngang chạy liền qua, tuyến dọc bị ngắt 2 bên: không phải chữ thập
    S = [ngang(-5, -100, 100), ngang(5, -100, 100),
         doc(-5, -100, -8), doc(5, -100, -8), doc(-5, 8, 100), doc(5, 8, 100)]
    kq = pk.dem_phu_kien(S)
    d = kq.dem()
    assert d["tee"] == 0, d
    assert any(n.loai == "di_tren_di_duoi" for n in kq.nut), kq.dem_chi_tiet()


def test_noi_thang_khong_dem():
    # 2 đoạn thẳng hàng cách nhau khe nhỏ, cùng bề rộng
    S = [ngang(-5, 0, 100), ngang(5, 0, 100), ngang(-5, 112, 200), ngang(5, 112, 200)]
    d = dem(S)
    assert sum(d.values()) == 0, d


def test_he_so_2_lop():
    S = [ngang(-5, 0, 105), ngang(5, 0, 95), doc(105, -5, 100), doc(95, 5, 100)]
    assert pk.dem_phu_kien(S, he_so_lop=2).dem()["co"] == 2


def test_vung_co_va_net():
    # co vát: 2 vách ngoài chạy liền vào góc (nét 0, 2), 2 vách trong dừng trước góc (nét 1, 3), nét vát 4 ở góc trong
    S = [ngang(-5, 0, 105), ngang(5, 0, 90), doc(105, -5, 100), doc(95, 10, 100), [90, 5, 95, 10]]
    net = [0, 1, 2, 3, 4]
    kq = pk.dem_phu_kien(S, net=net)
    co = [n for n in kq.nut if n.loai == "co"]
    assert len(co) == 1, kq.dem_chi_tiet()
    c = co[0]
    xs, ys = [p[0] for p in c.vung], [p[1] for p in c.vung]
    assert min(xs) <= 91 and max(xs) >= 105 and min(ys) <= -5 and max(ys) >= 9, c.vung   # ôm cả góc ngoài
    assert c.net == [4], c.net                      # nét vát nằm trọn trong vùng
    assert set(c.net_dinh) >= {0, 2}, c.net_dinh    # vách ngoài chạy liền: nét dính
    assert kq.nhan_net() == {4: ("co", kq.nut.index(c))}


def test_vung_tee_cam_hong():
    S = [ngang(-5, 0, 200), ngang(5, 0, 200), doc(95, 5, 100), doc(105, 5, 100), [95, 5, 105, 5.0]]
    kq = pk.dem_phu_kien(S, net=[0, 1, 2, 3, 4])
    t = [n for n in kq.nut if n.loai == "tee"][0]
    ys = [p[1] for p in t.vung]
    assert min(ys) <= -5 and max(ys) >= 5, t.vung   # phủ hết bề ngang ống chính quanh chỗ cắm
    assert 4 in t.net, t.net                        # nắp ở miệng nhánh


def test_net_sai_do_dai():
    try:
        pk.dem_phu_kien([ngang(-5, 0, 10)], net=[0, 1])
    except ValueError:
        return
    raise AssertionError("phải báo lỗi khi net khác số đoạn")


def test_tee_kem_con_thu():
    # tuyến chính đổi bề rộng 10 -> 6 ngay tại tee, nhánh đi xuống ở x=100
    S = [ngang(-5, 0, 92), ngang(5, 0, 92), ngang(-3, 108, 200), ngang(3, 108, 200), doc(95, 5, 100), doc(105, 5, 100)]
    kq = pk.dem_phu_kien(S)
    assert kq.dem()["tee"] == 1 and kq.dem()["co"] == 0, kq.dem_chi_tiet()
    assert any(n.kieu == "tee_kem_con_thu" for n in kq.nut), kq.dem_chi_tiet()


def test_thanh_ngang_thang_khong_sinh_nut():
    # thang cáp: 2 vách + thanh ngang dày (cách 3 pt): thanh ngang không được ghép thành tuyến giả
    S = [ngang(-5, 0, 200), ngang(5, 0, 200)] + [doc(x, -5, 5) for x in range(10, 191, 3)]
    d = dem(S)
    assert sum(d.values()) == 0, (d, pk.dem_phu_kien(S).dem_chi_tiet())


def test_nhanh_cut_vao_thiet_bi():
    # nhánh ngắn (dài 7, rộng 6) từ tuyến chính lên thiết bị, đầu kia để trống: vẫn là tee
    S = [ngang(-5, 0, 200), ngang(5, 0, 200), doc(97, -5, -12), doc(103, -5, -12)]
    assert dem(S)["tee"] == 1, pk.dem_phu_kien(S).dem_chi_tiet()


def test_bang_rong_it_gap_van_nhan():
    # trang toàn thang lớn (rộng 20) + 1 tuyến nhỏ rộng 2 có co: co của tuyến nhỏ vẫn phải ra
    S = []
    for k in range(6):                                   # 6 tuyến lớn dài, song song
        y = 100 + 40 * k
        S += [ngang(y - 10, 0, 1000), ngang(y + 10, 0, 1000)]
    S += [ngang(-1, 0, 51), ngang(1, 0, 49), doc(51, -1, 60), doc(49, 1, 60)]   # tuyến nhỏ rẽ xuống
    kq = pk.dem_phu_kien(S)
    assert kq.dem()["co"] == 1, kq.dem_chi_tiet()


def test_khu_day_chuyen_sang_can_xem():
    from phu_kien_thang_mang import _danh_dau_khu_day
    from phu_kien_thang_mang.ket_qua import KetQua, Nut
    ns = [Nut("co", "co", x, 0, 2, 0, 90.0, [5], 5) for x in (0, 8, 16, 24)] + [Nut("co", "co", 500, 0, 2, 0, 90.0, [5], 5)]
    _danh_dau_khu_day(ns)
    assert [n.khu_day for n in ns] == [True, True, True, True, False]
    assert KetQua(nut=ns).dem()["co"] == 1 and KetQua(nut=ns).dem()["can_xem"] == 4
    # đường lệch tuyến bình thường: tee -> co -> co sát nhau, mỗi cái 2 hàng xóm: không phải khu dày
    ns = [Nut("tee", "tee", 0, 0, 3, 0, None, [8], 8), Nut("co", "co", 27, 0, 2, 0, 45.0, [8], 8),
          Nut("co", "co", 50, 20, 2, 0, 45.0, [8], 8)]
    _danh_dau_khu_day(ns)
    assert not any(n.khu_day for n in ns)


def test_gach_cheo_khong_sinh_phu_kien():
    # mảng gạch chéo: nhiều nét song song cách đều, 2 cụm lệch nhau -> không được ra côn thu / co
    S = [ngang(4 * k, 0, 30) for k in range(6)] + [ngang(4 * k + 2, 33, 60) for k in range(6)]
    d = dem(S)
    assert sum(d.values()) == 0, d


def test_net_tim_giua_long_van_giu():
    # thang vẽ có 1 nét tim ở giữa lòng: vẫn là thang, co vẫn đếm
    S = [ngang(-5, -100, 5), ngang(5, -100, -5), doc(-5, 5, 100), doc(5, -5, 100),
         ngang(0, -100, 0), doc(0, 0, 100)]
    d = dem(S)
    assert d["co"] == 1, d


def test_vach_kep_khong_bi_coi_la_gach_cheo():
    # busway vẽ 2 vách kép (mỗi vách 2 nét sát nhau): khe không đều, không phải gạch chéo
    S = [ngang(y, -100, 0) for y in (-3.6, -0.7, 0.7, 3.6)] + [doc(x, 0, 100) for x in (-3.6, -0.7, 0.7, 3.6)]
    kq = pk.dem_phu_kien(S)
    assert kq.so_doan_tuyen >= 2, kq.so_doan_tuyen


def test_hinh_chu_nhat_kieu_studio():
    # Studio lưu hình chữ nhật (kiểu 2) bằng 2 góc đối (lo, hi, hi, hi): phải ra 4 cạnh, không ra đường chéo
    from phu_kien_thang_mang import doan_va_net
    S, net = doan_va_net([[[0, 0], [10, 4], [10, 4], [10, 4]]], [2], ma=[7])
    assert sorted(map(tuple, S.tolist())) == sorted([(0, 0, 10, 0), (10, 0, 10, 4), (10, 4, 0, 4), (0, 4, 0, 0)]), S
    assert net.tolist() == [7] * 4


def test_vach_vun_o_moi_noi_khong_ra_chu_thap():
    # vách thang vẽ vụn ở mối nối (mẩu 2,4..4 pt, chồng < nửa bề rộng) + 2 vạch ngang mối nối: vẫn là 1 ống thẳng
    S = [ngang(-4, 0, 46.6), ngang(4, 0, 46.6), ngang(-4, 52.3, 100), ngang(4, 52.3, 100),
         ngang(-4, 45.5, 48.3), ngang(4, 45.5, 48.3), ngang(-4, 48.3, 52.3), ngang(4, 48.3, 52.3),
         doc(49, -4, 4), doc(52.3, -4, 4)]
    d = dem(S)
    assert sum(d.values()) == 0, pk.dem_phu_kien(S).dem_chi_tiet()


def test_bac_chu_z_ngan_ra_2_co():
    # tuyến dưới chạy sang phải, đứng lên 1 bậc ngắn (vách 2 bên chỉ chồng ~0,6 bề rộng), rồi chạy tiếp sang phải
    S = [ngang(600, 800, 932.3), ngang(608.4, 800, 942.4),          # tuyến dưới
         doc(934.1, 583.2, 598.3), doc(942.4, 593.2, 608.4),        # bậc đứng
         ngang(583.2, 934.1, 1100), ngang(591.5, 944, 1100)]        # tuyến trên
    d = dem(S)
    assert d["co"] == 2, pk.dem_phu_kien(S).dem_chi_tiet()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f()
                print("OK  ", k)
            except AssertionError as e:
                print("SAI ", k, e)
