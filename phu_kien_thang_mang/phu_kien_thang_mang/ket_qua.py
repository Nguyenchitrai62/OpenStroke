"""Kiểu dữ liệu kết quả."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

LOAI_DEM = ("co", "tee", "con_thu")          # 3 loại được đếm: co, tee (chữ T / chữ thập / chữ Y), côn thu
LOAI_KHONG_DEM = ("di_tren_di_duoi", "noi_thang", "dau_tuyen")
CAN_XEM = "can_xem"


@dataclass
class Nut:
    loai: str                 # co | tee | con_thu | di_tren_di_duoi | noi_thang | dau_tuyen | can_xem
    kieu: str                 # trường hợp hình học chi tiết (tee_nhanh_vao_hong, tee_chu_thap, tee_chu_y, cat_qua...)
    x: float
    y: float
    so_nhanh: int
    so_hong: int              # số tuyến chạy xuyên mà nút cắm vào hông
    goc: float | None         # co: góc đổi hướng; cat_qua: góc giữa 2 tuyến
    rong: list[float]         # bề rộng từng nhánh (pt, đo từ nét)
    r: float                  # bán kính vẽ
    ghi_chu: str = ""
    vung: list[list[float]] | None = None              # đa giác vùng phụ kiện (pt)
    net: list[int] = field(default_factory=list)       # mã nét nằm trong vùng (>= NET_TRONG chiều dài)
    net_dinh: list[int] = field(default_factory=list)  # mã nét chạy từ ống thẳng vào (để nguyên là ống thẳng)
    khu_day: bool = False     # nằm trong cụm nhiều phụ kiện sát nhau (tủ điện, bó tuyến): không đếm, cần người xem
    doan: list[list[float]] = field(default_factory=list)  # đoạn nét nằm trong phụ kiện [x0,y0,x1,y1] (pt), để tô nổi
    tuyen: int = -1           # mã tuyến (tự chia theo cách nét chạm nhau); -1 = không chia
    vach_cua: list[list[float]] = field(default_factory=list)  # cửa không có nét vẽ (vạch cắt tự dựng): vẽ nét đứt để khép hình

    def to_dict(self) -> dict:
        return asdict(self)


KIEU_TEE = {"tee_chu_thap": "tê chữ thập", "tee_chu_y": "tê chữ Y", "tee_kem_con_thu": "tê + đổi cỡ"}


def ten_hien(n: "Nut") -> str:
    """Tên tiếng Việt để hiện: co 90°, tê, tê chữ thập, tê chữ Y, côn thu, ? cần xem."""
    if n.loai == "co":
        return f"co {n.goc:.0f}°" if n.goc is not None else "co"
    if n.loai == "tee":
        return KIEU_TEE.get(n.kieu, "tê")
    return {"con_thu": "côn thu", "can_xem": "? cần xem", "di_tren_di_duoi": "đi trên đi dưới"}.get(n.loai, n.loai)


@dataclass
class KetQua:
    nut: list[Nut] = field(default_factory=list)
    rong_trang: list[float] = field(default_factory=list)   # bề rộng thang chính của trang (pt)
    so_doan_tuyen: int = 0
    he_so_lop: int = 1        # thang 2 lớp: 2 (chưa tự đọc, xem chu.py)

    def dem(self) -> dict:
        """Số phụ kiện được đếm (đã nhân hệ số lớp) + số nút cần người xem (kể cả phụ kiện trong khu dày)."""
        c = Counter(n.loai for n in self.nut if not n.khu_day)
        out = {k: c.get(k, 0) * self.he_so_lop for k in LOAI_DEM}
        out[CAN_XEM] = c.get(CAN_XEM, 0) + sum(1 for n in self.nut if n.khu_day)
        return out

    def dem_co_theo_goc(self, buoc: float = 15.0) -> dict:
        """Co gom theo góc đổi hướng, làm tròn theo bước (mặc định 15°): {90: 12, 45: 3}."""
        c = Counter(int(round(n.goc / buoc) * buoc) for n in self.nut
                    if n.loai == "co" and n.goc is not None and not n.khu_day)
        return dict(sorted(c.items(), reverse=True))

    def nhan_net(self, chi_loai=LOAI_DEM) -> dict[int, tuple[str, int]]:
        """Mã nét -> (loại phụ kiện, số thứ tự nút) cho nét của phụ kiện. Nét thuộc 2 vùng: lấy nút đầu tiên."""
        out: dict[int, tuple[str, int]] = {}
        for i, n in enumerate(self.nut):
            if n.loai in chi_loai and not n.khu_day:
                for m in n.net:
                    out.setdefault(m, (n.loai, i))
        return out

    def dem_chi_tiet(self) -> dict:
        return dict(Counter(n.kieu for n in self.nut).most_common())

    def to_dict(self) -> dict:
        return dict(dem=self.dem(), co_theo_goc=self.dem_co_theo_goc(), chi_tiet=self.dem_chi_tiet(),
                    rong_trang=self.rong_trang, so_doan_tuyen=self.so_doan_tuyen, he_so_lop=self.he_so_lop,
                    nut=[n.to_dict() for n in self.nut])
