"""KHUNG, CHƯA LÀM: dùng chữ trên bản vẽ để chắc hơn.

Chữ vào dạng list (x, y, text), lấy bằng nguon.pdf.doc_chu().
Việc cần làm:
1. kich_thuoc_gan(): đọc text kích thước gần một nhánh (vd "W600xH100", "CT 300x100") -> côn thu chắc chắn
   khi 2 nhánh thẳng hàng có kích thước khác nhau; thay cho đo bề rộng từ nét.
2. he_so_lop(): ghi chú "2 LAYERS" / "2 lớp" trên trang -> nhân 2 số phụ kiện.
3. cao_do_gan(): text cao độ (vd "+3500", "BOT 3200") ở 2 tuyến chéo nhau -> tách chắc ca đi trên đi dưới.
"""
from __future__ import annotations

Chu = tuple[float, float, str]


def kich_thuoc_gan(x: float, y: float, chu: list[Chu], ban_kinh: float = 40.0) -> str | None:
    """Text kích thước gần điểm (x, y). CHƯA LÀM."""
    return None


def he_so_lop(chu: list[Chu]) -> int:
    """2 nếu trang ghi thang 2 lớp, ngược lại 1. CHƯA LÀM."""
    return 1


def cao_do_gan(x: float, y: float, chu: list[Chu], ban_kinh: float = 60.0) -> float | None:
    """Cao độ gần điểm (x, y). CHƯA LÀM."""
    return None
