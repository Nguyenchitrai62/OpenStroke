"""Bước 4: đặt tên phụ kiện cho từng nút theo số nhánh. Đây là chỗ chứa logic đã chốt với BA, sửa luật ở đây.

| Số nhánh ở nút                        | Kết luận                                          |
|---------------------------------------|---------------------------------------------------|
| 1, không chạm hông                    | dau_tuyen (không đếm)                             |
| 1, cắm vào hông 1 tuyến chạy xuyên    | tee (vách tuyến chính không mở vẫn là tee)        |
| 2, đổi hướng >= GOC_CO_MIN            | co (ghi góc đổi hướng)                            |
| 2, thẳng hàng, bề rộng khác nhau      | con_thu (đo từ nét, chưa chắc: cần text kích thước)|
| 2, thẳng hàng, cùng bề rộng           | noi_thang (không đếm)                             |
| 2 đối mặt + 1 tuyến chạy xuyên        | di_tren_di_duoi (không đếm)                       |
| 3 có 2 nhánh thẳng hàng               | tee                                               |
| 3 không có cặp thẳng hàng (chạc Y)    | tee (kiểu tee_chu_y)                              |
| 4, cả 4 dừng tại nút                  | tee (kiểu tee_chu_thap)                           |
| 2 tuyến cắt ngang nhau, không nút     | di_tren_di_duoi (không đếm)                       |
| còn lại (bó nhiều tuyến…)             | can_xem (người xem)                               |

Chỉ 3 loại được đếm (chốt 17/12): co (elbow), tee (mọi chỗ rẽ nhánh: chữ T, chữ thập, chữ Y), con_thu (đổi cỡ ống).
"""
from __future__ import annotations

import numpy as np

from . import nguong as NG


def phan_loai(n: dict) -> tuple[str, str, float | None, str]:
    """n: nút từ nut.tim_nut. Trả về (loai, kieu, goc, ghi_chu). loai = tên để đếm; kieu = trường hợp hình học chi tiết."""
    H, Dr, k, h = n["huong"], n["rong"], len(n["huong"]), n["hong"]
    doi_mat = lambda a, b: a @ b < -NG.DOI_MAT_COS  # noqa: E731  2 nhánh thẳng hàng, ngược chiều

    if k == 1 and h == 0:
        return "dau_tuyen", "dau_tuyen", None, ""
    if k == 1 and h == 1:
        return "tee", "tee_nhanh_vao_hong", None, ""
    if k == 2 and h == 0:
        doi_huong = 180.0 - float(np.degrees(np.arccos(np.clip(H[0] @ H[1], -1, 1))))
        if doi_huong >= NG.GOC_CO_MIN:
            return "co", "co", round(doi_huong, 1), ""
        if abs(Dr[0] - Dr[1]) > NG.CON_THU_LECH * max(Dr):
            return "con_thu", "con_thu_do_net", None, "đo từ nét, cần text kích thước để chắc"
        return "noi_thang", "noi_thang", None, ""
    if k == 2 and h == 1:
        if doi_mat(H[0], H[1]):
            return "di_tren_di_duoi", "chu_thap_xuyen", None, "1 tuyến chạy liền qua"
        return "can_xem", "hai_nhanh_cung_phia", None, ""
    if k == 3 and h == 0:
        cap = [(i, j) for i in range(3) for j in range(i + 1, 3) if doi_mat(H[i], H[j])]
        if cap:
            i, j = cap[0]
            if abs(Dr[i] - Dr[j]) > NG.CON_THU_LECH * max(Dr[i], Dr[j]):
                return "tee", "tee_kem_con_thu", None, "tuyến chính đổi bề rộng ngay tại tee (kèm côn thu?)"
            return "tee", "tee", None, ""
        return "tee", "tee_chu_y", None, "chạc chữ Y"
    if k == 4 and h == 0:
        return "tee", "tee_chu_thap", None, "ngã tư"
    return "can_xem", f"phuc_tap_{k}nhanh_{h}hong", None, "bó nhiều tuyến / thang 2 lớp?"


def phan_loai_cat_qua(c: dict) -> tuple[str, str, float | None, str]:
    return "di_tren_di_duoi", "cat_qua", round(c["goc"], 1), "2 tuyến cắt ngang, không có nút"
