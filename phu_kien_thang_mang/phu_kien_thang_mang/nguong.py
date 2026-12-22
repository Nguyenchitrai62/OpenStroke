"""Mọi ngưỡng của module, đơn vị pt (1/72 inch, đơn vị gốc của PDF). Sửa ở đây, không rải số trong code."""
import numpy as np

# ---- bước 1: ghép 2 vách song song thành dải thang máng
GOC_SONG_SONG = np.sin(np.radians(2.0))  # 2 nét coi là song song: lệch góc <= 2°
RONG_MIN, RONG_MAX = 0.8, 25.0           # khoảng cách 2 vách được xét
LECH_RONG = 0.15                         # 2 dải lệch bề rộng <= 15%: cùng một thang
LOC_THEO_DINH = False                    # True: chỉ nhận cặp vách có bề rộng gần các bề rộng chính của trang (cách cũ).
                                         # Cách cũ bỏ mất thang ít gặp (vd 150x100 trên trang toàn thang lớn).

# ---- bước 2: đoạn tuyến
GACH_CHEO_SO = 4                         # >= 4 dải cùng bề rộng xếp sát nhau, chung vách: mảng gạch chéo, bỏ
GACH_TRONG_SO = 2                        # >= 2 nét song song giữa lòng dải: dải gạch chéo, bỏ (nét tim 1 nét vẫn giữ)
KHE_GACH = 1.2                           # khe dọc tuyến <= 1,2 x bề rộng: nối liền (vách nét đứt, thanh ngang); khe đi trên đi dưới thường >= 1,6
DAI_TOI_THIEU = 1.5                      # đoạn tuyến ngắn hơn 1,5 lần bề rộng: không tính đầu nhánh
BAC_TOI_THIEU = 0.3                       # đoạn ngắn nối đầu 2 tuyến (bậc chữ Z): >= 0,3 lần bề rộng
NGAN_TOI_THIEU = 1.0                     # đoạn 0,8..1,5 lần bề rộng: chỉ làm nhánh khi có đầu chạm 1 đoạn dài (nhánh cụt vào thiết bị)
CHONG_TOI_THIEU = 0.5                    # cặp vách chồng nhau ngắn hơn 0,5 lần khoảng cách: bỏ (2 thanh ngang của thang cáp)
DAI_RONG_HON = 1.3                       # dải hẹp nằm lọt trong dải rộng >= 1,3 lần: vách vẽ 2 nét, bỏ

# ---- bước 3: nối đầu các đoạn thành nút
KHE_THANG = 4.0                          # 2 đầu thẳng hàng đối mặt: khe tối đa 4 x bề rộng lớn (chứa được khúc côn thu + nắp)
VUON_GIAO = 1.5                          # đầu đoạn vươn tới giao điểm đường tim tối đa 1,5 x bề rộng lớn của 2 nhánh

# ---- bước 4: phân loại nút
GOC_CO_MIN = 10.0                        # đổi hướng >= 10° mới là co; nhỏ hơn: nối thẳng / gãy nhẹ
DOI_MAT_COS = 0.97                       # 2 đầu coi là thẳng hàng đối mặt: cos >= 0,97 (~14°)
CON_THU_LECH = 0.12                      # 2 đầu thẳng hàng lệch bề rộng > 12%: nghi côn thu (đo nét, chưa chắc)
GOC_CAT_QUA = 20.0                       # 2 tuyến cắt nhau dưới 20°: không xét đi trên đi dưới
KHU_DAY_BAN_KINH = 2.5                   # phụ kiện có >= KHU_DAY_SO phụ kiện khác trong 2,5 x (r_i + r_j): khu dày (tủ điện, bó tuyến)
KHU_DAY_SO = 3                           #   -> chuyển sang cần xem

# ---- bước 5: vùng phụ kiện và nét của phụ kiện
VUNG_NOI = 0.8                           # nới vùng ra mỗi phía (pt) cho nét nằm đúng mép
VUNG_KEO_MAX = 3.0                       # kéo đầu ống tới giao điểm tối đa 3 lần bề rộng (chặn góc rất nhọn)
NET_TRONG = 0.8                          # nét có >= 80% chiều dài trong vùng: nét của phụ kiện
NET_DINH = 0.02                          # nét có 2%..80% trong vùng: nét dính (vách chạy liền từ ống thẳng vào)
