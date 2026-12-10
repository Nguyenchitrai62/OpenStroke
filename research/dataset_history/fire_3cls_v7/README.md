# fire_3cls_v7 (F317, 2026-12-10)

Bản gốc: `datasets/fire_3cls_v6` (giữ nguyên, không sửa). Đầu ra: `datasets/fire_3cls_v7`, `datasets/openstroke_fire3_v7_data.zip`.
Tái tạo: `py -3.12 research/dataset_history/fire_3cls_v7/build_fire3_v7.py` (cần PDF nguồn và venv AI_Takeoff để trích nét).

## Lý do

E176 (FIRE 3 lớp) bỏ sót gần hết ống main trên hai trang test GRP-B7-FIRE [12] / [13]: model raw chỉ chấm ≥ 0,5 được 650 / 5.288 pt
(12 %), phần chọn được lại gán branch, sau hậu kỳ còn 0 pt main. Ống main ở đó vẽ bằng nét đen dày 2,82 pt (gạch ~35 pt, khe ~32 pt).
5 trang train cùng dự án (p29, 49, 54, 65, 68) vẽ main bằng dải tô đặc; toàn v6 chỉ có ~0,1 % chiều dài main là nét đứt khe dài
15–40 pt và Val không có trang nào. Hậu kỳ cũng chỉ nối khe ≤ 12–14 pt.

## Quyết định đã áp

| Luật | Nội dung | Trang | Thay đổi |
|---|---|---|---|
| V7_1 thêm trang | 12 trang cùng PDF nguồn (sha256 `ce21fed8…`): p11, 14–17 (main gạch dài), p20 (main gạch ngắn dày), p21–26 (main nét dày liền). Nhãn theo luật `TCB-Q9 v7` (xem `build_fire3_v7.py`), kiểm bằng ảnh từng trang | +12 train | main 78.860 pt, branch 332.692 pt |
| V7_2 main đối xứng | Dải tô đen có chiều dài lệch ≤ 0,5 % so với một dải main trên cùng trang → main (cánh phải chép đối xứng của cánh trái) | p65, p68 | +1 shape mỗi trang: 8.916 pt, 7.223 pt |
| Loại trang test | p12, p13 (trùng 100 % nét với GRP-B7-FIRE [12] / [13] trong `_test_FIRE`) không thêm | — | — |

Luật `TCB-Q9 v7`:
- main (1): nét đen có viền, dày 2,5–3,0 pt.
- branch (2): nét đen 0,84 pt, đoạn thẳng hở (không cung / chữ nhật), dài ≥ 15 pt, thuộc cụm nối (1,2 pt; 2,5 pt tới main; khe gạch main
  thẳng hàng ≤ 40 pt nối để xét liên thông) chạm main, hoặc cụm dài ≥ 100 pt chạm ≥ 3 đầu phun tròn.
- other (0): còn lại (đầu phun, ký hiệu tường, đoạn xuống đầu phun < 15 pt, khung bảng / chú thích, chữ).
- Còn mơ hồ (giữ branch): đoạn 0,84 pt bao quanh dốc / thang và đoạn chạy lên phòng bơm; trên bản vẽ này nền kiến trúc màu xám, nét đen 0,84 pt chỉ dùng cho ống chữa cháy và khung bảng (khung bảng không nối mạng).
- Đối chiếu luật branch với nhãn đã duyệt của 5 trang cũ (main cũ làm hạt giống): P 0,707 / R 0,912. P thấp vì nhãn cũ gán `other`
  cho đoạn xuống đầu phun và vài đoạn trong phòng, và vì p65 / p68 thiếu main (đã sửa ở V7_2).

## Bảng đếm

| | v6 | v7 |
|---|---|---|
| Trang | 153 | 165 |
| Train (dương / âm) | 140 (109 / 31) | 152 (121 / 31) |
| Val | 13 | 13 (giống từng byte) |
| Trang dự án tcb_q9 | 5 | 17 |

Trùng nét với trang test: ≤ 2,1 %; với mọi trang Val: ≤ 0,43 %.

## Xác minh

`label` ↔ `fcls`: 0 lệch trên 165 / 165 trang. Val giống từng byte với v6. Trường của trang mới trùng v6 (dựng lại p49 từ payload bằng
`payload_npz(canonicalize=False)` cho 0 trường lệch). `folds.resolve`: fold −1 = 152, fold 0 = 13, 0 trang bị bỏ. Zip `testzip() == None`.
Chi tiết từng trang: `changelog_v7.json`.

## Augmentation đi kèm (code, không phải dữ liệu)

`openstroke/data.py` `dashize_window(line=True)`, mặc định `dash_aug=0.35` cho mọi dataset mạng ống 1D (`openstroke/train.py`):
gạch dài 18–45 pt / khe tới 36 pt, gạch vừa, gạch ngắn dày, chấm xám chèn khe (nhãn other), một lớp ống mỗi lần, cân bằng với nét nền
cùng nhịp. Test: `tests/test_line_dash_aug.py`.
