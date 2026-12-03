# OpenStroke54: OpenStroke53 + chặn độ tin cậy lan trên nền (cặp nền–nền trong loss liên kết + mẫu âm dãy ô đỗ xe)

Sổ cái: F287, F290 (bằng chứng), **F291** (thiết kế). Giả thuyết: **H189** (E169).
Code:
- `openstroke/models/openstroke54.py`: `OpenStroke54`, cờ `aff_bg_pairs`.
- `openstroke/models/openstroke51.py`: `l1_affinity_loss(z0=...)`.
- `openstroke/data.py`: `inject_parking_rows`, `Augment.neg_parking`.

Test: `tests/test_os54.py`. Model: `model=openstroke54`. User 2026-12-03: cần bản kế tiếp để train ngay sau E168 (giữ phiên GPU Colab).

Ký hiệu như `docs/OPENSTROKE52.md` và `docs/OPENSTROKE53.md`.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| E166 @0,95: PDF ghép `bg_FP` (vạch kẻ ô đỗ xe) / 0875 miệng gió `EAG` | 2.066 / 0 pt | F287 |
| E167 @0,95 | 280 / 190 pt | F290 |
| Ở ngưỡng chọn theo hậu kỳ trên Val13: E166 @0,70 / E167 @0,50 | 2.122 / 2.073 pt; 3.716 / 3.691 pt | F290 |
| Đường F2 polygon Val13 theo ngưỡng | phẳng 0,5–0,9 → ngưỡng sản phẩm hay nằm thấp | F288 |
| Loss liên kết v51–v53 | chỉ trên liên kết có ít nhất một nét là ống: liên kết nền–nền chưa từng được dạy | code |
| v53 thêm liên kết chạm + thứ tự vẽ cho khối cứu nét | vạch ô đỗ xe, nan miệng gió chạm nhau và vẽ liền nhau → nhiều đường lan | F289 |
| `neg_boxes` hiện có (7 họ: hộp đôi, dãy ô, bàn, FCU, miệng gió, nan, hatch khung tên) | không có họ "dãy ô đỗ xe" | `data.inject_neg_boxes` |

Đọc bảng:
- Nét thừa trên bản vẽ lạ là chuỗi nét nền nằm cạnh nhau. Một nét lên điểm cao thì các nét kề lên theo.
- Ở ngưỡng mà hậu kỳ trên Val13 ưa, lỗi này tăng 10–20 lần so với ngưỡng 0,95.
- v53 mở thêm đường lan nhưng chưa dạy model rằng liên kết nền–nền không mang tính liên tục.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v54 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Liên kết nền–nền chưa từng có đích trong loss | `l1_affinity_loss(z0)`: thêm liên kết nền–nền có điểm stage-1 của một đầu ≥ 0,5, đích 0 (cân bằng dương / âm như cũ) | Độ tin cậy không lan theo chuỗi nền đang bị chấm cao | Nét thừa OOD không giảm |
| Không có mẫu âm dạng dãy ô đỗ xe | `neg_parking` 0,35: 1–3 dãy mỗi cửa sổ, 4–12 vạch 25–120 pt cách 12–60 pt, 90° hoặc 60° / 45°, có / không đường chuẩn, đơn hoặc lưng tựa lưng. 60 % đúng màu + độ dày của một ống trong cửa sổ, 40 % mảnh hơn. Liên kết như bộ dựng đồ thị: vạch–chuẩn chữ T + chạm, vạch liền nhau thứ tự vẽ | Bỏ vạch đỗ xe cả ở ngưỡng thấp | (gộp) |

Đây là thay đổi gộp hai phần cùng nhắm một lỗi. Ablation sau nếu đạt: chỉ `aff_bg_pairs`.

## 3. Chi tiết

- Mạng giống hệt v53 (không thêm tham số). Checkpoint v53 nạp thẳng; từ E155, bước 0 = E155 (test).
- Mẫu âm sinh từ hình học tổng hợp, nhãn nền, không đọc nhãn val, không sửa GT. Đặc trưng lân cận tính lại như `neg_boxes`.
- Chi phí: loss thêm một mặt nạ trên liên kết (rẻ). Mẫu âm thêm khoảng 10–70 shape mỗi cửa sổ khi bật. Chưa đo GPU.

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean`, preset `openstroke54`. Đối chứng: E168 (v53, cùng công thức trừ hai thay đổi
trên). Chọn epoch / ngưỡng theo F288. OOD đo ở **ngưỡng đã chọn theo hậu kỳ** và ở 0,95.

| | E166 | E167 | E168 (v53) | **Kỳ vọng E169 (v54)** |
|---|---|---|---|---|
| PDF ghép `bg_FP` @ ngưỡng chọn | 2.122 (@0,70) | 3.716 (@0,50) | 1.402 (@0,50) | ≤ 50 % của E168, và ≤ 1.500 pt |
| 0875 `EAG` @ ngưỡng chọn | 2.073 | 3.691 | 4.484 | ≤ 50 % của E168 |
| PDF ghép `bg_FP` @0,95 | 2.066 | 280 | 17 | ≤ 500 pt |
| POLY Val13 (chọn theo hậu kỳ) | 0,9133 | 0,9103 | 0,9075 | ≥ E168 − 0,005 |
| Object thiếu cạnh | 0,105 | 0,098 | 0,104 | ≤ E168 + 0,005 |
| `duct_R` PDF ghép / 0875 @ ngưỡng chọn | 0,446 / 0,661 | 0,464 / 0,662 | 0,462 / 0,655 | ≥ E168 − 0,02 |

**Đạt H189:**
- Nét thừa OOD (PDF ghép + 0875) ở ngưỡng chọn giảm ≥ 50 % so với E168.
- POLY ≥ E168 − 0,005.
- Object thiếu cạnh ≤ E168 + 0,005.
- `duct_R` không giảm quá 0,02.

**Bác bỏ:**
- Nét thừa OOD giảm < 20 %, HOẶC
- POLY < E168 − 0,010, HOẶC
- `duct_R` giảm > 0,04.

Số E168 điền 2026-12-03 (F295). Với E168, mức đạt tương ứng: PDF ghép `bg_FP` @ ngưỡng chọn ≤ 701 pt, 0875 `EAG` ≤ 2.242 pt,
POLY ≥ 0,9025, object thiếu cạnh ≤ 0,109.

Không nới tiêu chí sau khi có số.

## 5. Lệnh

Chạy ngay sau E168, trong cùng phiên Colab. Cài lại gói để có bản mới:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke54 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke54_HVAC \
  name=e169_os54_hvac_bgguard
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke54 ... (new: ..., contact_links, aff_bg_pairs)`.
- Dòng `augment`: có `neg_parking 0.35`.
- Đồ thị `g5c1` đã có cache từ E168, nên không dựng lại.

## 6. Kết quả thật

Chưa chạy.
