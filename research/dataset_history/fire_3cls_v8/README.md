# fire_3cls_v8 (F335, 2026-12-11)

- **Bản gốc (đóng băng, giữ nguyên):** `datasets/fire_3cls_v7`
- **Đầu ra:** `datasets/fire_3cls_v8`, `datasets/openstroke_fire3_v8_data.zip` (`169` file, `401.836.423` byte ≈ `383,2 MB`, `testzip() == None`)
- **Script tái tạo:** [`build_fire3_v8.py`](build_fire3_v8.py) — chạy lại bằng `py -3.12 research/dataset_history/fire_3cls_v8/build_fire3_v8.py` (không cần GPU, không cần PDF ngoài, 0-layer, tất định 100%).
- **Nhật ký từng trang:** [`changelog_v8.json`](changelog_v8.json)

## Lý do

Trong `fire_3cls_v7`, trường nhãn đối tượng `oinst` mâu thuẫn giữa hai nguồn (F331 / F334):
- `12 / 134` trang dương (`doc*`) mang `oinst` cũ tách vụn theo từng đoạn `Line` của AI_Takeoff (ví dụ `doc000143_p0001_gt99`: `409` nét dương bị tách thành `408` object, tổng `918` chỗ cắt giữa đoạn thẳng).
- `122 / 134` trang dương (`lan_*`) có `oinst = -1` toàn bộ (thiếu `92,7 %` chiều dài nét ống), khiến trainer cảnh báo trộn nhãn (F334) và không học được định nghĩa object thống nhất.

## Định nghĩa `oinst` áp dụng (quy chuẩn user 2026-12-11, F335)

Mọi trang đều được gán lại `oinst` (`int32`, `-1` cho `label == 0`, `0..K-1` cho `label > 0`) và `octr` (`float32 (n, 2)`, trọng tâm có trọng số chiều dài của từng nhóm, `NaN` cho `-1`) bằng đúng hàm dùng chung [`openstroke/obj_groups.py:stroke_networks`](../../../openstroke/obj_groups.py):

1. **Thuần lớp 100% (`main` ≠ `branch`):** `class` là thuộc tính mức nhóm — hai nét khác lớp không bao giờ vào cùng một `oinst` dù chạm chữ T.
2. **Đồng nhất pattern trực quan (0 PDF layer):** tách theo loại vẽ (`stroke` vs `fill`), màu RGB (`|ΔRGB| ≤ 0,08`), độ dày nét (`tol = max(0,09, 0,22·min(w))`) và kiểu nét liền dài không đứt vs nét đứt tuần hoàn dày (`r_dense_dash`).
3. **Liên kết trọn mạng trong cùng `(class, pattern)`:**
   - Rút tâm chính xác cho nét đứt tô đặc nhỏ / cặp tam giác vuông tô đặc (`tc >= 1, nseg <= 8`, xử lý đúng nét đứt chồng nhau bằng điều kiện hướng ngoài ngược chiều `opp_out`).
   - Nối chuỗi nét đứt thẳng hàng tới `42 pt` (bao gồm main nét đứt `35 pt / khe 31,8 pt`, dash-dot / dash-dot-dot, và khoảng trống chữ chèn ngang ống).
   - Giữ mọi điểm chạm đầu-đầu và chữ T của đoạn gốc, đồng thời nối góc L / chữ T nét đứt vào đường thẳng ảo tái tạo của chuỗi nét đứt.
   - Giữ tách bạch tuyệt đối hai ống cắt chéo hình chữ X (không có đầu nút chạm) và hai ống chạy song song cạnh nhau.

Toàn bộ `label`, `fcls`, `ocls`, `folds.json` (`152` Train / `13` Val), `folds_gt12.json` và hình học vector gốc giữ nguyên 100% so với `fire_3cls_v7`.

## Bảng đếm (trước → sau)

| Tập | Trang (dương / âm) | Nét dương (`label > 0`) | Trang có `oinst` (`v7` → `v8`) | Nhóm `oinst` (`v7` → `v8`) | `main` / `branch` (`v8`) | Singleton (`v8`) |
|---|---:|---:|---:|---:|---:|---:|
| Train | `152` (`121` / `31`) | `66.490` | `8/121` → `121/121` | `2.324` → `13.489` | `763` / `12.726` | `5.692` |
| Val | `13` (`13` / `0`) | `2.755` | `4/13` → `13/13` | `531` → `800` | `45` / `755` | `443` |
| **Toàn tập** | **`165` (`134` / `31`)** | **`69.245`** | **`12/134` → `134/134`** | **`2.855` → `14.289`** | **`808` / `13.481`** | **`6.135`** |

Ca kiểm chứng tiêu biểu trực tiếp từ `.npz` đã lưu:
- `doc000143_p0001_gt99` (Val): `409` nét dương, `408` nhóm cũ → `102` nhóm (`main`: `21` nét → `1` vòng khép kín; `branch`: `388` nét → `101` nhánh).
- `lan_cciii_6e510ae7_p009` (Train, main tam giác vuông tô đặc): `946` nét dương (`0` nhóm cũ) → `122` nhóm (`main`: `732` tam giác → `4` nhóm; `branch`: `214` nét → `118` nhóm).
- `lan_tcb_q9_ce21fed8_p014` (Train, main gạch dài `35 pt / khe 31,8 pt`): `327` nét dương (`0` nhóm cũ) → `115` nhóm (`main`: `165` gạch → `5` nhóm; `branch`: `162` nét → `110` nhóm).

## Xác minh 0 lệch

- `label` so với `fire_3cls_v7`: **`0`** trang lệch (`165 / 165` trùng khít).
- `label ↔ fcls`: **`0`** lệch; `label ↔ oinst`: **`0`** lệch; nhóm lẫn lớp (`mixed_class_groups`): **`0`**; `octr` lệch/NaN sai: **`0`**; trang âm bẩn `oinst`: **`0`**.
- `folds.resolve`: `Train = 152`, `Val = 13`, **`0`** cảnh báo.
- `openstroke.train.report_object_labels`: `objects 134 / 134 positive pages carry oinst; 0 without -> one object per page` (**`0` WARNING**).
- `openstroke.data.load_page(..., no_layers=True)` trên mẫu Train + Val: **OK**; zip `testzip() == None`.

## Đồng bộ augmentation & viewer (code)

- `openstroke/data.py:dashize_window(line=True)`: chọn trọn nhóm `oinst` khi cắt nét đứt tăng cường để không biến một object thành nửa đứt nửa liền; gạch con kế thừa `oinst` của nét gốc, chấm độn xám giữ `oinst = -1`.
- `app/hvac_app.py` + `app/hvac_viewer.html`: chế độ xem `Object của model` trên model line truyền `cls_prob` + `attrs` vào `network_groups(...)` và hiển thị trường `Lớp` của nhóm khi click.
