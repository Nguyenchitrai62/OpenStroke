# plumbing_v6 (F335, 2026-12-11)

- **Bản gốc (đóng băng, giữ nguyên):** `datasets/plumbing_v5`
- **Đầu ra:** `datasets/plumbing_v6`, `datasets/openstroke_plumbing_v6_data.zip` (`471` file, `299.860.531` byte ≈ `286,0 MB`, `testzip() == None`)
- **Script tái tạo:** [`build_plumbing_v6.py`](build_plumbing_v6.py) — chạy lại bằng `py -3.12 research/dataset_history/plumbing_v6/build_plumbing_v6.py` (không cần GPU, không cần PDF ngoài, 0-layer, tất định 100%).
- **Nhật ký từng trang:** [`changelog_v6.json`](changelog_v6.json)

## Lý do

Trong `plumbing_v5`, nhãn đối tượng `oinst` cũ bị vỡ vụn theo từng đoạn nét / từng nhóm cũ (`50.344` nhóm cho `129.310` nét dương; ví dụ `lan_vgl_1915_710cfa68_p011`: `2.942` nét → `1.809` nhóm và `81` nét dương bị `oinst = -1`; `lan_hampton_ht_66d982fa_p008`: `1.276` nét → `994` nhóm), đồng thời `31` trang dương bị thiếu `oinst = -1` một phần trên nét ống.

## Định nghĩa `oinst` áp dụng (quy chuẩn user 2026-12-11, F335)

Mọi trang đều được gán lại `oinst` (`int32`, `-1` cho `label == 0`, `0..K-1` cho `label > 0`) và `octr` (`float32 (n, 2)`, trọng tâm có trọng số chiều dài của từng nhóm, `NaN` cho `-1`) bằng cùng hàm [`openstroke/obj_groups.py:stroke_networks`](../../../openstroke/obj_groups.py):

1. **Thuần lớp 100%:** `class` là thuộc tính mức nhóm — khác lớp luôn tách nhóm.
2. **Đồng nhất pattern trực quan (0 PDF layer):** tách theo loại vẽ (`stroke` vs `fill`), màu RGB (`|ΔRGB| ≤ 0,08`), độ dày nét (`tol = max(0,09, 0,22·min(w))`) và kiểu nét liền dài không đứt vs nét đứt tuần hoàn dày.
3. **Liên kết trọn mạng trong cùng `(class, pattern)`:**
   - Nối chuỗi thẳng hàng cho nét liền, nét đứt, nét chấm gạch (`dash-dot` / `dash-dot-dot`), và ống có chữ ký hiệu chèn ngang (`--HWR--`, `--CWS--`... khe tới `42 pt` trên đoạn `≥ 2,5 pt` để chữ nhỏ trong khe không chiếm mất k-NN).
   - Nối góc 45° / 90° của ống `dash-dot-dot` (ví dụ `doc000267_p0004_gt164` đã được user kiểm trực quan) vào cùng một nhóm duy nhất bằng quy tắc phân loại `r_kind = 2` theo `ink_ratio < 0,88` thay vì rơi về `solid` khi khe chấm-gạch biến thiên.
   - Giữ tách bạch tuyệt đối hai hệ ống chạy song song hoặc cắt chéo nhau hình chữ X không có điểm nối.

Toàn bộ `label`, `fcls`, `ocls`, thư mục `gt/*.json`, `folds.json` (`195` Train / `39` Val) và hình học vector gốc giữ nguyên 100% so với `plumbing_v5`.

## Bảng đếm (trước → sau)

| Tập | Trang (dương / âm) | Nét dương (`label > 0`) | Trang thiếu `oinst` (`v5` → `v6`) | Nhóm `oinst` (`v5` → `v6`) | Singleton (`v6`) |
|---|---:|---:|---:|---:|---:|
| Train | `195` (`170` / `25`) | `112.225` | `26` → `0` | `45.777` → `7.253` | `2.282` |
| Val | `39` (`33` / `6`) | `17.085` | `5` → `0` | `4.567` → `1.097` | `781` |
| **Toàn tập** | **`234` (`203` / `31`)** | **`129.310`** | **`31` → `0`** | **`50.344` → `8.350`** | **`3.063`** |

Ca kiểm chứng tiêu biểu trực tiếp từ `.npz` đã lưu:
- `doc000267_p0004_gt164` (Val — ca user soi trực quan): toàn mạng `dash-dot-dot` phía dưới cùng mọi cút 45° và chữ T gom thành đúng **`1`** nhóm thống nhất (`1.777` nét → `61` nhóm tổng toàn trang).
- `lan_hampton_ht_66d982fa_p008` (Train — hai mạng `--HWR--` và `-- --` cắt chéo nhau): `1.276` nét, `994` nhóm cũ → **`12`** nhóm, hai mạng cắt chéo tách bạch hoàn toàn.
- `lan_one_central_hcm_af136ec6_p011` (Train — nhiều tuyến song song có chữ chèn ngang): `1.142` nét, `597` nhóm cũ → **`174`** nhóm.
- `lan_vgl_1915_710cfa68_p011`: `2.942` nét, `1.809` nhóm cũ + `81` nét thiếu `oinst` → **`717`** nhóm (`0` thiếu).

## Xác minh 0 lệch

- `label` so với `plumbing_v5`: **`0`** trang lệch (`234 / 234` trùng khít).
- `label ↔ fcls`: **`0`** lệch; `label ↔ oinst`: **`0`** lệch; nhóm lẫn lớp (`mixed_class_groups`): **`0`**; `octr` lệch/NaN sai: **`0`**; trang âm bẩn `oinst`: **`0`**.
- `folds.resolve`: `Train = 195`, `Val = 39`, **`0`** cảnh báo.
- `openstroke.train.report_object_labels`: `objects 203 / 203 positive pages carry oinst; 0 without -> one object per page` (**`0` WARNING**).
- `openstroke.data.load_page(..., no_layers=True)` trên mẫu Train + Val: **OK**; zip `testzip() == None`.
