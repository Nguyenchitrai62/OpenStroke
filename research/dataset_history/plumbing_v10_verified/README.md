# `plumbing_v10_verified` + `plumbing_v10_test_okr_qc` — Chuẩn `0` chữ vector (Pass 2+2b) + gom nhóm đối tượng `oinst` thủ công từ Web `Line` kết hợp `Line vector` (F357)

- **Ngày tạo:** `2026-12-17`
- **Bản gốc xuất phát (giữ nguyên đóng băng 100 %):** `datasets/plumbing_v9_notext` (`653` trang) & `datasets/plumbing_v9_test_okr_qc` (`73` trang), cùng nguồn nhãn gốc Data Studio `datasets/viewer_plumbing38_20261215/labels.json` (`Line`) và `extracted/*.npz` (`line1..line10`).
- **Đầu ra trên đĩa (gitignore `datasets/`):**
  - Bộ Train/Val chuẩn sạch: `datasets/plumbing_v10_verified` (**`653` trang** = `594` Train + `59` Val) → **`datasets/openstroke_plumbing_v10_verified_data.zip`** (`1.308` file, **`1.192,3 MB`**, `testzip() == None`).
  - Bộ Test giữ kín `OKR + QC` độc lập: `datasets/plumbing_v10_test_okr_qc` (**`73` trang** = `18` `OKR2711` + `27` `CTN_QC_001-050` + `28` `CTN_QC_051-100`) → **`datasets/openstroke_plumbing_v10_test_okr_qc_data.zip`** (`148` file, **`118,3 MB`**, `testzip() == None`).

## 1. Hai nâng cấp trọng tâm (100 % kiểm chứng trực quan bằng mắt, `0` auto-label mù)

### 1.1. Quy tắc tuyệt đối `0` chữ vector trong nhãn `y = 1` (Pass 2 + Pass 2b; `AGENTS.md §0.6`)
- **Mục tiêu:** Không gán nhãn `y = 1` cho bất kỳ chữ vector nào (kể cả chữ inline trong kiểu nét `CW/HW/HWR/HWS/PWG/PWT/TR/TX/TB/TM/MG/KI/H/M/W/C/G` hay chân chữ chạm ống); phân loại tên loại ống làm ở hậu kỳ bằng cách đối chiếu nét ống sạch cắt qua text.
- **Kiểm toán toàn diện cả 3 bộ dữ liệu:**
  - **`fire_3cls_v9_manual` (`165` trang):** kiểm tra toàn bộ ứng viên còn sót và soi mắt xác nhận **`0` chữ vector sót** (các hit hình học đều là ống đứt dạng tạ `|---|`, cung nhảy giao cắt hoặc dấu T/van — không cần rebuild FIRE).
  - **`plumbing_v9_notext` (`653` trang) + `plumbing_v9_test_okr_qc` (`73` trang):** quét toàn bộ lân cận `≤ 8,5 pt` quanh chữ Pass 1, khuôn chữ bất biến góc xoay (`nseg ≥ 4`), thành phần 1-đoạn tạo chữ (`H/T/X/A/K` bỏ qua ống dài), `KI` trên lớp `B-P-kitchen water` (`lan_jd_c48a75d3_p030`), `PWT` (`ds_c04_08_0d068ff1_p0009`), chân chéo `R` của `HWR`, chữ cung hở `G/C` (tách khỏi vòng tròn trục đứng khép kín `d_close ≤ 0,65 pt`) và chữ xoay góc `M/W`.
  - **Duyệt mắt `100 %` toàn bộ ảnh zoom:** `125/125` bảng quét ban đầu + `60/60` bảng Pass 2 (`pass2_visual_decisions.json`: `54 APPROVE`, `2 PARTIAL` lọc riêng ngoặc hố ga `ds_bs_101_150_p0012` và chữ T trục đứng `ds_c04_05_p0037`, `4 REJECT` bảo vệ khớp nối ống đôi & bẫy nước) + `21/21` bảng Pass 2b.
  - **Kiểm chứng chéo độc lập qua `Line`:** rà toàn bộ nét `y = 1` không khớp `Line` trên `274` trang khớp tốt và xác nhận **`0` chữ vector ẩn sót lại**.
  - **Kết quả gỡ sạch Pass 2 + 2b:** **`57` trang** (`48` Main: **`−1.320` nét / `−5.673,5 pt`**; `9` Test: **`−172` nét / `−801,0 pt`**; tổng **`−1.492` nét / `−6.474,5 pt`**), `0` nét ống / van / cút / mũi tên bị đụng. **Cộng dồn Pass 1 (`v9`) + Pass 2 (`v10`):** **`31.923` nét chữ vector (`180.515,2 pt`)** đã được làm sạch hoàn toàn.

### 1.2. Gom nhóm đối tượng `oinst` thủ công từ nhãn Web `Line` kết hợp `Line vector`
- **Bối cảnh:** Trên web gán nhãn Data Studio (`labels.json`), tập nhãn **`Line`** (`414` `completed` + `12` `submitted` + `55` `in_progress` = `481` trang, `10.865` đối tượng) đã được người gán nhóm thủ công từng item mạng ống liên thông chính xác tới `0,00 pt` (dù lưu tên lớp `line1..line8`, hỗ trợ cả đồ thị `line_edges` lẫn polyline hở tuần tự). Ngược lại, `Line` có một số sơ đồ 3D đẳng trục (vd. `ds_dev_101_150_p0003/p0012`) và bỏ sót vài nhánh phụ trên ~15 trang, trong khi `Line vector` có nét 2D đầy đủ nhưng lại chỉ đánh các nét nhỏ nên gom nhóm thuần hình học dễ dính chùm các tuyến ống hành lang/căn hộ chạy sát nhau.
- **Cơ chế kết hợp lai v3 (bảo toàn 100 % ưu điểm cả hai nguồn):**
  1. Giữ nguyên tập nét dương 2D sạch (`y = 1`, `0` chữ vector, `0 %` rò sơ đồ 3D) từ `Line vector` đã rà soát.
  2. Ánh xạ `oinst` từ các đối tượng `Line` lên từng nét `y = 1` bằng **bộ khớp lấy mẫu dọc cung + hợp các cạnh của cùng đối tượng `Line`** (bước `~4 pt`, kiểm khoảng cách vuông góc & góc tiếp tuyến — xử lý trọn vẹn ống trục dài `300–800 pt` đi qua nhiều ngã ba lẫn góc vuông chữ L).
  3. Các nét/nhánh chưa được `Line` phủ (hoặc trang không có `Line`) tự động rơi về `stroke_networks` (F346+) có tôn trọng tách hệ gốc `line1..line10` trong `extracted/*.npz`, không bao giờ trộn lẫn hai tuyến khác hệ và không làm mất 1 nét ống nào.
- **Phạm vi & độ khớp thực đo:**
  - Áp dụng thành công trên **`314` trang** (**`290` trang Train** [`160` `completed` + `130` `submitted`] + **`24` trang Test** [`22` `completed` + `2` `submitted`]).
  - **Độ khớp chiều dài nét `Line vector ↔ Line`:** trung vị **`99,66 %`** (trung bình `96,12 %`) trên Train và trung vị **`99,89 %`** (trung bình `99,70 %`) trên Test.
  - Số nhóm `oinst` tăng từ `13.186 → 16.999` (Main) và `1.378 → 1.830` (Test) do tách sạch các chùm hành lang/căn hộ bị dính lớn ở v9 (vd. `ds_c04_01_p0014`: `35 → 85` nhóm; `ds_c04_03_p0019`: `13 → 342` nhóm; `ds_okr2711_p0020`: `1 → 14` nhóm).

## 2. Bảng tổng hợp & xác minh toàn diện (`v9 → v10`, `0` lệch, `0` rò rỉ)

| Hạng mục | `plumbing_v10_verified` (Train/Val) | `plumbing_v10_test_okr_qc` (Test giữ kín) |
|---|---:|---:|
| Tổng số trang | **`653`** (`594` Train / `59` Val) | **`73`** (`18` OKR + `55` QC) |
| Trang dương / trang âm | Train `542 / 52`; Val `49 / 10` (`6` sch + `4` HVAC) | `73 / 0` |
| Val / Test cohorts | `val_viewer 19`, `val_sql 15`, `val_lan_tc0 11`, `val_lan_tc2 4`, `val_neg_sch 6`, `val_neg_hvac 4` | `test_okr2711 18`, `test_qc_001_050 27`, `test_qc_051_100 28` |
| Gỡ chữ vector Pass 2+2b (thêm sau v9) | **`48` trang** (`46` Tr + `2` Va; **`−1.320` nét / `−5.673,5 pt`**) | **`9` trang** (**`−172` nét / `−801,0 pt`**) |
| Cộng dồn gỡ chữ vector (Pass 1 + Pass 2) | **`−26.654` nét / `−151.720,1 pt`** | **`−5.269` nét / `−28.795,0 pt`** |
| Trang gom nhóm thủ công Web `Line` | **`290` trang Train** (trung vị khớp **`99,66 %`**) | **`24` trang Test** (trung vị khớp **`99,89 %`**) |
| Nét dương (`v9 → v10`) | `602.157 → 600.837` (`4.269.566,8 pt`) | `83.928 → 83.756` (`483.818,9 pt`) |
| Nhóm đối tượng `oinst` (`v9 → v10`) | `13.186 → 16.999` (`sing 2.891 → 4.702`) | `1.378 → 1.830` (`sing 173 → 320`) |
| Lệch `gt/*.json ↔ .npz` & liên tục `oinst` | **`0`** (`653/653` khớp tuyệt đối) | **`0`** (`73/73` khớp tuyệt đối) |
| `openstroke.folds.resolve()` | **`0` cảnh báo** | **`0` cảnh báo** |
| Rò rỉ SHA / `OKR` / `QC` (`Tr↔Va↔Te`) | **`0 / 0 / 0`** | **`0` trùng Train/Val** |
| Kiểm tra nạp live `openstroke.data.load_page` | **`5/5` mẫu đa dạng PASS** (`5/5` dương đủ `oinst`) | **`1/1` PASS** |
| Kiểm tra mắt sau build (BEFORE v9 vs AFTER v10) | **`6/6` trang mẫu ĐẠT** | **`2/2` trang mẫu ĐẠT** |
| Gói nén ZIP (`testzip() == None`) | `openstroke_plumbing_v10_verified_data.zip` (`1.308` file, **`1.192,3 MB`**) | `openstroke_plumbing_v10_test_okr_qc_data.zip` (`148` file, **`118,3 MB`**) |

## 3. Tái tạo & tệp lưu vết trong thư mục này

- `build_plumbing_v10_verified.py`: script tái tạo trọn bộ `datasets/plumbing_v10_verified`, `datasets/plumbing_v10_test_okr_qc` và 2 file `.zip` từ bản đóng băng `datasets/plumbing_v9_notext` + `plumbing_v9_test_okr_qc` + `viewer_plumbing38_20261215`.
  - Lệnh tái tạo: `py -3.12 research/dataset_history/plumbing_v10_verified/build_plumbing_v10_verified.py --workers 8`
- `pass2_visual_decisions.json`: quyết định duyệt trực quan bằng mắt cho toàn bộ `61` ca Pass 2 + 2b (không nhúng ảnh).
- `pass2_removed_indices.json`: danh sách chỉ số nét chữ vector chính xác đã gỡ thêm trên `57` trang (`1.492` nét).
- `folds.json`, `protocol.json`, `changelog_v10_verified.json`: cấu hình fold, protocol theo dõi 6 cohort và nhật ký chi tiết `307` trang Main + `32` trang Test có cập nhật.
