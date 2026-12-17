# `plumbing_v11_verified` + `plumbing_v11_test_okr_qc` — Bản chuẩn đồng nhất tuyệt đối Train / Val / Test (`0` chữ vector, `0` nét trắng, đồng nhất quy ước `oinst`, cân bằng `val_viewer`, F358)

- **Ngày tạo:** `2026-12-17` *(thay thế `plumbing_v10_verified` sau kiểm toán đối chiếu toàn bộ `726` trang phát hiện 4 lỗi lệch Train/Val và phân mảnh `oinst`)*
- **Bản gốc xuất phát (giữ nguyên đóng băng 100 %):** `datasets/plumbing_v9_notext` (`653` trang) & `datasets/plumbing_v9_test_okr_qc` (`73` trang), cùng nguồn Data Studio `datasets/viewer_plumbing38_20261215/labels.json` (`Line`) và `extracted/*.npz` (`line1..line10`).
- **Đầu ra trên đĩa (gitignore `datasets/`; các bản ZIP cũ `v7`/`v9`/`v10` chưa upload đã dọn sạch):**
  - Bộ Train/Val chuẩn cuối: `datasets/plumbing_v11_verified` (**`653` trang** = `572` Train + `81` Val) → **`datasets/openstroke_plumbing_v11_verified_data.zip`** (`1.308` file, **`983,7 MB`**, `testzip() == None`).
  - Bộ Test giữ kín `OKR + QC` độc lập: `datasets/plumbing_v11_test_okr_qc` (**`73` trang** = `18` `OKR2711` + `27` `CTN_QC_001-050` + `28` `CTN_QC_051-100`) → **`datasets/openstroke_plumbing_v11_test_okr_qc_data.zip`** (`148` file, **`97,1 MB`**, `testzip() == None`).

## 1. Bốn nâng cấp khắc phục triệt để lệch "học 1 kiểu, val/test 1 kiểu" (trên nền Pass-2+2b `0` chữ vector)

1. **Giữ trọn lọc chữ vector `0` chữ (`y = 0`, Pass 1 + Pass 2 + Pass 2b):**
   - Áp dụng đủ `pass2_removed_indices.json` (`57` trang, `−1.492` nét / `−6.474,5 pt`, đã duyệt mắt `100 %`; cộng dồn Pass 1 + Pass 2 = **`31.923` nét chữ / `180.515,2 pt`**).
2. **Loại sạch `191` nét màu trắng tàng hình (`RGB ≥ 0,95, width = 0,0`, `414,4 pt`) khỏi `y = 1`:**
   - Gỡ **`180` ô vuông wipeout màu trắng** bị bộ nhãn SQLite cũ dính vào `5` trang Val `parkcity_hn` (`doc000261_p0001`: `82` nét, `doc000257_p0003`: `50`, `doc000250_p0002`: `24`, `doc000257_p0004`: `15`, `doc000261_p0002`: `9`) + `11` nét trắng trên `2` trang Train (`ds_c04_01_p0004`, `lan_one_central_hcm_p010`).
   - Kết quả trực tiếp trên `val:parkcity_hn` (`9` trang): `doc000261_p0001` từ **`81` object (`75` đơn lẻ trắng) → `3` mạng ống thật (`0` đơn lẻ)**; cả dự án `medObjL` nhảy **`7,0 → 173,5 pt`**, `<50pt` tụt `64 % → 28 %`, `touchSame` **`92,8 % → 99,9 %`**.
3. **Cổng chất lượng Web `Line` + hấp thụ chấm/mẩu nhỏ theo thành phần (dứt điểm `in_progress` vỡ đoạn & `+1.899` chấm fallback giả):**
   - **Cổng chất lượng:** chỉ áp dụng gom nhóm thủ công Web `Line` khi `status ∈ {completed, submitted}`, tỉ lệ khớp chiều dài `≥ 70 %`, và **không** bị bấm rời từng đoạn `1-edge` (`not (len(objs) ≥ 15 and frac_1edge ≥ 50 %)`). Loại sạch **`29` trang `in_progress`** (`ds_dev_251_300_p0021`: `97 → 11` nhóm, `ds_c04_03_p0019`: `342 → 13` nhóm `0` đơn lẻ) và **`22` trang `1-edge-heavy`** rơi về `f346_bridged`.
   - **Hấp thụ chấm `— · —` theo thành phần:** tắt kiểm góc `24°` cho nét cực ngắn `≤ 6 pt` (`dot_tol = 2,6 pt`), gom các nét chưa khớp bằng `stroke_networks` trước rồi **chỉ hấp thụ trọn thành phần nhỏ** (`tot_L ≤ 25 pt` hoặc `≤ 2 nét & ≤ 35 pt`) nằm sát (`≤ 2,5 pt`, chấm `≤ 5 pt`: `≤ 4,5 pt`) nét `Line` đã khớp cùng hệ/màu (`921` chấm được hút về đúng ống mẹ: `ds_c04_03_p0005` từ `265 → 25` nhóm, `sing 239 → 1`; `ds_c04_01_p0014` từ `85 → 67` nhóm, `sing 30 → 11`).
   - **Độ khớp chiều dài trung vị `Line vector ↔ Line`:** **`100,0 %` (`1,0000`)** trên cả `243` trang Main lẫn `16` trang Test.
4. **Hợp nhất `f346_bridged` cùng màu chạm đầu mút + cân bằng Val có `web_line` (`0` rò rỉ):**
   - Trên mọi trang không dùng `Line` (Train + Val + Test), nối các nhánh **cùng màu (`ΔRGB ≤ 0,08`, cùng `line1..line10`) chạm đầu mút trực tiếp** qua ranh giới `type_code` (`tc=0` cắm vào `tc=2` băng đặc) hoặc khác độ dày `w` (vẫn chặn tuyệt đối ống chạy song song). Trên `val:whitex_factory` (`4` trang `tc=2`): `medObjL` nhảy **`6,1 → 2.157,9 pt`**, `<50pt` sập **`82 % → 4 %`**, `sing` **`84 % → 13 %`**, `touchSame` **`80,8 % → 98,6 %`** (`p007`: `50 → 2` mạng ống thật, `0` đơn lẻ!).
   - **Đổi `val_viewer` cân bằng và sạch hơn:** chuyển `ds38_ctn_dev400_bosung_051-100` (`11` tr, `0` `web_line`, `maxOv = 0,741`) về Train; chuyển **`ds38_ctn_dev_201-250_layered`** (`33` tr: `28` `web_line` + `5` `f346_bridged`, `0` trang âm, `0` trùng SHA, **`maxOv = 0,475`** so với mọi trang Train & Test!) sang Val cùng `ds38_ctn_dev400_bosung_251-300` (`8` tr `f346_bridged`, `maxOv = 0,370`).

## 2. Bảng đối chiếu đồng nhất toàn diện `726` trang (`v10 → v11`, `0` lệch, `0` rò rỉ)

| Tập dữ liệu (trang dương) | Số trang | Nét trắng | Tỉ lệ `web_line` | Có màu | Nét đứt | `medObjL` | Object `< 50 pt` | Đơn lẻ (`1` nét) | `touchSame` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TRAIN** (`+52` neg = `572` tr) | `520` | **`0`** | **`41,3 %`** (`215` tr) | `15 %` | `37 %` | **`107,2 pt`** | **`35 %`** | **`14 %`** | **`98,4 %`** |
| **VAL** (`+10` neg = `81` tr) | `71` | **`0`** | **`39,4 %`** (`28` tr) | `13 %` | `38 %` | **`134,5 pt`** *(v10: `52,1`)* | **`29 %`** *(v10: `47 %`)* | **`15 %`** *(v10: `29 %`)* | **`97,1 %`** |
| **TEST OKR+QC** (`73` tr) | `73` | **`0`** | **`21,9 %`** (`16` tr) | `0 %` | `43 %` | **`103,0 pt`** | **`33 %`** | **`12 %`** | **`98,1 %`** |

| Kiểm định kỹ thuật | `plumbing_v11_verified` | `plumbing_v11_test_okr_qc` |
|---|---:|---:|
| Lệch `gt/*.json ↔ .npz` / nét trắng / `oinst` liên tục | **`0`** (`653/653` khớp) | **`0`** (`73/73` khớp) |
| `openstroke.folds.resolve()` & khớp split `manifest ↔ folds` | **`0` cảnh báo** (`653/653`) | N/A |
| Rò rỉ `SHA` / `OKR` / `QC` (`Train ↔ Val ↔ Test`) | **`0 / 0 / 0`** | **`0` trùng Train/Val** |
| Nạp live `openstroke.data.load_page` + `report_object_labels` | **`6/6` PASS** (`5/5` dương đủ `oinst`) | **`1/1` PASS** |
| Soi ảnh kiểm chứng mắt sau build (`BEFORE v9` vs `AFTER v11`) | **`6/6` ĐẠT** | **`2/2` ĐẠT** |
| Gói nén ZIP (`testzip() == None`) | `openstroke_plumbing_v11_verified_data.zip` (`1.308` file, **`983,7 MB`**) | `openstroke_plumbing_v11_test_okr_qc_data.zip` (`148` file, **`97,1 MB`**) |

## 3. Tái tạo & tệp lưu vết trong thư mục này

- `build_plumbing_v11_verified.py`: script tái tạo trọn bộ `datasets/plumbing_v11_verified`, `datasets/plumbing_v11_test_okr_qc` và 2 file `.zip` từ bản đóng băng `datasets/plumbing_v9_notext` + `plumbing_v9_test_okr_qc` + `viewer_plumbing38_20261215`.
  - Lệnh tái tạo: `py -3.12 research/dataset_history/plumbing_v11_verified/build_plumbing_v11_verified.py --workers 8`
- `pass2_visual_decisions.json`, `pass2_removed_indices.json`: toàn bộ quyết định duyệt mắt & chỉ số gỡ chữ vector Pass 2 + 2b (`57` trang, `1.492` nét).
- `folds.json`, `protocol.json`, `changelog_v11_verified.json`: cấu hình chia fold cân bằng `572/81`, `report_cohorts` và nhật ký chi tiết toàn bộ trang chỉnh sửa.
