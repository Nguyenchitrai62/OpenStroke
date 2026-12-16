# `plumbing_v9_notext` + `plumbing_v9_test_okr_qc` — Bản chuẩn sạch chữ vector SHX, sạch `OKR/QC` và sạch `neg_hvac` (F356)

- **Ngày tạo:** `2026-12-16`
- **Bản gốc xuất phát (giữ nguyên đóng băng 100 %):** `datasets/plumbing_v8_balanced` (`731` trang, bản thân giữ nguyên `.npz` của `datasets/plumbing_v8_manual` đã rà soát thủ công `100 %`).
- **Đầu ra trên đĩa (gitignore `datasets/`):**
  - Bộ Train/Val chuẩn sạch: `datasets/plumbing_v9_notext` (**`653` trang** = `594` Train + `59` Val) → **`datasets/openstroke_plumbing_v9_notext_data.zip`** (`1.308` file, **`1.162,1 MB`**, `testzip() == None`).
  - Bộ Test giữ kín `OKR + QC` độc lập: `datasets/plumbing_v9_test_okr_qc` (**`73` trang** = `18` `OKR2711` + `27` `CTN_QC_001-050` + `28` `CTN_QC_051-100`) → **`datasets/openstroke_plumbing_v9_test_okr_qc_data.zip`** (`148` file, **`114,6 MB`**, `testzip() == None`).

## 1. 3 nhóm sửa lỗi đã áp (100 % kiểm chứng trực quan bằng mắt, `0` auto-label mù)

1. **Tách sạch `100 %` `73` trang `OKR` + `QC` sang bộ Test giữ kín (`plumbing_v9_test_okr_qc`):**
   - Gỡ toàn bộ `18` trang `OKR2711_BOSUNG_PLUMBING.pdf`, `27` trang `CTN_QC_001-050_LAYERED.pdf` và `28` trang `CTN_QC_051-100_LAYERED.pdf` khỏi Train/Val.
   - Loại bỏ thêm **`3` trang bản sao hình học gần trùng (`ov = 0,889–0,930`)** trong Train (`ds_dev_051_100_39da3fe6_p0005`, `ds_dev_051_100_39da3fe6_p0027`, `doc000270_p0002_gt167`) để bộ Test `OKR/QC` không có bất kỳ bản sao nào lọt vào Train.
   - Thay `val_viewer` trong Val bằng **`19` trang `viewer_plumbing38` sạch ít chồng lấn nhất** (`CTN_DEV400_BOSUNG_051-100.pdf` `11` trang + `CTN_DEV400_BOSUNG_251-300.pdf` `8` trang; `mean_max_layer_jacc = 0,18`).

2. **Loại bỏ `2` trang âm `neg_hvac` gán nhãn sai (chứa mạng ống nước lạnh / nước ngưng / ống gas 1D thật):**
   - Loại `neg_hvac_2025_oct_q1_f7616579_p012` (`96 %` là `MEP-M-CHILLED F/R-25`, `MEP-M-CONDENSATE-25D`, `MEP-M-REFRIGERANT-35R`) và `neg_hvac_2023_les_hn_f3a6e0ea_p038` (`99 %` là `JRP-MVAC-REF`, `JRP-AC-DRAIN`).
   - Đã soi mắt xác minh sạch toàn bộ `62/62` trang âm còn lại (gồm `neg_hvac_e13_vw_be293cae71c9_p0001` chỉ có chấm trục lưới `M-REF`).
   - Thay `2` trang bị loại ở `val_neg_hvac` bằng `2` dự án HVAC ống gió thuần độc lập (`TB1.pdf` `neg_hvac_e13_doc000201_p0001_gt127` + `HVAC_MatBang__pages_001-004.pdf` `neg_hvac_e13_vw_d71a65facbdc_p0001`), giữ đúng **`4` trang `val_neg_hvac` thuần ống gió**.

3. **Lọc chữ vector SHX chèn trong nét ống (`TR`, `TB`, `TX`, `TM`, `MG`, `H`, `CW`, `HW`, `SV`, `PWG`, `HWR`, `HWS`, `K`...) với kiểm chứng trực quan `100 %` (`201/201` trang ứng viên):**
   - Quét tiếp xúc đoạn-đến-đoạn chính xác (`tol = 0,42 pt`) có bảo vệ `100 %` mũi tên hướng chảy `--->--->` (`nseg == 1, L ≥ 5,2 pt` & chevron đứng riêng) và bắt đủ chữ cặp chạm ống (`B` trong `TB`).
   - Duyệt ảnh zoom 4 khung bằng mắt trên toàn bộ **`201/201` trang ứng viên** (`visual_text_decisions.json`):
     - **`60` trang `APPROVE`:** chữ vector thuần `100 %`, không đụng 1 nét ống / mũi tên / cút / van nào.
     - **`5` trang `CURED_PARTIAL`:** sửa lọc phẫu thuật (bỏ `2` chấm trục tròn `nseg ≥ 8` trên `ds_c04_05_p0005` & `ds_bs_351_400_p0001`, bỏ `1` đoạn ống/gạch song song `1-seg` trên `ds_c04_06_p0006` & `ds_bs_351_400_p0019`, bỏ cút 90° `2-seg` trên `ds_bs_251_300_p0001`) rồi soi ảnh lại xác nhận `100 %` sạch.
     - **`136` trang `REJECT` (`135` + `1` `lan_jd_c48a75d3_p030`):** giữ nguyên tuyệt đối `100 %` từng byte (tránh đụng chấm trục đứng, cút vuông nét đứt, van, mũi tên).
   - **Tổng xóa sạch:** **`65` trang** (`56` trong `plumbing_v9_notext`: **`25.334` nét chữ / `146.046,6 pt`**; `9` trong `plumbing_v9_test_okr_qc`: **`5.097` nét chữ / `27.994,0 pt`**; tổng **`30.431` nét chữ / `174.040,6 pt`**), đồng bộ lại `label`, `fcls`, `oinst` (`stroke_networks` bảo toàn tách hệ `line1..line10`), `ocls`, `octr` và `gt/*.json`.

## 2. Bảng tổng hợp & xác minh (`0` lệch, `0` rò rỉ)

| Hạng mục | `plumbing_v9_notext` (Train/Val) | `plumbing_v9_test_okr_qc` (Test giữ kín) |
|---|---:|---:|
| Tổng số trang | **`653`** (`594` Train / `59` Val) | **`73`** (`18` OKR + `55` QC) |
| Trang dương / trang âm | Train `542 / 52` (`33` sch + `19` HVAC); Val `49 / 10` (`6` sch + `4` HVAC) | `73 / 0` |
| Val cohorts (`59` trang) | `val_viewer 19`, `val_sql 15`, `val_lan_tc0 11`, `val_lan_tc2 4`, `val_neg_sch 6`, `val_neg_hvac 4` | `test_okr2711 18`, `test_qc_001_050 27`, `test_qc_051_100 28` |
| Số trang gỡ chữ SHX | **`56`** (`−25.334` nét / `−146.046,6 pt`) | **`9`** (`−5.097` nét / `−27.994,0 pt`) |
| Nét dương / chiều dài / nhóm `oinst` | `602.157` nét / `4.275.240,3 pt` / `13.186` nhóm | `83.928` nét / `484.619,9 pt` / `1.378` nhóm |
| Lệch `gt/*.json ↔ .npz` | **`0`** (`653/653` khớp tuyệt đối) | **`0`** (`73/73` khớp tuyệt đối) |
| `openstroke.folds.resolve()` | **`0` cảnh báo** | **`0` cảnh báo** |
| Rò rỉ SHA / dự án / `OKR` / `QC` | **`0 / 0 / 0 / 0`** | **`0` trùng Train/Val** |
| Gói nén ZIP (`testzip() == None`) | `openstroke_plumbing_v9_notext_data.zip` (`1.308` file, `1.162,1 MB`) | `openstroke_plumbing_v9_test_okr_qc_data.zip` (`148` file, `114,6 MB`) |

## 3. Tái tạo & tệp lưu vết trong thư mục này

- `build_plumbing_v9_notext.py`: script tái tạo trọn bộ cả `datasets/plumbing_v9_notext`, `datasets/plumbing_v9_test_okr_qc` và 2 file `.zip` từ bản đóng băng `datasets/plumbing_v8_balanced`.
- `visual_text_decisions.json`: quyết định duyệt trực quan bằng mắt cho toàn bộ `201/201` trang ứng viên (không nhúng ảnh).
- `removed_shape_indices.json`: danh sách chỉ số nét chữ vector SHX chính xác đã gỡ trên `65` trang duyệt qua (`30.431` nét).
- `folds.json`, `protocol.json`, `changelog_v9_notext.json`: cấu hình chia fold, 6 cohort theo dõi và nhật ký chi tiết toàn bộ trang chỉnh sửa/loại/tách test.
