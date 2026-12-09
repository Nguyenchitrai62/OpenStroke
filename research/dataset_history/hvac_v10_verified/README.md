# Lịch sử Dataset HVAC `v10_verified` / `e13_v9_verified` (2026-12-09)

Tài liệu & bộ vết tái tạo gọn nhẹ lưu trực tiếp trong repo theo **Quy tắc 0.4 (`AGENTS.md`, user chốt 2026-12-09)** để không bao giờ thất lạc các đợt duyệt nhãn của người dùng khi rebuild dataset hoặc chuyển máy.

## 1. Xuất phát & Đầu ra trên đĩa (gitignored)

- **Bản gốc đóng băng (giữ nguyên làm đối chứng):**
  - `datasets/score_pack_v9_clean` & `datasets/e13_v8_clean` (đã qua vòng 1 duyệt nhãn `review_round1_v9_decisions.json`)
- **Bản chuẩn mới sau kiểm toán & đồng bộ (`201` trang = `188` Train + `13` Val, cùng `folds.json` `hvac10b`):**
  - `datasets/score_pack_v10_verified` (gồm `gt/*.json`, `npz/*.npz`, `review_history/`, `v10_verified_changelog.json`)
  - `datasets/e13_v9_verified` (gồm `201` `.npz`, `201` `gt/*.json`, `faces_train_v10_63f.npz`, `folds.json`, `manifest.json`, `v10_verified_changelog.json`)
  - `datasets/openstroke_hvac_v9_verified_data.zip` (`617,85 MB`, `406` file, `testzip() == None`)

## 2. Những gì đã sửa & lưu vết trong thư mục này

1. **Vòng duyệt 1 (`review_round1_v9_decisions.json`, `18,9 KB`):** lịch sử các ca đã duyệt từ đợt làm sạch `v9_clean`.
2. **Vòng duyệt 2 trên Val-13 (`review_round2_val13_decisions.json` + `review_round2_val13_cases.json`, `82,4 KB`):** `149` quyết định duyệt trực quan của người dùng:
   - `+19` đa giác GT thật bị sót (`bbox_iou = 0,946–0,998`)
   - `6` ca sửa class
   - `6` ca dựng lại đa giác CAD đúng
   - `1` ca xóa GT sai (`FN_117`)
   - Biên dịch lại đầy đủ target nét (`label`, `ocls`, `oinst`, `octr`) cho cả `8` trang Val-13 bị thay đổi.
3. **Luật tam giác Vuông-tròn do người dùng xác nhận (2026-12-09):**
   - `Duct` không bao giờ chứa tam giác nội tiếp có **1 cạnh trùng 1 cạnh của đa giác và đỉnh nằm trên cạnh đối diện** (miễn nhiễm dấu `X` ống đứng nối góc-góc và nét hatch cách nhiệt dày).
   - Nếu nối hông vào `Duct` rộng hơn → `Chân rẽ vuông tròn` (`cls = 8`); nối thẳng / đầu ống → `Concentric Reducer vuông tròn` (`cls = 6`).
   - Áp dụng & đồng bộ 100% trên cả `gt/*.json`, `faces_train_v10_63f.npz` và `ocls` / `pc_cls` của `127 / 201` trang `.npz`:
     - `700` `Duct (1) → Reducer vuông tròn (6)` *(đổi nhóm `OBJ8`)*
     - `39` `Duct (1) → Chân rẽ vuông tròn (8)` *(đổi nhóm `OBJ8`)*
     - `582` `Concentric Reducer (4) → Reducer vuông tròn (6)`
     - `13` `Chân rẽ (7) → Chân rẽ vuông tròn (8)`
     - Tổng: **`1.334` object** (`739` đổi `OBJ8`), **`1.858` nét**, **`69` piece**.
4. **Nhật ký chi tiết từng object (`v10_verified_changelog.json`, `150,2 KB`)** và **script đồng bộ/kiểm chứng (`sync_v9_verified_npz.py`)**.

## 3. Xác minh tính toàn vẹn (2026-12-09)

- `datasets/e13_v9_verified`: **`0` lệch `ocls`** trên `201 / 201` trang so với `gt/*.json`.
- `datasets/score_pack_v10_verified/npz`: **`0` lệch `ocls`** trên `201 / 201` trang so với `gt/*.json`.
- `openstroke.data.load_page(..., no_layers=True)`: nạp thành công, đọc đủ nhãn `6` và `8`.
- `datasets/openstroke_hvac_v9_verified_data.zip`: `406` file, `testzip() == None`.
