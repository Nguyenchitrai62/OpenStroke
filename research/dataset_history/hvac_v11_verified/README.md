# Lịch sử Dataset HVAC `v11_verified` / `e13_v10_verified` (2026-12-10)

Tài liệu & bộ vết tái tạo gọn nhẹ lưu trực tiếp trong repo theo **Quy tắc 0.4 (`AGENTS.md`)** để mọi chỉnh sửa GT từ Vòng duyệt 3 đều tái tạo được 100%, không bao giờ thất lạc.

## 1. Xuất phát & Đầu ra trên đĩa (gitignored)

- **Bản gốc đóng băng (giữ nguyên làm đối chứng, không sửa):**
  - `datasets/e13_v9_verified` & `datasets/score_pack_v10_verified` & `datasets/openstroke_hvac_v9_verified_data.zip`
- **Bản chuẩn mới sau Vòng duyệt 3 & đồng bộ trọn bộ (`201` trang = `188` Train + `13` Val, cùng `folds.json` `hvac10b`):**
  - `datasets/e13_v10_verified` (`201` `.npz`, `201` `gt/*.json`, `folds.json`, `folds_gt20.json`, `manifest.json`, `v11_verified_changelog.json`)
  - `datasets/score_pack_v11_verified` (`201` `gt/*.json`, `201` `npz/*.npz`, `pages.json`, `v11_verified_changelog.json`)
  - `datasets/openstroke_hvac_v10_verified_data.zip` (`406` file, `617,85 MB`, `testzip() == None`)

## 2. Tổng hợp các sửa đổi đã áp dụng (`29 / 201` trang thay đổi, `69` lượt sửa)

Nguồn quyết định: `research/dataset_history/hvac_v10_verified/review_round3_raw_closed_{cases,decisions}.json` (`168/169` quyết định duyệt trực quan + kiểm chứng ảnh `qa_v11_gt_audit.png`).

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Gộp cặp nửa tam giác `Elbow vuông` bị cắt đôi | **34 cặp** (`68 → 34` obj) | `32` cặp Train (gồm `ELBOW_068/069` trên `vw_245a1322e536_p0003` và `31` cặp tương tự cùng quy luật `rf ≤ 0,65`, `rfu ≥ 0,95`, tỷ lệ diện tích `≥ 0,85`) + `2` cặp Val-13 (`vw_e3fe1f60a5ca_p0002`, `vw_f4afa52daee9_p0004`). |
| Kéo dài `Duct` nhánh trên `vw_f4afa52daee9_p0004` sát `Chân rẽ vuông tròn` | **18 object** | Nối thẳng qua khe bích/damper mảnh `≤ 2,2 pt` đúng như người dùng duyệt trên cụm `DUCT_001..046`. |
| Xóa GT rác đã xác nhận `drop_ok` trên Train | **10 object** | `DUCT_051..055` (khe trống giữa 2 ống song song / mảnh vụn), `ELBOW_064..066` (vòng tròn riser), `ELBOW_067` (mẩu cung `1,2 pt²`), `REDUCER_104` (nếp khớp nối mềm). |
| Bổ sung đa giác CAD thật bị sót trên Val-13 | **6 object** | `doc000201_p0001_gt127` (`CHAN_RE_133` → `+1 Duct 120,6` + `+1 Eccentric Reducer 264,4`); `vw_e241de8b8f63_p0001/0002` (`REDUCER_082/083` → `+2 Concentric Reducer vuông tròn`); `doc000187_p0001_gt117` (`CHAN_RE_141/142` → `+2 Miệng gió`, giữ ngoài wall targets). |
| Sửa thiếu hậu tố `vuông tròn` | **1 object** | `vw_c94d81468c35_p0002` (`REDUCER_105`: `Concentric Reducer → Concentric Reducer vuông tròn`). |

## 3. Tệp lưu vết trong thư mục này

- `build_v11_verified.py`: script tự tái tạo toàn bộ `e13_v10_verified`, `score_pack_v11_verified` và file ZIP từ `e13_v9_verified` (không cần `val_scores.npz` hay trọng số model).
- `v11_verified_additions.json`: tọa độ đa giác CAD chính xác của 6 object bổ sung trên Val-13.
- `v11_verified_changelog.json`: nhật ký chi tiết theo từng trang và từng object, kèm thống kê biên dịch lại `label` / `ocls` / `oinst` / `octr`.

## 4. Xác minh tính toàn vẹn (2026-12-10)

- `datasets/e13_v10_verified`: **`0` lệch `ocls`, `0` vượt biên `oinst`** trên `201 / 201` trang so với `gt/*.json`.
- `datasets/score_pack_v11_verified/npz`: **`0` lệch `ocls`, `0` vượt biên `oinst`** trên `201 / 201` trang so với `gt/*.json`.
- `openstroke.data.load_page(..., no_layers=True)`: nạp thành công trên các trang đã chỉnh sửa.
- `datasets/openstroke_hvac_v10_verified_data.zip`: `406` file, `617,85 MB`, `testzip() == None`.
