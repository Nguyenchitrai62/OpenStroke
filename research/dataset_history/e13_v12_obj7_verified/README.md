# Dataset `e13_v12_obj7_verified` (HVAC 7 lớp đối tượng cơ sở — đã xác minh 0 lệch)

- **Ngày tạo:** 2026-12-18 (quyết định user chốt Phương án 2 — 7 lớp cơ sở sạch + hậu tố `vuông tròn` / góc `Elbow` & `Miệng gió` bằng logic hình học nhẹ).
- **Bản gốc xuất phát (giữ đóng băng nguyên vẹn):**
  - `datasets/e13_v10_verified` (`201` trang `.npz`, `26.832.775` nét)
  - `datasets/score_pack_v11_verified/gt/*.json` (nguồn GT đã duyệt phân biệt `Concentric Reducer vuông tròn` vs `Eccentric Reducer vuông tròn`).
- **Đầu ra trên đĩa (gitignored):**
  - Thư mục: `datasets/e13_v12_obj7_verified/` (`201` `.npz`, `201` `gt/*.json`, `manifest.json`, `folds.json`, `folds_gt20.json`)
  - File nén Colab: `datasets/openstroke_hvac_v12_obj7_verified_data.zip` (`405` file, `698,9 MB`, `zipfile.testzip() == None`).

## 1. Quy tắc gộp lớp động (`manifest.json["obj_class_names"]`)

Toàn bộ nhãn đến từ dataset (không gán cứng tên lớp trong model/trainer, theo `AGENTS.md §0.5`). `manifest.json` khai báo đúng `8` mục (`0 = other` + `7` lớp đối tượng cơ sở):

| ID (`ocls`) | Tên lớp (`obj_class_names`) | Nguồn ánh xạ từ `e13_v10_verified` (`ocls` cũ) |
|---:|---|---|
| `0` | `other` | `0` (nền / không phải ống gió) |
| `1` | `Duct` | `1` (`Duct`) |
| `2` | `Elbow` | `2` (`Elbow`, `Elbow 90`, `Elbow 45`, ...) |
| `3` | `Elbow vuông` | `3` (`Elbow vuông`, `Elbow vuông 90`, ...) |
| `4` | `Concentric Reducer` | `4` (`Concentric Reducer`) + các object `6` có GT là `Concentric Reducer vuông tròn` (`5.060` object) |
| `5` | `Eccentric Reducer` | `5` (`Eccentric Reducer`) + các object `6` có GT là `Eccentric Reducer vuông tròn` (`56` object) |
| `6` | `Chân rẽ` | `7` (`Chân rẽ`) + `8` (`Chân rẽ vuông tròn`) |
| `7` | `Tee` | `9` (`Tee`) |

- **Lưu ý về `Miệng gió`:** Kiểm toán toàn bộ GT cho thấy `1.708 / 1.708 (100 %)` `Miệng gió` nằm lồng trong hoặc áp hông `Duct` (`0` nét mang `ocls=10` trong `.npz`). `Miệng gió` và các hậu tố hình học (`vuông tròn`, góc `Elbow`) được giữ ở tầng hậu kỳ hình học siêu nhẹ (`openstroke/hvac_e2e_poly.py`, tái dùng `_apply_exact_v_triangle_rule`, `hf._tag_square_to_round`, `_apply_sidewall_mieng_gio`, `hf.detect_inner_mieng_gio`).
- `18` object hiếm có `gt_name == 'Miệng gió'` ở cùng chỉ số `oinst` với `old_ocls` `1` (`3` ca) hoặc `3` (`15` ca) giữ nguyên `old_ocls` gốc (`Duct` / `Elbow vuông`); toàn bộ `5.116 / 5.116` object `old_ocls == 6` đều khớp chính xác trực tiếp với `gt/*.json` (`0` ca chưa phân giải).

## 2. Phân bố lớp sau đồng bộ (`201` trang: `188` Train / `13` Val)

| ID | Tên lớp | Số object Train (`188` trang) | Số object Val (`13` trang) | Tổng object |
|---:|---|---:|---:|---:|
| `1` | `Duct` | `36.872` | `1.510` | `38.382` |
| `2` | `Elbow` | `10.691` | `407` | `11.098` |
| `3` | `Elbow vuông` | `510` | `34` | `544` |
| `4` | `Concentric Reducer` | `11.228` | `370` | `11.598` |
| `5` | `Eccentric Reducer` | `2.316` | `88` | `2.404` |
| `6` | `Chân rẽ` | `15.087` | `773` | `15.860` |
| `7` | `Tee` | `400` | `54` | `454` |
| **Tổng** | **7 lớp cơ sở** | **`77.104`** | **`3.236`** | **`80.340`** |

## 3. Kết quả kiểm tra xác minh

- **Số trang xử lý / thay đổi:** `201 / 201` trang (`198` trang có thay đổi `ocls`, `28.535` nét đổi `ocls`).
- **Đồng bộ `gt/*.json` ↔ `.npz`:** `80.340 / 80.340` đối tượng khớp hoàn toàn, **`0` lệch**.
- **Kiểm tra `folds.resolve`:** `0` cảnh báo trên `folds.json` (`188` Train / `13` Val: `GT5 + VW8`).
- **Kiểm tra `load_page` trực tiếp:** `5 / 5` trang mẫu nạp sạch không lỗi, `ocls` nằm gọn trong `[0..7]`.

## 4. Tái tạo

Chạy lại toàn bộ quy trình build + kiểm tra + nén `.zip` từ bản đóng băng `datasets/e13_v10_verified` + `datasets/score_pack_v11_verified`:

```powershell
py -3.12 research/dataset_history/e13_v12_obj7_verified/build_e13_v12_obj7.py
```

Nhật ký chi tiết từng trang được lưu trong `research/dataset_history/e13_v12_obj7_verified/changelog.json`.
