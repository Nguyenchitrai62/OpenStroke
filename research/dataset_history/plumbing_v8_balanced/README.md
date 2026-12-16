# `plumbing_v8_balanced` — Bản chia lại Train/Val cân bằng theo dự án từ `plumbing_v8_manual`

- **Nguồn gốc đóng băng (giữ nguyên 100 % không đổi 1 byte `.npz` / `gt/*.json`):** `datasets/plumbing_v8_manual` (`731` trang đã rà soát thủ công trực quan 100 %, `0` auto-label; xem [plumbing_v8_manual/README.md](../plumbing_v8_manual/README.md)).
- **Lý do tạo split mới (`F353`, user chốt phương án 2 ngày 2026-12-16):**
  Trên `plumbing_v8_manual` (`folds.json` cũ), phân bố Train (`692`) vs Val (`39`) bị lệch miền cực nặng ("học 1 kiểu, kiểm tra 1 kiểu"):
  - Toàn bộ dataset có `3` dự án xuất ống kiểu băng polyline đặc `tc=2` (`type_fs`) dài `≥ 300 pt`, nhưng `2/3` dự án (`6/7` trang, chiếm `39,0 %` tổng chiều dài ống Val) rơi hết sang Val, để lại Train chỉ `1/634` trang (`0,4 %` chiều dài ống — lệch `97,5×`).
  - `92,9 %` trang dương Train là `viewer_plumbing38`, trong khi `0 %` Val là `viewer_plumbing38`.
  - Val không có trang âm tính mặt bằng ống gió HVAC nào (`0` trang `val_neg_hvac`), nên không bắt được `118.600 pt` FP HVAC ngay trên Val.
- **Quy tắc chia mới (chia cứng theo dự án & `document_sha256`, `0` rò rỉ):**
  - Chuyển `shilla_dn` (`3` dương gồm `2` trang `tc=2` dài `1.195–2.470 pt` + `2` âm) và `tay_do` (`3` `sqlite_gt`) sang **Train**; giữ `whitex_factory` (`4` trang `tc=2` dài + `4` âm), `sheraton_dn` (`p111` thoáng + `p071`), `chicland_dn`, `parkcity_hn`, `nobu_dn` ở **Val**, bổ sung `s4_tower` (`3` `lan200`), `ds38_okr2711_bosung_plumbing` (`18` trang `viewer_plumbing38_completed` đã zoom-verify sạch), `jrp_0845` (`2` sơ đồ trục đứng) và `4` trang HVAC thuần (`neg_hvac_2025_oct_q1`, `neg_hvac_2023_les_hn`, `Y1_10-20.pdf` `2` trang) vào **Val**.

## Bảng đối chiếu bao phủ Train vs Val

| Chỉ tiêu (`731` trang) | `plumbing_v8_manual` cũ (Train / Val) | **`plumbing_v8_balanced` mới (Train / Val)** |
|---|---:|---:|
| Tổng trang (`dương` / `âm`) | `692` (`634` / `58`) vs `39` (`33` / `6`) | **`673` (`619` / `54`) vs `58` (`48` / `10`)** |
| Băng đặc `tc=2` dài (`≥ 300 pt`) | `1` pg (`0,4 %` len) vs `6` pg (`39,0 %` len) | **`3` pg / `2` dự án (`1,4 %`, `61.927 pt`) + `ribbon_aug` đa đoạn vs `4` pg / `1` dự án (`7,9 %`, `33.647 pt`)** |
| Nguồn `viewer_plumbing38` | `589` vs `0` | **`571` vs `18` (`val_viewer`, 100 % `completed`)** |
| Nguồn `sqlite_gt` | `9` (`7` dự án) vs `18` (`4` dự án) | **`12` (`8` dự án) vs `15` (`3` dự án, đủ `plan_regions`)** |
| Nguồn `lan200_curated` | `36` (`12` dự án) vs `15` (`5` dự án) | **`36` (`12` dự án) vs `15` (`5` dự án)** |
| Trang âm (`sơ đồ` / `HVAC`) | `33 / 25` vs `6 / 0` | **`33 / 21` vs `6` (`val_neg_sch`) / `4` (`val_neg_hvac`)** |
| Rò rỉ `document_sha256` / `project` / trùng `(n_shapes, true_len)` | `0 / 0 / 0` | **`0 / 0 / 0`** |
| `openstroke.folds.resolve()` | `731` trang, `0` cảnh báo | **`731` trang (`673` Train / `58` Val), `0` cảnh báo** |

## Đóng gói sẵn & tái tạo

- **Gói zip hoàn chỉnh dùng luôn (giải nén là train, không cần chạy script xử lý trên Colab):** `datasets/openstroke_plumbing_v8_balanced_data.zip` (`1.464` file = `731 .npz` + `731 gt/*.json` + `manifest.json` + `folds.json`, giải nén ra `plumbing_v8_balanced/`).
- **Tái tạo từ bản gốc `plumbing_v8_manual` khi cần:**
  ```bash
  py -3.12 research/dataset_history/plumbing_v8_balanced/apply_balanced_split.py \
    datasets/plumbing_v8_manual datasets/plumbing_v8_balanced
  ```

## Tệp lưu vết trong thư mục này
- `apply_balanced_split.py`: script tái tạo `datasets/plumbing_v8_balanced` bằng hardlink/symlink từ `plumbing_v8_manual` (`0` thay đổi bản gốc).
- `folds.json`: bảng chia fold `confirmed` (`k=1`, `fold=0` Val `58` trang, `fold=-1` Train `673` trang).
- `protocol.json`: 6 cohort theo dõi mỗi epoch (`val_lan_tc0`, `val_lan_tc2`, `val_sql`, `val_viewer`, `val_neg_sch`, `val_neg_hvac`) + `3` `train_diag_stems`.
- `split_summary.json`: thống kê đếm trang và danh sách `11` dự án Val.
