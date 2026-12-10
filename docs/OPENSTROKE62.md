# OpenStroke62: Khối Object nhận ngữ cảnh cạnh thân + kéo cụm đa bước `same_l1` (`openstroke62-poly` & `openstroke62-line`)

Sổ cái: F319 (`E178` `ALL-201` + `0875 EAG = 0 pt` + vá ngân sách FG `dashize_window`), F320 (`E179-poly` đánh giá nhanh + tinh chỉnh `v0.61.5`), **F321** (đánh giá toàn bộ `E179-poly` `ALL-201` + `7/7 OOD` + chẩn đoán `vw_f4af p4` / `NOXH1 hop≥2` + thiết kế `OpenStroke62` & tăng cường vi-nét đứt toàn hệ). Giả thuyết: **H200** (`E180-poly` trên `e13_v10_verified` / `E180-line`).
Code:
- `openstroke/models/openstroke62_obj.py`: `UnifiedObjectRefinerV62`, `object_centric_loss_v62`, `OpenStroke62Poly`, `OpenStroke62Line`.
- `openstroke/models/openstroke51.py`, `openstroke/models/openstroke58_line.py`: truyền ngữ cảnh cạnh đã tính sẵn ở thân (`_v62_ctx`: `e_state`, `r_ext`, `r_geo_l1`, `aff_logit`) vào `_after_belief` và xóa ngay trong `finally` (`0` rò VRAM).
- `openstroke/data.py`: mở rộng `dashize_window` cho HVAC vi-nét đứt toàn hệ (`50 %` lượt Mode-1 bung `80–100 %` số `Duct` thẳng thành vi-nét đứt trong khi giữ `Elbow/Reducer` liền, cân bằng `50/50` ngân sách FG/BG).
- `openstroke/models/openstroke61_obj.py`: bộ lọc `shared_strokes` theo chiều dài (`≤ 0,65 × max_len`) và số nét chạm (`≥ 2`) trong `decode_objects_v61`.
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/infer.py`, `openstroke/score_all.py`, `openstroke/speed_report.py`, `openstroke/gpu.py`, `openstroke/ribbon.py`, `tools/push_all.py`.

Test: `tests/test_os62_obj.py` (khớp bước 0 `< 1e-5` trực tiếp trên checkpoint thật `E178`, `E179`, `E177`, `E173` & `E176`; kéo đa bước `hop = 1..10` với `0` rò EAG/BG; bất biến 8 phép đối xứng + đảo chiều + hoán vị cạnh + `0` layer với trọng số ngẫu nhiên khác `0` và `v62_ctx` khác `0`; đảm bảo `z_final` sạch 100 % ở `obj_mask_p = 1,0`; lọc `shared_strokes`; 3 bước train CPU cho cả `-poly` & `-line`). Model: `model=openstroke62-poly` | `model=openstroke62-line`.
Ký hiệu: Val13 (`5` GT + `8` Viewer), `ALL-201` (`188` Train + `13` Val), `POLY50` / `POLY75` / `FULL`, `decode_objects_v61` (`IoU50 / IoU75 / FULL95` thuần model không qua `hvac_faces`, `0` `6cls`), `OOD7`, `NOXH1` (`1.TKCS-NOXH1-HVAC [9]`).

## 1. Bằng chứng

Toàn bộ các nút thắt đo trực tiếp từ đánh giá đầy đủ `E179-poly` (`OpenStroke61-Poly`, `v0.61.0`, `0` loss `6cls`) trên `Train-188 + Val-13 = ALL-201`, đủ `7/7` trang OOD mù, `NOXH1 [9]`, và probe nội bộ `UnifiedObjectRefinerV61`:

| Đo / Chẩn đoán trực tiếp trên `E179-poly` & `E178` | Số đo thật | Nguồn |
|---|---|---|
| `E179-poly` (`0` `6cls`) thắng `E178` trên `6/6` trang OOD mù & trên cụm thuần model khắt khe | `PDF da ghep = 0 fp` ở cả `@0,35/@0,50/@0,65` (`E178: 1 fp`); `VME = 60/54` (`E178: 54/53`); `MB TH4 = 162 / 0 fp` (`E178: 142`); `M-MH / 9062 = 0 fp`; thuần model `decode_objects_v61 @0,70`: **`IoU75 = 0,7657`** (`P +6,9 pp` vs `E178 0,7603`) và **`FULL95 = 0,7095`** (`+1,42 pp` vs `E178 0,6953`), giảm `-411` cụm dư | F320 / F321 |
| **Nút thắt 1 — Gộp quá tay ở ngã bích dày trên `vw_f4afa52daee9_p0004`:** | Riêng `vw_f4af p4` có **`37` cụm gộp quá tay ăn mất `114` object GT** (so với `E178`: `16` cụm ăn `33` GT → chênh `81` GT = `2,5 %` toàn Val-13!). Tách biến bỏ cạnh `contact_only` làm `F2` tụt `0,753 → 0,724` (`P -13,7 pp`), chứng minh lỗi không ở cạnh `contact` mà vì `v61` **bỏ phí `e_state (32D)`, `r_ext (6D)`, `r_geo_l1 (10D)`, `aff_logit (1D)` của thân** và **chưa có ngữ cảnh cạnh kề tại bích chung** | F321 |
| **Nút thắt 2 — Kéo ứng viên `1-hop` chưa tới vi-nét đứt `hop = 2..60` trên `NOXH1 [9]`:** | Probe nội bộ `E179-poly` trên `NOXH1 [9]`: **`0 / 64.122` nét nền vào `in_cand`**, còn **`288 / 1.369` vi-nét đứt gần Elbow vào `in_cand` được nâng `delta_obj` tới `+3,841` (`p90 = +1,815`)**; toàn bộ `1.081` vi-nét đứt ở `hop = 2..60` có `delta = 0,000` **chỉ vì `pull-in` dừng ở 1-hop**! Đồng thời `E179` train trước bản vá `dashize_window v0.61.4` (`FG_share` micro-dash cũ chỉ `0,18 %`) và chưa có mẫu bung `80–100 %` toàn hệ `Duct` | F319 / F321 |
| **Nút thắt 3 — Nhiễu `trig_obj` làm bẩn `z_final` & 1-hop không khóa `same_l1` rò `0875 EAG @0,35`:** | `E179` bị `lovasz_loss` tăng gấp đôi (`0,089 → 0,165`) làm tụt `Val-13 @0,50` `-0,26 pp`, và ở `@0,35` trên `0875` bị rò `19 fp` (`raw_EAG 696 pt`) do 1-hop kéo qua cạnh `contact` khác bút; ở `@0,50` là `4 fp` (`fp_EAG 44 pt`), `@0,65` sạch `raw_EAG = 0 pt` | F320 / F321 |
| **Nút thắt 4 — `shared_strokes` rộng tay & `openstroke scores` chưa xuất cạnh cho `v61`:** | Điều kiện `len(nbr_objs) == 1` trong `decode_objects_v61` chép nhầm thành ống dài (`2.806` nét), kéo `FULL95` từ `0,699 → 0,437`; `score_all.py` chỉ kiểm `edge_mlp` nên `all_scores.npz` `201` trang chưa lưu `__eij/__elog` cho `v61` | F321 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Dùng dataset sạch mới nhất **`datasets/e13_v10_verified`** (`F318`: `0` lệch `GT ↔ .npz`, đã nối `18` `Duct` trên `vw_f4af p4` + gộp `34` cặp `Elbow vuông` bị cắt đôi; cùng `folds.json` `hvac10b` để đối chứng trực tiếp trên cả `v9` & `v10`). Thay đổi là **gộp 4 cơ chế đồng bộ** trong `UnifiedObjectRefinerV62` + `dashize_window` (có thể tách ablation từng phần bằng `openstroke61-poly` `v0.61.5` trên cùng `e13_v10_verified`).

| Bài học (F319 / F320 / F321) | Cơ chế `OpenStroke62` (`obj_v62`, dùng chung `-poly` & `-line`) | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Bỏ `EdgeHeadV48` làm mất thông tin thân `e_state + r_ext + r_geo_l1 + aff_logit` & thiếu ngữ cảnh bích kề → gộp `37` cụm (`114` GT) trên `vw_f4af p4` | **Bộ mã hóa cạnh giàu ngữ cảnh thân (`131D → 64 → 32`) + tổng hợp cạnh kề loại-chính-nó 1 bước đối xứng tuyệt đối (`leave-edge-out incident-edge context`):** nối thêm `r_ext (6D) + r_geo_l1 (10D) + deg2 (2D) + aff1 (1D, detach) + e_state_proj (16D)` (toàn bộ có sẵn từ thân, `0` chi phí tính lại) → `edge_enc` → tính trung bình cạnh kề `nbr_i, nbr_j` ở 2 đầu mút `(i, j)` trừ chính cạnh đang xét → `[e_hid, 0.5*(nbr_i+nbr_j), |nbr_i-nbr_j|]` → `edge_mlp (96→32→1)` → `same_obj_logit`; kết hợp loss biên cứng **`70 %` trọng số `diff_obj_fg` trên cạnh cùng bút `same_l1`** (`0,65×ld + 0,35×lb`) | Nâng thuần model `decode_objects_v61` Val-13 **`IoU50 F2 ≥ 0,930` (`P ≥ 0,88, R ≥ 0,945`)**, **`IoU75 ≥ 0,795`**, **`FULL95 ≥ 0,745`**; giảm số cụm gộp nhầm trên `vw_f4af p4` từ `37` xuống **`≤ 15`** (`OBJECTS mx ≥ 0,86`) | `decode_objects_v61 IoU50 < 0,915` HOẶC `vw_f4af p4 OBJECTS mx < 0,82` |
| Kéo `1-hop` chỉ chạm được `288/1.369` vi-nét đứt `NOXH1` gần Elbow; `1.081` nét ở `hop = 2..60` không vào `in_cand`; 1-hop khác bút rò `0875 EAG @0,35` | **Kéo thành phần liên thông đa bước `same_l1` ngay trên GPU (`Multi-Hop same_l1 CC Pull-In`):** chạy `shiloach_vishkin_cc(iters=16)` trên riêng các cạnh **`same_l1 & (same_p ≥ 0,65)`** (cùng bút vẽ trực quan, `0` PDF layer), kéo trọn mọi thành phần có hạt tin cậy **`comp_max_p ≥ 0,35`** và kích thước có chặn **`2 ≤ cnt ≤ 512`** vào `in_cand` trong 1 lượt GPU (cạnh khác bút chỉ cho 1-hop cực chắc `same_p ≥ 0,85 & (gk & 15) > 0`). Trên `0875 EAG` (`0 % same_l1`) và vi-nét đứt nền cô lập (`comp_max_p < 0,35`), **bằng `0 %` rò nền** | **`NOXH1 [9]` đạt `≥ 8/10` Duct (`micro_R ≥ 0,75`, `0 pt` FP `@0,50`)**, đồng thời giữ **`0875 @0,50 fp_EAG ≤ 20 pt` (`raw_EAG ≤ 30 pt`)** và **`@0,35 fp_EAG ≤ 50 pt`** (triệt tiêu rò `@0,35` của `E179`) | `NOXH1 < 6/10` Duct HOẶC `0875 @0,50 fp_EAG > 50 pt` HOẶC `0875 @0,35 fp_EAG > 150 pt` |
| `trig_obj` trực tiếp trên `z_final` làm tăng đôi `lovasz_loss` (`0,089 → 0,165`) và che `30 %` chưa đủ mô phỏng mất cả dãy thành ống vi-nét đứt | **`z_final` sạch 100 % + Auxiliary Multi-Hop Object Denoising (`0,25 × l_den`) + Whole-System Micro-Dash Augmentation (`openstroke/data.py`):** `z_final = b_s + delta_obj` luôn chạy trên `b_s` sạch; nhánh khử nhiễu chạy riêng `0,25 × l_den` với mức che rộng **`30–70 %`** thành viên dương + `4 %` BG giả; đồng thời `dashize_window` (`v0.61.4` + `F321`) cân bằng `50/50` FG/BG (`100×` FG micro-dash) và `50 %` lượt Mode-1 bung **`80–100 %` toàn hệ `Duct` thẳng** (khớp đúng chế độ `l1_loo_p ≈ 0,05` của `NOXH1`) | `lovasz_loss` giảm sạch về **`≤ 0,10`** (như `E178`), **Raw Val-13 F2 `≥ 0,960`**, **Val-13 hậu kỳ `POLY50 ≥ 93,2 %`**, **`ALL-201 ≥ 92,8 %`** (không cần `6cls`, giữ `0/201` sập), `FULL @0,25 ≥ 0,72` | `lovasz_loss > 0,13` HOẶC `Raw Val-13 F2 < 0,956` HOẶC `ALL-201 < 92,3 %` |
| `shared_strokes` chép nhầm thành ống dài & `score_all.py` bỏ qua `__eij/__elog` của `v61/v62` | Lọc `shared_strokes` trong `decode_objects_v61` yêu cầu chạm **`≥ 2` nét** của object kề và **`len ≤ 0,65 × neighbor_max_len`**; cập nhật `openstroke/score_all.py` & `speed_report.py` xuất đủ `__eij/__elog` cho `obj_refiner_v61` và `obj_refiner_v62` trên toàn bộ `201` trang `all_scores.npz` | `shared_boundary=True` bảo toàn bích chung mà **không tụt `FULL95`**; đo được `decode_objects_v61` thuần model trên đủ **`ALL-201`** sau `openstroke scores` | `shared_boundary=True` làm tụt `FULL95 > 0,01` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke60-Poly` / `OpenStroke60-Line` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; `0` PyMuPDF). Toàn bộ `UnifiedObjectRefinerV62`, `object_centric_loss_v62` và hook `_v62_ctx` tự viết thuần PyTorch, `0` PDF layer, đầu vào không mất thông tin (`ribbon_canon = False`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)` — `probe_os62_0gpu.py`):**
  - `UnifiedObjectRefinerV62`: **`25.686` tham số** (`+8.182` so với `v61` `17.504`, đổi lại đọc trọn `e_state + r_ext + r_geo_l1 + aff_logit` + tổng hợp cạnh kề 1 bước).
  - **`openstroke62-poly`** (`group_head=False, edge_head=False`, `0` loss `6cls`): **`17.584.167`** — **vẫn ít hơn `-10.517` tham số** so với `openstroke60-poly` (`17.594.684`)!
  - **`openstroke62-line`** (`stroke_classes=3`): **`17.610.808`** (`+25.686` = `+0,15 %` so với `openstroke60-line` `17.585.122`).
- **Khởi tạo bước 0 & tương thích:** `bc_mlp[-1]` khởi tạo `0` → kiểm chứng **`max|diff| < 1e-5`** trực tiếp trên checkpoint thật **`E178/fold0/best_deploy.pt`**, **`E179/fold0/best_deploy.pt`**, **`E177/fold0/best_deploy.pt`**, **`E173/fold0/epochs/ep14_deploy.pt`** (`-poly`) và **`E176/fold0/last.pt` & `best.pt`** (`-line`), đồng thời kiểm tra `_v62_ctx is None` và `img.last_hi_info is None` sau mỗi lượt `forward` (`0` rò VRAM). Toàn bộ `obj_refiner_v62.*` nhận `lr_scale = 2,0`.
- **Chi phí:**
  - Đo thực trên CPU đơn luồng (`OMP_NUM_THREADS=1`, `2.048` nét thật `e13_v10_verified`, `img_max_px=512`, trung vị 3 lần): `v60-poly = 1,984 s` → `v61-poly = 1,991 s` (`+0,3 %`) → **`v62-poly = 2,061 s` (`+3,9 %` vs `v60`, `+3,5 %` vs `v61`)**.
  - Dự kiến trên GPU: ~**`1,7–1,8 h` / `15` epoch** trên RTX PRO 6000 Blackwell (`~47 GB` VRAM, `batch=4`) hoặc ~`2,5–2,8 h` trên A100-80GB (`0` `scipy` CPU sync).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

### 4.1. Thử nghiệm chính `E180-poly` — `openstroke62-poly` trên `datasets/e13_v10_verified` (warm-start từ `E178/fold0/best.pt`, `15` epoch, **0 loss `6cls`**)

Chấm đầy đủ trên cả `e13_v10_verified` (chính) & `e13_v9_verified` (đối chứng lịch sử), báo đủ **Raw Val-13 (`TTA ×8`)**, **Thuần model `decode_objects_v61` (không `hvac_faces`, trên cả Val-13 & `ALL-201`)**, và **Hậu kỳ `faces_first_hybrid` trên `Train-188 + Val-13 = ALL-201` + `OOD7` + `NOXH1`**:

| Thước đo (`0` PDF layer, `e13_v10_verified`) | `E178` (`v60-poly`, có `6cls`) | `E179` (`v61-poly`, `v0.61.0`, `0` `6cls`) | **Kỳ vọng `E180-poly` (`v62-poly`, `0` `6cls`)** |
|---|---:|---:|---:|
| Raw Val-13 F2 nét (`@0,50`, TTA ×8) | `0,959` | `0,957` | **`≥ 0,960`** (`lovasz_loss ≤ 0,10`) |
| **Thuần model `decode_objects_v61` Val-13 `IoU50`** (`0` `hvac_faces`) | `F2 0,920` (`P 0,816, R 0,951`) | `F2 0,906` (`P 0,879, R 0,913`) | **`F2 ≥ 0,930` (`P ≥ 0,880, R ≥ 0,945`)** |
| **Thuần model `decode_objects_v61` Val-13 `IoU75` / `FULL95`** | `0,7603` / `0,6953` | `0,7657` / `0,7095` | **`≥ 0,795` / `≥ 0,745`** |
| **Thuần model `vw_f4af p4` `OBJECTS mx`** (cụm gộp nhầm) | `0,856` (`16` cụm / `33` GT) | `0,753` (`37` cụm / `114` GT) | **`≥ 0,860` (`≤ 15` cụm)** |
| **Hậu kỳ `Val-13` `POLY50 @0,50` (`TTA ×1` / `TTA ×8`)** | `93,37 %` / `93,35 %` | `92,90 %` / `92,75 %` | **`≥ 93,2 %` / `≥ 93,2 %` (`FULL @0,25 ≥ 0,72`)** |
| **Hậu kỳ `Train-188` & `ALL-201` LIVE `POLY50 @0,50`** *(không `group_objs`)* | `93,20 %` / `93,21 %` *(có `group_objs`)* | `92,16 %` / `92,19 %` | **`≥ 92,8 %` / `≥ 92,8 %` (`0/201` sập)** |
| **OOD `NOXH1 [9]`** (`Duct` / `micro_R @0,50` / `FP @0,50`) | `4/10` / `7,8 %` / `0 pt` | `4/10` / `11,2 %` / `0 pt` | **`≥ 8/10` Duct / `≥ 75 %` / `0 pt`** |
| **OOD `0875`** (`@0,50 fp_EAG` / `@0,35 fp_EAG`) | `0 pt` / `0 pt` | `44 pt` / `696 pt` *(raw)* | **`≤ 20 pt` / `≤ 50 pt`** |
| **OOD `6` trang còn lại** (`PDF da ghep`, `MB TH4`, `M-MH`, `9062`, `VME`) | `1/0/0/0 fp`, `VME 54/53`, `MB 142` | **`0/0/0/0 fp`, `VME 60/54`, `MB 162`** | **`0/0/0/0 fp`, `VME ≥ 58/52`, `MB ≥ 158`** |

- **Đạt H200-poly:** thuần model `decode_objects_v61` Val-13 **`IoU50 ≥ 0,928` (`P ≥ 0,87, R ≥ 0,94`) & `IoU75 ≥ 0,785` & `FULL95 ≥ 0,730`** **VÀ** **`NOXH1 ≥ 8/10` Duct (`0 pt` FP `@0,50`)** **VÀ** **`0875 @0,50 fp_EAG ≤ 30 pt` (`@0,35 ≤ 100 pt`)** **VÀ** `ALL-201 ≥ 92,7 %` (`0/201` sập), giữ sạch `6/6` OOD (`0/0/0/0 fp`).
- **Bác bỏ:** `decode_objects_v61 IoU50 < 0,915`, HOẶC `NOXH1 < 6/10` Duct, HOẶC `0875 @0,50 fp_EAG > 50 pt`, HOẶC `ALL-201 < 92,3 %`.

### 4.2. Thử nghiệm B (sau khi `E179-line` hoàn tất) — `openstroke62-line` trên `fire_3cls_v7` / Plumbing

- Kỳ vọng: kế thừa `E179-line` / `E176`, kéo mạch đa bước `same_l1` giúp nối liền dây nét đứt dài (`GRP-B7-FIRE [13]`) & cứu đoạn hụt đa nhịp giữa mạch không làm tăng FP trên `Neg-31` (`≤ 20 pt` tổng `31` trang).

## 5. Lệnh

Cài bản mới nhất từ `main` (bỏ `-q` để thấy rõ phiên bản `0.62.0` và commit):

```bash
!pip install -U --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

Giải nén dataset sạch mới **`openstroke_hvac_v10_verified_data.zip`** (tạo thư mục `/content/hvac_v10/e13_v10_verified`, **dùng `cache` mới riêng biệt** để không lẫn cache `v9` cũ):

```bash
!mkdir -p /content/hvac_v10 && unzip -qo /content/drive/MyDrive/Train/Datasets/openstroke_hvac_v10_verified_data.zip -d /content/hvac_v10
```

**Chạy `E180-poly` (`openstroke62-poly` `v0.62.0` trên `e13_v10_verified`, warm-start từ `E178/fold0/best.pt`, `15` epoch):**

```bash
!openstroke train \
  data=/content/hvac_v10/e13_v10_verified \
  model=openstroke62-poly \
  weights=/content/drive/MyDrive/Train/OpenStroke60_HVAC/e178_os60_poly_hvac_v9/fold0/best.pt \
  epochs=15 \
  cache=/content/hvac_v10/cache \
  project=/content/drive/MyDrive/Train/OpenStroke62_HVAC \
  name=e180_os62_poly_obj_hvac_v10
```

Sau khi train xong, xuất điểm LIVE **đủ `201/201` trang kèm `__eij / __elog` (`viewer=true`)** để chấm trọn bộ `Train-188 + Val-13 = ALL-201` (cả hậu kỳ lẫn `decode_objects_v61` thuần model):

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke62_HVAC/e180_os62_poly_obj_hvac_v10/fold0/best.pt \
  data=/content/hvac_v10/e13_v10_verified \
  split=all tta=1 viewer=true \
  cache=/content/hvac_v10/cache
```

Cần thấy trong log:
- `trains openstroke62-poly (new: obj_v62)` (KHÔNG còn `+ group_head` / `grp_loss`!), `17.58M params` (`17,584,167`), có cột `obj62_loss`, `dash_aug 0.45`, và `fitness ... (0.35*F1 + 0.25*F2 + 0.40*mx, class-agnostic)`.
- `lovasz_loss` hội tụ xuống `~0,08–0,10` (thấp hơn rõ so với `0,165` của `E179` cũ).

## 6. Kết quả thật

### `E180-poly` (`e180_os62_poly_obj_hvac_v10`, `openstroke62-poly` `v0.62.0`, `15` epoch, `1,77 h`, `best` = epoch 12) — F324

| Thước đo (`e13_v10_verified`) | `E178` | `E180` `v61.5` | **`E180` `os62`** | H200 |
|---|---|---|---|---|
| Raw Val-13 F2 nét (TTA ×8) | 0,957 | 0,957 | 0,956 | — |
| `decode_objects_v61` Val-13 @0,65 IoU50 / IoU75 / FULL95 | 0,920 / 0,760 / 0,695 (@0,70) | 0,924 / 0,767 / 0,695 | **0,925 / 0,780 / 0,711** | ≥ 0,928 / 0,785 / 0,730 → chưa đạt |
| Gộp quá tay `vw_f4af p4` | 11 cụm (23 GT) | 13 (30) | **9 (19)** | |
| `NOXH1 [9]` Duct / `micro_R @0,35` | 4/10 / 0,084 | 4/10 / 0,142 | 4/10 / **0,077** | ≥ 8/10 → **bác bỏ** (< 6/10) |
| `0875 @0,50 fp_EAG` | 0 pt | 0 pt | **0 pt** | ≤ 30 pt → đạt |
| 6 trang OOD còn lại | `PDF da ghep 1 fp` | 0 fp | **0 fp** (`MB TH4 161`, `VME 60/64`) | đạt |
| `ALL-201` POLY50 @0,50 (`faces_first_hybrid`, `group_objs=None`) | 93,21 % | 92,31 % | 92,24 % | ≥ 92,7 % → **bác bỏ** (< 92,3 %) |
| `ALL-201` POLY50 @0,50, object `v62` nối vào hậu kỳ (`openstroke/obj_groups.py`) | — | — | **93,25 %** (P 0,890, R 0,944, FP/trang 46,8, worst 0,740) | đạt |

Kết luận: H200 bác bỏ theo tiêu chí ghi trước (NOXH1, ALL-201 khi hậu kỳ không dùng object). Khối `UnifiedObjectRefinerV62` cho object thuần model tốt nhất từ trước (IoU75 +1,4 pp, FULL95 +1,6 pp, gộp nhầm `-31 %`) và OOD sạch nhất; phần hụt ALL-201 là do hậu kỳ bỏ qua object của model từ `v61`. Nối object `v62` vào khe `group_objects` (`p_none = 1 − score`, lớp chia đều) đưa ALL-201 lên **93,25 %** (+1,01 pp, vượt `E178`), Val-13 TTA ×8 @0,25 93,28 → 93,58 %, 7/7 OOD không thêm FP. NOXH1 hụt ở tầng chấm nét (vi-nét đứt `p` trung vị 0,026 < mồi 0,35 của kéo cụm đa bước), không ở khối object.

### `E181-line` (`e181_os62_line_obj_fire3_v7`, `openstroke62-line` từ `E179-line best`, `fire_3cls_v7`, `dash_aug 0,35`, `15` epoch, `1,91 h`) — F326

| Thước đo (`fire_3cls_v7`) | `E179-line best` (ep 5) | **`E181 best` (ep 5)** | `E181 last` (ep 15) | Tiêu chí |
|---|---|---|---|---|
| Raw Val-13 TTA ×8: ống / main / branch | 0,9642 / 0,926 / 0,937 | 0,9553 / 0,915 / 0,929 | 0,9510 / 0,892 / 0,935 | |
| Hậu kỳ Val-13 @0,50: Line F2 / main / trang tệ nhất | 0,9601 / 0,948 / 0,850 (TTA ×1) | 0,9457 / 0,919 / **0,456** (`doc000162` main 0) | 0,9490 / 0,911 / 0,805 (TTA ×8) | ≥ 0,960 / ≥ 0,948 → chưa đạt |
| Hậu kỳ Train-121 @0,50: Line F2 / main | 0,9798 / 0,904 | **0,9820 / 0,924** | — | |
| `Neg-31` @0,50 | 28/31 sạch, 7.897 pt | **31/31 sạch, 0 pt** | — | ≤ 20 pt → đạt |
| `GRP-B7 [12]/[13]` main sau hậu kỳ | 100 % / 98,0 % | 100 % / 98,0 % | 100 % / 98,5 % | ≥ 99 % → đạt (sát) |

Kết luận: bác bỏ theo tiêu chí ghi trước (main Val tụt 2,8 pp so với `E179 best`). `E181` sạch tuyệt đối 31 trang âm và tốt hơn trên Train, nhưng sập lại `doc000162` (main vẽ bằng một dải tô đặc lớn đứng riêng, lỗi đã thấy ở `E179 last`, F322). Val đạt đỉnh ngay epoch 1 (F2 TTA ×1 0,9667) rồi tụt ở epoch 2 (0,9229); epoch 1 bị bỏ khi chọn `best` (cơ chế chặn epoch khởi động) và không lưu checkpoint theo epoch. `E181` khác `E179` ở 2 điểm cùng lúc (khối `v62` + lần đầu có `dash_aug`), chưa tách được nguyên nhân.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình chuẩn (`dims=(64,96,128,192,256)`, `N ≤ 65.536`). Cả `openstroke62-poly` và `openstroke62-line` chia sẻ nguyên 1 khối **`UnifiedObjectRefinerV62` (`25.686` tham số)** đặt ngay sau Stage-2 `belief_refiner` (ở `-poly` bỏ hoàn toàn `GroupClsHead 6cls` + `EdgeHeadV48` cũ).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke60-Poly` / `OpenStroke60-Line`). Cam: mới ở `v62` (`UnifiedObjectRefinerV62`, `0` `6cls`). Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer: N × (47D + 16 điểm) + đồ thị g5c1"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV57 / V58Line · 11,52M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + true-ep (/4) + cad_hi (/2)"]
    RN --> CAD
  end

  TRUNK["Thân kế thừa v60 (PTv3 U-Net + tpl_ctx + GAT×4 → e_state 32D + StyleGlobal + CompBridge + EP)"]
  S2["Stage-1 z0 + Layer1AffinityNet (aff_logit) + Stage-2 BeliefRefiner → (z_stroke, h)"]

  subgraph V62["UnifiedObjectRefinerV62 (mới · 25,7K, dùng chung -poly & -line, 0 6cls)"]
    direction TB
    ENC["1. edge_enc (131D → 64 → 32): ghép h_e + emb + geo10 + gap_img (/2)<br/>+ tín hiệu thân (r_ext 6D, r_geo_l1 10D, deg2, aff1, e_state_proj 16D)"]
    INC["2. Ngữ cảnh cạnh kề loại-chính-nó 1 bước tại (i, j)<br/>[e_hid, 0.5*(nbr_i+nbr_j), |nbr_i-nbr_j|] → edge_mlp → same_obj_logit"]
    MH["3. Kéo cụm đa bước same_l1 GPU (SV-CC iters=16 trên same_l1 & same_p≥0,65,<br/>comp_max_p≥0,35, 2≤cnt≤512) + 1-hop chắc ≥0,85 → obj_root (0% rò khác bút)"]
    OBJ["4. Pool 79D bất biến xoay → obj_mlp → (z_obj nhị phân, obj_ctx 16D)<br/>→ bc_mlp zero-init → z_final = z_stroke sạch + delta_obj (0 nhiễu Lovasz)"]
    ENC --> INC --> MH --> OBJ
  end

  OUT[/"z_final + same_obj_logit → decode_objects_v61 (lọc bích chung ≤0,65×max_len)<br/>Loss: main + aff + oc + 0,50×object_centric_loss_v62 (70/30 biên same_l1 + 0,25×l_den 30–70%)"/]

  IN --> EMB & RN & CAD
  EMB & CAD --> TRUNK --> S2 --> ENC
  TRUNK -. "e_state (32D) + r_ext (6D) + r_geo_l1 (10D)" .-> ENC
  S2 -. "aff_logit (detach)" .-> ENC
  CAD -. "hi_map (/2, fp16, xóa ngay sau đọc)" .-> ENC
  OBJ --> OUT
  INC -. "same_obj_logit" .-> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,TRUNK,S2 own
  class ENC,INC,MH,OBJ newv
  class IN,OUT io
```

### Phần mới: `UnifiedObjectRefinerV62` (dùng chung `-poly` & `-line`), `25.686` tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `obj_refiner_v62.h_norm` | `LayerNorm(64)` | `(BN, 64)` | `128` |
| `obj_refiner_v62.emb_proj` | `Linear(64, 16)` + chuẩn hóa L2 (tách tuyến cắt nhau & pattern) | `(BN, 16)` | `1.040` |
| `obj_refiner_v62.edge_h` | `Linear(64, 32)` (chiếu gọn đặc trưng nét cho cạnh & object) | `(BN, 32)` | `2.080` |
| `obj_refiner_v62.gap_img_proj` | `Linear(32, 16)` (đọc `cad_hi` `/2` tại trung điểm khe hở `mid_ij`) | `(E, 16)` | `528` |
| `obj_refiner_v62.e_state_proj` | `Linear(32, 16)` (chiếu trạng thái cạnh `e_state` 4 tầng GAT từ thân) | `(E, 16)` | `528` |
| `obj_refiner_v62.edge_enc` | `LN(131) → Linear(131, 64) → GELU → Linear(64, 32)` (mã hóa cạnh giàu ngữ cảnh thân) | `(E, 32)` | `10.790` |
| `obj_refiner_v62.edge_mlp` | `LN(96) → Linear(96, 32) → GELU → Linear(32, 1)` (`bias=-0,6`, ngữ cảnh cạnh kề 1 bước) | `(E,)` | `3.329` |
| `obj_refiner_v62.obj_mlp` | `LN(79) → Linear(79, 64) → GELU → Linear(64, 17)` (`z_obj + 16D obj_ctx`) | `(K, 17)` | `6.383` |
| `obj_refiner_v62.bc_mlp` | `LN(23) → Linear(23, 32) → GELU → Linear(32, 2)` (zero-init, phản hồi 2 chiều lên `b_s` sạch) | `(BN, 2)` | `880` |
| **Tổng khối mới `v62`** | | | **`25.686`** |

### Tổng hợp

| Phần (`openstroke62-poly` · không còn `6cls` & `edge_mlp` cũ) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,51 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Poly` base, bỏ `GroupClsHead` + `EdgeHeadV48`) | `6.391.569` | `36,35 %` | tự viết (`openstroke60-poly`) |
| **Phần mới `v62`** (`UnifiedObjectRefinerV62`, class-agnostic) | **`25.686`** | **`0,15 %`** | tự viết |
| **Tổng `openstroke62-poly`** *(vẫn giảm `-10.517` vs `v60-poly`)* | **`17.584.167`** | **`100 %`** | **`36,49 %` tự viết** |

| Phần (`openstroke62-line` · 3 lớp) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,41 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Line`) | `6.418.210` | `36,44 %` | tự viết (`openstroke60-line`) |
| **Phần mới `v62`** (`UnifiedObjectRefinerV62`, class-agnostic) | **`25.686`** | **`0,15 %`** | tự viết |
| **Tổng `openstroke62-line`** *(tăng `+25.686` vs `v60-line`)* | **`17.610.808`** | **`100 %`** | **`36,59 %` tự viết** |
