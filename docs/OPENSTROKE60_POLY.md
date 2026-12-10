# OpenStroke60-Poly: Hạt giống Dash-CC trực tiếp + cổng miễn mẫu lặp trơn + `l1_affinity` phân tầng tỉ lệ độ dài & chống loang `chan_b`

Sổ cái: F309 (`NOXH1` vi-nét đứt `0,36 pt`), **F312** (kết quả toàn cục `E177` `ALL-201` + OOD7 + giải phẫu 4 nguyên nhân gốc trên `NOXH1` & `0875 EAG`), **F314** (thiết kế + kiểm chứng 0-GPU `OpenStroke60-Poly`). Giả thuyết: **H198** (`E178`).
Code:
- `openstroke/models/openstroke60_poly.py`: `l1_affinity_loss_v60_poly`, `Layer1BeliefRefinerV60Poly` (`v60_step`, `v60_tpl_gate`, `_apply_belief_masking_v60`), `OpenStroke60Poly` (`tpl_trunk_gate`), `OBJ_COMPLETE_V60_POLY_*`, `L1_AFFINITY_V60_POLY_W`.
- `openstroke/data.py`: sửa bug đồng bộ kiểu nét `boost_micro_w` trong `dashize_window` + nâng `is_micro = 0,55` (`0,28–1,35 pt`), `max_dashes_per_shape = 160`, `max_added = 3600`.
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/gpu.py`, `openstroke/ribbon.py`, `tools/push_all.py`.

Test: `tests/test_os60_poly.py` (`5` test, gồm kiểm khớp bước 0 `< 1e-5` trực tiếp trên cả checkpoint thật `E177/fold0/best_deploy.pt` & `E173/fold0/epochs/ep14_deploy.pt`, bất biến 8 phép đối xứng + đảo chiều + 0 layer, và kiểm chứng sửa bug `boost_micro_w`). Model: `model=openstroke60-poly` *(bí danh `openstroke-poly`)*.
Ký hiệu: Val13 (`5` GT + `8` Viewer), `ALL-201` (`188` Train + `13` Val), `POLY50` / `POLY75` / `FULL` theo `docs/PRODUCT_EVALUATION.md` (F299); OOD7 mức object theo `tools/eval_ood_objects.py` (F297); ca mục tiêu `NOXH1` là `1.TKCS-NOXH1-HVAC [9].pdf` (`1.369` vi-nét đứt `0,36 pt`, `10` Duct thật).

## 1. Bằng chứng

Số đo thật từ `E177` (`OpenStroke59-Poly best_deploy.pt`, ep 7) đối chiếu với mốc sạch `E173` (`OpenStroke58-Poly ep14_deploy.pt`) trên đủ 4 nhóm dữ liệu (`Train-188 + Val-13 + OOD7 + NOXH1`) và giải phẫu trực tiếp bên trong mạng (`deep_probe_e177_noxh1.py`, `probe_e177_0875_eag.py`, `probe_0875_refiner_channels.py`):

| Đo trực tiếp (`E177 best` vs `E173 ep14`, 0 layer) | Số đo thật | Nguồn |
|---|---|---|
| Điểm mạnh đã chứng minh của `E177 best` trên `ALL-201` (`e13_v9_verified`, `80.349` obj GT) & 6/7 trang OOD7 | Val13 `@0,65`: **`POLY50 93,31 %` / `POLY75 92,51 %` / `FPobj 28,5/pg`** (`-18,6 %` FP vs `E173`); `@0,25 FULL = 0,728`; `ALL-201 LIVE @0,50`: **`93,13 %`** (`Train-188 93,12 %`, `Val-13 93,28 %`, `GT-Val 95,31 % @0,65`, `0/201` sập); OOD **`PDF da ghep: 0 fp` (`duct_R 0,470`, `+2,4 pp`!)**, `MB TH4 / M-MH / 9062 = 0 fp`, `VME 57/52` | F312 |
| **Lỗ hổng 1 — `NOXH1 [9]` vi-nét đứt (`1.369` đoạn `0,36 pt`)** | `E177 best`: `4/10` Duct (`micro_R @0,35 = 2,9 %`, `med p = 0,0304`, `0 pt` FP); `E177 last`: `5/10` Duct (`micro_R = 6,2 %`). Trong khi `compute_dash_chain_poly` tách hoàn hảo: **`98,9 %` (`1.354/1.369`) vào `in_dc` (`dcf = 0,997`)** và **`92,4 %` (`1.265/1.369`) nhận `dc_seed_max RAW = 1,000`** qua `496` cạnh vật lý (`490/496 = 98,8 %` cùng kiểu nét `same_l1`!) | F312 |
| **Nguyên nhân 1a — `Layer1AffinityNet` bóp `a_ij` do chênh dài `80×`** | `0,36 pt` vi-nét đứt ↔ `30 pt` Elbow liền bị `Layer1AffinityNet` chấm trung vị **`a_ij = 0,078–0,079`** (`p10 = 0,029`, `p90 = 0,265`, `max = 0,656`) → bóp `dc_seed_max = a_ij · p` trong `v59_step` xuống chỉ còn `0,461–0,478` | F312 |
| **Nguyên nhân 1b — `CongruentTemplate` & `tpl_step` đè `v59_step`** | `1.220/1.369` vi-nét đứt vẫn gom vào 1 mẫu lặp `t_cnt = 1.220` → `Stage-1` dìm `z0 = -4,99`; trong refiner `tpl_step` (`norm = 2,32`, `tpl_loo_p = 0`) áp đảo `v59_step` (`norm = 1,05–1,22`), nên tổng lực đẩy chỉ đạt `delta = +1,57` (`-4,99 → -3,42`) | F312 |
| **Lỗ hổng 2 — `0875_MVAC_CT2_300` bùng `JRP-MVAC-EAG` ở `E177`** | `E177 best`: `@0,35: 66 fp (fp_EAG 1.719 pt, raw_EAG 2.288 pt)` · `@0,50: 27 fp (fp_EAG 655 pt, raw_EAG 1.020 pt)` · `@0,65: 10 fp (fp_EAG 191 pt, raw_EAG 355 pt)` vs `E173 ep14`: `@0,50: 3 fp (fp_EAG 0 pt, raw_EAG 68 pt)` | F312 |
| **Giải phẫu gốc `0875 EAG` (chứng minh sạch hoàn toàn ở `dash_chain` & `Stage-1`)** | `compute_dash_chain_poly` trên `0875 EAG`: **`0 / 752` (`0,000 %`)** dính `is_dash_node / in_dc / dcf > 0`! Thân `Stage-1`: **`0 / 181` (`0 pt`) trunk FP** (`z0 med = -3,96`). **100 % (`137/137`) FP `EAG` có `chan_a = 0`, `l1_loo_p = 0,000`, `t_cnt = 127` và chỉ bị refiner kéo `+4,00` logit qua cạnh chéo kiểu nét `chan_b = 137` (`a_ij med = 0,290 / p90 = 0,387`)** | F312 / F314 |
| **Nguyên nhân kép — Bug `boost_micro_w` trong `openstroke/data.py:2562` + `oc_final = 0,25`** | `boost_micro_w` (`50 %` ca micro-dash) chỉ nâng `LOG_WIDTH` trên vi-nét đứt con mà không nâng trên Elbow cùng kiểu nét → `restyle_robust` tách chúng thành 2 kiểu nét khác nhau (`chan_a → chan_b`), vừa phá `same_l1` của `NOXH1`, vừa **vô tình dạy `chan_b` loang mạnh sang vật thể khác bút chạm ống**, cộng `oc_final = 0,25` tăng lực kéo refiner `+0,90` logit so với `E173` (`0,15`) | F312 / F314 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Huấn luyện trên cùng bộ dữ liệu đóng băng sạch **`datasets/e13_v9_verified`** (`201` trang, `188` Train / `13` Val, `0` PDF layer, `ribbon_canon = False`, `ribbon_aug = 0,25`). Đây là thay đổi gộp gồm **4 cơ chế trực giao** (có thể tách ablation từng phần bằng `--poly-v60 false`, đặt `L1_AFFINITY_V60_POLY_W = 0.15`, hoặc warm-start từ `E173` thay vì `E177`).

| Bài học (F312 / F314) | Cơ chế `v60-poly` | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| `a_ij = 0,078` bóp chết hạt giống `0,36 pt ↔ 30 pt` trên `NOXH1` dù `98,8 %` cạnh tiếp xúc là `chan_a` (`same_l1`) và `0875 EAG` có `0,000 %` `in_dc` | **`Layer1BeliefRefinerV60Poly.v60_step = Linear(4, 64)` (`+320` tham số zero-init):** gom trực tiếp 4 tín hiệu hạt giống ngoài chuỗi **không nhân `a_ij`**, khóa chặt bởi `in_dc_f` (`0,000` trên mọi nan lưới song song): `[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]`, trong đó `dc_raw_same_hi` lọc theo `hi_t = σ(2(b_t−1,5))` chống nhiễu yếu; kèm tăng Mode D che trọn chuỗi nét đứt dương `25 % → 40 %` `trig` và gai `5 %` trên chuỗi nét đứt pure-BG cô lập | Đẩy `NOXH1` vi-nét đứt từ `2,9 % → ≥ 85 %` (`≥ 9/10` Duct), `0 pt` FP trên nét đứt kiến trúc cô lập | `NOXH1` Duct `< 8/10` HOẶC `micro_R < 75 %` HOẶC bùng FP trên nét đứt nền |
| `CongruentTemplateContext` (`z0 = -4,99`) và `tpl_step` (`norm = 2,32`) kéo âm chuỗi nét đứt thẳng hàng (`dcf = 0,997`) mạnh hơn lực cứu của refiner | **2 cổng miễn mẫu lặp trơn khởi tạo `0` (`tpl_trunk_gate = Linear(2, 1)` `+3` & `v60_tpl_gate = Linear(3, 1)` `+4`):** nhân dư `tpl_ctx` và `tpl_step` với `scale = clamp(1 − tanh(u) · dash_chain_frac, 0, 1.25)`. Tại bước 0 (`u = 0`): `scale ≡ 1,0` (khớp tuyệt đối `< 1e-5`) có đạo hàm khác 0 ngay bước 1; trên nan lưới song song (`0875 EAG`, `ke vach`, `dcf = 0,000`): **`scale ≡ 1,0` bất biến**; trên chuỗi nét đứt (`dcf ≈ 1,0`): tắt hoàn toàn lực kéo âm mẫu lặp | Đưa `z0` & `z_final` trên `NOXH1` vượt dứt khoát ngưỡng `+2,0..+5,0` mà không giảm 1 % khả năng dập lưới lặp `0875 EAG` / `PDF da ghep` | `NOXH1` `z_final med < 0` HOẶC `PDF da ghep > 3 fp` |
| `Layer1AffinityNet` đồng thời chấm quá thấp `same_l1` chênh dài `80×` (`0,078`) và chấm quá cao `cross_l1` âm `duct ↔ EAG` (`0,290..0,387`) | **`l1_affinity_loss_v60_poly` (`w = 0,20`, 0 CPU sync):** chia 2 giỏ cân bằng 50/50 dương/âm: (1) **`30 %` riêng `same_l1` chênh dài lớn** (`|Δlog1p(L)| ≥ 1,0` hoặc `min_L ≤ 2,0 & max_L ≥ 4,0` → cứu `0,36↔30 pt` và nắp ngắn `Val13 FULL`), (2) **`70 %` cạnh thường** giữ `same_l1 = 2×` / `cross_l1 = 1×` ở cạnh dương nhưng **tăng phạt âm chéo kiểu nét `~same_l1` lên `1,5×`** để dìm `duct ↔ EAG` xuống `< 0,05` | `NOXH1` `a_ij` tăng `0,078 → ≥ 0,60`; `0875 EAG` `chan_b` `a_ij` rơi `0,290 → ≤ 0,10` | `0875 EAG` `fp_EAG @0,50 > 50 pt` |
| Bug `boost_micro_w` phá `same_l1` trên `50 %` ca micro-dash (dạy nhầm `chan_b` loang sang vật thể khác bút!) + `oc_final = 0,25` kéo `EAG` lên `+0,90` logit | Sửa `dashize_window` nâng `LOG_WIDTH` **đồng bộ trên toàn nhóm kiểu nét gốc** (`orig_sid[rep_idx]`) trước `restyle_robust` (giữ `100 % same_l1 = True` giữa vi-nét đứt và Elbow), tăng `dash_aug = 0,45`, `is_micro = 0,55` (`0,28–1,35 pt`), `max_dashes_per_shape = 160`, `max_added = 3600`, và cân lại **`OBJ_COMPLETE_V60_POLY_FINAL_W = 0,18`** (`s1 = 0,05`, `tau = 1,0`) | **Khôi phục sạch `0875 EAG`** (`≤ 5 fp`, `fp_EAG ≤ 50 pt @0,50`) đồng thời **giữ trọn kỷ lục `E177`** trên `ALL-201` (`≥ 93,0 %`), `Val13` (`≥ 93,0 %`, `FULL @0,25 ≥ 0,710`) và 6/7 OOD còn lại | `0875 @0,50 fp_EAG > 100 pt`, HOẶC `Val13 POLY50 < 92,5 %`, HOẶC `ALL-201 LIVE < 92,5 %` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke59-Poly` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; `0` PyMuPDF). Toàn bộ khối mới và sửa `dashize_window` tự viết thuần PyTorch / NumPy, `0` PDF OCG layer (`no_layers = True`, `feature_drop = layer_stats`), đầu vào không mất thông tin (`ribbon_canon = False`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)`):**
  - `OpenStroke59-Poly` (`E177`): `17.594.357`
  - **`OpenStroke60-Poly` (`E178`)**: **`17.594.684`** (**`+327` tham số = `+0,0019 %`**: `tpl_trunk_gate` `2 → 1 = 3` + `belief_refiner.v60_step` `4 → 64 = 320` + `belief_refiner.v60_tpl_gate` `3 → 1 = 4`; bản không phụ đầu `17.558.481`).
- **Khởi tạo bước 0 & tương thích:** cả 3 lớp mới khởi tạo `0` (`tanh(0) = 0 ⇒ scale ≡ 1,0`, `v60_step(x) ≡ 0`) → kiểm chứng trực tiếp **`max|diff| < 1e-5`** khi nạp checkpoint thật `E177/fold0/best_deploy.pt`, `E173/fold0/epochs/ep14_deploy.pt`, `OpenStroke58-Poly` và `OpenStroke48` (`tests/test_os60_poly.py::test_step0_parity_from_v59_v58_v48_and_real_checkpoints`). Cả 3 khối mới nhận `lr_scale = 2,0` trong `trainer.param_groups`.
- **Chi phí:**
  - Đo thực trên CPU đơn luồng (`OMP_NUM_THREADS=1`, cửa sổ `2.048` nét thật từ `e13_v9_verified`, `img_max_px=512`, trung vị 3 lần): `openstroke59-poly = 0,858 s`, `openstroke60-poly = 0,882 s` (**`+2,8 %`** trên CPU 1 luồng; trên GPU dự kiến `< 1 %`).
  - Dự kiến GPU (`NVIDIA A100-SXM4-80GB` hoặc RTX PRO 6000, `15` epoch, warm-start từ `E177/fold0/best.pt`): ~`2,5–2,8 h` trên A100-80GB (~`1,6 h` trên Blackwell), ~`48–54 GB` VRAM (`batch=4`, hoặc tự động `micro_batch=2 × grad_accum=2` trên A100-40GB).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo warm-start trực tiếp từ **`E177/fold0/best.pt`** (ep 7, giữ nguyên độ chính xác `ALL-201 93,13 %` & `Val13 93,31 %` ngay bước 0; `E173/fold0/last.pt` cũng tương thích `< 1e-5` nếu chạy ablation), `15` epoch (`lr0 = 0,0005`), trên tập dữ liệu đóng băng **`datasets/e13_v9_verified`** (`188` Train / `13` Val, cùng `folds.json` `hvac10b`), preset `openstroke60-poly`. Chấm đủ cả **raw (Val13 TTA ×8)** lẫn **object cuối sau hậu kỳ trên toàn bộ `Train-188 + Val-13 + OOD7 + NOXH1`**.

| Thước đo (0 layer, cùng hậu kỳ mới nhất & GT `e13_v9_verified`) | `E173 ep14` (`v58-poly`) | `E177 best` (`v59-poly`) | **Kỳ vọng `E178` (`v60-poly`)** |
|---|---:|---:|---:|
| Raw Val13 F2 nét (`@thr` / `@0,50`, TTA ×8) | `0,9515` / `0,9518` | `0,957` / `0,958` | **`≥ 0,956` / `≥ 0,957`** |
| **Val13 LIVE `POLY50` / `POLY75` (`@peak`)** | `93,07 %` / `92,25 %` | `93,31 %` / `92,51 %` | **`≥ 93,1 %` / `≥ 92,3 %`** (`GT-Val ≥ 95,0 %`) |
| **Val13 LIVE `FULL` (`≥ 2` nét) `@0,25` / `@0,50`** | `0,692` / `0,676` | `0,728` / `0,689` | **`≥ 0,715` / `≥ 0,685`** |
| **Train-188 & `ALL-201` LIVE `POLY50` (`openstroke scores split=all viewer=true`)** | *(chưa chạy LIVE full trên `v9`)* | `93,12 %` / `93,13 %` (`0/201` sập) | **`≥ 93,0 %` / `≥ 93,0 %`** (`0/201` trang sập) |
| **OOD mục tiêu `1.TKCS-NOXH1-HVAC [9]`** (Duct / `micro_R @0,35` / FP nền) | `4/10` / `0,0 %` / `0 pt` | `4/10` / `2,9 %` / `0 pt` | **`≥ 9/10` Duct / `micro_R ≥ 85 %` / `0 pt` FP** |
| **OOD `0875_MVAC_CT2_300` `@0,50`** (`fp_obj` / `fp_EAG` / `raw_EAG` / `duct_R`) | `3 fp` / `0 pt` / `68 pt` / `0,648` | `27 fp` / `655 pt` / `1.020 pt` / `0,646` | **`≤ 5 fp` / `fp_EAG ≤ 50 pt` / `raw_EAG ≤ 150 pt` / `≥ 0,646`** |
| **OOD `PDF_da_ghep_2` `@0,35` / `@0,50`** (`fp_obj` / `duct_R`) | `3 fp` / `0,446` | `0 fp` / `0,470` (`0,453`) | **`≤ 1 fp` / `≥ 0,460`** |
| **OOD `VME p2 / p3` & `MB TH4 / M-MH / 9062`** | `58 / 52`, `0 / 0 / 0 fp` | `57 / 52`, `0 / 0 / 0 fp` | **`≥ 56 / ≥ 50`, `0 / 0 / 0 fp`** |

- **Đạt H198:** `NOXH1 [9]` đạt **`≥ 8/10` Duct** (`micro_R ≥ 75 %`, `0 pt` FP nền) **VÀ** `0875 @0,50` sạch **`fp_EAG ≤ 50 pt`** (`≤ 6 fp`, `duct_R ≥ 0,644`) **VÀ** 6/7 OOD còn lại sạch (`PDF da ghep ≤ 2 fp`, `MB TH4 / M-MH / 9062 = 0 fp`) **VÀ** `Val13 POLY50 ≥ 92,8 %`, `ALL-201 LIVE ≥ 92,8 %` (`0/201` sập).
- **Bác bỏ:** `NOXH1 [9]` Duct `< 8/10` (hoặc `micro_R < 70 %`), HOẶC `0875 @0,50 fp_EAG > 100 pt`, HOẶC `Val13 POLY50 < 92,5 %`, HOẶC `ALL-201 LIVE < 92,5 %`.

## 5. Lệnh

Cài bản mới nhất từ `main` và dùng lại đúng bộ dữ liệu đóng băng **`openstroke_hvac_v9_verified_data.zip`** (giữ nguyên cache `/content/hvac_v9/cache` nếu cùng phiên Colab):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!mkdir -p /content/hvac_v9
!unzip -q -o /content/drive/MyDrive/Train/Datasets/openstroke_hvac_v9_verified_data.zip -d /content/hvac_v9
```

Train `OpenStroke60-Poly` (`E178`, warm-start bước 0 `< 1e-5` từ **`E177/fold0/best.pt`** ep 7, `15` epoch):

```bash
!openstroke train \
  data=/content/hvac_v9/e13_v9_verified \
  model=openstroke60-poly \
  weights=/content/drive/MyDrive/Train/OpenStroke59_HVAC/e177_os59_poly_hvac_v9_dash6/fold0/best.pt \
  epochs=15 \
  cache=/content/hvac_v9/cache \
  project=/content/drive/MyDrive/Train/OpenStroke60_HVAC \
  name=e178_os60_poly_hvac_v9
```

*(Ghi chú: nếu chạy trên A100-40GB hoặc L4-22GB, `grad_accum=auto` tự động giữ nguyên effective batch = 4 mà không OOM; `E173/fold0/last.pt` cũng tương thích `< 1e-5` cho ablation.)*

Cần thấy trong log:
- `trains openstroke60-poly + edge_head + edge_pairs + group_head (new: poly_v60)` và **`17.59M params`** (`17,594,684`)
- dòng augment có `ribbon_aug 0.25 | dash_aug 0.45`, `ribbon_canon=False`, `no_layers=True`
- bảng epoch có đủ cột `aff_loss` (dùng `l1_affinity_loss_v60_poly`, `w=0,20`) và `oc_loss` (`w=0,18`).

Ngay sau khi train xong (~2–3 phút GPU), xuất điểm LIVE **đủ `201/201` trang (`188` Train + `13` Val — bắt buộc có `viewer=true`)** để chấm hậu kỳ toàn cục:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke60_HVAC/e178_os60_poly_hvac_v9/fold0/best.pt \
  data=/content/hvac_v9/e13_v9_verified \
  split=all tta=1 viewer=true \
  cache=/content/hvac_v9/cache
```

## 6. Kết quả thật

Chạy hoàn tất `E178` (`e178_os60_poly_hvac_v9`, A100-40GB, `15` epoch, `batch=2 × grad_accum=2 = 4`, warm-start từ `E177/fold0/best.pt`, `best.pt` ở **epoch 9**), chấm đủ cả **4 nhóm dữ liệu** (raw Val-13 TTA ×8 + hậu kỳ LIVE trên toàn bộ `Train-188 + Val-13 = ALL-201` ở cả `e13_v9_verified` lẫn `e13_v10_verified` + 7 trang OOD mù + `NOXH1 [9]`, sổ cái **F319**):

| Thước đo (0 layer, cùng hậu kỳ `v0.61.2`) | `E173 ep14` (`v58`) | `E177 best` (`v59`) | **`E178 best` (`v60`, ep 9)** | So với tiêu chí H198 |
|---|---:|---:|---:|---|
| Raw Val-13 F2 nét (`@thr` / `@0,50`, TTA ×8) | `0,9515` / `0,9518` | `0,957` / `0,958` (`P 0,902`) | **`0,957` / `0,957` (`P 0,916` `+1,4 pp`)** | **ĐẠT** (`fitness 0,9287`, `+0,0033` > `E177`) |
| Thuần model `OBJECTS strokes / mx / 6cls` (Val-13 TTA ×8) | `0,879 / 0,904 / 0,899` | `0,898 / 0,919 / 0,909` | **`0,905 / 0,919 / 0,916`** (`GT 0,916 / VW 0,916`) | **Kỷ lục mới `6cls` thuần model** (`doc000200 +9,3 pp`) |
| **Val-13 LIVE `POLY50 / POLY75` (`e13_v9`, TTA ×8 `@0,25` / `@0,50`)** | `93,07 % / 92,25 %` | `93,31 % / 92,61 %` *(TTA ×1 `@0,50`)* | **`93,49 % / 92,79 %`** (`@0,50`: `93,29 % / 92,55 %`, **`GT-Val 95,54 %`**) | **ĐẠT** (`FP/pg 34,2 → 30,6`, `GT-Val +0,46 pp`) |
| **Val-13 LIVE `FULL` (`≥ 2` nét) `@0,25` / `@0,50`** (TTA ×8) | `0,692 / 0,676` | `0,721 / 0,689` *(TTA ×1)* | `0,688 / 0,654` *(TTA ×1: `0,677 / 0,654`)* | Thấp hơn `E177` do `oc_final 0,25→0,18` & `P` siết cao hơn |
| **`Train-188` & `ALL-201` LIVE `POLY50 @0,50`** (`e13_v9_verified`) | *(chưa chạy full)* | `93,12 %` / `93,13 %` | **`93,18 %` / `93,19 %`** (`POLY75 92,63 %`, **`0/201` sập**, `worst 0,764`) | **ĐẠT — Kỷ lục mới `ALL-201`** |
| **`Train-188` / `Val-13` / `ALL-201` LIVE `@0,50`** (`e13_v10_verified` mới) | — | Val-13 `93,36 %` (`FP 33,9`) | **`93,20 %` / `93,37 %` / `93,21 %`** (`GT-Val 95,66 %`, `FP 30,3`) | **ĐẠT** |
| **OOD `0875_MVAC_CT2_300` (`@0,35` / `@0,50` / `@0,65`)** | `3 fp / 0 pt / 68 pt` (`@0,50`) | `66/27/10 fp` (`raw_EAG 2288/1020/355 pt`) | **`3 / 3 / 3 fp` · `fp_EAG = 0 / 0 / 0 pt` · `raw_EAG = 0 / 0 / 0 pt`** (`duct_R 0,647 @0,35`) | **ĐẠT TUYỆT ĐỐI (`2.288 → 0 pt` ở mọi ngưỡng, sạch hơn cả `E173`!)** |
| **OOD 6 trang còn lại** (`PDF da ghep`, `MB TH4`, `M-MH`, `9062`, `VME p2/p3`) | `3/0/0/0 fp`, `58/52` | `0/0/0/0 fp`, `57/52` | **`1 / 0 / 0 / 0 fp`**, `VME 54/53 @0,35` (`51/53 @0,50`), `PDF da ghep rawR 0,494` | **ĐẠT** (`≤ 1 / 0 / 0 / 0 fp`) |
| **OOD mục tiêu `1.TKCS-NOXH1-HVAC [9]`** (Duct / `micro_R @0,35` / FP) | `4/10` / `0,0 %` / `0 pt` | `4/10` / `2,9 %` / `0 pt` | `4/10` / `8,4 %` (`@0,50: 7,8 %`, `2,7×` > `E177`) / `0 pt` FP | **CHƯA ĐẠT** (`< 8/10` Duct → bác bỏ 1 phần H198) |

### Kết luận & Giải phẫu gốc nguyên nhân `NOXH1` (F319)

1. **`E178` là checkpoint HVAC toàn diện nhất từ trước tới nay** (vượt cả `E173` lẫn `E177` trên `ALL-201 93,19–93,21 %`, `GT-Val 95,63–95,66 %`, `OBJECTS 6cls 0,916`, và **xóa sạch hoàn toàn `0875 EAG` từ `2.288 pt → 0 pt` ngay ở ngưỡng `@0,35`**).
2. **Giải phẫu trực tiếp trọng số & ẩn số của `E178` trên `NOXH1 [9]` đã phát hiện nguyên nhân gốc thật sự nằm ở ngân sách token của `dashize_window`:**
   - `l1_affinity_loss_v60_poly` **đã hoạt động đúng thiết kế:** trên `NOXH1`, `a_ij` (`micro ↔ solid`) tăng `0,078 → 0,130` (`p90 0,265 → 0,407`), đẩy `dc_seed_max AFF >= 0,5` từ `~0 % → 78,6 %` (`1.076 / 1.369`, `med = 0,577`).
   - Nhưng kiểm tra norm trọng số của `E178` cho thấy **`tpl_trunk_gate.weight` chỉ đạt `norm = 0,0126`** (`v60_tpl_gate = 0,0463`, `v60_step = 0,3699` vs `tpl_step = 2,0778`) — cả hai cổng miễn mẫu lặp gần như không dịch chuyển (`scale ≈ 1,00`).
   - Đo trực tiếp `dashize_window` trước khi vá trên cửa sổ thật cho thấy nguyên nhân gốc: Mode 1 gộp `fg_pick` (`~50–150` nét) chung vào 1 túi với `bg_pick` (`4.000–12.000` nét nền) rồi xáo trộn và cắt cứng ở `max_added = 3.600` token → **trên chế độ micro-dash, nền chiếm tới `99,8 %` (`FG median = 0,0`, `mean = 4,9` nét vs `BG mean = 2.759` nét!)**, và cả chế độ 1D `line=True` cũng bị nền nuốt mất quá nửa cửa sổ (`FG median = 0,0`)! Do đó cả `E177` lẫn `E178` hầu như **chưa từng thấy đủ vi-nét đứt dương trong lúc train** để mở cổng `tpl_trunk_gate / v60_tpl_gate / v60_step`.
   - **Hướng tiếp theo:** tách ngân sách token 50/50 giữa `FG` và `BG` ở Mode 1 + round-robin không nhìn nhãn giữa các nhóm style ở Mode 2 của `dashize_window`, và kết hợp với kiến trúc hướng Object thống nhất **`OpenStroke61`** (`docs/OPENSTROKE61.md`, `E179`).

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình HVAC chuẩn (`dims=(64,96,128,192,256)`, `1` lớp + `edge_head` + `edge_pairs` + `group_head`, `N ≤ 65.536`). Toàn bộ thân mạng kế thừa nguyên `OpenStroke59-Poly` ([OPENSTROKE59_POLY.md](OPENSTROKE59_POLY.md) mục 7, `17.594.357` tham số); `OpenStroke60-Poly` chỉ thêm **`+327` tham số (`+0,0019 %`)** cho `tpl_trunk_gate` (`+3`), `belief_refiner.v60_step` (`+320`) và `belief_refiner.v60_tpl_gate` (`+4`), kết hợp `l1_affinity_loss_v60_poly` phân tầng và bản vá đồng bộ kiểu nét `boost_micro_w` trong `dashize_window` (`dash_aug = 0,45`).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke59-Poly`). Cam: mới ở `v60-poly`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer + dash_aug 0,45 (đồng bộ style boost_micro_w)<br/>N × (47D + 16 điểm) + đồ thị g5c1"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV57 · 11,52M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + true-ep (/4) + cad_hi (/2)"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (21,6K)<br/>LOO mean/max + 6D span/rms_r"]
  TRG["tpl_trunk_gate (mới · +3) + tpl_dash_proj (192)<br/>scale = 1 − tanh(u)·dash_chain_frac (≡1 ở bước 0 & lưới EAG)"]
  GAT["GraphAttentionV51 ×4 + StyleGlobal + CompBridge + EdgeGatedDiffusion"]
  EP["directed_junction_geometry_v58 + Layer1EndpointBlock (21,8K)"]
  Z0["Stage-1 head → z0 + stage1_logit_cal_loss"]
  AFF["Layer1AffinityNet (11,5K)<br/>+ l1_affinity_loss_v60_poly (mới: 30% same_l1 chênh dài + 70% phạt âm chéo 1,5×)"]

  subgraph REF60["Layer1BeliefRefinerV60Poly (mới · 9,9K, K=6 bước)"]
    direction TB
    MASK["bal_grad_v58 + Mode D 40% che chuỗi nét đứt dương<br/>+ gai 5% chuỗi nét đứt pure-BG cô lập + gai mẫu lặp phi-nét-đứt"]
    CC["Dash-CC (GPU Shiloach-Vishkin):<br/>v59 (có a_ij) + v60 trực tiếp không a_ij (dc_raw_same_max/hi/cnt, cross_max)"]
    STEP["Vòng lặp K=6: step_mlp + v60_tpl_gate(+4)·tpl_step<br/>+ v59_step + v60_step Linear(4→64, +320, zero-init)"]
    MASK --> STEP
    CC -. "5D v59 + 4D v60 (0 ở EAG)" .-> STEP
  end

  OUT[/"z_final (1,0×main + 0,18×oc, closure=0)<br/>+ belief_to_h → EdgeHeadV48 + GroupClsHead"/]

  IN --> EMB & RN & CAD & AFF
  EMB & CAD --> UNET --> TPL --> TRG --> GAT --> EP --> Z0 --> MASK
  IN -. "g5c1 + live_congruent_template_ids" .-> TRG & CC
  AFF -. "a_ij" .-> CC & STEP
  STEP --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,UNET,TPL,GAT,EP,Z0 own
  class TRG,AFF,MASK,CC,STEP newv
  class IN,OUT io
```

### Phần mới: hạt giống Dash-CC trực tiếp + cổng miễn mẫu lặp trơn + `l1_affinity` phân tầng, `+327` tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `tpl_trunk_gate` | `Linear(2, 1)` (zero-init, nhân dư `tpl_ctx` bởi `1 − tanh(u)·dcf`) | `(B, N, 1)` | `3` |
| `belief_refiner.v60_step` | `Linear(4, 64)` (zero-init, `[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]`, nhân `in_dc_f`) | `(BN, 64)` | `320` |
| `belief_refiner.v60_tpl_gate` | `Linear(3, 1)` (zero-init, nhân `tpl_step` bởi `1 − tanh(u)·dcf` từ `[is_dn, dcf, dc_raw_same_max]`) | `(BN, 1)` | `4` |
| `l1_affinity_loss_v60_poly` | Hàm mất mát phân tầng 2 giỏ (`w=0,20`, 0 CPU sync: `30 %` `same_l1` chênh dài lớn + `70 %` phạt âm chéo `1,5×`) | scalar | `0` |
| `dashize_window` (`dash_aug=0,45`) | Sửa đồng bộ `LOG_WIDTH` toàn nhóm style gốc khi `boost_micro_w` bật + `is_micro=0,55` (`0,28–1,35 pt`) | window | `0` |
| **Tổng phần mới `v60-poly`** | | | **`327`** |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,47 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke59-Poly` + `edge/group`) | `6.427.445` | `36,53 %` | tự viết (`openstroke59-poly`) |
| **Phần mới `v60-poly`** (`tpl_trunk_gate` + `v60_step` + `v60_tpl_gate`) | **`327`** | **`0,0019 %`** | tự viết |
| **Tổng** | **`17.594.684`** | **`100 %`** | **`36,53 %` tự viết** |
