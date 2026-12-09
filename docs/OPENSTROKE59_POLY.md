# OpenStroke59-Poly: Bảo vệ chuỗi nét đứt thẳng hàng + lan truyền hạt giống toàn chuỗi + tăng cường nét đứt 2D trên dữ liệu `e13_v9_verified`

Sổ cái: F302–F304 (`OpenStroke58-Poly` `E173`), F306 (`OpenStroke59-Line` mẫu lặp nét đứt), **F309** (chẩn đoán trực tiếp `E173 ep14` trên bản vẽ thực tế `1.TKCS-NOXH1-HVAC` trang 9–14 & kiểm toán phân bố nét đứt trên `e13_v7_clean` / `e13_v9_verified`). Giả thuyết: **H197** (`E177`).
Code:
- `openstroke/models/openstroke59_poly.py`: `compute_dash_chain_poly`, `Layer1BeliefRefinerV59Poly`, `OpenStroke59Poly`, `OBJ_COMPLETE_V59_POLY_*`.
- `openstroke/data.py`: `dash_split_line`, `dashize_window` (`Augment.dash_aug = 0.35`).
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/gpu.py`, `openstroke/ribbon.py`, `tools/eval_ood_hvac.py` (`--stress dash | micro_dash`).

Test: `tests/test_os59_poly.py` (`5` test, gồm kiểm khớp bước 0 `< 1e-5` trực tiếp trên checkpoint thật `E173 ep14_deploy.pt` & `OpenStroke48`). Model: `model=openstroke59-poly` *(bí danh `openstroke-poly`)*.
Ký hiệu: Val13 (`5` GT + `8` Viewer), `ALL-201` (`188` Train + `13` Val), `POLY50` / `POLY75` / `FULL` theo `docs/PRODUCT_EVALUATION.md` (F299); OOD7 mức object theo `tools/eval_ood_objects.py` (F297); stress `--stress dash` (`4,0/2,0 pt`) & `--stress micro_dash` (`0,36/0,18 pt`) theo `tools/eval_ood_hvac.py`.

## 1. Bằng chứng

Số đo trực tiếp trên mốc đang triển khai **`E173` (`OpenStroke58-Poly ep14_deploy.pt`)** trên bản vẽ OOD thực tế `1.TKCS-NOXH1-HVAC [9].pdf` (cùng toàn bộ 6 trang 9–14 của `1.TKCS-NOXH1-HVAC.pdf`), trên `e13_v7_clean` / `e13_v9_verified`, và tồn đọng từ F304:

| Đo trực tiếp (`E173 ep14`, 0 layer) | Số đo thật | Nguồn |
|---|---:|---|
| Bản chất các duct bị sót trên `1.TKCS-NOXH1-HVAC [9].pdf` (tuyến `P. GOM RÁC → WC → P. HẠ THẾ → KHO DCVS`) | **`1.369`** đoạn vi-nét đứt (`dashed_attr=0`, `L = 0,30–0,36 pt`, `gap = 0,18 pt`, `w = 1,14 pt`); cả **6 trang 9–14** cùng `medL = 0,36 pt` | F309 |
| Raw model `E173` trên `1.369` vi-nét đứt vs `3` Elbow nét liền cùng tuyến | Vi-nét đứt: **`0 / 1.369`** đạt ngưỡng (`med p = 0,0063`, `max p = 0,0947`); Elbow nét liền: **`3 / 3`** (`p = 0,92–1,00`) | F309 |
| **Oracle hậu kỳ** (khi gán `prob = 0,99` cho `1.369` vi-nét đứt trên `NOXH1`) | `micro_2m`: Duct **`4 → 10`** (`13 → 19` obj); `legacy_v21`: Duct **`4 → 8`**, Elbow **`2 → 4`** (`0` FP nền) → **100 % lỗi nằm ở raw model** | F309 |
| Phân rã `Stage-1 (z0)` vs `Refiner (z_final)` & đồ thị `g5c1` trên `NOXH1` | `g5c1` đã nối **`1.189 / 1.369` (`86,9 %`)** vào cùng CC với Elbow đã bắt; nhưng `z0 med = -5,28`, `z_final med = -5,06` (`delta = +0,20`; kể cả `hop = 1` chạm thẳng Elbow chỉ `delta = +0,38`, `z_final = -5,08`) | F309 |
| Bẫy `CongruentTemplate` (`t_cnt`) trên `NOXH1` | `live_congruent_template_ids` gom **`1.220 / 1.369`** vi-nét đứt vào **1 mẫu lặp khổng lồ `t_cnt = 1.220`** (vs `t_cnt = 1..4` ở ống/elbow liền) → cả thân lẫn `tpl_step` dập nhầm như nan lưới nền `0875 EAG` | F309 |
| Độ phủ duct nét đứt trong dữ liệu HVAC (`e13_v7_clean` / `e13_v9_verified`) | Train `e13_v7`: **`204 / 37.639` (`0,54 %`)**; Val13: **`1 / 1.518` (`0,07 %`)**; `e13_v9_verified`: `230` cái (`medL 2,16–7,08 pt`), chỉ **`4` cái `≤ 1,0 pt` (`0,01 %`)** và **`0` cái ở `0,36 pt`** | F309 |
| Probe 0-GPU cơ chế mới `compute_dash_chain_poly` + `dash_cc_root` trên `NOXH1` thật | **`99,1 %`** (`1.356/1.369`) đạt `is_dash_node = 1` (`dash_chain_frac med = 0,997`); **`79,5 %`** (`1.088/1.369`) nhận `dc_seed_max ≥ 0,35` từ Elbow **ngay bước 1** (`92,4 %` tính cả Reducer `p=0,21`), trong khi nền chỉ **`0,0327 %`** (`21/64.142`, SNR `2.430×`) | F309 |
| Tồn đọng của `E173` trên Val13 (`e13_v7_clean`) & nâng cấp nhãn `e13_v9_verified` | `Val13 FULL = 0,651–0,682` (hụt mốc `0,705` do `oc_final = 0,15` nhẹ); `e13_v9_verified` sạch hơn `e13_v7_clean` trên **`98 / 201` trang** (`705` nhãn nét `label` & `943` `ocls`, bỏ mảnh vụn C1 & damper lồng C5) | F304 / F309 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Dữ liệu nâng cấp lên **`datasets/e13_v9_verified`** (`201` trang cùng `folds.json` `hvac10b`: `188` Train / `13` Val, `0` PDF OCG layer, đầu vào không mất thông tin `ribbon_canon = False`, `ribbon_aug = 0,25`, `heavy_pen = 0,0`). Đây là thay đổi gộp gồm **3 phần trực giao** (tách ablation bằng `--poly-v59 false`, `--dash-aug 0.0`, hoặc đổi `data=e13_v7_clean`).

| Bài học (F304 / F309) | Cơ chế `v59-poly` | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Tập Train chỉ có `0,54 %` duct nét đứt (`0,00 %` vi-nét đứt `0,36 pt`), nên thân `Stage-1` chưa từng học thành ống băm thành hàng trăm đoạn ngắn đi kèm Elbow nét liền | **`dash_aug = 0,35`** (`openstroke.data.dashize_window`): băm các đoạn thẳng mở thành chuỗi shape con rời thật sự (`dashed = 0`, cập nhật `x/xy/pts`, `cKDTree` lân cận, `style_share`, ánh xạ cạnh nối Elbow vào đoạn con gần nhất & sinh cạnh chuỗi `1\|16\|32` + nhảy bước `2\|16\|32` khớp `g5c1`), phủ cả **nét đứt chuẩn (`1,8–8,5 pt`)** (`55 %`) lẫn **vi-nét đứt (`0,30–1,40 pt`)** (`45 %`) qua **3 chế độ chống shortcut**: Mode 1 (`45 %`) băm `20–60 %` Duct giữ Elbow liền + băm đồng chế độ trên nền thẳng; Mode 2 (`35 %`) label-blind theo nhóm kiểu nét; Mode 3 (`20 %`) chỉ băm nền thẳng (`label = 0`) | Bắt đủ tuyến duct nét đứt & vi-nét đứt (`NOXH1` ≥ `8/10` Duct; `--stress dash` & `--stress micro_dash` recall `≥ 0,80`) mà không bùng FP trên nét đứt kiến trúc/trục nền | `NOXH1` Duct `< 7/10`, HOẶC `--stress micro_dash` recall `< 0,65`, HOẶC OOD7 nổ FP nền `> 10` obj |
| `CongruentTemplate` gom `1.220` vi-nét đứt vào cùng 1 giỏ với nan lưới nền song song (`0875 EAG`), còn `K = 6` bước refiner không đi hết tường `135` đoạn `0,36 pt` | **`poly_v59`** (`+576` tham số zero-init, 0 PDF layer, bất biến 8 phép đối xứng + đảo chiều): (1) **`compute_dash_chain_poly` + `tpl_dash_proj = Linear(2, 64)` (`+192`)** sau `tpl_ctx` tách rạch ròi chuỗi nối đuôi thẳng hàng (`par ≥ 0,90`, `align ≥ 0,85`, giữ độ dài đồng nhất để không nuốt Elbow vào chuỗi) khỏi lưới song song (`align ≈ -1,0`); (2) **`Layer1BeliefRefinerV59Poly.v59_step = Linear(5, 64)` (`+384`)** chạy GPU Shiloach-Vishkin CC trên cạnh nét đứt để bơm hạt giống ngoài chuỗi `[is_dash_node, dash_chain_frac, dc_seed_max, dc_seed_sum, dc_len_log]` tức thì dọc toàn tuyến + Mode D che trọn chuỗi nét đứt dương trong `25 %` cửa sổ `trig` | Khôi phục tức thì cả tuyến vi-nét đứt `135` đoạn từ hạt giống Elbow (`NOXH1` micro-dash `R ≥ 0,85`) mà giữ **`0875 EAG = 0 pt`**, **`PDF da ghep ≤ 3 fp`** | `0875 EAG > 50 pt` (nhiễu lưới quay lại), HOẶC `NOXH1` micro-dash `R < 0,70` |
| `E173` hụt `Val13 FULL` (`0,651–0,682` vs `0,705`) và refiner còn dư FP trên mẫu lặp nền (`+5.181 pt` vs `E172 +865 pt`), cộng `98` trang nhãn `e13_v7` đã được kiểm toán sạch hơn ở `e13_v9_verified` | Nâng `OBJ_COMPLETE_V59_POLY_FINAL_W = 0,25` (`s1 = 0,05`, `tau = 1,0`) + cân bằng gai mẫu lặp nền phi-nét-đứt (`t_cnt ≥ 4 & dash_chain_frac < 0,35`: `p = 0,08` + `20 %` cửa sổ `trig` dâng mồi cục bộ `20–40 %` thành viên mẫu pure-BG, miễn `dash_chain_frac ≥ 0,35`) + train trên **`e13_v9_verified`** | Đẩy **`Val13 FULL ≥ 0,720`** (vượt mốc `0,705`), giữ/tăng **`Val13 POLY50 ≥ 92,0 %`**, giảm FP Val13 so với `E173` (`< 400` FP) | `Val13 FULL < 0,700`, HOẶC `Val13 POLY50 < 91,3 %`, HOẶC `GT5 POLY50 < 94,0 %` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke58-Poly` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; `0` PyMuPDF). Toàn bộ khối mới và `dashize_window` tự viết thuần PyTorch / NumPy, `0` PDF OCG layer (`no_layers = True`, `feature_drop = layer_stats`), đầu vào không mất thông tin (`ribbon_canon = False`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False, edge_head=True, edge_pairs=True, group_head=True)`):**
  - `OpenStroke58-Poly` (`E173`): `17.593.781`
  - **`OpenStroke59-Poly` (`E177`)**: **`17.594.357`** (**`+576` tham số = `+0,0033 %`**: `tpl_dash_proj` `2 → 64 = 192` + `belief_refiner.v59_step` `5 → 64 = 384`; bản không phụ đầu `17.558.154`).
- **Khởi tạo bước 0 & tương thích:** cả `tpl_dash_proj` và `belief_refiner.v59_step` đều khởi tạo `0` → kiểm chứng trực tiếp **`max|diff| < 1e-5`** khi nạp checkpoint thật `E173 ep14_deploy.pt` và `OpenStroke48` (`tests/test_os59_poly.py::test_step0_parity_from_v58_v48_and_real_e173`). Cả hai khối mới nhận `lr_scale = 2,0` trong `trainer.param_groups`.
- **Chi phí:**
  - Đo thực trên CPU đơn luồng (`OMP_NUM_THREADS=1`, cửa sổ `2.048` nét thật từ `e13_v9_verified`, `img_max_px=512`, trung vị 3 lần): `openstroke58-poly = 1,966 s`, `openstroke59-poly = 2,110 s` (**`+7,3 %`** trên CPU 1 luồng; trên GPU dự kiến `< 2 %`).
  - `dashize_window` trên cửa sổ `N = 36.747` thật: trung vị `144,5 ms` ở `35 %` cửa sổ (~`50 ms` trung bình trong background DataLoader worker, ẩn sau thời gian GPU).
  - Dự kiến GPU (RTX PRO 6000 Blackwell / A100, `15` epoch, warm-start từ `E173`): ~`1,5–1,7 h`, ~`42–48 GB` VRAM.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo warm-start trực tiếp từ **`E173` (`ep14_deploy.pt` hoặc `last.pt` EMA)**, `15` epoch (`lr0 = 0,0005`), tập dữ liệu đóng băng mới **`datasets/e13_v9_verified`** (`188` Train / `13` Val, cùng `folds.json` `hvac10b`, thư mục cache mới `cache_v9`), preset `openstroke59-poly`. Chấm đủ cả **raw (Val13 TTA ×8 + stress `--stress dash` / `--stress micro_dash`)** lẫn **object cuối sau hậu kỳ trên toàn bộ `Train-188 + Val-13 + OOD7 + NOXH1`**.

| Thước đo (mức object sau hậu kỳ mới nhất trừ khi ghi raw) | `E173` (`v58-poly ep14 @0,35`) | `E172` (`v57.1`) | **Kỳ vọng `E177` (`v59-poly`)** |
|---|---:|---:|---:|
| Raw Val13 F2 nét (TTA ×8, ngưỡng tối ưu) | `0,953` *(đỉnh `0,954`)* | `0,957` | **`≥ 0,955`** |
| **Val13 LIVE `POLY50` / `POLY75`** | `91,75%` / `90,38%` | `92,16%` / `90,96%` | **`≥ 92,0%` / `≥ 90,7%`** (`GT5 ≥ 94,8%`) |
| **Val13 LIVE `FULL`** (`≥ 2` nét) | `0,651–0,682` | `0,645` | **`≥ 0,720`** (vượt mốc `E169 0,705`) |
| **Train-188 LIVE `POLY50`** *(chấm đủ qua `openstroke scores --split all`)* | *(chưa chạy LIVE full)* | *(chưa chạy)* | **`≥ 94,5%`** (tiệm cận trần Oracle `96,1%`) |
| **OOD `1.TKCS-NOXH1-HVAC [9]`** (Duct / micro-dash `R` / FP nền) | `4/10` Duct / `0,0%` / `0` FP | — | **`≥ 9/10` Duct / `R ≥ 0,85` / `0` FP** |
| **Stress `--stress dash` & `--stress micro_dash`** trên OOD (`duct_R`) | `~0,00` (micro) | — | **`≥ 0,80`** (cả dash chuẩn & micro-dash) |
| OOD `0875` object thừa (`EAG` + `SMOKE`) / `duct_R` | `3 fp` (`EAG 0 pt`) / `0,650` | `3 fp` (`EAG 0`) / `0,632` | **`≤ 4 fp` (`EAG ≤ 50 pt`) / `≥ 0,650`** |
| OOD `PDF da ghep` object thừa (`ke vach`) / `duct_R` | `3 fp` / `0,446` | `4 fp` / `0,377` | **`≤ 3 fp` / `≥ 0,445`** |
| OOD `VME p2 / p3` (bản mượn nét) & `MB TH4 / M-MH / 9062` | `58 / 52`, `0 / 0 / 0 fp` | `51 / 44`, `0 / 0 / 0 fp` | **`≥ 56 / ≥ 50`, `0 / 0 / 0 fp`** |

- **Đạt H197:** `NOXH1 [9]` đạt **`≥ 8/10` Duct** (`micro-dash R ≥ 0,80`, `0` FP) **VÀ** `--stress dash` & `--stress micro_dash` đạt **`duct_R ≥ 0,78`** **VÀ** giữ sạch OOD7 (`0875 ≤ 5 fp` với `EAG ≤ 50 pt`, `PDF da ghep ≤ 3 fp`, `MB TH4 / M-MH / 9062 = 0 fp`) **VÀ** `Val13 POLY50 ≥ 91,8 %`, `Val13 FULL ≥ 0,710`.
- **Bác bỏ:** `NOXH1 [9]` Duct `< 7/10` (hoặc `micro-dash R < 0,65`), HOẶC `0875 EAG > 100 pt` (bùng nhiễu lưới nền), HOẶC `Val13 POLY50 < 91,3 %`, HOẶC `Val13 FULL < 0,695`.

## 5. Lệnh

Cài bản mới nhất từ `main` và giải nén bộ dữ liệu mới **`openstroke_hvac_v9_verified_data.zip`** (dùng cache riêng `/content/hvac_v9/cache` để không lẫn cache `v7`):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!mkdir -p /content/hvac_v9
!unzip -q -o /content/drive/MyDrive/Train/Datasets/openstroke_hvac_v9_verified_data.zip -d /content/hvac_v9
```

Train `OpenStroke59-Poly` (`E177`, warm-start trực tiếp từ trọng số **EMA fp32** của `E173/fold0/last.pt`, `15` epoch):

```bash
!openstroke train \
  data=/content/hvac_v9/e13_v9_verified \
  model=openstroke59-poly \
  weights=/content/drive/MyDrive/Train/OpenStroke58_HVAC/e173_os58_hvac_bal_split_tpl/fold0/last.pt \
  epochs=15 \
  cache=/content/hvac_v9/cache \
  project=/content/drive/MyDrive/Train/OpenStroke59_HVAC \
  name=e177_os59_poly_hvac_v9_dash
```

*(Ưu tiên `last.pt` vì giữ nguyên trọng số EMA `float32`; `ep14_deploy.pt` hoặc `best.pt` cũng nạp khớp bước 0 `< 1e-5`.)*

Cần thấy trong log:
- `trains openstroke59-poly ... (new: poly_v59)` và `17.59M params` (`17,594,357`)
- dòng augment có `ribbon_aug 0.25 | dash_aug 0.35`, `ribbon_canon=False`, `no_layers=True`
- bảng epoch có đủ cột `oc` và `s1_cal`.

Ngay sau khi train xong (~2–3 phút GPU), xuất điểm LIVE toàn bộ **`201` trang (`188` Train + `13` Val)** để chấm hậu kỳ đầy đủ `Train + Val`:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke59_HVAC/e177_os59_poly_hvac_v9_dash/fold0/best.pt \
  data=/content/hvac_v9/e13_v9_verified \
  split=all tta=1
```

## 6. Kết quả thật

Đã chạy hoàn tất **`15/15` epoch GPU** (`E177`, `e177_os59_poly_hvac_v9_dash6`, warm-start từ EMA của `E173/fold0/last.pt`, `2,78 h` trên `NVIDIA A100-SXM4-80GB`, trên `datasets/e13_v9_verified`, lưu tại `F:\Downloads\e177_os59_poly_hvac_v9_dash6`; xem F312):

### 6.1. So sánh trực tiếp trên Val13 (`e13_v9_verified`, cùng hậu kỳ mới nhất) & ca mục tiêu `1.TKCS-NOXH1-HVAC [9]`

| Thước đo (0 layer, cùng hậu kỳ & GT `e13_v9_verified`) | `E173 ep14` (`v58-poly`) | `E177 best` (ep 7, TTA ×8) | `E177 last` (ep 15, TTA ×8) | Đối chiếu `H197` |
|---|---:|---:|---:|---|
| Raw Val13 F2 nét (`@thr` / `@0,50`, TTA ×8) | `0,9515` (`@0,85`) / `0,9518` *(best)* | **`0,957`** (`@0,80`, `P 0,925 R 0,965`) / **`0,958`** (`P 0,902 R 0,973`) | `0,9532` (`@0,80`, `P 0,922 R 0,961`) | **Đạt vượt kỳ vọng (`≥ 0,955`)** |
| Raw model-only `mx` / `6cls` (TTA ×8) | `0,902` / `0,885` *(ep 7 TTA ×1)* | **`0,919`** (`GT 0,927 / VW 0,913`) / **`0,909`** (`GT 0,905 / VW 0,911`) | `0,908` / `0,911` *(ep 15 TTA ×1)* | Tăng mạnh (`Viewer 6cls +4,3 %`) |
| **Val13 LIVE `POLY50` / `POLY75` (`@peak`)** | `93,07%` / `92,25%` (`@0,35`, `FPobj 35,0/pg`) | **`93,31%` / `92,51%`** (`@0,65`, `P 0,891 R 0,944`, **`FPobj 28,5/pg`**) | `93,01%` / `92,24%` (`@0,65`, `FPobj 29,2/pg`) | **Đạt đỉnh mới (`-18,6 %` FP/pg vs `E173`)** |
| **Val13 LIVE `FULL` (`≥ 2` nét) & `worst`** | `@0,25`: `0,692` (`worst 0,803`) · `@0,35`: `0,685` · `@0,50`: `0,676` | **`@0,25`: `0,728` (`worst 0,821`, `POLY50 93,16%`)** · `@0,35`: `0,699` · `@0,50`: `0,689` · `@0,65`: `0,681` | `@0,25`: `0,708` · `@0,35`: `0,699` · `@0,65`: `0,664` | **Đạt vượt `0,720` ở `@0,25`** (`+0,036` vs `E173`), tụt dần ở ep 8–15 |
| **OOD mục tiêu `1.TKCS-NOXH1-HVAC [9]`** (`1.369` vi-nét đứt `0,36 pt`) | `4/10` Duct (`micro_R 0,0 %`, `med p 0,0063`, `0` FP) | `4/10` Duct (`micro_R @0,35 = 2,9 %`, `med p 0,0304`, `0` FP nền) | `5/10` Duct + `2` Reducer (`micro_R @0,35 = 6,2 %`, `med p 0,0338`, `0` FP nền) | **BÁC BỎ tiêu chí `NOXH1` (`< 7/10` Duct, `< 65 %` `micro_R`)** |
| **LIVE toàn tập `ALL-201` (`188` Train + `13` Val, `80.349` obj GT, TTA ×1)** | *(chưa chạy LIVE full trên `v9`)* | **`@0,50`: `Train-188 = 93,12%` (`GT-Tr 94,94%` / `VW-Tr 93,03%`, `FULL 86,5%`) · `Val-13 = 93,28%` (`GT-Val 95,22%` / `VW-Val 91,84%`) · `ALL-201 = 93,13%` (`POLY75 92,56%`, `FULL 85,5%`, `worst 71,6%`, `0/201` trang sập)** · `@0,65`: `ALL-201 = 93,00%` (`GT-Tr 95,09%`, `GT-Val 95,31%`, `FP/pg 47,7`) | **0 overfit (`Val 93,28% ≥ Train 93,12%`), `GT-Val 95,31%` vượt mốc `94,8%`**; `Train-188 93,12% < 94,5%` do `VW-Tr` có `52–56 FP/pg` |
| **OOD7 mức object (`eval_ood_objects` / `faces_first_hybrid`)** | `0875 @0,50`: `3 fp` (`fp_EAG 0 pt`, `raw_EAG 68 pt`) · `@0,35`: `5 fp` (`fp_EAG 55 pt`) · `PDF da ghep`: `3 fp` (`R 0,446`) · `VME 58/52` · `MB TH4 / M-MH / 9062: 0/0/0 fp` | **6/7 trang cực sạch**: **`PDF da ghep = 0 fp`** (`R 0,470 @0,35`, `+2,4 pp`!), `VME 57/52`, `MB TH4 / M-MH / 9062 = 0/0/0 fp`; **nhưng `0875` bùng `EAG`**: `@0,35: 66 fp` (`fp_EAG 1.719 pt`, `raw_EAG 2.288 pt`) · `@0,50: 27 fp` (`fp_EAG 655 pt`, `raw_EAG 1.020 pt`) · `@0,65: 10 fp` (`fp_EAG 191 pt`, `raw_EAG 355 pt`) | *(không chạy)* | **BÁC BỎ tiêu chí `0875 EAG ≤ 100 pt`** (dù 6/7 trang còn lại đạt kỷ lục) |

### 6.2. Kết luận H197 & giải phẫu nguyên nhân gốc trên `NOXH1` (đo trực tiếp `deep_probe_e177_noxh1.py`)

- **Kết luận thẳng thắn:** **`E177 best` (ep 7) lập kỷ lục mới trên Val13 + `ALL-201` (`e13_v9_verified`)** (`Val13 POLY50 = 93,31 %`, `GT-Val = 95,31 %`, `ALL-201 LIVE = 93,13 %`, `-18,6 %` FP/trang, `FULL @0,25 = 0,728`, `0/201` trang sập) và cực sạch trên **6/7 trang OOD7** (`PDF da ghep: 3 → 0 fp` và `duct_R +2,4 pp`, `MB TH4 / M-MH / 9062 = 0 fp`), **nhưng H197 BỊ BÁC BỎ trên đúng 2 chỉ tiêu OOD mục tiêu**: (a) vi-nét đứt `NOXH1` (`4–5/10` Duct, `micro_R 2,9–6,2 %`) và (b) `0875 EAG` (`fp_EAG 191–1.719 pt`, `raw_EAG 355–2.288 pt` vs `E173` `0 pt @0,50`). Từ ep 8–15 điểm trượt nhẹ (`best_deploy.pt` vượt `last_deploy.pt`).
- **4 nguyên nhân gốc đo trực tiếp bên trong `E177` (`deep_probe_e177_noxh1.py` & `probe_0875_refiner_channels.py`):**
  1. **`Layer1AffinityNet` (`a_ij`) bóp chết cạnh `micro-dash ↔ solid Elbow` trên `NOXH1`:** `compute_dash_chain_poly` + `dash_cc_root` tách hoàn hảo (`NOXH1: 1.354/1.369 = 98,9 %` vào `in_dc`, `dcf = 0,997`; **`0875 EAG: 0/752 = 0,000 %`!**). Không nhân `a_ij`, **`1.265/1.369` (`92,4 %`)** nhận `dc_seed_max RAW = 1,000` qua `496` cạnh vật lý `chan_a` (`490/496 = 98,8 %` cùng kiểu nét `same_l1`!). Nhưng `Layer1AffinityNet` chấm trung vị **`a_ij = 0,078–0,079`** (`p10 = 0,029`, `p90 = 0,265`, do chênh lệch chiều dài `80×` `0,36 pt` vs `30 pt`), bóp `dc_seed_max = a_ij · p` xuống `0,461–0,478`.
  2. **`Stage-1` (`z0 = -4,99`) vẫn bị `CongruentTemplate` (`t_cnt = 1.220`) dập sâu & `tpl_step` (`norm = 2,32`) đè `v59_step` (`norm = 1,05–1,22`):** refiner chỉ đẩy được **`delta = +1,57`** (`-4,99 → -3,42` ep 7; `-4,84 → -3,29` ep 15) vì `tpl_step` vẫn kéo âm khi `tpl_loo_p = 0, t_log_cnt = 0,89` như lưới nền và `tpl_dash_proj` mới đạt norm `0,32–0,40`.
  3. **Bug lệch nét bút `boost_micro_w` trong `dashize_window` (`openstroke/data.py:2562`) gây ĐỒNG THỜI cả lỗi `NOXH1` lẫn bùng `0875 EAG`:** `boost_micro_w` (`50 %` ca micro-dash) chỉ nâng `LOG_WIDTH` trên vi-nét đứt con mà **không nâng trên Elbow cùng kiểu nét**, khiến `restyle_robust` tách chúng thành 2 màu/bút khác nhau (`chan_a → chan_b`)! Hậu quả kép: (i) lệch hoàn toàn `NOXH1` thật (`98,8 %` `same_l1`) và (ii) **vô tình dạy `chan_b` (`~same_l1`) loang mạnh từ ống sang vật thể khác bút chạm vào nó!**
  4. **Xác nhận 100 % `0875 EAG` FP đến từ loang `chan_b` của refiner (`oc_final = 0,25` + bug #3):** trên `0875`, cả `compute_dash_chain_poly` (`0/752`) lẫn thân `Stage-1` (`0/181`, `z0 med = -3,96`) đều sạch **0 pt**; **100 % (`137/137`) nét FP `EAG` có `chan_a = 0`, `l1_loo_p = 0,000`, `t_cnt = 127` và chỉ chạm ống qua cạnh chéo kiểu nét `chan_b = 137` (`a_ij med = 0,290 / p90 = 0,387`)**, bị refiner kéo lên `+4,00` logit (`+0,90` mạnh hơn `E173` do `oc_final 0,15 → 0,25` + bug `chan_b` #3).
- **Hướng khắc phục trực tiếp trong `OpenStroke60-Poly` ([OPENSTROKE60_POLY.md](OPENSTROKE60_POLY.md), `E178` / `H198`):** (1) `v60_step = Linear(4, 64)` đọc trực tiếp hạt giống ngoài chuỗi không bị `a_ij` bóp (`[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]`, chỉ kích hoạt khi `in_dc = 1` → `0,000` trên `0875 EAG`); (2) 2 cổng miễn mẫu lặp trơn khởi tạo 0 (`tpl_trunk_gate +3`, `v60_tpl_gate +4`: `scale = 1 − tanh(u)·dash_chain_frac`) tắt lực kéo âm mẫu lặp riêng cho chuỗi nét đứt (`dcf ≈ 1,0`) mà giữ `scale ≡ 1,0` trên `0875 EAG` (`dcf = 0,000`); (3) `l1_affinity_loss_v60_poly` phân tầng 2 giỏ (`30 %` riêng `same_l1` chênh dài lớn `0,36↔30 pt`, `70 %` cạnh thường giữ `same_l1 2×` và tăng phạt âm chéo kiểu nét `~same_l1` lên `1,5×` để dìm `duct ↔ EAG` xuống `< 0,05`); (4) sửa bug `boost_micro_w` nâng đồng bộ toàn nhóm kiểu nét gốc + cân lại `oc_final = 0,18` + `dash_aug = 0,45`.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình HVAC chuẩn (`dims=(64,96,128,192,256)`, `1` lớp + `edge_head` + `edge_pairs` + `group_head`, `N ≤ 65.536`). Toàn bộ thân mạng kế thừa nguyên `OpenStroke58-Poly` ([OPENSTROKE58_POLY.md](OPENSTROKE58_POLY.md) mục 7, `17.593.781` tham số); `OpenStroke59-Poly` chỉ thêm **`+576` tham số (`+0,0033 %`)** cho `tpl_dash_proj` (`+192`) và `belief_refiner.v59_step` (`+384`), cùng `dashize_window` (`dash_aug = 0,35`) khi huấn luyện.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke58-Poly`). Cam: mới ở `v59-poly`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer + dash_aug 0,35 khi train<br/>N × (47D + 16 điểm) + đồ thị g5c1"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV57 · 11,52M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + true-ep (/4) + cad_hi (/2)"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (21,6K)<br/>LOO mean/max + 6D span/rms_r"]
  DASH["compute_dash_chain_poly + tpl_dash_proj (mới · +192)<br/>Linear(2→64, zero-init): [is_dash_node, dash_chain_frac]<br/>tách chuỗi nối đuôi (par≥0,90, align≥0,85) khỏi lưới song song"]
  GAT["GraphAttentionV51 ×4 + StyleGlobal + CompBridge + EdgeGatedDiffusion"]
  EP["directed_junction_geometry_v58 + Layer1EndpointBlock (21,8K)"]
  Z0["Stage-1 head → z0 + stage1_logit_cal_loss"]
  AFF["Layer1AffinityNet (11,5K, aff_bg_pairs)"]

  subgraph REF59["Layer1BeliefRefinerV59Poly (mới · 9,6K, K=6 bước)"]
    direction TB
    MASK["bal_grad_v58 + Mode D (25% trig che trọn chuỗi nét đứt dương)<br/>+ gai mẫu lặp nền phi-nét-đứt (miễn dash_chain_frac≥0,35)"]
    CC["GPU Shiloach-Vishkin Dash-CC trên cạnh nối đuôi nét đứt<br/>→ hạt giống ngoài chuỗi (Elbow/Fitting): dc_seed_max, dc_seed_sum, dc_len_log"]
    STEP["Vòng lặp K=6: 2-End chan_a + Cross chan_b + T + EP-CC + L1 + tpl_step<br/>+ v59_step Linear(5→64, +384, zero-init) đọc tín hiệu Dash-CC"]
    MASK --> STEP
    CC -. "5D dash-CC" .-> STEP
  end

  OUT[/"z_final (1,0×main + 0,25×oc, closure=0)<br/>+ belief_to_h → EdgeHeadV48 + GroupClsHead"/]

  IN --> EMB & RN & CAD & AFF
  EMB & CAD --> UNET --> TPL --> DASH --> GAT --> EP --> Z0 --> MASK
  IN -. "g5c1 + live_congruent_template_ids" .-> DASH & CC
  AFF -. "a_ij" .-> CC & STEP
  STEP --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,UNET,TPL,GAT,EP,Z0,AFF own
  class DASH,MASK,CC,STEP newv
  class IN,OUT io
```

### Phần mới: bảo vệ chuỗi nét đứt thẳng hàng + lan truyền hạt giống Dash-CC, `+576` tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `tpl_dash_proj` | `Linear(2, 64)` (zero-init, cộng sau `tpl_ctx`) | `(B, N, 64)` | `192` |
| `belief_refiner.v59_step` | `Linear(5, 64)` (zero-init, cộng vào ẩn 64D của vòng lặp belief) | `(BN, 64)` | `384` |
| `compute_dash_chain_poly` & `dash_cc_root` | Không tham số (thuần GPU, 0 CPU sync, 0 PDF layer, bất biến 8 phép đối xứng + đảo chiều) | `(BN,)` | `0` |
| `dashize_window` (`dash_aug=0,35`) | Tăng cường dữ liệu huấn luyện (3 chế độ chống shortcut, nét đứt chuẩn + vi-nét đứt `0,30–1,40 pt`) | window | `0` |
| **Tổng phần mới `v59-poly`** | | | **`576`** |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,47 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke58-Poly` + `edge/group`) | `6.426.869` | `36,53 %` | tự viết (`openstroke58-poly`) |
| **Phần mới `v59-poly`** (`tpl_dash_proj` + `v59_step`) | **`576`** | **`0,0033 %`** | tự viết |
| **Tổng** | **`17.594.357`** | **`100 %`** | **`36,53 %` tự viết** |
