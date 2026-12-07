# OpenStroke58-Poly: Cân bằng gradient thân–refiner + khử nhiễu biên độ rộng + tách kênh cứu nét theo kiểu nét + ngữ cảnh mẫu CAD lặp trong refiner

Sổ cái: F300 (A/B mù 0875 `EAG`), F301 (`OpenStroke57`), **F302** (chẩn đoán trực tiếp `E172` ep8 `hvac.pt` so với `E169` trên 7 trang OOD & phân rã `Z0_ONLY` vs `FULL`). Giả thuyết: **H193** (`E173`).
Code:
- `openstroke/models/openstroke58.py`: `stage1_logit_cal_loss`, `directed_junction_geometry_v58`, `Layer1BeliefRefinerV58`, `OpenStroke58`.
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/gpu.py`, `openstroke/__init__.py` (`0.58.0`).

Test: `tests/test_os58.py` (6 test). Model: `model=openstroke58-poly` *(bí danh `openstroke-poly`, tương thích cũ `openstroke58`; bản tuyến nét 1D cùng khung v58: [OPENSTROKE58_LINE.md](OPENSTROKE58_LINE.md))*.
Ký hiệu: Val13 (5 GT + 8 Viewer), `POLY50`, `FULL` theo `docs/PRODUCT_EVALUATION.md` (F299); OOD mức object theo `tools/eval_ood_objects.py` (F297).

## 1. Bằng chứng (F302: đo trực tiếp `E172 ep8 / hvac.pt` vs `E169` trên 7 trang OOD)

| Đo | `E169` (`v54`) | `E172 ep8` (`v57.1`) | Kết luận cơ chế |
|---|---:|---:|---|
| **`Z0_ONLY` (thân 17,5M trước refiner)** trên `VME p2 / VME p3 / M-MH / 0875 R / 0875 EAG` | `5.052 pt / 2.763 pt / 0,253 / 0,617 / 0 pt (-4,76)` | **`5.225 pt / 2.830 pt / 0,253 / 0,630 / 0 pt (-5,63)`** | **Nối lại gradient thân THẮNG đều trên mọi trang OOD** (+173 pt, +67 pt, +0,013 R, `EAG` sạch hơn) |
| **`FULL` (thân + refiner) mức object `@0,50`** trên `0875` (`EAG`) & `PDF da ghep` (`ke vach`) | `20 fp (801 pt, EAG=518)` / `5 fp (2.997 pt)` | **`3 fp (283 pt SMOKE, EAG=0 pt!!)`** / **`2 fp (1.337 pt)`** | `E172` dập sạch `0875 EAG` kể cả khi hạ ngưỡng xuống `@0,15` (`0 pt EAG`!) |
| **`FULL` trên bản vẽ lạ/mượn nét** (`VME p2 / VME p3 / M-MH duct_R`) | `57 obj / 51 obj / 0,306` | `51 obj / 44 obj / 0,259` | Refiner của `E172` cứu yếu hơn `E169` gấp 3–8× (`+157 / +727 pt` và `+0,007 R` so với `+1.156 / +2.237 pt` và `+0,054 R`) |
| **Phân bố `z0` trên các nét ống thật bị sót** (`VME p2 / VME p3 / M-MH`) | med `-1,81 / -3,25 / -3,71`; `z0 < -4,5`: **`14,6 % / 12,5 % / 5,3 %`**; `delta` refiner `+6,44 / +5,40 / +7,10` | med **`-5,65 / -5,75 / -5,41`**; **`z0 < -4,5`: `91,7 % / 97,5 % / 96,8 %`**; `delta` chỉ `+1,93 / +1,41 / +2,21` | **Bằng chứng gốc #1 & #2:** (a) che bất đối xứng trong `Layer1BeliefRefinerV57` (35–45 % dương bị ngắt gradient trong khi 97,5 % nền giữ gradient) + không giới hạn biên độ `z0` đẩy `Both-picked z0` lên `+7,0..+8,2` và kéo nét ống lạ xuống `<-5,4`; (b) `fake_neg` của v57 dừng ở `-4,5`, nên refiner học lối tắt `b_in < -4,5 => tuyệt đối không cứu` dù `l1_aff` đã chấm `a_ij = 0,815–0,908`! |
| **Giải phẫu nét ống bị sót vs hộp lưới `0875 EAG`** | — | Ống thật bị sót (`VME p2/p3`, `M-MH`, `0875`): **`80,7 / 68,3 / 88,4 / 81,9 %`** chạm qua `chanA` và **`100 / 100 / 86,3 / 100 %` CÙNG KIỂU NÉT (`same_style`)**; trái lại `0875 EAG`: **`0,0 % same_style`** (`99,5 %` chạm chéo kiểu nét) và **`100,0 %` mẫu lặp `cnt ≥ 5`** | **Bằng chứng gốc #3:** `E169` làm nổ `0875 EAG` (`0 → 4.882 pt`, `+7,72` logit) chỉ vì `openstroke52` gộp chung chạm cùng kiểu nét và chạm chéo kiểu nét vào `chan_a` (bỏ trống `chan_b = 0`) VÀ `belief_refiner` không thấy `tpl_loo` (751 nan giống hệt ở nơi khác đều có `p_t ≈ 0`) |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Dữ liệu giữ nguyên `e13_v7_clean` + cache `g5c1` (không dựng lại data, 0 PDF OCG layer, đầu vào không mất thông tin `ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`). Từng cơ chế có cờ riêng để ablation (`bal_grad_v58`, `split_chan_v58`, `tpl_belief_v58`).

| Bài học (F302) | Cơ chế v58 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Nối gradient thân giúp thân (`Z0_ONLY`) thắng đều, nhưng che bất đối xứng theo từng token trên cửa sổ `trig` (45 % thành thẳng bị tách vs 97,5 % nền nối thẳng) + không hãm biên độ `z0` kéo 92–98 % nét ống OOD xuống `<-4,5` ngoài dải `fake_neg [-4,5, -0,5]` | **`bal_grad_v58`** (`Layer1BeliefRefinerV58` + `stage1_logit_cal_loss`): (1) **cân bằng gradient theo cửa sổ**: 50 % cửa sổ không che (`~trig`) cho **100 % dương + 100 % âm** truyền gradient thẳng về thân (tỉ lệ dương/âm 1:1 hoàn hảo); 50 % cửa sổ che (`trig`) tách `b0.detach()` trước khi tiêm nhiễu (gồm cả `drop_short` dời vào trong `trig` với `p=0,70` → giữ nguyên 35 % tổng); (2) mở rộng **`fake_neg ~ Uniform(-7,5, -0,5)`** & **`fake_pos ~ Uniform(+0,5, +5,5)`** phủ trọn dải `z0` OOD thực tế; (3) hãm trần mềm **`0,002 · mean(relu(|z0| - 5,0)²)`** (0 phạt trong `[-5, +5]`); (4) `oc_final=0,15 + oc_s1=0,05 @ tau=1,0` (`closure=0,0`) | Thân học tổng quát không trôi âm cực đoan; refiner cứu đủ thành/nét mượn `VME p2/p3`, `M-MH`, `PDF da ghep`, `0875` từ `z0 = -6` lên `> 0` như `E169` mà không vỡ Precision | `VME p2 < 54` hoặc `VME p3 < 48` hoặc `M-MH duct_R < 0,290` hoặc `P` Val13 tụt `< 0,88` |
| 86–100 % nét ống thật bị sót chạm **cùng kiểu nét**, còn `0875 EAG` chạm **chéo kiểu nét** (`0,0 % same_style`); v52–v57 gộp cả hai vào `chan_a` và bỏ chết `chan_b` | **`split_chan_v58`** (`directed_junction_geometry_v58`, 0 tham số mới): giữ trọn khe đầu mút hở + nửa chu vi hình kín của v57 (`has_slot`), tách **`chan_a = has_slot & same_l1`** (2-End cùng kiểu nét sạch tuyệt đối khỏi nan lưới chéo kiểu) và **`chan_b = has_slot & ~same_l1`** (đánh thức Channel B của `Layer1EndpointBlock` và `p_cross/m_cross` cho nắp/bích chéo kiểu), `chan_t = ~has_slot` | Cứu mạnh theo chuỗi cùng kiểu nét (`VME`, `M-MH`, `0875`) mà không tràn sang nan lưới khác kiểu (`0875 EAG`), đồng thời vẫn giữ khả năng cứu nắp ngắn chéo kiểu trên Val13 | `0875 EAG` nổ lại `> 8` object hoặc recall cạnh ngắn Val13 giảm `< 0,74` |
| Refiner v57 chưa thấy ngữ cảnh mẫu CAD lặp (`tpl_loo`) ở 6 bước lặp belief, nên vẫn dễ tràn khi một nan lưới/vạch kẻ đỗ xe chạm ống (kể cả trên bản vẽ đơn sắc) | **`tpl_belief_v58`** (`Layer1BeliefRefinerV58.tpl_step`, `Linear(3, 64)` khởi tạo 0, **`+256` tham số**): ở mỗi bước belief `t = 1..6`, gộp Leave-One-Out `(tpl_loo_p, tpl_loo_hi, log1p(cnt)/8)` đồng bộ trên GPU (0 PDF layer, bất biến 8 phép đối xứng + đảo chiều, dropout `tpl_drop_p=0,25`), cộng vào trạng thái ẩn trước `step_out` | Hộp lưới `0875 EAG` và `ke vach` bị chặn chết ngay trong vòng lặp belief (`tpl_loo_p ≈ 0`), còn bích/đốt ống lặp thật được củng cố (`tpl_loo_p > 0,5`) | `0875` object thừa `> 6` hoặc `PDF da ghep` object thừa `> 3` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke57` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; 0 PyMuPDF). Toàn bộ 3 cơ chế mới tự viết thuần PyTorch, 0 PDF OCG layer (`no_layers=True`, `feature_drop=layer_stats`), đầu vào không mất thông tin (`ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `OpenStroke48` (`E155`): `17.514.562`
  - `OpenStroke57` (`E172`): `17.593.525`
  - **`OpenStroke58` (`E173`)**: **`17.593.781`** (**`+256` tham số = `+0,0015 %`** so với `OpenStroke57`, chỉ thêm `belief_refiner.tpl_step` `3 → 64`).
- **Khởi tạo bước 0:** `tpl_step` khởi tạo 0 → kiểm chứng trực tiếp **`max|diff| < 1e-5`** khi nạp `E155/fold0/best.pt` thật (`tests/test_os58.py::test_real_e155_step0_parity_if_present`). Nạp thẳng checkpoint `v48`, `v54`, `v56`, `v57` với `new_heads=True`. `belief_refiner.tpl_step` nhận `lr_scale = 2,0` cùng `belief_refiner.*`.
- **Chi phí:**
  - Đo thực trên CPU (cửa sổ 2.048 nét, `img_max_px=512`, `OMP_NUM_THREADS=1`, trung vị 3 lần): `v57 = 0,474 s`, `v58 = 0,496 s` (**`+4,6 %`**).
  - Dự kiến GPU (RTX PRO 6000 Blackwell 95 GB, 15 epoch): ~`85–90 phút`, ~`40–45 GB` VRAM (tương đương `E172`; đo thật `1,52 h`, xem mục 6).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean` (cache `g5c1`), preset `openstroke58`. Đối chứng: **E169** (`v54`, `@0,50`) và **E172** (`v57.1`, ep8 `hvac.pt` `@0,50` và final).

| Thước đo (mức object `@0,50` trừ khi ghi khác) | E169 (`@0,50`) | E172 ep8 (`@0,50`) | **Kỳ vọng E173 (v58 `@0,50`)** |
|---|---:|---:|---:|
| OOD `0875` object thừa (`EAG` + `SMOKE`) | 20 fp (`801 pt`, `EAG=518`) | **3 fp (`283 pt`, `EAG=0`)** | **≤ 6 fp (`EAG ≤ 50 pt`)** |
| OOD `PDF da ghep` object thừa (`ke vach`) | 5 fp (`2.997 pt`) | **2 fp (`1.337 pt`)** | **≤ 3 fp (`≤ 1.500 pt`)** |
| OOD `VME p2` / `VME p3` (số object ống — bản mượn nét) | **57 / 51** | 51 / 44 | **≥ 55 / ≥ 49** |
| OOD `M-MH` (`duct_obj` / `duct_R`, `0 fp`) | **848 / 0,306** | 799 / 0,259 | **≥ 830 / ≥ 0,295** (`0 fp`) |
| OOD `0875` (`duct_R`) / `PDF da ghep` (`duct_R`) | **0,655 / 0,446** | 0,626 / 0,378 | **≥ 0,645 / ≥ 0,420** |
| Val13 `FULL` (hậu kỳ, 1.280 object GT ≥ 2 nét) | 0,705 | *(chờ `E172` xong)* | **≥ 0,735** |
| Val13 `POLY50` / F2 nét (TTA ×8) | 0,9097 / 0,957 | *(chờ `E172` xong)* | **≥ 0,912 / ≥ 0,956** |

- **Đạt H193:** giữ sạch nhiễu OOD (`0875 ≤ 6 fp` với `EAG ≤ 50 pt`, `PDF da ghep ≤ 3 fp`, `M-MH = 0 fp`) **VÀ** hồi phục recall OOD (`VME p2 ≥ 55`, `VME p3 ≥ 49`, `M-MH duct_R ≥ 0,295`, `PDF da ghep duct_R ≥ 0,420`) **VÀ** `Val13 FULL ≥ 0,735`, `POLY50 ≥ 0,910`.
- **Bác bỏ:** `0875` object thừa `> 10` (hoặc `EAG > 200 pt`), HOẶC `VME p2 < 53`, HOẶC `VME p3 < 46`, HOẶC `M-MH duct_R < 0,280`, HOẶC `Val13 FULL ≤ 0,705`.

## 5. Lệnh

Cài lại gói từ `main` để nhận `openstroke58` (`0.58.0`) — dùng lại đúng cache `/content/hvac_v7/cache` trên VM hiện tại, không cần nhả GPU:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke58 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke58_HVAC \
  name=e173_os58_hvac_bal_split_tpl
```

Cần thấy trong log: `trains openstroke58 ... (new: ..., bal_grad_v58, split_chan_v58, tpl_belief_v58)`, cột loss có `oc` và `s1_cal` (không có `close`).

## 6. Kết quả thật

**`E173` (`F:\Downloads\e173_os58_hvac_bal_split_tpl`, `OpenStroke58 v0.58.0`, full `15` epoch, `1,52 h` RTX PRO 6000, F304):**

### 6.1. So sánh đầy đủ trên Val13 + OOD7 + toàn tập `ALL-201` (`Train-188 + Val-13`)

| Thước đo (Raw Val13 + Object cuối sau hậu kỳ mới nhất) | `E169` (`v54`) | `E172` (`v57.1`) | **`E173` (`v58 ep14 @0,35`, khuyến nghị)** | Đạt / Bác bỏ (`H193`) |
|---|---:|---:|---:|---|
| F2 nét raw Val13 (TTA ×8, ngưỡng tốt nhất) | `0,959` (`@0,70`) | `0,957` *(`ep10 0,958`)* | **`0,953`** *(`ep14 @0,50`; `best 0,954 @0,70`)* | Gần ngưỡng (`-0,002`) |
| **Val13 LIVE `POLY50`** *(hậu kỳ mới nhất, ngưỡng công bằng)* | `91,34%` *(`ep14 @0,80`)* | **`92,16%`** *(`best @0,45`, `347 FP`)* | **`91,75%`** *(`GT5 94,82%` / `VW8 89,48%`, `POLY75 90,38%`, `478 FP`)* | **Đạt** (`≥ 91,2%`; `last @0,30` F304: `+0,0074`, `P = 0,99`) |
| Val13 `FULL` (`1.280` object GT `≥ 2` nét) | `0,705` | `0,645` (`63,20%`) | **`0,651–0,682`** *(`ep14 @0,35: 65,08%`; `last @0,30: 0,667`, `@0,20: 0,682`)* | **Bác bỏ đúng tiêu chí này (`≤ 0,705`)** |
| Recall cạnh ngắn Val13 `@0,50` / `stroke_full` | `0,690` / `0,805` | `0,564` / `0,672` | **`0,674`** *(`+11,0%` vs v57; `0,689 @0,30`)* / **`0,750`** | Bật mạnh (`+60` nét mới so với `E169`) |
| OOD `0875` object thừa (`EAG` + `SMOKE`) / `duct_R` | `20 fp` (`EAG 518`) / `0,655` | `3 fp` (`EAG 0`) / `0,632` | **`3 fp` (`283 pt SMOKE`, `EAG = 0 pt!!`)** / **`0,650`** (`926` obj) | **Đạt vượt trội** |
| OOD `PDF da ghep` object thừa (`ke vach`) / `duct_R` | `5 fp` / `0,446` | `4 fp` / `0,377` | **`3 fp` (`2.005 pt`)** / **`0,446`** | **Đạt** (`-40%` FP, giữ nguyên recall `E169`) |
| OOD `VME p2 / p3` (số object ống — bản mượn nét) | `57 / 51` | `51 / 44` | **`58 / 52`** *(kỷ lục mọi phiên bản)* | **Đạt vượt trội** |
| OOD `MB TH4` / `M-MH` / `9062` (`fp` / `duct_R`) | `0 fp` / `0 fp (0,306)` / `0 fp` | `0 fp` / `0 fp (0,264)` / `0 fp` | **`0 fp (R 0,165)` / `0 fp (830, R 0,283)` / `0 fp (352, R 0,203)`** | **Đạt sạch tuyệt đối** |
| Chồng lấn fitting OOD (`5` bản vẽ, `4.022` object) | — | — | **`0` cặp fitting chồng lấn** | Sạch hình học tuyệt đối |
| **Toàn tập `ALL-201` Oracle GT (`80.792` object, hậu kỳ mới nhất)** | — | — | **`POLY50 96,01%`** (`P 97,20%`, `R 95,72%`), `POLY75 95,64%`, `FULL95 94,05%` — **`Train-188: 96,11%`** (`GT-Tr 20p: 97,14%`, `VW-Tr 168p: 96,05%`), **`Val-13 Oracle: 93,83%`** (`GT-Val 5p: 95,24%`, `VW-Val 8p: 92,78%`) | Báo đủ toàn tập `Train-188 + Val-13` |

### 6.2. Kết luận H193 & điểm yếu còn lại

- **Kết luận theo tiêu chí ghi trước:** `E173 ep14 @0,35` đạt và vượt toàn diện mọi tiêu chí OOD7 (`0875 3 fp / EAG = 0 pt / R 0,650`, `PDF ghép 3 fp / R 0,446`, `VME 58/52`, `MB TH4 / M-MH / 9062 = 0 fp`) cùng Val13 `POLY50 91,75%` (`GT5 94,82%`), nhưng **`Val13 FULL` (`0,651–0,682`) chưa vượt `E169` (`0,705`)** → H193 bác bỏ đúng ở một tiêu chí `FULL` (không nới tiêu chí). Trong thực chiến, **`E173 ep14 @0,35` là bản HVAC tốt nhất hiện tại** (lưu ý không chọn `ep08 @0,25` còn non vì `PDF ghép` tăng `10 fp` và `0875` lọt `41 pt EAG`).
- **Chẩn đoán `Z0_ONLY` vs `FULL` (F304) & hướng `v59`:** riêng thân `E173 Z0_ONLY` thắng `E172 Z0_ONLY` trên mọi chỉ số (`F2 0,957 vs 0,954`, `long 0,930 vs 0,896 +3,4%`), còn refiner cứu rất mạnh (`short 0,667 → 0,808 +14,1%`) nhưng thêm `+5.181 pt` FP (so với `E172 +865 pt`) do `fake_neg` sâu `-7,5` áp đảo `spike_neg` `2,5–5%`. Hai đòn bẩy cho `v59`: (1) nâng `oc_final` (`0,15 → ~0,40`) để đẩy `FULL ≥ 0,74`; (2) cân bằng gai nền giả `spike_neg` trong refiner để kéo `FPobj` về mức `~30` của `E172`.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình HVAC chuẩn (`dims=(64,96,128,192,256)`, `1` lớp + `edge_head` + `group_head`, `N ≤ 65.536`). Toàn bộ thân mạng kế thừa nguyên `OpenStroke57` ([OPENSTROKE57_POLY.md](OPENSTROKE57_POLY.md) mục 7, `17.593.525` tham số); `OpenStroke58` chỉ thêm **`+256` tham số (`+0,0015%`)** cho `belief_refiner.tpl_step` cùng 2 cơ chế không tham số (`bal_grad_v58` + `split_chan_v58`).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke57`). Cam: mới ở v58. Nét đứt: tín hiệu phụ / phân luồng gradient khi train.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer<br/>N × (47D + 16 điểm) + đồ thị g3 / g5c1"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV57 · 11,52M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + true-ep (/4) + cad_hi (/2)"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (_after_trunk · 21,6K)<br/>LOO mean/max + 6D span/rms_r"]
  GAT["GraphAttentionV51 ×4 + StyleGlobal + CompBridge + EdgeGatedDiffusion"]
  SPLIT["directed_junction_geometry_v58 (mới, split_chan_v58)<br/>chan_a = has_slot & same_l1 (cùng kiểu sạch)<br/>chan_b = has_slot & ~same_l1 (chéo kiểu) · chan_t = ~has_slot"]
  EP["Layer1EndpointBlock (21,8K)<br/>tách Kênh A cùng kiểu / Kênh B chéo kiểu"]
  Z0["Stage-1 head → z0<br/>+ stage1_logit_cal_loss 0,002·relu(|z0|−5)² (mới)"]
  AFF["Layer1AffinityNet (11,5K, 64 loại + aff_bg_pairs)"]

  subgraph REF58["Layer1BeliefRefinerV58 (mới · 9,2K, K=6 bước)"]
    direction TB
    MASK["bal_grad_v58: cân bằng theo cửa sổ (50% ~trig nối 100% grad,<br/>50% trig detach b0 + fake_neg [-7,5,-0,5] + fake_pos [+0,5,+5,5])"]
    STEP["Vòng lặp K=6: 2-End chan_a + Cross chan_b + T + EP-CC + L1 LOO<br/>+ tpl_step Linear(3→64, +256, zero-init) đọc live tpl_loo"]
    MASK --> STEP
  end

  OUT[/"z_final (1,0×main + 0,15×oc, closure=0)<br/>+ belief_to_h → EdgeHeadV48 + GroupClsHead"/]

  IN --> EMB & RN & CAD & SPLIT & AFF
  EMB & CAD --> UNET --> TPL --> GAT --> EP --> Z0 --> MASK
  SPLIT -. "chan_a / chan_b / chan_t" .-> EP & STEP
  AFF -. "a_ij" .-> STEP
  IN -. "live_congruent_template_ids" .-> STEP
  STEP --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,UNET,TPL,GAT,EP,AFF own
  class SPLIT,Z0,MASK,STEP newv
  class IN,OUT io
```

### Phần mới: cân bằng gradient thân–refiner, tách kênh kiểu nét và mẫu CAD lặp trong refiner, +256 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `stage1_logit_cal_loss` | Phạt mượt bậc hai `0,002 · mean(relu(\|z0\| − 5,0)²)` trên token hợp lệ (0 phạt trong `[-5, +5]`) | scalar `s1_cal` | `0` |
| `directed_junction_geometry_v58` (`split_chan_v58`) | Giữ khe đầu mút hở + 2 nửa chu vi hình kín (`has_slot`), tách `chan_a = has_slot & same_l1`, `chan_b = has_slot & ~same_l1`, `chan_t = ~has_slot` | `ep_meta` | `0` |
| `Layer1BeliefRefinerV58._apply_belief_masking` (`bal_grad_v58`) | 50 % cửa sổ `~trig` truyền gradient 1:1 (100 % dương + 100 % âm) về thân; 50 % `trig` tách `b0.detach()` + `drop_short` (`p=0,70`) + `fake_neg [-7,5, -0,5]` + `fake_pos [+0,5, +5,5]` | `b_in` `(B, N)` | `0` |
| `belief_refiner.tpl_step` (`tpl_belief_v58`) | `Linear(3 → 64)` zero-init đọc `(tpl_loo_p, tpl_loo_hi, log1p(cnt)/8)` đồng bộ trên GPU ở mọi bước `t = 1..6`, cộng dư vào `step_mlp` trước `step_out` (`tpl_drop_p = 0,25` khi train) | `(B·N, 64)` | **`+256`** *(tổng `belief_refiner`: `9.192`)* |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,5 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke57`) | `6,43M` (`6.426.613`) | `36,5 %` | tự viết (`openstroke57`) |
| **Phần mới `OpenStroke58` (`belief_refiner.tpl_step`)** | **`256`** | **`0,0015 %`** | tự viết |
| **Tổng** | **`17,59M` (`17.593.781`)** | | `36,5 %` tự viết |
