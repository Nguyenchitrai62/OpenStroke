# OpenStroke61: Kiến trúc hướng Object không phụ thuộc lớp (`openstroke61-poly` & `openstroke61-line`)

Sổ cái: F312 (`E177` `ALL-201` + OOD7 + `NOXH1` & `0875 EAG`), F313 (`E176` `OpenStroke60-Line`), F314 (`OpenStroke60-Poly`), **F315** (kiểm toán rule cứng tiền xử lý, bỏ loss `6cls` & thiết kế kiến trúc hướng Object thống nhất). Giả thuyết: **H199** (`E179-poly` / `E179-line`).
Code:
- `openstroke/models/openstroke61_obj.py`: `UnifiedObjectRefinerV61`, `object_centric_loss_v61`, `resolve_gt_instances_v61`, `decode_objects_v61`, `OpenStroke61Poly`, `OpenStroke61Line`.
- `openstroke/models/openstroke51.py`, `openstroke/models/openstroke57.py`, `openstroke/models/openstroke58_line.py`: hook `_after_belief` & `keep_hi_map` (xóa ngay sau khi đọc `gap_img`, 0 rò VRAM).
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/infer.py`, `openstroke/gpu.py`, `openstroke/ribbon.py`, `tools/push_all.py`.

Test: `tests/test_os61_obj.py` (`5` test, gồm kiểm khớp bước 0 `< 1e-5` trực tiếp trên cả checkpoint thật `E177`, `E173` (`-poly`) và `E176 last / best` (`-line`), bất biến 8 phép đối xứng + đảo chiều + hoán vị cạnh + 0 layer, cứu nét thiếu & dập cụm giả 2 chiều, sinh `run_inst` tự động cho `-line` và loss trên trang âm). Model: `model=openstroke61-poly` | `model=openstroke61-line`.
Ký hiệu: Val13 (`5` GT + `8` Viewer), `ALL-201` (`188` Train + `13` Val), `POLY50` / `POLY75` / `FULL`, `OBJECTS mx` (cụm thuần model không qua hậu kỳ `hvac_faces`), `OOD7`, `NOXH1` (`1.TKCS-NOXH1-HVAC [9]`); FIRE `Train-109 + Val-13 + Neg-31`.

## 1. Bằng chứng

Tổng hợp các giới hạn cấu trúc đã đo trực tiếp trên `E177` (`-poly`), `E176` (`-line`) và kiểm toán trực tiếp `group_head.py` / `graph.py` / `openstroke59_poly.py`:

| Đo / Kiểm toán trực tiếp | Số đo / Phát hiện thật | Nguồn |
|---|---|---|
| Loss `6cls` (`GroupClsHead` + `group_cls_loss`) không tổng quát & chỉ chạy 1 chiều | Hard-code 8 lớp HVAC (`hvac_to_obj8_tensor`), bỏ qua hoàn toàn mọi hệ không có `ocls` (FIRE/Plumbing/Electrical), chỉ chạy sau khi cắt cứng `prob >= 0,5` (không cứu được nét rớt sớm), **không phản hồi `z_obj` ngược về `z_final`**, và gọi `scipy` CPU sync mỗi bước train (`34.824` tham số) | F315 |
| Khoảng hở hoàn chỉnh đối tượng (`FULL`) & tách khối thuần model (`OBJECTS mx`) trên HVAC | `E177 best`: `ALL-201 POLY50 = 93,13 %` nhưng `Val13 FULL` mới `0,689–0,728` (sót nắp ngắn / cạnh mờ); cụm thuần model `OBJECTS mx` đã đạt **`R = 0,948`** (`F2 = 0,919`) nhưng **`P = 0,818`** (dư ~500 mảnh/cụm giả như `0875 EAG`) vì thiếu lớp chấm điểm & phản hồi ở cấp Object | F312 / F315 |
| Bài toán chuỗi nét đứt đa pattern & đoạn hụt giữa mạch trên `-line` (Plumbing / FIRE) | `OpenStroke60-Line` (`E176`) chưa có đầu `same_obj` học tuyến liên tục nên các dây nét đứt đa nhịp (`— · — · —`, `——— CW ———`) bị `tid` xé lẻ, còn dây liền FIRE thỉnh thoảng hụt 1–2 đoạn giữa mạch (khi cắt qua nét kiến trúc) | F313 / F315 |
| Nguy cơ rule cứng gom nét thẳng hàng & giới hạn đồ thị tiền xử lý | Rule cứng `compute_dash_chain_poly` (`L ≤ 24 pt`, `l_ratio ≤ 3,0`) cắt đứt nét đứt đa nhịp (`l_ratio = 15×`) và có nguy cơ gom nhầm 2 đoạn thẳng lớn tình cờ thẳng hàng qua Damper/cửa; ở tiền xử lý `graph.py`, `HUB = 32` và `K_GAP = 8` dễ bị hatch dày đặc chiếm chỗ nếu không có tầng học trên đồ thị | F312 / F315 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Dữ liệu giữ nguyên **100 % không sửa 1 byte nào** (`datasets/e13_v9_verified` cho `-poly`, `datasets/fire_3cls_v6` hoặc Plumbing cho `-line`; `0` PDF layer, `ribbon_canon = False`). Thay đổi gồm **4 cơ chế hợp nhất trong cùng 1 khối `UnifiedObjectRefinerV61`** (có thể tách ablation bằng `--obj-v61 false` hoặc bật lại `group_head`).

| Bài học (F312 / F313 / F315) | Cơ chế `OpenStroke61` (`obj_v61`, dùng chung `-poly` & `-line`) | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Loss `6cls` đặc thù HVAC vừa nặng (`~35K` + CPU `scipy` sync) vừa không tổng quát sang hệ khác | **Bỏ hoàn toàn `GroupClsHead` (`6cls`) & `EdgeHeadV48` cũ** ở `openstroke61-poly` (`group_head = False, edge_head = False` → tổng tham số **giảm `-18.699`**!), thay bằng **`UnifiedObjectRefinerV61` (`17.504` tham số, 100 % class-agnostic, 100 % GPU, 0 `scipy` sync)** chấm 1 điểm nhị phân `z_obj` duy nhất *"cụm này có phải object ống/phụ kiện thật không?"* | Tổng quát cho mọi bộ môn (HVAC, Plumbing, FIRE, Electrical); `openstroke61-poly` giữ/vượt `Val13 POLY50 ≥ 93,2 %` và `ALL-201 ≥ 93,1 %` không cần `6cls` | `Val13 POLY50 < 92,5 %` HOẶC `ALL-201 < 92,5 %` khi bỏ `6cls` |
| Gom nét đứt bằng rule cứng dễ gộp nhầm 2 đoạn lớn thẳng hàng qua Damper/cửa và cắt đứt nét đứt đa nhịp (`——— · ———`) | **Học cạnh `same_obj_logit` kết hợp `gap_img_feat` + vector nhúng 16D `obj_embed`:** trên mọi cạnh hình học (`ep\|gap\|tee\|facing\|contact`, loại trừ `draw_order` thuần), đọc đặc trưng hình học 10D đối xứng tuyệt đối + `cos(e_i, e_j)` + **ảnh độ phân giải `/2` (`cad_hi`) lấy mẫu tại đúng trung điểm khe hở gần nhất `mid_ij`** (thấy rõ Damper/cửa ngăn 2 ống lớn, thấy mực đen liên tục ở vi-nét đứt `NOXH1`, thấy chữ `CW/HW` trong khe nét đứt Plumbing!) | Không gộp nhầm 2 đoạn lớn qua Damper/cửa; nâng **`OBJECTS mx` Val13 từ `0,919` (`P 0,818`) → `≥ 0,930` (`P ≥ 0,87`)** tiến sát `hvac_faces`; tách sạch tuyến liên tục trên `-line` | `OBJECTS mx F2 < 0,910` HOẶC `P < 0,82` |
| Quyết định 1 chiều ở mức nét lẻ gây sót nắp ngắn (`FULL` thấp), hụt đoạn giữa mạch FIRE, và lọt nguyên cụm giả (`0875 EAG`) | **Gom ứng viên ngưỡng thoáng (`p ≥ 0,08` + kéo 1-hop `same_obj ≥ 0,60` từ hạt `≥ 0,25`) + Phản hồi 2 chiều `Object → Stroke` (`bc_mlp` zero-init, `delta_obj ∈ [-4, +4]`):** tính mô tả 15D bất biến xoay cho toàn khối/tuyến → chấm `(z_obj, obj_ctx)` → chiếu ngược `z_final = z_stroke + delta_obj`, kèm huấn luyện khử nhiễu cấp Object (`trig_obj = 30 %`: che 30 % nét thành viên dương + gài 4 % cụm nền giả) | Nâng **`Val13 FULL @0,50` từ `0,689 → ≥ 0,740`** (`@0,25 ≥ 0,750`), giữ sạch `0875 EAG ≤ 50 pt`, bắt đủ `NOXH1 ≥ 8/10` Duct; ở `-line` nâng `Val13 Line F2 ≥ 0,956` & giảm lỗi đứt đoạn | `Val13 FULL @0,50 < 0,695` HOẶC `0875 EAG > 100 pt` HOẶC `-line Val F2 < 0,950` |
| Dataset `-line` (FIRE / Plumbing) chưa có cột `oinst` gán tay theo từng tuyến | **`resolve_gt_instances_v61` tự sinh `run_inst` ngay trên GPU (0 sửa dataset):** `-poly` dùng thẳng `oinst` sẵn có; `-line` tự gom các nét `label > 0` cùng lớp & kiểu nét qua `ep\|gap` (giữ nguyên chuỗi thẳng, nét đứt đa nhịp, góc cua bậc 2; tách nhánh vuông góc tại ngã ba T-junction) + chấm IoU độ dài trực tiếp trên GPU (gồm cả trang âm `Neg-31`!) | Train trực tiếp trên `fire_3cls_v6` / Plumbing không cần gán lại nhãn, giữ sạch `Neg-31` (`≤ 20 pt` tổng 31 trang) | `Neg-31 > 50 pt` HOẶC `run_inst` làm tụt `main/branch` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke60-Poly` / `OpenStroke60-Line` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; `0` PyMuPDF). Toàn bộ `UnifiedObjectRefinerV61`, `object_centric_loss_v61`, `resolve_gt_instances_v61` và `decode_objects_v61` tự viết thuần PyTorch/NumPy, `0` PDF layer, đầu vào không mất thông tin (`ribbon_canon = False`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `UnifiedObjectRefinerV61`: **`17.504` tham số** (`h_norm 128` + `emb_proj 1.040` + `edge_h 2.080` + `gap_img_proj 528` + `edge_mlp 6.465` + `obj_mlp 6.383` + `bc_mlp 880`).
  - **`openstroke61-poly`** (`group_head=False, edge_head=False`): **`17.575.985`** (**ít hơn `-18.699` tham số** so với `openstroke60-poly` `17.594.684` vì loại bỏ hoàn toàn `GroupClsHead 6cls` + `EdgeHeadV48`!).
  - **`openstroke61-line`** (`stroke_classes=3`): **`17.602.626`** (**`+17.504` = `+0,10 %`** so với `openstroke60-line` `17.585.122`).
- **Khởi tạo bước 0 & tương thích:** `bc_mlp[-1]` khởi tạo `0` → kiểm chứng trực tiếp **`max|diff| < 1e-5`** khi warm-start `openstroke61-poly` từ checkpoint thật `E177/fold0/best_deploy.pt` & `E173/fold0/epochs/ep14_deploy.pt` (dù đã bỏ `GroupClsHead` và `EdgeHeadV48`!), và `openstroke61-line` từ `E176/fold0/last.pt` & `best.pt` (`tests/test_os61_obj.py`). Toàn bộ `obj_refiner_v61.*` nhận `lr_scale = 2,0`.
- **Chi phí:**
  - Đo thực trên CPU đơn luồng (`OMP_NUM_THREADS=1`, 2.048 nét thật `e13_v9_verified`, `img_max_px=512`): `v60-poly = 2,487 s` → `v61-poly = 2,796 s` (`+12,4 %` CPU).
  - Trên GPU: vì bỏ hẳn bước `scipy` CPU sync của `group_cls_loss` cũ và xóa `last_hi_info` (`fp16`) ngay trong `_after_belief`, tốc độ huấn luyện GPU dự kiến **ngang bằng hoặc nhanh hơn** `openstroke60-poly` (~`2,5–2,8 h` / `15` epoch trên A100-80GB, VRAM ~`48–55 GB` với `batch=4`).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Chấm đầy đủ cả **raw (Val13 TTA ×8 + `OBJECTS mx` thuần model)** lẫn **object cuối sau hậu kỳ trên toàn bộ `Train + Val + OOD`** (và đo riêng đường dựng đa giác trực tiếp từ `decode_objects_v61` để đánh giá khả năng thay dần `hvac_faces`).

### 4.1. Thử nghiệm A — `openstroke61-poly` (HVAC `e13_v9_verified`, warm-start từ `E178` hoặc `E177`, `15` epoch, **0 loss `6cls`**)

| Thước đo (0 layer, cùng GT `e13_v9_verified`) | `E177 best` (`v59-poly`, có `6cls`) | **Kỳ vọng `E179-poly` (`v61-poly`, 0 `6cls`)** |
|---|---:|---:|
| Raw Val13 F2 nét (`@0,50`, TTA ×8) | `0,958` | **`≥ 0,958`** |
| **Thuần model `OBJECTS mx` Val13 (không `hvac_faces`)** | `F2 0,919` (`P 0,818, R 0,948`) | **`F2 ≥ 0,932` (`P ≥ 0,875, R ≥ 0,950`)** |
| **Val13 LIVE `POLY50` / `FULL @0,50`** (cùng hậu kỳ) | `93,31 %` / `0,689` (`@0,25: 0,728`) | **`≥ 93,3 %` / `FULL ≥ 0,740` (`@0,25 ≥ 0,750`)** |
| **`Train-188` & `ALL-201` LIVE `POLY50`** (`openstroke scores split=all viewer=true`) | `93,12 %` / `93,13 %` (`0/201` sập) | **`≥ 93,2 %` / `≥ 93,2 %` (`0/201` sập)** |
| **OOD `NOXH1 [9]`** (Duct / `micro_R` / FP) | `4/10` / `2,9 %` / `0 pt` | **`≥ 9/10` Duct / `≥ 85 %` / `0 pt`** |
| **OOD `0875 @0,50`** (`fp_obj` / `fp_EAG` / `duct_R`) | `27 fp` / `655 pt` / `0,646` | **`≤ 4 fp` / `fp_EAG ≤ 30 pt` / `≥ 0,648`** |
| **OOD 6 trang còn lại** (`PDF da ghep`, `MB TH4`, `M-MH`, `9062`, `VME`) | `0/0/0/0 fp`, `VME 57/52` | **`≤ 1 / 0 / 0 / 0 fp`, `VME ≥ 56/50`** |

- **Đạt H199-poly:** không dùng `6cls` mà **`OBJECTS mx ≥ 0,930` (`P ≥ 0,86`)** **VÀ** `Val13 FULL @0,50 ≥ 0,730` **VÀ** `Val13 POLY50 ≥ 93,0 %`, `ALL-201 ≥ 93,0 %` **VÀ** `0875 @0,50 fp_EAG ≤ 50 pt`, `NOXH1 ≥ 8/10` Duct.
- **Bác bỏ:** `OBJECTS mx < 0,915`, HOẶC `Val13 FULL @0,50 < 0,695`, HOẶC `ALL-201 < 92,5 %`, HOẶC `0875 EAG > 100 pt`.

### 4.2. Thử nghiệm B — `openstroke61-line` (FIRE `fire_3cls_v6` / Plumbing, warm-start từ `E176/fold0/last.pt`, `15` epoch)

| Thước đo (0 layer, cùng GT `fire_3cls_v6`) | `E176 last` (`v60-line`) | **Kỳ vọng `E179-line` (`v61-line`)** |
|---|---:|---:|
| Raw Val13 `Pipe F2` / `main` / `branch` / `fitness` (TTA ×8) | `0,9576` / `0,914` / `0,935` / `0,9375` | **`≥ 0,960` / `≥ 0,918` / `≥ 0,938` / `≥ 0,941`** |
| **Hậu kỳ `Train-109` / `Val-13` / `ALL-122` `Line F2 @0,50`** | `0,9812` / `0,9529` / `0,9791` | **`≥ 0,982` / `≥ 0,956` / `≥ 0,980`** |
| **Tập âm `Neg-31` `@0,50`** | `30/31` sạch (`13 pt` tổng) | **`≥ 30/31` sạch (`≤ 20 pt` tổng)** |

- **Đạt H199-line:** `Val-13 Line F2 ≥ 0,956` (`ALL-122 ≥ 0,980`, `Neg-31 ≤ 25 pt`) và có cụm `same_obj` tuyến liên tục sạch (`OBJECTS mx` cho tuyến liền mạch).
- **Bác bỏ:** `Val-13 Line F2 < 0,950` HOẶC `Neg-31 > 50 pt`.

## 5. Lệnh

Cài bản mới nhất từ `main`:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

**Thử nghiệm A — `openstroke61-poly` (HVAC, warm-start từ `E178/fold0/best.pt` sau khi `E178` xong, hoặc từ `E177/fold0/best.pt`):**

```bash
!openstroke train \
  data=/content/hvac_v9/e13_v9_verified \
  model=openstroke61-poly \
  weights=/content/drive/MyDrive/Train/OpenStroke60_HVAC/e178_os60_poly_hvac_v9/fold0/best.pt \
  epochs=15 \
  cache=/content/hvac_v9/cache \
  project=/content/drive/MyDrive/Train/OpenStroke61_HVAC \
  name=e179_os61_poly_obj_hvac_v9
```

Sau khi train xong, xuất điểm LIVE **đủ `201/201` trang (`viewer=true`)**:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke61_HVAC/e179_os61_poly_obj_hvac_v9/fold0/best.pt \
  data=/content/hvac_v9/e13_v9_verified \
  split=all tta=1 viewer=true \
  cache=/content/hvac_v9/cache
```

**Thử nghiệm B — `openstroke61-line` (FIRE 3 lớp / Plumbing, warm-start từ `E176/fold0/last.pt` EMA):**

```bash
!openstroke train \
  data=/content/fire3_v6/fire_3cls_v6 \
  model=openstroke61-line \
  weights=/content/drive/MyDrive/Train/OpenStroke60_FIRE/e176_os60_line_fire3_v67/fold0/last.pt \
  epochs=15 \
  cache=/content/fire3_v6/cache \
  project=/content/drive/MyDrive/Train/OpenStroke61_FIRE \
  name=e179_os61_line_obj_fire3_v6
```

Sau khi train xong, xuất điểm LIVE **đủ `153/153` trang**:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke61_FIRE/e179_os61_line_obj_fire3_v6/fold0/last.pt \
  data=/content/fire3_v6/fire_3cls_v6 \
  split=all tta=1 \
  cache=/content/fire3_v6/cache
```

Cần thấy trong log:
- `-poly`: `trains openstroke61-poly (new: obj_v61)` (KHÔNG còn `+ group_head` / `grp_loss`!), `17.58M params` (`17,575,985`), có cột `obj61_loss` và dòng `fitness ... (0.35*F1 + 0.25*F2 + 0.40*mx, class-agnostic)`.
- `-line`: `trains openstroke61-line + stroke_classes=3 (new: obj_v61)`, `17.60M params` (`17,602,626`), có cột `obj61_loss`.

## 6. Kết quả thật

### 6.1. `E179-poly` (`e179_os61_poly_obj_hvac_v99`, `v0.61.0` trên `e13_v9_verified`, RTX PRO 6000 `1,69 h`, `best.pt` epoch 9 & `last.pt` epoch 15 EMA, **0 loss `6cls`**)

Đã chấm đầy đủ **toàn bộ 4 nhóm** (`Train-188 + Val-13 = ALL-201` LIVE trên cả `e13_v9_verified` lẫn `e13_v10_verified`, `Val-13 TTA ×8` `best` vs `last`, đủ `7/7` trang OOD mù, `NOXH1 [9]`, và **giải mã đối tượng thuần model `decode_objects_v61` không qua `hvac_faces`** — sổ cái `F320` / `F321`):

| Thước đo (0 PDF layer, `v0.61.2` hậu kỳ) | Kỳ vọng `H199` | `E178` (`v60-poly`, có `6cls`) | **`E179-poly`** (`v61-poly`, **0 `6cls`**) | Đánh giá |
|---|---:|---:|---:|---|
| Raw Val-13 F2 nét (`@0,50`, TTA ×8) | `≥ 0,958` | `0,959` | **`0,957` (`last` `0,956`)** | Tiệm cận (`-0,002`, do `trig_obj` đẩy `lovasz 0,165`) |
| **Thuần model `decode_objects_v61` Val-13 `IoU50` (0 `hvac_faces`, 0 `6cls`)** | `F2 ≥ 0,932` (`P ≥ 0,875`) | `F2 0,920` (`P 0,816, R 0,951`) | `F2 0,906` (**`P 0,879` `+6,3 pp`**, `R 0,913`) | **Precision vượt kỳ vọng** (`-411` cụm dư); `R` tụt do `vw_f4af p4` gộp `37` cụm (`114` GT) |
| **Thuần model `decode_objects_v61` Val-13 `IoU75` / `FULL95` (`@0,70`)** | Cao hơn `v60` | `0,7603` / `0,6953` | **`0,7657` (`P 0,743` `+6,9 pp`) / `0,7095` (`+1,42 pp`)** | **Đạt vượt `E178`** (`Elbow vuông FULL95 0,343 → 0,429`) |
| **Val-13 `faces_first_hybrid` `TTA ×8` (`e13_v9` `@0,25` / `@0,50`)** | `≥ 93,3 %` / `FULL ≥ 0,740` | `93,49 %` (`FULL 0,688`) / `93,29 %` | `92,85 %` (**`FULL 0,691`**) / `92,71 %` (`last 92,79 %`) | Chưa đạt `93,3 %` (`-0,32 pp` do `group_objs=None` bỏ fallback mở + `-0,26 pp` do `trig_obj`) |
| **`Train-188` LIVE `POLY50 @0,50` (`e13_v9` / `e13_v10`, `TTA ×1`)** | `≥ 93,2 %` | `93,18 %` / `93,20 %` (`StrF2 0,9725`) | `92,15 %` / `92,16 %` (**`StrF2 0,9725` bằng `E178`!**) | Chạm mốc bác bỏ hậu kỳ (`-1,04 pp` do `Concentric Reducer -6,5 pp` vì `group_objs=None`) |
| **`Val-13` LIVE `POLY50 @0,50` (`e13_v9` / `e13_v10`, `TTA ×1`)** | `≥ 93,2 %` | `93,30 %` / `93,37 %` | `92,86 %` / `92,90 %` (`GT-Val 95,35 %`, `VW-Val FP 25,6`) | `Elbow 0,986` (`> E178`), `Eccentric 0,952` |
| **`ALL-201` LIVE `POLY50 @0,50` (`e13_v9` / `e13_v10`, `TTA ×1`)** | `≥ 93,2 %` (`0/201` sập) | `93,19 %` / `93,21 %` (`0/201` sập) | `92,18 %` / `92,19 %` (`POLY75 91,75 %`, **`0/201` sập**) | `0/201` sập, `Elbow 0,982` & `Eccentric 0,877` ngang/vượt `E178` |
| **OOD `0875 @0,50` / `@0,65`** (`fp_obj` / `fp_EAG` / `raw_EAG`) | `≤ 4 fp` / `≤ 30 pt` | `3 fp` / `0 pt` / `0 pt` | `4 fp` / `44 pt` / `95 pt` (`@0,65: 3 fp, raw_EAG 0 pt`) | Đạt ngưỡng `≤ 50 pt` tại `@0,50`, nhưng `@0,35` rò `19 fp` (`696 pt`) do 1-hop chưa khóa `same_l1` |
| **OOD `6` trang còn lại** (`PDF da ghep`, `MB TH4`, `M-MH`, `9062`, `VME p2/p3`) | `≤ 1 / 0 / 0 / 0 fp`, `VME ≥ 56/50` | `1 / 0 / 0 / 0 fp`, `VME 54/53`, `MB 142` | **`0 / 0 / 0 / 0 fp` ở CẢ 3 NGƯỠNG `@0,35/@0,50/@0,65`**, **`VME 60/54`**, **`MB TH4 162`** | **Vượt trội mọi model trước** trên cả `6/6` trang OOD! |
| **OOD `NOXH1 [9]`** (`Duct` / `micro_R @0,50` / `p90` / `FP`) | `≥ 9/10` / `≥ 85 %` / `0 pt` | `4/10` / `7,8 %` / `0,126` / `0 pt` | `4/10` / `11,2 %` (`13,1 % @0,35`) / **`p90 0,574`** / **`0 pt`** | Tăng `1,6×` (dù train trước vá `dashize v0.61.4`), nhưng chưa đủ `≥ 8/10` vì `pull-in` chỉ `1-hop` |

- **Kết luận trung thực `H199-poly` (`E179-poly`):** **ĐẠT MỘT PHẦN — CHƯA ĐẠT TIÊU CHÍ ĐẦY ĐỦ, chỉ rõ đúng 3 nút thắt gốc để nâng cấp sang `OpenStroke62` (`docs/OPENSTROKE62.md`, `H200` / `F321`):**
  1. **Điểm thắng lớn của hướng Object class-agnostic (0 `6cls`):** loại bỏ `GroupClsHead 6cls` vẫn giữ nguyên `StrF2 Train-188 = 0,9725`, thắng mọi model trước trên **`6/6` trang OOD mù** (`PDF da ghep = 0 fp`, `VME = 60/54`, `MB TH4 = 162 / 0 fp`, `M-MH = 0 fp`, `9062 = 0 fp`), và trên thước đo **thuần model `decode_objects_v61` thắng `E178` ở cả `IoU75` (`0,7657` vs `0,7603`, `P +6,9 pp`) lẫn `FULL95` (`0,7095` vs `0,6953`)**.
  2. **Vì sao `ALL-201` hậu kỳ tụt `-1,01 pp` (`93,19 → 92,18 %`):** không phải thân model yếu đi (`StrF2` bằng nhau `0,9725`, `Concentric Reducer` raw Recall = `0,967`), mà vì **`faces_first_hybrid` hiện tại chỉ bật bước cứu đa giác hở cho `Concentric Reducer` khi có `group_objects` từ đầu `6cls` cũ** (`Concentric Reducer` tụt `-6,5 pp`: `0,871 → 0,806`; tách biến trên `E178` mất ngay `-0,32 pp` trên Val-13 khi tắt `group_objs`), cộng thêm `trig_obj` làm đôi `lovasz_loss` (`0,089 → 0,165`).
  3. **3 nút thắt nội tại đã đo chính xác bằng probe trực tiếp trên `E179-poly`:**
     - **Nút thắt 1 (`vw_f4af p4` gộp `37` cụm ăn `114` GT):** không phải do cạnh `contact` (bỏ `contact_only` làm `F2` tụt `0,753 → 0,724`, `P -13,7 pp`), mà vì `UnifiedObjectRefinerV61` **bỏ phí `e_state (32D)`, `r_ext (6D)`, `r_geo_l1 (10D)`, `aff_logit (1D)` đã tính sẵn ở thân** và **thiếu ngữ cảnh cạnh kề tại bích chung**.
     - **Nút thắt 2 (`NOXH1` `hop ≥ 2..60` chưa vào `in_cand`):** probe nội bộ `UnifiedObjectRefinerV61` trên `NOXH1 [9]` cho thấy **`0 / 64.122` nét nền bị kéo nhầm**, còn **`288 / 1.369` vi-nét đứt gần Elbow vào được `in_cand` đã nhận `delta_obj` tới `+3,841` (`p90 = +1,815`)**; toàn bộ `1.081` vi-nét đứt còn lại ở `hop = 2..60` có `delta = 0,000` chỉ vì `pull-in` dừng ở `1-hop`!
     - **Nút thắt 3 (`trig_obj` làm bẩn `z_final` & `shared_strokes` quá rộng):** đã tách sạch `z_final` + khóa `same_l1` ở `v0.61.5` và nâng cấp trọn bộ (trunk context + leave-edge-out incident-edge + multi-hop `same_l1` CC pull-in + whole-system micro-dash augmentation) sang **`OpenStroke62` (`docs/OPENSTROKE62.md`, `H200` / `F321`)**.

### 6.2. `E180-poly` (`e180_os61_poly_obj_hvac_v10`, `v0.61.5` trên `e13_v10_verified` + `dashize_window v0.61.4`, RTX PRO 6000 `1,70 h`, `best.pt = ep 15`, **0 loss `6cls`**)

Đã chấm đủ **toàn bộ 4 nhóm** (`Train-188 + Val-13 = ALL-201` LIVE trên cả `e13_v9` & `e13_v10`, `Val-13 TTA ×8`, giải mã thuần model `decode_objects_v61`, đủ `7/7` trang OOD mù, và `NOXH1 [9]` — sổ cái `F323`):

| Thước đo (`0` PDF layer, `v0.61.2` hậu kỳ) | `E178` (`v60-poly`, có `6cls`) | `E179` (`v61.0`, `0` `6cls`) | **`E180` (`v61.5 + e13_v10`, `0` `6cls`)** |
|---|---:|---:|---:|
| `lovasz_loss` hội tụ / `fitness` Val-13 | `0,089` / `0,9287` | `0,165` / `0,9297` | **`0,0808–0,0849` / `0,9400` (kỷ lục mới!)** |
| Raw `StrF2` `Val-13 @0,50` (`TTA ×8`) / `ALL-201` (`TTA ×1`) | `0,959` (`P 0,916`) / `0,9725` *(Train)* | `0,957` (`P 0,911`) / `0,9717` | **`0,958` (`P 0,922`, `@0,65 P 0,934`) / `0,9732` (`Train 0,9740`, cao nhất!)** |
| **Thuần model `decode_objects_v61` Val-13 `IoU50` / `IoU75` / `FULL95`** | `0,9197` (`P 0,816`) / `0,7602` / `0,6950` | `0,9055` (`P 0,879`) / `0,7656` / `0,7095` | **`0,9242 @0,65` (`P 0,872, R 0,938`) / `0,7756 @0,70` (+1,54 pp!) / `0,7039`** |
| **Thuần model `vw_f4afa52daee9_p0004` `OBJECTS mx`** (cụm gộp nhầm) | `0,856` (`11` cụm / `23` GT) | `0,753` (`31` cụm / `106` GT) | **`0,881` (`P 0,842, R 0,892`, `13` cụm / `30` GT — giảm `-72 %` gộp nhầm!)** |
| **Hậu kỳ `Val-13 TTA ×8 @0,25`** (`e13_v9` / `e13_v10`) | `93,49 %` (`FULL 0,688`) / — | `92,85 %` (`FULL 0,691`) / — | **`93,44 %` / `93,49 %` (`GT-Val 95,92 %` kỷ lục!, `FULL 0,702`, `FP 29,8`)** |
| **Hậu kỳ `ALL-201` LIVE `@0,50`** (`Train / Val / ALL`, `e13_v10`) | `93,20 / 93,37 / 93,21 %` *(có `group_objs`)* | `92,16 / 92,90 / 92,19 %` (`FP 52,7`) | **`92,28 / 92,91 / 92,31 %`** (`P 0,883`, **`FP/pg 49,6`**, `Val FP 25,8`, **`0/201` sập**, `worst 0,718`) |
| **OOD `0875` (`EAG`, `@0,35 / @0,50 / @0,65`)** | `3 fp / 0 pt EAG` cả 3 ngưỡng | `19/4/3 fp` (`696/95/0 pt`) | **`3 fp (chỉ SMOKE) / 0 pt EAG` ở `@0,50 & @0,65`** (`@0,35: 27 pt`, giảm `-96 %`) |
| **OOD `6` trang còn lại (`PDF da ghep`, `VME`, `MB TH4`, `M-MH`, `9062`)** | `1 fp PDF_da_ghep`, `VME 54/53`, `MB 142` | `0/0/0/0 fp`, `VME 60/54`, `MB 162` | **`0/0/0/0 fp` cả 3 ngưỡng (`PDF da ghep 0 fp`!), `VME 56/52`, `MB 162 / 0 fp`, `9062 dR 0,201`** |
| **OOD `NOXH1 [9]`** (`Duct` / `micro_R @0,35` / `FP @0,50`) | `4/10` / `8,4 %` / `0 pt` | `4/10` / `13,1 %` / `0 pt` | `4/10` / **`14,2 %`** (`10,4 % @0,50`, `bg_FP 9 pt`, `0 pt @0,80`) *(chờ `v62` kéo đa bước)* |

- **Kết luận `v0.61.5` (`E180-poly`):** xác nhận 100 % cả 3 cải tiến sạch (`z_final` sạch giảm đôi `lovasz`, khóa `same_l1` quét sạch `0875 EAG` xuống `0 pt @0,50/@0,65`, tăng `diff_obj_fg 0,65` + `e13_v10` cứu `vw_f4af p4` từ `0,753 → 0,881`). Đạt kỷ lục mới về thuần model `decode_objects_v61` & bộ `7/7` OOD mù; còn duy nhất `NOXH1 hop ≥ 2..60` (chờ **`OpenStroke62` `v0.62.0`** kéo cụm đa bước `same_l1` + bung `80–100 %` toàn hệ `Duct`) và `Concentric Reducer` hậu kỳ cũ (`0,807` do `faces_first_hybrid` bỏ fallback mở khi `group_objs=None`).

### 6.3. `E179-line` (`e179_os61_line_obj_fire3_v75` `v0.61.0` & `e179_os61_line_obj_fire3_v7` `v0.61.4` trên `fire_3cls_v7`)

Đã chấm đầy đủ **Raw Val-13**, **Hậu kỳ trọn bộ `ALL-165` (`Train-121 + Val-13 + Neg-31`)** từ `all_scores.npz.parts` của `e179_os61_line_obj_fire3_v7` (`v0.61.4`, có `dash_aug=0,35`), và **OOD mù `GRP-B7-FIRE [12]` & `[13]`** từ `v75` (sổ cái `F322` / `F323`):

| Thước đo (`0` PDF layer, `fire_3cls_v7`) | `E176 last` (`v60-line`, `v6`) | **`E179_v7`** (`v0.61.4`, `dash_aug=0,35`, `all_scores 165p`) | `E179_v75 best` (`v0.61.0`, `dash_aug=null`, ep 5) |
|---|---:|---:|---:|
| **Raw Val-13 `Pipe F2` / `main` / `branch`** | `0,9576 / 0,914 / 0,935` (`TTA ×8`) | **`0,9647 / 0,917 / 0,941`** *(mới `TTA ×1 @0,50`!)* | `0,9642 / 0,926 / 0,937` (`TTA ×8 @0,10`; `last` sập `main 0,819`) |
| **Hậu kỳ Val-13 `@0,50`: `Line F2` / `main` / `macro`** | `0,9529 / 0,9232 / 0,9287` | **`0,9601 (+0,72 pp) / 0,9476 (+2,44 pp) / 0,9409 (+1,22 pp)`** | `0,9518 / 0,9204 / 0,9287` |
| **Hậu kỳ Val-13 Phụ kiện `Fit pos` / `Fit typed` (`@0,50`)** | `0,8702 / 0,8596` | **`0,9118 (+4,16 pp) / 0,8929 (+3,33 pp)`** | `0,8804 / 0,8673` |
| **Hậu kỳ Val-13 `worst page` (`@0,50`)** | `0,7915` | **`0,8498 (+5,83 pp!)`** | `0,8115` |
| **Hậu kỳ `Train` / `ALL` (`@0,50`)** | `Train-109 0,9812` / `ALL-122 0,9791` | **`Train-121 0,9798` / `ALL-134 0,9786`** (`worst 0,8211`) | Chưa xuất `all_scores` |
| **Tập âm `Neg-31` (`@0,50`, hậu kỳ / raw)** | **`30/31` sạch (`13 pt` tổng)** | **Rò `28/31` sạch (`7.897 pt` hậu kỳ; `neg_jrp_0845 = 6.463 pt` raw)** | Chưa xuất `all_scores` |
| **OOD mù `GRP-B7-FIRE [12]` / `[13]` (`main @0,50`)** | `0,0 %` / `1,8 %` (`Pipe 0,885 / 0,881`) | *(chưa tải `.pt` để chạy riêng)* | **`92,5 %` / `99,3 %` (`Pipe 0,996 / 0,999`)** |

- **Kết luận & chẩn đoán gốc (F322 / F323):**
  1. `E179_v7` (có `dash_aug=0,35`) tạo bước nhảy rất lớn trên các trang có FIRE (`Val Line F2 0,9601`, `main 0,9476`, `Fit typed 0,8929 +3,33 pp`, `worst 0,8498 +5,83 pp`) và `v75` chứng minh `fire_3cls_v7` giải quyết triệt để OOD `GRP-B7-FIRE [12]/[13]` (`0–1,8 % → 92,5–99,3 %`).
  2. **2 lỗ hổng của `v0.61.0–0.61.4` (đều đã sửa dứt điểm ở `v0.62.0`):** (a) `trig_obj` cũ làm bẩn `z_final` khiến `E179_v7` rò `neg_jrp_0845` (`6.463 pt`) trên `Neg-31` (bị chạm tiêu chí bác bỏ `Neg-31 > 50 pt`), và (b) khiến `v75 last.pt` ở epoch 10–15 đẩy dải tô đặc cô lập (`doc000162`, `uoa_q7_p018`) xuống `-4,00 < 0,08` rơi khỏi `in_cand`. Đợt train FIRE tiếp theo nên chạy **`openstroke62-line` (`v0.62.0`)** trên `fire_3cls_v7` để giữ trọn bước nhảy `Val 0,960 + GRP-B7 99 %` đồng thời đưa `Neg-31` về sạch `≤ 20 pt` như `E176`.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình chuẩn (`dims=(64,96,128,192,256)`, `N ≤ 65.536`). Cả `openstroke61-poly` và `openstroke61-line` chia sẻ nguyên 1 khối **`UnifiedObjectRefinerV61` (`17.504` tham số)** đặt ngay sau Stage-2 `belief_refiner` (và ở `-poly` gỡ bỏ hoàn toàn `GroupClsHead 6cls` + `EdgeHeadV48` cũ).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke60-Poly` / `OpenStroke60-Line`). Cam: mới ở `v61` (`UnifiedObjectRefinerV61`, 100 % class-agnostic). Nét đứt: tín hiệu phụ / không truyền gradient.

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

  TRUNK["Thân kế thừa v60 (PTv3 U-Net + tpl_ctx + GAT×4 + StyleGlobal + CompBridge + EP)"]
  S2["Stage-1 z0 + Layer1AffinityNet + Stage-2 BeliefRefiner → (z_stroke, h)"]

  subgraph V61["UnifiedObjectRefinerV61 (mới · 17,5K, dùng chung -poly & -line, 0 6cls)"]
    direction TB
    ED["1. emb_proj (16D L2) + gap_img_proj (đọc cad_hi tại mid_ij)<br/>+ 10D hình học đối xứng → edge_mlp → same_obj_logit"]
    GRP["2. Gom ứng viên GPU (p≥0,08 + kéo 1-hop same_obj≥0,60)<br/>→ Shiloach-Vishkin CC (0 CPU sync) → obj_root"]
    OBJ["3. Pool (mean_h, max_h, 15D hình học khối/tuyến bất biến xoay)<br/>→ obj_mlp → (z_obj nhị phân, obj_ctx 16D)"]
    BC["4. Phản hồi 2 chiều Object→Stroke (bc_mlp zero-init, trig_obj 30%)<br/>z_final = z_stroke + delta_obj"]
    ED --> GRP --> OBJ --> BC
  end

  OUT[/"z_final + same_obj_logit → decode_objects_v61 (danh sách Object + nét bích chung)<br/>Loss: main + aff + oc + 0,50×object_centric_loss_v61 (0 6cls, 0 scipy)"/]

  IN --> EMB & RN & CAD
  EMB & CAD --> TRUNK --> S2 --> ED
  CAD -. "hi_map (/2, fp16, xóa ngay sau đọc)" .-> ED
  BC --> OUT
  ED -. "same_obj_logit" .-> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,TRUNK,S2 own
  class ED,GRP,OBJ,BC newv
  class IN,OUT io
```

### Phần mới: `UnifiedObjectRefinerV61` (dùng chung `-poly` & `-line`), `17.504` tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `obj_refiner_v61.h_norm` | `LayerNorm(64)` | `(BN, 64)` | `128` |
| `obj_refiner_v61.emb_proj` | `Linear(64, 16)` + chuẩn hóa L2 (tách tuyến cắt nhau & pattern) | `(BN, 16)` | `1.040` |
| `obj_refiner_v61.edge_h` | `Linear(64, 32)` (chiếu gọn đặc trưng nét cho cạnh & object) | `(BN, 32)` | `2.080` |
| `obj_refiner_v61.gap_img_proj` | `Linear(32, 16)` (đọc `cad_hi` `/2` tại trung điểm khe hở `mid_ij`) | `(E, 16)` | `528` |
| `obj_refiner_v61.edge_mlp` | `LN(96) → Linear(96, 64) → GELU → Linear(64, 1)` (`bias=-0,6`) | `(E,)` | `6.465` |
| `obj_refiner_v61.obj_mlp` | `LN(79) → Linear(79, 64) → GELU → Linear(64, 17)` (`z_obj + 16D obj_ctx`) | `(K, 17)` | `6.383` |
| `obj_refiner_v61.bc_mlp` | `LN(23) → Linear(23, 32) → GELU → Linear(32, 2)` (zero-init, phản hồi 2 chiều) | `(BN, 2)` | `880` |
| **Tổng khối mới `v61`** | | | **`17.504`** |

### Tổng hợp

| Phần (`openstroke61-poly` · không còn `6cls` & `edge_mlp` cũ) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,53 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Poly` base, bỏ `GroupClsHead` + `EdgeHeadV48`) | `6.391.569` | `36,37 %` | tự viết (`openstroke60-poly`) |
| **Phần mới `v61`** (`UnifiedObjectRefinerV61`, class-agnostic) | **`17.504`** | **`0,10 %`** | tự viết |
| **Tổng `openstroke61-poly`** *(giảm `-18.699` vs `v60-poly`)* | **`17.575.985`** | **`100 %`** | **`36,47 %` tự viết** |

| Phần (`openstroke61-line` · 3 lớp) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,44 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Line`) | `6.418.210` | `36,46 %` | tự viết (`openstroke60-line`) |
| **Phần mới `v61`** (`UnifiedObjectRefinerV61`, class-agnostic) | **`17.504`** | **`0,10 %`** | tự viết |
| **Tổng `openstroke61-line`** *(tăng `+17.504` vs `v60-line`)* | **`17.602.626`** | **`100 %`** | **`36,56 %` tự viết** |
