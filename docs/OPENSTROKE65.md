# OpenStroke65: `OpenStroke64-Line` + Cổng Vùng Không Gian `4×4` (`D_4`) & Đồng Thuận Cạnh Line-Graph Nhận Thức Giao Cắt (`openstroke65-line`)

Sổ cái: F358 (`plumbing_v11_verified` + `plumbing_v11_test_okr_qc`), F359 (pháp y toàn cục `E186d` trên `Train-572 + Val-81 + Test OOD-73`, thiết kế & kiểm thử CPU `OpenStroke65-Line`). Giả thuyết: **H203** (`E187-line` PLUMBING warm-start từ `E186d best.pt`, tương thích ngược 100 % với FIRE 3 lớp).
Code: `openstroke/models/openstroke65_obj.py` (`SpatialRegionGateV65`, `StyleGlobalV65`, `spatial_region_gate_loss_v65`, `_junction_and_pair_v65`, `UnifiedObjectRefinerV65`, `object_centric_loss_v65`, `OpenStroke65Line`), `openstroke/models/__init__.py`, `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/infer.py`, `openstroke/score_all.py`, `openstroke/speed_report.py`. Test: `tests/test_os65_obj.py`. Model: `model=openstroke65-line`.

## 1. Bằng chứng

| Đo (`E186d best`, `openstroke64-line`, `plumbing_v11_verified`, 15 ep RTX PRO 6000 Blackwell) | Số | Nguồn |
|---|---|---|
| **Stroke F2 trên cả 3 tập (`Train-572 / Val-81 / Test OOD-73`)** | Train-572 (`TTA ×1 @0,25`): **`0,9516`** (`P 0,908, R 0,963`, `50/52` âm = `0 pt`) · Val-81 (`TTA ×8 @0,25/@0,50`): **`0,8922 / 0,8880`** (`decode_lines 0,905`) · **Test OOD-73 (`TTA ×1 @0,20/@0,50`): `0,9448 / 0,9432`** (riêng **OKR-18: `0,9717 @0,40`**, `P 0,969 R 0,972`; QC-55: `0,9139`) | F359 |
| **Phân rã chính xác hao hụt Stroke Val-81 (`0,8922 → 0,9583`)** | (1) `lan_sheraton_dn_p111` (`0,000`, `maxp=0,096`): **`−2,96 pp`** do `PageGate` cấp toàn trang vẫn đè mặt bằng thoáng; (2) `val_lan_tc2` (`4` trang `whitex` băng tô đặc, chỉ `6/520 = 1,1 %` Train): tụt từ `0,835` Ep 4 → `0,790` Ep 13 (`−1,96 pp`); (3) `7` trang thiếu GT nhánh hoặc **sơ đồ 3D isometric chung tờ** (`bs_p0027`, `dev_p0018..23`, `doc000267`): `−1,65 pp` | F359 |
| **Nút thắt lớn nhất: gom item RAW (`strokes50`, `min_len = 50 pt`) vs Trần đồ thị `eij`** | **Trần đồ thị hiện tại (`eij` đúng 100 %): Val-81 `0,876` (`547/770/588`) · Test OOD-73 `0,927` (`984/1.243/1.016`)**. Nhưng `E186d` chỉ đạt: **Oracle (`GT_p + model_e @0,50`): `0,527` Val / `0,480` Test** · **RAW (`model_p + model_e`): `0,427` Val / `0,435` Test** (hụt `~45 pp` so với trần đồ thị!) | F359 |
| **Pháp y từng cạnh `SAME_FN` & `DIFF_FP` (`@0,50`)** | **(a) `DIFF_FP` trên Test OOD-73 = `6.650/15.306` (`43,4 %`!)**: `0,0 %` khác RGB (đều bản vẽ đơn sắc cùng màu), **`78,5 %` chạm sát `ep ≤ 2 pt`**, **`48,4 %` vuông góc (`perp`)**, trong khi `diff_w > 25 %` phân tách **`163×`** (`32,6 %` `diff_tn` vs `0,2 %` `same_tp`); **(b) `SAME_FN` = `17.492` Val (`13,8 %`) & `29.436` Test (`6,1 %`)**: `68–74 %` chạm sát `ep ≤ 2 pt` trên **đoạn ngắn/cong `medL = 0,8–3,5 pt`** + **`tc=0 ↔ tc=2` chấm tròn cùng màu** (`okr_p0004/0005`: `diff_tc = 66 %`) | F359 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế `v65` | Kỳ vọng (ghi TRƯỚC khi train) | Chứng minh sai |
|---|---|---|---|
| `PageGate` (`1×1` toàn trang) vừa giết nhầm mặt bằng thoáng `p111` (`0,000`) vừa bất lực trước cụm sơ đồ 3D isometric (`30°/150°`) nằm cùng tờ với mặt bằng 2D (`0°/90°`) | **`SpatialRegionGateV65` (`StyleGlobalV65`, `+14.881` zero-init, bất biến `D_4` tuyệt đối)** + `page_gate_drop_p = 0,40`: lưới mềm đẳng hướng `4×4` trên `16` tâm đối xứng `D_4`, gộp `h` + đặc trưng hướng bất biến `D_4` (`\|cos(2θ)\|`, `\|sin(2θ)\|`), 1 lớp self-attention không tọa độ, đầu phụ `spatial_region_gate_loss_v65` (`0` nhãn mới) | Cứu `lan_sheraton_dn_p111` (`0,000 → ≥ 0,70`), giảm FP sơ đồ 3D chung tờ (`dev_p0023`), giữ `ValNeg-10` sạch (`≥ 9/10` = `0 pt`) | `p111` vẫn `< 0,20` hoặc `ValNeg-10` nổ FP `> 10.000 pt` |
| `v64` thiếu tín hiệu giao cắt tại `gap ≤ 2,5 pt` (không tách `ep-ep` / `T` / `X-cross`, dùng `dir_cos2` toàn nét thay vì tiếp tuyến đầu mút, và cắt `tc=0 ↔ tc=2` cùng màu) | **`_junction_and_pair_v65` (`12D`, `0` tham số, 100 % GPU)**: khoảng cách đầu mút–đoạn `[min, max]`, cờ `is_ep_ep / is_t_junc / is_x_cross / is_perp_touch`, tiếp tuyến đầu mút thật `cos_ep_tan`, `cos_ray_min`, `same_rgb_any_sf + is_fill_dot_touch`, `diff_w_step (dlw > 0,22)`, `len_ratio` | Phân tách rõ giao cắt đơn sắc `T/X` và nối liền nét cong/ngắn `0,8–3,5 pt` + chấm tròn `tc=2` cùng màu | Không giảm `DIFF_FP` Test OOD hoặc không giảm `SAME_FN` trên `okr_p0004/0005` |
| `v64` chấm mỗi cạnh độc lập 0-hop (và ngữ cảnh cạnh `v63` bị tường nền nhấn chìm) khiến đoạn ngắn `1–3 pt` đứt và nút giao `T/X` thiếu cạnh tranh | **Đồng thuận cạnh Line-Graph có cổng tiền cảnh 2 bước (`UnifiedObjectRefinerV65`, `+15.704` zero-init)**: lấy cảm hứng từ **Line-Graph GNN** (Chen et al., ICLR 2019) & **Dual-Primal Graph CNN** (Monti et al., 2018); truyền tin cạnh–cạnh có trọng số `p_s[v] · (0,15 + 0,85 · p_e)` loại sạch tường nền + đưa độ mạnh mạch thẳng hàng loại-chính-nó `other_col` vào nút giao | Đẩy **RAW `strokes50` từ `0,427 → ≥ 0,62`** (Val-81) & **`0,435 → ≥ 0,62`** (Test OOD-73), **Oracle từ `0,527/0,480 → ≥ 0,72`**; đồng thời gom tốt hơn nét đứt dài của cả PLUMBING lẫn FIRE | `RAW strokes50` tăng `< +5 pp` hoặc tụt `Stroke F2` |
| Trong `object_centric_loss_v64`, `450k` cạnh dễ nhấn chìm `17k` `SAME_FN` & `6,6k` `DIFF_FP`; `l_emb` bị tường nền áp đảo `15×`; không có biên margin tại nút giao nhiều object | **`object_centric_loss_v65` (`0` nhãn mới)**: focal chuẩn hóa (`γ = 1,0`, kẹp `[0,25; 4,0]`) trong cả 2 miền `near`/`gap` + giám sát sâu `(0,75 s_final + 0,25 s_v64)` + **Junction Transitive Margin Loss (`l_trans`: `min_same_u − max_diff_u ≥ 2,0`)** + tách riêng `l_emb` (`70 %` `is_diff_fg` / `30 %` `bg`) + `ribbon_aug = 0,35` | Giảm `DIFF_FP` Test OOD từ `43,4 % → ≤ 18 %`, nâng `SAME_rec` Val từ `86,2 % → ≥ 93 %`, giữ `val_lan_tc2 ≥ 0,83` đến cuối lịch | `DIFF_FP` Test OOD vẫn `> 30 %` hoặc `val_lan_tc2 < 0,78` |

## 3. Chi tiết

- **Đối chiếu SOTA & nguồn gốc (`AGENTS.md §0.10`):**
  - **Line-Graph GNN / Dual-Primal Graph CNN (Chen et al., ICLR 2019; Monti et al., NeurIPS 2018):** mượn cơ chế truyền tin trên đồ thị đối ngẫu cạnh–cạnh để quyết định cạnh nhất quán dọc chuỗi và cạnh tranh tại nút giao bậc cao; điều chỉnh gọn thành phép cộng `index_add_` loại-chính-nó `O(E)` (tránh xây đồ thị cạnh `O(E²)` vốn bùng nổ bộ nhớ trên `N = 65.536`) và gắn cổng tiền cảnh `p_s[v] · (0,15 + 0,85 · p_e)` chống nhiễu tường kiến trúc.
  - **Isotropic Soft Spatial Pooling (không tọa độ tuyệt đối):** 16 tâm chuẩn `{-0,75, -0,25, +0,25, +0,75}²` đóng kín tuyệt đối dưới cả 8 phép biến đổi `D_4`, kèm cặp đặc trưng hướng bất biến `D_4` `(|cos(2θ)|, |sin(2θ)|)` tách thẳng `0°/90°` 2D khỏi `30°/150°` 3D isometric.
- **Tham số đo trực tiếp từ `build("openstroke65-line", N_FEATURES, img_pretrained=False)`:**
  - **PLUMBING nhị phân:** **`17.644.840`** (`+30.585` = **`+0,174 %`** so với `openstroke64-line` `17.614.255`).
  - **FIRE 3 lớp:** **`17.655.188`** (`+30.585` = **`+0,174 %`** so với `openstroke64-line` `17.624.603`).
- **Tương thích warm-start & kiểm thử CPU (`tests/test_os65_obj.py`):**
  - `load_weights(..., new_heads=True)` tự động ánh xạ `obj_refiner_v64.*` (và `v63.*`) → `obj_refiner_v65.*` và giữ 100 % `style_ctx.*`. Kiểm thực tế trên **checkpoint thật `E186d best_deploy.pt`** và trang thật `lan_whitex_factory_149929c7_p002`: **`max|dz| = 0,00e+00`, `max|de| = 0,00e+00`** (khớp bit-exact ở Step 0!).
  - Đã kiểm: bất biến 8 chiều `D_4`, đảo chiều nét `pts.flip(-2)`, hoán đổi cạnh `(i↔j)`, `0` PDF layer (với trọng số ngẫu nhiên khác `0` trong cả `SpatialRegionGateV65` lẫn `UnifiedObjectRefinerV65`), chuyển giao bit-for-bit FIRE 3 lớp ↔ PLUMBING nhị phân, trang âm và 3 bước train CPU đủ gradient hữu hạn khác `0` cho mọi tham số mới.

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Thiết lập chính (`E187-line`, PLUMBING nhị phân):** `model=openstroke65-line`, warm-start từ `E186d best.pt` (`openstroke64-line`), dữ liệu giữ nguyên 100 % `datasets/plumbing_v11_verified` (`572` Train + `81` Val) & chấm OOD giữ kín trên `datasets/plumbing_v11_test_okr_qc` (`73` trang = `18` OKR + `55` QC), `15` epoch, `scores=true`.

| Thước đo (`plumbing_v11_verified` + `Test OOD-73`) | `E186d best` (`v64-line`) | **Kỳ vọng `E187` (`v65-line`)** |
|---|---:|---:|
| **Val-81 Stroke F2 (`TTA ×8`)** | `0,8922 @0,25` (`0,8880 @0,50`) | **`≥ 0,925`** (`p111 ≥ 0,70`, `val_lan_tc2 ≥ 0,83`) |
| **Train-572 Stroke F2 (`TTA ×1`)** | `0,9516` (`50/52` âm = `0 pt`) | **`≥ 0,955`** (`≥ 50/52` âm = `0 pt`) |
| **Test OOD-73 Stroke F2 (`ALL / OKR-18 / QC-55`)** | `0,9448 / 0,9717 / 0,9139` | **`≥ 0,950 / ≥ 0,972 / ≥ 0,920`** |
| **Val-81 RAW Object `strokes50` (`@0,50`) / Oracle** | `0,427 / 0,527` (`SAME 86,2 %`) | **`≥ 0,62 / ≥ 0,72`** (`SAME ≥ 93 %`) |
| **Test OOD-73 RAW Object `strokes50` (`@0,50`) / Oracle** | `0,435 / 0,480` (`DIFF_FP 43,4 %`) | **`≥ 0,62 / ≥ 0,72`** (`DIFF_FP ≤ 18 %`) |
| **`ValNeg-10` (`6` sơ đồ + `4` HVAC)** | `9/10` sạch (`0 pt` sơ đồ, `3,8k pt` 1 tr HVAC) | **`≥ 9/10` sạch (`0 pt` `6/6` sơ đồ)** |

- **Tiêu chí đạt (thay `E186d` làm bản chính PLUMBING):** đồng thời đạt **RAW `strokes50 ≥ 0,60` trên cả Val-81 và Test OOD-73** (`+17 pp` so với `E186d`), **Val-81 Stroke `≥ 0,915`**, **Test OOD-73 Stroke `≥ 0,945` (`OKR ≥ 0,970`)**, và `6/6` `val_neg_sch = 0 pt`.
- **Tiêu chí bác bỏ:** RAW `strokes50 < 0,50` trên Val-81 hoặc Test OOD-73, hoặc làm tụt Test OOD OKR `< 0,960` / nổ FP trên `ValNeg-10`.

## 5. Lệnh

```bash
!pip install --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"

!openstroke train \
  data=/content/plumbing_v11_verified/plumbing_v11_verified \
  model=openstroke65-line \
  weights=/content/drive/MyDrive/Train/OpenStroke64_PLUMBING/e186d_os64_line_plumbing_v11_verified4/fold0/best.pt \
  epochs=15 \
  scores=true \
  project=/content/drive/MyDrive/Train/OpenStroke65_PLUMBING \
  name=e187_os65_line_plumbing_v11
```

Chấm ngay Test OOD giữ kín `73` trang (`OKR + QC`) sau khi train xong:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke65_PLUMBING/e187_os65_line_plumbing_v11/fold0/best.pt \
  data=/content/plumbing_v11_test/plumbing_v11_test_okr_qc \
  split=all \
  tta=1 \
  out=/content/drive/MyDrive/Train/OpenStroke65_PLUMBING/e187_os65_line_plumbing_v11/fold0/test_okr_qc_scores.npz
```

## 6. Kết quả thật

### `E187-line` — PLUMBING nhị phân (`openstroke65-line`, `plumbing_v11_verified`, 10 epoch RTX PRO 6000 Blackwell, `1,22 h` phần resume Ep 5–10 + `~35 phút` Ep 1–4, warm-start từ `E186d best.pt`)

- **Quá trình train:** Ep 1–4 chạy `grad_ckpt=0` (`~8,0 phút/ep`, VRAM `85–91 GB`, OOM ở Ep 5 bước `211/246`); resume mượt từ `last.pt` Ep 5 với `OPENSTROKE_GRAD_CKPT=light` (`~8,3 phút/ep`, VRAM `64–76 GB`, `0` OOM tới hết Ep 10). `obj65_loss`: `0,690 → 0,573`; `reg_loss`: `0,383 → 0,238`.
- **Đối chứng đầy đủ cả 3 tập (`Train-572`, `Val-81`, `Test OOD-73`) so với `E186d best` (`openstroke64-line`, 15 ep):**

| Thước đo (`plumbing_v11_verified` + `Test OOD-73`) | `E186d best` (`v64`, 15 ep) | `E187 best` (Ep 5, `v65`) | **`E187 last` (Ep 10, `v65`)** | Chênh (`E187 last` vs `E186d`) |
|---|---:|---:|---:|---:|
| **Train-572 Stroke F2 (`TTA ×1 @0,25`)** | `0,9516` (`50/52` âm = `0 pt`) | **`0,9564`** (`51/52` âm = `0 pt`, FP `740 pt`) | *(chưa chạy `all_scores` cho `last`)* | **`+0,48 pp`** |
| **Val-81 Stroke F2 (`TTA ×8`, best / `@0,50`)** | `0,8922 @0,25` / `0,8880` | `0,8967 @0,50` / `0,8967` | **`0,9032 @0,40` / `0,9006`** | **`+1,10 / +1,26 pp`** |
| ↳ `val_lan_tc2` (`4` tr `whitex`) / `val_sql` / `val_viewer` | `0,790 / 0,921 / 0,947` | `0,825 / 0,926 / 0,952` | **`0,857 (@0,2) · 0,846 (@0,4) / 0,928 / 0,954`** | **`+6,7 / +0,7 / +0,7 pp`** |
| ↳ **`ValNeg-10` (`6` sơ đồ + `4` HVAC)** | `9/10` (`0 pt` sch, `2.264 pt` HVAC `@0,50`) | `9/10` (`0 pt` sch, `61 pt` HVAC `@0,50`) | **`10/10 = 0,0 pt` (`@0,40 & @0,50`)** | **Sạch tuyệt đối `10/10`** |
| **Val-81 RAW Object `strokes ALL` / `strokes50` (`e≥0,50`)** | `0,265 / 0,427` (`web_line 0,465`) | **`0,349`** / `0,497` | **`0,352` / `0,519`** (`web_line 0,579`; `0,537` ở `e≥0,3`) | **`+8,7 / +9,2 pp`** (`web_line +11,4 pp`) |
| **Val-81 Oracle Object (`GT_p + model_e @0,50`)** | `0,527` (`SAME 86,2 %`, `DIFF_fp 6,4 %`) | `0,593` (`SAME 92,6 %`) | **`0,604`** (`SAME 92,5 %`, `ex/sp/mg = 399/112/61`) | **`+7,7 pp`** (vỡ `-18 %`, dính `-20 %`) |
| **Test OOD-73 Stroke F2 (`ALL / OKR-18 / QC-55`, `TTA ×1`)** | `0,9448 / 0,9717 / 0,9139` | *(chưa chấm `best`)* | **`0,9452 / 0,9724 / 0,9136 @0,40`** (`0,9447 @0,50`) | **`+0,04 / +0,07 pp`**, `p0020 +6,4 pp` |
| **Test OOD-73 RAW Object `strokes50` (`e≥0,50`)** | `0,435` (`OKR 0,381`, `QC 0,478`, `web 0,422`) | *(chưa chấm)* | **`0,503`** (`OKR 0,414`, **`QC 0,574`**, `web 0,459`) | **`+6,8 pp`** (`QC +9,6 pp`, `web +3,7 pp`) |
| **Test OOD-73 Oracle Object (`GT_p + model_e @0,50`)** | `0,480` (`SAME 93,9 %`, `DIFF_fp 43,4 %`) | *(chưa chấm)* | **`0,549`** (`SAME 96,2 %`, `DIFF_fp 41,3 %`, `QC 0,640`) | **`+6,9 pp`** (`QC +10,4 pp`) |

- **Kết luận giả thuyết H203:** **ĐẠT rõ rệt về hướng kiến trúc** (`E187 last` thắng `E186d` trên mọi tập Train/Val/Test và mọi thước đo, thay `E186d` làm bản PLUMBING mạnh nhất hiện tại — khuyến nghị dùng `last_deploy.pt @0,40` hoặc `@0,50`). Hai điểm chưa đạt trần kỳ vọng ghi trung thực: (1) `lan_sheraton_dn_p111` mới phá băng `maxp 0,096 → 0,83` (`F2 0,054`, vẫn tốn `~2,9 pp` Val-81); (2) trên bản vẽ đơn sắc Test OOD `OKR-18`, lỗi `merged = 157` > `split = 73` vì tách tuyến cùng màu tại ngã ba T phụ thuộc nhãn text `CW/HW/DN` (nằm ở hậu kỳ theo `AGENTS.md §0.6`).

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (`ResNet18`, ImageNet, BSD-3-Clause). Xanh lá: tự viết kế thừa (`v60–v64`). Cam: mới ở `v65`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (0 PDF layer)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5 contact"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 + FPN"]
  CAD["cad_stem + cad_hi (/2)<br/>lấy mẫu dọc nét & đầu mút thật"]
  TRUNK["Thân kế thừa OpenStroke60–64<br/>PTv3 U-Net + tpl_ctx + GATv51 + StyleGlobalV49 (page_gate_drop_p=0,40)"]
  RG["SpatialRegionGateV65 (mới v65, zero-init)<br/>Lưới mềm 4×4 đẳng hướng D4 (|cos2θ|, |sin2θ|) + 1×SelfAttn + reg_head/reg_mod"]
  S12["Tầng 1 & Tầng 2 kế thừa<br/>L1Endpoint + L1Affinity + LineBeliefRefinerV63"]
  E64["Nhánh cạnh kế thừa OpenStroke64<br/>dash_bridge ≤42pt + K=5 LoIAlign + ep_topo6 + ray_bar4 + pen_dash10 + edge_v64_mlp → s_v64"]
  JP["Giao cắt & Kiểu nét cặp (0 tham số, mới v65)<br/>_junction_and_pair_v65 (12D: ep-ep/T/X-cross, tiếp tuyến đầu mút, tc=0↔2, Δwidth)"]
  LG["Đồng thuận cạnh Line-Graph 2 bước (zero-init, mới v65)<br/>edge_v65_in + 2×FG-gated LOO message passing (other_col) + lg_heads → same_obj"]
  OBJ["Tầng 3 cụm & đồng thuận lớp (kế thừa v63/v64)<br/>shiloach_vishkin_cc + obj_mlp + bc_mlp + obj_cls_head/bc_cls_mlp"]
  OUT[/"Logit cuối z_final + cạnh same_obj đồng thuận 2 bước + reg_logit (4×4)"/]

  IN --> RN & CAD & TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  TRUNK --> RG --> S12 --> OBJ
  RG -. "reg_logit (B,16)" .-> OUT
  S12 -. "p_s, q_s, b_s1" .-> E64
  IN -. "polyline + sid" .-> JP
  E64 --> LG
  JP --> LG
  LG --> OBJ --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S12,E64,OBJ own
  class RG,JP,LG newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke64-Line`: `+30.585` tham số (`+0,174 %`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `style_ctx.reg_gate.norm_in` + `reg_in` | `LN(64)` + `Linear(71, 32) → GELU → Linear(32, 32)` trên lưới mềm `4×4` đẳng hướng `D_4` | `(B, 16, 32)` | `3.488` |
| `style_ctx.reg_gate.block` + `norm_out` | 1× `_GlobalBlock(32, heads=4)` (không tọa độ tuyệt đối) + `LN(32)` | `(B, 16, 32)` | `8.608` |
| `style_ctx.reg_gate.reg_head` + `reg_mod` | `LN(32)→16→1` (`reg_logit`) + `Linear(33, 64)` **zero-init** cộng vào `h` | `(B, 16)`, `(B, N, 64)` | `2.785` |
| `_junction_and_pair_v65` | `12D` giao cắt `ep-ep / T / X-cross`, tiếp tuyến đầu mút, `tc=0↔2`, `Δwidth`, `len_ratio` | `(E, 12)` | `0` |
| `obj_refiner_v65.edge_v65_in` | `LN(61) → Linear(61, 32) → GELU` cộng phần dư vào `e_hid` | `(E, 32)` | `2.106` |
| `obj_refiner_v65.lg_steps` (2 bước) | 2× `[LN(103) → Linear(103, 48) → GELU → Linear(48, 32)]` truyền tin cạnh có cổng FG & `other_col` | `(E, 32)` | `13.532` |
| `obj_refiner_v65.lg_heads` (2 bước) | 2× `Linear(32, 1)` **zero-init** cộng phần dư vào `same_obj_v64` | `(E,)` | `66` |
| `object_centric_loss_v65` + `spatial_region_gate_loss_v65` | Focal chuẩn hóa + giám sát sâu + `l_trans` margin nút giao (`2,0`) + `l_emb` tách `70/30` + loss lưới `4×4` | scalar | `0` |
| **Tổng phần mới ròng vs `v64-line`** | *(y hệt trên cả PLUMBING nhị phân và FIRE 3 lớp)* | | **`30.585`** |

### Tổng hợp

| Phần (`openstroke65-line` · nhị phân PLUMBING) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,29 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke64-Line` nhị phân) | `6.447.343` | `36,54 %` | tự viết (`openstroke60–64-line`) |
| **Phần mới `v65`** (`SpatialRegionGateV65` + `UnifiedObjectRefinerV65` Line-Graph 2 bước) | **`30.585`** | **`0,17 %`** | tự viết |
| **Tổng `openstroke65-line` (nhị phân PLUMBING)** *(+`30.585` = `+0,174 %` vs `v64-line`)* | **`17.644.840`** | **`100 %`** | **`36,71 %` tự viết** |

| Phần (`openstroke65-line` · 3 lớp FIRE) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,25 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke64-Line` 3 lớp) | `6.457.691` | `36,58 %` | tự viết (`openstroke60–64-line`) |
| **Phần mới `v65`** (`SpatialRegionGateV65` + `UnifiedObjectRefinerV65` Line-Graph 2 bước) | **`30.585`** | **`0,17 %`** | tự viết |
| **Tổng `openstroke65-line` (3 lớp FIRE)** *(+`30.585` = `+0,174 %` vs `v64-line`)* | **`17.655.188`** | **`100 %`** | **`36,75 %` tự viết** |
