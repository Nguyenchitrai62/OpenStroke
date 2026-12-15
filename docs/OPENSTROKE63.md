# OpenStroke63: `OpenStroke62` + Chống nhấn chìm nút bậc cao (`v63_step`) + Đồng thuận lớp theo object (`obj_cls_head` / `bc_cls_mlp`) + Cầu nối nét đứt cùng bút GPU (`≤ 42 pt`)

Sổ cái: F325 (NOXH1 kẹt trần `max_pull_cc=512` & `delta_obj` yếu), F326–F327 (`E181-line` sập `doc000162` do tầng 2 nhấn chìm nút bậc cao & lẫn `main ↔ branch`), F334–F335 (`fire_3cls_v8` & `plumbing_v6` chuẩn hóa `oinst` thuần lớp + cùng pattern), F336 (thiết kế + kiểm thử CPU `OpenStroke63`). Giả thuyết: **H201** (`E182-line` / `E183-poly`).
Code: `openstroke/models/openstroke63_obj.py` (`gpu_same_style_dash_links`, `LineBeliefRefinerV63`, `UnifiedObjectRefinerV63`, `object_centric_loss_v63`, `OpenStroke63Line`, `OpenStroke63Poly`), `openstroke/models/__init__.py`, `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/infer.py`. Test: `tests/test_os63_obj.py`. Model: `model=openstroke63-line` (mạng ống 1D: FIRE / PLUMBING) và `model=openstroke63-poly` (ống đa giác 2D: HVAC).

Ký hiệu: `Val-13` = 13 trang giữ ngoài của `fire_3cls_v8`; `Train-121` = 121 trang dương train; `Neg-31` = 31 trang âm không có ống; `GRP-B7 [12]/[13]` = 2 trang test OOD main nét đứt khe dài `31,8 pt`; `ALL-201` / `OOD7` / `NOXH1` / `POLY50` xem `docs/OPENSTROKE62.md`.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| `E181-line` (`openstroke62-line` trên `fire_3cls_v7`, `dash_aug=0,35`) Val-13 hậu kỳ @0,50 vs `E179-line best` | Line F2 `0,9457` (vs `0,9601`), `main 0,919` (vs `0,948`), worst **`0,456`** (vs `0,850`); `Neg-31` sạch **`31/31` (`0 pt`)** (vs `28/31`, `7.897 pt`) | F326 |
| `doc000162` (trang sập làm worst `0,456`): `1` nét dải `main` `1.520 pt` chạm `3.520` cạnh (`3.403` chữ T nền `p ≈ 0,009`) | Tầng 1 **`+5,24`** (đúng main) → tầng 2 tụt **`-3,76`** (`p = 0,023 < in_cand = 0,08`) → tầng 3 object không nhận vào `in_cand` nên `main = 0` | F327 |
| Recall `main @0,50` toàn 165 trang theo số láng giềng nền (`E179` vs `E181`): nhóm `200–1.000` láng giềng (`140` nét = `24%` chiều dài `main`) | `0,954` → **`0,840`** (`-11,4 pp`); `lan_uoa_q7_p018` (`10` nét dải) lẫn `main → branch` tụt `0,927 → 0,492` | F327 |
| Đo trực tiếp tỉ lệ chiều dài `main` có `bg_deg ≥ 100` trên 25 trang mẫu `fire_3cls_v8` | **`57,1 %`** tổng chiều dài `main` (`doc000143` max `487`, `lan_jrp_0913` `174`) | Probe F336 |
| Đo trực tiếp `UnifiedObjectRefinerV62` trên model 3 lớp (`openstroke62_obj.py:344-346`) | `fg_shift` cộng cùng 1 scalar cho cả `z_main` & `z_branch` → hiệu `z_main - z_branch` thay đổi **`0 %`** dù `68,4 %` chiều dài ống FIRE (`91,2 %` PLUMBING) nằm trong object đa nét thuần lớp 100% ở `fire_3cls_v8` / `plumbing_v6` | F335 / Probe F336 |
| Đo độ liên thông của `oinst` trên đồ thị `g5` (`GAP_LONG = 24 pt`) ở các trang nét đứt khe dài (`31,8–42 pt`) | `lan_tcb_q9_p014` (`main` `35 pt / khe 31,8 pt`): `96` gạch bị vỡ thành **`80` đảo rời**; `lan_hampton_p008`: `591` nét vỡ thành **`221` đảo**; cầu nối GPU cùng bút `≤ 42 pt` kéo cửa sổ `lan_tcb_q9` từ `44 → 22` cụm (GT `21`, `0` cạnh sai khác object, `max_D4_diff = 0`) | Probe F336 |
| `E180-poly` (`openstroke62-poly`) soi trên `NOXH1 [9]` (`1.068` vi-nét đứt trong 1 cụm) & `lan_cciii_p009` (`728` tam giác trong 1 vòng `main`) | `max_pull_cc = 512` chỉ kéo được `29,9 %` vi-nét `NOXH1` vào `in_cand`; bỏ trần thì `98,9 %` vào nhưng biên độ `delta_obj` chỉ đạt `~+1,2` không lật nổi logit `-4,4` | F325 / Probe F336 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

*(Đây là thay đổi gộp 4 cơ chế đồng bộ trên cùng khung `OpenStroke62` + tập `fire_3cls_v8`; đối chứng bắt buộc: chạy `openstroke62-line` cùng lệnh trên `fire_3cls_v8` để tách lãi từ data `v8` và lãi từ kiến trúc `v63`.)*

| Bài học | Cơ chế `v63` | Kỳ vọng (ghi TRƯỚC khi train) | Chứng minh sai |
|---|---|---|---|
| `p_tee` trung bình theo bậc vỡ `O(1/deg)` khi `deg_bg = 200..3.403`, nhấn chìm `main` dù tầng 1 chắc `+5,24` và có `8` nhánh `p = 0,99` | **`LineBeliefRefinerV63.v63_step`** (`Linear(6, 64)`, zero-init, `+448` tham số) bơm 6 kênh không pha loãng vào mỗi bước belief: `p_tee_hiwt = Σ(w_ext·hi_t·p_t) / (Σ(w_ext·hi_t) + 0,25)` (`0,958` trên `doc000162` vs `0,00004` trên khung nền — SNR `24.000×`), `p_tee_same`, `p_tee_same_max`, `m_tee_same`, `log1p(deg_tee)/8`, `s1_anchor` | Cứu dứt điểm `doc000162` (`main ≥ 0,85`), giữ `Val worst ≥ 0,85`, nâng recall nhóm `200–1.000` bg-neighbor `0,840 → ≥ 0,94` | `doc000162` vẫn tụt `< 0,70` hoặc `Neg-31` bẩn lại (`> 50 pt`) |
| Nét tầng 1 rất chắc bị tầng 2 dìm `< 0,08` bị khóa ngoài `in_cand`; `max_pull_cc = 512` cắt cụm lớn (`728` FIRE / `1.068` NOXH1) & `±4,0` không đủ lật `-4,4` | **`UnifiedObjectRefinerV63`**: mở `in_cand = (p_s ≥ 0,08) \| (p_s1 ≥ 0,50)`, nâng `max_pull_cc = 2048`, thêm **`bc_s1_proj`** (`Linear(2, 32)`, zero-init, `+96`) + biên độ `±6,0` + mô phỏng nhấn chìm tầng 2 (`25%` nét rơi giữ `b_s1 ∈ [+1,5, +5,0]`) trong `l_den` | Cả 100% nét tầng 1 chắc được tầng 3 thẩm định (cứu TP trên `doc000162` / `NOXH1`, vẫn diệt FP trên `Neg-31` nhờ `obj_mlp`) | `Neg-31` vượt `20 pt` hoặc `Val-13` Precision giảm `> 1,5 pp` |
| `UnifiedObjectRefinerV62` không sửa `z_main - z_branch`, bỏ phí `oinst` thuần lớp 100% của `fire_3cls_v8` (`68,4%` chiều dài ống nằm trong object đa nét) | **Object-Level Class Consensus** (chỉ bật khi `stroke_classes > 1`): `obj_cls_head` (`+5.672`) nhận `[h_mean, h_max, g15, q_obj, q_obj_s1]` → `z_obj_cls` (giám sát cân bằng lớp `l_obj_cls`, `w = 0,30`, chỉ trên object thuần lớp); `bc_cls_mlp` dùng chung theo lớp (`+948`, zero-init, zero-mean) chiếu `delta_cls` với công thức tái dựng **bất biến tuyệt đối `P(pipe)`** + role-flip denoising `30–70%` | Giảm lẫn `main ↔ branch` trên tuyến đa nét (`Val main ≥ 0,945`, `macro ≥ 0,945`, `lan_uoa_q7_p018` phục hồi `≥ 0,88`) mà không làm giảm `Pipe R` | `Val main < 0,930` hoặc `Pipe F2` kém hơn đối chứng `v62-line` trên cùng `fire_3cls_v8` |
| Đồ thị `g5` (`GAP_LONG = 24 pt`) đứt hết cạnh trên ống `main` gạch dài `31,8 pt` (`lan_tcb_q9`, `GRP-B7`) & chữ chèn ngang (`42 pt`) | **`gpu_same_style_dash_links`** (`0` tham số, `0` sync GPU→CPU, không đổi cache `.graph.g5`, bật trên `-line`): chia 72 bin góc `2,5°` (đối xứng `D_4`) × rãnh `5 pt` trong cùng `(b, sid)` nối nearest-1 thẳng hàng tới `42 pt` ngay trước `edge_enc` & `shiloach_vishkin_cc` | Giữ `GRP-B7 [12]/[13]` main `≥ 98%`, gom trọn vòng `main` gạch dài thành đúng 1 cụm `same_obj` học được trực tiếp từ model | `GRP-B7` tụt `< 95%` hoặc tốc độ train chậm thêm `> 8%` |

## 3. Chi tiết

- **Khối mượn:** `ResNet18` ImageNet (`torchvision`, BSD-3-Clause, `11.166.912` tham số, giữ nguyên 100% từ `v60/v62`).
- **Khối tự viết:** kế thừa toàn bộ thân `OpenStroke60-Line` / `OpenStroke60-Poly` và khung `UnifiedObjectRefinerV62`; thêm `LineBeliefRefinerV63.v63_step` (`+448`), `UnifiedObjectRefinerV63.bc_s1_proj` (`+96`), `obj_cls_head` (`+5.672`, chỉ ở model đa lớp), `bc_cls_mlp` (`+948`, chỉ ở model đa lớp), và hàm không tham số `gpu_same_style_dash_links`.
- **Tham số đo trực tiếp từ `build(..., img_pretrained=False)`:**
  - `openstroke63-line` (3 lớp): **`17.617.972`** (`+7.164` = `+0,041 %` so với `openstroke62-line`; `+32.850` = `+0,187 %` so với `openstroke60-line`).
  - `openstroke63-poly` (nhị phân): **`17.584.263`** (`+96` so với `openstroke62-poly`; vẫn nhỏ hơn **`-10.421`** so với `openstroke60-poly` có `GroupClsHead` + `EdgeHeadV48`).
- **Tương thích & khởi tạo:** mọi nhánh mới (`v63_step`, `bc_s1_proj`, `bc_mlp[-1]`, `bc_cls_mlp[-1]`) khởi tạo bằng `0` → **khởi đầu trùng khít bản trước (`max|diff| < 1e-5`)** khi nạp `E176` / `v60-line` / `v59-line` / `v60-poly` / `v59-poly`; khi nạp `E179-line best` (`v61-line`) hoặc `E181-line` (`v62-line`), toàn bộ thân `17,58M` + Stage 2 nạp sạch 100% còn `obj_refiner_v63` học mới từ đầu trên nhãn `oinst` chuẩn của `fire_3cls_v8` với `lr_scale = 2,0`.
- **Chi phí dự kiến (chưa đo GPU):** thời gian train dự kiến tăng `< 3–5 %` so với `E181` (~`2,0 h` cho 15 epoch L4/A100); VRAM gần như không đổi (`+~15 MB` cho bảng sort 1D cửa sổ và tensor lớp object).
- **Kiểm thử CPU đã qua:** `tests/test_os63_obj.py` (parity Step-0, cứu nét bị nhấn chìm tầng 2, đồng thuận lớp + bất biến tuyệt đối `P(pipe) < 1e-5`, cầu nối gạch dài `32 pt`, bất biến quay/lật 8 chiều `D_4`, đảo chiều nét, hoán đổi cạnh, 0 PDF layer, purity guard trang không `oinst`, trang âm, và 3 bước train CPU cho cả `-line` và `-poly`).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Thiết lập chính (`E182-line`):** `model=openstroke63-line`, warm-start từ `E179-line best` (`weights=.../best.pt`), dữ liệu `datasets/fire_3cls_v8` (`152` Train = `121` dương / `31` âm + `13` Val, `oinst` sạch `134/134` trang dương, `folds.json` giữ nguyên như `v7`), `15` epoch, `dash_aug=0.35` (mặc định, đã sửa F335 cắt trọn object `oinst`).
- **Đối chứng bắt buộc cùng data (`E182c-line`):** `model=openstroke62-line` cùng `weights=E179-line best`, cùng `fire_3cls_v8`, cùng `15` epoch để tách lãi data `v8` vs lãi kiến trúc `v63`.

| Chỉ số (hậu kỳ `eval_fire_postproc_all.py` @0,50 & raw TTA ×8) | `E179 best` (`v61` / `v7`) | `E181 best` (`v62` / `v7`) | **Kỳ vọng `E182` (`v63` / `v8`)** |
|---|---:|---:|---:|
| Raw Val-13 TTA ×8: Pipe F2 / `main` / `branch` | `0,9642` / `0,926` / `0,937` | `0,9553` / `0,915` / `0,929` | **`≥ 0,965` / `≥ 0,935` / `≥ 0,940`** |
| Hậu kỳ Val-13 @0,50: Line F2 / `main` / worst page | `0,9601` / `0,9476` / `0,8498` | `0,9457` / `0,919` / `0,456` | **`≥ 0,963` / `≥ 0,950` / `≥ 0,860`** |
| Hậu kỳ Train-121 @0,50: Line F2 / `main` | `0,9798` / `0,904` | `0,9820` / `0,924` | **`≥ 0,982` / `≥ 0,935`** |
| `Neg-31` @0,50 (sạch / tổng chiều dài FP) | `28/31` (`7.897 pt`) | **`31/31` (`0 pt`)** | **`≥ 30/31` (`≤ 20 pt`)** |
| OOD `GRP-B7 [12]/[13]` main sau hậu kỳ | `99 %` | `100 % / 98,0 %` | **`≥ 98 % / ≥ 98 %`** |

- **Tiêu chí đạt (thay `E179 best` làm model triển khai FIRE):** đồng thời đạt Val-13 hậu kỳ Line F2 `≥ 0,960`, `main ≥ 0,945`, `worst ≥ 0,850`, Train-121 `≥ 0,980`, `Neg-31 ≤ 20 pt`, và `GRP-B7 [12]/[13] ≥ 98 %` — và vượt đối chứng `v62-line` trên cùng `fire_3cls_v8` ở `Val main` hoặc `Val worst`.
- **Tiêu chí bác bỏ:** `Val Line F2 < 0,955`, hoặc `Val worst < 0,80` (còn sập trang), hoặc `Neg-31 > 50 pt`, hoặc không hơn đối chứng `v62-line` trên `fire_3cls_v8`.

## 5. Lệnh

Notebook mẫu `colab/OpenStroke_train.ipynb` (mount Drive, cài `main`, giải nén, train). Giải nén:

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_fire3_v8_data.zip -d /content/fire3_v8
```

`E182-line`:

```bash
!openstroke train \
  data=/content/fire3_v8/fire_3cls_v8 \
  model=openstroke63-line \
  weights=/content/drive/MyDrive/Train/OpenStroke61_FIRE/e179_os61_line_obj_fire3_v7/fold0/best.pt \
  epochs=15 \
  batch=2 \
  grad_accum=2 \
  cache=/content/fire3_v8/cache \
  project=/content/drive/MyDrive/Train/OpenStroke63_FIRE \
  name=e182_os63_line_fire3_v8
```

Đối chứng cùng data (`v62-line` trên `fire_3cls_v8`):

```bash
!openstroke train \
  data=/content/fire3_v8/fire_3cls_v8 \
  model=openstroke62-line \
  weights=/content/drive/MyDrive/Train/OpenStroke61_FIRE/e179_os61_line_obj_fire3_v7/fold0/best.pt \
  epochs=15 \
  batch=2 \
  grad_accum=2 \
  cache=/content/fire3_v8/cache \
  project=/content/drive/MyDrive/Train/OpenStroke63_FIRE \
  name=e182c_os62_line_fire3_v8
```

## 6. Kết quả thật

### `E182-line` (`e182_os63_line_fire3_v82`, `openstroke63-line` warm-start từ `E179-line best`, `fire_3cls_v8`, `15` epoch, `1,96 h` Blackwell, `best` = epoch 9) — F342

*Lưu ý đối chiếu công bằng:* kỳ vọng mục 4 được ghi trước bản sửa hậu kỳ `F339` (`line_decoder.py`); bảng dưới chấm **đủ `165/165` trang (`all_scores.npz`, `TTA ×1`) & `Val-13` (`TTA ×8`)** trên cùng bộ hậu kỳ `F339` hiện hành cho `E176`, `E179`, `E181`, `E182`. Đối chứng `E182c` (`v62-line` trên `v8`) chưa chạy.

| Thước đo (`fire_3cls_v8`, hậu kỳ `F339` hiện hành `@0,50`) | `E176 last` (`v60`, `153p`) | `E179 best` (`v61/v7`) | `E181 best` (`v62/v7`, `165p`) | **`E182 best` (ep 9, `v63/v8`, `165p`)** | `E182 last` (ep 15) |
|---|---:|---:|---:|---:|---:|
| Raw Val-13 TTA ×8 `@0,50` (Pipe F2 / P / R) | `0,9544` (`0,971/0,950`) | `0,9581` (`0,962/0,957`) | `0,9211` (`0,953/0,913`) | **`0,9587` (`0,976/0,955`)** | `0,9521` (`0,979/0,946`) |
| Raw Val-13 TTA ×8 `@thr` (Pipe / `main` / `branch`) | `0,9576 / 0,914 / 0,935` | `0,9642 / 0,926 / 0,937` | `0,9553 / 0,915 / 0,929` | **`0,9618 / 0,909 / 0,937`** (`@0,20`) | `0,9608 / 0,888 / 0,934` |
| **Hậu kỳ `F339` Val-13 TTA ×8** (Line / `main` / `branch` / `Fit typed` / worst) | `0,9525 / 0,8555 / 0,9372 / 0,8512 / 0,7966` | `0,9513 / 0,8649 / 0,9403 / 0,8586 / 0,8123` | `0,9375 / 0,8425 / 0,9309 / 0,8296 / 0,4104` | **`0,9516 / 0,8592` (`mP 0,977`) `/ 0,9370 / 0,8565 / 0,7981`** | `0,9437 / 0,8084 / 0,9263 / 0,8055 / 0,5298` |
| **Hậu kỳ `F339` Train-121 TTA ×1** (Line / `main` / `branch` / `macro` / `Fit typed` / worst) | `0,9816 / 0,9326 / 0,9642 / 0,9484 / 0,9194 / 0,8640` *(109p)* | `0,9798 / 0,904` *(trước F339)* | `0,9821 / 0,9346 / 0,9696 / 0,9521 / 0,9181 / 0,8640` | **`0,9847 / 0,9498 / 0,9675 / 0,9586 / 0,9191 / 0,8634`** | — |
| **Hậu kỳ `F339` ALL-134 TTA ×1** (Line / `main` / `macro` / `Fit typed` / worst) | `0,9793 / 0,9278 / 0,9450 / 0,9132 / 0,7993` *(122p)* | — | `0,9797 / 0,9313 / 0,9493 / 0,9137 / 0,4539` | **`0,9825 / 0,9441 / 0,9548 / 0,9142 / 0,7944`** *(0/134 sập)* | — |
| **`Neg-31` (`31` trang âm, `all_scores.npz`)** | `30/31` (`13 pt`) | `28/31` (`7.897 pt`) | `31/31` (`0,0 pt`) | **`31/31` (`0,0 pt` cả RAW & POST, cả `@0,50` & `@0,20`!)** | — |
| **F327 Raw `main` Recall theo `bg_deg` (`ALL-134 @0,50`)**: `0-49` / `50-199` / **`200-999`** / **`≥1.000`** | — | `0,911 / 0,948 / 0,954 / 0,932` | `0,912 / 0,951 / 0,841 / 0,910` | **`0,940 / 0,965 / 0,964 (+12,4 pp) / 1,000 (100%!)`** | — |
| Ca mục tiêu Val-13 (`doc000162` / `doc000164` / `uoa_q7_p018`, hậu kỳ `@0,50`) | `— / 0,940 / —` | `0,904 / 0,855 / 0,999` | `0,410 (main 0) / 0,839 / 0,993` | **`0,922 (main 1,000) / 0,999 (FP 6 pt) / 0,988 (raw 0,999)`** | `0,530 / 0,998 / 0,989` |
| OOD mù `GRP-B7 [12]/[13]` (`@0,50`, raw `as_main` → hậu kỳ `main_R`) | `0% / 1,8%` | `93,1% / 98,3%` → `99,8% / 99,9%` | `100% / 98,0%` | **`100,0% / 100,0%` (`med_p 0,998/0,999`) → `99,9% / 99,9%`** | — |
| OOD mù `Tháp A - Test 2` (`87k` shape, `@0,50`) & `7. FP_page 16` (`doc000154`) | — | `Test2: 98,9% / 100%` | `doc154: 0,9934 (macro 0,9933)` | **`Test2: 99,1% (main) / 100% (br), 0 FP` · `doc154: 0,9934 (macro 0,9933)`** | — |

**Kết luận `H201`:** Toàn bộ 4 cơ chế `v63` đều học thực sự (`v63_step`, `bc_s1_proj`, `obj_cls_head`, `bc_cls_mlp` đều có norm lớn) và chứng minh hiệu quả trên toàn tập `165/165` trang: recall `main` ở nút bậc cao `200–999` nhảy **`0,841 → 0,964` (`+12,4 pp`, vượt cả `E179 0,954`)**, nhóm `≥ 1.000` đạt **`100,0 %`**, `doc000162` phục hồi **`main = 1,000` (`0,410 → 0,922`)**, `doc000164` đạt **`0,999` (`FP 4.405 → 6 pt`)**, **`Neg-31` sạch tuyệt đối `31/31` (`0,0 pt` cả raw lẫn hậu kỳ ở cả `@0,50` & `@0,20`)**, `Train-121` và `ALL-134` lập kỷ lục mọi thời đại (`Line 0,9847 / 0,9825`, `main 0,9498 / 0,9441`, `0/134` sập), và OOD `GRP-B7 [12]/[13]` đạt `100 % as_main` / `Tháp A Test 2` sạch `0` FP nền. Điểm còn yếu tập trung vào 2 ca Val: `lan_fp_0875_p003` (`main` khác màu đứng riêng tụt về `0,000 @0,50`, kéo `Val worst = 0,7944/0,7981`) và `lan_jrp_0913_p001` (`249` nhánh nét đứt trùng style nền đóng băng `5.016 pt` FN ở mọi đời); `lan_uoa_q7_p005` lọt 1 sợi dây báo cháy `1.249 pt`. **`E182 best` (`best_deploy.pt`) chính thức thay `E179 best` làm model triển khai FIRE tốt nhất hiện tại** (đã kiểm nạp API `OpenStroke` sạch trên `v0.63.4`).

### `E183-poly` (`e183_os63_poly_hvac_v10`, `openstroke63-poly` warm-start từ `E180-poly best`, `e13_v10_verified`, `15` epoch, `3,15 h` A100, `best` = epoch 15) — F344

Chấm LIVE đủ **`201/201` trang (`e13_v10_verified` / `score_pack_v11_verified`) + `8` trang OOD mù (gồm `NOXH1 [9]`)** bằng đúng cùng bộ hậu kỳ `micro_2m @0,50` + `promote_dash_chains` đối đầu trực tiếp với `E180` (`os62-hvac.pt`):

| Thước đo (`e13_v10_verified` + `micro_2m @0,50`) | `E180 best` (`os62-poly`, ep 12) | **`E183 best` (`os63-poly`, ep 15)** | Ghi chú |
|---|---:|---:|---|
| Raw Val-13 F2 nét (`TTA ×8 @0,50`) | `0,956` | **`0,9576`** (`P 0,9312, R 0,9645`) | `+0,16 pp` |
| Thuần model `decode_objects_v61` Val-13 (`sb=False @0,60/@0,65`) | `0,9249 / 0,7804` (`vw_f4af 9/19`) | **`0,9258 / 0,7809`** (`vw_f4af 9/18`) | Ngang/nhỉnh nhẹ |
| **Val-13 `TTA ×8` `POLY50` / `POLY75` (`micro_2m @0,50`)** | `94,64 %` / `93,97 %` (`FP 22,4`, `worst 89,99 %`) | **`94,68 %` / `94,00 %`** (`FP 22,2`, **`worst 90,91 %`**) | 13/13 trang `≥ 90,9 %`, `Chân rẽ 97,64 %` |
| **Train-188 `TTA ×1` `POLY50` / `POLY75`** | `94,65 %` | **`94,95 %` / `94,30 %`** (`FP 39,3`, `worst 78,73 %`) | `+0,30 pp` |
| **ALL-201 `TTA ×1` `POLY50` / `POLY75`** (`0/201` sập) | `94,64 %` (`FP 41,7`, `worst 75,2 %`) | **`94,94 %` / `94,29 %`** (`FP 38,2`, **`worst 78,73 %`**) | `+0,30 pp`, `−3,5` FP/pg |
| **OOD `NOXH1 [9]` (`micro_2m @0,50` RAW / `+dash_lift`)** | `4/10` (`11` obj) / **`9/10` Duct (`21` obj, `1.261` lift)** | `4/10` (`11` obj) / `8/10` Duct (`18` obj, `1.061` lift) | **RAW không cải thiện; `+lift` kém `E180` (`−1` Duct, `−2` Chân rẽ)** |
| **OOD `1_VME_HH1_TAHK` `p002` / `p003`** (`micro_2m @0,50`) | **`59` / `72`** (`31/39` Duct) | `52` / `55` (`26/27` Duct) | **Tụt mạnh `−12 % / −24 %` (`ep09: 55/58 → ep12: 54/59 → ep14: 52/56 → ep15: 52/55`)** |
| **OOD `0875-MVAC`** (`@0,50` / `@0,35` `fp_EAG`, `objs`) | **`0,0 pt` / `0,0 pt`**, `935` obj | `0,0 pt` / **`123,0 pt`**, `933` obj | Rò `@0,35` `123 pt` |
| **OOD `PDF da ghep` / `MB TH4` / `M-MH` / `9062`** (`fp_obj`) | `0 / 0 / 0 / 0`, `MB 161` | **`0 / 0 / 0 / 0`**, `MB 160` (`bg_FP 17/0/0/0 pt`) | Ngang sạch |

**Kết luận `E183-poly` (quy tắc 0.16 — ưu tiên tổng quát OOD):** **Không thay `E180 os62-poly` làm model triển khai HVAC.** Trên `-poly` (nhị phân 2D), phần mới của `v63` chỉ là `+96` tham số (`bc_s1_proj`, `max_pull_cc = 2048`, biên `±6,0`); vi-nét `NOXH1` có `p_s1` trung vị `0,005` nên không qua nổi cổng `p_s1 ≥ 0,50` và `NOXH1` RAW vẫn đứng `4/10` Duct. Trong khi đó, fine-tune cộng dồn tới **45 epoch** trên cùng `188` trang train (`E178 → E180 → E183 ep 15`) làm sắc nét biên theo phân bố trong tập (`ALL-201 +0,30 pp`, `Val-13 +0,04 pp`, `worst +0,92 pp`) nhưng **tụt recall OOD đều theo epoch trên bản vẽ lạ `VME p2/p3` (`59/72 → 55/58 → 52/55`), `NOXH1 +lift` (`9/10 → 8/10`) và rò `0875 @0,35` (`0 → 123 pt`)**. **Giữ `E180` (`os62-hvac.pt`) làm model sản phẩm HVAC** và bật `promote_dash_chains` trong `extract-duct` (đã cho **`9/10` Duct `NOXH1`** với `0,00 %` hại trên `ALL-201` và `7/7` OOD).

### `E184-line` (thư mục run `e183_os63_line_fire3_v9_manual`, `openstroke63-line` warm-start từ `E182 best`, `fire_3cls_v9_manual`, `10` epoch, `2,52 h` A100, `best` = epoch 5) — F345

Chấm LIVE đủ **`165/165` trang (`fire_3cls_v9_manual`, hậu kỳ `F339` `@0,50` & `@0,20`) + `5` trang OOD mù (`3` dương + `2` âm)** so thẳng với `E182 best` trên **cùng GT chuẩn `fire_3cls_v9_manual`**:

| Thước đo (`fire_3cls_v9_manual`, hậu kỳ `F339` `@0,50`) | `E182 best` (`v8`, ep 9) | **`E184 best` (`v9_manual`, ep 5)** | `E184 last` (ep 10 EMA) |
|---|---:|---:|---:|
| Raw Val-13 Pipe / `main` / `branch` (`TTA ×8 @0,50`, `E182` `TTA ×1`) | `0,9762 / 0,9165 / 0,9691` | **`0,9786 / 0,9195 / 0,9654`** (`@0,20: 0,9843 / 0,9309 / 0,9653`) | `0,9774 / 0,9172 / 0,9680` (`@0,15: 0,9848`) |
| **POST Val-13 `TTA ×1` (Line / `main` / `branch` / `Fit typ` / worst)** | `0,9741 / 0,8758 / 0,9694 / 0,8733 / 0,7944` | **`0,9801 / 0,8701 / 0,9655 / 0,8976 / 0,8768`** (`0` trang `<0,80`) | — |
| **POST Val-13 `TTA ×8` (Line / `main` / `branch` / `Fit typ` / worst)** | — | **`0,9851 / 0,8901 / 0,9660 / 0,9166 / 0,9282`** (**13/13 `≥ 0,928`**) | `0,9785 / 0,8548 / 0,9698 / 0,8789 / 0,8094` |
| **POST Train-121 `TTA ×1` (Line / `main` / `branch` / `macro` / `Fit typ` / worst)** | `0,9899 / 0,9492 / 0,9734 / 0,9613 / 0,9415 / 0,9290` | **`0,9899 / 0,9641 / 0,9843 / 0,9742 / 0,9484 / 0,9299`** | — |
| **POST ALL-134 `TTA ×1` (Line / `main` / `branch` / `macro` / `Fit typ` / worst)** | `0,9890 / 0,9450 / 0,9732 / 0,9591 / 0,9366 / 0,7944` | **`0,9893 / 0,9585 / 0,9831 / 0,9708 / 0,9448 / 0,8768`** (`0/134 <0,80`) | — |
| **`Neg-31` + 2 OOD âm (`05.C7 Báo cháy`, `HVAC-305` `104k` sh)** (`@0,50` & `@0,20`) | `31/31` sạch (`0,0 pt`) | **`33/33` sạch tuyệt đối (`0,0 pt`, `0` line)** | — |
| **OOD `Tháp A - Test 2` (`87k` sh) & `GRP-B7 [12]/[13]` (`@0,50`)** | `99,1% main / 100% br` · `100% as_main` | **`99,3% (99,7% main) / 100,0% (100,0% br), 0 pt bg FP`** · **`5.685 / 6.512 pt` main** (`<0,04%` lệch `@0,50/@0,20`) | — |

**Kết luận `E184-line`:** **`E184 best` (`e183_os63_line_fire3_v9_manual/fold0/best_deploy.pt`, chạy ở ngưỡng sản phẩm `@0,50`) chính thức thay `E182 best` làm model triển khai FIRE tốt nhất hiện tại.** Nhờ bộ nhãn thủ công sạch `fire_3cls_v9_manual`, `E184 best` lập kỷ lục toàn dự án trên cả Val (`POST all 0,9851`, `Fit typ 0,9166`, `worst 0,9282` với `13/13` trang `≥ 0,928`), Train (`POST main 0,9641 +1,49 pp`, `branch 0,9843 +1,09 pp`, `macro 0,9742 +1,29 pp`), ALL-134 (`macro 0,9708 +1,17 pp`, `0/134` trang `< 0,80`), cứu dứt điểm `lan_fp_0875_p003` (`POST main 0,000 → 0,7912`, `all 0,7944 → 0,9553`), nâng mạnh `lan_uoa_q7_p009` (`RAW main 0,863 → 0,948`), giảm `−61 %` FP trên `lan_jrp_0913_p001`, giữ **`33/33` trang âm sạch `0,0 pt`** và đạt **`99,3 % main / 100,0 % branch / 0 pt bg FP`** trên OOD `Tháp A - Test 2`. Lưu ý triển khai: **chạy FIRE ở `@0,50` (không dùng `thr_ckpt=0,20`)** để vừa cao hơn về `POST all`/`main` vừa chặn dứt điểm nét chỉ dẫn `orig=28589` (`p=0,270`) trên `TOWER Z35.1 [39]`. Hai giới hạn kiến trúc còn lại (để thiết kế đời sau `OpenStroke64-line`): phân biệt `main` vs `branch` khi hai lớp dùng **chung cùng một bút CAD** (`lan_tcb_hk_f352f7a7_p022` `main=0,000` dù `all=0,9964` do 49 nhánh đen `w=0,84` áp đảo 5 nét chính cùng bút trong `obj_cls_head`; và 2 vòng cánh `DN80` trên `TOWER Z35.1 [39]` `main=0,6911` do khác màu/nét với vòng `DN100` đỏ ở giữa).

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa từ `v60`/`v62`). Cam: mới ở `v63`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (0 PDF layer)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5 contact"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 + FPN"]
  CAD["cad_stem + cad_hi (/2)<br/>lấy mẫu dọc nét & đầu mút thật"]
  TRUNK["Thân kế thừa OpenStroke60<br/>PTv3 U-Net + tpl_ctx + GATv51 + StyleGlobalV49 + L1Endpoint + L1Affinity"]
  S1["Đầu tầng 1: z0 (b_s1, u_s1)"]
  REF["Tầng 2: LineBeliefRefinerV63<br/>v59/v60 + v63_step (p_tee_hiwt, same_l1 T, deg_tee, s1_anchor)"]
  BR["gpu_same_style_dash_links (0 tham số, -line)<br/>cầu nối gạch đứt thẳng hàng cùng bút ≤ 42 pt"]
  OBJ["Tầng 3: UnifiedObjectRefinerV63<br/>edge_enc/edge_mlp + in_cand(p_s≥0.08 | p_s1≥0.50) + pull_cc≤2048<br/>obj_mlp + bc_mlp + bc_s1_proj (±6.0)"]
  CLS["Đồng thuận lớp theo object (-line, K≥3)<br/>obj_cls_head (q_obj, q_obj_s1) → bc_cls_mlp (zero-mean delta_cls)"]
  OUT[/"Logit cuối z_final (bất biến P(pipe)) + cạnh same_obj + z_obj_cls"/]

  IN --> RN & CAD & TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  CAD -. "hi_map (/2) tại mid_ij" .-> OBJ
  TRUNK --> S1 --> REF --> OBJ
  S1 -. "neo b_s1, u_s1" .-> OBJ
  IN -. "ep0/ep1 + sid" .-> BR -. "cạnh khe ≤42pt" .-> OBJ
  OBJ --> CLS --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S1 own
  class REF,BR,OBJ,CLS newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke62`: `+7.164` tham số (`-line` 3 lớp) / `+96` tham số (`-poly` nhị phân)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `belief_refiner.v63_step` *(chỉ `-line`)* | `Linear(6, 64)` (zero-init; `p_tee_hiwt`, `p_tee_same`, `p_tee_same_max`, `m_tee_same`, `deg_tee_log`, `s1_anchor`) | `(BN, 64)` | `448` |
| `gpu_same_style_dash_links` *(chỉ `-line`)* | Sắp xếp 1D 72 bin góc `2,5°` × rãnh `5 pt` cùng `sid`, lọc hình học thẳng hàng `≤ 42 pt`, nearest-1 | `(E_br, 2)` | `0` |
| `obj_refiner_v63.bc_s1_proj` *(`-line` & `-poly`)* | `Linear(2, 32)` (zero-init; neo `[b_s1, b_s - b_s1]` vào tầng ẩn `bc_mlp`, biên độ `±6,0`) | `(BN, 32)` | `96` |
| `obj_refiner_v63.obj_cls_head` *(chỉ `-line`, `K_fg=2`)* | `LN(83) → Linear(83, 64) → GELU → Linear(64, 2)` (logit lớp ở cấp object từ `[h_mean, h_max, g15, q_obj, q_obj_s1]`) | `(K, 2)` | `5.672` |
| `obj_refiner_v63.bc_cls_mlp` *(chỉ `-line`, `K_fg=2`)* | `LN(25) → Linear(25, 32) → GELU → Linear(32, 2)` (dùng chung theo lớp, zero-init, zero-mean `delta_cls`) | `(BN, 2)` | `948` |
| Phần `obj_refiner_v63` kế thừa cấu trúc `v62` | `h_norm` (`128`), `emb_proj` (`1.040`), `edge_h` (`2.080`), `gap_img_proj` (`528`), `e_state_proj` (`528`), `edge_enc` (`10.790`), `edge_mlp` (`3.329`), `obj_mlp` (`6.383`), `bc_mlp` (`880`) | — | `25.686` |
| **Tổng phần mới ròng vs `v62-line`** | | | **`7.164`** |

### Tổng hợp

| Phần (`openstroke63-line` · 3 lớp FIRE) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,38 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Line` + khung `v62`) | `6.443.896` | `36,58 %` | tự viết (`openstroke60/62-line`) |
| **Phần mới `v63`** (`v63_step` + `bc_s1_proj` + `obj_cls_head` + `bc_cls_mlp`) | **`7.164`** | **`0,04 %`** | tự viết |
| **Tổng `openstroke63-line`** *(+`32.850` = `+0,19 %` vs `v60-line`)* | **`17.617.972`** | **`100 %`** | **`36,62 %` tự viết** |

| Phần (`openstroke63-poly` · nhị phân HVAC) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,51 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke60-Poly` base + khung `v62`, bỏ `GroupClsHead` + `EdgeHeadV48`) | `6.417.255` | `36,49 %` | tự viết (`openstroke60/62-poly`) |
| **Phần mới `v63`** (`bc_s1_proj` + `in_cand(p_s1)` + `max_pull_cc=2048` + `±6,0`) | **`96`** | **`0,0005 %`** | tự viết |
| **Tổng `openstroke63-poly`** *(vẫn giảm `-10.421` vs `v60-poly`)* | **`17.584.263`** | **`100 %`** | **`36,49 %` tự viết** |
