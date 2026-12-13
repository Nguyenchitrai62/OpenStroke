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

Chưa chạy trên GPU (chờ user upload `datasets/openstroke_fire3_v8_data.zip` và chạy lệnh mục 5 trên Colab).

| | Kỳ vọng | Kết quả |
|---|---|---|
| Raw Val-13 TTA ×8 (Pipe / `main` / `branch`) | `≥ 0,965` / `≥ 0,935` / `≥ 0,940` | chưa chạy |
| Hậu kỳ Val-13 @0,50 (Line F2 / `main` / worst) | `≥ 0,963` / `≥ 0,950` / `≥ 0,860` | chưa chạy |
| Hậu kỳ Train-121 @0,50 (Line F2 / `main`) | `≥ 0,982` / `≥ 0,935` | chưa chạy |
| `Neg-31` @0,50 | `≥ 30/31` (`≤ 20 pt`) | chưa chạy |
| OOD `GRP-B7 [12]/[13]` main | `≥ 98 % / ≥ 98 %` | chưa chạy |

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
