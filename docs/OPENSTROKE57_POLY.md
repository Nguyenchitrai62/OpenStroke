# OpenStroke57-Poly: OpenStroke56-Poly + nối lại gradient thân + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp (`CongruentTemplateContext`)

Sổ cái: F293 (tách gradient thân), F296 (cạnh ngắn), F299 (`FULL`), F300 (A/B mù 0875 `EAG`), **F301** (probe giải phẫu lỗi + mẫu CAD lặp + thiết kế). Giả thuyết: **H192** (`E172`).
Code:
- `openstroke/models/openstroke57.py`: `ImageBranchV57`, `live_congruent_template_ids`, `CongruentTemplateContext`, `directed_junction_geometry_v57`, `Layer1BeliefRefinerV57`, `OpenStroke57`.
- `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/gpu.py`, `openstroke/__init__.py` (`0.57.1`).

Test: `tests/test_os57.py` (7 test). Model: `model=openstroke57-poly` *(bí danh cũ: `openstroke57`)*.
Ký hiệu: Val13 (5 GT + 8 Viewer), `POLY50`, `FULL` theo `docs/PRODUCT_EVALUATION.md` (F299); OOD mức object theo `tools/eval_ood_objects.py` (F297).

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| Val13 `FULL` (1.280 object GT ≥ 2 nét): E169 `@0,5` so với Oracle | `0,705` so với **`0,863`** (lệch model sót nét `225 / 1.280 = 17,6 %`; hậu kỳ `152 / 1.280 = 11,9 %`; `Oracle POLY50 = 0,9373`) | F299, F301 |
| 107 ca Oracle "vỡ Duct" trong hậu kỳ | `100 / 107` đã có `gt_poly_iou ≥ 0,75` (`0,98–1,00`, chỉ là cạnh vách chung gán sang Duct kề trong `assign_objects`), chỉ `3 / 1.280` là vỡ đa giác thật → nút thắt nằm ở **model**, không phải hậu kỳ | F301 |
| Đường gradient loss chính trong v51–v56 | `Layer1BeliefRefiner._apply_belief_masking` mang `@torch.no_grad()` → tách `b_in` khỏi `z0` trên **mọi token** (kể cả token không bị che). `main_loss(logits)` và `closure_loss(logits)` không truyền gradient về thân 17,5M (`close_loss` nhảy `0,189` ở E155 → `0,71–0,80` ở E166/E169/E170). v56 còn cộng chồng `closure=0,5` + `oc=0,25` trên `logits` | F293, F301 |
| Giải phẫu `603` nét bị sót của object thiếu cạnh (Val13 E169 `@0,50`) | `86,2 %` là cạnh ngắn, chiều dài trung vị **`3,8 pt`** (nét hở `2,86 pt`, hình kín `5,28 pt`) — **nhỏ hơn 1 ô FPN `/4` (`~4,7–6,6 pt/ô`)**; `71,1 %` có 2/2 đầu chạm nét đã chọn `≤ 2,5 pt`; `62,2 %` khác kiểu nét; `74,3 %` có `p < 0,10` | F296, F301 |
| Khóa hình kín trong `openstroke52.py:99` | `32,7 %` (`197 / 603`) nét bị sót là **hình kín** (`L_med = 5,28 pt`, `bmin = 0,24 pt`, bích/cổ ống). **`174 / 197 (88,3 %)`** có liên kết `g3 + contact(2,5 pt)` trực tiếp tới nét đã chọn, nhưng `free = closed_ends <= 0.5` khóa khỏi `chan_a` VÀ gán `chan_t = ~chan_a = False` khi ống chạm vào → nhận **0 tin nhắn belief** ở mọi kênh | F301 |
| A/B mù trên OOD (user chấm 87 câu / 7 trang) | `E169 @0,5` thua `E166 @0,7` rõ trên `0875` (`4–18`, `p = 0,004`) do dựng object trên hộp lưới `EAG` cạnh thiết bị (`19` so với `9` object; nét thừa `4.744 pt`); thắng trên `MB TH4` (`5–0`) & `VME p2` (`6–2`) | F300 |
| Giải phẫu nhiễu OOD (`0875 EAG`, `PDF da ghep ke vach`) & Val13 FP | Cả `0875 EAG` (`752` shape, `6,74 × 0,20 pt`, `nseg 3–5`) và `ke vach` (`3.028` shape, `3,36 × 9,12 pt`, `nseg 5`) đều là **hình kín lặp lại** (probe lọc đoạn thẳng hở song song cho `0,000` và `0,004` → bác bỏ hướng đoạn thẳng hở). Val13 FP `@0,50`: `61,2 %` chiều dài là hộp/vòng kín | F301 |
| Tín hiệu **Mẫu CAD lặp đồng dạng** (`(live_style, log_len, bmax, bmin, log_nseg, closed, curved)`, bất biến 8 phép đối xứng + đảo chiều, 0 layer PDF) | `0875 EAG`: **`100,0 %`** chiều dài nằm trong mẫu thuần nền (`cnt ≥ 5`, `duct_share = 0,0000`, `0,0000` đụng ống); `PDF da ghep ke vach`: **`93,8 %`** trong mẫu thuần nền (`duct_share = 0,0000`, `0,0000` đụng ống); Val13 `cnt ≥ 8`: `FP = 0,343` so với `TRUE = 0,124` (`2,8×`) | F301 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Thay đổi gộp 4 cơ chế bổ trợ trực tiếp cho hai điểm nghẽn chính (sót cạnh ngắn/hình kín và nhiễu mẫu CAD lặp) trên cùng bộ dữ liệu `e13_v7_clean` + cache `g5c1` (không dựng lại data). Từng cơ chế có cờ riêng để ablation sau nếu cần (`grad_belief_v57=false`, `img_hi_v57=false`, `closed_contact_v57=false`, `tpl_ctx_v57=false`).

| Bài học | Cơ chế v57 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Loss chính và `closure` trên `logits` bị cắt gradient khỏi thân 17,5M (F293); E171 ep 1–5 (`0,5*close + 0,25*oc(z) + 0,25*oc(z0)` ở `tau=0,5`) kéo dương quá mạnh làm `s1_loss` tăng `+29%` (`0,145 → 0,187`), tụt `P` xuống `0,787` và tụt `F2` (`0,933` vs E169 `0,954`) | **`Layer1BeliefRefinerV57`** (`grad_belief_v57`): sinh mask che/gai giả trong `with torch.no_grad():`, nhưng ghép `b_in = where(masked, fake, b0)` **giữ nguyên gradient** trên mọi token không bị che (0 rò gradient từ logit giả). Preset đặt `closure=0,0` + `obj_complete=True` với trọng số an toàn **`0,10` cuối + `0,05` stage-1 ở `tau=1,0`** (tỉ lệ `0,15 / 1,35 = 11%` so với `71%` của E171) | Thân + refiner học đồng bộ không tụt Precision; recall cạnh ngắn và `FULL` tăng rõ | `FULL` không vượt E169 (`0,705`) hoặc recall cạnh ngắn `< 0,74` |
| 86,2 % cạnh sót dài trung vị `3,8 pt` (< 1 ô FPN `/4`), nan lưới `0875 EAG` dày `0,20 pt` | **`ImageBranchV57`** (`img_hi_v57`, kế thừa `ImageBranchV51`): thêm nhánh ảnh nhẹ stride-2 `cad_hi` (`[ink, w, f, c]` → `/2`, `+8.216` tham số, `proj_hi_out` + `proj_hi_ep` khởi tạo 0) lấy mẫu dọc polyline và tại **đầu mút thật `exact_endpoints_from_pts`** | Phân giải nét ngắn `2–5 pt` và nan lưới mảnh rõ gấp 2× tuyến tính (4× diện tích); tăng recall cạnh ngắn và phân biệt hộp nan lưới | Recall cạnh ngắn không hơn E171 hoặc giảm trên nét ngắn |
| 32,7 % nét sót là hình kín (`88,3 %` có cạnh chạm nét đã chọn) bị khóa 0 tin nhắn ở v52–v56 | **`directed_junction_geometry_v57`** (`closed_contact_v57`): mở hình kín có tiếp xúc vật lý (`kind & 19` hoặc `≤ 2,5 pt`) vào `chan_a` qua khe hai nửa chu vi đối xứng (`pts[:P//2]` ↔ `pts[P//2:]`, bất biến đảo chiều và 8 phép đối xứng) | Cứu bích/cổ ống hình kín nối với thành ống đã chọn (hỗ trợ `FULL` tăng) mà không lan qua cạnh cắt chéo (`kind=4`) hay thứ tự vẽ (`kind=32`) | Object thiếu cạnh kín không giảm hoặc FP hình kín tăng |
| 100 % `0875 EAG` và 93,8 % `ke vach` nằm trong mẫu CAD đồng dạng thuần nền; thân không thấy nhóm lặp đồng dạng | **`CongruentTemplateContext`** (`tpl_ctx_v57`, khởi tạo 0 ở `_after_trunk`, `+21.632` tham số): nhóm đồng bộ trên GPU bằng `live_congruent_template_ids` (0 layer PDF, 0 sync), gộp **Leave-One-Out mean** + max + 6D hình học bất biến đối xứng/SO(2) (`log_cnt`, `cnt_share`, `len_share`, `log_span_max/min`, `log_rms_radius`), cổng theo ngữ cảnh từng nét, dropout `tpl_drop_p=0,25` khi train | Hộp lưới `EAG` đặt cạnh ống nghe ngữ cảnh của 40+ bản sao `EAG` nền ở chỗ khác trên trang → dập mạnh FP `0875 EAG` và `ke vach` ở ngưỡng `0,50` mà không giảm recall ống thật | Object thừa OOD trên `0875` (`> 12` object hoặc `≥ E169`) hoặc `PDF da ghep` không giảm rõ |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên thân `OpenStroke48`/`OpenStroke51` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; 0 PyMuPDF). Toàn bộ 4 cơ chế mới tự viết thuần PyTorch, không thêm phụ thuộc ngoài, 0 PDF OCG layer (`no_layers=True`, `feature_drop=layer_stats`), đầu vào không mất thông tin (`ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `OpenStroke48` (`E155`): `17.514.562`
  - `OpenStroke54` / `OpenStroke56`: `17.563.677`
  - **`OpenStroke57`**: **`17.593.525`** (**`+29.848` = `+0,17 %`** so với v54/v56: `img.cad_hi` `1.944`, `img.proj_hi_out` `2.112`, `img.proj_hi_ep` `4.160`, `tpl_ctx` `21.632`; tổng `+78.963` = `+0,45 %` so với `E155`).
- **Khởi tạo bước 0:** toàn bộ phép chiếu ra mới khởi tạo 0 → đã kiểm `max|diff| < 1e-5` trực tiếp khi nạp `E155/fold0/best.pt` thật (`tests/test_os57.py::test_real_e155_step0_parity_if_present`). Nạp thẳng được checkpoint `v48`, `v49`, `v54`, `v56` với `new_heads=True`. Các tham số mới nhận `lr_scale = 2,0` trong `trainer.param_groups`.
- **Chi phí:**
  - Đo thật trên CPU (cửa sổ 2.048 nét, `img_max_px=512`, `OMP_NUM_THREADS=1`): `v54 = 1,117 s`, `v57 = 1,164 s` (**`+4,2 %`**).
  - Dự kiến GPU (A100 80 GB, 15 epoch, `grad_ckpt_on` bật sẵn trên cả `tpl_ctx`): ~`1,45–1,60 h` và ~`40–45 GB` VRAM (dự kiến, chưa có log GPU).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean` (cache `g5c1`), preset `openstroke57`. Đối chứng chính: **E169** (`v54`, best `@0,50` và product `@0,60`) và **E166** (`v51`, best `@0,70`). Chấm Val13 bằng `tools/eval_product.py` (TTA ×8 và `epochs/` TTA ×1) + `research/probes/short_member_probe.py`; chấm OOD mức object bằng `tools/eval_ood_objects.py` (F297, F300).

| Thước đo | E166 (`@0,70`) | E169 (`@0,50` best / prod) | **Kỳ vọng E172 (v57)** |
|---|---:|---:|---:|
| Val13 `FULL` (đủ ≥ 95 % nét trong 1 object) | 0,679 | 0,705 *(best @0,5)* | **≥ 0,740** |
| Recall cạnh ngắn Val13 `@0,50` | — | 0,690 *(last)* | **≥ 0,770** |
| Object thiếu cạnh Val13 `@0,95` | 0,105 | 0,104 | **≤ 0,088** |
| `POLY50` Val13 (chọn theo hậu kỳ) | 0,9133 | 0,9097 *(last)* / 0,9089 *(prod)* | **≥ 0,912** |
| F2 nét Val13 (TTA ×8, ngưỡng tốt nhất) | 0,9543 | 0,957 | **≥ 0,956** |
| OOD `0875` object thừa (hộp lưới `EAG` cạnh thiết bị, F300) | 9 obj / 446 pt | 19–20 obj / 774–801 pt | **≤ 10 obj** (`≤ 480 pt`) ở ngưỡng chọn |
| OOD `PDF da ghep` object thừa (vạch ô đỗ xe) | 2 obj / 1.336 pt | 3–5 obj / 1.375–2.997 pt | **≤ 2 obj** (`≤ 1.400 pt`) |
| OOD `duct_R` (0875 / PDF ghép) | 0,65 / 0,425 | 0,65 / 0,446 | giảm `≤ 0,015` so với E169 |

- **Đạt H192:** `Val13 FULL ≥ 0,735` **và** recall cạnh ngắn `≥ 0,76` **và** `POLY50 ≥ 0,910` **và** OOD `0875` object thừa `≤ 11` **và** OOD `PDF da ghep` object thừa `≤ 3` (không tụt `duct_R > 0,02`).
- **Bác bỏ:** `Val13 FULL ≤ 0,705` (không hơn E169), HOẶC recall cạnh ngắn `< 0,72`, HOẶC `POLY50 < 0,905`, HOẶC OOD `0875` object thừa `≥ 19` (không giảm lỗi F300), HOẶC `F2 nét < 0,950`.

Không nới tiêu chí sau khi có số. Nếu đạt H192, bước tiếp theo là A/B mù trên 7 trang OOD (`tools/ood_ab_review.py`) so trực tiếp với E166 và E169.

## 5. Lệnh

Cài lại gói từ `main` để nhận `openstroke57` (`0.57.1`):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke57 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke57_HVAC \
  name=e172_os57_hvac_tpl_hi2
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke57 ... (new: ..., obj_complete, grad_belief_v57, img_hi_v57, closed_contact_v57, tpl_ctx_v57)`.
- Cột loss có `oc` (và **không** có cột `close` vì `closure=0.0` tránh tính trùng).
- Epoch 1 có `GPU_mem` ổn định (~40–45 GB với `grad_ckpt_on`) và không NaN/Inf.

## 6. Kết quả thật

**`E172` (`F:\Downloads\e172_os57_hvac_tpl_hi22`, `OpenStroke57 v0.57.1`, full `15` epoch, `1,49 h` RTX PRO 6000, `best_ep = 10`, F302–F303):**

| Thước đo (Raw Val13 + Object cuối trên `Train-188 + Val-13 + OOD7`) | `E169` (`v54 @0,50`) | **`E172` (`v57.1 best @0,45 / prod`)** | Đạt / Bác bỏ (`H192`) |
|---|---:|---:|---|
| F2 nét raw Val13 (TTA ×8, ngưỡng tốt nhất) | `0,959` (`@0,70`) | **`0,957`** *(`@0,20`; `ep10 0,958 @0,05`)* | Đạt (`≥ 0,956`) |
| **Val13 LIVE `POLY50`** *(hậu kỳ mới nhất, ngưỡng công bằng)* | `91,34%` *(`ep14 @0,80`)* | **`92,16%`** *(`best @0,45`: `GT5 95,00%` / `VW8 90,07%`, **`POLY75 90,96%`**, chỉ **`347 FP`** — kỷ lục Val13)* | Đạt (`≥ 0,910`, vượt nhiễu `P = 0,94–0,97` F303) |
| Val13 `FULL` (`1.280` object GT `≥ 2` nét) | `0,705` | **`0,645`** *(F303; `63,20%` hậu kỳ mới nhất)* | **Bác bỏ (`≤ 0,705`)** |
| Recall cạnh ngắn Val13 `@0,50` | `0,703` *(best)* / `0,690` *(last)* | **`0,564`** *(tụt từ `0,577` ep8 → `0,556` ep14)* | **Bác bỏ (`< 0,72`)** |
| OOD `0875` object thừa (`EAG` + `SMOKE`) / `duct_R` | `20 fp` (`EAG 518 pt`) / `0,655` | **`3 fp` (`283 pt SMOKE`, `EAG = 0 pt!!`)** / `0,626` *(`ep12 @0,25: 0,632`)* | Đạt vượt trội (`≤ 10 fp`, `EAG = 0 pt` ngay ở `@0,15`) |
| OOD `PDF da ghep` object thừa (`ke vach`) / `duct_R` | `5 fp` / `0,446` | `4 fp` (`2.675 pt`) / **`0,368–0,377`** | Tụt `duct_R` (`-0,069`) |
| OOD `VME p2 / p3` (mượn nét) & `M-MH` / `9062` / `MB TH4` | `57 / 51`, `M-MH R 0,306` | **`51 / 44`** (`ep12`), `M-MH 0 fp / R 0,264`, `9062 / MB TH4 = 0 fp` | Recall OOD giảm so với `E169` |
| **Toàn tập `ALL-201` Oracle GT (`80.792` obj, hậu kỳ mới nhất)** | — | **`POLY50 96,01%`** (`Train-188: 96,11%` [`GT-Tr 97,14%` / `VW-Tr 96,05%`]; `Val-13 Oracle: 93,83%` [`GT-Val 95,24%` / `VW-Val 92,78%`]) | Mốc trần hậu kỳ toàn tập |

- **Kết luận H192 theo tiêu chí ghi trước:** lập kỷ lục mới về `POLY50` (`92,16%`), `POLY75` (`90,96%`), sạch FP Val13 (`347 FP`, `-44%` F303) và triệt tiêu hoàn toàn `0875 EAG` (`0 pt` ngay ở `@0,15`), nhưng **bác bỏ ở tiêu chí `Val13 FULL` (`0,645 < 0,705`) và recall cạnh ngắn (`0,564 < 0,72`)**.
- **Chẩn đoán nhân quả cho `v58` (F302–F303):**
  1. Riêng thân `E172 Z0_ONLY` thắng `E169 Z0_ONLY` trên mọi trang OOD (`VME p2 +173 pt`, `VME p3 +67 pt`, `0875 +0,013 R`, `EAG = 0 pt`), và `tpl_ctx` cải thiện cả `P` lẫn `short`.
  2. Tuy nhiên: (a) che bất đối xứng trong `Layer1BeliefRefinerV57` + không hãm trần `z0` đẩy `91,7–97,5%` nét ống OOD xuống `z0 < -4,5` ngoài dải `fake_neg` nên refiner không chịu cứu (`VME 51/44`, `PDF ghép R 0,377`); (b) hạ 5× `closure 0,50 → oc_final 0,10` làm tụt `short_recall` và `FULL`. Dẫn trực tiếp sang `OpenStroke58` ([OPENSTROKE58_POLY.md](OPENSTROKE58_POLY.md)).

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình HVAC chuẩn (`dims=(64,96,128,192,256)`, `1` lớp + `edge_head` + `group_head`, `N ≤ 65.536`). Toàn bộ phần nền kế thừa từ `OpenStroke54/56` ([OPENSTROKE54_POLY.md](OPENSTROKE54_POLY.md), `17.563.677` tham số); dưới đây là luồng dữ liệu đầy đủ và 4 phần đổi mới (`+29.848` tham số).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke54/56`). Cam: mới ở v57. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer<br/>N × (47D + 16 điểm) + đồ thị g3 / g5c1"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV57 · 11,52M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    FPN["CADStemV2 + FPN (/4) + true-ep (/4)"]
    HI["cad_hi (/2, mới · +8,2K)<br/>Conv 4→24→32 + proj_hi_out/ep tại đầu mút thật"]
    RN --> FPN
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (_after_trunk, mới · +21,6K)<br/>LOO mean/max + 6D span/rms_r, zero-init"]
  GAT["GraphAttentionV51 ×4 (g3 + 10D geo_l1)<br/>+ StyleGlobal + CompBridge + EdgeGatedDiffusion"]
  EP["Layer1EndpointBlock + directed_junction_geometry_v57 (mới)<br/>mở hình kín tiếp xúc ≤ 2,5 pt vào chan_a (2 nửa chu vi)"]
  Z0["Stage-1 head → z0 (0,35×main + 0,05×oc @ τ=1,0)"]
  AFF["Layer1AffinityNet (11,5K, 64 loại + aff_bg_pairs)"]
  REF["Layer1BeliefRefinerV57 (K=6, mới)<br/>giữ gradient b_in trên token không che (sửa F293)"]
  OUT[/"z_final (1,0×main + 0,10×oc, closure=0)<br/>+ EdgeHeadV48 + GroupClsHead"/]

  IN --> EMB & RN & FPN & HI & AFF
  EMB & FPN & HI --> UNET --> TPL --> GAT --> EP --> Z0 --> REF --> OUT
  AFF -. "a_ij" .-> REF

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,FPN,UNET,GAT,Z0,AFF own
  class HI,TPL,EP,REF newv
  class IN,OUT io
```

### Phần mới: nhánh ảnh stride-2, mẫu CAD lặp, mở hình kín và nối gradient thân, +29.848 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `img.cad_hi` | `Conv2d(4→24, k=3, s=2)` + `GN(4)` + `GELU` + `DWConv(24, k=3, d=2)` + `GN(4)` + `GELU` + `Conv1x1(24→32)` | `(B, 32, S/2, S/2)` | `1.944` |
| `img.proj_hi_out` / `proj_hi_ep` | Lấy mẫu dọc polyline (`Linear 32→64`, `2.112`) + tại 2 đầu mút thật (`Linear 64→64`, `4.160`), cả hai zero-init | `N × 64` | `6.272` |
| `tpl_ctx` (`CongruentTemplateContext`) | `LN 64` (`128`), `inp 64→64` (`4.160`), LOO mean + max + 6D hình học → `tpl_in 134→64 + GELU` (`8.640`), `gate 70→64` (`4.544`), `out 64→64` zero-init (`4.160`) | `N × 64` | `21.632` |
| `directed_junction_geometry_v57` | Mở hình kín tiếp xúc (`kind & 19` hoặc `≤ 2,5 pt`) vào `chan_a` qua 2 nửa chu vi đối xứng (`pts[:P//2]` ↔ `pts[P//2:]`) | `ep_meta` (`chan_a`) | `0` |
| `Layer1BeliefRefinerV57` | Giữ gradient `b_in` trên token không bị che (`where(masked, fake, b0)`), `closure = 0,0`, `oc = 0,10 / 0,05 @ τ = 1,0` | `N`, `N × 64` | `0` *(giữ `8.936`)* |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,5 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke54/56`) | `6,40M` (`6.396.765`) | `36,4 %` | tự viết (`openstroke54`) |
| **Phần mới `OpenStroke57` (`cad_hi` + `tpl_ctx`)** | **`0,030M` (`29.848`)** | **`0,2 %`** | tự viết |
| **Tổng** | **`17,59M` (`17.593.525`)** | | `36,5 %` tự viết |
