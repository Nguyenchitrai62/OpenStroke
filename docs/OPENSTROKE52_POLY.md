# OpenStroke52-Poly: OpenStroke51-Poly + kênh cứu nét theo điểm chạm đầu nét (mọi kiểu nét) + che nét ngắn khi train

Sổ cái: F283 (thiết kế v51), **F284** (đánh giá v51, đo nhóm cạnh bị sót, đo VRAM, thiết kế v52). Giả thuyết: **H187** (E167). E166 (v51,
H185) chạy lại được nhờ phần sửa VRAM của F284.
Code: `openstroke/models/openstroke52.py` (`end_contacts`, `directed_junction_geometry_v52`, `Layer1BeliefRefinerV52`, `OpenStroke52`),
`openstroke/models/openstroke51.py` (`grad_ckpt_on`, `maybe_checkpoint`, kênh `chan_a/chan_b/chan_t`, khe đầu nét `a_*_end*`).
Test: `tests/test_os52.py`. Probe: `research/probes/object_completeness_probe.py`, `research/probes/os51_memory_probe.py`.
Model: `model=openstroke52-poly` *(bí danh tương thích cũ: `openstroke52`)*.

Ký hiệu: **Val13** = 13 trang val `e13_v7_clean` (GT5 + VW8). **Object thiếu cạnh** = object GT (`oinst`) có ít nhất một shape được
chọn và ít nhất một shape không được chọn ở ngưỡng của checkpoint. **POLY** = F2 polygon (IoU ≥ 0,5, đúng lớp) sau hậu kỳ sản phẩm
`hvac_faces.faces_first_hybrid`, như `tools/eval_full_postproc.py`.

## 1. Bằng chứng

Mọi số dưới đây đo trên file điểm val đã có (`val_scores.npz` của E155 / E164) và trên CPU, 0 GPU.

| Đo | Số | Nguồn |
|---|---|---|
| Object GT bị thiếu cạnh trên Val13 (E155 @0,65 / E164 @0,75) | **10,8 % / 12,1 %** (3.260 object). Object 3 shape: 40,6 % / 45,1 % | F284 probe A |
| Cạnh bị sót là nét ngắn (< 0,35 × shape dài nhất của object) | **79 %**, trung vị 5–9 % chiều dài object | F284 probe A |
| Cạnh bị sót có đầu nét nằm trên thân / góc / đầu nét đã chọn (≤ 2,5 pt) | **84–87 %** | F284 probe A |
| … chạm đầu nét với đầu nét | 35–41 % | F284 probe A |
| … cùng kiểu nét (màu, độ dày, kiểu tô) với nét đã chọn | 38–44 % | F284 probe A |
| Cổng của v51 (cùng `layer_1` **và** chạm đầu–đầu) chạm tới cạnh bị sót | **16–19 %** | F284 |
| Có liên kết đồ thị g3 tới nét đã chọn của cùng object | 58 % (E155) / 71 % (E164) | F284 |
| Hoàn thiện object lý tưởng (oracle, gán nhãn) rồi chạy hậu kỳ sản phẩm: POLY ALL13 | E155 0,9016 → 0,9046; E164 0,9063 → 0,8990 | F284 probe B |
| VRAM đỉnh mỗi epoch (`max_mem_gb`) | E155 61,6–74,5 GB; E164 64,1–74,9 GB; E166 78,6 GB rồi OOM epoch 3 | `results.csv`, log E166 |
| Bộ nhớ giữ cho backward, 1 cửa sổ 65.536 nét dày nhất (`vw_2f3d p4`, 474k liên kết) | E155 9,67 GiB; v51 11,55 GiB (GAT 4,14, `topo_diff` 2,32, khối mới v51 1,81); v51 / v52 có tính lại khi backward 3,39 GiB | F284 memory probe |
| Thời gian 1 epoch | E155 ~210 s; E166 ~460 s (2,2×) | log |

Đọc bảng: E166 không hỏng vì kiến trúc học sai. Nó hết bộ nhớ: thân E155 đã sát 75/80 GB, v51 cộng thêm khoảng 7 GB mỗi batch chạy trên
từng liên kết. Hai epoch đã chạy cho thấy v51 học bình thường (F2 nét 0,945 → 0,948; fitness 0,9046 → 0,9059).

Về lỗi "object 4 cạnh chỉ bắt 1–3 cạnh": trên Val13 phần lớn cạnh bị sót là **nét ngắn chạm chữ T hoặc chạm góc vào vách đã bắt**, khác kiểu
nét với vách. Cổng của v51 đóng với nhóm này. Trên Val13 hậu kỳ mặt kín đã tự khép các cạnh ngắn, nên POLY gần như không tăng khi hoàn thiện
object lý tưởng. Lỗi vì vậy hiện ra ở mức nét (viewer tô object thiếu cạnh) và ở bản vẽ lạ khi sót cả vách dài (VME p2–p3, F283). Ở trường
hợp sau, hậu kỳ không bù được.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| VRAM: các khối chạy trên từng liên kết giữ activation lớn cho backward | `grad_ckpt_on` + `maybe_checkpoint`: tính lại khi backward cho 4 lớp GAT, `topo_diff`, `l1_ep_blk`, `l1_aff`, `belief_refiner` (non-reentrant, giữ autocast và trạng thái RNG). Cùng kết quả toán học (test logit / gradient). Áp dụng cho cả v51 lẫn v52 | Bộ nhớ giữ cho backward 11,55 → 3,39 GiB / cửa sổ; `max_mem_gb` ≤ 65 GB | `max_mem_gb` > 72 GB hoặc OOM |
| Cổng v51 chỉ phủ 16–19 % cạnh bị sót | Kênh A (`Layer1EndpointBlock`, belief 2 đầu của `Layer1BeliefRefiner`) đọc **khe đầu nét**: đầu `e` của nét `i` nằm trên polyline của `j` (≤ 2,5 pt, đầu nét thật) hoặc đã có khe đầu–đầu / khe nét đứt của v51. **Mọi kiểu nét**: kiểu nét là đặc trưng học (`geo_l1`, `a_ij`), không còn là cổng. Tin nhắn chỉ đi tới đầu nét đang chạm: nắp nghe vách, vách không nghe nắp hay hatch tận cùng trên nó | Phủ 58–71 % cạnh bị sót (tất cả cạnh có liên kết g3 tới nét đã chọn). Object thiếu cạnh giảm | Tỉ lệ object thiếu cạnh không thấp hơn E166 |
| Che belief của v51 chỉ mô phỏng sót vách / sót cả object | Thêm: ở 35 % cửa sổ, che 60 % shape ngắn (< 0,35 × shape dài nhất) của object GT có ≥ 2 shape về `Uniform(−4,5; −0,5)` | Refiner học cứu nắp / vách ngăn ngắn | (gộp với dòng trên, xem ablation) |

Đây là thay đổi gộp hai phần cùng phục vụ một giả thuyết: kênh mới (mạng) và che nét ngắn (dữ liệu train của refiner). Ablation tách:
E167b = v52 với `belief_mask_p=0` (bỏ cả che của v51 lẫn che nét ngắn); so E166 / E167 tách phần kênh.

EP-CC leave-one-out của v51 giữ nguyên luật cùng `layer_1` + chạm đầu–đầu (không cho belief tràn qua chỗ chạm khác kiểu nét).

## 3. Chi tiết

- Tham số: bằng đúng v51 (17.563.229; +48.667 so với E155). Tên tham số giống hệt v51, checkpoint v51 nạp thẳng vào v52.
- Khởi tạo từ E155 (`openstroke48`): mọi phép chiếu mới zero-init, bước 0 bằng E155 (`test_v52_step0_parity_from_os48_and_loads_v51_verbatim`).
- `end_contacts` chạy `no_grad`, theo khúc 131.072 liên kết trên GPU, khoảng cách điểm–polyline 15 đoạn. Không thêm activation cho backward.
- Hình đóng kín (`closed_ends`) không có đầu nét tự do nên không có khe.
- Kênh B (khác `layer_1` chạm đầu nét) của v51 gộp vào kênh A. Kênh chữ T của refiner giữ các liên kết không có khe đầu nét (giao cắt, chạm thân).
- Tắt recompute: `OPENSTROKE_GRAD_CKPT=0` (chỉ dùng để đo; mặc định bật khi train).
- Chi phí dự kiến: recompute thêm khoảng 15–25 % thời gian bước. E166 vốn đã 2,2× E155, nên dự kiến 520–600 s / epoch. Đây là dự kiến,
  chưa đo trên GPU.
- Giới hạn đã biết: 29–42 % cạnh bị sót không có liên kết g3 tới nét đã chọn (đồ thị g3 dùng dung sai 0,5 pt, trong khi chỗ chạm thật lệch
  tới 2,5 pt, hoặc bị loại vì nằm ở nút hub). v52 không chạm tới nhóm này. Hướng sau: tập liên kết chạm 2,5 pt riêng cho kênh A, dựng lúc
  build dữ liệu.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean` (188 train / 13 val, split giữ nguyên), công thức preset `openstroke52` (giống hệt
`openstroke51`). Chấm:

- (a) log train: Val13 TTA ×8, ngưỡng checkpoint.
- (b) `research/probes/object_completeness_probe.py <run>/fold0/val_scores.npz --thr <ngưỡng>` cho object thiếu cạnh và POLY.
- (c) `tools/eval_ood_hvac.py` cho OOD và VME p2–p3, như H185.

| | E155 | E164 | E166 (v51) | **Kỳ vọng E167 (v52)** |
|---|---|---|---|---|
| Val13 F2 nét | 0,9471 | 0,9502 | 0,952 (log, ngưỡng 0,95) | ≥ 0,946 |
| Object thiếu cạnh, Val13 (b) | 0,108 | 0,121 | 0,105 | **≤ 0,080** |
| Số cạnh bị sót của object thiếu cạnh (b) | 859 | 876 | 785 | ≤ 650 |
| POLY ALL13 (b) | 0,9016 | 0,9063 | 0,9070 | 0,895–0,915 (trần oracle +0,003: không kỳ vọng tăng) |
| VME p3: thành thẳng L ≥ 40 pt (c) | 13 / 17 | 7 / 17 | chưa đo | ≥ 15 / 17 |
| 0875 miệng gió `*AG` (c) | 2 pt | 1.384 pt | 0 pt (best) / 27 pt (last) | ≤ 500 pt |
| `max_mem_gb` | 74,5 | 74,9 | 78,6 rồi OOM | ≤ 65 |

**Đạt H187:**

- Object thiếu cạnh ≤ 0,090 và thấp hơn E166 ít nhất 0,010.
- Val13 F2 nét ≥ 0,944.
- POLY ALL13 ≥ 0,887.
- VME p3 ≥ 14 / 17, 0875 `*AG` ≤ 1.500 pt.

**Bác bỏ:**

- Object thiếu cạnh ≥ min(E166; 0,105), HOẶC
- Val13 F2 nét < 0,938, HOẶC
- POLY ALL13 < 0,880, HOẶC
- 0875 `*AG` > 1.500 pt.

Ở giữa hai mức là vùng xám. Không nới tiêu chí sau khi có số.

Ghi chú: POLY đo với `models/hvac_faces.joblib` hiện có. Probe B cho thấy thêm nét đúng vào đầu vào hậu kỳ có thể làm P polygon giảm (E164
oracle: P GT 0,871 → 0,790), vì bộ phân loại khối học trên phân bố nét của model cũ. Nếu E167 đạt về nét mà POLY tụt, bước kế là fit lại bộ
phân loại khối theo nét của E167 (`openstroke calibrate`), không phải sửa model.

### 4b. Giao thức chọn và so sánh theo F2 sau hậu kỳ (F288, áp dụng từ E167)

Fitness trong log chỉ dùng để theo dõi. Chọn epoch, chọn ngưỡng và so sánh giữa các bản đều theo **F2 polygon sau hậu kỳ** (`POLY`,
`faces_first_hybrid` + `models/hvac_faces.joblib`, đúng thứ app trả ra):

1. Trainer bản ≥ 0.52.3 lưu `fold0/epochs/epNN_deploy.pt` + `val_epNN.npz` (TTA ×1, khoảng 45 MB / epoch). Từ F292 chỉ lưu ở nửa sau
   của run (nửa đầu không được chọn best do cơ chế bảo vệ warm-up). Tắt bằng `OPENSTROKE_SAVE_EPOCHS=0`.
2. Sau khi train, ở máy: `py -3.12 tools/select_by_product.py <run> --data datasets/e13_v7_clean`. Công cụ chấm mọi epoch ở các ngưỡng
   0,5–0,95, chọn cặp (epoch, ngưỡng) có POLY 13 trang cao nhất, ghi `fold0/product.json` và `fold0/product_deploy.pt` (đã đặt
   ngưỡng). App dùng `product_deploy.pt`.
3. Báo cho mỗi bản: đường POLY theo ngưỡng (cao và phẳng là tốt); POLY tại lựa chọn; recall polygon; tỉ lệ object thiếu cạnh
   (`research/probes/object_completeness_probe.py`); OOD mù ở ngưỡng đã chọn. Run cũ không có `epochs/` thì chấm `best` / `last`.
4. Val13 chỉ phân biệt được khoảng 0,01 POLY giữa các bản. So kiến trúc cần thêm bộ OOD có nhãn thật, đóng băng (chưa có).

## 5. Lệnh

Dữ liệu dùng lại `e13_v7_clean` đã có trên Colab (`/content/hvac_v7/e13_v7_clean`). Không cần dữ liệu mới. Colab cài code từ GitHub `main`.

E167 (v52, H187):

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke52 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke52_HVAC \
  name=e167_os52_hvac_contact
```

E166 chạy lại (v51 đúng như H185 đăng ký, chỉ thêm recompute không đổi toán học), làm đối chứng cùng công thức:

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke51 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke51_HVAC \
  name=e166r_os51_hvac_layer1
```

Cần thấy trong log:

- Dòng `start`: `trains openstroke52 ... (new: exact_ep_v51, l1_ep_gat, l1_belief_v51, contact_v52)`.
- Cột `s1_loss`, `aff_loss`.
- `GPU_mem` của epoch 1 dưới khoảng 65G.

Nếu chỉ chạy được một run, ưu tiên E167.

Tốc độ (F285): mặc định tính lại toàn bộ khối trên liên kết (E166r epoch 1 51,4G ở bước 4). Nếu `GPU_mem` cuối epoch 1 của E166r ≤ 58G,
chạy E167 với chế độ nhẹ (giữ activation GAT, khoảng +16 GiB, nhanh hơn vì không tính lại GAT; toán học không đổi) bằng một dòng trước lệnh:

```bash
%env OPENSTROKE_GRAD_CKPT=light
```

## 6. Kết quả thật

E167 `e167_os52_hvac_contact2` (user, A100, **10 epoch** thay vì 15, 1,61 h, best = epoch 8; F290):

| | Kỳ vọng | E166 | E167 |
|---|---|---|---|
| Object thiếu cạnh Val13 (@0,95) | ≤ 0,080 | 0,105 | **0,098** |
| Val13 F2 nét (TTA ×8, best / last) | ≥ 0,946 | 0,952 / 0,9535 | 0,951 / 0,9513 |
| POLY (chọn theo hậu kỳ) | 0,895–0,915 | 0,9133 (best @0,70) | 0,9103 (last @0,50; đỉnh vùng phẳng 0,9127) |
| 6cls GT5 / VW8 (model) | – | 0,897 / 0,871 | 0,904 / 0,861 |
| PDF ghép `bg_FP` @0,95 | – | 2.066 pt | **280 pt** |
| 0875 miệng gió `EAG` @0,95 | ≤ 500 pt | 0 pt | 190 pt |
| `max_mem_gb` | ≤ 65 | 51,4 | 41,1 |

Kết luận H187 theo tiêu chí ghi trước: **vùng xám**. Object thiếu cạnh giảm 0,007 (cần ≥ 0,010 và ≤ 0,090); không chạm tiêu chí bác
bỏ nào. Trên bản vẽ lạ, E167 ở ngưỡng 0,95 gần như hết nhặt vạch kẻ ô đỗ xe, là lỗi khiến H185 bị bác.

- **Đối chiếu hậu kỳ mới nhất (ngưỡng công bằng, đủ Train-188 + Val-13):** `E167 last @0,90` đạt Val13 LIVE **`POLY50 91,58%`** (`GT5 94,30%` / `VW8 89,56%`, `POLY75 90,35%`, `456 FP`, F2 nét raw `0,952`); mốc trần hậu kỳ toàn tập `ALL-201` Oracle GT (`80.792` object): `POLY50 96,01%` (`Train-188: 96,11%`, `Val-13 Oracle: 93,83%`).

Điểm yếu: ở ngưỡng thấp mà hậu kỳ trên Val13 ưa (0,5–0,7), nét thừa trên bản vẽ lạ tăng mạnh ở cả E166 lẫn E167 (miệng gió 0875,
vạch ô đỗ xe). Cần đo ở mức object sau hậu kỳ trên bộ OOD có nhãn trước khi chốt ngưỡng sản phẩm. Bản sau: OpenStroke53 (E168).

## 7. Phụ lục: kiến trúc theo lớp

Thân PTv3 U-Net, nhánh ảnh `ImageBranchV51`, `GraphAttentionV51 × 4`, `StyleGlobal`, `CompBridge`, `EdgeGatedDiffusion`, `Layer1AffinityNet`, đầu cạnh/cụm: giữ nguyên `OpenStroke51` ([OPENSTROKE51_POLY.md](OPENSTROKE51_POLY.md) mục 7). Dưới đây là luồng dữ liệu và phần đổi mới ở v52 (`0` tham số thêm).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke51`). Cam: mới ở v52. Nét đứt: tính `no_grad` / định tuyến kênh.

```mermaid
flowchart TB
  IN[/"Nét vector + đồ thị g5 (i, j, kind)"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
  BASE["Thân OpenStroke51 · 6,35M<br/>ImageBranchV51 + PTv3 U-Net + GATV51×4 + topo_diff<br/>(bật grad_ckpt_on recompute backward)"]
  G51["directed_junction_geometry_v51<br/>geo6, geo_ext6, geo_dir4, geo_l1"]
  EC["end_contacts (mới, no_grad)<br/>đầu nét thật i trên polyline j ≤ 2,5 pt"]
  META["directed_junction_geometry_v52 (mới)<br/>chan_a = khe chạm ∪ đầu–đầu (mọi kiểu nét)<br/>chan_b = rỗng · chan_t = không khe"]
  EPB["Layer1EndpointBlock (tham số v51)<br/>kênh A đọc mọi kiểu nét, tách End-0 / End-1"]
  AFF["Layer1AffinityNet (tham số v51)<br/>a_ij không confirmation bias"]
  REF["Layer1BeliefRefinerV52 (mới, tham số v51)<br/>2-End trên chan_a + che nét ngắn khi train (35% cửa sổ)"]
  OUT[/"z_final + EdgeHeadV48 + GroupClsHead"/]

  IN --> RN & BASE & G51 & EC & AFF
  RN --> BASE --> EPB --> REF --> OUT
  G51 --> META
  EC --> META
  META -. "a_*_end*, chan_a/t" .-> EPB & REF
  AFF -. "a_ij" .-> REF

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class BASE,G51,EPB,AFF own
  class EC,META,REF newv
  class IN,OUT io
```

### Phần mới: kênh khe đầu nét mọi kiểu nét, che nét ngắn và recompute backward, 0 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `end_contacts` | Khoảng cách điểm–polyline 15 đoạn (`no_grad`, chunk `131.072` cạnh) từ 2 đầu nét thật của `i` lên `j` (≤ `2,5 pt`) và ngược lại; bỏ hình đóng kín (`closed_ends > 0,5`) | `a_i_end0/1`, `a_j_end0/1` | `0` |
| `directed_junction_geometry_v52` | Hợp khe chạm đầu nét với khe đầu–đầu/nét đứt v51 thành `chan_a` (mọi kiểu nét), đặt `chan_b` rỗng và `chan_t = ~chan_a` | `ep_meta` | `0` |
| `Layer1BeliefRefinerV52` | Đọc `chan_a/chan_t`, giữ EP-CC cùng `layer_1`; `_apply_belief_masking` che thêm `60%` nét ngắn (`< 0,35 × L_max` của `oinst`) ở `35%` cửa sổ train | `N`, `N × 64` | `0` *(giữ nguyên `8.936` v51)* |
| `grad_ckpt_on` / `maybe_checkpoint` | Tính lại khi backward (non-reentrant) cho GAT ×4, `topo_diff`, `l1_ep_blk`, `l1_aff`, `belief_refiner` (`11,55 → 3,39 GiB`/cửa sổ) | giữ nguyên toán học | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,6 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke51`) | `6,40M` (`6.396.317`) | `36,4 %` | tự viết (`openstroke51`) |
| **Phần mới `OpenStroke52`** | **`0`** | **`0,0 %`** | tự viết |
| **Tổng** | **`17,56M` (`17.563.229`)** | | `36,4 %` tự viết |
