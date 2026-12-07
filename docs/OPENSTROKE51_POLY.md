# OpenStroke51-Poly: OpenStroke48 + khôi phục đầu mút thật + GAT 2 đầu mút theo `layer_1` trực quan + tương đồng hình thái không confirmation bias + bộ tinh chỉnh belief lặp `K=6`

Sổ cái: F281–F282 (`E164`/`E164c`), **F283** (kiểm toán 5 nhóm lỗi + thiết kế + kỳ vọng ghi trước), F284 (OOM lần 1 + sửa recompute), F286–F288 (`E166` kết quả thật + giao thức chọn ngưỡng hậu kỳ). Giả thuyết: **H185** (`E166`), H186 (`E166b` ablation).
Code: `openstroke/models/openstroke51.py` (`exact_endpoints_from_pts`, `ImageBranchV51`, `directed_junction_geometry_v51`, `GraphAttentionV51`, `Layer1EndpointBlock`, `Layer1AffinityNet`, `Layer1BeliefRefiner`, `l1_affinity_loss`, `OpenStroke51`, `grad_ckpt_on`, `maybe_checkpoint`). Test: `tests/test_os51.py` (7 test). Model: `model=openstroke51-poly` *(bí danh tương thích cũ: `openstroke51`)*.

Ký hiệu: **Val13** = 13 trang val đóng băng `e13_v7_clean` (`GT5` + `VW8`); **OOD5 / OOD7** = các PDF HVAC ngoài tập (`PDF da ghep (2)`, `0875-MVAC`, `9062`, `MB TH4`, `M-MH`, `VME p2/p3`); **`layer_1`** = nhóm kiểu nét trực quan tính động thuần từ `(màu nét, màu tô, độ dày, kiểu vẽ)` sau augmentation (**0 dùng trường `layer` OCG của PDF**); **POLY / POLY50** = F2 polygon IoU ≥ 0,5 đúng lớp sau hậu kỳ `hvac_faces.faces_first_hybrid`.

## 1. Bằng chứng

Kiểm toán nhân quả trên cả 4 nhóm dữ liệu (Val13 `e13_v7_clean`, OOD5 `eval_ood_hvac.py`, ca mục tiêu `1. VME-HH1-TAHK.pdf` trang 2–3, và ảnh lỗi `2.png`/`3.png`/`4.png` của user) kèm truy vết kích hoạt từng tầng của `E155` (`OpenStroke48`) và `E164` (`OpenStroke49`, công thức `OpenStroke50`, ngưỡng `0,65`):

| Đo | `E155` (`os48`) | `E164 last` (`os49+aug`) | `E164c` (`os49 noaug`) | Nguồn / Nút thắt |
|---|---:|---:|---:|---|
| Val13 F2 nét (TTA ×8) | `0,9471` *(FN 13.042 / FP 31.706 pt)* | `0,9502` *(best)* / `0,946` *(last)* | `0,9497` *(TTA×8 0,952)* | F283: nối mù 1-hop cùng `layer_1` cứu `914–1.057 pt` FN nhưng tràn nền `5,6k–6,9k pt` (EP-CC: `24k–99k pt`) |
| `VME p2` (`style` ống chính `w=0,84`, đen: `92,6%` thuần ống) | `duct_R = 0,277`, `3649/3650` = `0,639 / 0,317` | `duct_R = 0,296`, `3649/3650` = **`0,128 / 0,039`** | — | F283: `59,4%` phần sót chung thành phần liên thông với nét đã chọn (`bg = 6 pt`) |
| `VME p3` (`17` thành thẳng `L ≥ 40 pt`, `w=0,84`, đen) | `13 / 17` *(đứt 1 bên: `50310 0,828` vs `50309 0,084`; `50544 0,823` vs `50543 0,296`)* | **`7 / 17`** *(`6` thành sập `-0,51..-0,94`; `50684 0,339` dù 4/4 láng giềng `p=0,92..0,998`)* | — | F283: bất đối xứng 1 bên thành trên 4/4 cặp |
| OOD `PDF da ghep (2)` (`wall_R` / `bg_FP`) | **`0,673`** / `254 pt` | `0,494` / `1.442 pt` | `0,601` / **`17 pt`** | F283: `E164` tụt `-17,9%` recall thành thẳng |
| OOD `0875-MVAC` miệng gió `*AG` (`238` nan chớp `0,2×6,8 pt`) | **`2 pt`** (`p_med = 0,012`) | `1.384 pt` (`best` ep7: `3.816 pt`) | `3.134 pt` (`p_med = 0,798`) | F283: `OpenStroke49` nổ FP trên nan chớp mảnh |
| OOD5 stress `ribbon` / stress `heavy` | `0,000` / `4.446 pt` | **`0,306 (91%)`** / `3.934 pt` | `0,000` / **`2.710 pt`** | F282: giữ `ribbon_aug=0,25`, bỏ `heavy_pen=0` |

Năm nguyên nhân gốc kiến trúc đo được trực tiếp (F283):

1. **Lệch đầu mút `L / 32` (`features.py:251`):** `shape_points` lấy mẫu tại `t = (k + 0,5) / 16` nên hai đầu thụt vào `L / 32`. Trên thành `203,3 pt` (`VME p3 id=50966`) chạm cút tại `true d_ep = 0,00 pt`, v48/v49 báo `6,36–6,50 pt` và lấy mẫu ảnh `ep_img` lệch `6,36 pt`; v49 thay `d_ep` bằng `d_poly` khiến hatch nền cắt giữa thân báo `0,24 pt` (gần hơn `27×` cút chạm đầu mút). Ngoại suy `1,5·p[0] − 0,5·p[1]` hạ sai số **`6,36 → 0,014 pt` (`454×`)**.
2. **Thiên kiến xác nhận vòng tròn của `LearnedComponentBridgeV49`:** `edge_gate` đọc trực tiếp `h_i, h_j` → chấm `PICKED—PICKED` trung vị `0,974`, nhưng cắt đứt `81,7%` cạnh `PICKED—MISSED_LONG` cùng `layer_1` (`med = 0,102`).
3. **Pha loãng softmax GAT & gộp 2 đầu mút:** thành `50966` có `11` cạnh hatch cắt ngang (`kind=4`) trộn với chỉ `2` cạnh chạm đầu mút cùng `layer_1`; `EdgeGatedDiffusion` không giám sát cổng chấm `PICKED—BG = 0,236 > PICKED—PICKED = 0,153`.
4. **Học yếu ở `StyleGlobalV49` & exposure bias khi warm-start:** trên Train188 U-Net đã đoán đúng ~97% thành thẳng (`lg > +3`), nên các tầng sau gần như không bao giờ luyện cứu thành có `z0 = -3,5` nằm cạnh cút `+5,0`.
5. **Bất đối xứng 1 bên thành:** 4/4 cặp thành song song đứt 1 bên cùng chạm vách ngăn `p = 0,998`, thiếu lan truyền belief lặp có cấu trúc qua 2 đầu mút cùng `layer_1`.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Thay đổi gộp 5 cơ chế trên thân sạch `OpenStroke48` (`E155`, bỏ nhánh `v49`), đối chiếu SOTA vector/GNN (**GAT-CADNet** CVPR 2022, **Correct-and-Smooth** ICLR 2021 / **CRF-as-RNN** ICCV 2015, **SymPoint-V2** CVPR 2024, **Masked Graph Autoencoder** KDD 2022) với 0 phụ thuộc layer PDF. Ablation tách: `E166b` (`H186`, tắt `belief_mask_p=0`).

| Bài học | Cơ chế v51 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Đầu mút `shape_points` lệch `L / 32` (`6,36 pt`), làm sai cả `d_ep` lẫn `ep_img` | **`exact_endpoints_from_pts`** (`1,5·p0 − 0,5·p1`, 0 tham số) + **`ImageBranchV51`** (`proj_true_ep_map/out`, `+4.160`, zero-init) + **`GraphAttentionV51`** (`+2.720`, 10D `geo_l1` zero-init) | Giảm sai số đầu mút xuống `0,014 pt`; lấy mẫu FPN đúng khớp nối | Không cải thiện bắt thành dài ở `VME p2/p3` |
| Hatch cắt ngang pha loãng GAT và gộp 2 đầu mút | **`Layer1EndpointBlock`** (`+21.766`, zero-init): truyền tin tách riêng **End-0 / End-1** trên cạnh chạm đầu mút cùng `layer_1` + kênh khác `layer_1` riêng, ghép bất biến đảo chiều `[mean, max, \|diff\|]` | Cứu thành thẳng chạm cút ở `VME p3` (`≥ 16/17`) và `PDF da ghep` (`wall_R ≥ 0,68`) | `VME p3 < 14/17` hoặc `PDF da ghep wall_R < 0,55` |
| `edge_gate` v49 đọc `h_unet` gây confirmation bias (cắt `81,7%` cạnh cứu) | **`Layer1AffinityNet`** (`+11.085`): dự đoán `a_ij ∈ (0,1)` **chỉ từ 22D hình thái bất biến dihedral + `path_enc.detach()` + `topo_feat` + `geo_l1`** (0 đọc `h_unet`/`z0`), giám sát `0,15×l1_affinity_loss` | Triệt tiêu hoàn toàn confirmation bias (`Δ = 0` khi đổi `z0`); không tràn nền | `PDF da ghep bg_FP > 2.000 pt` hoặc `0875 *AG > 1.500 pt` |
| Warm-start từ `E155` gây exposure bias; thiếu lan truyền belief lặp 2 đầu mút | **`Layer1BeliefRefiner`** (`+8.936`, `K=6` bước vô hướng, zero-init) + **`BeliefMasking`** (`p=0,50` chỉ khi train: che thành/`oinst` về `-4,5..-0,5` + gai nền `+0,5..+3,5` + 20% gộp đơn sắc) + neo `0,35×main_loss(z0)` | Đồng bộ 2 thành song song (`0` cặp đứt 1 bên) và giữ sạch miệng gió `0875 ≤ 300 pt` | `Val13 F2 < 0,938` hoặc `0875 *AG > 1.500 pt` |
| `heavy_pen` có hại ở F282; F270 gây nổ vạch ô đỗ xe | Đầu vào lossless (`ribbon_canon=False`), giữ `ribbon_aug=0,25`, bỏ `heavy_pen=0,0`, `style_drop_p=0,25` | Giữ `≥ 85%` recall stress `ribbon` và `Val13 ≥ 0,948` | Stress `ribbon < 0,20` |

## 3. Chi tiết

- **Kế thừa & tương thích:** `OpenStroke51` kế thừa trực tiếp `OpenStroke48` (`E155`), không bật nhánh `v49` (`cc_v49`, `style_v49`, `poly_tee_v49`, `img_hi_v49`, `page_gate`). Tuyệt đối 0 đọc PDF OCG `layer` (`no_layers=True`, `feature_drop=layer_stats`).
- **Tham số (đo trực tiếp từ `build("openstroke51", 47, img_pretrained=False, edge_head=True, group_head=True)`):** **`17.563.229`** (**`+48.667` = `+0,28%`** so với `OpenStroke48` `17.514.562`). Các khối mới nhận `lr_scale = 2,0` trong `trainer.param_groups` (ResNet `0,1`, thân `1,0`).
- **Khởi tạo bước 0:** mọi phép chiếu mới zero-init → Step-0 parity `< 1e-5` kiểm trực tiếp trên `E155/fold0/best.pt` thật.
- **Kiểm thử (`tests/test_os51.py`, 7/7 passed; hồi quy 119/119 passed trên CPU `OMP_NUM_THREADS=1`):** độ chính xác đầu mút `< 1e-4 pt`, Step-0 parity `< 1e-5` trên `E155`, `0` phụ thuộc PDF layer, `0` confirmation bias của `Layer1AffinityNet`, bất biến đảo chiều & 8 phép đối xứng, smoke gradient đa lớp & 0 cạnh, cứu thành thiếu & dập hộp FP cô lập.
- **Tối ưu VRAM (F284):** tính lại khi backward (`grad_ckpt_on`, `maybe_checkpoint`) cho GAT ×4, `topo_diff`, `l1_ep_blk`, `l1_aff`, `belief_refiner` (giảm bộ nhớ giữ cho backward `11,55 → 3,39 GiB`/cửa sổ, cùng toán học).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, `15` epoch, `e13_v7_clean` (`188` Train / `13` Val đóng băng), `lr0=0,0005`, `ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`, `style_drop_p=0,25`, `belief_mask_p=0,50`. Chấm Val13 TTA ×8 và OOD bằng `tools/eval_ood_hvac.py` (`@0,65`, TTA ×1).

| Thước đo | Mốc `E155` | Mốc `E164 last` | **Kỳ vọng `E166` (v51)** | Đạt (`H185`) | Bác bỏ |
|---|---:|---:|---|---|---|
| Val13 F2 nét (TTA ×8) | `0,9487` | `0,946` | **`≥ 0,948`** | `≥ 0,944` | `< 0,938` |
| `VME p3` thành thẳng `L ≥ 40 pt` (`17` thành) | `13 / 17` | `7 / 17` | **`≥ 16 / 17`** | `≥ 15 / 17`, `0` cặp đứt 1 bên, `bg_FP ≤ 200 pt` | `< 14 / 17` hoặc `bg_FP > 1.500 pt` |
| `VME p2` thành `3649/3650` & `duct_R` | `0,639 / 0,317`, `R 0,277` | `0,128 / 0,039`, `R 0,296` | Cả 2 `≥ 0,80`, `bg_FP ≤ 200 pt` | Cả 2 `≥ 0,65`, `bg_FP ≤ 500 pt` | Cả 2 `< 0,65` |
| OOD `PDF da ghep (2)` (`wall_R` / `bg_FP`) | `0,673` / `254 pt` | `0,494` / `1.442 pt` | `wall_R ≥ 0,68`, `bg_FP ≤ 600 pt` | `wall_R ≥ 0,62` & `bg_FP ≤ 1.000 pt` | `wall_R < 0,55` hoặc `bg_FP > 2.000 pt` |
| OOD `0875-MVAC` miệng gió `*AG` | `2 pt` | `1.384 pt` | **`≤ 300 pt`** | `≤ 500 pt` | `> 1.500 pt` |
| OOD5 stress `ribbon` (`duct_R` TB) | `0,000` | `0,306 (0,91×)` | `≥ 0,85 × duct_R` thường | `≥ 0,80 × duct_R` thường | `< 0,20` |

Không nới tiêu chí sau khi có số.

## 5. Lệnh

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke51 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke51_HVAC \
  name=e166_os51_hvac_layer1
```

Cần thấy trong log: `inputs ... no_layers=True ... ribbon_canon=False`, `adapted: viewer_share=0.65, ribbon_aug=0.25` (không có `heavy_pen`), và cột loss `s1` + `aff`.

## 6. Kết quả thật

**Lần chạy 1 `e166_os51_hvac_layer12` (A100 80 GB, 2026-12-02, F284):** học bình thường (ep1 F2 `0,945` / fitness `0,9046`; ep2 F2 `0,948` / fitness `0,9059`), dừng OOM ở ep3 bước 71 (`GPU_mem 78,6G`). Đã sửa bằng recompute khi backward (`grad_ckpt_on`, F284).

**Lần chạy 2 `e166_os51_hvac_layer16` (A100, có recompute, 15 epoch, `2,40 h`, VRAM `36,8–51,4G`, `best = ep14`, `last = ep15`, F287–F288):**

| Thước đo (Val13 TTA ×8 + hậu kỳ) | `E155` | `E164` | **`E166` (v51)** |
|---|---:|---:|---:|
| F2 nét raw @ ngưỡng tốt nhất từng bản | `0,9491 @0,45` | `0,9508 @0,35` | **`0,9543 @0,85–0,90`** |
| F2 nét theo log (`GT5 / VW8`) | `0,949` (`0,935 / 0,960`) | `0,949` (`0,932 / 0,962`) | **`0,952`** (`0,940 / 0,963`) |
| Object chỉ model `strokes / mx / 6cls` | `0,841 / 0,868 / 0,830` | `0,880 / 0,898 / 0,875` | `0,874 / 0,893 /` **`0,882`** (`GT5 0,897 / VW8 0,871`) |
| Object thiếu cạnh @ ngưỡng checkpoint | `0,108` | `0,121` | **`0,105`** |
| **Val13 LIVE `POLY50` (hậu kỳ mới nhất, ngưỡng công bằng)** | `90,66% @0,60` | `91,09% @0,65` | **`91,81%`** *(`last @0,80`: `GT5 94,04%` / `VW8 90,16%`, `POLY75 90,56%`, `503 FP`)* |
| OOD `PDF da ghep` (`duct_R` / `bg_FP` @ ckpt) | `0,448` / `270 pt` | `0,388` / `1.426 pt` | `0,425` / **`2.066 pt`** (`2.064 pt` vạch kẻ ô đỗ xe; mức object: `2–3 fp`) |
| OOD `0875` (`duct_R` / `bg_FP` @ ckpt) | `0,663` / `285 pt` | `0,644` / `800 pt` | `0,649` / `283 pt` (`*AG = 0 pt`, `last EAG 27 pt`; mức object `@0,70`: `9 fp`) |
| OOD `9062` (`duct_R` / `bg_FP`) | `0,219` / `0` | `0,198` / `0` | `0,201` / `0` |

- **Toàn tập `ALL-201` Oracle GT (mốc trần hậu kỳ mới nhất, `80.792` object):** `POLY50 96,01%` (`Train-188: 96,11%` [`GT-Tr 97,14%` / `VW-Tr 96,05%`], `Val-13 Oracle: 93,83%` [`GT-Val 95,24%` / `VW-Val 92,78%`]).
- **Kết luận H185 theo tiêu chí ghi trước:** đạt `Val13 ≥ 0,944` và `0875 *AG ≤ 500 pt`, nhưng **bác bỏ ở đúng 1 tiêu chí OOD mức nét** (`PDF da ghep bg_FP = 2.066 > 2.000 pt`, sát ngưỡng, do vạch kẻ ô đỗ xe). Không nới tiêu chí sau khi có số.
- **Điểm yếu còn lại & hướng bản sau:** cổng `same_l1 ∧ chạm đầu–đầu` chỉ chạm `16–19%` cạnh bị sót của object thiếu cạnh trên Val13 (phần lớn là nét ngắn chạm chữ T / góc khác kiểu nét) → dẫn tới `OpenStroke52` ([OPENSTROKE52_POLY.md](OPENSTROKE52_POLY.md)).

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình HVAC chuẩn (`dims=(64,96,128,192,256)`, `1` lớp + `edge_head` + `group_head`, `N ≤ 65.536` nét). Thân PTv3 U-Net, `ShapeEncoder`, `BidirectionalPathEncoder`, `topo_mlp`, `StyleAndGlobalVirtualContext`, `ComponentVirtualBridge`, `EdgeGatedDiffusion`, `EdgeHeadV48`, `GroupClsHead`: kế thừa nguyên `OpenStroke48` ([OPENSTROKE48.md](OPENSTROKE48.md)).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke48`). Cam: mới ở v51. Nét đứt: tách gradient / đặc trưng phụ.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5"/]
  EP["exact_endpoints_from_pts (0)<br/>1,5·p0 − 0,5·p1 (sai số 0,014 pt)"]

  subgraph IMG["Nhánh ảnh ImageBranchV51 · 11,51M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    FPN["CADStemV2 + FPN (/4)<br/>+ lấy mẫu 16 điểm & 2 đầu mút cũ"]
    TEP["proj_true_ep_map/out (+4,2K)<br/>lấy mẫu FPN tại 2 đầu mút thật"]
    RN --> FPN --> TEP
  end

  UNET["ShapeEncoder + PathConv1D + 18D topo_mlp<br/>+ PTv3 U-Net 5 tầng · 5,66M"]
  JGEO["directed_junction_geometry_v51 (0)<br/>geo6/ext6/dir4 + 10D geo_l1 (live layer_1)"]
  GAT["GraphAttentionV51 ×4 (+2,7K geo_l1)<br/>+ StyleGlobal + CompBridge + EdgeGatedDiffusion"]
  L1EP["Layer1EndpointBlock (+21,8K, zero-init)<br/>tách End-0 / End-1 cùng layer_1 + kênh chéo"]
  Z0["Stage-1 head → z0 (neo 0,35 × main_loss)"]
  AFF["Layer1AffinityNet (+11,1K)<br/>0 confirmation bias (22D hình thái + path_enc.detach)"]
  CRF["Layer1BeliefRefiner (+8,9K, K=6, zero-init)<br/>BeliefMasking khi train + 2-End / Cross / T / EP-CC / L1 LOO"]
  OUT[/"z_final + belief_to_h → EdgeHeadV48 + GroupClsHead"/]

  IN --> EP & RN & FPN & UNET & JGEO & AFF
  EP --> TEP & JGEO
  TEP --> UNET
  FPN --> UNET
  UNET --> GAT --> L1EP --> Z0 --> CRF --> OUT
  JGEO -.-> GAT & L1EP & AFF
  AFF -. "a_ij (0,1)" .-> CRF

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class FPN,UNET,Z0 own
  class EP,TEP,JGEO,GAT,L1EP,AFF,CRF newv
  class IN,OUT io
```

### Phần mới: các khối OpenStroke51, +48.667 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `exact_endpoints_from_pts` & `directed_junction_geometry_v51` | Ngoại suy 2 đầu mút thật (`1,5·p0 − 0,5·p1`, giữ nguyên hình kín) + `10D geo_l1` theo `layer_1` trực quan sống | `N × 2 × 2`, `E × 10` | `0` |
| `img.proj_true_ep_*` | `Linear 128→16` (no bias) tại 2 đầu mút thật → `[0,5(f0+f1), \|f0−f1\|]` → `Linear 32→64` (zero-init) | `N × 64` | `4.160` |
| `gat[0..3].geo_l1_*` | `4 × (Linear 10→4` bias + `Linear 10→64` value, no bias, zero-init) | `E × 4`, `E × 64` | `2.720` |
| `l1_ep_blk` (`Layer1EndpointBlock`) | `LN 64`, `msg_same/cross 64→32`, `geo_enc 10→32`, `q/k_same/cross 64→16`, `k_geo 10→16`, `fuse LN 131→64→GELU→64` (zero-init) | `N × 64` | `21.766` |
| `l1_aff` (`Layer1AffinityNet`) | `node_enc LN 104→32→GELU→32`, `kind_emb Embedding(8,8)`, `aff_mlp LN 126→48→GELU→1` (tách khỏi `h_unet`/`z0`) | `E` (`a_ij`) | `11.085` |
| `belief_refiner` (`Layer1BeliefRefiner`) | `morph_ctx 32→8`, `step_mlp LN 31→64→GELU→64→GELU`, `step_out 64→2` (zero-init), `belief_to_h 4→32→GELU→64` (zero-init), `K = 6` bước | `N`, `N × 64` | `8.936` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,6 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke48`) | `6,35M` (`6.347.650`) | `36,1 %` | tự viết (`openstroke48`) |
| **Phần mới `OpenStroke51`** | **`0,049M` (`48.667`)** | **`0,3 %`** | tự viết |
| **Tổng** | **`17,56M` (`17.563.229`)** | | `36,4 %` tự viết |
