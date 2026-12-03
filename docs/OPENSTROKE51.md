# OpenStroke51 — Layer-1 Visual Affinity + Exact True-Endpoint Two-End GAT + Iterative Denoising Belief Refiner (0 PDF Layers, HVAC 2D)

> **Trạng thái:** Thiết kế & triển khai đã kiểm thử CPU xong trước GPU (`E166`), kế thừa trực tiếp thân **`OpenStroke48` (`E155`)** sạch (bỏ các khối v49 gây tụt VME & nổ miệng gió 0875), warm-start exact Step-0 parity (`max|diff| < 1e-5` đã kiểm trên chính checkpoint `E155/fold0/best.pt`) với **`+48.667` tham số (`+0,28%`, tổng `17.563.229`)**. **Tuyệt đối không dùng trường `layer` OCG của PDF** (`no_layers=True`, `feature_drop=layer_stats`); toàn bộ nhóm `layer_1` được tính động thuần túy từ **(màu nét, màu tô, độ dày, kiểu vẽ)** sau augmentation. Đầu vào không mất thông tin (`ribbon_canon=False`), giữ `ribbon_aug=0,25`, bỏ `heavy_pen=0` (theo F282).

---

## 1. Bằng chứng định lượng & liệt kê đồng thời toàn bộ nhóm lỗi (`AGENTS.md §0.15`)

Kiểm toán nhân quả trên cả **4 nhóm dữ liệu** (Val13 `e13_v7_clean`, OOD5 `eval_ood_hvac.py`, ca mục tiêu `1. VME-HH1-TAHK.pdf` trang 2–3, và ảnh lỗi chụp màn hình `2.png`/`3.png`/`4.png` của user) kèm truy vết kích hoạt từng tầng của `E155` (`OpenStroke48`) và `E164` (`OpenStroke49`, công thức `OpenStroke50`) cho thấy **5 nhóm lỗi đồng thời** và **5 nguyên nhân gốc kiến trúc**:

### 1.1. Bảng lỗi toàn cục trên các nhóm dữ liệu hiện có (trước `OpenStroke51`, ngưỡng 0,65)

| Nhóm dữ liệu / Thước đo | `E155` (`os48`) | `E164 last` (`os49+aug`) | `E164c` (`os49 noaug`) | Nhận xét nút thắt |
|---|---:|---:|---:|---|
| **Val13 F2 nét (TTA ×8)** | `0,9471` *(FN 13.042 / FP 31.706 pt)* | `0,9502` *(best)* / `0,946` *(last)* | **`0,9497`** *(TTA×8 0,952)* | `FN` 1-hop cùng `layer_1` chạm đầu mút: `914–1.057 pt`, nhưng rủi ro tràn nền nếu nối mù: `5.652–6.860 pt` (1-hop) / `24k–99k pt` (EP-CC) |
| **VME trang 2** (`style` ống chính `w=0,84`, đen: `13.077 pt` ống vs `1.043 pt` nền = **92,6% thuần ống**) | `duct_R = 0,277`, `3649/3650` (`L=156,5`) = `0,639 / 0,317` | `duct_R = 0,296`, `3649/3650` = **`0,128 / 0,039`** | — | `59,4%` phần sót của `w=0,84` nằm **chung thành phần liên thông** với nét đã chọn (`bg = 6 pt`) |
| **VME trang 3** (`17` thành ống thẳng `L≥40 pt`, `w=0,84`, đen) | **13 / 17** chọn; vẫn đứt 1 bên thành (`50310 0,828` vs `50309 0,084` = `2.png`; `50544 0,823` vs `50543 0,296` = `3.png`; `50966/50971 0,12/0,08`) | **7 / 17** chọn (**6 thành sập `-0,51..-0,94`**: `50316 0,969→0,029`, `50684 0,947→0,339`, `49900 0,942→0,206`, `50544 0,823→0,176`, `50310 0,828→0,193`, `49885 0,775→0,268`) | — | `id=50684` (`p=0,339`) có **4/4 hàng xóm chạm đầu mút cùng `layer_1` đều `p=0,92..0,998` và 0 nét nền** vẫn bị miss! |
| **OOD `PDF da ghep (2)`** (`wall_R` thành thẳng / `bg_FP`) | **`0,673`** / `254 pt` | `0,494` (`478 pt` miss 1-hop cùng `layer_1`, `0 pt` rủi ro nền) / `1.442 pt` | `0,601` / **`17 pt`** | `E164` tụt `-17,9%` recall thành thẳng so với `E155` |
| **OOD `0875-MVAC`** miệng gió `*AG` (`238` nan chớp `0,2×6,8 pt`, `w=0,00`, `op=[4,0,0,0]`) | **`2 pt`** (`p_med = 0,012`) | `1.384 pt` (`best` ep7: `3.816 pt`) | `3.134 pt` (`p_med = 0,798`) | `OpenStroke49` nổ FP trên nan chớp miệng gió mảnh |
| **OOD5 stress `ribbon` / stress `heavy`** | `0,000` / `4.446 pt` | **`0,306 (91%)`** / `3.934 pt` | `0,000` / **`2.710 pt`** | Giữ `ribbon_aug=0,25`, bỏ `heavy_pen=0` (F282) |

### 1.2. Năm nguyên nhân gốc kiến trúc đã chứng minh trực tiếp bằng đo đạc

1. **Lỗi lệch đầu mút `L / 32` trong cả `OpenStroke48` lẫn `OpenStroke49` (`features.py:251`):**
   - `shape_points` lấy mẫu ở `t = (k + 0,5) / 16` nên `pts[:, 0]` và `pts[:, -1]` nằm **thụt vào trong thân nét `L / 32`**.
   - Với thành ống thẳng dài `203,3 pt` (`VME p3 id=50966`) chạm cút cong `5,7 pt` và vách ngăn `7,3 pt` tại **đúng 1 điểm (`true d_ep = 0,00 pt`)**, cả `v48` và `v49` đều tính sai **`d_ep = d_poly = 6,36–6,50 pt`** (lớn hơn cả chiều dài cút cong!), đồng thời `ImageBranchV48.ep_img` cũng lấy mẫu ảnh lệch `6,36 pt` khỏi khớp nối!
   - Tệ hơn, `v49` xóa `d_ep` thay bằng `d_poly` khiến 1 nét hatch nền `1 pt` cắt ngang giữa thân ống (`65,8 pt` cách đầu mút) báo **`d_poly = 0,24 pt` — trông gần hơn 27× so với chính cút cong chạm đúng đầu mút (`6,50 pt`)**!
   - Công thức ngoại suy tuyến tính 2 dòng không cần sửa dataset: `ep0 = 1,5·pts[:,0] − 0,5·pts[:,1]`, `ep1 = 1,5·pts[:,-1] − 0,5·pts[:,-2]` giảm sai số **`6,36 pt → 0,014 pt` (chính xác hơn 454×)** và giữ nguyên nét cắt ngang nền ở **`65,81 pt`**.
2. **Thiên kiến xác nhận vòng tròn (confirmation bias) của `LearnedComponentBridgeV49`:**
   - `edge_gate` của v49 nhận trực tiếp `h_i, h_j` (đã mang sẵn dự đoán cục bộ của U-Net) và học `y_i & y_j` → trên `VME p2`, nó chấm `PICKED—PICKED` trung vị **`0,974`**, nhưng **cắt đứt 81,7% cạnh `PICKED—MISSED_LONG` cùng `layer_1` chạm đúng đầu mút (`med = 0,102`)**! Khi ống thẳng có `lg_unet = -3,5`, `edge_gate` cắt chính sợi dây cứu nó và kéo logit đi xuống tiếp (`-0,078`).
3. **Pha loãng softmax GAT bởi hàng chục nét nền cắt ngang & gộp chung 2 đầu mút:**
   - Thành ống `50966` có 19 cạnh đồ thị: 11 nét nền `w=0,30` cắt ngang (`kind=4, same_l1=0`) + 3 nét van ở giữa + chỉ 2 cạnh chạm đầu mút cùng `layer_1` (`p=0,993/0,999`). Softmax 1 tầng gộp tất cả làm loãng tín hiệu cùng `layer_1`, và gộp cả 2 đầu mút khiến một đầu chạm quạt/van kéo tụt đầu kia chạm cút cong đỏ.
   - `EdgeGatedDiffusion` không có giám sát cổng nên trên `VME p2` chấm cổng `PICKED—BG = 0,236 > PICKED—PICKED = 0,153`!
4. **Học yếu ở `StyleGlobal` (`layer_1`) & lệch phân phối khi fine-tune (exposure bias):**
   - `StyleGlobalV49` tăng `style_drop_p = 0,45` (phá vỡ nhóm `layer_1` gần nửa số bước train) và đặt cổng chiếu phụ thuộc `hn`: trên `VME p2` (nhóm `layer_1` thuần 92,6% ống!), nó đẩy `Picked` thêm **`+1,131`** nhưng chỉ đẩy `MissLong` cùng nhóm `layer_1` có **`+0,130`**.
   - Quan trọng nhất: khi warm-start từ `E155` trên 188 trang Train (`train F2 ~ 0,96+`), U-Net đã đoán đúng ~97% thành ống thẳng trên Train (`lg_unet > +3`) → các tầng đồ thị & `layer_1` phía sau **hầu như không bao giờ thấy một thành ống bị U-Net đoán sai `-3,5` nằm cạnh cút cong `+5,0`** trong lúc train, nên không bao giờ học được cách cứu nó ở OOD!
5. **Bất đối xứng 1 bên thành (2.png, 3.png, 50684 vs 50683, 49885 vs 49886):**
   - Trên 4/4 cặp thành song song bị đứt 1 bên, thành ngoài nối cung cút dài được chọn (`0,82–0,99`) còn thành trong nối cung cút ngắn bị bỏ (`0,08–0,34`) dù cả hai chạm đúng cùng một vách ngăn `p=0,998`. Thiếu cơ chế lan truyền xác suất rõ ràng qua khớp chạm đầu mút cùng `layer_1` (2 bước qua vách ngăn chung đồng bộ ngay hai thành song song thành 1 khối kín).

---

## 2. Đối chiếu kiến trúc SOTA Vector / CAD & GNN (`AGENTS.md §0.10`)

| Công trình gốc | Cơ chế lấy vào `OpenStroke51` | Cơ chế bỏ & lý do cho HVAC 0 PDF layer |
|---|---|---|
| **GAT-CADNet** *(Zheng et al., CVPR 2022)* + **HGT / Relational GAT** *(Hu et al., WWW 2020)* | Tách kênh truyền tin **cùng `layer_1` chạm đầu mút** vs **khác `layer_1` chạm đầu mút** vs **chạm thân T-junction**, dùng **đầu mút thật đã khôi phục (`d_ep_true`)** và tổng hợp **tách 2 đầu mút (`End-0` / `End-1`)** bất biến đảo chiều `[mean, max, |diff|]`. | Không dùng `layer_id` của CAD/PDF; thay bằng `layer_1` trực quan tính động từ `(stroke_rgb, fill_rgb, log_width, has_stroke, has_fill, draw_type)`. |
| **Correct-and-Smooth (C&S)** *(Huang et al., ICLR 2021)* + **CRF-as-RNN** *(Zheng et al., ICCV 2015)* | Tách rõ **Stage-1 local logit `z0`** và **Stage-2 Iterative Belief Refiner (`K = 6` bước lan truyền belief vô hướng trên đồ thị `layer_1` + đầu mút)** với ma trận trọng số cặp cạnh `a_ij` có giám sát biên. | Bỏ chuẩn hóa cố định cứng không học của C&S (gây tràn nền `24k–99k pt` trên Val13 đơn sắc); thay bằng cổng hình thái học `a_ij` **tách rời khỏi `z0`/`h_unet`** (triệt tiêu hoàn toàn confirmation bias của v49). |
| **SymPoint-V2** *(Liu et al., CVPR 2024)* | Gộp ngữ cảnh cấp nhóm `layer_1` toàn cửa sổ **có trừ bản thân (Leave-One-Out)** kết hợp độ chi phối trang (`l1_page_len_share`) để tự phân biệt bút vẽ ống chuyên biệt (`VME`) với bút đen đơn sắc dùng chung (`VNG-2`, `NOCOLOR`). | Bỏ hoàn toàn phụ thuộc layer OCG của CAD; dùng xác suất Stage-1 rõ ràng (`l1_loo_pos_len_share`, `l1_loo_hi_len_share`) thay vì chỉ mean latent `h`. |
| **Masked Graph Autoencoder / Denoising Belief Training** *(Hou et al., KDD 2022)* | **Stochastic Local-Belief Masking** chỉ khi train: chủ động làm mù `z0` (`-4,5..-0,5`) trên 1 thành của object `oinst` hoặc cả 1 đoạn `Duct` kề cút cong, đồng thời chèn gai dương giả (`+0,5..+3,5`) trên 3% nét nền/hộp kín để ép `Layer1BeliefRefiner` học cả cứu thành thiếu lẫn dập nhiễu miệng gió/vạch kẻ. | Không che đặc trưng đầu vào toàn mạng (tránh làm chậm hội tụ U-Net đang mạnh ở `E155`); chỉ che tín hiệu `z0_in` vào bộ tinh chỉnh belief, đồng thời giữ `loss(z0)` nguyên sạch. |

---

## 3. Kiến trúc `OpenStroke51` & Luồng dữ liệu

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer (47D + 16 điểm + đồ thị g5) + live layer_1 (màu, độ dày, kiểu)"/]
  EP["exact_endpoints_from_pts (0 params)<br/>Khôi phục đầu mút thật 1,5·p0 − 0,5·p1 (sai số 6,36 → 0,014 pt)"]
  IMG["ImageBranchV51 (+4,2K): nguyên ImageBranchV48 (E155) + proj_true_ep đọc FPN tại đúng 2 đầu mút thật"]
  UNET["Thân PTv3 U-Net + BidirectionalPathEncoder + 18D topo_mlp (100% E155)"]
  JGEO["directed_junction_geometry_v51 (0 params)<br/>Giữ nguyên geo6/ext6/dir4 (parity E155) + 10D geo_l1 (same_l1, near_l1, d_ep_true, d_poly_true, ep_deg, end_slot)"]
  GAT["GraphAttentionV51 × 4 (+2,7K zero-init geo_l1) + StyleAndGlobalVirtualContext (style_drop_p=0,25) + ComponentVirtualBridge + EdgeGatedDiffusion"]
  L1EP["Layer1EndpointBlock (+21,8K, zero-init)<br/>Truyền tin tách riêng End-0 / End-1 chỉ trên cạnh chạm đầu mút cùng layer_1 (chống loãng bởi hatch cắt ngang) + kênh khác layer_1 ưu tiên thấp hơn"]
  Z0["Stage-1 Head: z0 = head(h)  [0,35 × main_loss(z0) trên z0 sạch]"]
  AFF["Layer1AffinityNet (+11,1K, 0 confirmation bias!)<br/>Chỉ đọc hình thái cục bộ bất biến dihedral (22D + path_enc.detach + topo_feat) + geo_l1 — KHÔNG đọc h_unet/z0<br/>Dự đoán a_ij ∈ (0,1), giám sát bởi l1_affinity_loss (0,15×BCE, trọng số 2× trên biên same_l1)"]
  MASK["Training-only BeliefMasking (50% batch): che z0 của 1 thành/1 Duct (→ −4,5..−0,5) + gai giả nền (→ +0,5..+3,5) + 20% gộp đơn sắc"]
  CRF["Layer1BeliefRefiner (+8,9K, K=6 bước, zero-init)<br/>1) Same-layer_1 2-End Belief (max/min/mean/both)<br/>2) Cross-layer_1 EP Belief + T-junction riêng<br/>3) Unbiased Geometric Same-layer_1 EP-CC (LOO)<br/>4) Whole-Window layer_1 Cohort Belief (LOO + page_share)<br/>→ b_{t+1} = b_t + gate · Δb"]
  OUT[/"z_final (BCE + Lovász + closure_loss) + zero-init belief_to_h → edge_mlp & group_head (HVAC 6cls)"/]

  IN --> EP & IMG & UNET & JGEO & AFF
  EP --> IMG & JGEO
  IMG --> UNET --> GAT --> L1EP --> Z0
  JGEO --> GAT & L1EP & AFF
  Z0 --> MASK --> CRF --> OUT
  AFF --> CRF
```

### Khởi tạo & tương thích
- `OpenStroke51` kế thừa trực tiếp **`OpenStroke48`** (`openstroke/models/openstroke51.py`), giữ nguyên 100% khóa trọng số `E155` (`openstroke48`) và không bật các nhánh v49 (`cc_v49`, `style_v49`, `poly_tee_v49`, `img_hi_v49`, `page_gate`).
- Mọi nhánh chiếu mới (`img.proj_true_ep_*`, `gat.*.geo_l1_b/v`, `l1_ep_blk.out`, `belief_refiner.step_out`, `belief_refiner.belief_to_h`) đều **zero-init** → **Step-0 parity tuyệt đối (`max|diff| < 1e-5`)** khi nạp checkpoint `E155` (và hỗ trợ warm-start sạch từ cả `E151`, `E155`, `E164`).
- Chi phí bổ sung đo thực tế: **`+48.667` tham số (`+0,28%`, `17.514.562 → 17.563.229`)**: `img.proj_true_ep_*` (`+4.160`), `gat.*.geo_l1_*` (`+2.720`), `l1_ep_blk` (`+21.766`), `l1_aff` (`+11.085`), `belief_refiner` (`+8.936`). 6 bước lan truyền belief chạy trên đại lượng vô hướng 1D (`< 1 ms`/batch GPU, 0 đồng bộ GPU→CPU).

---

## 4. Dữ liệu, công thức train, đối chứng & ablation

- **Dữ liệu:** `datasets/e13_v7_clean` (`188` Train + `13` Val đóng băng, không đổi split, không sửa GT).
- **Công thức mặc định `model=openstroke51`:**
  - `no_layers=True`, `feature_drop=layer_stats` (**tuyệt đối 0 dùng PDF OCG layer**).
  - `ribbon_canon=False` (đầu vào không mất thông tin F279), `ribbon_aug=0.25`, **`heavy_pen=0.0`** (đã chứng minh có hại ở F282).
  - `style_drop_p=0.25` (thay `0.45` của v49), `restyle_mode=robust`, `restyle=0.7`, `paste=0.5`, `paste_mode=fg`, `neg_boxes=0.45`, `closure=0.5`, `viewer_share=0.65`.
  - Loss bổ sung: `0,35 × main_loss(z0)` (neo Stage-1) + `0,15 × l1_affinity_loss(a_ij)` (hình thái + `layer_1`, không confirmation bias).
  - `belief_mask_p=0.50` (chỉ khi train: che có cấu trúc theo `oinst`/thành thẳng + gai âm khó + 20% gộp đơn sắc `layer_1`).
  - Khởi tạo từ **`E155/fold0/best.pt`**, `epochs=15`, `lr0=0,0005` tự động khi truyền `weights=` (thân `E155` học nhẹ ở `5e-4`, ResNet18 ở `5e-5`, còn các khối mới của `OpenStroke51` nhận `lr_scale=2,0` → `1e-3` trong `trainer.param_groups` để hội tụ nhanh trong 15 epoch mà không phá độ sạch miệng gió của `E155`).
- **Đối chứng & Ablation:**
  - **Đối chứng sẵn có:** `E155` (`openstroke48`, `e13_v6`), `E164` (`openstroke49`, `e13_v7_clean`, `ribbon_aug=0.25`), `E164c` (`openstroke49`, no aug), và `E165` (`openstroke48` trên `e13_v7_clean`, `H184`).
  - **Run chính `E166` (`H185`):** `model=openstroke51`, `weights=E155/fold0/best.pt`, `epochs=15`.
  - **Ablation `E166b` (`H186`, chạy sau nếu `E166` đạt):** tắt `belief_mask_p=0` (chỉ đổi đúng 1 biến) để định lượng riêng đóng góp của Denoising Belief Masking.

---

## 5. Kỳ vọng định lượng (ghi TRƯỚC khi train GPU — *chưa đo GPU*)

Tất cả thước đo chấm cùng giao thức ở ngưỡng `0,65` (`Val13` TTA ×8; `OOD5` & `VME p2–p3` bằng `tools/eval_ood_hvac.py` TTA ×1):

| Thước đo | Mốc `E155` | Mốc `E164 last` | **Kỳ vọng `E166` (`os51`)** | Tiêu chí ĐẠT (`H185`) | Tiêu chí BÁC BỎ |
|---|---:|---:|---|---|---|
| **Val13 F2 nét (TTA ×8)** | `0,9487` | `0,946` | **`≥ 0,948`** | `≥ 0,944` (chấp nhận tụt ≤ 0,5% theo §0.16) | `< 0,938` |
| **VME p3 thành thẳng `L≥40 pt` (`17` thành mục tiêu)** | `13 / 17` (`2` cặp đứt 1 bên) | `7 / 17` | **`≥ 16 / 17`** (`50309/50310`, `50543/50544`, `50966/50971`, `50683/50684`, `49885/49886` đều kín 2 thành) | **`≥ 15 / 17`** và `0` cặp bị đứt 1 bên trong 4 cặp mục tiêu, `bg_FP ≤ 200 pt` | `< 14 / 17` hoặc `bg_FP > 1.500 pt` |
| **VME p2 thành thẳng `3649/3650` & `duct_R`** | `0,639 / 0,317`, `R 0,277` | `0,128 / 0,039`, `R 0,296` | Cả 2 thành `≥ 0,80`, `bg_FP ≤ 200 pt` | Cả `3649` & `3650 ≥ 0,65`, `bg_FP ≤ 500 pt` | Cả 2 vẫn `< 0,65` |
| **OOD `PDF da ghep (2)` (`wall_R` / `bg_FP`)** | `0,673` / `254 pt` | `0,494` / `1.442 pt` | **`wall_R ≥ 0,68`**, `bg_FP ≤ 600 pt` | `wall_R ≥ 0,62` & `bg_FP ≤ 1.000 pt` | `wall_R < 0,55` hoặc `bg_FP > 2.000 pt` |
| **OOD `0875-MVAC` miệng gió `*AG`** | `2 pt` | `1.384 pt` | **`≤ 300 pt`** | **`≤ 500 pt`** | `> 1.500 pt` |
| **OOD5 stress `ribbon` (`duct_R` TB)** | `0,000` | `0,306 (0,91×)` | **`≥ 0,85 × duct_R` thường** | **`≥ 0,80 × duct_R` thường** | `< 0,20` |

*Không nới tiêu chí sau khi có số. Chưa train GPU: mọi con số trên là kỳ vọng ghi trước.*

---

## 6. Lệnh train Colab (`E166`, gọn theo `AGENTS.md §0.11`)

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke51 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke51_HVAC \
  name=e166_os51_hvac_layer1
```

Kiểm tra nhanh trong log Colab trước khi chạy hết:
- `inputs ... no_layers=True ... ribbon_canon=False`
- `classes [region] binary sigmoid head  (adapted: viewer_share=0.65, ribbon_aug=0.25)` (**không** có `heavy_pen`)
- Cột loss có `s1` (Stage-1 anchor) và `aff` (unbiased `layer_1` affinity).

Sau khi có checkpoint, chấm đồng thời đủ 4 nhóm dữ liệu ở máy:

```bash
py -3.12 tools/eval_ood_hvac.py --model e166=<run>/fold0/last_deploy.pt --model e166b=<run>/fold0/best_deploy.pt
py -3.12 tools/eval_ood_hvac.py --stress ribbon --model e166=<run>/fold0/last_deploy.pt
py -3.12 tools/eval_ood_hvac.py --pdf "F:\Downloads\1. VME-HH1-TAHK.pdf:2" --pdf "F:\Downloads\1. VME-HH1-TAHK.pdf:3" --model e166=<run>/fold0/last_deploy.pt --model e155=F:\Downloads\e155_os48_hvac_v6\fold0\last_deploy.pt
```

---

## 7. Kiểm thử

Đã chạy trên CPU 1 luồng (`OMP_NUM_THREADS=1`):
- **`tests/test_os51.py` — 7/7 passed:**
  1. `test_exact_endpoints_and_geo_l1_accuracy_dihedral_reversal_invariance`: khôi phục đầu mút thật `< 1e-4 pt` trên thành `200 pt`, không ngoại suy quá góc trên hình đóng kín (`closed_ends=1`), bất biến đảo chiều & xoay 90°.
  2. `test_openstroke51_step0_parity_from_os48_and_clean_warmstart_from_os49_and_zero_pdf_layer`: Step-0 parity `< 1e-5` từ `OpenStroke48` trên `logits`, `last_edge`, `last_h`; thay/xáo `b["layer"]` lệch **`0,0`** (0 PDF layer); warm-start sạch từ `OpenStroke49`; round-trip `from_config`.
  3. `test_real_e155_checkpoint_step0_parity_if_available`: Step-0 parity `< 1e-5` trên chính trọng số thật `E155/fold0/best.pt`.
  4. `test_layer1_affinity_zero_confirmation_bias_and_module_invariances`: cộng `+50` vào bias `self.head` (đổi mạnh `z0`) làm `Layer1AffinityNet` lệch **`0,000000`** (triệt tiêu confirmation bias); bất biến đảo chiều & dihedral rot90 cho `Layer1EndpointBlock`, `Layer1AffinityNet`, `Layer1BeliefRefiner`.
  5. `test_openstroke51_training_smoke_all_gradients_multiclass_and_zero_edges`: 5 bước train với `BeliefMasking + s1 + aff + closure + edge` có gradient hữu hạn khác 0 ở mọi khối mới; an toàn với batch 0 cạnh và đa lớp `K=3`.
  6. `test_openstroke51_params_cli_trainer_param_groups_and_ribbon`: đúng `+48.667` params, `lr_scale=2,0` cho khối mới (`0,1` cho ResNet, `1,0` cho thân), mặc định CLI (`ribbon_canon=False, ribbon_aug=0,25, heavy_pen=0,0, style_drop_p=0,25, belief_mask_p=0,50`), `Trainer.build_model` từ cả `E155` & `E164`, và `strip(..., half=True)` round-trip.
  7. `test_openstroke51_broken_wall_rescue_and_isolated_fp_suppression`: cứu thành ống bị U-Net đoán `-3,0` lên `> +1,5` qua 2 đầu mút cùng `layer_1` (`a_ij > 0,80`), giữ hatch cắt ngang `< -1,5` (`a_ij < 0,25`) và dập hộp FP cô lập `+2,0` xuống `< -0,5`.
- **Hồi quy trên CPU 1 luồng — 119/119 passed (`0` lỗi):** `test_os51` (7), `test_os49` (4), `test_os48` (9), `test_os47_fire3` (7), `test_torch_free_post` (1), `test_deploy_api` (7), `test_v2` (61), `test_perf_parity` (9), `test_os41` (8), `test_f279_ribbon` (6).

## 8. Kết quả thật

**Lần chạy 1 `e166_os51_hvac_layer12` (user, A100 80 GB, 2026-12-02): dừng vì hết VRAM ở epoch 3 (F284).**

| Epoch | GPU_mem | F2 nét Val13 (thr) | mx GT / Viewer | 6cls GT / Viewer | fitness |
|---|---|---|---|---|---|
| 1 | 78,6G (suýt OOM ở bước 78) | 0,945 (0,65) | 0,891 / 0,890 | 0,895 / 0,856 | 0,9046 |
| 2 | 70,1G | 0,948 (0,95) | 0,904 / 0,887 | 0,900 / 0,856 | 0,9059 |
| 3 | 72,2G → OOM ở bước 71 khi backward | — | — | — | — |

- Model học bình thường; thời gian khoảng 460 s / epoch (E155 khoảng 210 s).
- Nguyên nhân OOM: thân E155 vốn đã chạm 74,5 GB. Các khối mới chạy trên từng liên kết cộng thêm khoảng 7 GB mỗi batch
  (`research/probes/os51_memory_probe.py`).
- Đã sửa (F284): tính lại các khối chạy trên liên kết khi backward. Toán học không đổi, bộ nhớ giữ cho backward 11,55 → 3,39 GiB mỗi cửa sổ.
- H185 chưa kết luận. Chạy lại `e166r_os51_hvac_layer1` bằng đúng lệnh ở §6, đổi `name`.
- Đánh giá F284 (Val13): cổng `same_l1 ∧ chạm đầu–đầu` chỉ chạm 16–19 % cạnh bị sót của object thiếu cạnh. Phần lớn cạnh bị sót là nét ngắn
  chạm chữ T hoặc chạm góc, thường khác kiểu nét. Xem OpenStroke52 (`docs/OPENSTROKE52.md`, H187).

**Lần chạy 2 `e166_os51_hvac_layer16` (user, A100, 2026-12-03, có tính lại khi backward; 15 epoch, 2,40 h, F287):**

- VRAM 36,8–51,4G, 2,4–2,7 s / bước (~8 phút / epoch).
- best.pt = epoch 14, last.pt = epoch 15. Cả hai giống nhau trong mọi số dưới đây.

| Val13 (TTA ×8) | E155 | E164 | E166 |
|---|---|---|---|
| F2 nét ở ngưỡng tốt nhất của từng model (dò lại tới 0,995) | 0,9491 @0,45 | 0,9508 @0,35 | **0,9543** @0,85–0,90 |
| F2 nét theo log (GT5 / Viewer8) | 0,949 (0,935 / 0,960) | 0,949 (0,932 / 0,962) | **0,952 (0,940 / 0,963)** |
| Object strokes / mx / 6cls (cả 13 trang) | 0,841 / 0,868 / 0,830 | 0,880 / 0,898 / 0,875 | 0,874 / 0,893 / **0,882** |
| 6cls GT5 / Viewer8 | 0,812 / 0,842 | 0,891 / 0,862 | **0,897 / 0,871** |
| Object thiếu cạnh @ngưỡng checkpoint | 0,108 | 0,121 | **0,105** |
| POLY sau hậu kỳ (13 trang) | 0,9016 | 0,9063 | **0,9070** |

OOD mù (`tools/eval_ood_hvac.py`, ngưỡng checkpoint, proxy theo layer):

| | E155 | E164 | E166 |
|---|---|---|---|
| PDF ghép: `duct_R` / `bg_FP` | 0,448 / 270 pt | 0,388 / 1.426 pt | 0,425 / **2.066 pt** (2.064 pt là vạch kẻ ô đỗ xe) |
| 0875: `duct_R` / `bg_FP` | 0,663 / 285 pt | 0,644 / 800 pt | 0,649 / 283 pt (miệng gió `*AG` 0 pt; last: `EAG` 27 pt) |
| 9062: `duct_R` / `bg_FP` | 0,219 / 0 | 0,198 / 0 | 0,201 / 0 |

Công cụ OOD dừng ở trang thứ 4 (`2D.pdf`, exit 127), nên 2D, MB TH4 và M-MH chưa có số.

User dùng thực tế (checkpoint epoch 7): tổng quát và bắt đủ nét tốt hơn các bản trước; bắt được 3 bản hình học giống nhau chỉ khác
màu chút.

**Kết luận H185 theo tiêu chí ghi trước:**

| Tiêu chí | Kết quả |
|---|---|
| Val13 ≥ 0,944 | đạt |
| 0875 `*AG` ≤ 500 pt | đạt |
| PDF ghép `bg_FP` ≤ 1.000 pt | không đạt (2.066 pt) |
| PDF ghép: tiêu chí bác bỏ `bg_FP` > 2.000 pt | chạm, sát ngưỡng; nguồn là vạch kẻ ô đỗ xe |
| VME p3 thành thẳng, stress ribbon | chưa đo (cần công cụ đo thành theo id của thẻ, chưa có trong repo) |

H185 vì vậy là **bác bỏ theo đúng một tiêu chí OOD**, dù mọi số trên Val13 và nhận xét thực tế của user đều tốt hơn E155 / E164. Không nới
tiêu chí sau khi có số. Điểm yếu cần xử lý ở bản sau: vạch kẻ ô đỗ xe trên PDF ghép (cùng loại lỗi F279). App có thể dùng E166 cho bản vẽ
không có bãi xe.

## 9. Điểm yếu dự kiến & hướng tiếp theo

- Nếu `VME p3` vẫn còn sót ống dài cô lập không chạm cút cong (ví dụ 1 đoạn nối thẳng giữa 2 hộp quạt không có cút cong): hướng kế là thêm **cạnh đối diện song song cùng `layer_1` có khoảng cách kênh 3–40 pt** (chỉ cho cặp nét dài song song, không áp cho hộp kín/nan chớp để tránh lỗi `facing_edges` của E147).
- Sau khi `E166` chứng minh tăng tổng quát trên HVAC, mở rộng cùng cơ chế `exact_endpoints` + `Layer1BeliefRefiner` sang FIRE và PLUMBING.
