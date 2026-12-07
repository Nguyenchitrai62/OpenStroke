# OpenStroke49 — Heterophily-Safe CAD Vector + Stride-2 High-Res Raster + Exact Polyline T-Junction + Whole-Page Gate

> **Trạng thái:** Thiết kế & triển khai trước GPU (`E160`), kế thừa 100% thân `OpenStroke46 / 48` (warm-start exact Step-0 parity, `+27.168` tham số = `+0,16%`, tổng `17,51M`). Dùng chung phổ quát cho **HVAC (2D đa giác)**, **FIRE (1D đa lớp)** và **PLUMBING (1D nhị phân)** — 0 layer PDF.

---

## 1. Bằng chứng lỗi của `OpenStroke48` (`E158` & `E159`)

Trên 39 trang Val đóng băng của PLUMBING (`204.768 pt`), `OpenStroke48` đã đạt kết quả rất cao trên phần GT người chấm sạch (**`val_sql_pr = 0,895` ở Ep 8 `E159`**, **`0,893` Line Objects** ở `E158`, `FP:val_neg_sch` giảm **`-85%`** còn `3.325 pt`), nhưng bị chặn trần ở **`0,746–0,751`** tổng thể (`val_lan_tc0 = 0,732`, `val_lan_tc2 = 0,665–0,735`).

Kiểm toán định lượng 100% ngân sách lỗi (`47.680 pt` FN + `69.911 pt` FP trên `E158`) + 4 phép đo chẩn đoán kiến trúc (`probe_os48_arch_bottlenecks.py`) đã chỉ đúng **4 nút thắt kiến trúc gốc** của `OpenStroke48`:

1. **Bẫy gộp tường đồng màu (`Probe 3` — chiếm `13.826 pt` = `29,0%` tổng FN / `40%` FN thật):**
   - `ComponentVirtualBridge` (`e_sw`) chạy Shiloach-Vishkin CC cứng theo cùng `(rgb, width)` trước khi học biên ống–tường; đồng thời `StyleAndGlobalVirtualContext` lấy trung bình `mean_h` đồng đều trên toàn bộ nhóm style.
   - Trên bản vẽ đơn sắc mà ống trùng nét+màu với 87–90% tường (`whitex_p002/008`, một phần `parkcity`, `shilla_p019`), `e_sw` gộp ống với 15.000 nét tường thành 1 cụm khổng lồ và dìm Recall về gần `0`:
     - `whitex_p008`: cụm sạch (`≥50%` purity) đạt **`R = 0,795`** (`12.550 pt`) vs cụm bị `e_sw` gộp tường (**`R = 0,000`**, `2.541 pt`).
     - `shilla_p019`: cụm sạch **`R = 0,712`** vs cụm gộp tường (**`R = 0,043`**, `749 pt`).
     - `parkcity_p007`: cụm sạch **`R = 0,978`** vs cụm gộp tường (**`R = 0,071`**, `188 pt`).
2. **Mù khoảng cách T-junction trên thân ống dài (`Probe 2` — chiếm `~16,1k pt` FN thật cùng nhánh 45°):**
   - `directed_junction_geometry` chỉ đo 4 cặp đầu mút `(ep0, ep1)`. Khi ống nhánh T-join vào giữa thân ống hành lang dài `466 pt`, dù `graph.py` đã có `tee_edges`, `d_ep` báo sai tới **`222 pt`** thay vì **`0,0 pt`**:
     - `whitex_p002`: **`44,2%`** cạnh T ống–ống báo `d_ep > 10 pt` (`13,3% > 50 pt`, tối đa `215 pt`).
     - `shilla_p019`: **`28,9%`** báo `d_ep > 10 pt` (`8,1% > 50 pt`, tối đa `222 pt`).
     - `doc000269_p0004`: **`26,1%`** báo `d_ep > 10 pt`.
3. **Độ phân giải ảnh CAD dừng ở stride-4 (`4,7 pt/px`) & mù bối cảnh toàn trang trên tờ lớn (`Probe 4`):**
   - `ImageBranchV48` FPN dừng ở `/4` (`4,7 pt/px`), làm mờ ống mảnh `0,36 pt`, nét đứt `3–4 pt` (`sheraton_p111`), chấm `1,4 pt` (`CPG-PS-ST`) và ký hiệu thiết bị vệ sinh/van.
   - `12/39` trang Val vượt `65.536` nét (`shilla_p019` `240k` = 4 cửa sổ, `doc000270` `322k` = 5 cửa sổ), nhưng 4 nút ảo `v_tokens` không nhận thông tin bối cảnh toàn tờ giấy và không có giám sát trực tiếp phân loại mặt bằng vs sơ đồ nguyên lý (`val_neg_sch`).
4. **Bài học cân chỉnh loss từ `E159`:**
   - Hạ `label_smoothing` quá sâu (`0,015 → 0,003`) làm `train3` overfit nhanh (`0,932` ngay Ep 8 vs `0,881` ở `E158`).
   - Trọng số Lovász `(L + 1)^0,5` quá gắt đã đẩy `val_sql_pr` lên `0,895` nhưng dìm nét đứt ngắn `3–5 pt` ở `val_lan_tc0` (`-0,027`).

---

## 2. Đối chiếu kiến trúc SOTA Vector / CAD & GNN (`AGENTS.md §0.10`)

| Công trình gốc | Cơ chế lấy vào `OpenStroke49` | Cơ chế bỏ & lý do cho CAD không layer |
|---|---|---|
| **FAGCN** *(Bo et al., AAAI 2021 — Frequency Adaptive GCN)* | Tách tín hiệu tần số thấp + **tần số cao tương phản (`h_i − c_cc`)** trong `LearnedComponentBridgeV49` để chống oversmoothing dị chất (heterophily) khi ống chạm tường cùng style. | Bỏ chuẩn hóa đối xứng tĩnh `D^{-1/2}AD^{-1/2}` toàn đồ thị; thay bằng cổng cạnh học trực tiếp từ biên `y_i == y_j`. |
| **Gated GNN / Edge-Boundary Supervision** *(Bresson & Laurent; GAT-CADNet CVPR 2022)* | Giám sát trực tiếp **cổng biên tiền cảnh `fg_boundary_loss`** (`y_i == y_j` trên mọi cạnh kề ít nhất 1 nét dương, tự động từ `b["label"] > 0`, 0 nhãn phụ) để cắt đứt cạnh ống–tường (`g_cc → 0`) trước khi chạy Shiloach-Vishkin CC. | Bỏ yêu cầu nhãn instance `oinst` (chỉ có ở HVAC) nên chạy phổ quát cho cả HVAC, FIRE và PLUMBING. |
| **CADTransformer / SymPoint-V2** *(CVPR 2022 / CVPR 2024)* | **Hình học tiếp xúc chính xác điểm–đoạn thẳng trên 16 điểm lấy mẫu** (`d_poly` + tiếp tuyến cục bộ tại đúng đoạn chạm + cờ `interior_hit`) và **Multi-Prototype Attention Style Pooling** có cổng độ thuần style (`impurity gate`). | Bỏ phụ thuộc CAD layer ID của `SymPoint-V2` LFE (vì bài toán bắt buộc 0 layer); dùng live visual style có cổng chống nhiễu khi style chiếm `> 25%` trang. |
| **Exphormer** *(Shirzad et al., ICML 2023)* + **HRNet / FPN-P2** | Nạp **mô tả bối cảnh toàn tờ bản vẽ 6D bất biến dihedral** vào `v_tokens` + đầu phụ **`PageGate`** giám sát mặt bằng vs sơ đồ âm; bổ sung nhánh chi tiết CAD **stride-2 (`CADStemV3 /2`)** tăng gấp đôi độ phân giải không gian (`2,3 pt/px`). | Không chạy full-resolution ResNet stride-2 (tốn VRAM); dùng nhánh DWConv nhẹ `24→32ch` chỉ `~18K` tham số. |

---

## 3. Kiến trúc `OpenStroke49` & Luồng dữ liệu

```mermaid
flowchart TB
  IN[/"Nét vector (47D + 16 điểm + đồ thị g5) + bối cảnh toàn trang 6D"/]
  IMG["ImageBranchV49: ResNet18-FPN (/4) + CADStemV2 + CADDetailV3 (/2 stride-2, +18K)"]
  UNET["PTv3 U-Net 5 tầng + BidirectionalPathEncoder + 18D topo_mlp"]
  DJG["directed_junction_geometry_v49 (0 params)<br/>Khoảng cách điểm-đoạn thẳng 16 điểm chính xác d_poly = 0,0pt + tiếp tuyến cục bộ"]
  GAT1["GraphAttentionV48 × 2 (trạng thái cạnh 32D CEE)"]
  STY["StyleGlobalV49 (+25K): 2-Prototype Attention Style Pool + Impurity Gate<br/>+ 4 nút ảo v_tokens gắn bối cảnh toàn trang 6D + PageGate (BCE cấp trang)"]
  CC["LearnedComponentBridgeV49 (+14K): Cổng cạnh biên học (fg_boundary_loss)<br/>→ Shiloach-Vishkin CC sạch tường + đọc tương phản FAGCN (h − c_cc)"]
  GAT2["GraphAttentionV48 × 2 + EdgeGatedDiffusion (8 bước APPNP)"]
  OUT[/"Logit nét (1 / K lớp) + PageGate logit + EdgeBoundary logit + (Edge/Group HVAC)"/]

  IN --> IMG & UNET & DJG
  IMG --> UNET --> GAT1
  DJG --> GAT1
  GAT1 --> STY --> CC --> GAT2 --> OUT
```

### Tương thích & Khởi tạo
- `OpenStroke49` kế thừa trực tiếp `OpenStroke48` (`openstroke/models/openstroke49.py`).
- Toàn bộ trọng số từ `OpenStroke41/44/45/46/47/48` load trực tiếp 1:1 qua `load_weights(..., new_heads=True)`.
- Mọi đầu chiếu mới (`proj_hi`, `proj_hi_ep`, `StyleGlobalV49.out`, `page_mod`, `LearnedComponentBridgeV49.out`) đều **zero-init** → Step-0 parity chính xác với checkpoint nguồn.

### Tinh chỉnh Loss & Chống Overfit (Phổ quát)
- **Lovász nhị phân trọng số mềm `(length + 1)^(0,5·α)` (`= (L+1)^0,25`):** giữ sức nặng cho ống hành lang dài (`4,7×`) mà không dìm nét đứt ngắn `3–5 pt`.
- **`label_smoothing = 0,008`** (thay `0,003` bị overfit sớm ở `E159` và `0,015` bị sàn nền ở `E158`).
- **`fg_boundary_loss` (`0,15 × BCE` trên cổng cạnh `LearnedComponentBridgeV49`)** + **`page_gate_loss` (`0,15 × BCE` trên `v_tokens`)**.
- **`style_drop_p = 0,45`** (tăng từ `0,30`) để triệt tiêu overfit phong cách trên 23 dự án Train.
- **Thước đo báo cáo song song (không sửa Val đóng băng):** giữ nguyên 100% 39 trang Val `plumbing_v5` cho `all` / `all_pr` / `best.pt`, đồng thời log thêm hàng chẩn đoán **`all_clean_pr`** (loại chữ SHX gấp nhỏ & mũi tên tam giác khỏi tập chấm phụ để phản ánh đúng chất lượng ống thật).

---

## 4. Giả thuyết, Kỳ vọng định lượng & Tiêu chí Đạt / Bác bỏ (`E160`)

- **Đối chứng cùng tập `plumbing_v5` (39p Val đóng băng):**
  - `E158` (`OpenStroke48`, `plumbing_v4`, Ep 18 TTA ×8): `all = 0,751`, `all_pr = 0,770`, `val_sql_pr = 0,878` (`Line = 0,893`), `val_lan_tc0 = 0,742`, `val_lan_tc2 = 0,735`, `FP:val_neg_sch = 16.612 pt`.
  - `E159` (`OpenStroke48`, `plumbing_v5`, Ep 8): `all = 0,746`, `all_pr = 0,765`, `val_sql_pr = 0,895`, `val_lan_tc0 = 0,732`, `val_lan_tc2 = 0,665`, `FP:val_neg_sch = 3.325 pt`, `train3 = 0,932`.
- **Kỳ vọng định lượng ghi trước cho `E160` (`OpenStroke49`, `plumbing_v5`, 25 epoch):**
  - **Không còn sập `val_lan_tc2` ở Ep 3–8** (`val_lan_tc2 ≥ 0,78–0,83`, tăng mạnh trên `whitex_p002/008` và `shilla_p019` nhờ gỡ bẫy `e_sw` + sửa `d_poly` T-junction + `CADDetailV3 /2`).
  - **`val_sql_pr` ≥ `0,91–0,92`** (`Line Objects ≥ 0,92`).
  - **`FP:val_neg_sch` ≤ `1.500 pt`** (nhờ `PageGate` + `paste` purity).
  - **`all` (39p đóng băng cũ) ≥ `0,80–0,82`**, **`all_pr` ≥ `0,83–0,85`**, **`all_clean_pr` (ống thật) ≥ `0,86–0,89`** (`Line Objects ≥ 0,88–0,90`), và giảm gap `train3 − val` xuống `≤ 0,14`.
- **Tiêu chí bác bỏ:** Nếu `val_lan_tc2` vẫn tụt `< 0,73` hoặc `whitex_p008` cụm cùng màu vẫn `R < 0,40` → chạy ablation tách riêng `LearnedComponentBridgeV49` / `CADDetailV3` và xác nhận nút thắt số lượng dự án Train (`23` vs `45` của FIRE3).

---

## 5. Lệnh train Colab (`E160`)

```bash
!openstroke train \
  data=/content/plumbing_v5/plumbing_v5 \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=25 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Plumbing \
  name=e160_os49_plumbing_v5
```

---

## 6. Mở rộng `OpenStroke49` sang nhánh HVAC 2D (`E161`, `F273`, 2026-11-30)

### 6.1. Bằng chứng nhân quả (Causal Probes trên `E155` đóng băng)
Thí nghiệm can thiệp nhân quả trực tiếp trên 3 bản vẽ cùng mặt bằng (`2D.pdf`, `COLOR_MMH`, `NOCOLOR`) + OOD5 đã tách rạch ròi 2 nguyên nhân gốc gây sập trang đơn sắc và loang nền của `E155` (`OpenStroke48`):
1. **Gộp path đa mục khi xuất PDF đơn sắc (`70%` khoảng tụt `NOCOLOR`, `+0,180 F2` ZERO-SHOT):**
   - Ở `COLOR_MMH`, mỗi cổ `Chân rẽ vuông tròn` nằm trên 2 shape tách biệt (hình thang ngoài hồng 4 mục `p=0,998` + chữ V trong xám 2 mục `p=0,895`). Khi xuất đơn sắc `NOCOLOR` cùng bút đen `w=0,60`, AutoCAD/PyMuPDF gộp chúng thành **1 compound shape 6 mục** → `95/95` shape gộp sập `p: 0,677 → 0,021` và kéo tụt ống kề qua GAT/APPNP (`0,980 → 0,032`).
   - **Đã vá phổ quát ở tầng đầu vào (`F273`, `openstroke/geometry.py:canonicalize_shapes` + `infer.py` + `build.py` + `postprocess_hvac`/`postprocess_lines`):** tách shape `type == 's'` tại bước nhảy đứt đoạn (`> 0,35 pt`) và biên vòng kín `≥ 3` mục (bảo toàn 100% shape tô `f`/`fs`, 0 sửa tổng đoạn/tổng chiều dài, bất biến khi chạy lặp). Kết quả đo thật **ZERO-SHOT trên `E155` chưa retrain**: **`NOCOLOR 0,6593 → 0,8391 (+0,1798 F2)`** (`TP 514 → 699`), `2D +0,0005`, `COLOR_MMH +0,0003`, `0` tụt trên `0875`/`uat`/`dc4`.
2. **Sập kiểu đơn sắc đồng độ dày & loang nút chữ T (`30%` khoảng tụt còn lại `0,8391 → 0,9153 = +0,076` & sofa `VNG-2`):**
   - `COLOR_MMH` (`0,9153`) khi ép đen nguyên độ dày tụt còn `0,8850 (-0,030)`, ép đen + đồng độ dày tụt còn `0,8461 (-0,069)` vì ở `OpenStroke48` (`E155`), nhánh HVAC chỉ có `flat_p = 0,05`, `0%` gộp kiểu về bút nền chủ đạo, `StyleAndGlobalVirtualContext` trung bình đều (không có impurity gate cho bút đen `47,7%` trang), và `ComponentVirtualBridge` gộp CC cứng theo `e_sw` (loang 2 ghế sofa `VNG-2`).
   - **Giải pháp hợp nhất cho `E161`:** dùng trực tiếp thân **`OpenStroke49`** (`17.549.137` tham số, `+27.168 = +0,16%` so với `E155`, khớp `757/760` khóa + tự đệm 0 cho 3 khóa resize, giữ nguyên `edge_mlp + group_head`, tự động bật `StyleGlobalV49` impurity gate + `LearnedComponentBridgeV49` `fg_boundary_loss`/FAGCN + `ImageBranchV49` stride-2 `/2` + `d_poly` T-junction) **kết hợp `F273` `restyle_robust`** nâng cấp cho nhánh `region` (`flat_p=0,12`, tăng xác suất đơn sắc đồng độ dày lên `55%` khi `flat_w`, và gộp đơn điệu nhóm dày về độ dày nền chủ đạo `p=0,12` mà không bao giờ đảo `ống < nền`).

### 6.2. Kỳ vọng định lượng ghi TRƯỚC khi train GPU (`AGENTS.md §0.8, §0.15`, *chưa đo GPU*)

| Thước đo (cùng split `e13_v6` & hậu kỳ v19+F273, `canonicalize=True`) | Mốc `E155` (`@0,65`) | **Kỳ vọng `E161` (ep 10 pilot)** | **Kỳ vọng `E161` (ep 20 full)** | Đạt | Bác bỏ |
|---|---:|---:|---:|---|---|
| **Val13 LIVE Raw Stroke F2** (`all`) | `0,9487` | ≥ `0,950` | **≥ `0,955`** | ≥ `0,951` | < `0,946` |
| **Val13 LIVE 7cls Object F2** (`GT5 / VW8 / ALL13`) | `0,9074 / 0,8539 / 0,8758` | ≥ `0,910 / 0,858 / 0,880` | **≥ `0,918 / ≥ 0,866 / ≥ 0,888`** | `ALL13 ≥ 0,882` & `GT5 ≥ 0,912` | `ALL13 < 0,874` hoặc `GT5 < 0,905` |
| **Target `NOCOLOR` (với `canonicalize=True`)** | `0,8391` *(zero-shot)* | ≥ `0,875` | **≥ `0,895–0,908`** *(sát `COLOR_MMH 0,915`)* | **≥ `0,885`** (`+0,046` so với zero-shot) | < `0,850` |
| **Target `2D` / `COLOR_MMH`** | `0,9078 / 0,9153` | ≥ `0,908 / 0,915` | **≥ `0,915 / ≥ 0,918`** | Không tụt bản nào `> 0,002` | Tụt `> 0,005` |
| **Blind OOD5 (`VNG-2` sofa / `0875 *G` / `UAT` / `DC4`)** | `VD_T1 789 pt / *G 86 pt / 11/11 / 3/3` | `VD_T1 ≤ 450 pt` | **`VD_T1 ≤ 350 pt`, `*G ≤ 100 pt`, `UAT 11/11`, `DC4 3/3`** | `VD_T1 ≤ 450 pt` & `0` tụt OOD5 | `VD_T1 > 750 pt` hoặc `*G > 500 pt` |

- **Đối chứng GT-only (`AGENTS.md §0.13`):** chạy đối chứng `gt_only=true` trên cùng `openstroke49` khi chốt phiên bản chính thức.

### 6.3. Lệnh train Colab gọn (`E161`, `AGENTS.md §0.11`)

```bash
!openstroke train \
  data=/content/hvac_v6/e13_v6 \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke49_HVAC \
  name=e161_os49_hvac_v6
```
