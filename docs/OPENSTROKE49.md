# OpenStroke49: Heterophily-Safe CAD Vector + Stride-2 High-Res Raster + Exact Polyline T-Junction + Whole-Page Gate

Sổ cái: F270–F271 (`E158` / `E159` PLUMBING), **F273 (`E161` mở rộng HVAC 2D + `canonicalize_shapes` zero-shot)**.
Code: `openstroke/models/openstroke49.py` (`OpenStroke49`, `directed_junction_geometry_v49`, `ImageBranchV49`, `StyleGlobalV49`, `LearnedComponentBridgeV49`, `page_gate_loss`, `fg_boundary_loss`), `openstroke/geometry.py` (`canonicalize_shapes`), `openstroke/data.py` (`restyle_robust`). Model: `model=openstroke49`.
> **Trạng thái:** Thiết kế & triển khai trước GPU (`E160` PLUMBING, `E161` HVAC), kế thừa 100% thân `OpenStroke46 / 48` (warm-start exact Step-0 parity, **`+27.168` tham số = `+0,16%`**, tổng `17,51M` cho 1D `line` / `17,54M` cho 2D `region`). Dùng chung phổ quát cho **HVAC (2D đa giác)**, **FIRE (1D đa lớp)** và **PLUMBING (1D nhị phân)** — 0 layer PDF.

## 1. Bằng chứng

### Lỗi của `OpenStroke48` trên PLUMBING (`E158` & `E159`)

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

### Bằng chứng nhân quả trên HVAC 2D đơn sắc (Causal Probes trên `E155` đóng băng, `F273`, 2026-11-30)

Thí nghiệm can thiệp nhân quả trực tiếp trên 3 bản vẽ cùng mặt bằng (`2D.pdf`, `COLOR_MMH`, `NOCOLOR`) + OOD5 đã tách rạch ròi 2 nguyên nhân gốc gây sập trang đơn sắc và loang nền của `E155` (`OpenStroke48`):

1. **Gộp path đa mục khi xuất PDF đơn sắc (`70%` khoảng tụt `NOCOLOR`, `+0,180 F2` ZERO-SHOT):**
   - Ở `COLOR_MMH`, mỗi cổ `Chân rẽ vuông tròn` nằm trên 2 shape tách biệt (hình thang ngoài hồng 4 mục `p=0,998` + chữ V trong xám 2 mục `p=0,895`). Khi xuất đơn sắc `NOCOLOR` cùng bút đen `w=0,60`, AutoCAD/PyMuPDF gộp chúng thành **1 compound shape 6 mục** → `95/95` shape gộp sập `p: 0,677 → 0,021` và kéo tụt ống kề qua GAT/APPNP (`0,980 → 0,032`).
   - **Đã vá phổ quát ở tầng đầu vào (`F273`, `openstroke/geometry.py:canonicalize_shapes` + `infer.py` + `build.py` + `postprocess_hvac`/`postprocess_lines`):** tách shape `type == 's'` tại bước nhảy đứt đoạn (`> 0,35 pt`) và biên vòng kín `≥ 3` mục (bảo toàn 100% shape tô `f`/`fs`, 0 sửa tổng đoạn/tổng chiều dài, bất biến khi chạy lặp). Kết quả đo thật **ZERO-SHOT trên `E155` chưa retrain**: **`NOCOLOR 0,6593 → 0,8391 (+0,1798 F2)`** (`TP 514 → 699`), `2D +0,0005`, `COLOR_MMH +0,0003`, `0` tụt trên `0875`/`uat`/`dc4`.
2. **Sập kiểu đơn sắc đồng độ dày & loang nút chữ T (`30%` khoảng tụt còn lại `0,8391 → 0,9153 = +0,076` & sofa `VNG-2`):**
   - `COLOR_MMH` (`0,9153`) khi ép đen nguyên độ dày tụt còn `0,8850 (-0,030)`, ép đen + đồng độ dày tụt còn `0,8461 (-0,069)` vì ở `OpenStroke48` (`E155`), nhánh HVAC chỉ có `flat_p = 0,05`, `0%` gộp kiểu về bút nền chủ đạo, `StyleAndGlobalVirtualContext` trung bình đều (không có impurity gate cho bút đen `47,7%` trang), và `ComponentVirtualBridge` gộp CC cứng theo `e_sw` (loang 2 ghế sofa `VNG-2`).

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế `OpenStroke49` | Kỳ vọng (ghi TRƯỚC khi train) | Chứng minh sai |
|---|---|---|---|
| `e_sw` CC cứng gộp ống đồng màu vào 15.000 nét tường (`R = 0,000` trên `whitex_p008`) & loang sofa chữ T trên `VNG-2` | **`LearnedComponentBridgeV49`** (`+7,4K` vs v48): cổng cạnh học `edge_gate` giám sát tự động bởi `fg_boundary_loss` (`y_i == y_j`, 0 nhãn phụ) + chặn nút tường `deg ≥ 6` + đọc tương phản tần số cao FAGCN `(h_i − c_attn)` | `val_lan_tc2 ≥ 0,78–0,83` (không sập ở Ep 3–8); `VNG-2` `VD_T1 ≤ 350 pt` | `val_lan_tc2 < 0,73` hoặc cụm đồng màu `whitex_p008` vẫn `R < 0,40` hoặc `VD_T1 > 750 pt` |
| `d_ep` chỉ đo 4 cặp đầu mút nên báo sai `10–222 pt` trên `26–44%` cạnh T giữa thân ống dài | **`directed_junction_geometry_v49`** (`0` tham số mới): khoảng cách điểm–đoạn thẳng chính xác `d_poly = 0,0 pt` trên 15 đoạn của 16 điểm mẫu + tiếp tuyến cục bộ + bất đối xứng chữ T có dấu `tanh((d_ji − d_ij)/5)` | Phục hồi nhánh T trên `whitex_p002`, `shilla_p019`, `doc000269`; góp đưa `all_pr ≥ 0,83–0,85` | Không cải thiện nhánh chữ T (`all_pr` dậm chân ở `0,77`) |
| FPN `/4` (`4,7 pt/px`) làm mờ ống mảnh `0,36 pt`, nét đứt `3–4 pt`, chấm `1,4 pt` và ký hiệu thiết bị | **`ImageBranchV49` (`cad_hi` stride-2 `/2`, `+8,2K`)**: nhánh DWConv nhẹ (`4→24→32ch`, `2,3 pt/px`) đọc cả trung bình 16 điểm (`proj_hi_out`) và 2 đầu mút (`proj_hi_ep`), zero-init | Nâng Recall nét mảnh/nét đứt `val_lan_tc0` & `val_sql_pr ≥ 0,91–0,92`; HVAC `Val13 ALL13 ≥ 0,888` | HVAC `ALL13 < 0,874` hoặc `GT5 < 0,905` |
| `mean_h` đồng đều bị bút nền `48–90%` dìm; 4 nút ảo mù bối cảnh toàn trang trên tờ 240k–322k nét | **`StyleGlobalV49`** (`+11,5K` vs v48): 2-Prototype Attention Style Pooling + cổng độ thuần style `dom3` + bối cảnh toàn trang 6D vào `v_tokens` + đầu phụ **`PageGate`** (`page_gate_loss`) + `style_drop_p = 0,45` | `FP:val_neg_sch ≤ 1.500 pt`; HVAC `NOCOLOR ≥ 0,895–0,908` (sát `COLOR_MMH 0,915`) | `NOCOLOR < 0,850` hoặc `FP:val_neg_sch` không giảm |
| `label_smoothing = 0,003` overfit nhanh & Lovász `(L+1)^0,5` dìm nét ngắn `3–5 pt` | `label_smoothing = 0,008` + Lovász trọng số mềm `(L+1)^0,25` + `restyle_robust` `region` (`flat_p=0,12`, đơn sắc `55%`, gộp đơn điệu về nền `p=0,12`) | Giảm gap `train3 − val ≤ 0,14`; `all ≥ 0,80–0,82`, `all_clean_pr ≥ 0,86–0,89` | Gap vẫn `> 0,20` hoặc `2D`/`COLOR_MMH` tụt `> 0,005` |

### Đối chiếu kiến trúc SOTA Vector / CAD & GNN (`AGENTS.md §0.10`)

| Công trình gốc | Cơ chế lấy vào `OpenStroke49` | Cơ chế bỏ & lý do cho CAD không layer |
|---|---|---|
| **FAGCN** *(Bo et al., AAAI 2021 — Frequency Adaptive GCN)* | Tách tín hiệu tần số thấp + **tần số cao tương phản (`h_i − c_cc`)** trong `LearnedComponentBridgeV49` để chống oversmoothing dị chất (heterophily) khi ống chạm tường cùng style. | Bỏ chuẩn hóa đối xứng tĩnh `D^{-1/2}AD^{-1/2}` toàn đồ thị; thay bằng cổng cạnh học trực tiếp từ biên `y_i == y_j`. |
| **Gated GNN / Edge-Boundary Supervision** *(Bresson & Laurent; GAT-CADNet CVPR 2022)* | Giám sát trực tiếp **cổng biên tiền cảnh `fg_boundary_loss`** (`y_i == y_j` trên mọi cạnh kề ít nhất 1 nét dương, tự động từ `b["label"] > 0`, 0 nhãn phụ) để cắt đứt cạnh ống–tường (`g_cc → 0`) trước khi chạy Shiloach-Vishkin CC. | Bỏ yêu cầu nhãn instance `oinst` (chỉ có ở HVAC) nên chạy phổ quát cho cả HVAC, FIRE và PLUMBING. |
| **CADTransformer / SymPoint-V2** *(CVPR 2022 / CVPR 2024)* | **Hình học tiếp xúc chính xác điểm–đoạn thẳng trên 16 điểm lấy mẫu** (`d_poly` + tiếp tuyến cục bộ tại đúng đoạn chạm + cờ `interior_hit`) và **Multi-Prototype Attention Style Pooling** có cổng độ thuần style (`impurity gate`). | Bỏ phụ thuộc CAD layer ID của `SymPoint-V2` LFE (vì bài toán bắt buộc 0 layer); dùng live visual style có cổng chống nhiễu khi style chiếm `> 25%` trang. |
| **Exphormer** *(Shirzad et al., ICML 2023)* + **HRNet / FPN-P2** | Nạp **mô tả bối cảnh toàn tờ bản vẽ 6D bất biến dihedral** vào `v_tokens` + đầu phụ **`PageGate`** giám sát mặt bằng vs sơ đồ âm; bổ sung nhánh chi tiết CAD **stride-2 (`cad_hi /2`)** tăng gấp đôi độ phân giải không gian (`2,3 pt/px`). | Không chạy full-resolution ResNet stride-2 (tốn VRAM); dùng nhánh DWConv nhẹ `24→32ch` chỉ `8,2K` tham số (`cad_hi` `1,9K` + `proj_hi_out/ep` `6,3K`). |

## 3. Chi tiết

### Tương thích & Khởi tạo

- `OpenStroke49` kế thừa trực tiếp `OpenStroke48` (`openstroke/models/openstroke49.py`).
- Toàn bộ trọng số từ `OpenStroke41/44/45/46/47/48` load trực tiếp 1:1 qua `load_weights(..., new_heads=True)` (với `E155` HVAC: khớp `757/760` khóa + tự đệm 0 cho 3 khóa resize).
- Mọi đầu chiếu mới (`proj_hi_out`, `proj_hi_ep`, `page_ctx_proj`, `StyleGlobalV49.out`, `page_mod`, `LearnedComponentBridgeV49.out`) đều **zero-init** → Step-0 parity chính xác với checkpoint nguồn.
- Tổng tham số đo trực tiếp từ code (`pretrain=False`): **`17.505.527` (`17,51M`)** cho PLUMBING (`1cls`), **`17.505.657` (`17,51M`)** cho FIRE (`3cls`), và **`17.541.730` (`17,54M`; `17.549.137` khi giữ `recon` `7,4K` ở `pretrain=True`)** cho HVAC (`1cls + edge_head + group_head`) — tăng đúng **`+27.168` tham số (`+0,16%`)** so với `OpenStroke48`.

### Tinh chỉnh Loss & Chống Overfit (Phổ quát)

- **Lovász nhị phân trọng số mềm `(length + 1)^(0,5·α)` (`= (L+1)^0,25`):** giữ sức nặng cho ống hành lang dài (`4,7×`) mà không dìm nét đứt ngắn `3–5 pt`.
- **`label_smoothing = 0,008`** (thay `0,003` bị overfit sớm ở `E159` và `0,015` bị sàn nền ở `E158`).
- **`fg_boundary_loss` (`0,15 × BCE` trên cổng cạnh `LearnedComponentBridgeV49`)** + **`page_gate_loss` (`0,15 × BCE` trên `v_tokens`)**.
- **`style_drop_p = 0,45`** (tăng từ `0,30`) để triệt tiêu overfit phong cách trên 23 dự án Train.
- **Thước đo báo cáo song song (không sửa Val đóng băng):** giữ nguyên 100% 39 trang Val `plumbing_v5` cho `all` / `all_pr` / `best.pt`, đồng thời log thêm hàng chẩn đoán **`all_clean_pr`** (loại chữ SHX gấp nhỏ & mũi tên tam giác khỏi tập chấm phụ để phản ánh đúng chất lượng ống thật).

### Mở rộng sang nhánh HVAC 2D (`E161`, `F273`)

- Dùng trực tiếp thân **`OpenStroke49`** giữ nguyên `edge_mlp + group_head`, tự động bật `StyleGlobalV49` impurity gate + `LearnedComponentBridgeV49` `fg_boundary_loss`/FAGCN + `ImageBranchV49` stride-2 `/2` + `d_poly` T-junction.
- Kết hợp tầng đầu vào `canonicalize_shapes` (`F273`) và nâng cấp `restyle_robust` cho nhánh `region` (`flat_p=0,12`, tăng xác suất đơn sắc đồng độ dày lên `55%` khi `flat_w`, và gộp đơn điệu nhóm dày về độ dày nền chủ đạo `p=0,12` mà không bao giờ đảo `ống < nền`).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

### Nhánh PLUMBING (`E160`, `plumbing_v5`, 39 trang Val đóng băng)

- **Đối chứng cùng tập `plumbing_v5` (39p Val đóng băng):**
  - `E158` (`OpenStroke48`, `plumbing_v4`, Ep 18 TTA ×8): `all = 0,751`, `all_pr = 0,770`, `val_sql_pr = 0,878` (`Line = 0,893`), `val_lan_tc0 = 0,742`, `val_lan_tc2 = 0,735`, `FP:val_neg_sch = 16.612 pt`.
  - `E159` (`OpenStroke48`, `plumbing_v5`, Ep 8): `all = 0,746`, `all_pr = 0,765`, `val_sql_pr = 0,895`, `val_lan_tc0 = 0,732`, `val_lan_tc2 = 0,665`, `FP:val_neg_sch = 3.325 pt`, `train3 = 0,932`.
- **Kỳ vọng định lượng ghi trước cho `E160` (`OpenStroke49`, `plumbing_v5`, 25 epoch):**
  - **Không còn sập `val_lan_tc2` ở Ep 3–8** (`val_lan_tc2 ≥ 0,78–0,83`, tăng mạnh trên `whitex_p002/008` và `shilla_p019` nhờ gỡ bẫy `e_sw` + sửa `d_poly` T-junction + `cad_hi /2`).
  - **`val_sql_pr` ≥ `0,91–0,92`** (`Line Objects ≥ 0,92`).
  - **`FP:val_neg_sch` ≤ `1.500 pt`** (nhờ `PageGate` + `paste` purity).
  - **`all` (39p đóng băng cũ) ≥ `0,80–0,82`**, **`all_pr` ≥ `0,83–0,85`**, **`all_clean_pr` (ống thật) ≥ `0,86–0,89`** (`Line Objects ≥ 0,88–0,90`), và giảm gap `train3 − val` xuống `≤ 0,14`.
- **Tiêu chí bác bỏ:** Nếu `val_lan_tc2` vẫn tụt `< 0,73` hoặc `whitex_p008` cụm cùng màu vẫn `R < 0,40` → chạy ablation tách riêng `LearnedComponentBridgeV49` / `cad_hi` và xác nhận nút thắt số lượng dự án Train (`23` vs `45` của FIRE3).

### Nhánh HVAC 2D (`E161`, `F273`, `AGENTS.md §0.8, §0.15`, *chưa đo GPU*)

| Thước đo (cùng split `e13_v6` & hậu kỳ v19+F273, `canonicalize=True`) | Mốc `E155` (`@0,65`) | **Kỳ vọng `E161` (ep 10 pilot)** | **Kỳ vọng `E161` (ep 20 full)** | Đạt | Bác bỏ |
|---|---:|---:|---:|---|---|
| **Val13 LIVE Raw Stroke F2** (`all`) | `0,9487` | ≥ `0,950` | **≥ `0,955`** | ≥ `0,951` | < `0,946` |
| **Val13 LIVE 7cls Object F2** (`GT5 / VW8 / ALL13`) | `0,9074 / 0,8539 / 0,8758` | ≥ `0,910 / 0,858 / 0,880` | **≥ `0,918 / ≥ 0,866 / ≥ 0,888`** | `ALL13 ≥ 0,882` & `GT5 ≥ 0,912` | `ALL13 < 0,874` hoặc `GT5 < 0,905` |
| **Target `NOCOLOR` (với `canonicalize=True`)** | `0,8391` *(zero-shot)* | ≥ `0,875` | **≥ `0,895–0,908`** *(sát `COLOR_MMH 0,915`)* | **≥ `0,885`** (`+0,046` so với zero-shot) | < `0,850` |
| **Target `2D` / `COLOR_MMH`** | `0,9078 / 0,9153` | ≥ `0,908 / 0,915` | **≥ `0,915 / ≥ 0,918`** | Không tụt bản nào `> 0,002` | Tụt `> 0,005` |
| **Blind OOD5 (`VNG-2` sofa / `0875 *G` / `UAT` / `DC4`)** | `VD_T1 789 pt / *G 86 pt / 11/11 / 3/3` | `VD_T1 ≤ 450 pt` | **`VD_T1 ≤ 350 pt`, `*G ≤ 100 pt`, `UAT 11/11`, `DC4 3/3`** | `VD_T1 ≤ 450 pt` & `0` tụt OOD5 | `VD_T1 > 750 pt` hoặc `*G > 500 pt` |

- **Đối chứng GT-only (`AGENTS.md §0.13`):** chạy đối chứng `gt_only=true` trên cùng `openstroke49` khi chốt phiên bản chính thức.

## 5. Lệnh

### Nhánh PLUMBING (`E160`)

```bash
!openstroke train \
  data=/content/plumbing_v5/plumbing_v5 \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=25 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Plumbing \
  name=e160_os49_plumbing_v5
```

### Nhánh HVAC 2D (`E161`, `AGENTS.md §0.11`)

```bash
!openstroke train \
  data=/content/hvac_v6/e13_v6 \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke49_HVAC \
  name=e161_os49_hvac_v6
```

## 6. Kết quả thật

| Run / Phép đo | Cấu hình & dữ liệu | Kết quả thật đo được | Trạng thái / Ghi chú |
|---|---|---|---|
| **Zero-shot `F273`** (`canonicalize_shapes` trên `E155` đóng băng, chưa retrain) | `openstroke/geometry.py` (`canonicalize=True`) trên `NOCOLOR`, `2D.pdf`, `COLOR_MMH`, `0875`, `uat`, `dc4` | **`NOCOLOR`: `0,6593 → 0,8391` (`+0,1798 F2`, `TP 514 → 699`)**; `2D +0,0005`; `COLOR_MMH +0,0003`; `0` tụt trên `0875` / `uat` / `dc4` | Đã đo thật (CPU/zero-shot), đóng `70%` khoảng tụt bản vẽ đơn sắc |
| **`E160` PLUMBING** (`e160_os49_plumbing_v5`) | `openstroke49`, `plumbing_v5`, warm-start `E154`, `25 ep` | *chưa chạy GPU* | Đã hoàn tất triển khai & kiểm thử Step-0 parity |
| **`E161` HVAC 2D** (`e161_os49_hvac_v6`) | `openstroke49` + `F273` `restyle_robust`, `e13_v6`, warm-start `E155`, `20 ep` | *chưa chạy GPU* | Đã hoàn tất triển khai & warm-start (`757/760` khóa + đệm 0 cho 3 khóa resize) |

## 7. Phụ lục: kiến trúc theo lớp

Kế thừa trọn thân `OpenStroke48` (`PTv3 U-Net` 5 tầng + `ShapeEncoder` + `BidirectionalPathEncoder` + `ResNet18-FPN` + `CADStemV2` + `EndpointImageFusion` + `18D topo_mlp` + `EdgeStateInit` + `4 × GraphAttentionV48` + `EdgeGatedDiffusion`, kèm `EdgeHeadV48` / `GroupClsHead` cho nhánh `region`).
Bổ sung đúng 4 nâng cấp nhắm 4 nút thắt đã chứng minh (`+27.168` tham số = `+0,16%`): `directed_junction_geometry_v49` (`0` tham số), `ImageBranchV49` stride-2 `cad_hi` (`+8,2K`), `StyleGlobalV49` (`+11,5K` vs v48) và `LearnedComponentBridgeV49` (`+7,4K` vs v48).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (kế thừa từ `OpenStroke46`/`48`). Cam: **mới ở `OpenStroke49` (đầu chiếu dư zero-init)**. Nét đứt: chỉ số đồ thị / nhánh loss phụ trợ khi train.

```mermaid
flowchart TB
  IN[/"Nét cửa sổ N × (47 đặc trưng + 16 điểm) + đồ thị g5 + bối cảnh toàn trang 6D"/]

  EMB["ShapeEncoder + PathConv1D<br/>37,3K + 8,3K"]
  G5["đồ thị g5 (ribbon.py + long_dash 24pt)"]
  TM["Topo 18D → topo_mlp · 5,4K"]

  subgraph IMG["Nhánh ảnh ImageBranchV49 · 11,52M"]
    direction TB
    R["Raster ≤ 2048px<br/>mực + 3 kênh CAD"]
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32"]
    CAD2["CADStemV2 (/4) · 29,0K"]
    FPN["FPN /4 + 16pt mean + Endpoint P=2"]
    CADHI["cad_hi stride-2 /2 (mới)<br/>24→32ch + 16pt & 2 đầu mút · +8,2K"]
    R --> RN --> FPN
    R --> CAD2 --> FPN
    R --> CADHI
  end

  UNET["PTv3 U-Net 5 tầng<br/>64→96→128→192→256→64 · 5,61M"]

  subgraph GSTACK["Suy luận Đồ thị + Toàn cục + Topo Heterophily-Safe"]
    direction TB
    DJG49["directed_junction_geometry_v49 (mới)<br/>d_poly 16 điểm chính xác + tiếp tuyến · 0"]
    EINIT["EdgeStateInit 32D · 0,7K"]
    GAT1["GraphAttentionV48 × 2<br/>trạng thái cạnh 32D CEE"]
    STY49["StyleGlobalV49 (mới, 112,6K / +11,5K)<br/>2-Proto Attention + Impurity Gate + page_ctx 6D"]
    PG["PageGate (mới)<br/>BCE mặt bằng vs sơ đồ âm"]
    CC49["LearnedComponentBridgeV49 (mới, 28,4K / +7,4K)<br/>edge_gate (fg_boundary_loss) → SV CC + FAGCN (h−c)"]
    GAT2["GraphAttentionV48 × 2 + EdgeGatedDiffusion × 8"]
    DJG49 --> EINIT --> GAT1 --> STY49 --> CC49 --> GAT2
    STY49 -.-> PG
  end

  subgraph HEADS["Đầu ra đa bộ môn"]
    direction TB
    H1["Đầu nét động: 1 hoặc K logit · 4,4K–4,5K"]
    H2["EdgeHeadV48 + GroupClsHead (tùy chọn region) · 36,2K"]
  end

  OUT[/"Logit nét (1 / K lớp) + PageGate + EdgeBoundary (+ Edge/Group HVAC)"/]

  IN --> EMB & G5 & R
  G5 --> TM
  EMB & TM & FPN & CADHI --> UNET --> GAT1
  G5 -.-> DJG49 & CC49 & GAT2
  IN -. "page_ctx 6D" .-> STY49
  GAT2 --> H1 & H2
  H1 & H2 & PG --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G5,TM,R,CAD2,FPN,UNET,EINIT,GAT1,GAT2,H1,H2 own
  class CADHI,DJG49,STY49,PG,CC49 newv
  class IN,OUT io
```

### Phần mới (`OpenStroke49` so với `OpenStroke48`: `+27.168` tham số = `+0,16%`)

| Khối | Mô tả lớp (kiểm chứng trực tiếp từ `openstroke49.py`) | Đầu ra | Tham số (tổng / tăng vs v48) |
|---|---|---|---:|
| `directed_junction_geometry_v49` | khoảng cách điểm–đoạn thẳng chính xác `d_poly` trên 15 đoạn của 16 điểm mẫu (1-segment nhanh cho nét thẳng, 15-segment cho nét cong/gãy) + tiếp tuyến cục bộ tại đoạn chạm + bất đối xứng chữ T có dấu `tanh((d_ji − d_ij)/5)` | `(E, 6), (E, 6), (E, 4)` | `0` (`+0`) |
| `img.cad_hi` + `proj_hi_out` + `proj_hi_ep` (`ImageBranchV49`) | `Conv2d(4→24, k=3, s=2) → GN(4,24) → GELU → DWConv2d(24, k=3, d=2) → GN(4,24) → GELU → Conv2d(24→32, k=1)` (`1.944`) ở stride-2 (`2,3 pt/px`) + lấy mẫu trung bình 16 điểm `proj_hi_out (32→64)` (`2.112`, zero-init) + lấy mẫu 2 đầu mút `proj_hi_ep (64→64)` (`4.160`, zero-init) | `N × 64` | **`8.216`** (**`+8.216`**) |
| `style_ctx` (`StyleGlobalV49`) | nâng cấp `StyleAndGlobalVirtualContext` (`101.056` → `112.579`): `proto_q (64→2)` (2-prototype attention theo nhóm kiểu), `tok (199→64→64)`, `page_ctx_proj (6→64)` zero-init nạp bối cảnh toàn trang vào 4 `v_tokens`, cổng độ thuần `gate (67→128)` đọc `dom3`, `page_head (LN→64→32→1)` + `page_mod (65→64)` zero-init | `N × 64` + `B` logit trang | `112.579` (**`+11.523`**) |
| `comp_ctx` (`LearnedComponentBridgeV49`) | nâng cấp `ComponentVirtualBridge` (`20.930` → `28.359`): `ep_proj (64→16)`, cổng cạnh biên `edge_gate (LN(66)→32→1, bias=+0,5)` đọc `[e_state 32, u*v 16, \|u−v\| 16, log_deg 2]` + chặn nút tường `deg ≥ 6` trước Shiloach-Vishkin CC, `cc_in (193→64)` đọc thêm tương phản FAGCN `(h_n − c_attn)` | `N × 64` + `E` logit biên | `28.359` (**`+7.429`**) |
| `fg_boundary_loss` + `page_gate_loss` | `0,15 × BCE` cân bằng biên tiền cảnh (`y_i == y_j` trên cạnh chạm ≥ 1 nét dương, tự động từ `b["label"] > 0`) + `0,15 × BCE` phân loại mặt bằng vs sơ đồ âm trên `page_head` | scalar | `0` |

### Tổng hợp

| Phần | Tham số (`line` 1cls) | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M (`11.166.912`) | 63,8 % | mượn (ImageNet, BSD) |
| Toàn bộ phần tự viết kế thừa từ `OpenStroke48` (`FPN + CADStemV2 + ep_img + PTv3 + ShapeEncoder + PathConv1D + topo + GATv48 + Style/CC nền + APPNP + head`) | 6,31M (`6.311.447`) | 36,1 % | tự viết (v28–v48) |
| **Phần tăng thêm của `OpenStroke49`** (`cad_hi + proj_hi_out/ep` `8,2K` + `StyleGlobalV49` `+11,5K` + `LearnedComponentBridgeV49` `+7,4K`) | **27,2K (`27.168`)** | **0,16 %** | tự viết (v49) |
| **Tổng** (`line` PLUMBING 1 lớp, `pretrain=False`) | **17,51M (`17.505.527`)** | | 36,2 % tự viết |

Ghi chú: cấu hình `line` FIRE 3 lớp (`stroke_classes=3`) có **`17.505.657` (`17,51M`)**; cấu hình `region` HVAC (`1cls + edge_head + group_head`) có **`17.541.730` (`17,54M`; hay `17.549.137` khi giữ `mask_token` + `recon` `7,4K` với `pretrain=True`)** — cả 3 cấu hình đều tăng đúng `+27.168` tham số so với `OpenStroke48`.
