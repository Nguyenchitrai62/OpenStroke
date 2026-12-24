# OpenStroke69-Poly: Mạng B-Rep Đa Giác Khép Kín 2 Pha Thuần Neural (Stage-1 Sạch + 76D CAD+Ink + Tinh Chỉnh Đồ Thị Sạch Pha 2B, 0 HGB)

Sổ cái: F366 (kết quả toàn cục `E190-poly` và đối chứng pháp y trực tiếp với `E180 + Micro-Suite v3.1`), F367 (nguyên nhân gốc rễ `E190` tụt `-5,01 pp` so với `E180+M2`, thiết kế & kiểm chứng `OpenStroke69-Poly`). Giả thuyết: H207 (`E191-poly`).
Code: `openstroke/poly_brep_v69.py` (`propose_closed_polygons_v69`, `build_poly_brep_graph_v69`, `build_page_poly69_cache`, `load_or_build_poly69_cache`, `decode_v69_stage2a_keep`, `decode_v69_objects`, `POLY69_GEO_DIM=76`, `POLY69_OV_DIM=20`), `openstroke/models/openstroke69_poly.py` (`UnifiedObjectRefinerV69`, `_compute_clean_graph_topo_gpu`, `PolyBRepHeadV69`, `poly_brep_loss_v69`, `OpenStroke69Poly`), `openstroke/models/__init__.py`, `openstroke/data.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/infer.py`, `openstroke/score_all.py`, `app/hvac_app.py`, `app/hvac_viewer.html`. Test: `tests/test_os69_poly.py`. Model: `model=openstroke69-poly`.

Ký hiệu: `GT5` (5 trang GT Val), `VW8` (8 trang Viewer Val), `Val13` (`GT5 + VW8`, `3.276` GT), `GT20-Train` (20 trang GT Train), `Train188` (`GT20-Train + VW168-Train`, `77.488` GT), `All201` (`80.764` GT), `POLY50 / POLY75` (F2 đối tượng **đa giác khép kín** khớp `IoU ≥ 0,50 / 0,75` theo **7 lớp cơ sở động**, thuần model `0` HGB), `OOD-6` (`0875`, `VME_p003`, `NOXH1`, `9062`, `MB TH4`, `UAT_clean`), `US-HVAC-10` (`HVAC_legend_10_trang_tong_quan.pdf`, gồm trang âm `P14`).

## 1. Bằng chứng

Đối chứng trực tiếp `E190` (`openstroke68-poly`, `0` HGB) với bản sản phẩm đang giữ ở `§0` (`E180 + Micro-Suite v3.1 @0,50`) trên cùng 7 lớp cơ sở (`Val13`, `TTA ×1`, `3.276` GT) và 11 trang OOD (F366–F367):

| Đo | Số | Nguồn |
|---|---|---|
| Đối chứng tổng cục `Val13` (Base 7 lớp, `TTA ×1`) | **`E180 + Micro-Suite@0,50` = `0,9451`** (`P 0,912 / R 0,954`, `POLY75 0,9388`, worst `vw_f4af 0,9209`) > **`E190 + Micro-Suite@0,50` = `0,9282`** (`@0,35: 0,9316`) > **`E190 RAW v68` = `0,8950`** (`P 0,871 / R 0,901`, `POLY75 0,8874`, worst `vw_f4af 0,6919`) | F366 |
| Lần ngược nguyên nhân Stage 1 sụt recall trên `vw_f4af` qua chuỗi run (`result.json`) | `E180 (v62)` **`97,51 %`** (`F2 0,9636`) → `E188 (v66, 10 ep, drop_cad_packing + heavy_pen 0,25)` **`93,82 %`** → `E189 (v67, +obj_v67 50/50 other prior + heavy_pen 0,35 + pale_fg 0,25)` **sập xuống `88,51 %`** → `E190 (v68, warm-start E189)` kẹt **`90,71 %`** (`171` nét ống đen mảnh `w=0,24` trên `SPE_M-SAD_Duct System` rớt) | F367 |
| Trần proposer `propose_closed_polygons` trên cùng nét LIVE `E180` vs `E190` (`Val13`) | Trên nét `E180`: **`R@50 = 96,40 %` / `R@75 = 95,67 %`** (`vw_f4af 421/438 = 96,1 %`, chỉ `3.921` ứng viên); trên nét `E190`: tụt xuống `95,24 %` (`vw_f4af 359/438 = 82,0 %`). Chứng minh **rào cản không nằm ở bộ sinh đa giác B-Rep**! | F367 |
| Giải phẫu `436` FP của `E190 RAW` trên `Val13` | **`282 / 436` (`64,7 %`) là mặt nền rác (`IoU < 0,10`)**, `99 / 436` (`22,7 %`) nhầm lớp, `51 / 436` (`11,7 %`) mặt lồng/trùng. Trên `hf.FEATURES_63`, `282` mặt nền rác có `unpicked_ink_in_ratio` cao gấp **`2,5×`** (`0,520` vs `0,212`), `ink_density_ratio` gấp **`2,3×`** (`0,798` vs `0,346`), còn `51` mặt lồng có `all_ink_in_ratio` gấp **`2,9×`** (`1,455` vs `0,504`) và `picked_ink_in_ratio > 0` (`0,028` vs `0,000`) | F367 |
| Giải phẫu `324` FN của `E190 RAW` trên `Val13` | `141` (`43,5 %`) chưa vào ứng viên (`vw_f4af` tụt Stage-1 + thiếu `promote_dash_chains` & `use_f261`), **`99` (`30,6 %`) sai lớp** (`Tee 0,830` vs `M2 0,967`, `Elbow vuông 0,588` vs `M2 0,714`, `Eccentric 0,867` vs `M2 0,941`), `46` (`14,2 %`) bị đầu Stage 2 lọc, `23` (`7,1 %`) bị `ov_head` xóa nhầm | F367 |
| Lỗi đường tắt (shortcut) trong `build_page_poly68_cache` của `v68` | (a) Không có mẫu âm `is_open=True` → `US P14` (trang nước lạnh không ống gió) rò **`12/12` FP đều là `is_open=True`**; (b) `FEATURES_63` nếu tính chỉ với `y_fg` sẽ khiến mặt BG có `stroke_cov_frac = 0,0`, còn khi suy luận thật mặt BG rò lại có `stroke_cov_frac ≈ 1,3` | F366–F367 |
| Bằng chứng tổng quát quốc tế bắt buộc giữ `drop_cad_packing=True` | Bỏ `log_nseg` ở `E188` mở khóa `US P12` bung `nseg=1` từ **`0 pt` (`E180`) → `50.917 pt`** và `US P06 Revit` từ `8` → `120–252` đa giác; do đó **giữ `drop_cad_packing=True` + `CorridorContextV66`**, tuyệt đối không quay lại `E180` nguyên bản | F361–F366 |

**Kết luận gốc rễ:** `E190` thua `E180 + Micro-Suite v3.1` (`89,50 %` vs `94,51 %`) bởi đúng **4 nguyên nhân độc lập và đo được**: (1) Stage 1 kế thừa vết thương `obj_v67` từ `E189` (ép phân lớp mâu thuẫn trên bích dùng chung + `other` prior 50/50 + `heavy_pen 0,35 / pale_fg 0,25`) và nhận ngược gradient từ Stage 2; (2) Stage 2 chỉ có `28D` hình học sơ sài, hoàn toàn **mù** với mực nền bên trong lòng mặt (`unpicked_ink_in`, `ink_density`, `picked_ink_in`) và tỉ lệ kích thước trang (`FEATURES_63`), đồng thời `_taper_and_symmetry` bỏ qua đa giác `> 4` đỉnh; (3) đồ thị `PolyGraphLayer` của `v68` chỉ chạy **1 pha trước NMS**, bị ô nhiễm bởi `~40 %` mặt rác/lồng (khác với `M5` chạy trên đồ thị sạch hậu NMS); (4) bộ đệm train chưa có mẫu âm `is_open=True` và bộ đề xuất suy luận bỏ qua `promote_dash_chains` + `use_f261`.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

`OpenStroke69-Poly` giữ nguyên triết lý **1 model duy nhất (`~38,1 MB` fp16), 0 HGB, 0 tên lớp cứng**, nâng cấp đồng bộ cả 4 nút thắt đã chứng minh bằng pháp y trên:

| Bài học | Cơ chế v69 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| `obj_v67` (phân lớp từng nét mâu thuẫn trên bích chung) + `heavy_pen 0,35 / pale_fg 0,25` + gradient Stage 2 làm sụp recall Stage 1 (`vw_f4af 97,5 % → 88,5 %`) | **1. Stage 1 sạch không lớp (`UnifiedObjectRefinerV69` trên nền `OpenStroke66Poly`) + khởi tạo từ `E188 best.pt` + ngắt tuyệt đối gradient Stage 2 → Stage 1:** bỏ hoàn toàn `obj_v67` (`0` xung đột bích chung), giữ `drop_cad_packing=True` + `CorridorContextV66` + `SpatialRegionGateV65` + thêm đúng `facing_enc` khởi tạo 0 (`+1.280` tham số) cho ống không bích kiểu Mỹ; hạ `heavy_pen = 0,20`, `pale_fg = 0,10`; `detach()` tuyệt đối cả `h_stroke`, `prob_s`, `hi_info`, `fpn_info` tại cửa vào `PolyBRepHeadV69` (đã test `grad = 0,0` tuyệt đối trên mọi tham số Stage 1) và chạy `20` epoch với `lr_scale = 2,4×` cho Stage 2 / `0,4×` cho Stage 1. | `Val13` Stroke F2 hồi lên **`≥ 0,952`**, `vw_f4af` recall nét hồi lên **`≥ 95,5 %`** (kéo trần đề xuất `Val13` lên `≥ 96,0 %`), giữ nguyên khả năng bắt `US P06 / P12` của `E188`. | `Val13` Stroke F2 `< 0,947` hoặc `vw_f4af` recall nét `< 93,0 %` hoặc `US P12` tụt `< 150` đa giác. |
| `64,7 %` FP của `v68` là mặt nền rác có mực nền nội tại cao `2,3–2,9×` và `11,7 %` là mặt lồng; `_taper_and_symmetry` bỏ đa giác `> 4` đỉnh | **2. Đặc trưng đa giác `76D` bất biến `D_4` (`63D` `FEATURES_63` vector hóa + `13D` hình thái CAD bất biến số đỉnh) & `20D` đặc trưng chồng lấn (`ov_head` phản đối xứng):** hợp nhất toàn bộ tín hiệu mực nội tại (`unpicked_ink_in`, `picked_ink_in`, `ink_density`, `stroke_cov_frac`, `SCALE_REL_6` chuẩn hóa theo kích thước trang) + `v_fan`, `x_diag`, góc lõm/vát `45°`, `_taper_and_asym_any_n` (đo độ côn/lệch tâm Reducer bất kể `4..12` đỉnh); bổ sung `6D` chồng lấn mới gồm **Orphan-Parent `rem_cov_a - rem_cov_b`** & `picked_ink_in_diff`. | Giảm `≥ 55 %` mặt nền rác `IoU < 0,10` và `≥ 60 %` mặt lồng trên `Val13`; tách sạch `Concentric` vs `Eccentric Reducer` (`≥ 0,93 / ≥ 0,92`). | Mặt nền rác `IoU < 0,10` vẫn `> 160` trên `Val13` hoặc `Precision Val13 < 0,900`. |
| `PolyGraphLayer` 1 pha trước NMS bị mặt rác/lồng làm nhiễu ngữ cảnh láng giềng → `Tee`, `Elbow vuông`, `Chân rẽ` thua `M5` của `Micro-Suite` | **3. Kiến trúc Cascade 2 Pha `PolyBRepHeadV69` (`100 % Neural M5`):** **Pha 2A** (`3 × PolyGraphLayer`, `d=128, H=4`) lọc toàn đồ thị ứng viên ra đầu nhị phân tách biệt `fg_head_1`, `cls_head_1 (K_obj)`, `iou_head`, `ov_head (20D)` → thực thi NMS phản đối xứng ra tập sống sót sạch `keep_idx` → **Pha 2B** tính `14D` topo cổng & thành phần liên thông **trên đồ thị sạch GPU (`_compute_clean_graph_topo_gpu`: `clean_deg`, `end_match_cnt`, `sidewall_tap_cnt`, `is_tapped_by_smaller`, `coaxial/ortho`, `clean_cc_size/max_aspect`)** chạy qua **`2 × PolyGraphLayer`** với đầu dư khởi tạo 0 (`cls_delta_2b`, `fg_delta_2b`, bước 0 = danh nhất). | Vượt `M5` bảng mẫu: `Val13` **`Tee ≥ 0,92`**, **`Elbow vuông ≥ 0,74`**, **`Chân rẽ ≥ 0,95`**, **`POLY50 ≥ 0,945`** (`POLY75 ≥ 0,935`), thu hẹp/vượt `E180 + Micro-Suite@0,50 (0,9451)` bằng **1 file `.pt` thuần neural**. | `Val13 POLY50 < 0,925` hoặc Pha 2B không cải thiện so với Pha 2A (`delta < +0,005`). |
| Train/infer lệch phân phối (`0` mẫu âm `is_open`, đường tắt `stroke_cov_frac = 0`) & proposer suy luận thiếu `promote_dash_chains` / `use_f261` | **4. Cache không đường tắt (`*.poly69.npz`) + Proposer `v69` nhanh & đầy đủ:** (a) `build_page_poly69_cache` sinh **CẢ mặt kín lẫn `is_open=True` từ vùng nền kiến trúc/ống nước** và tính `FEATURES_63` với `picked_eff = y_fg \| bg_sel_mask` + `ref_x45 = fg_X45` (loại bỏ triệt để đường tắt `stroke_cov_frac = 0` và `is_open=1 → luôn là Duct`); (b) `propose_closed_polygons_v69` bật `promote_dash_chains` + `use_f261` tại `prop_thr = 0,35`, giới hạn nhánh B chỉ chạy trên nét chưa phủ (`_uncovered_shape_mask` vector hóa nhanh `50×`), nâng `max_polys = 2500`. | `US P14` âm giảm từ `12 FP → ≤ 2 FP` (mục tiêu `0`), `0875 EAG` giảm từ `32 → ≤ 3` hộp, `MB TH4` tăng `129 → ≥ 155` obj, `UAT_clean` giữ `100 %` khép kín có nét chung. | `US P14 > 5 FP` hoặc `0875 EAG > 10` hộp hoặc tốc độ đề xuất chậm `> 1,5 s/trang`. |

*Ghi chú dữ liệu:* Dùng nguyên tập `e13_v12_obj7_verified` (`openstroke_hvac_v12_obj7_verified_data.zip`, `201` trang, `8` lớp động) đã có trên Drive — **không cần dựng hay tải lại dataset ZIP mới**. Trainer tự sinh bộ đệm `<stem>.poly69.npz` song song vào thư mục `cache` khi bắt đầu chạy.

## 3. Chi tiết

- **Đối chiếu kiến trúc SOTA vector / CAD B-Rep (bắt buộc theo `AGENTS.md §0.10`):**

| Công trình SOTA (nguồn & license) | Cơ chế cốt lõi kế thừa | Điều chỉnh cho CAD 2D MEP không layer ở `v69` | Bỏ / không dùng |
|---|---|---|---|
| **UV-Net** (Jayaraman et al., CVPR 2021, MIT) | Kết hợp đồ thị kề mặt (FAG) với đặc trưng CNN lấy mẫu trên lưới 2D của từng mặt | **`SymRoI5x5`** lấy mẫu `/2 hi_map (32ch)` + `/4 fpn_map (128ch)` trên lưới `5×5` MRR, nâng cấp gộp 8 quỹ đạo **bất biến nghiêm ngặt nhóm nhị diện `D_4`** (kể cả `u ↔ v` hình vuông) | Bỏ tọa độ 3D UV mặt cong NURBS (không có trong PDF 2D) |
| **BRepNet** (Lambourne et al., CVPR 2021, Apache-2.0) | Suy luận trực tiếp trên cấu trúc cạnh-mặt định hướng (coedges) bảo toàn liên kết nhiều mặt chung 1 cạnh | Đồ thị hai phía đa sở hữu `bdry_p ↔ bdry_s` (1 nét bích chung thuộc đồng thời `≥ 2` đa giác kề) + cạnh kề có hướng `E_adj (12D)` mã hóa cổng đầu-đầu (`is_end`) và rẽ ngang (`is_side`) | Bỏ phép duyệt coedge 3D manifold đóng kín 2-manifold (CAD 2D có nhánh hở và giao cắt 2,5D chồng nhau) |
| **BRepFormer** (2025, CAD B-Rep Transformer) | Face-Graph Transformer có bias hình học/topo trên cạnh chú ý + ngữ cảnh toàn thể đối tượng | `PolyGraphLayer` (`d=128, H=4`) có bias cạnh `E_adj + E_ov` 2 chiều + cổng ngữ cảnh toàn trang per-batch; mở rộng thêm `76D` đặc trưng hình học & mực nội tại (`FEATURES_63 + 13D`) | Không dùng bộ mã hóa điểm 3D/pháp tuyến mặt |
| **Cascade R-CNN** (Cai & Vasconcelos, CVPR 2018, BSD) & **Deformable DETR** (Zhu et al., ICLR 2021, Apache-2.0) | Tinh chỉnh lặp 2 giai đoạn trên các ứng viên chất lượng cao sau lọc sơ cấp (giảm nhiễu nền/trùng) | **Pha 2A** (lọc nhị phân `fg_head_1` + NMS phản đối xứng `20D`) → **Pha 2B** (tính `14D` topo đồ thị sạch GPU hậu NMS + `2 × PolyGraphLayer` + đầu dư zero-init `cls_delta_2b / fg_delta_2b`, thay thế hoàn toàn HGB `M5` bằng neural end-to-end) | Không dùng hộp chữ nhật trục tọa độ (AABB) mà dùng chính đa giác CAD chính xác đến từng đỉnh |

- **Khối mượn:** `ResNet18` pretrained ImageNet (`torchvision`, BSD-3-Clause) — giữ nguyên (`11.166.912` tham số).
- **Khối tự viết kế thừa (`OpenStroke66-Poly`):** thân PTv3 U-Net + `ImageBranchV66` (`CorridorContextV66`, `keep_hi_map=True`, `keep_fpn_map=True`) + `StyleGlobalPolyV66` (`SpatialRegionGateV65`) + `Layer1BeliefRefiner` + `UnifiedObjectRefinerV66` (`drop_cad_packing=True`, `dedup_coincident=True`) — tổng `6.445.828` tham số tự viết kế thừa (`17.612.740` cho cả Stage 1 khi `pretrain=False`; `+7.407` MAE khi nạp ấm từ `E188`).
- **Khối tự viết mới ở `OpenStroke69-Poly` (`+1.422.957` tham số ròng = `+8,08 %` so với `v66-poly`, `+332.210` so với `v68-poly` khi `K_obj = 8`):**
  1. `obj_refiner_v66.facing_enc` (`+1.280` tham số): nhánh zero-init `6 → 32 → 32` cho cạnh hành lang đối diện (`gpu_facing_parallel_links`), nằm ngay trên `obj_refiner_v66` nên nạp thẳng `100 %` khóa từ `E188` (`openstroke66-poly`).
  2. `poly_head_v69` (`PolyBRepHeadV69`, `+1.421.677` tham số):
     - **Mã hóa đa phương thức nút (`97.704`):** `bdry_proj` (`8.256`) + `int_proj` (`2.080`) + `sym_roi` (`19.552`) + `geo_enc` (`76 → 96 → 96`, `16.856`) + `node_enc` (`264 → 128 → 128`, `50.960`).
     - **Pha 2A (`811.752`):** `adj_enc` (`18.200`) + `ov_enc` (`19.240`, `20D` 2 chiều) + `self_edge_emb` (`128`) + `3 × PolyGraphLayer` + `norm_2a` (`646.924`) + `fg_head_1` (`8.321`) + `cls_head_1` (`17.544`) + `iou_head` (`8.321`) + `ov_sym_mlp` (`37.697`) + `ov_dir_mlp` (`55.377`).
     - **Pha 2B Clean-Graph Neural Refiner (`512.221`):** tính `14D` topo đồ thị sạch trên GPU (bậc sạch, đếm cổng đầu-đầu, đếm rẽ thành bên, cờ bị ống nhỏ cắm hông, đồng trục/vuông góc, tỉ lệ độ rộng đầu nối, tỉ lệ diện tích min/max hàng xóm, `p_fg` hàng xóm, kích thước & aspect CC bằng `shiloach_vishkin_cc`) → `clean_in_proj` (`36.660`) + `clean_adj_enc` (`18.200`) + `clean_self_emb` (`128`) + `2 × PolyGraphLayer` + `norm_2b` (`431.368`) + đầu dư zero-init `cls_delta_2b` (`17.544`) + `fg_delta_2b` (`8.321`).
- **Tương thích nạp ấm, ngắt gradient & lịch LR:**
  - `load_weights(..., new_heads=True)` nạp trực tiếp từ **`E188 best.pt` (`openstroke66-poly`)** (hoặc `E180`/`E183`); kiểm chứng trên checkpoint thật `E188 best_deploy.pt`: nạp `100 %` khóa Stage 1 không lỗi, parity Step-0 `max|dz_s1| < 1e-5` khi `facing_links=False`.
  - Ngắt gradient tuyệt đối (`h_stroke.detach()`, `prob_stroke.detach()`, `hi_info[0].detach()`, `fpn_info[0].detach()`): xác minh `grad == 0,0` trên toàn bộ Stage 1 khi chỉ backward `poly_brep_loss_v69`.
  - Tỉ lệ LR tách tầng trong `trainer.param_groups` (với `lr0 = 0,0005`): `poly_head_v69.*` = **`2,4×` (`1,2e-3`)**, `obj_refiner_v66.facing_enc.*` = `1,0×` (`5e-4`), thân Stage 1 = `0,4×` (`2e-4`), `ResNet18` = `0,1×` (`5e-5`).
  - Lịch train: `epochs = 20`, `heavy_pen = 0,20`, `pale_fg = 0,10`, chọn `best.pt` theo `fitness = 0,15·F1 + 0,10·F2 + 0,35·POLY50 + 0,40·POLY75`.
- **Tổng tham số đo trực tiếp (`build("openstroke69-poly", 47, obj_classes=8, img_pretrained=False)`):** **`19.035.697`** (`~38,1 MB` fp16 deploy; khi nạp ấm `E188` mang thêm `7.407` MAE: `19.043.104`).
- **Kiểm thử CPU đã đạt 100 % (`45/45` pass) + kiểm toán thực chiến `v0.69.1` trên `2D.pdf` & `US P06 Revit`:**
  - `tests/test_os69_poly.py` (`11/11` pass): registry & đa lớp động (cả `8` lớp HVAC lẫn `4` lớp tùy ý `Pipe/Valve/Pump`), chia sẻ bích chung & lọc sạch nét nền `prob < 0,25`, **bất biến `D_4` đủ 8 phép xoay/lật** (`< 1e-3`) trên cả `76D` geometry, `14D` clean topo, Pha 2A lẫn Pha 2B (với trọng số khác 0), **phản đối xứng tuyệt đối `ov_head 20D`** (`< 1e-5`), **cache thực `doc000180` không đường tắt** (`median neg stroke_cov_frac > 0,30`, hữu hạn `100 %`), **ngắt gradient tuyệt đối Stage 2 → Stage 1** (`0,0` trên cả vector & ảnh), **parity Step-0 từ `v66`, `v62` và checkpoint thật `E188 best_deploy.pt`**, augmentation + `collate` bảo toàn cột `17` & `logM` cột `75`, 3 bước train CPU giảm loss + `predict_page` + `run_poly_v68_page` + `OpenStroke.predict` + `Results.to_dict/from_dict` + Dark Viewer `_pack_v68_objects`, và **2 bài test chặn tái diễn lỗi `2D.pdf` (`v0.69.1`)**: (a) `_uncovered_shape_mask` phủ đủ lòng + viền 3 điểm/nét (chặn `92` nét cách nhiệt xương cá & van trong lòng ống không rò vào nhánh `is_open`), `build_object_polygon(allow_convex_hull=False, strict_walls=True)` triệt tiêu `100 %` tam giác/cánh diều nét đứt (`2D.pdf`: `113 → 6` `is_open`, `0` hình méo, giữ trần `97,7 % R@50`; `US P06 Revit`: giữ sạch `204` đề xuất = `175` kín + `29` ống hở `fill 0,86–1,00`, `0` hình méo, `0,96 s`), (b) NMS chặn tuyệt đối cặp lồng trọn `max_ioa ≥ 0,82` (`99,95 %` trong `80.764` GT không bao giờ lồng) & `is_open` đè ống kín (`≥ 0,40`), giữ trọn giao cắt 3D chữ thập (`ov_cw = [1,35, 1,0, 1,0]`).
  - Hồi quy đầy đủ: `test_os68_poly` (`11/11`), `test_os67_obj` (`8/8`), `test_os66_obj` (`8/8`), `test_deploy_api` (`5/5`, xác nhận sạch import deploy), `test_torch_free_post` (`2/2`), `node --check` trên `app/hvac_viewer.html` (`rc = 0`).
- **Chi phí dự kiến (chưa đo GPU thật):** trên RTX PRO 6000 Blackwell (`95 GB`, `batch=4`, `window=65536`, `119 steps/epoch`), dựng cache `.poly69.npz` lần đầu `~140–200 s`, train `~3,3–3,8 phút/epoch` (`~1,2–1,35 giờ` cho `20` epoch + `scores=true` đủ `201/201` trang kèm `v68_objs`), VRAM đỉnh `~78–86 GB` (nhẹ hơn nhờ detach ảnh khỏi Stage 2).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

### Bổ sung `v0.69.2` trước khi train: cạnh ứng viên cho nét bị sót (F368, H208)

**Bằng chứng (13 trang Val, 3.222 object đo được, nét E188, chưa xét lớp).** Tỉ lệ object mà bước đề xuất dựng được khối kín:

| Ca | Số object | IoU ≥ 0,50 | IoU ≥ 0,75 |
|---|---:|---:|---:|
| Chân rẽ mượn cạnh của ống dài | 774 | 0,988 | 0,951 |
| Object có nét dùng chung | 2.632 | 0,949 | 0,936 |
| Model sót ≥ 10 % viền | 145 | **0,138** | **0,034** |

Cạnh mượn và nét chung đã ổn. Sót nét thì chưa: `v69` chỉ dựng khối từ nét có điểm ≥ 0,35, thiếu một cạnh bên là không có khối nào để model chọn.
Đây là nguyên nhân của 140/182 object không dựng được ở IoU 0,75.

**Cơ chế.** Code hình học chỉ đề xuất; giữ khối nào và gán lớp gì do model quyết định từ ảnh và vector.

1. `rescue_candidate_strokes`: nét chưa được chọn, có đầu mút chạm đầu mút của nét đã chọn (≤ 1 pt) và cùng màu, cùng độ dày. Không đọc layer PDF.
2. `propose_with_candidate_edges_v69`: dựng khối hai lượt. Khối của lượt đầu giữ nguyên và đứng trước; lượt hai chỉ thêm khối mới có ≥ 25 % viền
   nằm trên nét đã chọn. Mặt nạ `picked` không đổi, nên khối được cứu lộ rõ phần viền chưa được chọn trong đặc trưng.
3. Cache train: che ngẫu nhiên 4 % nét ống ở **đầu vào** (nhãn giữ nguyên) rồi dựng khối như lúc chạy thật. Kết quả có cả khối đúng bị thiếu cạnh
   (mẫu dương) và khối rác cùng kiểu nét (mẫu âm khó). Giới hạn cache nâng 896 → 1.800 vì trang dày trước đó không còn mẫu âm nào.
4. `PolyBRepHeadV69` nhận cờ `bdry_m`: đặc trưng của nét bị sót không vào phần gộp viền; khi train, điểm của nét này lấy cùng một phân phối cho khối
   đúng và khối rác, để điểm không làm lộ nhãn. Không thêm tham số.
5. Mỗi object trả thêm `borrowed_strokes` và `rescued_strokes`; viewer vẽ viền hồng cho object được khép nhờ nét cứu.

**Đo sau khi viết code (0 GPU):**

| Nét | Khối ứng viên | IoU ≥ 0,50 | IoU ≥ 0,75 |
|---|---:|---:|---:|
| E188 | 3.748 → 4.350 | 0,954 → 0,979 | 0,944 → 0,970 |
| E180 | 3.948 → 4.600 | 0,971 → 0,985 | 0,965 → 0,978 |

Đây là trần của bước đề xuất, không phải điểm cuối. Chỉ 85/602 khối thêm vào là đúng (E188), model phải học loại phần còn lại.

Bản vẽ lạ (E188, TTA ×1): số khối tăng 27 % / 15 % (VME p2 / p3), 8 % (M-MH), 12 % (0875), 14 % (9062). Theo layer (chỉ dùng để chấm), khối thêm ở
M-MH gần như đều nằm trên ống (67/69), còn ở 0875 phần lớn nằm ngoài layer ống (95/111). **0875 là trang phải soi kỹ nhất sau train.**

**Sửa kèm:** chặn tràn số khi ép bản đồ ảnh sang fp16 (giá trị bình thường không đổi). Lỗi này làm test train NaN thỉnh thoảng, có sẵn từ `v0.69.0`.

**Giới hạn và hướng kế tiếp.** Hình dạng khối vẫn dựng từ nét vector. Khối nhìn trên ảnh thì đủ mà code không đề xuất được thì model vẫn không cứu
được. Nếu log E191 cho thấy lỗi còn lại chủ yếu nằm ở khâu đề xuất, version sau để model tự sinh đa giác từ ảnh rồi bám đỉnh vào nét vector.

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Chạy chính `E191-poly`:** `model=openstroke69-poly`, nạp ấm từ **`weights=.../OpenStroke66_HVAC/e188_os66_poly_hvac_v104/fold0/best.pt`** (Stage 1 sạch `drop_cad_packing + corridor_v66`, không nhiễm lỗi `obj_v67`), `epochs=20`, `scores=true`, `data=.../e13_v12_obj7_verified` (`201` trang: `188` Train / `13` Val `GT5 + VW8`, `8` lớp động).
- **Chọn `best.pt`:** tự động theo `fitness = 0,15·F1 + 0,10·F2 + 0,35·POLY50 + 0,40·POLY75` (`select_by=object`), chấm 100 % LIVE trên `propose_closed_polygons_v69` (`0` GT leakage).
- **Giao thức đánh giá bắt buộc sau train:** chấm đủ raw stroke (`Val13 TTA ×8`) và **đối tượng đa giác khép kín thuần model (`POLY50 / POLY75`, 7 lớp cơ sở, `0` HGB)** trên toàn bộ **`Train188` (`GT20-Train + VW168-Train`) + `Val13` (`GT5 + VW8`) + `All201` + `OOD-6` + `US-HVAC-10`**.

| Thước đo (Base 7 lớp, cùng protocol) | `E190` (`v68-poly` thuần model, `0` HGB) | `E180 + Micro-Suite v3.1 @0,50` (HGB nặng) | **Kỳ vọng `E191-poly` (`v69-poly` thuần model, `0` HGB)** |
|---|---|---|---|
| Raw Stroke F2 `Val13` (`TTA ×8`) | `0,9476` (`@0,50: 0,9441`) | `0,956` | **`≥ 0,952`** (`vw_f4af` recall nét `≥ 95,5 %`) |
| **Đa giác khép kín `Val13 POLY50`** (`TTA ×1` / `×8`) | `0,8950` / `0,8915` | `0,9451` / `0,9464` | **`≥ 0,945`** (`GT5 ≥ 0,950`, `VW8 ≥ 0,940`, worst `vw_f4af ≥ 0,880`) |
| **Đa giác khép kín `Val13 POLY75`** (`TTA ×1` / `×8`) | `0,8874` / `0,8858` | `0,9388` / `0,9397` | **`≥ 0,935`** |
| **Đa giác khép kín `Train188 POLY50 / POLY75`** (`scores=true`) | `0,9186 / 0,9131` | `0,9465 / 0,9390` | **`≥ 0,948 / ≥ 0,940`** (`All201 ≥ 0,947`) |
| Lớp khó `Val13` (`Tee` / `Elbow vuông` / `EccRed`) | `0,830 / 0,588 / 0,867` | `0,967 / 0,714 / 0,941` | **`Tee ≥ 0,92`, `Elbow vuông ≥ 0,74`, `EccRed ≥ 0,92`** |
| OOD chuẩn (`0875 EAG` / `MB TH4` / `UAT_clean`) | `32 EAG / 129 / 132` | `0 EAG / 162 / 219` | **`0875 EAG ≤ 3`, `MB TH4 ≥ 155`, `UAT_clean ≥ 190` khép kín `100 %` giữ bích chung** |
| OOD quốc tế `US-HVAC-10` (`P06` / `P12` / trang âm `P14`) | `252 / 340 / 12 FP` | `8 / 289 / 0 FP` | **`P06 ≥ 200`, `P12 ≥ 300`, `P14 ≤ 2 FP` (mục tiêu `0`)** |

- **Tiêu chí đạt (đủ chuẩn thay thế `E180 + Micro-Suite v3.1` thành mô hình sản phẩm mới tại `§0`):**
  1. Thuần model (`0` HGB, `1` file `.pt`) trên `Val13` đạt **`POLY50 ≥ 0,940`** và **`POLY75 ≥ 0,930`**, `All201 POLY50 ≥ 0,942`, worst page `vw_f4af ≥ 0,860`.
  2. Trên `OOD-6` & `US-HVAC-10`: `0875 EAG ≤ 3` hộp, `US P14 ≤ 2` FP, `US P06 ≥ 180` & `P12 ≥ 280` đa giác khép kín, `UAT_clean` khép kín `100 %` bích chung.
- **Tiêu chí bác bỏ:** `Val13 POLY50 < 0,925`, HOẶC `POLY75 < 0,915`, HOẶC `vw_f4af` không vượt `0,820`, HOẶC `US P14 > 5 FP` / `0875 EAG > 10` hộp.

- **Riêng cạnh ứng viên (H208, ghi trước khi train):** chấm hai lần trên cùng một file điểm, có và không có object mang `rescued_strokes`.
  Đạt khi `Val13 POLY50` tăng ≥ 0,005 và số object ngoài layer ống ở 0875 tăng ≤ 5. Bác bỏ khi `POLY50` không tăng, hoặc số object đó tăng > 15;
  khi đó tắt lượt hai lúc suy luận, không cần train lại.

## 5. Lệnh

**Không cần tải lại dataset ZIP mới** — dùng trực tiếp `/content/hvac_v12/e13_v12_obj7_verified` (giải nén từ `openstroke_hvac_v12_obj7_verified_data.zip` đã có trên Drive):

```bash
!pip install --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_hvac_v12_obj7_verified_data.zip -d /content/hvac_v12
```

```bash
!openstroke train \
    data=/content/hvac_v12/e13_v12_obj7_verified \
    model=openstroke69-poly \
    weights=/content/drive/MyDrive/Train/OpenStroke66_HVAC/e188_os66_poly_hvac_v104/fold0/best.pt \
    epochs=20 \
    scores=true \
    cache=/content/hvac_v12/cache \
    project=/content/drive/MyDrive/Train/OpenStroke69_HVAC \
    name=e191_os69_poly_hvac_v12
```

**Dấu hiệu chạy đúng cần thấy ngay đầu log:**
- `start ... weights of openstroke66-poly ... -> trains openstroke69-poly (new: poly_v69, facing_links)`
- `features+poly69 201 pages to compute ...` (tự sinh bộ đệm `.poly69.npz` `76D` không đường tắt vào `/content/hvac_v12/cache`)
- `objects [v69] dynamic multi-class head: K_obj=8 ['other', 'Duct', 'Elbow', 'Elbow vuông', 'Concentric Reducer', 'Eccentric Reducer', 'Chân rẽ', 'Tee']`
- `model   openstroke69-poly 19.04M params`, bảng loss có cột `obj66_loss`, `reg_loss`, **`poly69_loss`** (không còn `obj67_loss`), mỗi epoch in live **`poly50 GT ... Viewer ... | poly75 GT ... Viewer ...`** cùng `fitness ... (0.15*F1 + 0.10*F2 + 0.35*poly50 + 0.40*poly75)`.
- Cuối run, `scores=true` tự chấm đủ `201/201` trang kèm `<stem>__v68_objs` vào `<fold0>/all_scores.npz`.

## 6. Kết quả thật

**E191 (2026-12-22, `v0.69.4`, 15 epoch, 1,26 giờ gồm cả chấm 201 trang, best epoch 15).** Khác lệnh ở mục 5: chạy 15 epoch, không phải 20.
Mọi số object dưới đây dùng TTA ×1, cùng bộ chấm 7 lớp và cùng nhãn với `poly50 / poly75` trong log.

| Thước đo | Kỳ vọng (H207) | E191 (chỉ model) | os62 + hậu kỳ @0,50 |
|---|---|---|---|
| F2 nét Val13 (TTA ×8) | ≥ 0,952 | 0,952 | 0,956 (mục 4) |
| Val13 POLY50 / POLY75 | ≥ 0,945 / ≥ 0,935 | **0,938 / 0,932** (P 0,919, R 0,943) | 0,945 / 0,939 |
| GT5 / VW8 POLY50 | ≥ 0,950 / ≥ 0,940 | 0,947 / 0,931 | 0,950 / 0,941 |
| Train188 POLY50 / POLY75 | ≥ 0,948 / ≥ 0,940 | 0,932 / 0,927 | 0,947 / 0,939 (mục 4) |
| All201 POLY50 | ≥ 0,947 | 0,932 | chưa chấm lại |
| Trang kém nhất Val (`vw_f4af`) | ≥ 0,880 | 0,869 | 0,921 |
| Tee / Elbow vuông / Eccentric Reducer | ≥ 0,92 / 0,74 / 0,92 | 0,861 / 0,562 / 0,946 | 0,967 / 0,714 / 0,941 |

Chênh Val13 với os62: −0,007, khoảng tin cậy 95 % theo trang [−0,020; +0,004]. Bỏ riêng `vw_f4af` thì ngang nhau (0,948 và 0,949).

**Bản vẽ lạ (số object, os62 @0,50 / os66 @0,35 / E191).** Chưa có nhãn nên đây không phải độ chính xác.

| Trang | os62 | os66 | E191 | Ghi chú |
|---|---:|---:|---:|---|
| US P06, P07, P09, P10, P13 | 8, 4, 1, 0, 0 | 159, 45, 74, 26, 92 | **280, 76, 82, 34, 100** | xem ảnh P06: phủ ống tốt hơn os66 |
| US P11, P12 | 254, 289 | 279, 302 | 311, 335 | |
| US P08, P15 | 0, 0 | 2, 24 | 5, 5 | P15 kém os66 |
| **US P14 (không có ống gió)** | 0 | 0 | **40, sai hết** | 36/40 là ký hiệu tròn / lục giác |
| 0875 | 943 | 927 | 917 | trên nền: 2 / 2 / 2 |
| 9062 | 390 | 392 | 342 | trên layer ống: 340 / 342 / 339 |
| M-MH | 842 | 841 | 811 | trên layer ống: 798 / 798 / 795 |
| VME p2, p3 | 59, 72 | 49, 55 | 50, 73 | |

**Nguyên nhân lỗi trên Val13 (3.276 nhãn, IoU 0,50):** đúng 3.089; dựng được khối nhưng model không giữ 92 (74 là Duct, 54 nằm ở hai trang `vw_f4af` và
`vw_e241 p1`); sót nét nên không có khối 47; sai lớp 38; không dựng được khối dù đủ nét 10. Có 235 object thừa: 121 trên nền, 114 sai hình trên ống.

**Thay từng phần trên cùng nét E191:** hậu kỳ cũ @0,35 cho 0,943, @0,50 cho 0,937. Đầu đa giác (0,938) đã gần thay được bộ hậu kỳ.

**Kết luận:**
- **H207 bị bác bỏ theo tiêu chí ghi trước**, vì US P14 có 40 object sai (ngưỡng bác bỏ là > 5). Val13 POLY50 cũng dưới mức đạt 0,940. Chưa thay os62.
- **H208 (cạnh ứng viên) ở vùng xám:** Val13 +0,0034 (cần ≥ 0,005), Train188 +0,0015; 16/21 object được cứu trên Val là đúng hình; 0875 không thêm
  object nền nào. Giữ lại, vì không gây hại.
- **Lỗi ký hiệu tròn / lục giác là lỗ hổng dữ liệu train:** chỉ 2/82.472 object nhãn có hình tròn, còn mẫu âm hình tròn là 30/3.442 trên 18 trang Train đã
  đếm. Hộp nhiễu tổng hợp (`neg_boxes`) chỉ dạy phần chọn nét, không có khối tương ứng trong cache nên đầu đa giác chưa từng thấy.
- **Bước sau:** dạy đầu đa giác loại ký hiệu ghi chú; giữ Duct đã dựng được khối nhưng bị loại; sau đó mới cải thiện phần chọn nét cho `vw_f4af`.

### Object vẽ đè lên nhau (F383, 2026-12-24, sửa ở suy luận, không train lại)

Ống ở hai cao độ vẽ chồng lên nhau: khâu dựng khối có đủ khối kín của cả hai, nhưng mạng chấm khối nằm trong object khác thành `other`, vì nhãn chỉ có 97 / 86.472 object lồng như vậy.
Sau pha 2B, khối bị loại mà viền là nét chưa object nào dùng được chấm lại bằng chính hai pha đó, trên đồ thị đã gỡ object che nó (`covered_faces`, `subset_poly_graph`; tắt bằng `second_look=False`).
Trên 26 trang thêm 35 object, 24 object có `p_cls` ≥ 0,80 đều là thật khi soi ảnh; object cũ không đổi; khoảng 0,1 s mỗi trang. Cách bền hơn là bổ sung nhãn cho object bị che rồi train lại.

### Lượt sửa `v0.69.5` và E192 (H209, ghi trước khi train)

**Bằng chứng (F370, điểm thô từng khối của E191 trên 7 trang Val và 5 trang Train).**

- Trong 69 object Val đã dựng được khối nhưng bị loại, 46 rơi ở điểm object < 0,28. Phần lớn có đa giác trùng khít nhãn; điểm nét trên viền trung vị chỉ 0,20
  và 98 % dưới 0,60. Model đoán IoU của chúng gần 0 dù IoU thật là 1.
- Hạ ngưỡng không giải quyết được: 0,45 → 0,35 chỉ thêm 0,0006 trên Val và 0,0004 trên Train.
- Ở US P14, ký hiệu ghi chú có điểm nét cao nên được nhận là cút.
- Nguyên nhân chung: trên trang Train, phần chọn nét gần như luôn đúng, nên đầu đa giác học tắt "điểm nét thấp là nền, điểm nét cao là ống" và bỏ qua hình dạng.

- **Sai lớp phụ kiện (F371):** trong các Tee đã tìm được, E191 gọi sai 14,8 % ở Val và 14–15 % ngay trên Train, chủ yếu thành Elbow; nhãn các ca xem lại đều
  đúng. Mạng 96–96 chỉ đọc 76 đặc trưng hình khối, trên cùng khối và cùng đặc trưng lúc suy luận, đúng 94,4 % Tee ở Val (E191 85,2 %) và 99,6 % ở 36 trang
  Train (94,5 %). Thông tin có đủ; đầu đa giác làm mờ hình của chính khối sau 3 lớp trộn láng giềng. Đổi cách mã hóa đặc trưng (chia ngưỡng, tuyến tính
  từng đoạn) không giúp, nên không dùng.
- **Mất chân rẽ do sót nét (ảnh user):** dựng lại đúng hình đó, khối được đề xuất khi hai nét bị sót cùng cỡ bút với ống; việc giữ hay bỏ thuộc mục 2 dưới đây.

**Sửa (thêm 17.729 tham số, không đổi nhãn):**

1. `background_symbol_faces`: đưa ký hiệu thật của chính trang Train (vòng tròn, lục giác, thoi, khung thiết bị; một nét kín hoặc 3–12 nét rời) vào cache làm
   mẫu nền, tối đa 32 hình tròn và 32 hình khác mỗi trang, mỗi mẫu lặp tối đa 4 lần. Mỗi trang Train có trung vị 144 ký hiệu tròn (đếm 41 trang).
2. `_belief_swap_index` (chỉ khi train): 15 % object đúng nhận bằng chứng nét của một khối nền, 30 % khối nền nhận bằng chứng nét của một object đúng.
   Hình dạng, ảnh, láng giềng và nhãn giữ nguyên, nên đầu đa giác buộc phải nhìn hình.
3. `geo_skip`: đường đi thẳng từ hình khối tới điểm lớp và điểm object, cộng vào kết quả pha 2A, có loss riêng (0,5). Khởi tạo 0 nên bước đầu giống hệt E191.
4. Cạnh ứng viên nhận thêm nét cùng cỡ bút có hai đầu chạm giữa thân nét khác (cạnh chân rẽ trên tường ống dài): Val recall đề xuất IoU ≥ 0,75
   0,973 → 0,975, thêm 4 % khối.
5. Trộn ngẫu nhiên thứ tự khối trong cache, để bước cắt số khối của cửa sổ không luôn giữ cùng một nhóm. Cache mang tên mới `poly69s`, tự dựng lại song song.

**E192:** khởi tạo từ `best.pt` của E191, 12 epoch, cùng dữ liệu.

- **Đạt (H209):** US P14 ≤ 5 object; Val13 POLY50 ≥ 0,945 và POLY75 ≥ 0,939 (bằng os62 + hậu kỳ); US P06 ≥ 250; 0875 có ≤ 5 object trên nền.
- **Bác bỏ:** US P14 > 15, hoặc Val13 POLY50 < 0,938 (không hơn E191).
- **Riêng phân lớp:** Tee đúng lớp ≥ 0,93 trên các Tee Val tìm được (E191 0,852), Elbow không thấp hơn 0,985 (E191 0,988).
- Các thay đổi chạy chung một lượt; mỗi cái có số đo riêng: ký hiệu → US P14, đổi bằng chứng nét → Duct bị loại, `geo_skip` → Tee đúng lớp.

```bash
!openstroke train \
    data=/content/hvac_v12/e13_v12_obj7_verified \
    model=openstroke69-poly \
    weights=/content/drive/MyDrive/Train/OpenStroke69_HVAC/e191_os69_poly_hvac_v122/fold0/best.pt \
    epochs=12 \
    scores=true \
    cache=/content/hvac_v12/cache \
    project=/content/drive/MyDrive/Train/OpenStroke69_HVAC \
    name=e192_os69_poly_hvac_v12
```

### Soi toàn bộ 201 trang và bản `v0.69.6` (F372, H210, ghi trước khi train; E192 chạy trên bản này)

**80.764 nhãn, 84.419 object của E191, phân loại không theo tên lớp:**

| Nhãn | Val13 | Train 188 | Nguyên nhân |
|---|---:|---:|---|
| Đúng | 94,3 % | 94,1 % | |
| Có khối, model không giữ | 2,8 % | 2,4 % | điểm nét thấp (F370) và nhãn mâu thuẫn |
| Sai lớp | 1,2 % | 1,4 % | lớp ít mẫu: Tee 14 %, Eccentric Reducer 9 %, Elbow vuông 6 % (toàn tập) |
| Phần chọn nét sót nét | 1,4 % | 1,1 % | |
| Đủ nét, không dựng được khối | 0,3 % | 1,0 % | bước dựng khối tự xóa |

| Object thừa | Val13 | Train 188 |
|---|---:|---:|
| Không có nhãn ở đó | 6,3 % | 7,4 % |
| Mảnh / lệch / gộp nhãn | 0,7 % | 1,4 % |

1. **Nhãn thiếu, không phải model sai, chiếm phần lớn object thừa.** Trong 6.172 object không có nhãn, phần lớn ca xem ảnh (90 ca ngẫu nhiên) là cút, tê, chân rẽ,
   đoạn ống thật; 3.516 object có điểm lớp ≥ 0,80. Precision đo được vì thế thấp hơn thực tế, nhưng chưa có số chính xác vì chưa ai duyệt.
2. **Loss đang phạt nặng nhất đúng các ca này.** 3.570 khối trên 141 trang Train được vẽ trọn bằng nét có nhãn mà không có nhãn object. E191 vẫn nhận 18 %; 82 % còn
   lại nó loại, và ảnh cho thấy loại đúng (khung miệng gió, cổ ống mềm, khe). Bỏ hết nhóm này khỏi train sẽ mất mẫu sai tốt.
3. **Bước dựng khối xóa khối thật.** 374/564 khối bị mất trên 26 trang là do bước nối mặt bích mỏng (ngưỡng 2,2 pt, viết cho van gió) kéo ống đè lên chân rẽ dày
   1,2–1,4 pt. Đây là cơ chế khớp với ảnh mất chân rẽ của user. Nhãn có cạnh ngắn < 1 pt chỉ đạt 61 %, 1–2 pt đạt 86 %, từ 2 pt trở lên 95–96 %.

**Rà giả định riêng của HVAC:** 19/20 kiểu hình thử (tam giác, chữ U, sao, tròn, lưới ô, khối lồng nhau, phòng 600 pt) dựng đúng. Bốn chỗ còn gắn cứng, đã sửa:

| Trước | `v0.69.6` |
|---|---|
| Bước làm sạch được xóa khối đã vẽ | Hình vẽ gốc đứng trước, bản làm sạch chỉ thêm phương án, model chọn |
| Đổi số lớp thì bỏ toàn bộ đầu đa giác; đổi tên cùng số lớp thì giữ nghĩa cũ | Chuyển theo tên lớp: lớp trùng tên giữ những gì đã học, lớp mới bắt đầu từ 0, phần hình khối giữ nguyên |
| Không bao giờ giữ object nằm trong object khác | Đọc từ nhãn Train; nhãn có lồng nhau (≥ 0,5 %) thì để đầu chồng lấn quyết định |
| Thiếu `obj_class_names` thì không train đa giác | Lấy tên lớp từ file nhãn; báo tên nào có nhãn nhưng không train |

**Loss cho nhãn có thể thiếu (`y = -2`):** khối không có nhãn, được vẽ ≥ 80 % bằng nét có nhãn hoặc có ≥ 15 % viền chạm object có nhãn. Đích vẫn là nền; trọng số giữ 1
tới khi model tin 0,5 và giảm còn 0,1 ở 0,9. Không sinh nhãn. Ký hiệu đứng riêng và object có nhãn tên khác vẫn phạt đủ.

**Đo không cần GPU (nét E191):** object tìm được ở IoU ≥ 0,50 / 0,75 trên 44 trang Train 0,987 / 0,983 → 0,992 / 0,989 (thêm 3 % khối); trên 9 trang Val 0,981 / 0,972 → 0,983 / 0,974.

**Tiêu chí H210 cho E192 (thêm vào H209):** nhãn có cạnh ngắn 1–2 pt đúng ≥ 0,90 trên toàn tập (E191 0,861); "có khối, không giữ" ≤ 2,0 % ở Val (E191 2,8 %).

Kết quả E192: chưa chạy GPU.

### Dữ liệu v13 và E193 (F377, H211, ghi trước khi train)

**Bằng chứng (F372–F376).** Khoảng 6.200 object E191 tìm ra không có nhãn, phần lớn là ống và phụ kiện thật. Loss phạt model đúng ở các ca đó. Nhãn cũ còn lẫn Chân rẽ với
Eccentric Reducer, và một số phụ kiện ba nhánh từng bị gọi là Elbow.

**Cơ chế.** Chỉ đổi nhãn, không đổi mạng, loss hay lịch train: 5.708 object được thêm và 945 nhãn cũ đổi lớp theo luật user xác nhận. Vì vậy chênh lệch giữa E192 và E193
đo đúng tác dụng của nhãn.

**E193:** công thức E192 (`v0.69.6`), khởi tạo từ `best.pt` của E191, 12 epoch, dữ liệu `e13_v13_missing_labels`. Chưa chạy E192 thì chạy thẳng E193.

Mốc trên cùng 13 trang Val v13 (POLY50 / POLY75): E191 0,9413 / 0,9353 (P 0,973 R 0,934), os62 + hậu kỳ 0,9552 / 0,9489 (P 0,972 R 0,951).

- **Đạt (H211):** Val13 POLY50 ≥ 0,955 và POLY75 ≥ 0,949; recall Val ≥ 0,950 (E191 0,934); Tee ≥ 0,93 (E191 0,861, os62 0,967); Eccentric Reducer ≥ 0,95 (E191 0,951).
- **Bác bỏ:** Val13 POLY50 < 0,945, hoặc US P14 > 15 object.
- Tiêu chí ngoài Val của H209 giữ nguyên: US P14 ≤ 5, US P06 ≥ 250, 0875 có ≤ 5 object trên nền.
- Số trên v13 không so với số trên v12. Mốc cũ đã chấm lại trên cùng nhãn.

```bash
!pip install --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_hvac_e13_v13_missing_labels_data.zip -d /content/hvac_v13
```

```bash
!openstroke train \
    data=/content/hvac_v13/e13_v13_missing_labels \
    model=openstroke69-poly \
    weights=/content/drive/MyDrive/Train/OpenStroke69_HVAC/e191_os69_poly_hvac_v122/fold0/best.pt \
    epochs=12 \
    scores=true \
    cache=/content/hvac_v13/cache \
    project=/content/drive/MyDrive/Train/OpenStroke69_HVAC \
    name=e193_os69_poly_hvac_v13
```

Kết quả E193 (log Colab, best epoch 8): POLY50 Val **0,951** (GT 0,957, Viewer 0,947), POLY75 0,946, recall 0,953, Tee 1,000 / 0,974. Vùng xám của H211: hơn E191 0,010, còn thiếu 0,004 so với
mốc 0,955.

Chấm từ `all_scores.npz`, nhãn v13, so cùng cách với E191 (F381):

| | E191 | E193 |
|---|---:|---:|
| Val 13 trang, POLY50 / POLY75 | 0,9413 / 0,9353 | **0,9515 / 0,9464** |
| Train 188 trang | 0,9389 / 0,9335 | 0,9556 / 0,9517 |
| Toàn bộ 201 trang | 0,9390 / 0,9336 | 0,9554 / 0,9514 |
| Val: precision / recall | 0,973 / 0,934 | 0,943 / 0,954 |
| US P14 (không có ống gió), số object sai | 42 (cùng code mới) | 8 |
| US P06 | 281 | 258 |
| 0875, tổng / trên nền | 917 / 2 | 961 / 3 |

Đạt: recall, Tee, Eccentric Reducer (0,953), P06, 0875. Chưa đạt: POLY50, POLY75, P14 ≤ 5. Không chạm tiêu chí bác bỏ. Trên P13 hết nhận phòng thành ống; trên P15 bắt được
tuyến ống E191 bỏ qua (xem ảnh, chưa có nhãn).

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (`ResNet18` pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết kế thừa từ `OpenStroke66-Poly`. Cam: mới ở `v69`. Nét đứt: tín hiệu phụ / ngắt hoàn toàn gradient (`detach`, `0,0` grad chảy ngược về Stage 1).

```mermaid
flowchart TB
  IN[/"Đầu vào vector (khử trùng lặp không mất mát)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5<br/>drop_cad_packing: triệt log_nseg & close_path"/]
  RN["ResNet18 (ImageNet, BSD-3-Clause)<br/>/4 /8 /16 /32 + FPN (128ch)"]
  CAD["ImageBranchV66 (CAD Stem v2 + Hi-Res /2 32ch)<br/>+ CorridorContextV66 (4..72 pt)"]
  S1["Stage 1 sạch kế thừa (OpenStroke66-Poly, 0 obj_v67)<br/>PTv3 U-Net + GAT + StyleGlobalPolyV66 + BeliefRefiner<br/>+ UnifiedObjectRefinerV69 (+facing_enc zero-init 1.280)"]
  PROP["Proposer v69 (0 tham số, 0 HGB)<br/>promote_dash_chains + F261 + chia bích chung + hành lang hở chưa phủ<br/>→ bdry đa sở hữu, int, 76D CAD+Ink D4, E_adj (12D), E_ov (20D)"]
  P2A["Pha 2A: PolyBRepHeadV69 Full-Graph (909.456)<br/>bdry + int + SymRoI5x5 + geo_enc 76D → 3×PolyGraphLayer (d=128)<br/>→ fg_head_1 + cls_head_1 (K_obj) + iou_head + ov_head 20D phản đối xứng"]
  NMS["Lọc Pha 2A + NMS phản đối xứng<br/>→ Tập đa giác sống sót sạch keep_idx & đồ thị con E_adj_clean"]
  P2B["Pha 2B: Clean-Graph Neural Refiner = 100% Neural M5 (512.221)<br/>14D Topo đồ thị sạch GPU (cổng, rẽ hông, CC) + 2×PolyGraphLayer<br/>→ Đầu dư zero-init: cls_delta_2b + fg_delta_2b"]
  OUT[/"Đầu ra trực tiếp: đối tượng đa giác khép kín (0 HGB, 1 file .pt)<br/>vertices, class, fg_score, iou, strokes, shared_strokes<br/>(tùy chọn + hậu tố siêu nhẹ: vuông tròn / góc / Miệng gió)"/]

  IN --> RN & CAD & S1
  RN --> CAD --> S1
  S1 -. "prob + same_obj edges (detach)" .-> PROP
  S1 -. "h_stroke + prob (detach 0 grad)" .-> P2A
  CAD -. "hi_map /2 (detach 0 grad)" .-> P2A
  RN -. "fpn_map /4 (detach 0 grad)" .-> P2A
  PROP --> P2A --> NMS --> P2B --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,S1 own
  class PROP,P2A,NMS,P2B newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke66-Poly`: `+1.422.957` tham số (`+8,08 %`, với `K_obj = 8`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `obj_refiner_v66.facing_enc` | `Linear(6, 32) → GELU → Linear(32, 32)` *(zero-init cho hành lang đối diện không bích)* | `(E_face, 32)` | `1.280` |
| `propose_closed_polygons_v69` + `build_poly_brep_graph_v69` | Đề xuất B-Rep (`promote_dash_chains` + `F261` + chia bích chung + hành lang chưa phủ) + `76D` `FEATURES_63` & hình thái `D_4` + `E_adj (12D)` + `E_ov (20D)` | `(M, 76)`, `(M, 25, 2)`, đồ thị | `0` |
| `poly_head_v69.bdry_proj` + `int_proj` | `Linear(128, 64)` gộp `[mean, max]` nét viền đa sở hữu + `Linear(64, 32)` gộp nét lòng ống | `(M, 64)`, `(M, 32)` | `10.336` |
| `poly_head_v69.sym_roi` (`SymRoI5x5`) | Chiếu `/2 hi_map (32→16)` & `/4 fpn_map (128→16)` tại 25 điểm MRR → gộp 8 quỹ đạo `D_4` (`256D`) → `LN → Linear(256, 64) → GELU` | `(M, 64)` | `19.552` |
| `poly_head_v69.geo_enc` + `node_enc` | `LN(76) → Linear(76, 96) → GELU → Linear(96, 96)` + hợp nhất 4 luồng `(264D)` → `LN → Linear(264, 128) → GELU → Linear(128, 128)` | `(M, 128)` | `67.816` |
| `poly_head_v69.adj_enc` + `ov_enc` + `self_edge_emb` | Mã hóa cạnh kề `12D → 128D`, cạnh chồng lấn `20D → 128D` (2 chiều đảo dấu `8D`), và vector tự nối `128D` | `(E_all, 128)` | `37.568` |
| `poly_head_v69.layers_2a` (`3 × PolyGraphLayer`) + `norm_2a` | 3 tầng Graph Transformer Pha 2A `d=128, H=4` có bias cạnh + segment-softmax + cổng toàn trang + Pre-LN FFN `128→256→128` | `(M, 128)` | `646.924` |
| `poly_head_v69.fg_head_1` + `cls_head_1` + `iou_head` | Đầu nhị phân `fg_head_1 (128→64→1)` + đầu động `cls_head_1 (128→128→K_obj)` + `iou_head (128→64→1)` | `(M,)`, `(M, K_obj)`, `(M,)` | `34.186` |
| `poly_head_v69.ov_sym_mlp` + `ov_dir_mlp` | Phân giải chồng lấn phản đối xứng tuyệt đối `20D` (`12D` đối xứng + `8D` phản đối xứng kèm Orphan-Parent) → `[KEEP_BOTH, A_WINS, B_WINS]` | `(E_ov, 3)` | `93.074` |
| `poly_head_v69` Pha 2B (`clean_in_proj`, `clean_adj_enc`, `clean_self_emb`, `2×PolyGraphLayer`, `norm_2b`, `cls_delta_2b`, `fg_delta_2b`) | Tính `14D` topo đồ thị sạch GPU (`_compute_clean_graph_topo_gpu`) → `2` tầng Graph Transformer trên `keep_idx` & `E_adj_clean` → đầu dư zero-init tinh chỉnh lớp & điểm `fg` | `(K, K_obj)`, `(K,)` | `512.221` |
| **Tổng phần mới ròng vs `v66-poly`** | *(+`8,08 %` trên nền `17,61 M`; thay thế hoàn toàn `41 MB` bộ HGB `Micro-Suite v3.1`)* | | **`1.422.957`** |

### Tổng hợp

| Phần (`openstroke69-poly` · 2-Phase Cascade B-Rep, `K_obj = 8`) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `58,66 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke48–66-Poly`, Stage 1 sạch) | `6.445.828` | `33,86 %` | tự viết (`openstroke48–66-poly`) |
| **Phần mới `v69`** (`facing_enc` + `PolyBRepHeadV69` 2 pha + `76D` + Neural `M5`) | **`1.422.957`** | **`7,48 %`** | tự viết |
| **Tổng `openstroke69-poly`** *(nạp ấm từ `E188` `pretrain=True`: `19.043.104`, deploy fp16 `~38,1 MB`)* | **`19.035.697`** | **`100 %`** | **`41,34 %` tự viết** |
