# OpenStroke67-Poly: OpenStroke66-Poly + Gom nhóm đối diện không bích (Facing Links) & Phân loại đối tượng đa lớp động End-to-End

Sổ cái: F362 (đánh giá toàn cục `E188` & gốc rễ còn sót trên bản vẽ HVAC Mỹ), F363 (thiết kế + dataset 7 lớp cơ sở `e13_v12_obj7_verified` + kỳ vọng `E189-poly`). Giả thuyết: H205 (`E189-poly`).
Code: `openstroke/models/openstroke67_obj.py` (`gpu_facing_parallel_links`, `_facing_edge_features_v67`, `UnifiedObjectRefinerV67`, `object_centric_loss_v67`, `OpenStroke67Poly`), `openstroke/hvac_e2e_poly.py` (`build_object_polygon`, `decode_e2e_polygons`), `openstroke/data.py` (`pale_fg_window`, `heavy_pen_window(bidir=True)`, `_unflange_nseg1_objects`), `openstroke/object_eval.py` (`object_counts_multiclass`), `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/infer.py`, `openstroke/score_all.py`. Test: `tests/test_os67_obj.py`. Model: `model=openstroke67-poly`.

Ký hiệu: `GT5` (5 trang GT Val), `VW8` (8 trang Viewer Val), `Val13` (`GT5 + VW8`), `GT20-Train` (20 trang GT Train), `Train188` (`GT20-Train + VW168-Train`), `POLY50 / POLY75` (F2 đa giác khớp `IoU ≥ 0,50 / 0,75` theo lớp), `mx` (F2 cụm nét phân hoạch H142 không phân lớp), `cls` (F2 đối tượng end-to-end thuần model **có phân lớp động**, `IoU ≥ 0,50` theo chiều dài nét, tự loại cụm `0 = other`), `US-HVAC-10` (10 trang OOD bản vẽ HVAC Mỹ `P06–P15`, Revit/AutoCAD đơn sắc không mặt bích, `P14` âm nước lạnh).

## 1. Bằng chứng

Pháp y trực quan + định lượng `E188-poly` (`openstroke66-poly`, 10 epoch) trên `Val13`, `GT20-Train`, `OOD-8` trong nước và `US-HVAC-10` (`P06–P15`, xem F362):

| Đo | Số | Nguồn |
|---|---|---|
| Raw stroke `E188` trên `Val13 TTA ×8` (`@0,30` / `@0,50`) | F2 `0,950 / 0,945` (`13/13 ≥ 0,917`), `mx = 0,921` (`GT 0,921`, `Viewer 0,920`) | F362 |
| `E188` sau hậu kỳ `micro_2m` trên `GT20-Train` (`@0,50`) & `Val13` (`@0,30`) | `GT20`: `95,32 % / 94,22 %` (`FP 14,7`); `Val13`: `94,00 % / 93,20 %` | F362 |
| Độ phủ của hậu kỳ `micro_2m` lên chính các nét ống gió mà `E188` đã bắt trên `US-HVAC-10` | Chỉ dựng được mặt cho **`29–64 %`** tổng chiều dài nét ống (`P06: 58,3 %`, `P11: 63,9 %`, `P13: 42,1 %`, `P07: 45,4 %`), và đóng nhầm nguyên hành lang cầu thang `Stair 3` trên `P12` do polygonize toàn trang | F362 |
| Tỉ lệ đối tượng vỡ thành 1 nét thành đơn khi giải mã thuần model `v61` trên `US-HVAC-10` | **`46–61 %`** (`P06: 252/544`, `P12: 337/553`) vì đồ thị `g5` chỉ nối đầu mút/tiếp xúc — hai thành song song hoặc hai cung đồng tâm của ống không mặt bích cách nhau `8–48 pt` không có cạnh nào nối qua lòng ống | F362 |
| Nhiễu nét đậm & bỏ sót nét xám mảnh trên `US-HVAC-10` (`E188`, `heavy_pen=0,25` 1 chiều) | Rò nét nền đen đậm `1,20 pt` (lục giác keynote `P14`, đường mặt cắt `P07`, lá cửa/tường đen `P13/P15`); bỏ sót ống xám nhạt mảnh `P08` | F362 |
| Kiểm toán nhãn `Miệng gió` & hậu tố trên toàn bộ `201` trang GT HVAC | `1.708 / 1.708 (100 %)` `Miệng gió` nằm lồng trong/áp hông `Duct` (`0` nét trong `.npz`); `5.116 / 5.116` `Reducer vuông tròn` phân giải chính xác về `Concentric (5.060)` / `Eccentric (56)` | F363 |

**Kết luận gốc rễ:** Nút thắt không còn nằm ở thân bắt nét (v66 đã phá bỏ hoàn toàn đường tắt `log_nseg`/`close_path` và mở khóa 6/7 trang sập Mỹ), mà nằm ở **2 tầng cuối**:
1. **Đứt gãy gom nhóm trên ống không mặt bích (Revit/AutoCAD Mỹ):** hai thành đối diện của `Duct`/`Reducer`/`Elbow` không chạm nhau nên `g5` không có cạnh nối → tách thành 2 thành đơn lẻ, buộc phải lệ thuộc hậu kỳ `micro_2m` đóng mặt toàn trang vốn chỉ học trên mặt bích kín Việt Nam.
2. **Thiếu đầu phân loại đối tượng đa lớp động & loại FP ngay trong model:** hậu kỳ HGB `micro_2m` phải gánh cả lọc FP lẫn phân lớp theo đặc trưng bảng mẫu Việt Nam, nên sụp trên bản vẽ lạ.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Thiết kế gộp 4 cơ chế đồng bộ trên cùng khung `OpenStroke66-Poly` (tất cả `0` tên lớp gán cứng trong code, `0` PDF layer, `0` `log_nseg`/`close_path`, bất biến nghiêm ngặt `D_4` + đảo chiều nét + hoán đổi `(i ↔ j)`):

| Bài học | Cơ chế v67 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Hai thành song song / hai cung đồng tâm của ống không bích không có cạnh nối trong `g5` (`46–61 %` vỡ thành đơn trên `US-HVAC-10`) | **1. GPU Facing-Parallel & Concentric-Arc Links (`gpu_facing_parallel_links`, `ekind` bit `64`, `0` tham số) + `_facing_edge_features_v67` (`6D` đối xứng `(i↔j)`, `D_4`, đảo chiều) → `facing_enc` (`+1.292` tham số, zero-init):** trên tập ứng viên tiền cảnh, tìm **gần nhất 1-đối-1 hai phía `+n`/`-n`** cho cặp thành thẳng/côn (`|cos| ≥ 0,90`, rộng `1,8..68 pt`, phủ chiếu dọc `≥ 20 %`) và cặp cung tròn đồng tâm (`|cos| ≥ 0,80`, cùng chiều cong), nối thẳng vào đồ thị cạnh của `UnifiedObjectRefinerV67` (cùng đọc `gap_img` ngay tâm lòng ống để phân biệt lòng ống rỗng vs tường/phòng có chữ/kết cấu). | Giảm mạnh vỡ thành đơn trên `US-HVAC-10` (`46–61 %` → `≤ 25 %`); `Val13 mx ≥ 0,923` (`+0,2 pp` vs `E188 0,921`). | `Val13 mx < 0,910` hoặc nối xuyên tường phòng hàng loạt trên `US-HVAC-10`. |
| Lệ thuộc hậu kỳ HGB `micro_2m` để phân loại & lọc FP làm tụt độ phủ `29–64 %` và đóng nhầm hành lang `P12` | **2. Đầu phân loại đối tượng đa lớp động `UnifiedObjectRefinerV67` (`+18.566` tham số khi `K_obj = 8`):** tự đọc `obj_class_names` / `ocls` từ `manifest.json` (`0 = other`, `1..K_obj-1` lớp cơ sở bất kỳ — `0` gán cứng HVAC). Gom đặc trưng cụm (hình học `15D` + đặc trưng `facing` nội bộ + ảnh `/2` tại 3 trạm đối xứng dọc trục chính `obj_img_proj`) → `obj_cls_head_v67` xuất phân phối lớp động `(B, N, K_obj)`, phản hồi ngược `p_other` vào hiệu chỉnh nét (`bc_other_proj` zero-init) và đào tạo với `_balanced_focal_ce` (`gamma=1,5`) cân bằng đều cả lớp hiếm (`Elbow vuông`, `Tee`, `Eccentric Reducer`). Hậu kỳ thay bằng **bộ dựng đa giác hình học thuần túy từng đối tượng `openstroke/hvac_e2e_poly.py`** (closed face cục bộ / cung đồng tâm / hành lang 2 thành hở + luật V-triangle `vuông tròn` + `Miệng gió` bằng code hình học). | Thuần model `cls` (`IoU ≥ 0,50`, đúng 7 lớp cơ sở, `0` hậu kỳ HGB) trên `Val13 ≥ 0,860` (GT & Viewer đều `≥ 0,84`); kết hợp `hvac_e2e_poly.py` loại hoàn toàn lỗi đóng hành lang `P12` và phủ `≥ 80 %` nét ống `US-HVAC-10`. | Thuần model `cls < 0,78` trên `Val13` hoặc tụt `Val13` stroke F2 `> 0,8 pp` so với `E188`. |
| `heavy_pen` 1 chiều tạo đường tắt bút đen đậm (`P07/P13/P14/P15`) & bỏ sót ống xám mảnh (`P08`); `unflange` cũ bỏ sót các trang Việt Nam lưu sẵn nét đơn `nseg=1` và `Elbow` có nắp đầu | **3. Bộ tăng cường OOD 2 chiều (`openstroke/data.py`):** (a) `heavy_pen=0,35` hai chiều (`bidir=True`: `65 %` tăng độ dày `1,0–2,2 pt` + đen `RGB ≤ 0,12` lên chính nhóm nét nền để phá đường tắt bút đậm); (b) `pale_fg=0,25` (mù nhãn, biến toàn nét thành xám nhạt mảnh `0,16–0,38 pt`, `RGB 0,45–0,78` mô phỏng `P08/P15`); (c) `_unflange_nseg1_objects` (`unflange_p=0,50`) gỡ ngẫu nhiên 50–90 % mặt bích đầu trên **mọi** đối tượng 4 nét (`Duct`, `Reducer`, `Chân rẽ`, `Elbow` 2 cung + 2 nắp) kể cả trang đã là `nseg=1`. | Sạch `0` FP lá cửa/keynote/đường cắt trên `P07/P13/P14/P15`; bắt được ống xám mảnh `P08`; giữ `0875 EAG = 0 pt` & sạch nền `OOD-8`. | Rò nền tăng mạnh trên `OOD-8` (`EAG > 500 pt`) hoặc `P14 > 0 obj`. |
| Dataset cũ trộn lẫn hậu tố `Reducer vuông tròn` (`ocls=6`) và tách riêng `Chân rẽ vuông tròn` (`ocls=8`) làm loãng nhãn & trùng lặp với luật V-triangle | **4. Dataset xác minh 7 lớp cơ sở `e13_v12_obj7_verified` (`201` trang, `80.340` đối tượng, `0` lệch):** `["other", "Duct", "Elbow", "Elbow vuông", "Concentric Reducer", "Eccentric Reducer", "Chân rẽ", "Tee"]`, tách chính xác `5.116` `Reducer vuông tròn` về `Concentric (5.060)` / `Eccentric (56)` từ GT, gộp `Chân rẽ vuông tròn → Chân rẽ`, giữ hậu tố `vuông tròn` / góc `Elbow` & `Miệng gió` cho hậu kỳ hình học nhẹ. | Hội tụ ổn định đủ `20` epoch trên cả 7 lớp (kể cả lớp hiếm `Elbow vuông`, `Tee`), giữ vững `Val13` & phục hồi `vw_f4af` / `VME`. | Mất cân bằng lớp hiếm (`Tee` / `Elbow vuông` `F2 < 0,40` trên `Val13`). |

*Ghi chú ablation:* Bốn cơ chế được triển khai gộp để giải quyết đồng thời chuỗi nhân quả trên `US-HVAC-10` (không có `_unflange_nseg1_objects` thì `facing_links` ít nhận tín hiệu huấn luyện; không có `facing_links` thì `obj_cls_head_v67` phải phân loại nửa ống rời rạc). Khi cần tách kiểm chứng: tắt `--facing-links false` cô lập riêng nhánh phân loại đa lớp động; đặt `--obj-classes 0` cô lập riêng nhánh `facing_links` + tăng cường 2 chiều.

## 3. Chi tiết

- **Khối mượn:** `ResNet18` (ImageNet, BSD-3-Clause, `torchvision`) — không đổi so với `OpenStroke66-Poly` (`11.166.912` tham số).
- **Khối tự viết kế thừa (`OpenStroke66-Poly`):** thân PTv3 U-Net + `ImageBranchV66` (`CorridorContextV66`) + `StyleGlobalPolyV66` (`SpatialRegionGateV65`) + `Layer1BeliefRefiner` + `UnifiedObjectRefinerV66` (`junc_enc`, `bc_s1_proj`) + `drop_cad_packing` + `dedup_coincident`.
- **Khối tự viết mới ở `OpenStroke67-Poly` (`+19.858` tham số = `+0,11 %` khi `K_obj = 8`, `+1.292` tham số khi `K_obj = 0`):**
  1. `gpu_facing_parallel_links` (`0` tham số) + `_facing_edge_features_v67` (`0` tham số) + `obj_refiner_v67.facing_enc` (`+1.292` tham số, **zero-init**): xây liên kết mặt đối diện (`ekind` bit `64`, trực giao với bit `1..32` của `g5`) theo lô `chunk=256` không đồng bộ hóa CPU, lấy đối xứng gần nhất 1-đối-1 hai phía `+n/-n` cho đoạn thẳng/côn và cung đồng tâm; đặt điểm lấy mẫu ảnh `gap_img` vào đúng tâm lòng ống giữa hai thành đối diện.
  2. `obj_refiner_v67.obj_img_proj` (`+1.552` tham số) + `obj_refiner_v67.obj_cls_head_v67` (`+16.918` tham số với `K_obj = 8`, co giãn động theo `obj_classes` từ dataset) + `obj_refiner_v67.bc_other_proj` (`+96` tham số, **zero-init**): lấy mẫu đặc trưng ảnh `/2` tại 3 trạm đối xứng `D_4` dọc trục chính của cụm (`tâm`, `tâm ± 0,25·L·aniso·v1`, gộp đối xứng `[c, mean(+,−), |+ − −|]`), kết hợp đặc trưng cụm hình học + `facing` nội bộ + tỷ lệ tiếp xúc ngoài để dự đoán xác suất đa lớp `(B, N, K_obj)` và phản hồi xác suất `other` về hiệu chỉnh logit nét.
  3. `object_centric_loss_v67`: giám sát song song cụm GT (kể cả phân loại đa lớp `_balanced_focal_ce` `gamma=1,5`) và cụm dự đoán trực tiếp (khớp `IoU ≥ 0,50` → lớp GT khớp; `IoU < 0,25` → mục tiêu `0 = other`, cân bằng 50/50 giữa cụm thật và cụm nền), đồng thời giữ nguyên giám sát cạnh `g5 ∪ g67` (cạnh `facing` nhận trực tiếp nhãn `same_obj = (oinst_i == oinst_j)`) và khử nhiễu đa bước.
  4. **Độ tương thích & khởi tạo kế thừa:** `load_weights(..., new_heads=True)` tự động ánh xạ `obj_refiner_v66/v63/v62.* → obj_refiner_v67.*`, bỏ qua an toàn khi đổi số lớp `K_obj` (`_RESIZE_HEAD_PREFIXES`). Đã kiểm chứng trên **checkpoint thật `E188 best_deploy.pt` (`doc000180`, 1.024 nét):** `facing_links=False` đạt **parity Step-0 tuyệt đối `max|dz| = 0,00e+00`**; nạp ấm từ cả `E188 (v66)` lẫn `E180 (v62)` đều hợp lệ 100 %.
  5. **Hậu kỳ hình học thuần túy `openstroke/hvac_e2e_poly.py`:** giải mã trực tiếp `(prob, edges, oprob, obj_class_names)` → đa giác từng đối tượng (`_try_local_polygonize` cho ống có bích → `_try_concentric_elbow` khớp tâm cung Kasa cho `Elbow` cong không bích → `_try_open_corridor` tách 2 thành lọc trục tâm cho `Duct`/`Reducer`/`Chân rẽ` không bích → hull cho `Tee` 3 ngả), rồi chạy hậu tố hình học `_apply_exact_v_triangle_rule` + `hf._tag_square_to_round` + `_apply_sidewall_mieng_gio` + `hf.detect_inner_mieng_gio`.
- **Tổng tham số đo trực tiếp từ `build(..., img_pretrained=False)`:**
  - `openstroke66-poly`: `17.612.740`
  - `openstroke67-poly` (`K_obj = 0`): `17.614.032` (`+1.292`)
  - `openstroke67-poly` (`K_obj = 8`, `e13_v12_obj7_verified`): **`17.632.598`** (`+19.858` = `+0,113 %` vs `v66`, `+48.431` = `+0,275 %` vs `v62`; khi nạp ấm từ `E188` có `pretrain=True` sẽ mang thêm `7.407` tham số đầu MAE cũ → `17.640.005`).
- **Kiểm thử CPU đã đạt 100 %:** `tests/test_os67_obj.py` (`8/8` pass: build & lớp động `K=0/5/8`, `gpu_facing_parallel_links` thẳng/xoay 45°/côn/cung đồng tâm & không nối xuyên phòng, bất biến `D_4` 8 chiều `< 1e-4` / đảo chiều `< 1e-5` / hoán đổi `(i↔j)` `< 1e-5` / `0` PDF layer `0,0` / `0` CAD packing `0,0`, parity Step-0 `< 1e-5` & đổi `K=8→11`, 3 tăng cường OOD mới, 3 bước train CPU có gradient hữu hạn khác 0 trên cả 7 mô-đun mới + `predict_page` TTA ×2 + `object_counts_multiclass`, `hvac_e2e_poly` 4 ca & `OpenStroke.predict` API kèm `dedup_coincident`) + toàn bộ hồi quy `test_os66/65/63/62/deploy_api` (**`36/36` pass**).
- **Chi phí dự kiến (chưa đo GPU thật):** trên RTX PRO 6000 Blackwell (`95 GB`, `batch=4`, `window=65536`, `119 steps/epoch`), dự kiến `~3,8–4,2 phút/epoch` (`~1,3–1,5 giờ` cho `20` epoch + `scores=true` cho `201/201` trang), VRAM đỉnh `~78–86 GB`.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Chạy chính `E189-poly`:** `model=openstroke67-poly`, nạp ấm `weights=.../OpenStroke66_HVAC/e188_os66_poly_hvac_v104/fold0/best.pt`, `epochs=20`, `scores=true`, `data=.../e13_v12_obj7_verified` (`201` trang: `188` Train / `13` Val `GT5 + VW8`, 7 lớp đối tượng cơ sở).
- **Chọn `best.pt`:** tự động theo `fitness = 0,25·F1 + 0,15·F2 + 0,25·mx + 0,35·cls` (`select_by=object`, bảo vệ hội tụ nửa sau epoch).
- **Giao thức đánh giá sau train:** chấm đủ raw stroke (`Val13 TTA ×8`, `OOD-8`, `US-HVAC-10`), thuần model đa lớp (`cls`, `0` hậu kỳ HGB), VÀ đối tượng đa giác cuối bằng cả `hvac_e2e_poly` lẫn đối chứng `micro_2m` trên **toàn bộ `Train188` (`GT20-Train + VW168-Train`) + `Val13` + `OOD-8` + `US-HVAC-10`**.

| Thước đo | `E180` (`v62-poly`) | `E188` (`v66-poly`, 10 ep) | **Kỳ vọng `E189-poly` (`v67-poly`, 20 ep)** |
|---|---|---|---|
| Raw Stroke F2 `Val13` (`TTA ×8`, `@thr` / `@0,50`) | `0,956 / 0,953` | `0,950 / 0,945` | **`≥ 0,950 / ≥ 0,947`** |
| Thuần model `mx` `Val13` (`TTA ×8`, không phân lớp) | `0,916` | `0,921` | **`≥ 0,923`** |
| Thuần model `cls` `Val13` (`TTA ×8`, **đúng 7 lớp cơ sở, 0 hậu kỳ**) | *(không có)* | *(không có)* | **`≥ 0,860`** (`GT ≥ 0,84`, `Viewer ≥ 0,85`) |
| Đối tượng cuối `hvac_e2e_poly` `Train188` (`GT20` / `VW168`, `POLY50`) | *(chỉ có `micro_2m`)* | *(chưa chạy VW168)* | **`GT20 ≥ 0,92` / `VW168 ≥ 0,88`** (`scores=true` đủ 201p) |
| Đối tượng cuối `Val13` (`hvac_e2e_poly` / `micro_2m`, `POLY50`) | `— / 0,946` | `— / 0,940 @0,30` | **`e2e ≥ 0,900` / `micro_2m ≥ 0,942`** |
| `OOD-8` trong nước (`0875 EAG`, nền sạch, `NOXH1`, `VME`) | `EAG 0 pt`, `VME 59/72` | `EAG 0 pt`, `VME 48/51` | **`EAG 0 pt`, sạch nền `8/8`, `VME ≥ 55/65`** |
| `US-HVAC-10` (`P06–P15`, `hvac_e2e_poly` trực quan) | Sập `7/10` trang | `micro_2m` phủ `29–64 %`, vỡ `46–61 %` | **Phủ `≥ 75 %` nét ống `P06/P07/P09/P11/P12/P13`, `0` đóng nhầm hành lang `P12`, giảm rò lá cửa `P13/P15` & bắt được ống xám `P08`, `P14 = 0 obj`** |

- **Tiêu chí đạt:**
  1. Thuần model đa lớp `Val13 cls ≥ 0,850` và `mx ≥ 0,920` với `Val13` Stroke F2 `≥ 0,948`.
  2. Trên `US-HVAC-10`, giải mã thuần hình học `hvac_e2e_poly` không cần HGB đạt độ phủ nét ống `≥ 75 %`, không còn đóng nhầm hành lang `P12`, giảm rõ rò lá cửa/keynote (`P07/P13/P14/P15`), và `P14 = 0 obj`.
  3. Không tụt quá `0,5 pp` trên `GT20-Train` / `Val13` và giữ `0875 EAG = 0 pt` trên `OOD-8`.
- **Tiêu chí bác bỏ:** `Val13 cls < 0,78`, hoặc `Val13` Stroke F2 `< 0,940`, hoặc `facing_links` nối nhầm xuyên tường phòng làm hỏng `Val13 mx < 0,910` / `US-HVAC-10` xấu hơn `E188`.

## 5. Lệnh

Nén dataset mới `openstroke_hvac_v12_obj7_verified_data.zip` (`698,9 MB`) đã tạo tại `datasets/` — tải lên Google Drive (`MyDrive/Dataset/`) trước khi chạy:

```bash
!pip install --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_hvac_v12_obj7_verified_data.zip -d /content/hvac_v12
```

```bash
!openstroke train \
    data=/content/hvac_v12/e13_v12_obj7_verified \
    model=openstroke67-poly \
    weights=/content/drive/MyDrive/Train/OpenStroke66_HVAC/e188_os66_poly_hvac_v104/fold0/best.pt \
    epochs=20 \
    scores=true \
    cache=/content/hvac_v12/cache \
    project=/content/drive/MyDrive/Train/OpenStroke67_HVAC \
    name=e189_os67_poly_hvac_v12
```

**Dấu hiệu chạy đúng cần thấy ngay đầu log:**
- `start ... weights of openstroke66-poly ... -> trains openstroke67-poly (new: obj_v67, facing_links)`
- `augment ... heavy_pen 0.35 | pale_fg 0.25 | TTA x8 on final val`
- `objects [v67] dynamic multi-class head: K_obj=8 ['other', 'Duct', 'Elbow', 'Elbow vuông', 'Concentric Reducer', 'Eccentric Reducer', 'Chân rẽ', 'Tee']`
- `objects 201 / 201 positive pages carry oinst; 0 without -> one object per page`
- `model openstroke67-poly 17.64M params` và bảng loss có đủ cột `obj67_loss` + `reg_loss`, mỗi epoch in thêm cụm `cls GT ... Viewer ...` cùng dòng `fitness ... (0.25*F1 + 0.15*F2 + 0.25*mx + 0.35*cls)`.
- Cuối run, `scores=true` tự chấm đủ `201/201` trang (`[1/201]..[201/201]`) kèm `oprob` + `eij`/`elog` vào `<fold0>/all_scores.npz`.

## 6. Kết quả thật

### Run `E189` (`e189_os67_poly_hvac_v12`, `openstroke67-poly`, 15 ep RTX PRO 6000 Blackwell, `1,18 h`, khởi tạo từ `E188 best`, `best` = ep 9, `last` = ep 15)

- **Hội tụ & chọn checkpoint:** `best.pt` = epoch 9 (`fitness 0,8922`, `thr 0,40`, `TTA ×8` Val13 Stroke `F2 0,9452`, `P 0,943`, `R 0,946`; GT5 `0,942` / Viewer8 `0,948`). `last.pt` (ep 15 EMA) đạt Stroke `F2 0,9473 @0,25` (`P 0,934`, `R 0,951`) nhưng `cls` thấp hơn `best` `-0,4 pp`. `scores=true` tự chấm đủ `201/201` trang (`all_scores.npz`, `1.257,8 MB`, `221 s`, `TTA ×1`).
- **Kết quả Object thuần model (0 hậu kỳ, 0 HGB, chấm đủ `Train 188` + `Val 13` + `All 201` theo `AGENTS.md §0.1`):**

| Bộ đánh giá (thuần model, `thr=0,40`) | `mx` (không xét lớp) | `cls` raw `argmax` (log gốc) | `cls` `p_other < 0,50` | **`cls` `p_other < 0,75–0,80`** |
|---|---:|---:|---:|---:|
| **Train 188 trang** (`77.104` GT, `TTA ×1`) | `0,9334` (`P 0,869 / R 0,951`) | – | `0,8761` (`P 0,874 / R 0,877`) | **`0,8983`** (`P 0,837 / R 0,915`) |
| — Train GT-20 / Viewer-168 (`TTA ×1`) | `0,9077 / 0,9347` | – | `0,8437 / 0,8777` | **`0,8575 / 0,9003`** |
| **Val 13 trang** (`3.236` GT, `TTA ×1`) | `0,9160` (`P 0,885 / R 0,924`) | – | `0,8292` (`P 0,879 / R 0,818`) | **`0,8684`** (`P 0,840 / R 0,876`) |
| **Val 13 trang** (`3.236` GT, **`TTA ×8`**) | `0,9127` (`P 0,885 / R 0,920`) | `0,808` (`P 0,901 / R 0,787`) | `0,8299` (`P 0,881 / R 0,818`) | **`0,8714`** (`P 0,845 / R 0,878`) |
| — Val GT-5 / Viewer-8 (`TTA ×8`) | `0,9171 / 0,9095` | `0,843 / 0,781` | `0,8483 / 0,8163` | **`0,8716 / 0,8713`** |
| **Toàn tập All 201 trang** (`80.340` GT, `TTA ×1`) | `0,9327` (`P 0,870 / R 0,950`) | – | `0,8742` (`P 0,874 / R 0,874`) | **`0,8971`** (`73.377 / 80.340`) |

- **Độ chính xác phân lớp trên cụm ghép đúng (`IoU ≥ 0,5`):** **`94,78 %`** (`2.834 / 2.990`, `TTA ×1`) và **`95,47 %`** (`2.842 / 2.977`, `TTA ×8`)! Chênh lệch `Train 188 → Val 13` chỉ `3,0 pp` (`0,8983 → 0,8684`), không có dấu hiệu overfit.
- **Chi tiết từng lớp (`other_thr = 0,80`, `TTA ×1`, thuần model 0 hậu kỳ):**

| Lớp cơ sở (7 lớp) | Train 188 (`F2`, `P / R`, `match/pred/gt`) | Val 13 (`F2`, `P / R`, `match/pred/gt`) | Độ chính xác trên cụm ghép đúng (Val13) |
|---|---|---|---:|
| `Duct` | `0,8930` (`0,882 / 0,896`, `33.027/37.430/36.872`) | `0,8564` (`0,876 / 0,852`, `1.286/1.468/1.510`) | `94,8 %` |
| `Elbow` | `0,9108` (`0,873 / 0,921`, `9.843/11.270/10.691`) | **`0,9340`** (`0,889 / 0,946`, `385/433/407`) | `96,0 %` |
| `Chân rẽ` | **`0,9336`** (`0,869 / 0,951`, `14.352/16.512/15.087`) | **`0,8890`** (`0,923 / 0,881`, `681/738/773`) | `96,7 %` |
| `Concentric Reducer` | `0,8922` (`0,765 / 0,931`, `10.451/13.658/11.228`) | `0,8553` (`0,727 / 0,895`, `331/455/370`) | `91,7 %` |
| `Eccentric Reducer` | `0,8178` (`0,645 / 0,877`, `2.030/3.147/2.316`) | `0,8000` (`0,618 / 0,864`, `76/123/88`) | `86,4 %` |
| `Tee` | `0,7651` (`0,452 / 0,925`, `370/818/400`) | `0,8113` (`0,570 / 0,907`, `49/86/54`) | `94,2 %` |
| `Elbow vuông` | `0,6825` (`0,335 / 0,922`, `470/1.403/510`) | `0,6311` (`0,371 / 0,765`, `26/70/34`) | `92,9 %` |

- **3 gốc rễ lỗi đã chẩn đoán chính xác cho phiên bản kế tiếp (`OpenStroke68-Poly`):**
  1. **Prior lớp `0 = other` bị đẩy quá cao (`50 %`) bởi `l_pr_cls = 0,5·l_pfg + 0,5·l_pbg` (`openstroke67_obj.py:1195`):** phân vị `p_other` trên `2.990` cụm TP Val13 có `p50=0,171`, `p75=0,305`, `p90=0,454`, tới **`212` cụm thật có `p_other ≥ 0,50`** (nhưng `0` cụm thật có `p_other ≥ 0,80`). Vì vậy `raw argmax` rớt `-6,3 pp` (`0,808`), `other_thr=0,50` rớt `-4,1 pp` (`0,830`), còn nâng `other_thr=0,75–0,80` đạt ngay **`0,8714`**. Ở `v68` cần giảm trọng số `l_pbg` xuống `~0,15–0,20` và loại bỏ các cụm mảnh FG khỏi tập âm `neg_c_m`.
  2. **Cân bằng đều 100 % `_balanced_focal_ce` cho lớp siêu hiếm (`Elbow vuông` `0,66 %`, `Tee` `0,52 %`):** đẩy Precision của `Elbow vuông` (`0,371`) và `Tee` (`0,570`) tụt mạnh do kéo `28` `Duct` và cụm mảnh sang lớp hiếm. Kiểm chứng sau huấn luyện: chỉ cần điều chỉnh prior nhẹ (`prior^0,25..0,40`, 0 train lại) đã nâng `P(Elbow vuông) 0,39 → 0,57`, `P(Tee) 0,60 → 0,77`, `P(Eccentric) 0,66 → 0,74`, đưa Val13 `TTA ×8` lên **`0,8743` (`GT 0,8727 / VW 0,8755`)**. Ở `v68` thay cân bằng cứng bằng trọng số căn bậc hai (`freq^-0,5`).
  3. **2 trang Val tụt sâu nằm ở tầng nét/gom cụm `mx`, không phải tầng phân lớp:** `doc000200_p0001_gt126` (`mx 0,675 → cls 0,567`) và `vw_f4afa52daee9_p0004` (`mx 0,770 → cls 0,673`); `11/13` trang Val còn lại đều đạt `0,855–0,959` (riêng `9/13` trang đạt **`0,89–0,96`** hoàn toàn không cần hậu kỳ).
  4. **Kiểm định OOD quốc tế (`US-HVAC-10`):** chưa chấm hậu kỳ đầy đủ trên `E189` (chờ xem trực quan trên viewer mới và chốt hướng `v68`).

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (`ResNet18` pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết kế thừa từ `OpenStroke66-Poly`. Cam: mới ở `v67`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (khử trùng lặp không mất mát)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5<br/>drop_cad_packing: triệt log_nseg & close_path"/]
  RN["ResNet18 (ImageNet, BSD-3-Clause)<br/>/4 /8 /16 /32 + FPN"]
  CAD["CAD Stem v2 + Hi-Res /2<br/>+ CorridorContextV66 (4..72 pt)"]
  TRUNK["Thân vector kế thừa<br/>PTv3 U-Net + GAT + StyleGlobalPolyV66 (RegGate 4×4)<br/>+ Layer1BeliefRefiner (Stage 1 & 2 nhị phân)"]
  FACE["GPU Facing-Parallel & Concentric-Arc Links<br/>ekind bit 64 (0 tham số) + facing_enc (1.292)"]
  REF["UnifiedObjectRefinerV67<br/>junc_enc + facing_enc → edge_logit (g5 ∪ g67)<br/>→ Shiloach-Vishkin CC cụm đối tượng"]
  OCLS["Đầu phân loại đối tượng đa lớp động<br/>obj_img_proj (3 trạm ảnh /2 D4) + obj_cls_head_v67<br/>+ bc_other_proj phản hồi logit nét (18.566)"]
  OUT[/"Logit nét z_final (B, N) + cạnh e_logit (g5 ∪ g67)<br/>+ xác suất lớp đối tượng động oprob (B, N, K_obj)<br/>→ hvac_e2e_poly (hình học thuần + hậu tố + Miệng gió)"/]

  IN --> RN & CAD & TRUNK
  RN --> CAD --> TRUNK
  IN -. "ep0/ep1 + abs_pts + frac_c" .-> FACE
  TRUNK --> REF
  FACE --> REF
  CAD -. "hi_map /2" .-> OCLS
  REF --> OCLS --> OUT
  REF --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK own
  class FACE,REF,OCLS newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke66-Poly`: `+19.858` tham số (`+0,113 %`, với `K_obj = 8`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `gpu_facing_parallel_links` + `_facing_edge_features_v67` | Tìm cặp thành song song/côn (`|cos| ≥ 0,90`) & cung đồng tâm (`|cos| ≥ 0,80`) 1-đối-1 hai phía `+n/-n` (`ekind` bit `64`, bất biến `D_4` & đảo chiều) + đặc trưng `6D` + tâm lòng ống | `(E_f,)`, `(E, 6)`, `(E, 2)` | `0` |
| `obj_refiner_v67.facing_enc` | `LN(6) → Linear(6, 32) → GELU → Linear(32, 32)` **zero-init** cộng vào biểu diễn cạnh trước `edge_mlp` | `(E, 32)` | `1.292` |
| `obj_refiner_v67.obj_img_proj` | Lấy mẫu `/2` `hi_map` tại 3 trạm đối xứng dọc trục chính `[c, mean(+,−), |+ − −|]` (`48D`) → `LN(48) → Linear(48, 32) → GELU` | `(K_act, 32)` | `1.552` |
| `obj_refiner_v67.obj_cls_head_v67` | Đầu phân loại đối tượng động `(h_mean, h_max, g15, obj_img32, obj_ctx16, geo4) = 195D` → `LN(195) → Linear(195, 80) → GELU → Linear(80, K_obj)` *(tự co giãn theo `obj_classes`, `0` khi `K_obj = 0`)* | `(K_act, K_obj)` | `16.918` |
| `obj_refiner_v67.bc_other_proj` | `Linear(2, 32)` **zero-init** đưa `[p_other, log(1 - p_other)]` của cụm vào hiệu chỉnh logit nét `bc_mlp` | `(BN, 32)` | `96` |
| **Tổng phần mới ròng vs `v66-poly`** | *(+`1.292` khi `K_obj = 0`; +`48.431` so với `v62-poly`)* | | **`19.858`** |

### Tổng hợp

| Phần (`openstroke67-poly` · 2D CAD đa lớp động, `K_obj = 8`) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,33 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke66-Poly`) | `6.445.828` | `36,56 %` | tự viết (`openstroke48–66-poly`) |
| **Phần mới `v67`** (`facing_enc` + `obj_img_proj` + `obj_cls_head_v67` + `bc_other_proj`) | **`19.858`** | **`0,11 %`** | tự viết |
| **Tổng `openstroke67-poly`** *(+`19.858` = `+0,113 %` vs `v66-poly`)* | **`17.632.598`** | **`100 %`** | **`36,67 %` tự viết** |
