# OpenStroke68-Poly: Mạng B-Rep Đa Giác Khép Kín End-to-End (Bảo Toàn Nét Dùng Chung, 0 HGB, Đa Lớp Động)

Sổ cái: F364 (kết quả toàn cục `E189-poly` và 2 lỗi loss đã chẩn đoán), F365 (pháp y nét dùng chung `43,7 %`, trần recall proposer `94,93 % / 93,62 %`, thiết kế & triển khai `OpenStroke68-Poly`). Giả thuyết: H206 (`E190-poly`).
Code: `openstroke/poly_brep.py` (`propose_closed_polygons`, `build_poly_brep_graph`, `match_proposals_to_gt`, `decode_v68_objects`, `apply_hvac_suffixes_v68`, `eval_poly_v68_counts`), `openstroke/models/openstroke68_poly.py` (`SymRoI5x5`, `PolyGraphLayer`, `PolyBRepHeadV68`, `poly_brep_loss_v68`, `object_centric_loss_v68`, `OpenStroke68Poly`), `openstroke/models/openstroke66_obj.py` (`ImageBranchV66.extract_feature_maps`), `openstroke/data.py` (`attach_poly68`, `window_poly68`, `poly68_batch`), `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/infer.py`, `openstroke/score_all.py`, `openstroke/results.py`, `app/hvac_app.py`, `app/hvac_viewer.html`. Test: `tests/test_os68_poly.py`. Model: `model=openstroke68-poly`.

Ký hiệu: `GT5` (5 trang GT Val), `VW8` (8 trang Viewer Val), `Val13` (`GT5 + VW8`), `GT20-Train` (20 trang GT Train), `Train188` (`GT20-Train + VW168-Train`), `POLY50 / POLY75` (F2 đối tượng **đa giác khép kín** khớp `IoU ≥ 0,50 / 0,75` theo lớp động, thuần model `0` HGB), `mx` (F2 cụm nét phân hoạch H142 không phân lớp), `cls` (F2 cụm nét đa lớp Stage-1).

## 1. Bằng chứng

Kiểm toán trực quan trên ảnh thực tế bản vẽ lạ (`UAT_clean_B2_1-200_v1.pdf`) và pháp y định lượng trên `Val13` (`3.276` đối tượng GT, điểm live `E189-poly best`, xem F364–F365):

| Đo | Số | Nguồn |
|---|---|---|
| Lỗi hình học cốt lõi của raw `E189-poly` (`openstroke67-poly`) trên `UAT_clean_B2_1-200_v1.pdf` | Nét bích ngang nằm giữa `Duct` dọc và `Tee` bên dưới chỉ thuộc được **1** cụm (`oinst`), khiến `Duct` giữ nét bích còn `Tee` bị **hở cạnh trên** — đầu ra raw không khép kín đa giác dùng trực tiếp được | F365 |
| Tỉ lệ nét tiền cảnh nằm chung trên `≥ 2` đa giác GT liền kề (`Val13`) | **`43,7 %`** (`2.854 / 6.526` nét FG có bậc `deg = 2..5`), chạm trực tiếp tới **`88,8 %`** toàn bộ đối tượng GT (`2.908 / 3.276`) | F365 |
| Trần Recall của bộ sinh ứng viên đa giác khép kín `propose_closed_polygons` trên nét LIVE `E189` (`Val13`, `prop_thr = 0,25`, `0` HGB) | **`R@50 = 94,93 %`** (`3.110 / 3.276`), **`R@75 = 93,62 %`** (`3.067 / 3.276`) — `100 %` trên `Elbow`, `Tee`, `Eccentric Reducer`, `99,5 %` trên `Concentric Reducer` (cao hơn cả hậu kỳ `Micro-Suite v3.1`: `0,9268 / 0,9187`) | F365 |
| Lỗi hiệu chuẩn prior `other` ở `E189` (`l_pr_cls = 0,5·l_pfg + 0,5·l_pbg`) | `212 / 2.990` cụm TP `Val13` bị đẩy `p_other ≥ 0,50` (`raw argmax` tụt `-6,3 pp` xuống `0,808`; nâng `other_thr = 0,80` mới hồi về `0,8714`) | F364 |
| Lỗi cân bằng cứng `freq^-1,0` trên lớp hiếm (`Elbow vuông 0,66 %`, `Tee 0,52 %`) | Precision tụt (`Elbow vuông 0,371`, `Tee 0,570`) do kéo cụm `Duct`/mảnh sang lớp hiếm | F364 |

**Kết luận gốc rễ:** Mô hình phân hoạch nét rời nhau (`oinst`, 1 nét → tối đa 1 đối tượng) có **rào cản toán học không thể vượt qua** trên bản vẽ CAD 2D vì `43,7 %` nét tiền cảnh là bích/vách dùng chung của `≥ 2` đối tượng kề nhau (ảnh hưởng `88,8 %` đối tượng). Muốn chính model PyTorch trả thẳng ra **đa giác khép kín sẵn dùng** (chỉ cần hậu tố nhẹ như `vuông tròn` / `Elbow 45-90°` / `Miệng gió`, **0 HGB**), tầng Stage 2 phải suy luận trực tiếp trên **đồ thị B-Rep đa giác khép kín có liên kết đa sở hữu nét viền (`bdry_p ↔ bdry_s`)**.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Thiết kế kiến trúc `OpenStroke68-Poly` giữ nguyên 100 % thân Stage 1 mạnh của `OpenStroke67-Poly` (bảo toàn parity Step-0 `max|dz_s1| = 0,0`) và gắn thêm Stage 2 **`PolyBRepHeadV68`** thuần PyTorch (`+1,07 M` tham số = `+6,07 %`, thay thế hoàn toàn `41 MB` bộ hậu kỳ HGB `.joblib`):

| Bài học | Cơ chế v68 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Phân hoạch nét rời `oinst` làm hở miệng `88,8 %` đối tượng có bích chung (`43,7 %` nét FG có `deg ≥ 2`) | **1. Bộ sinh đa giác khép kín B-Rep thuần hình học (`openstroke/poly_brep.py`, `0` HGB, `0` tên lớp cứng):** kết hợp nhánh A (chu trình không phẳng chia vách chung + tách khớp chữ T + nối bích mỏng + gộp đường chéo miter, giữ nguyên giao cắt 3D) và nhánh B (đóng hành lang 2 thành hở / cung đồng tâm cho bản vẽ Mỹ không bích). Xây đồ thị đa sở hữu `bdry_p ↔ bdry_s` (1 nét bích nối đồng thời vào **CẢ HAI** đa giác kề), `int_p ↔ int_s` (nét lòng ống), cạnh kề `E_adj (12D)` và cạnh chồng lấn `E_ov (8D đối xứng + 6D phản đối xứng)`. | Mọi đối tượng kề nhau đều **khép kín 100 %**, cùng chứa đúng nét bích chung trong `strokes` và `shared_strokes`; trần ứng viên giữ `R@50 ≥ 94,5 %`, `R@75 ≥ 93,0 %`. | Đa giác mất bích chung trên ca kề nhau hoặc tốc độ đề xuất chậm `> 1,5 s/trang`. |
| Mất ngữ cảnh ảnh, hình học và quan hệ chồng lấn giữa các mặt CAD nếu chỉ phân loại bằng HGB bảng mẫu | **2. Stage 2 `PolyBRepHeadV68` (`+1.070.889` tham số khi `K_obj = 8`):** hợp nhất 4 luồng cho mỗi đa giác ứng viên: (a) nét viền đa sở hữu (`h_stroke` mean/max + 5 thống kê `prob` + `oprob`), (b) nét lòng ống, (c) **`SymRoI5x5`** lấy mẫu `/2 hi_map (32ch)` + `/4 fpn_map (128ch)` trên lưới `5×5` MRR theo 8 quỹ đạo **bất biến nghiêm ngặt `D_4`** (kể cả hoán đổi `u ↔ v` trên hình vuông), (d) `28D` hình học bất biến `D_4` → **4 tầng `PolyGraphLayer` (`d=128, H=4`)** có bias cạnh `E_adj` + `E_ov` 2 chiều + ngữ cảnh toàn trang → 3 đầu đồng thời: `cls_head (M, K_obj)` động từ dataset, `iou_head (M,)` hồi quy IoU liên tục, và **`ov_head (E_ov, 3)` phản đối xứng tuyệt đối `[KEEP_BOTH, A_WINS, B_WINS]`** (cả 2 ống giao cắt 3D cùng sống, mặt lồng/trùng loại bỏ tất định). | Thuần model `Val13` (`0` HGB, live Stage-1 + Stage-2): **`POLY50 ≥ 0,925`**, **`POLY75 ≥ 0,910`** (tiệm cận/vượt `Micro-Suite v3.1 0,9268 / 0,9187` bằng 1 file `.pt` duy nhất). | `Val13 POLY50 < 0,880` hoặc `POLY75 < 0,850`, hoặc `ov_head` xóa nhầm ống giao cắt 3D hàng loạt. |
| Stage 2 dễ lệ thuộc đường tắt xác suất `prob` của Stage 1 trên tập Train (exposure bias) | **3. Exposure-Bias Guard & Modality Dropout (chỉ khi train):** `55 %` đa giác âm được bơm giả `p ∈ [0,45..0,99]` + `oprob` tiền cảnh giả; `30 %` đa giác dương bị giảm xác suất mô phỏng OOD; dropout `25 %` nhánh nét và `20 %` nhánh ảnh RoI; nối gradient nhẹ `0,25×` về thân Stage 1. Đồng thời tách sạch `poly68` khỏi Eval (`w0.pop("poly68", None)`) → Val chấm 100 % trên đề xuất LIVE không rò GT. | Thuần model tổng quát sạch trên bản vẽ lạ (`UAT_clean`, `OOD-8`, `US-HVAC-10`), không tạo đa giác rác khi Stage 1 rò nét. | Chênh lệch Train→Val `> 6 pp` hoặc nổ đa giác FP trên nền kiến trúc OOD. |
| 2 lỗi hiệu chuẩn loss của `E189` (`other` prior 50/50 & `freq^-1,0` đẩy FP lớp hiếm) | **4. Hiệu chuẩn loss `object_centric_loss_v68` & `poly_brep_loss_v68`:** đổi cân bằng Stage-1 thành `0,80·l_pfg + 0,20·l_pbg`, thay cân bằng lớp cứng bằng căn bậc hai `_sqrt_balanced_focal_ce` (`freq^-0,5`, chặn `[0,5..4,0]`, `w_other = 1,0`), và trọng số `2,0×` cho nhãn `KEEP_BOTH` trên `ov_head`. | Điểm hoạt động tự nhiên ngay quanh `fg_thr ≈ 0,45–0,50` (không cần kéo `other_thr` lên `0,80`); Precision `Elbow vuông ≥ 0,65`, `Tee ≥ 0,72`. | `Elbow vuông` / `Tee` vẫn `P < 0,45` hoặc `Val13` Stroke F2 tụt `> 0,5 pp` so với `E189`. |

*Ghi chú tái sử dụng dữ liệu:* Tập `e13_v12_obj7_verified` (`openstroke_hvac_v12_obj7_verified_data.zip`) đã tải lên Google Drive từ `E189` chứa đủ `201/201` file `gt/*.json` (`80.764` đa giác khép kín hợp lệ) và `manifest.json["obj_class_names"]` (`8` lớp). **Không cần dựng hay tải lại dataset ZIP mới** — trainer tự dựng bộ đệm song song `<stem>.poly68.npz` (nguyên tử, tự vá lỗi) vào thư mục `cache` khi bắt đầu chạy.

## 3. Chi tiết

- **Khối mượn:** `ResNet18` (ImageNet, BSD-3-Clause, `torchvision`) — không đổi (`11.166.912` tham số).
- **Khối tự viết kế thừa (`OpenStroke67-Poly`):** thân PTv3 U-Net + `ImageBranchV66` (`CorridorContextV66`, thêm 2 dòng lưu `last_fpn_info` và hàm `extract_feature_maps` cho trang nhiều cửa sổ) + `StyleGlobalPolyV66` + `Layer1BeliefRefiner` + `UnifiedObjectRefinerV67` (`facing_links`, `obj_cls_head_v67`, `drop_cad_packing`, `dedup_coincident`) — tổng `6.465.686` tham số tự viết kế thừa (`17.632.598` khi `pretrain=False`; `17.640.005` khi nạp ấm từ `E189` có `pretrain=True`).
- **Khối tự viết mới ở `OpenStroke68-Poly` (`PolyBRepHeadV68`, `+1.070.889` tham số = `+6,07 %` khi `K_obj = 8`):**
  1. `bdry_proj` + `int_proj` (`10.336` tham số): gom đa sở hữu đặc trưng nét viền (`[mean, max] 128D → 64D`) kèm 5 thống kê xác suất + `oprob (8D)` và nét lòng ống (`64D → 32D` + 2 thống kê).
  2. `SymRoI5x5` (`19.552` tham số): chiếu `/2 hi_map (32→16)` và `/4 fpn_map (128→16)` lên lưới `5×5` MRR xoay theo tọa độ mét tâm cửa sổ (lệch `0,0000 px` với `xy0`), gộp theo đúng **8 quỹ đạo đối xứng nhóm nhị diện `D_4`** (`256D → 64D`).
  3. `geo_enc` (`1.448` tham số) + `node_enc` (`45.630` tham số): mã hóa `28D` hình học đa giác bất biến `D_4` (tỉ lệ kích thước, độ đầy MRR/lồi, độ côn/lệch tâm Reducer, góc vuông/lõm/vát 45°, mật độ cung, tỉ lệ mặt hở) và hợp nhất 4 luồng về `d = 128`.
  4. `adj_enc` + `ov_enc` + `self_edge_emb` (`36.788` tham số): mã hóa `E_adj (12D)` (kề chia bích chung / tiếp xúc đỉnh) và `E_ov (14D)` hai chiều `(a→b)` / `(b→a)` đảo dấu `6D` phản đối xứng.
  5. `4 × PolyGraphLayer` + `final_norm` (`862.480` tham số): Transformer đồ thị không đồng bộ CPU (`segment_softmax` theo đỉnh đích trên cạnh tự nối + `E_adj` + `E_ov` 2 chiều) + cổng ngữ cảnh toàn trang theo từng mẫu trong batch + Pre-LN FFN (`128 → 256 → 128`).
  6. `cls_head` + `iou_head` (`25.865` tham số): phân loại động `K_obj` lớp (`0 = other` + `1..K-1` từ `manifest.json`) và dự đoán IoU liên tục `[0, 1]`.
  7. `ov_sym_mlp` + `ov_dir_mlp` (`68.790` tham số): dự đoán 3 lớp `[KEEP_BOTH, A_WINS, B_WINS]` với `z_kb = f_sym(a, b) == f_sym(b, a)` và `z_a(a, b) == z_b(b, a)` **chính xác tới `1e-5` theo cấu trúc toán học**.
- **Độ tương thích, lịch LR & tách hậu kỳ:**
  - `load_weights(..., new_heads=True)` nạp ấm trực tiếp từ `E189` (`openstroke67-poly`); kiểm chứng trên checkpoint thật `E189 best_deploy.pt`: **Stage-1 parity tuyệt đối `max|dz_s1| < 1e-5`**.
  - Tỉ lệ LR tách tầng trong `trainer.param_groups`: `poly_head_v68.*` = `2,0×`, thân Stage 1 = `0,4×`, `ResNet18` pretrained = `0,1×`.
  - Chọn `best.pt` theo đúng chất lượng đa giác khép kín LIVE: `fitness = 0,15·F1 + 0,10·F2 + 0,35·POLY50 + 0,40·POLY75`.
  - Đầu ra inference chuẩn `Results.objects` + `Results.to_dict()` / `from_dict()` trả thẳng danh sách đa giác khép kín kèm `strokes` & `shared_strokes`; hỗ trợ hậu tố tùy chọn siêu nhẹ `apply_hvac_suffixes_v68` (`vuông tròn`, `Elbow 45/90°`, `Miệng gió`, `0` HGB) và hiển thị trực tiếp trên Dark Theme Web Viewer (`app/hvac_viewer.html` với 3 góc soi `1 · Object khép kín`, `2 · Viền + Nét chung`, `3 · Xác suất nét`, thanh trượt `fg_thr` & công tắc `+ Hậu tố & Miệng gió` tức thì `< 15 ms`).
- **Tổng tham số đo trực tiếp (`K_obj = 8`):**
  - `build("openstroke68-poly", 47, obj_classes=8, img_pretrained=False)`: **`18.703.487`** (`+1.070.889` = `+6,07 %` vs `v67-poly 17.632.598`).
  - Nạp ấm từ `E189` (`pretrain=True`, mang thêm `7.407` tham số đầu MAE cũ): **`18.710.894`** (deploy fp16 `~37,5 MB`, xóa hoàn toàn `41 MB` bộ HGB `.joblib`).
- **Kiểm thử CPU đã đạt 100 %:** `tests/test_os68_poly.py` (`8/8` pass: registry/preset, chia sẻ nét bích chung `Duct + Tee` khép kín cả 2 đa giác & khớp `POLY50/75 = 1,000`, bất biến `D_4` đủ 8 chiều kể cả hình vuông `u↔v`, phản đối xứng tuyệt đối `ov_head` `< 1e-5`, parity Step-0 trên **checkpoint thật `E189 best_deploy.pt`**, augmentation + `collate` lệch RoI `0,0 px`, 3 bước train CPU gradient hữu hạn trên cả Stage 1 & Stage 2, inference end-to-end `OpenStroke.predict` + `Results.to_dict/from_dict` + Dark Viewer `_pack_v68_objects`) + toàn bộ hồi quy `test_os67_obj`, `test_os66_obj`, `test_deploy_api` (**`29/29` pass**, xác nhận không kéo `hvac_faces`/`sklearn` khi deploy model nét thuần).
- **Chi phí dự kiến (chưa đo GPU thật):** trên RTX PRO 6000 Blackwell (`95 GB`, `batch=4`, `window=65536`, `119 steps/epoch`), dự kiến dựng cache `.poly68.npz` một lần đầu `~90–140 s`, train `~4,2–4,8 phút/epoch` (`~1,1–1,3 giờ` cho `15` epoch + `scores=true` đủ `201/201` trang kèm `v68_objs`), VRAM đỉnh `~80–88 GB`.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Chạy chính `E190-poly`:** `model=openstroke68-poly`, nạp ấm `weights=.../OpenStroke67_HVAC/e189_os67_poly_hvac_v12/fold0/best.pt`, `epochs=15`, `scores=true`, `data=.../e13_v12_obj7_verified` (`201` trang: `188` Train / `13` Val `GT5 + VW8`, 7 lớp đối tượng cơ sở).
- **Chọn `best.pt`:** tự động theo `fitness = 0,15·F1 + 0,10·F2 + 0,35·POLY50 + 0,40·POLY75` (`select_by=object`), chấm LIVE trên `propose_closed_polygons` (`0` GT leakage).
- **Giao thức đánh giá sau train:** chấm đủ raw stroke (`Val13 TTA ×8`), và **đối tượng đa giác khép kín thuần model (`POLY50 / POLY75`, `0` HGB)** trên toàn bộ **`Train188` (`GT20-Train + VW168-Train`) + `Val13` + `OOD-8` (`UAT_clean`, `0875`, `VNG-2`, `9062`, `MB TH4`, `VME`) + `US-HVAC-10`**.

| Thước đo | `E189` (`v67-poly` raw `cls` cụm nét) | `E188 + Micro-Suite v3.1` (HGB hậu kỳ) | **Kỳ vọng `E190-poly` (`v68-poly` thuần model, 0 HGB)** |
|---|---|---|---|
| Raw Stroke F2 `Val13` (`TTA ×8`) | `0,945` (`P 0,943 / R 0,946`) | `0,950` | **`≥ 0,946`** |
| **Đa giác khép kín `Val13 POLY50`** (7 lớp cơ sở, `0` HGB) | *(chưa ra đa giác khép kín)* | `0,9268` *(HGB 6 lớp)* | **`≥ 0,925`** (`GT5 ≥ 0,930`, `VW8 ≥ 0,915`) |
| **Đa giác khép kín `Val13 POLY75`** (7 lớp cơ sở, `0` HGB) | *(chưa ra đa giác khép kín)* | `0,9187` *(HGB 6 lớp)* | **`≥ 0,910`** (`GT5 ≥ 0,918`, `VW8 ≥ 0,900`) |
| **Đa giác khép kín `Train188 POLY50 / POLY75`** (`scores=true`) | `0,898` *(cụm nét)* | `0,953 / 0,942` *(GT20)* | **`GT20 ≥ 0,940 / ≥ 0,928`, `VW168 ≥ 0,915 / ≥ 0,900`** |
| Precision lớp hiếm `Val13` (`Elbow vuông` / `Tee`, `fg_thr = 0,45`) | `0,371 / 0,570` | `—` | **`Elbow vuông ≥ 0,65`, `Tee ≥ 0,72`** |
| Ca thực tế `UAT_clean_B2_1-200_v1.pdf` (Duct + Tee chung bích) | `Tee` hở cạnh trên | Khép kín (nhờ HGB) | **Khép kín 100 % cả `Duct` lẫn `Tee` ngay từ raw model, bảo toàn `shared_strokes`** |
| `OOD-8` & `US-HVAC-10` (`0` HGB) | Vỡ cụm bích chung | Phủ `29–64 %` Mỹ, đóng nhầm cầu thang `P12` | **`0875 EAG = 0 obj`, `P14 = 0 obj`, `0` đóng nhầm hành lang `P12`, đối tượng khép kín trực tiếp** |

- **Tiêu chí đạt:**
  1. Thuần model (`0` HGB) trên `Val13` đạt **`POLY50 ≥ 0,915`** và **`POLY75 ≥ 0,900`**, với Stroke F2 `≥ 0,942`.
  2. Trên `UAT_clean_B2_1-200_v1.pdf` và `OOD-8`, các đối tượng kề nhau dùng chung bích đều khép kín, đúng lớp, không còn hiện tượng hở miệng ở `Tee`/`Duct`/`Reducer` như `E189`.
  3. Độ chính xác `Elbow vuông` / `Tee` cải thiện rõ (`P ≥ 0,60 / ≥ 0,68`) tại ngưỡng tự nhiên `fg_thr ≈ 0,45`.
- **Tiêu chí bác bỏ:** `Val13 POLY50 < 0,880` hoặc `POLY75 < 0,850`, hoặc Stage 2 overfit làm nổ đa giác FP trên `UAT_clean` / `OOD-8`, hoặc tụt Stroke F2 `< 0,935`.

## 5. Lệnh

**Không cần tải lại dataset ZIP mới** — dùng trực tiếp `/content/hvac_v12/e13_v12_obj7_verified` (giải nén từ `openstroke_hvac_v12_obj7_verified_data.zip` đã có sẵn trên Drive):

```bash
!pip install --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_hvac_v12_obj7_verified_data.zip -d /content/hvac_v12
```

```bash
!openstroke train \
    data=/content/hvac_v12/e13_v12_obj7_verified \
    model=openstroke68-poly \
    weights=/content/drive/MyDrive/Train/OpenStroke67_HVAC/e189_os67_poly_hvac_v12/fold0/best.pt \
    epochs=15 \
    scores=true \
    cache=/content/hvac_v12/cache \
    project=/content/drive/MyDrive/Train/OpenStroke68_HVAC \
    name=e190_os68_poly_hvac_v12
```

**Dấu hiệu chạy đúng cần thấy ngay đầu log:**
- `start ... weights of openstroke67-poly ... -> trains openstroke68-poly (new: poly_v68)`
- `objects [v67] dynamic multi-class head: K_obj=8 ['other', 'Duct', 'Elbow', 'Elbow vuông', 'Concentric Reducer', 'Eccentric Reducer', 'Chân rẽ', 'Tee']`
- `poly68  201 pages to build ...` (tự sinh bộ đệm `.poly68.npz` song song trong `/content/hvac_v12/cache` lần đầu)
- `model   openstroke68-poly 18.71M params`, bảng loss có thêm cột `poly68_loss`, mỗi epoch in live **`poly50 GT ... Viewer ... | poly75 GT ... Viewer ...`** cùng dòng `fitness ... (0.15*F1 + 0.10*F2 + 0.35*poly50 + 0.40*poly75)`.
- Cuối run, `scores=true` tự chấm đủ `201/201` trang (kèm `<stem>__v68_objs` đa giác khép kín) vào `<fold0>/all_scores.npz`.

## 6. Kết quả thật

### Run `E190` (`e190_os68_poly_hvac_v122`, `openstroke68-poly`, `v0.68.2`, 15 ep RTX PRO 6000 Blackwell `~48 phút`, khởi tạo từ `E189 best`, `best = last = ep 15`)

- **Hội tụ & kích thước triển khai:** `fitness` tăng đơn điệu trọn 15 epoch (`0,8083 → 0,9074`, `poly68_loss 1,4486 → 0,1301`), **`best = ep 15`**. Trọng số deploy fp16 **`best_deploy.pt` chỉ `38,0 MB`** (nhỏ hơn riêng file HGB cũ `41 MB`), **0 HGB**, trả thẳng đa giác khép kín 7 lớp. `scores=true` tự chấm đủ `201/201` trang kèm `v68_objs` (`all_scores.npz`, `1.262,9 MB`, `TTA ×1`).
- **Kết quả Đa giác Khép Kín Thuần Model (`0` HGB, `fg_thr = 0,45`, chấm đủ `Train188` + `Val13` + `All201`):**

| Bộ đánh giá (`0` HGB, thuần `E190 best`) | Số GT | **`POLY50` (`IoU ≥ 0,50`, 7 lớp)** | **`POLY75` (`IoU ≥ 0,75`, 7 lớp)** | `NoCls50` (độ chính xác lớp trên mặt khớp) |
|---|---:|---|---|---|
| **Train 188 trang** (`TTA ×1`) | `77.488` | **`0,9186`** (`P 0,867 / R 0,932`, `72.247/83.305`) | **`0,9131`** (`P 0,862 / R 0,927`) | `0,9398` (**`97,7 %`** đúng lớp) |
| — Train GT-20 / Viewer-168 (`TTA ×1`) | `3.709 / 73.779` | `0,8986 / 0,9196` | `0,8855 / 0,9145` | `0,9235 / 0,9406` |
| **Val 13 trang** (`TTA ×1`, `all_scores.npz`) | `3.276` | **`0,8950`** (`P 0,871 / R 0,901`, `2.952/3.388`) | **`0,8874`** (`P 0,864 / R 0,893`) | `0,9250` (**`96,8 %`** đúng lớp) |
| — Val GT-5 / Viewer-8 (`TTA ×1`) | `1.380 / 1.896` | **`0,9232`** (`P 0,867 / R 0,938`) / `0,8741` | **`0,9160`** / `0,8662` | `0,9495` (`97,2 %`) / `0,9068` |
| **Val 13 trang** (**`TTA ×8`**, `result.json`) | `3.276` | **`0,8915`** (`GT5 0,9230 / VW8 0,8682`) | **`0,8858`** (`GT5 0,9173 / VW8 0,8624`) | Raw Stroke F2 **`0,9476 @0,25`** (`0,9441 @0,50`) |
| **Toàn tập All 201 trang** (`TTA ×1`) | `80.764` | **`0,9176`** (`75.199/86.693`) | **`0,9121`** (`74.744/86.693`) | `0,9392` (`99,7 %` obj có `shared_strokes`) |

- **Chi tiết 7 lớp cơ sở (`POLY50`, thuần model `0` HGB, `TTA ×1`, `all_scores.npz`):**

| Lớp cơ sở (7 lớp) | Train 188 (`F2`, `P / R`, `match/pred/gt`) | Val 13 (`F2`, `P / R`, `match/pred/gt`) | Val GT-5 (`TTA ×8`) |
|---|---|---|---|
| `Elbow` | `0,9577` (`0,894 / 0,975`, `10.433/11.671/10.700`) | **`0,9578`** (`0,910 / 0,971`, `395/434/407`) | `0,9459` (`VW8 0,9716`) |
| `Chân rẽ` | `0,9368` (`0,885 / 0,951`, `14.364/16.238/15.107`) | **`0,9376`** (`0,938 / 0,938`, `736/785/785`) | **`0,9574`** |
| `Duct` | `0,9140` (`0,898 / 0,918`, `34.011/37.867/37.046`) | `0,8753` (`0,894 / 0,871`, `1.328/1.486/1.525`) | **`0,9271`** |
| `Concentric Reducer` | `0,9051` (`0,792 / 0,939`, `10.691/13.507/11.389`) | `0,8675` (`0,719 / 0,915`, `343/477/375`) | `0,8495` |
| `Eccentric Reducer` | `0,8239` (`0,731 / 0,851`, `1.986/2.717/2.334`) | **`0,8668`** (`0,781 / 0,891`, `82/105/92`) | **`0,8938`** |
| `Tee` | `0,7830` (`0,676 / 0,815`, `327/484/401`) | **`0,8302`** (**`P 0,898`** / `R 0,815`, `44/49/54`) | **`0,8553`** (`P 0,813`) |
| `Elbow vuông` | `0,7592` (`0,530 / 0,851`, `435/821/511`) | `0,5882` (`P 0,462 / R 0,632`, `24/52/38`) | `0,6842` (`P 0,684`) |

- **Theo trang Val 13 (`TTA ×1`):** **`12 / 13` trang đạt `0,878 – 0,983`** (`10 / 13` trang `> 0,901`; `doc000200` nhảy vọt từ `0,567` của `E189` lên **`0,9123`**; `vw_62b1 p2 = 0,9829`, `p3 = 0,9611`, `doc000180 = 0,9596`). Duy nhất 1 trang kéo mạnh Val13 xuống là `vw_f4afa52daee9_p0004` (`0,6919`, `291/351/438`): pháp y cho thấy `74` `Duct` nét đứt mờ không vào bộ đề xuất (do `use_f261=False` & `prob < 0,25`) và `36` `Chân rẽ` bị Stage 2 lọc dưới `fg_thr = 0,45`.
- **Kiểm định trực tiếp trên 7 bản vẽ OOD (`best_deploy.pt`, CPU `TTA ×1`, `0` HGB):**
  - **`UAT_clean_B2_1-200_v1.pdf`** (`2,6 s`): **`132` đa giác khép kín** (`131/132` giữ nét chung; **`11/11 Tee` đều khép kín giữ nguyên nét bích chung**, `78 Duct, 29 Elbow, 11 Tee, 9 ConcRed, 3 EccRed, 1 Chân rẽ, 1 Elbow vuông`) — chữa triệt để lỗi hở `Tee` trên ảnh thực tế của user!
  - **`US-HVAC-10` (bản vẽ Mỹ không bích):** **`P06 Revit` (`8,3 s`): `252` đa giác khép kín** (trong đó `118` từ nhánh ống hở — **gấp `2,1×`** so với `120` của `E188 + Micro-Suite HGB`!); **`P12 AutoCAD` (`5,0 s`): `340` đa giác khép kín** (`72` ống hở, `167 Duct, 41 ConcRed, 35 Chân rẽ, 30 Elbow, 30 Elbow vuông, 19 Tee, 18 EccRed` — vượt `294` của `E188 + Micro-Suite`).
  - **`0875-MVAC` (`25,6 s`):** `930` đa giác kín (`927` có nét chung), còn `32` hộp nhỏ trên layer `EAG` lọt ở ngưỡng đề xuất `prop_thr = 0,25`.
  - **`PDF da ghep` (`101,7 s`):** `674` đa giác kín (`33` ống hở); **`MB TH4` (`44,1 s`):** `129` đa giác kín (`14` ống hở).
  - **`US P14` (trang âm ống nước lạnh, `4,1 s`):** `0` mặt kín chuẩn nhưng còn **`12/12` FP đều đến từ nhánh `is_open=True`** (vì trong cache train chỉ `~2 %` mẫu là `is_open` và hầu hết là dương, chưa có mẫu âm `is_open`).
- **Đối chứng trực tiếp `E190` vs bản sản phẩm cũ `E180 + Micro-Suite v3.1` (cùng 7 lớp cơ sở, Val-13 `TTA ×1`, + 11 trang OOD):**
  - **Val-13 (Base 7 lớp):** **`E180 + Micro-Suite@0,50` = `0,9451`** (`P 0,912 / R 0,954`, `POLY75 0,9388`, worst `vw_f4af 0,9209`) > **`E190 + Micro-Suite@0,35` = `0,9316`** (`@0,50: 0,9282`, worst `vw_f4af 0,7656`) > **`E190 RAW v68` = `0,8950`** (`P 0,871 / R 0,901`, worst `vw_f4af 0,6919`). **Kết luận trung thực:** `E190` **chưa đạt chuẩn thay thế `E180 + Micro-Suite v3.1`** cả ở chế độ raw (`-5,01 pp`) lẫn khi lắp hậu kỳ cũ (`-1,69 pp` tại `@0,50`).
  - **Pháp y chính xác 2 nút thắt gốc rễ (đo trực tiếp trên `Val-13` & `OOD`):**
    1. **Nhánh bắt nét Stage 1 tụt so với `E180` trên bản vẽ chuẩn (`-1,69 pp` dù cùng dùng `Micro-Suite v3.1`):** trên `vw_f4af`, recall nét ống tụt **`97,38 % (E180) → 87,65 % (E189) → 89,57 % (E190)`** (rớt `171` nét ống thật mảnh `width=0,24` màu đen trên `SPE_M-SAD_Duct System` do chuỗi `E188→E189` bỏ `cad_packing` + `heavy_pen 0,35` + lỗi `other` prior 50/50 của `E189`); trên OOD chuẩn cũng hụt nét so với `E180` (`0875: 943→919`, `VME: 72→62`, `9062: 390→376`, `UAT: 219→210`), dù thắng áp đảo trên `HVAC_legend` p6 (`8→252`) & p10 (`0→44`).
    2. **Stage 2 `PolyBRepHeadV68` thua `Micro-Suite v3.1` `-3,66 pp` ngay trên cùng nét `E190` (`89,50 %` vs `93,16 %`):** (a) **`282 / 436` FP (`64,7 %`) là mặt nền rác (`IoU < 0,10`)** + `51` mặt lồng/trùng (`11,7 %`) do thiếu bộ đặc trưng mực nền trong lòng mặt & tỉ lệ kích thước trang (`63f` của `M3`) và lệch phân phối train↔infer (`build_page_poly68_cache` dựng từ GT sạch `thr=0,50`, `0` mẫu âm `is_open=True`); (b) **`99` ca nhầm lớp (`30,6 %` FN, `Tee 0,830` vs `M2 0,967`, `Elbow vuông 0,588` vs `M2 0,714`, `Eccentric 0,867` vs `M2 0,941`)** do đồ thị `PolyGraphLayer` chạy trước NMS bị ô nhiễm bởi mặt rác/trùng (thiếu pha tinh chỉnh sau NMS như `M5`) và `_taper_and_symmetry` bỏ qua đa giác `> 4` đỉnh; (c) **`141` GT (`43,5 %` FN) không được đề xuất** (`MB TH4` tụt `166→129` obj) do không chạy `promote_dash_chains` trước khi đề xuất mặt.
- **Đánh giá so với tiêu chí mục 4 (`H206`):** **Chưa đạt chuẩn sản phẩm** (`Val13 0,8950 < E180+M2 0,9451`; `H206` mục tiêu `0,915` chưa qua). Giữ nguyên **`E180 + Micro-Suite v3.1 @0,50`** ở bảng tốt nhất hiện tại (`LEDGER §0`), và dùng toàn bộ pháp y trên làm cơ sở trực tiếp cho `v69`.

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (`ResNet18` pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết kế thừa từ `OpenStroke67-Poly`. Cam: mới ở `v68`. Nét đứt: tín hiệu phụ / không truyền gradient (`detach`).

```mermaid
flowchart TB
  IN[/"Đầu vào vector (khử trùng lặp không mất mát)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5<br/>drop_cad_packing: triệt log_nseg & close_path"/]
  RN["ResNet18 (ImageNet, BSD-3-Clause)<br/>/4 /8 /16 /32 + FPN (128ch)"]
  CAD["ImageBranchV66 (CAD Stem v2 + Hi-Res /2 32ch)<br/>+ CorridorContextV66 (4..72 pt)"]
  S1["Stage 1 kế thừa (OpenStroke67-Poly)<br/>PTv3 U-Net + GAT + StyleGlobalPolyV66 + BeliefRefiner<br/>+ UnifiedObjectRefinerV67 (Facing Links + oprob K_obj)"]
  PROP["Bộ đề xuất đa giác khép kín B-Rep (0 tham số, 0 HGB)<br/>Chu trình chia bích chung + đóng hành lang hở<br/>→ đa sở hữu bdry_p↔bdry_s, int, E_adj (12D), E_ov (14D)"]
  ENC["Mã hóa đa phương thức nút đa giác (76.966)<br/>bdry_proj + int_proj + SymRoI5x5 (D4 8 quỹ đạo)<br/>+ geo_enc (28D D4) → node_enc (d=128)"]
  GNN["PolyGraphLayer ×4 + final_norm (899.268)<br/>Edge-biased Multi-Head Attention (E_adj + E_ov 2 chiều)<br/>+ Cổng ngữ cảnh toàn trang + Pre-LN FFN"]
  HEADS["3 Đầu dự đoán đồng thời (94.655)<br/>cls_head (M × K_obj động) + iou_head (M)<br/>+ ov_head phản đối xứng [KEEP_BOTH, A_WINS, B_WINS]"]
  OUT[/"Đầu ra trực tiếp: đối tượng đa giác khép kín (0 HGB)<br/>vertices, class, score, iou, strokes, shared_strokes<br/>(tùy chọn + apply_hvac_suffixes_v68: vuông tròn / góc / MG)"/]

  IN --> RN & CAD & S1
  RN --> CAD --> S1
  S1 -. "prob + edges + oprob" .-> PROP
  S1 -. "h_stroke (0.25x grad)" .-> ENC
  CAD -. "hi_map /2 (32ch)" .-> ENC
  RN -. "fpn_map /4 (128ch)" .-> ENC
  PROP --> ENC --> GNN --> HEADS --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,S1 own
  class PROP,ENC,GNN,HEADS newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke67-Poly`: `+1.070.889` tham số (`+6,07 %`, với `K_obj = 8`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `propose_closed_polygons` + `build_poly_brep_graph` | Đề xuất đa giác khép kín (nhánh A chia bích chung + nhánh B hành lang hở) + `28D` hình học `D_4` + lưới `5×5` MRR + đa sở hữu `bdry`/`int` + `E_adj (12D)` + `E_ov (14D)` | `(M, 28)`, `(M, 25, 2)`, đồ thị | `0` |
| `poly_head_v68.bdry_proj` + `int_proj` | `Linear(128, 64)` gộp `[mean, max]` nét viền đa sở hữu + `Linear(64, 32)` gộp nét lòng ống | `(M, 64)`, `(M, 32)` | `10.336` |
| `poly_head_v68.sym_roi` (`SymRoI5x5`) | Chiếu `/2 hi_map (32→16)` & `/4 fpn_map (128→16)` tại 25 điểm MRR → gộp 8 quỹ đạo `D_4` (`256D`) → `LN → Linear(256, 64) → GELU` | `(M, 64)` | `19.552` |
| `poly_head_v68.geo_enc` + `node_enc` | `LN(28) → Linear(28, 48) → GELU` + hợp nhất 4 luồng `(223D)` → `LN → Linear(223, 128) → GELU → Linear(128, 128)` | `(M, 128)` | `47.078` |
| `poly_head_v68.adj_enc` + `ov_enc` + `self_edge_emb` | Mã hóa cạnh kề `12D → 128D`, cạnh chồng lấn `14D → 128D` (2 chiều đảo dấu `6D`), và vector tự nối `128D` | `(E_all, 128)` | `36.788` |
| `poly_head_v68.layers` (`4 × PolyGraphLayer`) + `final_norm` | 4 tầng Graph Transformer `d=128, H=4` có bias cạnh + segment-softmax + cổng ngữ cảnh toàn trang + Pre-LN FFN `128→256→128` | `(M, 128)` | `862.480` |
| `poly_head_v68.cls_head` + `iou_head` | `Linear(128, 128) → GELU → Linear(128, K_obj)` *(động theo dataset)* + `Linear(128, 64) → GELU → Linear(64, 1) → σ` | `(M, K_obj)`, `(M,)` | `25.865` |
| `poly_head_v68.ov_sym_mlp` + `ov_dir_mlp` | Đầu phân giải chồng lấn phản đối xứng tuyệt đối `f_sym(a,b)` → `KEEP_BOTH` và `f_dir(a,b)` / `f_dir(b,a)` → `[A_WINS, B_WINS]` | `(E_ov, 3)` | `68.790` |
| **Tổng phần mới ròng vs `v67-poly`** | *(+`6,07 %` trên nền `17,63 M`; thay thế hoàn toàn `41 MB` hậu kỳ HGB)* | | **`1.070.889`** |

### Tổng hợp

| Phần (`openstroke68-poly` · 2D CAD B-Rep đa giác khép kín, `K_obj = 8`) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `59,71 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke48–67-Poly`) | `6.465.686` | `34,57 %` | tự viết (`openstroke48–67-poly`) |
| **Phần mới `v68`** (`PolyBRepHeadV68`: `SymRoI5x5` + `4×PolyGraphLayer` + `cls/iou/ov_head`) | **`1.070.889`** | **`5,72 %`** | tự viết |
| **Tổng `openstroke68-poly`** *(nạp ấm từ `E189` `pretrain=True`: `18.710.894`)* | **`18.703.487`** | **`100 %`** | **`40,29 %` tự viết** |
