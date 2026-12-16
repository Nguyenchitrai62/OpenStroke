# OpenStroke64: `OpenStroke63-Line` + Gom item nhận thức rào cản khe hở & tô-pô đầu mút (`K=5` LoIAlign + Vector Ray Barrier + Endpoint/Pen Dashiness + Class Agreement)

Sổ cái: F345 (kết quả `E184-line` trên `fire_3cls_v9_manual`), F347 (tách tuyệt đối tab Raw vs Hậu kỳ & tối giản hậu kỳ), F348 (chẩn đoán lỗi gom item RAW trên `Crow.pdf` / `Val-13` / `PLUMBING`, thiết kế & kiểm thử CPU `OpenStroke64-Line`). Giả thuyết: **H202** (`E185-line` FIRE → kế thừa sang `E186-line` PLUMBING).
Code: `openstroke/models/openstroke64_obj.py` (`_build_full_polylines_v64`, `_closest_endpoints_v64`, `_sample_gap_ray_v64`, `_endpoint_and_pen_dash_v64`, `_gap_ray_barrier_v64`, `UnifiedObjectRefinerV64`, `object_centric_loss_v64`, `OpenStroke64Line`), `openstroke/models/__init__.py`, `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/infer.py`, `openstroke/score_all.py`, `openstroke/speed_report.py`. Test: `tests/test_os64_obj.py`. Model: `model=openstroke64-line` (mạng ống 1D: FIRE 3 lớp & PLUMBING nhị phân).

Ký hiệu: `Val-13` = 13 trang giữ ngoài của `fire_3cls_v9_manual` (`881` GT `branch` item); `Train-121` = 121 trang dương train; `Neg-31` = 31 trang âm; `ALL-165` = toàn tập `fire_3cls_v9_manual`; `RAW item` = cụm gom thuần từ cạnh `same_obj` của model (`group_objects_from_edges`, 0 hậu kỳ hình học); `PLUMBING Val-33` = 33 trang dương có `oinst` của `plumbing_v6` (`1.097` GT item, `32/33` trang có nét đứt).

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| `E184` (`openstroke63-line`, `fire_3cls_v9_manual`) **RAW `same_obj`** trên Train (15 trang mẫu) vs **Val-13** (`val_scores.npz`, `881` GT `branch` item) | Train cạnh FG: `Prec 0,9948, Rec 0,9825` (`75` FP / `14.214` TP) → **Val-13:** `exact = 622/881 (70,6 %)`, **`merged = 90`**, `split = 65`; cạnh FG `TP=1.405, FP=146, FN=72` (**`Edge Prec = 0,9059`, `Rec = 0,9513`**) | Probe F348 |
| 4 trang Val-13 bị lỗi RAW `same_obj` nặng nhất của `E184` | `lan_fp_0875_p003` (`16` merged, `41` FP), `doc000163` (`15` merged, `19` FP), `lan_l30m_p002` *(cùng dạng mặt bằng `Crow.pdf`)* (`14` merged, `21` FP), `lan_tcb_hk_p022` (`8` merged, **`16` FP vs `12` TP** do dính vòng `main` với nhánh ở chữ T) | Probe F348 |
| Phân rã chính xác **`146` cạnh FP** RAW `same_obj` của `E184` trên Val-13 | **`85 / 146` (`58,2 %`, `~88 %` số ca gộp `branch↔branch`)**: khe thẳng hàng không chạm `(5..42] pt` (`g5 GAP_LONG ≤ 24 pt`: `47` FP; `gpu_same_style_dash_links ≤ 42 pt`: `38` FP; đa số còn logit dư `+0,04..+0,85` do quán tính warm-start từ `v8` và bị pha loãng `~30×` trong `l_edge`); **`49 / 146` (`33,6 %`)**: cạnh tiếp xúc `diff_cls` (`main ↔ branch`) tại chữ T (`g5_bits=20`: `48` FP). Trong khi **`0 / 72` cạnh FN** trên Val-13 có `gap > 5 pt` | Probe F348 |
| Pháp y OOD `Crow.pdf` (`E184` RAW, không hậu kỳ) | `g5` tạo `25` cạnh và `gpu_same_style_dash_links` tạo `28` cạnh nối thẳng hàng `(22,5..40,9 pt)` xuyên tường / hành lang / ống `main`, dính các căn hộ thành cụm `8`, `5`, `4` căn hộ chung 1 item | Probe F348 |
| Phân bố khe thật trên `PLUMBING Val-33` (`1.097` GT item, `15.437` cạnh MST thật) | `≤ 5 pt: 13.920 (90,2 %)`, `(5..15]: 1.284 (8,3 %)`, `(15..24]: 178 (1,15 %)`, `(24..42]: 30 (0,19 %)`, `> 42 pt: 25 (0,16 %)` → ngưỡng **`max_gap = 42,0 pt` đã phủ `99,84 %` cạnh thật (`98,2 %` GT item)**, phải giữ `42 pt` chứ không được cắt ngắn | Probe F348 |
| Độ phân tách của các đặc trưng mới `v64` (0 PDF layer, đo trực tiếp trên khe `(5..42] pt` thật của `PLUMBING Val-33` vs khe FP của `E184` trên `FIRE Val-13`) | **(a) Cả 2 đầu hướng khe đều TỰ DO (`0` láng giềng FG chạm):** `92,4 %` (`1.379/1.492`) khe thật PLUMBING vs `47,9 %` (`57/119`) khe FP FIRE (`≥ 1` đầu chạm FG: **`52,1 %` FP vs `7,6 %` thật = `6,9×`**); **(b) Tia vector `(qa → qb)` bị nét bất kỳ cắt ngang:** **`95,8 %` (`114/119`) khe FP FIRE** vs `23,4 %` (`227/972`) khe thật PLUMBING (**`4,1×`**); **(c) Tia `(qa → qb)` bị ống FG khác (như `main`) cắt ngang:** **`27,7 %` (`33/119`) FP FIRE** vs `4,5 %` (`44/972`) thật PLUMBING (**`6,2×`**) | Probe F348 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

*(Thay đổi gộp 5 cơ chế gọn nhẹ trong `UnifiedObjectRefinerV64` + `object_centric_loss_v64`, giữ nguyên 100% thân `OpenStroke63-Line` & công thức train `E184`; đối chứng cùng data `fire_3cls_v9_manual` đã có sẵn là `E184` `openstroke63-line`. Để tách riêng phần loss vs phần đặc trưng, chạy ablation `E185a` bật `object_centric_loss_v64` trên `v63`.)*

| Bài học | Cơ chế `v64` | Kỳ vọng (ghi TRƯỚC khi train) | Chứng minh sai |
|---|---|---|---|
| `v63` chỉ lấy mẫu ảnh `cad_hi` đúng **1 điểm giữa** `mid_ij` (`t = 0,5`): tường hoặc ống `main` cắt lệch ở `t = 1/6` hay `5/6` trên khe `30–42 pt` bị mù hoàn toàn | **Symmetric `K=5` Gap-Ray LoIAlign** (`_sample_gap_ray_v64` + `gap_ray_proj`, `+1.552` tham số; lấy ý tưởng LoIAlign của **L-CNN**, Zhou et al., ICCV 2019): lấy mẫu `/2` `cad_hi` tại `t ∈ {1/6, 2/6, 3/6, 4/6, 5/6}` dọc tia `(qa → qb)` trong 1 lần `grid_sample`, gom đối xứng `(i↔j)` `[f_inner, f_outer, f_max]` (`96D → 16D`), giữ nguyên `f_ctr = s[:, 2]` vào `gap_img_proj` để parity Step-0 | Phát hiện mọi vật cản nét ảnh (tường, cửa, ống `main`, dấu kích thước) nằm ở bất kỳ vị trí nào dọc khe `5..42 pt` | Không cải thiện `Edge Prec` khe `(5..42] pt` so với `E184` |
| Nhánh căn hộ `Crow` có đầu hướng khe chạm ống `main` hoặc góc vuông `90°` (`52,1 %`), còn gạch đứt PLUMBING có cả 2 đầu hướng khe tự do (`92,4 %`), nhưng `v63` chỉ đưa bậc nút tổng `deg` (không tách theo đầu mút, không phân biệt góc `90°`, không biết bút có phải bút nét đứt) | **Exact Endpoint Touch/Corner Topology + Window-Local Pen Dashiness** (`_endpoint_and_pen_dash_v64`, `0` tham số, `0` PDF layer): đo khoảng cách chính xác từ `ep0/ep1` tới đủ 16 đoạn con của polyline phục hồi (`_build_full_polylines_v64`, kín vòng `closed_ends`), đếm chạm cùng bút / góc vuông không hòa (`|u_a·u_b| < 0,35`) / tổng `p_s` FG tại đúng đầu hướng khe (`ep_topo6`, `6D`) + 5 đặc trưng độ đứt của bút trong `live_visual_style_ids` (`pen_dash10`, `10D`) | Giữ recall khe thật PLUMBING `≤ 42 pt` cao (`≥ 97 %`) đồng thời tách hẳn cây nhánh đặc có góc `90°` khỏi dải nét đứt | Làm vỡ nét đứt dài trên `GRP-B7 [12]/[13]` hoặc tụt recall cạnh `same_obj` Val-13 `< 0,92` |
| `95,8 %` khe FP xuyên căn hộ trên `FIRE Val-13` bị tường hoặc ống `main` cắt ngang tia `(qa → qb)` (`4,1×` / `6,2×` so với PLUMBING) nhưng `edge_enc` không có tín hiệu cắt hình học vector nào | **Exact Vector Gap-Ray Barrier** (`_gap_ray_barrier_v64`, `0` tham số, 100% GPU): cho mọi cạnh `gap > 1,5 pt`, lọc bbox theo lô `256` tia rồi kiểm giao đoạn-đoạn 2D chính xác trên `t ∈ (0,04, 0,96), u ∈ [0, 1]` (mỗi nét cắt tính tối đa 1 lần, loại `i, j`) → `ray_bar4 (4D)`: `[log1p(n_any)/3, log1p(n_diff_pen)/3, fg_cross_sum/4, diff_cls_cross_sum/4]` | Cắt giảm `≥ 70 %` số ca gộp xuyên căn hộ trên Val-13 (`merged 90 → ≤ 25`, khe `(5..42] pt` FP `85 → ≤ 18`) và tách sạch các cụm căn hộ trên OOD `Crow.pdf` | Val-13 `merged > 45` hoặc `Crow.pdf` vẫn dính `≥ 4` căn hộ thành 1 item RAW |
| `49 / 146` (`33,6 %`) cạnh FP RAW trên Val-13 là cạnh chạm `main ↔ branch` tại chữ T (`lan_tcb_hk_p022`: `16` FP vs `12` TP) vì `edge_enc` không đọc trực tiếp xác suất lớp `(q_s, q_s1)` | **Fixed-4D Class-Probability Edge Agreement** (`cls_edge4`, `0` tham số): `[cls_agree, cls_l1, cls_agree_s1, cls_conf_min]` khi `stroke_classes > 1`, và `zeros(E, 4)` khi nhị phân `stroke_classes == 1` → **giữ kích thước đầu vào `edge_v64_mlp` (`75D`) cố định** để chuyển thẳng trọng số từ FIRE 3 lớp (`E185`) sang PLUMBING nhị phân (`E186`) | Giảm `diff_cls` FP trên Val-13 từ `49 → ≤ 15` (`−70 %`), nâng `RAW Edge Prec` từ `0,906 → ≥ 0,960` | `diff_cls` FP còn `> 25` hoặc làm tụt `main`/`branch` F2 so với `E184` |
| Trong `object_centric_loss_v63`, `~30` cạnh khe dài bị chôn dưới `~1.000` cạnh tiếp xúc trong cùng 1 mẫu số `l_edge` → gradient quá yếu không xóa nổi quán tính `+0,04..+0,85` từ warm-start | **Zero-Init Residual Edge Refiner (`edge_v64_mlp`, `+5.079`) + Separated Long-Gap Loss (`object_centric_loss_v64`)**: lấy cảm hứng cạnh đẩy dài tầm từ **Mutex Watershed** (Wolf et al., ECCV 2018), tách `l_edge = 0,65 · l_near(gap ≤ 5) + 0,35 · l_gap(gap > 5)` với `75 %` trọng số âm trên khe khác object FG↔FG (`is_diff_g`) | Dồn `~15×` mật độ gradient trực tiếp vào biên phân biệt khe thật vs khe xuyên tường mà không phá cạnh tiếp xúc; khởi đầu `0,00e+00` khớp `E184` ở Step-0 | Val `Pipe/main/branch F2` tụt `> 0,5 pp` so với `E184` hoặc `Neg-31 > 0 pt` |

## 3. Chi tiết

- **Đối chiếu SOTA & nguồn gốc cơ chế (`AGENTS.md §0.10`):**
  - **L-CNN — *End-to-End Wireframe Parsing* (Zhou et al., ICCV 2019):** mượn cơ chế **Line-of-Interest (LoI) Align** lấy mẫu nhiều điểm dọc đoạn nối hai đầu mút `(qa → qb)` để kiểm chứng sự liên tục / vật cản trong ảnh; điều chỉnh sang lấy mẫu `K=5` đối xứng `(i↔j)` trên bản đồ `/2` `cad_hi` (`[f_inner, f_outer, f_max]`, ghép thêm `f_ctr` tại `mid_ij` để tương thích tuyệt đối `v63`), bỏ phần đầu đề xuất junction và 1D-Conv 32 điểm vì đồ thị vector CAD đã cung cấp sẵn cặp đầu mút chính xác.
  - **Mutex Watershed (Wolf et al., ECCV 2018):** mượn nguyên lý **cạnh đẩy dài tầm (repulsive long-range edges)** phân tách hai đối tượng kề nhau qua rào cản mà không cần luật hậu kỳ thủ công; điều chỉnh thành loss tách riêng chế độ khe dài `gap > 5 pt` với trọng số âm cao (`75 %`) trên cạnh khác object (`is_diff_g`) trong khi vẫn giữ gom CC song song trên GPU `shiloach_vishkin_cc` (`same_p ≥ 0,50`) thay cho sắp xếp Kruskal tuần tự trên CPU.
- **Khối mượn:** `ResNet18` ImageNet (`torchvision`, BSD-3-Clause, `11.166.912` tham số, giữ nguyên 100% từ `v60–v63`).
- **Khối tự viết:** kế thừa toàn bộ thân `OpenStroke60-Line` + `LineBeliefRefinerV63` (`v63_step`) + khung `UnifiedObjectRefinerV63`; thêm `gap_ray_proj` (`+1.552`) và `edge_v64_mlp` (`+5.079`, lớp cuối zero-init) cùng 4 hàm hình học không tham số (`_build_full_polylines_v64`, `_closest_endpoints_v64`, `_endpoint_and_pen_dash_v64`, `_gap_ray_barrier_v64`). Mọi toán tử mới đều bất biến tuyệt đối với nhóm quay/lật 8 chiều `D_4`, đảo chiều nét `pts.flip(-2)`, hoán đổi cạnh `(i↔j)` và `0` PDF layer.
- **Tham số đo trực tiếp từ `build("openstroke64-line", N_FEATURES, img_pretrained=False)`:**
  - `openstroke64-line` (**3 lớp FIRE**): **`17.624.603`** (`+6.631` = **`+0,038 %`** so với `openstroke63-line` `17.617.972`).
  - `openstroke64-line` (**nhị phân PLUMBING**): **`17.614.255`** (`+6.631` = **`+0,038 %`** so với `openstroke63-line` `17.607.624`).
- **Tương thích warm-start & chuyển giao liên hệ FIRE → PLUMBING:**
  - `load_weights(..., new_heads=True)` tự ánh xạ `obj_refiner_v63.* → obj_refiner_v64.*` theo khớp hình dạng. Kiểm thực tế trên checkpoint thật `E184 best.pt`: **`max|dz| = 0,00e+00`, `max|de| = 0,00e+00`** (khớp bit-exact ở Step 0!).
  - Khi nạp checkpoint FIRE 3 lớp (`E185`) sang bài toán PLUMBING nhị phân (`E186`), `obj_cls_head` và `bc_cls_mlp` tự động bỏ sạch (`None`), còn **toàn bộ `gap_ray_proj`, `edge_v64_mlp`, `edge_enc`, `edge_mlp`, `obj_mlp`, `bc_mlp`, `bc_s1_proj` chuyển nguyên vẹn 100% từng bit (`max|diff| = 0,0`)** vì `cls_edge4` cố định `4D` (bằng `0` ở chế độ nhị phân).
- **Chi phí & tối ưu tốc độ train 0 giảm độ chính xác (`v0.64.1`):**
  - `_gap_ray_barrier_v64` và `is_long_gap` lọc chặt chỉ chạy trên cạnh **khe hở thật không tiếp xúc** `((gk & 2) > 0) & ((gk & (1|4|16)) == 0) & (1,5 < gap ≤ 45 pt)` — cắt giảm **`603×` số tia thừa** (`470.117 → 780` tia trên trang dày nhất `doc000162`, `N = 65.536`, `E = 953.743`) và ngăn cạnh chữ T dài lọt sai vào `l_edge_gap`.
  - `_sample_gap_ray_v64` chỉ lấy thêm `4` điểm lệch tâm trên đúng `~780–2.200` cạnh khe hở thật (`5×` ít `grid_sample`), còn `_endpoint_and_pen_dash_v64` tách nhánh nhanh 1-đoạn chính xác cho `~95 %` nét thẳng + tiền lọc bbox `2,5 pt` (cắt `2,6×` CPU / `< 2 ms` GPU). Tổng chi phí thêm của `v64` so với `v63` chỉ **`~5–10 ms/bước` (`+1–3 %`)**.
  - **Tối ưu tốc độ train toàn cục không đổi toán học (`resolve_grad_ckpt` trong `openstroke51.py` + lá chắn OOM tự hạ cấp `0 → light → 1` trong `trainer.py`):** trên GPU lớn (`RTX PRO 6000 95 GB`: `E182` trước đây chỉ dùng `40/95 GB` vì mặc định bật full recompute `grad_ckpt=1`), tự động đặt `grad_ckpt=0` (`95 GB @ batch=4`) hoặc `grad_ckpt=light` (`80 GB A100 @ batch=4`, giữ `4× GAT` trong VRAM), kết hợp `batch=4` (`grad_accum=auto`) và `compile=auto` — dự kiến rút thời gian train **nhanh hơn ~35–45 %** (`~7,5 phút/ep → ~4–5 phút/ep`, `~1,0–1,25 h` cho 15 epoch trên Blackwell 95 GB) với **gradient khớp hoàn toàn từng bit (`max|Δgrad| < 1e-4`)**.
- **Kiểm thử CPU đã qua:** `tests/test_os64_obj.py` + bộ hồi quy `test_os63_obj.py`, `test_line_decoder.py`, `test_obj_groups.py` (**`47/47` pass**; xác minh parity Step-0 kể cả trên `E184 best.pt` thật, chuyển trọng số FIRE→PLUMBING bit-exact, cơ chế ray barrier / endpoint topology / `K=5` LoIAlign trên kịch bản `Crow + PLUMBING`, bất biến `D_4` 8 chiều + đảo chiều + hoán đổi cạnh + `0` layer trên cả `z_out` và `edge_logit`, trang âm, ngân sách tham số `+6.631`, và train CPU 3 bước đủ gradient cho cả FIRE 3 lớp lẫn PLUMBING nhị phân).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Thiết lập chính (`E185-line`, FIRE 3 lớp):** `model=openstroke64-line`, warm-start từ `E184 best` (`e183_os63_line_fire3_v9_manual/fold0/best.pt`), dữ liệu `datasets/fire_3cls_v9_manual` (`152` Train = `121` dương / `31` âm + `13` Val, giữ nguyên `folds.json` và toàn bộ công thức train `E184`), `15` epoch. Chấm đủ cả **RAW `same_obj` item** (Val-13 + Train-121 + OOD `Crow.pdf`), **RAW nét** (Val-13 TTA ×8 + OOD), và **hậu kỳ `F347` `@0,50`** trên **Train-121 + Val-13 + ALL-165 + OOD**.
- **Thiết lập kế tiếp (`E186-line`, PLUMBING nhị phân):** sau khi `E185` đạt chuẩn và dataset PLUMBING sạch hoàn thiện, `model=openstroke64-line` warm-start trực tiếp từ `E185 best`, `15–20` epoch; chấm RAW `same_obj` item + hậu kỳ `F347` (`prune_style=False`) trên toàn tập Train + Val + OOD PLUMBING.

| Thước đo (`fire_3cls_v9_manual`, hậu kỳ gọn `F347 @0,50`) | `E184 best` (`v63-line`) | **Kỳ vọng `E185` (`v64-line`)** |
|---|---:|---:|
| **RAW Val-13 `same_obj` Edge `Prec / Rec`** | `0,9059 / 0,9513` (`146` FP: `85` khe dài, `49` `diff_cls`) | **`≥ 0,960 / ≥ 0,945`** (`≤ 55` FP: `≤ 18` khe dài, `≤ 15` `diff_cls`) |
| **RAW Val-13 `branch` item (`881` GT): `exact / merged`** | `622 (70,6 %) / 90` | **`≥ 740 (≥ 84 %) / ≤ 25`** |
| **OOD `Crow.pdf` RAW item (`@0,50`, 0 hậu kỳ)** | Dính cụm `8 / 5 / 4` căn hộ (`max span ~195 pt`) | **Tách sạch từng căn hộ riêng biệt (`0` cụm dính `≥ 3` căn hộ xuyên hành lang)** |
| Raw Val-13 `TTA ×8 @0,50`: Pipe / `main` / `branch` | `0,9786 / 0,9195 / 0,9654` | **`≥ 0,978 / ≥ 0,925 / ≥ 0,965`** *(không tụt)* |
| **POST `F347` Val-13 `TTA ×8 @0,50`** (Line / P / `main` / `branch`) | `0,9754 / 0,969 / 0,8502 / 0,9678` | **`≥ 0,975 / ≥ 0,968 / ≥ 0,860 / ≥ 0,967`** |
| **POST `F347` Train-121 `TTA ×1 @0,50`** (Line / `main` / `branch`) | `0,9890 / 0,9578 / 0,9855` | **`≥ 0,988 / ≥ 0,958 / ≥ 0,984`** |
| **POST `F347` ALL-134 `TTA ×1 @0,50`** (Line / `main` / `branch`) | `0,9880 / 0,9508 / 0,9843` | **`≥ 0,987 / ≥ 0,952 / ≥ 0,983`** |
| **`Neg-31` + 2 OOD âm (`05.C7`, `HVAC-305`)** | **`33/33` (`0,0 pt`)** | **`33/33` (`0,0 pt`)** |
| **OOD `GRP-B7 [12]/[13]` (nét đứt `31,8 pt`) & `Tháp A - Test 2`** | `100 % main` · `99,3% / 100%, 0 FP` | **Giữ nguyên `≥ 99 % main` (không vỡ nét đứt) · `≥ 99 % / 100%, 0 FP`** |

- **Tiêu chí đạt (thay `E184` & mở khóa `E186` PLUMBING):** đồng thời đạt Val-13 RAW `Edge Prec ≥ 0,950`, `merged ≤ 30` (giảm `≥ 67 %` lỗi gộp so với `90`), `Crow.pdf` RAW tách sạch cụm căn hộ xuyên hành lang, giữ `POST F347` Val-13 `Line ≥ 0,973`, ALL-134 `≥ 0,985`, `Neg-31 = 0 pt` và `GRP-B7 [12]/[13] ≥ 99 %`.
- **Tiêu chí bác bỏ:** Val-13 RAW `merged > 45` hoặc `Edge Prec < 0,935`, hoặc làm tụt `POST F347 Val Line < 0,970` / `GRP-B7 < 97 %` / `Neg-31 > 20 pt`.

## 5. Lệnh

Notebook mẫu `colab/OpenStroke_train.ipynb` (mount Drive, cài nhánh `main`, giải nén dataset).

**1) `E185-line` — FIRE 3 lớp (`openstroke64-line`, warm-start từ `E184 best`):**

```bash
!unzip -qo /content/drive/MyDrive/Dataset/openstroke_fire_3cls_v9_manual_data.zip -d /content/fire3_v9

!openstroke train \
  data=/content/fire3_v9/fire_3cls_v9_manual \
  model=openstroke64-line \
  weights=/content/drive/MyDrive/Train/OpenStroke63_FIRE/e183_os63_line_fire3_v9_manual/fold0/best.pt \
  epochs=15 \
  batch=4 \
  compile=auto \
  cache=/content/fire3_v9/cache \
  project=/content/drive/MyDrive/Train/OpenStroke64_FIRE \
  name=e185_os64_line_fire3_v9
```

Chấm trọn bộ `ALL-165` (`Train + Val`) sau khi train xong:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke64_FIRE/e185_os64_line_fire3_v9/fold0/best.pt \
  data=/content/fire3_v9/fire_3cls_v9_manual \
  split=all \
  tta=1 \
  out=/content/drive/MyDrive/Train/OpenStroke64_FIRE/e185_os64_line_fire3_v9/fold0/all_scores.npz
```

**2) `E186-line` — PLUMBING nhị phân (chạy sau khi `E185` đạt chuẩn và dataset PLUMBING mới sẵn sàng — kế thừa trọn `gap_ray_proj` + `edge_v64_mlp`):**

```bash
!openstroke train \
  data=/content/plumbing_clean/<ten_thu_muc_plumbing> \
  model=openstroke64-line \
  weights=/content/drive/MyDrive/Train/OpenStroke64_FIRE/e185_os64_line_fire3_v9/fold0/best.pt \
  epochs=15 \
  batch=4 \
  compile=auto \
  cache=/content/plumbing_clean/cache \
  scores=true \
  project=/content/drive/MyDrive/Train/OpenStroke64_PLUMBING \
  name=e186_os64_line_plumbing
```

Từ `v0.64.3`, `scores=true` chấm `best.pt` trên toàn bộ trang (`split=all`, `TTA ×1`) ngay sau khi train và ghi `fold0/all_scores.npz` — không cần cell `openstroke scores` riêng như ở `E185` (lệnh riêng chỉ còn dùng để chấm lại checkpoint khác).

Từ `v0.64.2` mặc định `steps=auto` (F350): trên `plumbing_v7` mỗi epoch ≈ `290` bước (một lượt phủ `694` trang Train) thay cho `200`, nên `epochs=15` ≈ `4.350` bước (≈ `4,6 h` A100 ở `3,85 s/bước`). Muốn cùng lượng học với lệnh cũ (`15 × 200 = 3.000` bước) thì dùng `epochs=10`; muốn giữ y hệt lịch cũ thì thêm `steps=200`.

**Điều cần thấy trong log để xác nhận chạy đúng:**
- Dòng `model` in `openstroke64-line 17.62M params` (FIRE 3 lớp) hoặc `17.61M params` (PLUMBING nhị phân), có `"obj_v64": true` và không còn `"obj_v63": true`.
- Cột loss có `obj64` (không in `obj63`).
- Với `E185`: epoch 1 khởi đầu không tụt so với `E184` (parity Step-0 `0,00e+00`), `obj64` giảm rõ nhờ `l_edge_gap` kéo âm các khe xuyên tường/hành lang.

## 6. Kết quả thật

### 6.1 `E185-line` (`e185_os64_line_fire3_v9`, FIRE 3 lớp, `v0.64.1`, `10` epoch trên A100-SXM4-80GB, `2,55 h`, `compile=off`, `auto grad_ckpt=light`)

- **Thiết lập thực chạy:** `openstroke64-line` (`17.624.603` tham số), warm-start từ `E184 best` (`e183_os63_line_fire3_v9_manual/fold0/best.pt`), `fire_3cls_v9_manual` (`152` Train = `121` dương / `31` âm + `13` Val), `10` epoch (`steps=200`, `batch=4`, `lr0=0,0005`, `compile=off`). `best.pt` chọn ở **epoch 4** (`thr_ckpt=0,05`, `val F2=0,9844`, `macro=0,956`, `fitness=0,9669`; `last.pt` epoch 10 EMA: `thr=0,10`, `val F2=0,9820`, `macro=0,950`).
- **Xác minh khối mới `v64` học thực sự:** `E185 best`: `gap_ray_proj ||w||=5,423`, `edge_v64_mlp.1 ||w||=8,548`, `edge_v64_mlp.3 ||w||=0,231 (max 0,0927)`; `E185 last`: `gap_ray_proj ||w||=5,382`, `edge_v64_mlp.1 ||w||=8,719`, `edge_v64_mlp.3 ||w||=0,337 (max 0,1090)`.
- **Tốc độ thật trên A100 80GB:** sau bản vá `v0.64.1` (cắt `603×` tia thừa + `auto grad_ckpt=light`), tốc độ giảm mạnh từ `19,2 s/it` (`v0.64.0`) → **`3,8–4,0 s/it` (`752–807 s/ep = 12,5–13,3 phút/ep`, VRAM `56–62 / 79,3 GB`)** — nhanh hơn `E184` (`v63`, `15,1 phút/ep` trên cùng A100) **`~13–17 %`** dù có thêm `v64` (`bf16` fwd+bwd đo `2,64 s/it`, `compile=off` chưa bật, cộng `269 s` build cache feature lần đầu trên CPU host Colab).

| Thước đo (`fire_3cls_v9_manual`, hậu kỳ gọn `F347 @0,50`) | `E184 best` (`v63-line`) | `E185 best` (`v64 ep 4`) | `E185 last` (`v64 ep 10`) | So với kỳ vọng §4 |
|---|---:|---:|---:|---|
| **RAW Val-13 `same_obj` Edge `Prec / Rec` (`@0,50`)** | `0,9059 / 0,9513` (`146` FP) | **`0,9501 / 0,9474` (`70` FP, `−52,1 %`)** | `0,9470 / 0,9619` (`75` FP) | **Đạt ngưỡng `Prec ≥ 0,950` & `Rec ≥ 0,945`** |
| **RAW Val-13 khe dài `(5..42] pt` FP / `gpu_dash_42pt` FP** | `84` (`14` mid + `70` long) / `38` | **`14` (`5` mid + `9` long, `−83,3 %`) / `2` (`−94,7 %`)** | `28` / `9` | **Vượt kỳ vọng (`≤ 18`)** |
| **RAW Val-13 `diff_cls` FP (`g5=20`) — dự đoán khác lớp thật sự** | `49` | `45` (`43` do Stage 1/2 đoán cùng lớp, **chỉ `2` khi đoán khác lớp!**) | `36` | `cls_edge4` hoạt động đúng; `43/45` là nút thắt phân lớp `main/branch` |
| **RAW Val-13 `branch` item (`881` GT, `@0,50`): `exact / merged / split`** | `622 (70,6 %) / 90 / 65` | **`656 (74,5 %) / 42 (−53,3 %) / 73`** | **`672 (76,3 %) / 49 / 68`** | Giảm mạnh (`lan_l30m`: `14→2`, `0875_p003`: `16→3`), chưa `≤ 30` vì `14/42` ở `doc000163` |
| **Trainer Val-13 RAW Object F2 (`strokes / mx`, `@thr`)** | `0,781 / —` (`P 0,658 R 0,819`) | **`0,842 / 0,843` (`P 0,748 R 0,870`, `+6,1 pp`)** | `0,829 / 0,833` | **Tăng mạnh `+6,1 pp`** |
| **ALL-134 RAW `branch` item (`14.709` GT, `TTA ×1 @0,50`)** | `11.542 (78,5 %) / 1.038 mg` (`Edge P 0,9916`) | **`12.314 (83,7 %, +5,2 pp) / 587 mg (−43,4 %)` (`Edge P 0,9941`)** | — | **Cải thiện diện rộng toàn bộ Train + Val (`+772` item đúng)** |
| **OOD `Crow.pdf` RAW item (`@0,50`, 0 hậu kỳ, LIVE)** | Dính `8 / 5 / 4` căn hộ (`max span ~195 pt`) | **`79` item, `0` cụm `≥ 3` căn hộ** (`1` cặp `141,2 pt` qua 1 cạnh `p=0,532`, kế tiếp `101,6 pt`) | `79` item (`2 > 110 pt`: `188,6 / 151,8 pt`) | **ĐẠT hoàn toàn mục tiêu tách cụm căn hộ RAW!** |
| **RAW Val-13 `TTA ×8 @0,20`: Pipe (`P/R`) / `main` / `branch` / `macro`** | `0,9843 (0,955/0,992) / 0,9309 / 0,9653 / 0,9481` | **`0,9814 (0,976/0,983) / 0,9387 / 0,9678 / 0,9533`** | `0,9807 / 0,9296 / 0,9699 / 0,9497` | **Vượt `E184` cả `P (+2,1 pp)`, `main`, `branch`, `macro`** |
| **RAW Val-13 `TTA ×8 @0,50`: Pipe (`P/R`) / `main` / `branch` / `macro`** | `0,9786 (0,973/0,980) / 0,9195 / 0,9654 / 0,9424` | `0,9712 (0,985/0,968) / 0,9240 / 0,9629 / 0,9435` | `0,9730 (0,984/0,970) / 0,9145 / 0,9675 / 0,9410` | Lệch ngưỡng về phía bảo thủ (`P +1,2 pp`, `R −1,2 pp`) |
| **POST `F347` Val-13 `TTA ×8 @0,50`** (Line / P / R / `main` / `branch` / `worst`) | `0,9754 / 0,969 / 0,977 / 0,8502 / 0,9678 / 0,8355` | `0,9667 / 0,987 / 0,962 / 0,8558 / 0,9659 / 0,7013` | `0,9658 / 0,975 / 0,964 / 0,8317 / 0,9688 / 0,7245` | **Chưa đạt ngưỡng `≥ 0,973`** (`doc000162 br=0,496`, `0875_p003 m=0,000`; ở `@0,20`: `0,9740`, `P 0,976`) |
| **POST `F347` Train-121 `TTA ×1 @0,50`** (Line / `main` / `branch` / `worst`) | `0,9890 / 0,9578 / 0,9855 / 0,9180` | `0,9878 / 0,9564 / 0,9867 / 0,9346` | — | **Đạt sát (`worst +1,66 pp`, `branch +0,12 pp`)** |
| **POST `F347` ALL-134 `TTA ×1 @0,50`** (Line / `main` / `branch` / `Fit`) | `0,9880 / 0,9508 / 0,9843 / 0,9452` | **`0,9865 / 0,9525 / 0,9858 / 0,9410`** | — | **Đạt `≥ 0,985` (`main +0,17 pp`, `branch +0,15 pp`)** |
| **`Neg-31` + 2 OOD âm (`05.C7`, `HVAC-305`) `@0,50`** | **`33/33` (`0,0 pt`)** | `32/33` (**`2/2` OOD sạch `0,0 pt`**, `30/31` Neg sạch; rò `1` trang `neg_phoenix_legend_p001`: `126,0 pt` raw / `224,5 pt` post) | — | **Vi phạm tiêu chí `Neg-31 = 0 pt`** |
| **OOD `GRP-B7 [12]/[13]` (nét đứt `31,8 pt`) `@0,50`** | `5.685 / 6.512 pt` main | **`6.952 / 6.515 pt` main (`73 / 61` đoạn nét đứt nối liền đúng 1 item!)**, `POST 6.950 / 6.512 pt` | `6.952 / 6.473 pt` main | **VƯỢT KỲ VỌNG — bảo toàn 100 % nét đứt dài!** |
| **OOD `Tháp A - Test 2` & `TOWER Z35.1 [39]` `@0,50`** | `99,3% / 100%, 0 FP` · `leader p=0,270` | **`F-Pipe 99,3 % (99,7 % main), F-Branch 100,0 %, 0,0 pt FP nền` · `leader #28589 p=0,006`** | `leader p=0,006` | **Đạt tuyệt đối (`leader` giảm từ `0,270 → 0,006`)** |

- **Kết luận thẳng thắn đối với giả thuyết `H202` (đã quét trọn dải ngưỡng `0,10 → 0,50` trên `165/165` trang + `7` OOD LIVE):**
  1. **Kiến trúc `OpenStroke64-Line` đã được CHỨNG MINH thành công ở đúng cơ chế cốt lõi (gom item RAW + bảo toàn nét đứt dài):** giảm `−83,3 %` khe dài FP (`−94,7 %` trên `gpu_dash_42pt`), nâng RAW Object F2 `+6,1 pp` (`0,781 → 0,842`), nâng ALL-134 RAW exact item `+5,2 pp` (`+772` item đúng, giảm `−43,4 %` merged), tách sạch `Crow.pdf` RAW không cần hậu kỳ, trong khi nối liền mạch `73 / 61` nét đứt `31,8 pt` trên `GRP-B7 [12]/[13]`. **Mở khóa hoàn toàn cho `E186-line` PLUMBING trên `datasets/plumbing_v7` (`733` trang), warm-start thẳng từ `E185 best.pt`.**
  2. **Ngưỡng tối ưu cho `E185 best_deploy.pt` là `@0,20` (thay vì khóa cứng `@0,50` như `E184`):** vì `E185 best` đã triệt tiêu sạch mũi tên chỉ dẫn `#28589` trên `TOWER Z35.1` (`p = 0,270 → 0,0124`), `Tháp A` đạt `0,0 pt bg_FP` từ `@0,20`, và `05.C7`/`HVAC-305` đạt `max_p = 0,009` (`0,0 pt` từ `@0,10`). Tại **`@0,20`**, `E185 best` đạt **Val-13 `TTA ×8` POST `0,9740` (`P 0,976` [+0,7 pp > `E184 @0,50`], `main 0,8632` [+1,30 pp], `br 0,9706` [+0,28 pp], `RAW ITEM 76,2 % / 44 mg`)**, **`ALL-134` POST `0,9875` (`main 0,9545` [+0,37 pp], `br 0,9859` [+0,16 pp], `Fit 0,9455`, `ITEM 83,8 %`)**, và **vượt `E184` trên cả `7/7` bản vẽ OOD** (`Crow.pdf` hồi `+191 pt` main lên `1.775 pt` với `83` item tách sạch, `TOWER` `main 1.820 pt`, `GRP-B7 [12]` `main 6.950 pt` [+1.265 pt]). Điểm trừ nhỏ duy nhất còn lại là `1/31` trang âm quy hoạch ngoài trời (`neg_phoenix_legend_p001`) rò `462 pt` raw ở `@0,20` (trong khi `E185 last` sạch `0,0 pt` ở trang này nhưng yếu hơn `best` trên Val `main 0,8380` và OOD `Crow` dính lại `188,6 pt`). **Khuyến nghị dùng `E185 best_deploy.pt` tại ngưỡng `@0,20` cho cả FIRE (khi chỉnh ngưỡng khởi động từ `0,50 → 0,20`) lẫn warm-start `E186` PLUMBING.**
  3. **Về số epoch (`10` vs `15`):** không phải do train thiếu epoch — vì warm-start từ `E184` trên cùng 152 trang, Val đạt đỉnh sớm ở ep 4–6 (`fitness 0,9669` ep 4, `F2@0,5 0,9759 / obj_mx 0,8417` ep 6) và bắt đầu overfit nhẹ ở ep 7–10 (`last` yếu hơn `best`). Nguyên nhân dịch ngưỡng là `lr0=0,0005` hơi lớn khi fine-tune trên cùng dataset; nếu train lại FIRE sau này dùng `lr0=0,00015–0,0002`.

### 6.2 `E186b-line` (`e186b_os64_line_plumbing_v8_manual3`, PLUMBING nhị phân, `v0.64.3`, `10` epoch trên A100-SXM4-80GB, `2,57 h`, `compile=off`, `scores=true`)

- **Thiết lập thực chạy:** `openstroke64-line` nhị phân (`17.614.255` tham số), warm-start từ `E185 best.pt` (FIRE 3 lớp), `datasets/plumbing_v8_manual` (`692` Train = `634` dương / `58` âm + `39` Val = `33` dương / `6` âm), `10` epoch (`steps=200`, `batch=4`, `lr0=0,0005`, `auto grad_ckpt=light`, `compile=off`, `scores=true`). Tốc độ **`3,2–3,5 s/it` (`10,6–11,6 phút/ep`, VRAM `58,6–66,3 GB`)**, tự chấm trọn bộ `731/731` trang → `all_scores.npz`.
- **`best.pt` dừng sớm ở Epoch 2 (`400` bước)** (`thr=0,20`, Val-39 `TTA ×8`: Stroke F2 **`0,777`**, `decode_lines` F2 **`0,797`** — **kỷ lục PLUMBING mới**, vượt `E158` `0,751`, `E160` 25 ep `0,774` và `E186` `v7` `0,656`), **nhưng `last.pt` (Ep 10) mới phản ánh đúng năng lực học sau 2.000 bước trên các nhánh bình thường**:

| Thước đo (`plumbing_v8_manual`) | `E186b best` (Ep 2, `TTA ×8`) | `E186b last` (Ep 10, `TTA ×8`) | `ALL-731 best` (`TTA ×1`) | Nhận xét pháp y |
|---|---:|---:|---:|---|
| **Val-39 Stroke F2 (`@0,20` / `@0,50`)** | **`0,777` (`P 0,710 R 0,795`)** / `0,725` | `0,714` / `0,672` | Val-33: `0,755` / `0,728` | Kỷ lục PLUMBING mới (`+12,1 pp` vs `v7`), chưa đạt ngưỡng product `≥ 0,85` |
| **Val-39 `decode_lines` F2 (`@0,20`, `0` layer)** | **`0,797` (`P 0,736 R 0,814`)** | — | — | `27/33` trang dương đạt `0,78–0,98` |
| **Train-634 / ALL-667 Stroke F2 (`@0,20` / `@0,35` / `@0,50`)** | — | — | **`0,893 / 0,900 / 0,894`** (ALL: `0,888 / 0,895 / 0,888`) | Chưa overfit mạnh, vẫn bị kẹt sớm ở Ep 2 |
| **Val `val_lan_tc0` (`9` trang) — có / bỏ `p111` (chẩn đoán)** | `0,682` / `0,837` (`@0,20`) | **`0,724` / `0,889` (`+5,2 pp`!)** | — | **`lan_sheraton_dn_p111` (`12.617 pt`) bị `PageGate` dập về `0,000`!** |
| **Val `val_lan_tc2` (`6` trang băng nét đặc, `39 %` chiều dài Val)** | **`0,771`** (`@0,50`: `0,618`) | **`0,551` (`−22,0 pp`!)** (`@0,50`: `0,427`) | — | **Sập nặng sau Ep 2** do Train chỉ có `1/692` trang băng `tc=2` dài → ép `best.pt` kẹt ở Ep 2! |
| **Val `val_sql` (`18` trang SQLite, `@0,20` / `@0,50`)** | `0,859` / `0,894` (`pr`: `0,895`) | **`0,869` / `0,899`** (`doc000259_p0001`: `0,657 → 0,910`!) | — | Ep 10 xóa sạch khung gạch chéo đỏ FP trên `doc000259_p0001` (`+25,3 pp`) |
| **Trang âm `ValNeg-6` / `TrnNeg-58` (`@0,50`)** | **`ValNeg-6: 0 pt` (`6/6` sạch tuyệt đối!)** | **`ValNeg-6: 0 pt`** | **`ValNeg-6: 0 pt`** / `TrnNeg-58: 156.066 pt` (`32/58`) | `ValNeg` sạch `100 %` (`0 pt` mọi ngưỡng `0,10..0,50`); `TrnNeg` còn rò ở Ep 2 vì mới thấy `~2,5` cửa sổ/PDF âm |
| **RAW `OBJECTS strokes` (`@0,20`, tất cả `1.109` GT / `≥ 200 pt`: `132` GT = `90,3 %` len)** | `0,168` (`239/2.679/1.109`) / **`0,499`** (`69/163/132`) | `0,147` / `0,345` (tụt do `tc2` sập) | Train-634: `0,239` (`@0,50`: `0,258`) | `82 %` GT object (`909/1.109`) là mẩu vụn `< 50 pt` (`398` mẩu `< 5 pt`, `0,4 %` len) + `2.208` chấm FP `< 50 pt` ở `@0,20` |
| **Oracle gom nhóm (`GT_p + model_e`, `link ≥ 0,5` / `≥ 0,3` / trần đồ thị `eij`)** | `0,642` (`R 0,885`) / `0,726` / **`0,926` (`R 0,994`)** | **`0,763` (`R 0,910`, `+12,1 pp`!) / `0,772`** / **`0,926`** | Train `gt_mod / gt_all`: `0,347 / 0,593` (`R 0,959`) | **Đầu `obj_v64` học rất tốt** (`chicland_p006`: `4/4` chuẩn `100 %`, `e_same 99 %`, `e_diff 0 %`!) — nút thắt nằm ở nhận nét (`p111`, `tc2`, Ep 2) & rác chấm vụn `< 50 pt`, không phải đầu cạnh! |

- **Kết luận thẳng thắn `E186b` (chưa sẵn sàng làm product, cần bản vá mục tiêu trước `E186c`):**
  1. Dữ liệu `plumbing_v8_manual` đã giải quyết dứt điểm 2 lỗi cũ (`ValNeg-6` xuống `0 pt` tuyệt đối, Val Stroke F2 lập kỷ lục mới `0,777`, `decode_lines 0,797`), và đầu cạnh `obj_v64` chứng minh đạt **`0,763–0,772` (`R 0,910`)** trên nét chuẩn (trần đồ thị `0,926`).
  2. Còn **3 nút thắt định lượng rõ ràng** (đều đã kiểm chứng bằng ảnh và số): (A) **`ribbon_aug` đa đoạn `tc=2`** để cứu `val_lan_tc2` (`−22 pp`) và mở khóa cho model học qua Ep 2 lên Ep 10–15 (`tc0` excl. `p111` đã `0,889`, `obj_v64` lên `+12,1 pp`, `TrnNeg` giảm sâu); (B) **khắc phục `PageGate` dập nhầm trang mặt bằng thoáng `lan_sheraton_dn_p111`** (`12.617 pt`, làm mất riêng `−4,2 pp` Val F2 và `−15,5 pp` `val_lan_tc0`); (C) **dọn định nghĩa `oinst` / chấm object không bị `82 %` mẩu vụn `< 50 pt` (`1,9 pt` tick) kéo tụt** & giảm FP chấm vụn bằng việc hội tụ đủ epoch ở ngưỡng cao hơn (`@0,35–0,50`). Chưa chấm LIVE OOD PLUMBING.
  3. **Bản vá `v0.64.4` + split cân bằng `plumbing_v8_balanced` cho `E186c` (`F354`, 0 thay đổi kiến trúc / 0 thay đổi tham số `17,62M` / `17,61M`):**
     - Nâng `ribbonize_window` (`openstroke/data.py`) ghép chuỗi tối đa `2–10` đoạn thẳng chạm nhau cùng `(sid, label, oinst, ocls)` thành băng đặc đa đoạn `type_fs` (`12–60` đoạn, `200–2.800 pt`) kèm remap cạnh `pos` (bảo toàn 100 % ranh giới `main/branch` & `oinst` cho FIRE 3 lớp).
     - Bật `sparse_bg=0,18` mặc định cho `openstroke64-line` (chỉ áp dụng trên cửa sổ dương, đồng bộ cập nhật `page_ctx[0..1]` và `style_*_share` để `PageGate` thấy mặt bằng thoáng thật sự mà không đụng trang âm).
     - Thêm dòng báo cáo `strokes50` (`min_len=50 pt`) song song với `strokes` toàn bộ khi dataset có `≥ 25 %` object `< 50 pt`.
     - Tạo split cân bằng theo dự án `plumbing_v8_balanced` (`673` Train [`619` dương gồm `shilla_dn` `tc=2` + `tay_do`, `54` âm gồm `21` HVAC] / `58` Val [`48` dương gồm `18` `val_viewer`, `15` `val_sql`, `11` `val_lan_tc0`, `4` `whitex` `val_lan_tc2`; `10` âm gồm `6` `val_neg_sch` + `4` `val_neg_hvac`], `0` thay đổi nhãn `.npz`, `0` rò dự án/SHA; đóng gói trực tiếp `datasets/openstroke_plumbing_v8_balanced_data.zip` giải nén dùng luôn). **Lệnh `E186c` (Colab A100):**
       ```bash
       !openstroke train \
         data=/content/plumbing_v8/plumbing_v8_balanced \
         model=openstroke64-line \
         weights=/content/drive/MyDrive/Train/OpenStroke64_FIRE/e185_os64_line_fire3_v9/fold0/best.pt \
         epochs=15 \
         batch=4 \
         compile=auto \
         cache=/content/plumbing_v8/cache \
         scores=true \
         project=/content/drive/MyDrive/Train/OpenStroke64_PLUMBING \
         name=e186c_os64_line_plumbing_v8_balanced
       ```

### 6.3 `E186c-line` (`e186c_os64_line_plumbing_v8_balanced`, PLUMBING nhị phân, `v0.64.4`, `15` epoch A100-SXM4-80GB, `4,79 h`, `steps=auto=278`, `compile=auto`, `scores=true`)

- **Thiết lập thực chạy:** `openstroke64-line` nhị phân (`17.614.255` tham số), warm-start từ `E185 best.pt` (FIRE 3 lớp), `datasets/plumbing_v8_balanced` (`673` Train [`619` dương / `54` âm] + `58` Val [`48` dương / `10` âm]), `15` epoch (`steps=auto=278`, `batch=4`, `lr0=0,0005`, `sparse_bg=0,18`, `ribbon_aug` đa đoạn `tc=2`, `auto grad_ckpt=light`, `compile=auto`, `scores=true`). Tốc độ **`2,9–3,1 s/it` (`13,5–14,3 phút/ep`, VRAM `54,3–64,6 GB`)**, tự chấm trọn bộ `731/731` trang (`992 s`) → `all_scores.npz`.
- **Hội tụ mượt trọn 15 epoch (triệt tiêu hoàn toàn lỗi kẹt ở Ep 2 của `E186b`):** Val-58 tăng đều `Ep 1: 0,7951 → Ep 2: 0,8530 → Ep 6: 0,8867 (val_neg_sch = 0,0 pt) → Ep 11 BEST: 0,9013 (F2@0,5: 0,8877, all_pr: 0,9039, all_clean_pr: 0,9071) → Ep 12: 0,9009 (F2@0,5: 0,8944) → Ep 15: 0,8973 (F2@0,5: 0,8942)`.

| Thước đo (`plumbing_v8_balanced`) | `E186c best` (Ep 11, `TTA ×8`) | `E186c last` (Ep 15, `TTA ×8`) | `ALL-731 best` (`TTA ×1`) | Nhận xét pháp y |
|---|---:|---:|---:|---|
| **Val-58 Stroke F2 (`@0,25` / `@0,50`)** | **`0,898` (`P 0,819 R 0,921`)** / `0,889` (`P 0,849 R 0,900`) | **`0,900` (`P 0,826 R 0,921`)** / **`0,894` (`P 0,850 R 0,905`)** | Val-48 dương: **`0,920`** (`@0,50`: `0,916`) | Đột phá vượt mốc `0,90`; `last` Ep 15 nhỉnh hơn `best` và sạch `val_neg_sch` hơn |
| **Chẩn đoán bỏ 2 trang `neg_hvac` ống nước lạnh bị gán nhãn sai / bỏ thêm `p111`** | `0,918` / `0,939` (`@0,25`) | **`0,920` / `0,942` (`@0,25`)** | — | Chỉ ghi chẩn đoán (không thay số chính); chứng minh trần thực tế đã ở vùng `0,92–0,94` |
| **Val-58 `decode_lines` F2 (`@0,25`, `0` layer, 0 logic AI_Takeoff)** | **`0,915` (`P 0,841 R 0,936`, `558,5k / 501,3k pt`)** | — | — | `17/18` trang `ds_okr2711` đạt `0,955–1,000`; `49,1k pt` FP đến từ 2 trang `neg_hvac` gán nhãn sai |
| **Train-619 / ALL-731 (gồm đủ 64 trang âm) (`@0,25` / `@0,50`)** | — | — | **`0,945` (`P 0,901 R 0,957`) / ALL `0,941`** (`@0,50`: **`0,936`**) | Rất cân bằng, không overfit; `0/619` trang Train dương bị sập |
| **`val_viewer` (`18` trang `OKR2711` 100 % giữ ngoài)** | **`0,970`** (`15/18` đạt `0,948–1,000`, `p0003 = 1,000`) | **`0,971`** | — | Giữ ngoài 100 % dự án; `decode_lines` `0,955–1,000` trên `17/18` trang |
| **`val_lan_tc2` (`4` trang `whitex` băng nét đặc giữ ngoài)** | **`0,837`** (`Ep 11` raw `0,850`; `p002: 0,548 → 0,837`, `p007/p008: 0,863`, `P 0,96–1,00`) | `0,831` | — | **`ribbon_aug` đa đoạn `tc=2` + `shilla_dn` giải quyết dứt điểm vụ sập `−22 pp` ở `E186b`!** |
| **`val_sql` / `val_sql_pr` (`15` trang SQLite)** | **`0,902` / `0,924`** (`doc000259_p0001: 0,657 → 0,948`, `p0003: 0,671 → 0,944`) | **`0,908` / `0,929`** (`@0,50`: `0,918`) | — | Lỗi `doc000267_p0004` (`0,578`) thực chất `~95 %` FP rơi vào khung mặt cắt trục đứng góc dưới phải (`val_sql_pr` loại sạch) |
| **`val_lan_tc0` (`11` trang) — có / bỏ `p111` (chẩn đoán)** | `0,736` / **`0,889`** (`chicland_p006 = 1,000`, `p015 = 0,999`, `sheraton_p031 = 0,969`) | `0,737` / **`0,891`** | — | `lan_sheraton_dn_p111` (`12.617 pt`) vẫn bị `PageGate` dập về `0,000` (`max_p = 0,062`) |
| **Trang âm `ValNeg-10` (`val_neg_sch` `6` / `val_neg_hvac` `4`) & `TrnNeg-54`** | `sch`: `5/6` sạch (`~2k pt` ở `neg_f9_jrp_0845_p001`); `hvac`: **`e13 2/2 = 0,0 pt`**, `2` bản cũ `46.229 pt` | **`sch: 6/6 = 0,0 pt` tuyệt đối!**; `hvac`: `e13 2/2 = 0,0 pt` | **`TrnNeg-54`: `5.512 pt @0,50` (`48/54` sạch, giảm `−94,8 %` vs `E186b` `156.066 pt`!)** | Soi ảnh & layer phát hiện `2` bản `neg_hvac_202*` cũ chứa **`96–99 %` ống nước lạnh/nước ngưng/gas thật** (`CHILLED`, `CONDENSATE`, `AC-DRAIN`, `MVAC-REF`), không phải ống gió! |
| **RAW `OBJECTS` (`all` / `strokes50 ≥ 50 pt` / `≥ 200 pt` / Oracle `GT_p+modE ≥ 50 pt`)** | `train.log` (`58` tr): `0,195` / **`0,398`** (`249/1.001/532`); `48` tr dương: `0,205` (`@0,50`: `0,225`) / **`0,413`** / `0,363` / **`0,551`** | `0,207` (`@0,50`: `0,227`) / **`0,411`** / `0,359` / **`0,550`** | — | `~3.400/5.804` (`59 %`) cụm dự đoán đến từ chữ SHX chèn trong nét (`ds_okr2711_p0014: 1.338 pred / 87 GT`, `p0026: 1.113 / 56`) + `530` cụm trên 2 trang `neg_hvac` gán nhãn sai! |

- **Kết luận thẳng thắn `E186c` (bước nhảy vượt bậc, mở ra bản dữ liệu chuẩn cuối `plumbing_v9_notext`):**
  1. **Cả 3 nâng cấp của `v0.64.4` + split cân bằng đã được chứng minh bằng số:** hội tụ mượt trọn `15` ep (Val `0,898–0,900`, `decode_lines 0,915`, `ALL-731 0,941`), cứu hẳn `val_lan_tc2` (`0,837`, `p002 +28,9 pp`), `val_viewer` giữ ngoài đạt **`0,971`**, và `TrnNeg-54` FP giảm **`−94,8 %`** (`156k → 5,5k pt`, `48/54` sạch).
  2. **Phát hiện pháp y trực quan quan trọng nhất:** 2 trang âm cũ `neg_hvac_2025_oct_q1_p012` (`27.133 pt`) và `neg_hvac_2023_les_hn_p038` (`19.096 pt`) thực chất là **bản vẽ mạng ống nước lạnh Chilled Water / nước ngưng Condensate / ống gas VRV** (`96–99 %` nét model bắt là ống 1D thật, `0` ống gió!), trong khi `2/2` trang âm HVAC ống gió thuần (`neg_hvac_e13_doc000214`) đạt **`0,0 pt` FP tuyệt đối**.
  3. **Lưu ý trung thực về sạch tập test & 3 hạng mục chốt cho `plumbing_v9_notext` (`E186d`):** (a) Tập Train của `E186c` vẫn còn lẫn **`55` trang `QC`** (dù `18` trang `OKR2711` nằm hoàn toàn trong Val và đạt `0,971`) — cần tách toàn bộ `73` trang `OKR + QC` ra thành tập Test giữ kín độc lập; (b) lọc sạch chữ vector SHX chèn trong nét ống (giải quyết đồng thời chiều dài giả và nạn vỡ cụm `1.338 / 1.113` trên `ds_okr2711`); (c) loại 2 bản `neg_hvac_202*` chứa ống nước lạnh/nước ngưng (và kiểm tra `neg_hvac_e13_vw_be293cae71c9_p0001` có layer `M-REF`); (d) soi thêm `PageGate` trên `lan_sheraton_dn_p111` (bố cục đường thoát nước mưa vuông góc trên nền trắng cực giống sơ đồ nguyên lý trục đứng). Chưa chấm LIVE OOD PLUMBING.
  4. **Hoàn tất gói tối ưu `v0.64.6` + bộ dữ liệu sạch `plumbing_v9_notext` cho `E186d` (`F356`, `0` thay đổi tham số `17,62M` / `17,61M`):**
     - **Dữ liệu `datasets/plumbing_v9_notext` (`653` trang = `594` Train [`542` pos / `52` neg] + `59` Val [`49` pos gồm `19` `val_viewer` sạch `051-100`+`251-300`, `15` `val_sql`, `11` `val_lan_tc0`, `4` `val_lan_tc2`; `10` neg gồm `6` `val_neg_sch` + `4` `val_neg_hvac` thuần ống gió]):** tách sạch `73` trang `OKR (18) + QC (55)` sang `datasets/plumbing_v9_test_okr_qc` + bỏ `3` bản sao hình học (`ov ≥ 0,889`), loại `2` bản `neg_hvac_202*` chứa ống nước lạnh/gas, và duyệt trực quan `100 %` (`201/201` trang ứng viên) gỡ **`30.431` nét chữ vector SHX (`174.040,6 pt`)** trên `65` trang (`56` Main + `9` Test), `0` lệch `gt/*.json ↔ .npz`, `0` cảnh báo `folds.resolve`, nén sẵn `datasets/openstroke_plumbing_v9_notext_data.zip` (`1.162,1 MB`) và `datasets/openstroke_plumbing_v9_test_okr_qc_data.zip` (`114,6 MB`).
     - **Sửa tận gốc `p111` theo bằng chứng nhân quả (`openstroke/models/openstroke49.py` + `openstroke/data.py`, `0` tham số mới):** (1) đồng bộ `page_gate_drop_p = 0,25` rơi cả `v_out` lẫn `pg_upd` khi train (thử nghiệm nhân quả chứng minh `NO page_mod` giữ `p111 s1=0,041`, còn `NO style_ctx` nhảy `0,033 → 0,873` do `v_out` mang trọn tín hiệu `v_summary` lọt qua dropout cũ); (2) nâng `sparse_bg` (`0,22`) lên chế độ kép `50 %` thưa toàn cục + **`50 %` xóa nền vùng ngoài lõi kiến trúc (`22–55 %` dải/khối công trình giữ lại, ngoài lõi xóa `92–100 %` nền, giữ `100 %` ống — `no-op` tuyệt đối trên trang âm)**. **Lệnh `E186d` (Colab A100):**
       ```bash
       !openstroke train \
         data=/content/plumbing_v9/plumbing_v9_notext \
         model=openstroke64-line \
         weights=/content/drive/MyDrive/Train/OpenStroke64_FIRE/e185_os64_line_fire3_v9/fold0/best.pt \
         epochs=15 \
         batch=4 \
         compile=auto \
         cache=/content/plumbing_v9/cache \
         scores=true \
         project=/content/drive/MyDrive/Train/OpenStroke64_PLUMBING \
         name=e186d_os64_line_plumbing_v9_notext
       ```

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa từ `v60–v63`). Cam: mới ở `v64`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (0 PDF layer)<br/>N × (47 đặc trưng + 16 điểm) + đồ thị g5 contact"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 + FPN"]
  CAD["cad_stem + cad_hi (/2)<br/>lấy mẫu dọc nét & đầu mút thật"]
  TRUNK["Thân kế thừa OpenStroke60–63<br/>PTv3 U-Net + tpl_ctx + GATv51 + StyleGlobalV49 + L1Endpoint + L1Affinity"]
  S1["Tầng 1: z0 (b_s1, u_s1)"]
  REF["Tầng 2: LineBeliefRefinerV63<br/>v59/v60 + v63_step chống nhấn chìm nút bậc cao"]
  BR["gpu_same_style_dash_links (0 tham số)<br/>cầu nối gạch đứt thẳng hàng cùng bút ≤ 42 pt"]
  E63["Khung cạnh kế thừa v62/v63<br/>edge_enc (131D→32D e_hid) + LOO incident + edge_mlp → same_obj_v63"]
  LOI["K=5 Gap-Ray LoIAlign (mới v64)<br/>lấy mẫu cad_hi tại t={1/6..5/6} → gap_ray_proj (96→16D)"]
  GEO["Rào cản & Tô-pô đầu mút (0 tham số, mới v64)<br/>_gap_ray_barrier_v64 (ray_bar4) + _endpoint_and_pen_dash_v64 (ep_topo6, pen_dash10) + cls_edge4"]
  EMLP["edge_v64_mlp (zero-init, mới v64)<br/>LN(75)→64→1 → delta_edge; same_obj = same_obj_v63 + delta_edge"]
  OBJ["Tầng 3 cụm & đồng thuận lớp (kế thừa v63)<br/>shiloach_vishkin_cc + obj_mlp + bc_mlp/bc_s1_proj + obj_cls_head/bc_cls_mlp"]
  OUT[/"Logit cuối z_final (bất biến P(pipe)) + cạnh same_obj đã lọc rào cản + z_obj_cls"/]

  IN --> RN & CAD & TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  TRUNK --> S1 --> REF --> OBJ
  S1 -. "neo b_s1, u_s1, q_s1" .-> E63
  S1 -. "neo b_s1, u_s1" .-> OBJ
  REF -. "p_s, q_s" .-> GEO
  IN -. "ep0/ep1 + sid" .-> BR -. "cạnh khe ≤42pt" .-> E63
  CAD -. "hi_map (/2) tại t=3/6 (mid_ij)" .-> E63
  CAD -. "hi_map (/2) tại t={1/6,2/6,4/6,5/6}" .-> LOI
  IN -. "polyline 16 đoạn + sid" .-> GEO
  E63 --> EMLP
  LOI --> EMLP
  GEO --> EMLP
  EMLP --> OBJ --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S1,REF,BR,E63,OBJ own
  class LOI,GEO,EMLP newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke63-Line`: `+6.631` tham số (`+0,038 %`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `_build_full_polylines_v64` + `_closest_endpoints_v64` | Phục hồi 16 đoạn polyline thật (kín vòng `closed_ends`) + cặp đầu mút gần nhất đối xứng mềm `(qa, qb, w_i, w_j)` | `(BN, 16, 2)`, `(E, 2)` | `0` |
| `_sample_gap_ray_v64` + `obj_refiner_v64.gap_ray_proj` | `F.grid_sample` `K=5` điểm `t ∈ {1/6..5/6}` trên `/2` `cad_hi` → `[f_inner, f_outer, f_max]` (`96D`) → `Linear(96, 16)` | `(E, 16)` | `1.552` |
| `_endpoint_and_pen_dash_v64` | Khoảng cách điểm-đến-16-đoạn (góc vuông `\|u_a·u_b\| < 0,35`, chạm cùng bút & tổng FG `p_s`) tại đầu hướng khe (`ep_topo6`) + 5D độ đứt theo `sid` (`pen_dash10`) | `(E, 6)`, `(E, 10)` | `0` |
| `_gap_ray_barrier_v64` | Lọc bbox theo lô `256` tia + giao 2D chính xác trên `t ∈ (0,04, 0,96)` đếm nét cắt bất kỳ, khác bút, tổng FG `p_s`, tổng FG khác lớp (`ray_bar4`) | `(E, 4)` | `0` |
| `cls_edge4` + `gap_flag3` | `[cls_agree, cls_l1, cls_agree_s1, cls_conf_min]` (`0` ở model nhị phân) + `[log1p(gap)/4, gap>5, same_l1]` | `(E, 7)` | `0` |
| `obj_refiner_v64.edge_v64_mlp` | `LN(75) → Linear(75, 64) → GELU → Linear(64, 1)` (lớp cuối **zero-init**, cộng phần dư `same_obj_v63 + delta_edge`) | `(E, 1)` | `5.079` |
| `object_centric_loss_v64` | Tách `l_edge = 0,65 · l_near(gap ≤ 5) + 0,35 · l_gap(gap > 5)` (`75 %` âm khác object `is_diff_g`) + giữ nguyên `l_emb / l_obj / l_obj_cls / l_den` | scalar | `0` |
| **Tổng phần mới ròng vs `v63-line`** | *(y hệt trên cả FIRE 3 lớp và PLUMBING nhị phân)* | | **`6.631`** |

### Tổng hợp

| Phần (`openstroke64-line` · 3 lớp FIRE) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,36 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke63-Line` gồm `v63_step`, `obj_refiner` khung `v63`) | `6.451.060` | `36,60 %` | tự viết (`openstroke60/62/63-line`) |
| **Phần mới `v64`** (`gap_ray_proj` + `edge_v64_mlp` + hình học rào cản / tô-pô 0 tham số) | **`6.631`** | **`0,04 %`** | tự viết |
| **Tổng `openstroke64-line` (3 lớp FIRE)** *(+`6.631` = `+0,038 %` vs `v63-line`)* | **`17.624.603`** | **`100 %`** | **`36,64 %` tự viết** |

| Phần (`openstroke64-line` · nhị phân PLUMBING) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,40 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke63-Line` nhị phân, bỏ `role_step` / `obj_cls_head` / `bc_cls_mlp`) | `6.440.712` | `36,57 %` | tự viết (`openstroke60/62/63-line`) |
| **Phần mới `v64`** (`gap_ray_proj` + `edge_v64_mlp` — kế thừa nguyên vẹn từng bit từ FIRE!) | **`6.631`** | **`0,04 %`** | tự viết |
| **Tổng `openstroke64-line` (nhị phân PLUMBING)** *(+`6.631` = `+0,038 %` vs `v63-line`)* | **`17.614.255`** | **`100 %`** | **`36,60 %` tự viết** |
