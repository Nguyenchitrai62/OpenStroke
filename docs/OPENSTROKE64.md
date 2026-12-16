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

*Chưa chạy GPU.* Sẽ cập nhật đầy đủ **RAW `same_obj` item (Val-13 + Train-121 + OOD `Crow.pdf`)**, **RAW nét (Val-13 TTA ×8 + OOD)** và **hậu kỳ gọn `F347 @0,50` trên Train-121 + Val-13 + ALL-165 + OOD** ngay khi nhận log & `val_scores.npz` / `all_scores.npz` của `E185` (và sau đó `E186` PLUMBING).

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
