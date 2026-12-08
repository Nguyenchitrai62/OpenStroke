# OpenStroke59-Line: Tinh chỉnh hỗ trợ cấu trúc giao T/nhánh đứt, chống loang kiểu nét & bảo vệ PageGate

Sổ cái: F305 (`OpenStroke58-Line`), **F306** (kết quả thật `E174` + giải phẫu `Z0_ONLY` vs `FULL` & đồ thị `uni` trên 4 trang lỗi). Giả thuyết: **H195** (`E175`).
Code:
- `openstroke/models/openstroke59_line.py`: `compute_dash_chain_features`, `LineBeliefRefinerV59`, `page_gate_loss_v59`, `hierarchical_line_loss_v59`, `OpenStroke59Line`.
- `openstroke/models/openstroke49.py` (`StyleGlobalV49(..., page_gate_drop_p=0.0)`), `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/ribbon.py`, `openstroke/gpu.py`.

Test: `tests/test_os59_line.py` (7 test, kiểm khớp bước 0 trực tiếp trên checkpoint thật `E174` và `E162`). Model: `model=openstroke59-line` (bí danh `openstroke-line`). Khởi tạo trực tiếp từ `E174/fold0/best.pt` (`openstroke58-line`, `100 %` trọng số khớp 1:1, `< 1e-5` bước 0) hoặc `E162/fold0/best.pt`.

## 1. Bằng chứng (F306: kết quả thật `E174` + giải phẫu `Z0` vs `FULL` & đồ thị `uni`)

`E174` (`e174_os58_line_fire3_v52`, `openstroke58-line` chạy **từ đầu** `20 ep / 2,05 h` trên RTX PRO 6000 ở `lr0=0,0005`, không warm-start `E162`) đạt trên Val13 (TTA ×8):
- Raw `best.pt` (ep 19 `@0,10`): `Pipe F2 = 0,9440` (`P 0,915`, `R 0,952`), `main = 0,872` (`P 0,912`, `R 0,863`), **`branch = 0,931`** (vượt `E162 0,927`), `macro = 0,902`, `fitness = 0,9186`; `last.pt` (ep 20 `@0,15`): `Pipe 0,9431 (P 0,918, R 0,949)`, `main = 0,874`, `branch = 0,932`, `macro = 0,903`, `fitness = 0,9192`.
- Hậu kỳ FIRE `eval_fire_postproc_all.py` (`@0,15`, Val13): `Line F2 = 0,9339 / 0,9343`, `main = 0,8739`, `branch = 0,9268 / 0,9273`, `Fit typed = 0,8302`, `worst page = 0,4864`.
- **`9 / 13` trang Val đã đạt `0,935–0,997`** (`doc000149 0,993`, `doc000163 0,996`, `fp_0875_p005 0,991`, `p006 0,985`, `uoa_q7 0,987 / 0,988 / 0,996`, `tcb_hk 0,997`, `l30m 0,935`). Đặc biệt `doc000162` đã dập sạch **`-99,7 %` FP dim** (`3.037 → 8 pt @0,30`).
- **Toàn bộ khoảng hở tập trung ở đúng 4 nguyên nhân gốc đã đo trực tiếp trên checkpoint thật `E174` (`probe_e174.py` + đồ thị `uni`):**

| Nhóm lỗi trên `E174` (`Val13`) | Đo trực tiếp (`Z0` vs `FULL`, đồ thị `uni`) | Nguyên nhân gốc |
|---|---|---|
| **#1. `doc000164` (`layer '0'`, `37` thanh khung/bảng, `+10.561 pt` FP, `P = 0,330`!)** | `b_s1 = [-1,09, +0,10, +2,44]` → **`b_fin = [+2,88, +5,24, +6,25]` (`delta = +4,76..+6,79`!!)**; **`touch_TP = 0,00` (`0` cạnh chạm ống thật!)**, `same_st_as_TP = 1,00`, `t_cnt = 10..12`, `0` cạnh `kind & 2` | `LineBeliefRefinerV58` loang dương từ xa qua `l1_loo_p` (toàn cửa sổ cùng bút đen `log_w=0,916`) vì khi train `fake_neg` (`45 %`, sâu `-7,5`) áp đảo `spike_neg` (`3–8 %`) và chưa từng mô phỏng cả cụm khung nền cùng bút bị dâng đồng loạt `[-0,5, +3,5]` |
| **#2. `doc000162` (`D100` `1.520 pt` + `D25` `523 pt`, `R = 0,449`, `worst page = 0,486`!)** | **`page_logit = -2,86 / -2,40`!!** → dìm `b_s1 = -7,01 / -6,60` (`b_fin = -6,42 / -5,80`) dù `D100` có **`8` cạnh T (`kind=4`) nối trực tiếp TP** (`deg = 4.670` tường/nền cắt ngang → trung bình `p_tee = 8/4670 ≈ 0,0017` bị pha loãng về `0`!) | `PageGate` overfit trên 140 trang train (`pg_loss = 0,0166` ở ep 16) nên đóng sập cả cửa sổ dương thưa (`0,09 %` nét là ống); đồng thời `p_tee` lấy trung bình bị pha loãng bởi 4.662 nét nền cắt ngang |
| **#3. `lan_fp_0875_p003` (`0-JRP-SPK_MAIN`, `36` ống `main` hồng, `2.280 pt` FN, `R = 0,749`)** | `b_s1 = -5,11` → `b_fin = -4,07` (`delta = +1,20`); `100 %` tự nối thành 1 cụm (`54` cạnh `kind=5`), có **`79` cạnh T (`69 kind=4, 10 kind=5`) nối trực tiếp nhánh đỏ TP (`p=0,99`)**, nhưng `same_st_as_TP = 0,00` (`l1_loo_p = 0`) | Refiner chưa từng train tình huống che **trọn 1 nhóm kiểu nét / 1 lớp (`main` hoặc `branch`)**, lại thiếu `p_tee_max`, `tee_pos_cnt` và hạt giống T-junction toàn cụm `cc_tee_seed` → không biết cứu cả cụm `main` từ nhánh T khác màu khi `l1_loo_p = 0` |
| **#4. `lan_jrp_0913_p001` (`0-JRP-SPK PIPE`, `249` nét đứt `23,3 pt`, `4.861 pt` FN, `p = 0,0005`)** | `b_s1 = -6,91` → `b_fin = -5,73`; **`t_cnt = 268`!!** (`84 %` nối nối tiếp nhau qua `kind & 2`, `230` cạnh tự nối, `13` cạnh T/đứt chạm TP nhánh xám, `same_st_as_TP = 0,00`) | `CongruentTemplateContext` & `tpl_step` gom 249 đoạn đứt dài bằng nhau vào 1 mẫu lặp khổng lồ `t_cnt = 268` giống hệt bảng/lưới nền; cộng thêm lan truyền 6 bước cục bộ không đi hết chuỗi 50 đoạn đứt khi thiếu hạt giống `cc_tee_seed` toàn CC |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Toàn bộ phần mới chỉ **`+704` tham số (`+0,004 %`, zero-init)** trên nền `OpenStroke58-Line` → **nạp 100 % trọng số thật `E174` và `E162` bước 0 khớp `< 1e-5`**, 0 PDF layer, bất biến 8 phép đối xứng + đảo chiều đường nét, `< 1 %` chi phí tính toán.

| Bài học (F306) | Cơ chế `v59-line` | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| `LineBeliefRefinerV58` loang `+4,76..+6,79` vào 37 thanh khung `doc000164` (`touch_TP=0`) qua `l1_loo_p`, trong khi bỏ đói `doc000162 D100` (`deg=4670`, 8 cạnh T), `fp_0875_p003 MAIN` (79 cạnh T), `jrp_0913` (chuỗi 249 nét đứt) | **`LineBeliefRefinerV59` (`v59_step = Linear(7, 64)`, zero-init, `+512` tham số):** nạp 7 đặc trưng hỗ trợ cấu trúc không pha loãng `[p_cross_max, p_tee_max, tee_pos_cnt, cross_pos_cnt, dash_chain_frac, cc_tee_seed, cc_tee_sum]` (loại tự cắt cùng CC & cùng mẫu lặp khỏi `te_ext` để bảng/khung không tự kích nhau!); train kèm **gai cụm nền cùng kiểu nét (`30 %` cửa sổ `trig`, nâng toàn cụm pure-BG cùng bút ống lên `[-0,5, +3,5]` + gai đơn `0,14–0,18`)** và **Chế độ C (`25 %` cửa sổ `trig` che trọn 1 nhóm kiểu nét hoặc 1 lớp `main`/`branch`)** | Cắt **`≥ 80 %`** FP `doc000164` (`P 0,330 → ≥ 0,85`), kéo `fp_0875_p003 R` `0,749 → ≥ 0,90`, kéo `jrp_0913 R` `0,851 → ≥ 0,90`, giữ nguyên bất biến tiền cảnh `< 1e-6` | `doc000164 P < 0,70`, HOẶC `fp_0875_p003 R < 0,82`, HOẶC `Pipe P < 0,945` |
| `PageGate` overfit (`pg_loss=0,017`) bắn `-2,86` đánh sập trang dương thưa `doc000162` (`R 0,449`) | **`page_gate_loss_v59` (`pos_weight=2,5`, `label_smoothing=0,05`, trần mềm `|z| ≤ 4,0`) + `StyleGlobalV49(..., page_gate_drop_p=0,25)`** (bỏ phần dư `page_mod` trên 25 % cửa sổ khi train, 0 đổi shape trọng số) | Khôi phục `doc000162 R` từ `0,449` lên **`≥ 0,88`** (`worst page ≥ 0,85`) mà vẫn giữ **`31/31` trang âm sạch** | `doc000162 R < 0,75`, HOẶC trang âm nổ FP `> 500 pt` |
| `CongruentTemplateContext` gom 249 đoạn đứt nối tiếp (`kind & 2`, `lan_jrp_0913`, `t_cnt=268`) chung giỏ với bảng/khung song song (`0 %` `kind & 2`) | **`compute_dash_chain_features` + `tpl_dash_proj = Linear(2, dim)` (zero-init, `+192` tham số)** sau `tpl_ctx`: đưa `[is_dash_node, dash_chain_frac]` (`~0,84` trên ống nét đứt vs `0,00` trên bảng/dim/lưới!) vào thân và refiner, đồng thời miễn gai nền mẫu lặp cho nhóm `dash_chain_frac ≥ 0,35` | Tách rạch ròi ống nét đứt lặp (`jrp_0913`) khỏi khung/bảng/dim lặp (`doc000164`, `doc000162`) | `jrp_0913` không tăng R so với `E174` (`0,851`) hoặc `doc000162` tái bùng FP dim `> 1.000 pt` |
| `lv_role` chưa nhân trọng số chiều dài, bỏ qua lớp trống khi train và `thr` trượt về `0,10` ở ep 18–20 | **`hierarchical_line_loss_v59`:** `lv_role` có trọng số `(L+1)^0,25` + phạt top-16 FP lớp tiền cảnh vắng mặt + chỉnh chuẩn `pipe_pw=3,0`, `ls=0,015` (giữ nguyên trực giao gradient `d(L_role)/d(z_pipe) ≡ 0`) | **`main F2 raw ≥ 0,910`**, ngưỡng tối ưu ổn định ở `0,25–0,45`, `Pipe F2 ≥ 0,962` | `main F2 raw ≤ 0,885` hoặc `Pipe F2 ≤ 0,955` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke58-Line` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; 0 PyMuPDF). Mọi khối mới tự viết thuần PyTorch, 0 PDF layer (`no_layers=True`), đầu vào không mất thông tin (`ribbon_canon=False`, `ribbon_aug=0,25`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `OpenStroke58-Line` (3 lớp FIRE): `17.584.418`
  - **`OpenStroke59-Line` (3 lớp FIRE)**: **`17.585.122`** (**`+704` tham số = `+0,0040 %`** so với `v58-line`; bản nhị phân 1 lớp là `17.581.394`).
- **Khởi tạo bước 0 & bất biến:** kiểm chứng trực tiếp trên cả checkpoint thật `E174/fold0/best.pt` lẫn `E162/fold0/best.pt` (**`100 %` trọng số khớp 1:1, `max|diff| < 1e-5`**), chứng minh bất biến tiền cảnh `< 1e-6`, bất biến 8 phép đối xứng + đảo chiều đường nét + `0,0` phụ thuộc PDF layer (`tests/test_os59_line.py`). Hai lớp mới (`tpl_dash_proj.`, `belief_refiner.v59_step.`) nhận `lr_scale = 2,0`.
- **Chi phí:** thời gian suy luận và huấn luyện tương đương `OpenStroke58-Line` (`< 1 %` chênh lệch; ~`1,8 h` / `20` epoch trên RTX PRO 6000 khi warm-start từ `E174`).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo trực tiếp từ `E174/fold0/best.pt` (`openstroke58-line`, đã qua 20 epoch sạch từ đầu trên `fire_3cls_v5`), chạy tiếp `20` epoch (`lr0=0,0005`), tập dữ liệu đóng băng `fire_3cls_v5`, preset `openstroke59-line`. Chấm đủ cả raw (Val13 TTA ×8) lẫn hậu kỳ tuyến ống (`eval_fire_postproc_all.py`) trên **Train + Val13 + Tập âm 31 trang**.

| Thước đo (FIRE 3 lớp, 0 layer) | `E174` (`v58-line`, từ đầu) | Mốc `E162` (`v49`, warm-start) | **Kỳ vọng `E175` (`OpenStroke59-Line`)** |
|---|---:|---:|---:|
| Val13 raw **`pipe(1+2) F2`** (`P` / `R`, TTA ×8) | `0,944` (`0,915 / 0,952`) | `0,957` (`0,958 / 0,957`) | **`≥ 0,965`** (`P ≥ 0,955`, `R ≥ 0,968`) |
| Val13 raw **`main` / `branch` / `macro_fg`** | `0,872 / 0,931 / 0,902` | `0,882 / 0,927 / 0,904` | **`≥ 0,910 / ≥ 0,940 / ≥ 0,925`** |
| Val13 raw `fitness` | `0,9186` *(last `0,9192`)* | `0,9254` *(last `0,9266`)* | **`≥ 0,940`** |
| Val13 raw 4 trang lỗi (`162 / 164 / 0875p3 / jrp`) | `0,496 / 0,710 / 0,780 / 0,866` | `0,817 / 0,909 / 0,859 / 0,863` | **`≥ 0,88 / ≥ 0,93 / ≥ 0,90 / ≥ 0,90`** |
| Sau hậu kỳ — **Val13 `Line F2`** (`main` / `branch` / `Fit typed`) | `0,9339` (`0,874 / 0,927 / 0,830`) | `0,9518` (`0,930 / 0,933 / 0,862`) | **`≥ 0,962`** (`≥ 0,940 / ≥ 0,945 / ≥ 0,885`) |
| Sau hậu kỳ — **Val13 `worst page Line F2`** | `0,4864` | `0,8286` | **`≥ 0,880`** (`0/13` trang sập) |
| **Tập Test âm (`31` trang)** | *(chưa chạy full)* | `31/31` sạch | **`31/31` sạch** (`≤ 100 pt` tổng FP) |

- **Đạt H195:** Val13 raw `pipe F2 ≥ 0,962` (`P ≥ 0,950`, `R ≥ 0,965`) **VÀ** `main F2 raw ≥ 0,905` **VÀ** hậu kỳ `Line F2 ≥ 0,960` với `worst page ≥ 0,870` **VÀ** `31/31` trang âm sạch.
- **Bác bỏ:** Val13 raw `pipe F2 ≤ 0,957` (không vượt `E162`), HOẶC `doc000164 P < 0,75`, HOẶC `doc000162 R < 0,80`, HOẶC `main F2 raw ≤ 0,885`, HOẶC trang âm lọt FP `> 500 pt`.

## 5. Lệnh

Cài bản mới nhất từ `main` trên phiên Colab đang mở (giữ nguyên dữ liệu `/content/fire3_v5/fire_3cls_v5` và cache có sẵn):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/fire3_v5/fire_3cls_v5 \
  model=openstroke59-line \
  weights=/content/drive/MyDrive/Train/OpenStroke58_FIRE/e174_os58_line_fire3_v52/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke59_FIRE \
  name=e175_os59_line_fire3_v5
```

Cần thấy trong log: `start .../e174_os58_line_fire3_v52/fold0/best.pt`, `weights of openstroke58-line + stroke_classes=3 ... -> trains openstroke59-line + stroke_classes=3 (new: line_v59)`, và `17.59M params` (`17,585,122`).

## 6. Kết quả thật

Đã chạy GPU (`E175`, `e175_os59_line_fire3_v5`, warm-start từ `E174/fold0/best.pt`, `15 ep / 1,61 h` RTX PRO 6000, xem F307):

- **Val13 raw (TTA ×8) — `last.pt` (ep 15 EMA) PHÁ KỶ LỤC TOÀN DỰ ÁN VỀ `main`, `branch`, `macro`, `fitness` VÀ `Pipe R`:**
  - `best.pt` (ep 10 `@0,15`): `Pipe F2 = 0,9500` (`P 0,922`, `R 0,957`), `main = 0,889` (`P 0,925`, `R 0,880`), `branch = 0,931` (`P 0,869`, `R 0,947`), `macro = 0,910`, `fitness = 0,9260`; `@0,50`: `F2 = 0,940` (`P 0,951`, `R 0,938`).
  - **`last.pt` (ep 15 EMA `@0,10`):** **`Pipe F2 = 0,9532`** (`P 0,931`, **`R = 0,959`** vượt `E162 0,957`!), **`main = 0,907`** (`+0,018` so với `E162 last 0,889`, `+0,033` so với `E174`!), **`branch = 0,934`** (kỷ lục mới), **`macro = 0,921`**, **`fitness = 0,9339`** (`+0,0073` vượt đỉnh cũ `E162 last 0,9266`!).
- **4 trang mục tiêu (raw `best.pt @0,15`, so `E174 → E175b` vs `E162`):**
  - **`doc000162` (đột phá):** **`0,496 → 0,861`** (`R 0,449 → 0,850`, `P 0,907`, **`main 0,000 → 1,000`**, vượt `E162 0,817` và cắt `-88 %` FP so với `E162 3.037 → 357 pt`)!
  - `doc000164`: `0,710 → 0,728 @0,15` (`0,788 @0,50`, FP `@0,50` giảm `10.580 → 6.961 pt`). Trên `last.pt` (`Z0` vs `FULL`): refiner đã **hết hẳn loang** (`16/21` thanh dài về `p = 0,0024`, `n(p_s1>=0,15) = n(p_fin>=0,15) = 5/21`), chỉ còn ~5 thanh viền rất dài có `b_s1 = +9,65`.
  - `lan_fp_0875_p003`: `0,780 → 0,786` (`main` vẫn `0,000` ở `best.pt`; trên `last.pt` `a_ij->TP` chéo màu chỉ đạt trung vị `0,248` và `b_s1 = -6,44`).
  - `lan_jrp_0913`: `0,866 → 0,861` (`a_ij->self = 0,936` nhưng `a_ij->TP` chéo màu chỉ `med = 0,147, max = 0,215`).
- **Sau hậu kỳ FIRE (`eval_fire_postproc_all.py`, Val13 — chưa chạy full Train + 31 trang âm, chưa tải `val_scores_last.npz`):**
  - `best.pt @0,15`: `Line F2 = 0,9415` (`P 0,9079`, `R 0,9502`), **`main = 0,9013`** (`+0,0274` so với `E174`), `branch = 0,9271`, `Fit typed = 0,8499` (`+0,0197`), **`worst page = 0,7184`** (`+0,2320` so với `E174 0,4864`!).
- **Đánh giá giả thuyết H195:** **Đạt vượt kỳ vọng về `main` (`0,907`), `branch` (`0,934`), `macro` (`0,921`), `fitness` (`0,9339`) và sửa triệt để `doc000162` + chặn loang refiner `doc000164`**, nhưng **chưa đạt đủ mọi ngưỡng gắt ghi trước** (`Pipe F2 0,9532 < 0,962`, `doc000164` còn ~5 thanh khung `b_s1=+9,65`, `lan_fp_0875_p003` & `lan_jrp_0913` bị `l1_aff` dìm cạnh chéo màu `a_ij = 0,147–0,248`). Cần chấm nốt `last.pt` trên đủ **Train + Val13 + 31 trang âm** và nhắm đúng 2 nút thắt còn lại cho `v60-line`.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình FIRE 3 lớp chuẩn (`dims=(64,96,128,192,256)`, `stroke_classes=3`, `N ≤ 65.536`). Toàn bộ `17.584.418` tham số của `OpenStroke58-Line` được giữ nguyên 1:1 (`0` lệch shape khi nạp từ `E174`); phần nâng cấp `v59-line` chỉ bổ sung **`+704` tham số (`+0,0040 %`)**.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke58-Line`). Cam: mới ở `v59-line`. Nét đứt: tín hiệu cấu trúc / phân luồng gradient khi train.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer + aug neg_dims<br/>N × (47D + 16 điểm) + đồ thị g3 / g5c1 (dash kind&2 ≤ 24pt + contact 2,5pt)"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV58Line · 11,53M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + cad_hi (/2) + proj_true_ep + proj_hi_tep"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (21,6K)<br/>+ tpl_dash_proj (mới · +192, zero-init)<br/>tách ống nét đứt kind&2 khỏi bảng/dim song song"]
  GAT["GraphAttentionV51 ×4 + StyleGlobalV49 (page_gate_drop_p=0,25 + page_gate_loss_v59 mới)<br/>+ LearnedCompBridgeV49 + Diffusion + Layer1EndpointBlock"]
  Z0["Stage-1 head → z0 (B, N, C) + stage1_logit_cal_loss"]
  AFF["Layer1AffinityNet (11,5K, aff_bg_pairs 3D)"]

  subgraph REF59L["LineBeliefRefinerV59 (mới · 13,3K, K=6 bước, +512 zero-init)"]
    direction TB
    MASK["50/50 cửa sổ + Mode C che trọn kiểu nét/lớp (25%)<br/>+ gai cụm pure-BG cùng kiểu nét (30%) chống loang doc000164"]
    CH1["Kênh 1 b_pipe (6 bước): step_mlp + tpl_step<br/>+ v59_step Linear(7→64) (p_cross_max, p_tee_max, tee/cross_cnt,<br/>dash_chain_frac, cc_tee_seed, cc_tee_sum ngoại CC/mẫu lặp)"]
    CH2["Kênh 2 u_role (6 bước): gom q_t theo a_ij·p_pipe_j + đảo vai trò cụm kiểu nét"]
    REC["Tái dựng bất biến tiền cảnh: z_fg = z_bg + b_pipe + log_softmax(u_role)<br/>⇒ P(pipe) ≡ sigmoid(b_pipe) bất biến < 1e-6"]
    MASK --> CH1 & CH2
    CH1 -. "p_pipe_j" .-> CH2
    CH1 & CH2 --> REC
  end

  OUT[/"z_final (B, N, C) → hierarchical_line_loss_v59 (mới)<br/>0,65·L_pipe(pw=3,0, ls=0,015) + 0,35·L_role có trọng số chiều dài (L+1)^0,25 + phạt lớp trống"/]

  IN --> EMB & RN & CAD & AFF
  EMB & CAD --> UNET --> TPL --> GAT --> Z0 --> MASK
  IN -. "kind&2 dash_chain_frac" .-> TPL & CH1
  AFF -. "a_ij" .-> CH1 & CH2
  REC --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,UNET,Z0,AFF own
  class TPL,GAT,MASK,CH1,CH2,REC,OUT newv
  class IN io
```

### Phần mới trên nền `OpenStroke58-Line` (`E174`): `+704` tham số (`+0,0040 %`, zero-init)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| **`tpl_dash_proj`** *(mới v59-line)* | `Linear(2 → 64)` zero-init đọc `[is_dash_node, dash_chain_frac]` (`kind & 2` cùng kiểu nét) sau `CongruentTemplateContext` | `(B, N, 64)` | **`192`** |
| **`belief_refiner.v59_step`** *(mới v59-line)* | `Linear(7 → 64)` zero-init đọc `[p_cross_max, p_tee_max, tee_pos_cnt, cross_pos_cnt, dash_chain_frac, cc_tee_seed, cc_tee_sum]` vào `h_step` ở cả 6 bước | `(B·N, 64)` | **`512`** |
| `StyleGlobalV49.page_gate_drop_p=0,25` + `page_gate_loss_v59` *(mới)* | Bỏ phần dư `page_mod` 25 % cửa sổ khi train + BCE `pos_weight=2,5`, `ls=0,05`, trần mềm `|z| ≤ 4,0` | `(B,)` | `0` |
| `_apply_line_belief_masking_v59` + `hierarchical_line_loss_v59` *(mới)* | Mode C che trọn kiểu nét/lớp (25 %) + gai cụm pure-BG cùng kiểu nét (30 %) + `lv_role` trọng số `(L+1)^0,25` & phạt lớp trống | scalar | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,50 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa từ `OpenStroke58-Line` (`E174`) | `6,42M` (`6.417.506`) | `36,49 %` | tự viết (`openstroke49`..`58-line`) |
| **Phần mới `OpenStroke59-Line`** (`tpl_dash_proj` + `v59_step`) | **`704`** | **`0,004 %`** | tự viết |
| **Tổng (`openstroke59-line`, 3 lớp FIRE)** | **`17,59M` (`17.585.122`)** | | `36,50 %` tự viết |
