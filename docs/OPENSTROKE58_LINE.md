# OpenStroke58-Line: Kiến trúc chuyên biệt mạng ống/dây 1D + bộ tinh chỉnh 2 kênh bảo vệ recall + loss phân cấp sàn recall

Sổ cái: F253–F271 (FIRE `openstroke47`/`49`), F302–F304 (`OpenStroke58`), **F305** (kiểm toán toàn bộ tập FIRE 3 lớp + giải phẫu lỗi `E162` & thiết kế biến thể `OpenStroke-Poly` / `OpenStroke-Line`). Giả thuyết: **H194** (`E174`).
Code:
- `openstroke/models/openstroke58_line.py`: `ImageBranchV58Line`, `directed_junction_geometry_v58_line`, `LineBeliefRefinerV58`, `hierarchical_line_loss`, `OpenStroke58Line`.
- `openstroke/models/openstroke51.py` (sửa `l1_affinity_loss` bật `aff_bg_pairs` cho đầu ra đa lớp 3D), `openstroke/models/__init__.py`, `openstroke/data.py` (`inject_neg_dims_and_frames`, tăng cường trùng kiểu nét nền cho chế độ `line`), `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/ribbon.py`, `openstroke/gpu.py`.
- `tools/audit_fire_dataset.py`: công cụ kiểm toán toàn vẹn dataset hệ ống 1D.

Test: `tests/test_os58_line.py` (9 test). Model: `model=openstroke58-line` (bí danh `openstroke-line`; đồng khung v58 với bản khối đa giác 2D `openstroke58-poly` / `openstroke-poly`, thẻ [OPENSTROKE58_POLY.md](OPENSTROKE58_POLY.md)).
Ký hiệu: hệ hai biến thể cùng thân 17,5M (`openstroke58-poly` cho đối tượng đa giác 2D như ống gió/máng cáp; `openstroke58-line` cho mạng ống/dây 1D bắt đầu với FIRE 3 lớp `other / main / branch`, dùng trực tiếp được cho PLUMBING, RC, ELC/ELV). Đánh giá FIRE theo bộ chấm hậu kỳ `tools/eval_fire_postproc_all.py` trên **Train + Val13 + Tập âm 31 trang**.

## 1. Bằng chứng (F305: kiểm toán dataset FIRE 3 lớp `153` trang + giải phẫu lỗi `E162` `OpenStroke49`)

| Đo | Số đo thật | Nguồn |
|---|---|---|
| **Kiểm toán toàn vẹn tập FIRE (`153` trang)** (`109` train dương + `31` train âm + `13` val dương; `38` dự án train / `7` dự án val) | **`0` rò rỉ dự án** train↔val, **`0` thiếu `.npz`**, **`0` lệch `fcls`**, **`0` vòng cong khép kín**; `other = 22,55M` nét (`78,57M pt`), `main = 20.827` (`878.665 pt`), `branch = 47.878` (`1.754.227 pt`, dài gấp **`2,0×`** `main`); lỗi nhãn sót lại (`2` đám mây đa giác hóa train `226 pt`, `6` vòng tròn đa giác hóa val `36,6 pt`) chiếm **`< 0,01 %`** chiều dài → **giữ nguyên tập dữ liệu đóng băng** để so sánh công bằng với `E162` | F305 (`tools/audit_fire_dataset.py`) |
| **Đặc thù miền FIRE: `main` vs `branch` dùng chung kiểu nét** | **`76 / 122` (`62,3 %`)** trang dương (và **`74 / 83 = 89,2 %`** trang có đồng thời `main` + `branch` có cùng kiểu nét trội) vẽ `main` và `branch` **cùng độ dày và cùng màu** → không thể tách chỉ bằng kiểu nét cục bộ, bắt buộc phải lan truyền cấu trúc thủy lực dọc tuyến liên thông | F305 |
| **Mốc `E162` (`OpenStroke49`, ep10 best, TTA ×8)** | Raw Val13 `@0,10`: **`pipe(1+2) F2 = 0,957`** (`P 0,958`, `R 0,957`), **`main F2 = 0,882`** (`P 0,964`, `R 0,863`), **`branch F2 = 0,927`** (`P 0,884`, `R 0,939`), `macro_fg = 0,904`, `fitness = 0,9246`. Sau hậu kỳ `@0,15`: Train `36p` `98,0 / 93,5 / 95,1 / 90,3 %`, Val13 **`Line F2 = 0,9514`** (`P 0,9538`, `R 0,9508`, `main 0,9285`, `branch 0,9335`, `Fit typed 0,8670`, **`worst page = 0,8286`**), `31/31` trang âm sạch. Ngoài ra ep10 → ep20 bị trôi ngưỡng (`thr 0,10 → 0,45`, `R 0,957 → 0,943`) vì chưa có hiệu chỉnh trần mềm `z0` | F271, F305 |
| **Nguyên nhân gốc #1 — `85 %+` FN của Val13 (`9.539 pt`) là nét ống đứt/nối cùng kiểu nét bị model bỏ sót** | **`99,6 %` FN là `model_miss`** (`9.805 pt` vs `42 pt` hậu kỳ). Riêng trang tệ nhất chiếm **`53 %` toàn bộ FN Val13 (`5.013 pt`)**: `249` đoạn nhánh nét đứt (`med L = 23,3 pt`, `med gap = 3,36 pt`, `q90 gap = 6,84 pt` — nằm gọn trong giới hạn nối nét đứt `24 pt` của đồ thị!), **`100 %` cùng kiểu nét với TP**, bị dìm xuống `p = 0,011–0,012` vì `74 %` nét cùng độ dày trên trang là nền ngoài PCCC. Các trang FN kế tiếp có `77–100 %` nằm trong `15 pt` quanh TP (`41–47 % ≤ 2,5 pt`) và **`91–100 %` cùng kiểu nét với TP** (`p = 0,015–0,057`). `OpenStroke49` thiếu khối cứu nét `Layer1EndpointBlock` + `Layer1AffinityNet` + `BeliefRefiner` | F305 (`fire_error_groups.py`) |
| **Nguyên nhân gốc #2 — `64 %` FP của Val13 (`5.639 / 8.800 pt`) là chuỗi đường kích thước CAD và lưới khung/bảng lặp** | **`90,2 %` FP là `fp_model`** (`8.088 pt`). Hai trang FP lớn nhất gồm `IFE-DIM` / `KT-Dim` (`2.125 pt` đường kích thước, chỉ `2,7 %` chạm GT) + `IFE-Text` (`833 pt`) và `layer '0'` (`2.421 pt`, `17` thanh khung/bảng dài hệt nhau `97,2 pt` & `276,8 pt`, **`0,0 %` chạm GT**), vẽ cùng nét mảnh đen với ống. `OpenStroke49` thiếu `CongruentTemplateContext`, thiếu `tpl_belief_v58` trong refiner, thiếu `aff_bg_pairs` đa lớp, và thiếu tăng cường `neg_dims` | F305 |
| **Nguyên nhân gốc #3 — Đảm bảo sàn recall trường hợp tệ nhất & lệch `10×` `main → branch`** | Nhầm lớp raw = **`10.066 pt`** (`9.105 pt` `main → branch` so với chỉ `917 pt` `branch → main` — lệch `10×` về `branch`). Trong khi đó `Layer1BeliefRefinerV58` chỉ tinh chỉnh 1 số thực `fg_delta` (để nguyên `z_main − z_branch` đóng băng 100 %), còn CE 3 lớp phẳng ghép bất định `main/branch` trực tiếp vào `other` nên dễ làm tụt `P(pipe)` ở các đoạn giao/ngã ba mập mờ | F305 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Dữ liệu giữ nguyên `fire_3cls_v5` đóng băng (`0` PDF OCG layer, đầu vào không mất thông tin `ribbon_canon=False`, `ribbon_aug=0,25`, cache đồ thị `g5c1` tự sinh 1 lần có cạnh `contact 2,5 pt` + `draw_order`). Từng thành phần mới đều khởi tạo 0 (hoặc bảo toàn nguyên trọng số `OpenStroke49`) để **Bước 0 trùng khít `E162` (`max|diff| < 1e-5`)** và có cờ riêng để ablation (`line_refiner_v58`, `hier_line_loss`, `neg_dims`).

| Bài học (F305) | Cơ chế `v58-line` | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| `OpenStroke49` giữ rất tốt `PageGate` (`31/31` trang âm sạch), `LearnedComponentBridgeV49` (`fg_boundary_loss`), nút giao T polyline `16` điểm (`poly_tee_v49`) và `cad_hi` `/2`, nhưng thiếu toàn bộ tầng cứu nét đứt / mẫu lặp của `v51–v58` | **Thân hợp nhất `OpenStroke58Line`** (bảo toàn 100 % `762/762` trọng số `E162` không lệch kích thước): giữ nguyên `StyleGlobalV49(page_gate=True)` + `LearnedComponentBridgeV49` + `directed_junction_geometry_v58_line` (`v49` T-junction + `v58` tách kênh `chan_a/chan_b` có sẵn liên kết nét đứt `kind & 2` ≤ 24 pt và dải tô kín) + `ImageBranchV58Line` (giữ nguyên `cad_hi/proj_hi_out/proj_hi_ep` của `E162` + thêm zero-init `proj_hi_tep` tại đầu mút thật `/2`) + `CongruentTemplateContext` + `GraphAttentionV51` + `Layer1EndpointBlock` + `Layer1AffinityNet` (đã sửa `aff_bg_pairs` hỗ trợ logit đa lớp 3D!) | Kéo mạnh recall các tuyến nét đứt & nhánh nối cùng kiểu nét (`worst page` từ `0,829` lên `≥ 0,900`), giảm mạnh FP đường kích thước & khung lặp trong khi vẫn giữ `31/31` trang âm sạch | `worst page Line F2 < 0,84`, hoặc trang âm lọt FP `> 500 pt`, hoặc Val13 `P` tụt `< 0,94` |
| Trường hợp tệ nhất của hệ ống nét phải **bắt đủ nét ống** kể cả khi `main`/`branch` mập mờ, đồng thời `main` vs `branch` giống kiểu nét ở `62,3 %` trang cần lan truyền vai trò dọc tuyến nối | **Bộ tinh chỉnh 2 kênh bảo vệ tiền cảnh `LineBeliefRefinerV58`** (`+3.598` tham số mới trên nền `Layer1BeliefRefinerV58`, zero-init): **Kênh 1 (`b_pipe`, 6 bước)** kế thừa `bal_grad_v58` (50/50 cân bằng gradient cửa sổ + `fake_neg [-7,5, -0,5]` + che chuỗi liên thông 1D / nét đứt ngẫu nhiên + gai nền mẫu lặp `8 %` + `tpl_step`); **Kênh 2 (`u_role`, 6 bước, chia sẻ trọng số mọi lớp tiền cảnh `1..C-1`)** gom phiếu `q_t = softmax(u_t)` **chỉ theo trọng số `a_ij · p_pipe_j`** (nét nền không bao giờ làm bẩn bỏ phiếu `main/branch`!) qua 5 kênh (2-End cùng kiểu, chạm chéo kiểu, nút T, EP-CC LOO, kiểu nét LOO), train kèm `35 %` đảo vai trò ngẫu nhiên. **Tái dựng logit bất biến tiền cảnh tuyệt đối:** `z_bg = z0[..., :1]`, `z_fg = z_bg + b_final + (u_t − logsumexp(u_t))` → chứng minh toán học `P(pipe) ≡ sigmoid(b_final)` bất biến `< 1e-6` trước mọi biến động `main/branch`! | **Toàn ống `pipe(1+2)` Recall ≥ 0,970**, `pipe F2 ≥ 0,965`, `main F2` raw bật từ `0,882` lên `≥ 0,915`, xóa lệch `10×` `main → branch` | `pipe Recall < 0,955` hoặc `main F2 raw ≤ 0,882` hoặc tổng nhầm lớp `m↔b` không giảm |
| CE 3 lớp phẳng trộn độ bất định `main/branch` vào `other` và để `E162` bị trôi ngưỡng ep10 → ep20 (`0,10 → 0,45`) | **Loss phân cấp sàn recall `hierarchical_line_loss`** (`0,65 · L_pipe + 0,35 · L_role`) + hãm trần mềm `stage1_logit_cal_loss` (`0,002 · relu(|z0| − 5,0)²`): `L_pipe` tối ưu trực tiếp `z_pipe = logsumexp(z_{1:}) − z_0` với `pos_weight ≥ 3,5` ưu tiên sàn recall + Lovasz mềm theo chiều dài `(L+1)^0,25` + chặn top-32 FP trên trang âm; `L_role` chỉ tính CE + Lovasz có điều kiện trên `y > 0` với trọng số lớp cân bằng (`d(L_role)/d(z_pipe) ≡ 0` tuyệt đối!) | Sàn recall ổn định tới tận ep20 không trôi ngưỡng cực đoan, giữ vững `P(pipe)` kể cả ở ngã ba `main/branch` khó | Đường Val13 R tụt `> 0,015` giữa ep10–ep20 hoặc `pipe F2 < 0,957` |
| `64 %` FP Val13 là đường dim CAD (`IFE-DIM` / `KT-Dim`) và lưới khung/bảng lặp cùng nét ống; `53 %` FN là ống nét đứt chia sẻ kiểu nét với `74 %` nền | **Tăng cường dữ liệu 1D (`neg_dims=0,35` + trùng kiểu nét nền)**: `inject_neg_dims_and_frames` chèn chuỗi kích thước CAD (đoạn dim nối tiếp + đường gióng vuông góc + gạch chéo 45°) và lưới khung/bảng song song đồng dạng (`label=0`, cùng kiểu nét với ống thật ở `70 %` ca, kèm đủ liên kết đồ thị & ngữ cảnh k-NN) + tăng xác suất gộp kiểu nét ống vào nét nền chủ đạo (`0,35 → 0,55`, gộp màu `0,75`) riêng cho chế độ `line` | Cắt giảm `≥ 40 %` FP trên các trang nhiều dim/khung nền (`doc000162`, `doc000164`) đồng thời tăng khả năng chống chìm nét khi nền chung bút | FP trên các trang dim/khung tăng hoặc `P` Val13 giảm `< 0,94` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke49` / `OpenStroke58` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; 0 PyMuPDF). Toàn bộ khối mới tự viết thuần PyTorch, 0 PDF OCG layer (`no_layers=True`, `feature_drop=layer_stats`), đầu vào không mất thông tin (`ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`).
- **Hệ đặt tên hai nhánh phiên bản độc lập cùng khung v58 (tương thích ngược 100 % với mọi checkpoint `openstroke28..58`):**
  - `openstroke51-poly` … `openstroke58-poly` (bí danh `openstroke-poly`, tương thích cũ `openstroke51..58`): đối tượng đa giác / khối 2D (ống gió & phụ kiện HVAC, máng cáp ELC/ELV); nâng cấp tiếp theo đi nhánh `59-poly`, `60-poly`… độc lập.
  - `openstroke58-line` (bí danh `openstroke-line`): mạng ống / dây 1D đồng khung v58 (FIRE 3 lớp, PLUMBING, RC, dây điện ELC/ELV); nâng cấp tiếp theo đi nhánh `59-line`, `60-line`… độc lập.
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `OpenStroke49` (3 lớp, `E162`): `17.505.657`
  - `OpenStroke58-Poly` (1 lớp HVAC): `17.557.578`
  - **`OpenStroke58-Line` (3 lớp FIRE)**: **`17.584.418`** (**`+78.761` tham số = `+0,45 %`** so với `OpenStroke49`; bản nhị phân 1 lớp là `17.580.690` do tắt kênh `role_*`).
- **Khởi tạo bước 0 & bất biến:** kiểm chứng trực tiếp trên checkpoint thật `E162/fold0/best.pt` (**`762 / 762` trọng số khớp 1:1 không lệch kích thước**, **`max|diff| < 1e-5`**), chứng minh bất biến tiền cảnh trường hợp tệ nhất (**`main/branch` dao động `58,2 %` nhưng `P(pipe)` lệch chỉ `5,96e-8`**), bất biến 8 phép đối xứng + đảo chiều đường nét + `0,0` phụ thuộc layer PDF (`tests/test_os58_line.py` 9/9 pass). Các nhánh mới nhận `lr_scale = 2,0`.
- **Chi phí:**
  - Đo thực trên CPU (`N = 2.048` nét, `OMP_NUM_THREADS=1`): `OpenStroke49 = 780,8 ms`, **`OpenStroke58-Line = 789,5 ms`** (**`+8,7 ms` = `+1,1 %`**).
  - Dự kiến GPU (Colab A100 / L4 / RTX PRO 6000, `20` epoch, `steps=200`, `batch=4`): ~`90–110 phút` (chạy 1 lần cache `g5c1` ~`15 s` cho `153` trang).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo từ `E162/fold0/best.pt` (`OpenStroke49` FIRE 3 lớp), `20` epoch, tập dữ liệu đóng băng `fire_3cls_v5` (`109` train dương + `31` train âm + `13` val dương), preset `openstroke58-line`. Đánh giá đầy đủ cả raw nét (Val13 TTA ×8) lẫn hậu kỳ tuyến ống (`eval_fire_postproc_all.py`) trên **Train (`36` trang đối chứng / toàn Train) + Val (`13` trang) + Tập âm (`31` trang)**.

| Thước đo (FIRE 3 lớp, không đọc layer) | Mốc `E162` (`OpenStroke49`) | **Kỳ vọng `E174` (`OpenStroke58-Line`)** |
|---|---:|---:|
| Val13 raw **`pipe(1+2) F2`** (`P` / `R`, TTA ×8) | `0,957` (`P 0,958`, `R 0,957`) | **`≥ 0,965`** (**`R ≥ 0,970`**, `P ≥ 0,950`) |
| Val13 raw **`main F2` / `branch F2` / `macro_fg`** | `0,882 / 0,927 / 0,904` | **`≥ 0,915 / ≥ 0,940 / ≥ 0,928`** |
| Val13 raw `fitness` | `0,9246` | **`≥ 0,942`** |
| Sau hậu kỳ — **Train (`36p`)** `Line F2` / `main` / `branch` / `Fit typed` | `0,980 / 0,935 / 0,951 / 0,903` | **`≥ 0,982 / ≥ 0,950 / ≥ 0,960 / ≥ 0,915`** |
| Sau hậu kỳ — **Val13** **`Line F2`** (`P` / `R`) | `0,9514` (`P 0,9538`, `R 0,9508`) | **`≥ 0,965`** (**`R ≥ 0,968`**, `P ≥ 0,950`) |
| Sau hậu kỳ — **Val13** `main` / `branch` / `Fit typed` | `0,9285 / 0,9335 / 0,8670` | **`≥ 0,945 / ≥ 0,948 / ≥ 0,895`** |
| Sau hậu kỳ — **Val13 trang tệ nhất (`worst page Line F2`)** | `0,8286` | **`≥ 0,900`** (`0/13` trang hỏng) |
| **Tập Test âm (`31` trang không có hệ ống PCCC)** | `31 / 31` sạch (`0` nét thừa) | **`31 / 31` sạch** (`≤ 100 pt` tổng FP) |

- **Đạt H194:** Val13 raw `pipe F2 ≥ 0,965` với **`pipe R ≥ 0,970`** **VÀ** Val13 sau hậu kỳ `Line F2 ≥ 0,962` với `worst page ≥ 0,890` **VÀ** `main F2 raw ≥ 0,910` **VÀ** `31/31` trang âm sạch.
- **Bác bỏ:** Val13 raw `pipe R < 0,957` (không hơn `E162`), HOẶC `pipe F2 ≤ 0,957`, HOẶC Val13 sau hậu kỳ `Line F2 ≤ 0,952`, HOẶC `main F2 raw ≤ 0,882`, HOẶC có trang âm bị nổ FP `> 1.000 pt`.

## 5. Lệnh

Cài lại bản mới nhất từ `main` trên Colab (giữ nguyên thư mục dữ liệu `fire_3cls_v5` đã có trên VM, không cần tải lại dataset):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/fire3_v5/fire_3cls_v5 \
  model=openstroke58-line \
  weights=/content/drive/MyDrive/Train/OpenStroke49_FIRE/e162_os49_fire3_v52/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke58_FIRE \
  name=e174_os58_line_fire3_v5
```

Cần thấy trong log: `trains openstroke58-line ... (new: ..., line_refiner_v58, hier_line_loss)`, dòng augment có `restyle 0.75 (line) ... | neg_boxes 0.3 | neg_dims 0.35 | ribbon_aug 0.25`, các cột loss hiển thị đủ `bce`, `lovasz`, `pipe`, `role`, `pg`, `fgb`, `s1`, `aff`.

## 6. Kết quả thật

Đã chạy GPU (`E174`, `e174_os58_line_fire3_v52`, RTX PRO 6000, `20 ep / 2,05 h`, lưu ý chạy **từ đầu** `start new openstroke58-line` ở `lr0=0,0005` không nạp `weights=E162`, xem F306):

- **Val13 raw (TTA ×8):**
  - `best.pt` (ep 19 `@0,10`): `Pipe F2 = 0,9440` (`P 0,915`, `R 0,952`), `main = 0,872` (`P 0,912`, `R 0,863`), **`branch = 0,931`** (vượt `E162 0,927`), `macro = 0,902`, `fitness = 0,9186`; `@0,50`: `Pipe F2 = 0,9399` (`P 0,931`, `R 0,942`).
  - `last.pt` (ep 20 EMA `@0,15`): `Pipe F2 = 0,9431` (`P 0,918`, `R 0,949`), `main = 0,874`, `branch = 0,932`, `macro = 0,903`, `fitness = 0,9192`.
- **Sau hậu kỳ FIRE (`eval_fire_postproc_all.py @0,15`, Val13 — chưa chạy chấm full Train & 31 trang âm):**
  - `best.pt`: `Line F2 = 0,9339` (`P 0,9086`, `R 0,9405`), `main = 0,8739`, `branch = 0,9268`, `Fit typed = 0,8302`, **`worst page = 0,4864`**.
  - `last.pt`: `Line F2 = 0,9343` (`P 0,9106`, `R 0,9404`), `main = 0,8739`, `branch = 0,9273`, `Fit typed = 0,8290`, `worst page = 0,4815`.
- **Đánh giá giả thuyết H194:** **Bác bỏ ở điều kiện chạy từ đầu 20 ep** (`Pipe F2 0,944 < 0,957`, `worst page 0,486`), mặc dù `9/13` trang đạt `0,935–0,997`, `branch 0,932` vượt `E162` và `doc000162` giảm `-99,7 %` FP dim (`3.037 → 8 pt @0,30`). Giải phẫu trực tiếp (`F306`) chỉ rõ 4 nút thắt kiến trúc cần xử lý ở `OpenStroke59-Line` ([OPENSTROKE59_LINE.md](OPENSTROKE59_LINE.md)): (1) loang `l1_loo_p` `+4,76..+6,79` vào 37 thanh khung `doc000164` (`touch_TP=0`, `+10.561 pt` FP); (2) `PageGate` overfit `pg_loss=0,017` bắn `-2,86` đánh sập trang thưa `doc000162` (`R=0,449`); (3) pha loãng `p_tee` trên `doc000162 D100` (`deg=4.670`) và thiếu cứu cụm khác màu `lan_fp_0875_p003 MAIN` (`79` cạnh T tới TP); (4) `CongruentTemplateContext` gom 249 đoạn đứt nối tiếp (`kind & 2`, `t_cnt=268`) của `lan_jrp_0913` chung với bảng/dim nền.

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình FIRE 3 lớp chuẩn (`dims=(64,96,128,192,256)`, `stroke_classes=3`, `other / main / branch`, `N ≤ 65.536`). Toàn bộ `17.505.657` tham số của `OpenStroke49` được giữ nguyên 1:1 (`0` lệch shape khi nạp từ `E162`); phần nâng cấp `v51–v58-line` bổ sung **`+78.761` tham số (`+0,45 %`)**, trong đó riêng phần mới đặc thù `OpenStroke58-Line` (`img.proj_hi_tep` + `belief_refiner.role_*`) chỉ **`+7.758` tham số (`+0,044 %`)**.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke49` / `OpenStroke58`). Cam: mới / chuyên biệt cho 1D ở `v58-line`. Nét đứt: tín hiệu phụ / phân luồng gradient khi train.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer + aug neg_dims<br/>N × (47D + 16 điểm) + đồ thị g3 / g5c1 (dash ≤ 24pt + contact 2,5pt)"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV58Line · 11,53M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + cad_hi (/2, v49)<br/>+ proj_true_ep (/4) + proj_hi_tep (/2 đầu mút thật, mới)"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (_after_trunk · 21,6K)<br/>chặn đường dim & khung/bảng lặp đồng dạng"]
  GAT["GraphAttentionV51 ×4 (geo v49 16-pt T-junction + geo_l1 10D)<br/>+ StyleGlobalV49 (2-proto + PageGate) + LearnedCompBridgeV49 (FAGCN) + Diffusion"]
  SPLIT["directed_junction_geometry_v58_line (mới)<br/>v49 16-pt T-junction + tách kênh chan_a (cùng kiểu + dash kind&2) / chan_b / chan_t"]
  EP["Layer1EndpointBlock (21,8K)<br/>Kênh A cùng kiểu / Kênh B chéo kiểu"]
  Z0["Stage-1 head → z0 (B, N, C)<br/>+ stage1_logit_cal_loss 0,002·relu(|z0|−5)²"]
  AFF["Layer1AffinityNet (11,5K, 64 loại + aff_bg_pairs 3D mới)"]

  subgraph REF58L["LineBeliefRefinerV58 (mới · 12,8K, K=6 bước, 2 kênh tách bạch)"]
    direction TB
    MASK["Cân bằng 50/50 cửa sổ + che chuỗi 1D/nét đứt + gai mẫu lặp 8% + đảo vai trò 35%"]
    CH1["Kênh 1 b_pipe (6 bước): 2-End + Cross + T + EP-CC + L1 + tpl_step LOO"]
    CH2["Kênh 2 u_role (6 bước, +3,6K zero-init): gom q_t theo a_ij·p_pipe_j (5 kênh)"]
    REC["Tái dựng bất biến tiền cảnh: z_bg = z0[0], z_fg = z_bg + b_pipe + log_softmax(u_role)<br/>⇒ P(pipe) ≡ sigmoid(b_pipe) bất biến tuyệt đối trước mập mờ main/branch"]
    MASK --> CH1 & CH2
    CH1 -. "p_pipe_j" .-> CH2
    CH1 & CH2 --> REC
  end

  OUT[/"z_final (B, N, C) → hierarchical_line_loss (mới)<br/>0,65·L_pipe (sàn recall pw≥3,5) + 0,35·L_role (CE+Lovasz có điều kiện trên y>0)"/]

  IN --> EMB & RN & CAD & SPLIT & AFF
  EMB & CAD --> UNET --> TPL --> GAT --> EP --> Z0 --> MASK
  SPLIT -. "chan_a / chan_b / chan_t" .-> EP & CH1 & CH2
  AFF -. "a_ij" .-> CH1 & CH2
  IN -. "live_congruent_template_ids" .-> CH1
  REC --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,UNET,TPL,GAT,EP,Z0 own
  class CAD,SPLIT,AFF,MASK,CH1,CH2,REC,OUT newv
  class IN io
```

### Phần mới trên nền `OpenStroke49` (`E162`): hợp nhất cứu nét `v51–v58` + 2 kênh chuyên biệt 1D `v58-line`, `+78.761` tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `img.proj_true_ep_*` | Đọc FPN `/4` tại đầu mút thật khôi phục (`exact_endpoints_from_pts`), zero-init | `(B, N, 64)` | `4.160` |
| **`img.proj_hi_tep`** *(mới 1D v58-line)* | `Linear(64 → 64)` zero-init đọc bản đồ `/2` `cad_hi` tại đầu mút thật (giữ nguyên `proj_hi_ep` của v49 cho bước 0 trùng khít) | `(B, N, 64)` | **`4.160`** |
| `tpl_ctx` (`CongruentTemplateContext`) | Ngữ cảnh mẫu CAD lặp đồng dạng LOO mean/max + 6D span/rms_r ở `_after_trunk`, zero-init | `(B, N, 64)` | `21.632` |
| `gat.*.geo_l1_{b,v}` | Nhúng hình học kiểu nét `layer_1` 10D vào 4 tầng `GraphAttentionV51`, zero-init | `(E, 4)` / `(E, 64)` | `2.720` |
| `l1_ep_blk` (`Layer1EndpointBlock`) | Attention 2 đầu mút tách Kênh A cùng kiểu (`chan_a`, gồm dash `kind & 2`) & Kênh B chéo kiểu (`chan_b`), zero-init | `(B, N, 64)` | `21.766` |
| `l1_aff` (`Layer1AffinityNet`) | Mạng tương đồng hình thái 64 loại cạnh + sửa `aff_bg_pairs` hỗ trợ logit đa lớp 3D | `a_ij (E,)` | `11.533` |
| `belief_refiner` (Kênh 1 `b_pipe` + `tpl_step`) | Vòng lặp 6 bước tiền cảnh `b_pipe` + cân bằng gradient 50/50 + che chuỗi 1D + `tpl_step` (`3 → 64`, `256`), zero-init | `b_final (B, N)` | `9.192` |
| **`belief_refiner.role_{step,out}`** *(mới 1D v58-line)* | `LayerNorm(22) → Linear(22→48) → GELU → Linear(48→48) → GELU → Linear(48→2)` zero-init chia sẻ qua các lớp tiền cảnh `1..C-1` + tái dựng bất biến tiền cảnh | `u_logp (B, N, C-1)` | **`3.598`** |
| `hierarchical_line_loss` + `neg_dims` *(mới 1D v58-line)* | Loss phân cấp `0,65·L_pipe(pw≥3,5) + 0,35·L_role(y>0)` trực giao gradient + tổng hợp chuỗi dim & khung/bảng lặp khi train | scalar | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,50 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa từ `OpenStroke49` (`E162`) | `6,34M` (`6.338.745`) | `36,05 %` | tự viết (`openstroke49`) |
| **Phần nâng cấp `v51–v58-line`** *(riêng mới ở 1D v58-line: `7.758`)* | **`78.761`** | **`0,45 %`** | tự viết |
| **Tổng (`openstroke58-line`, 3 lớp FIRE)** | **`17,58M` (`17.584.418`)** | | `36,50 %` tự viết |
