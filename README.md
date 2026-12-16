# OpenStroke

Phân loại **từng nét vector** của một trang PDF bản vẽ CAD (**0 đọc tên PDF layer**, **0 import PyMuPDF**). Đầu vào là các lệnh vẽ vector của trang (hình học, màu, độ dày, nét đứt, fill); đầu ra là **xác suất của từng shape** (nhị phân hoặc `K` lớp tùy dữ liệu train), kèm **liên kết cặp nét cùng đối tượng (`same_obj`)** và nhóm đối tượng nếu checkpoint có đầu ra đó. Train, predict và đọc kết quả theo cùng kiểu với OpenOBB / YOLO.

- Model chỉ trả kết quả raw; dựng đối tượng từ các nét (polygon ống gió, tuyến ống và phụ kiện PCCC/cấp thoát nước...) là bước hậu kỳ riêng, không chạy trong `predict`.
- Ảnh cho nhánh ảnh do model tự vẽ lại từ vector: không cần file PDF hay ảnh trang khi suy luận.
- Không phụ thuộc Ultralytics, package không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD-3-Clause / Apache-2.0. Checkpoint giữa bản phát triển và bản đóng gói triển khai tương thích chéo hoàn toàn.
- Phiên bản hiện hành: **`v0.63.4`**.

---

## Kiến trúc tốt nhất hiện tại (khuyến nghị triển khai & huấn luyện)

Từ đời `58` trở đi, OpenStroke chia thành **hai nhánh phiên bản độc lập theo hình học bài toán** trên cùng khung thân ~`17,6M` tham số (`ResNet18-FPN` + `PTv3 U-Net` + `GATv51` + `StyleGlobal` + bộ tinh chỉnh 3 tầng hướng Object không phụ thuộc lớp):

| Bài toán / Bộ môn | Kiến trúc tốt nhất | Tham số | Ngưỡng & Hậu kỳ chuẩn | Kết quả chốt | Tài liệu |
|---|---|---:|---|---|---|
| **Khối đa giác 2D (`-poly`)** — **HVAC** (ống gió, cút, thu, chân rẽ, miệng gió, máng cáp 2D) | **`openstroke62-poly`** *(giữ thay cho `openstroke63-poly` nhờ vượt trội tổng quát OOD)* | `17.584.167` *(bỏ hoàn toàn đầu `6cls` cũ)* | **`@0,50`** + **`micro_2m`** (+ kéo chuỗi nét đứt `promote_dash_chains` khi có `same_obj`) | Toàn tập (`Train + Val`): **`POLY50 94,64%`** · Val (`TTA ×8`): **`94,64%` / `POLY75 93,97%`** · Test (OOD): **`0,0 pt`** nhiễu lưới miệng gió, `0` đối tượng nhiễu trên các bản vẽ đối chứng, bắt **`9/10`** tuyến ống nét đứt siêu nhỏ khi bật kéo chuỗi | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| **Mạng ống / dây 1D (`-line`)** — **FIRE 3 lớp** (`other / main / branch`) | **`openstroke63-line`** | `17.617.972` | **`@0,50`** + **`line_decoder`** *(hậu kỳ mạng ống 1D bản hợp nhất mới nhất)* | Toàn tập (`Train + Val`): **`Line F2 98,25%`** *(**`98,90%`** trên tập chuẩn rà soát thủ công toàn phần)* · Val (`TTA ×8`): **`95,16%`** *(**`97,41%`** trên tập chuẩn thủ công)* · Tập Test âm (`31` trang): **`31/31` sạch tuyệt đối (`0,0 pt`)** · Test (OOD): **`99,9%–100%`**, `0` nhiễu nền | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| **Mạng ống / dây 1D (`-line`)** — **PLUMBING**, **RC**, **ELC/ELV** | **`openstroke63-line`** *(khuyến nghị cho lần huấn luyện mới)* | `17.617.972` *(3 lớp)* / ~`17,61M` *(nhị phân)* | **`@0,50`** + **`line_decoder`** *(hậu kỳ hợp nhất mới nhất)* | Bộ dữ liệu mới chuẩn hóa đầy đủ nhãn đối tượng (`234` trang) đã sẵn sàng huấn luyện; trần hậu kỳ trên nét chuẩn đạt **`98,5%+`**; mốc nền cũ `openstroke49` đạt `77,5%` tuyến ống trên Val | [OPENSTROKE63](docs/OPENSTROKE63.md) · [OPENSTROKE49](docs/OPENSTROKE49.md) |

> **Lưu ý khi truyền `model=`:** bí danh `openstroke-poly` và `openstroke-line` trong code hiện vẫn trỏ tới `openstroke60-poly` / `openstroke60-line` để giữ tương thích script cũ. Khi huấn luyện mới, hãy truyền tường minh **`model=openstroke62-poly`** (HVAC / 2D) hoặc **`model=openstroke63-line`** (FIRE / PLUMBING / 1D).

### Sơ đồ kiến trúc 3 tầng hướng Object (`openstroke62-poly` & `openstroke63-line`)

```mermaid
flowchart TB
  IN["Đầu vào vector (0 PDF layer): N x (47 đặc trưng + 16 điểm) + đồ thị tiếp xúc g5"]
  RN["Nhánh ảnh mượn: ResNet18-FPN (11,17M, BSD-3-Clause) tự vẽ từ vector"]
  CAD["Nhánh ảnh CAD: cad_stem + cad_hi (/2) lấy mẫu dọc nét & đầu mút thật"]
  TRUNK["Tầng 1 — Thân hợp nhất: PTv3 U-Net + CongruentTemplate + GATv51 + StyleGlobal (PageGate trên -line) + L1Endpoint + L1Affinity"]
  S1["Đầu ra tầng 1: z0 (b_s1, u_s1) + ngữ cảnh cạnh thân (e_state, r_ext, r_geo_l1, aff_logit)"]
  REF_POLY["Tầng 2 (-poly v62): Layer1BeliefRefinerV60Poly (6 bước, tách kênh cùng/chéo kiểu nét, miễn mẫu lặp nét đứt)"]
  REF_LINE["Tầng 2 (-line v63): LineBeliefRefinerV63 (2 kênh bất biến P_pipe + v63_step chống nhấn chìm nút bậc cao)"]
  DASH["Cầu nối nét đứt GPU (-line v63, 0 tham số): gpu_same_style_dash_links thẳng hàng cùng bút ≤ 42 pt"]
  OBJ_POLY["Tầng 3 (-poly v62): UnifiedObjectRefinerV62 (25,7K, 0 đầu 6cls, cạnh kề loại-chính-nó + kéo cụm same_l1 + phản hồi 2 chiều)"]
  OBJ_LINE["Tầng 3 (-line v63): UnifiedObjectRefinerV63 (neo S1 p_s1≥0.50 + pull_cc≤2048 + ±6.0 + đồng thuận lớp cấp object bất biến P_pipe)"]
  OUT["Đầu ra raw: prob / cls_prob + liên kết same_obj (hậu kỳ chạy tách biệt ngoài predict)"]

  IN --> RN
  IN --> CAD
  IN --> TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  TRUNK --> S1
  S1 --> REF_POLY --> OBJ_POLY --> OUT
  S1 --> REF_LINE --> OBJ_LINE --> OUT
  CAD -.->|"hi_map (/2) tại trung điểm khe hở"| OBJ_POLY
  CAD -.->|"hi_map (/2) tại trung điểm khe hở"| OBJ_LINE
  S1 -.->|"ngữ cảnh cạnh thân + neo b_s1, u_s1"| OBJ_LINE
  IN -.->|"đầu mút + kiểu nét"| DASH -.->|"cạnh khe ≤ 42 pt"| OBJ_LINE
```

### Vì sao chọn `openstroke62-poly` cho HVAC và `openstroke63-line` cho FIRE / mạng ống 1D?

1. **`openstroke62-poly` là kiến trúc tốt nhất cho HVAC (khối đa giác 2D):**
   - **Bỏ hoàn toàn đầu phân loại cụm đặc thù HVAC (`GroupClsHead` / `6cls`) & `EdgeHeadV48` cũ** (tổng tham số giảm còn `17.584.167`, nhẹ hơn `-10.517` so với `openstroke60-poly`, không còn đồng bộ CPU `scipy` khi huấn luyện), thay bằng **`UnifiedObjectRefinerV62`** (`25.686` tham số, 100% không phụ thuộc lớp, 100% GPU): đọc trọn ngữ cảnh cạnh từ thân, tổng hợp cạnh kề loại-chính-nó (*leave-edge-out incident-edge context*), kéo thành phần liên thông đa bước cùng kiểu nét trên GPU, và tách nhánh khử nhiễu phụ để giữ đầu ra cuối sạch 100%.
   - **Lý do giữ `openstroke62-poly` thay vì thay bằng `openstroke63-poly`:** trên bài toán nhị phân 2D (`-poly`), phần mở rộng của `v63` chỉ là `+96` tham số. Dù bản `openstroke63-poly` nhỉnh nhẹ trên dữ liệu trong tập (`+0,30 pp` trên toàn tập `Train + Val`), việc fine-tune cộng dồn dài vòng làm sắc nét quá mức biên trong tập và **làm giảm khả năng tổng quát trên tập Test (OOD)** (tụt `12%–24%` recall trên bản vẽ mượn nét, giảm kết quả trên bản vẽ nét đứt siêu nhỏ khi bật kéo chuỗi và xuất hiện rò nhiễu nhẹ ở ngưỡng thấp trên bản vẽ lưới miệng gió). Vì tiêu chí chọn bản triển khai ưu tiên độ ổn định trên bản vẽ thực tế ngoài tập, **`openstroke62-poly`** tiếp tục là bản triển khai HVAC tốt nhất.

2. **`openstroke63-line` là kiến trúc tốt nhất cho FIRE 3 lớp & mạng ống 1D:**
   - Giải quyết dứt điểm 4 nút thắt của mạng ống 1D chỉ với **`+7.164` tham số (`+0,04%`, tổng `17.617.972`)**:
     1. **`LineBeliefRefinerV63.v63_step` (`+448`, khởi tạo 0) — chống nhấn chìm nút bậc cao:** bơm 6 kênh không pha loãng theo bậc (`p_tee_hiwt`, kênh giao T cùng kiểu nét, `log1p(deg_tee)`, neo tầng 1), khắc phục triệt để lỗi tầng 2 dìm các tuyến ống chính dài cắt qua hàng trăm đến hàng nghìn nét nền (recall ống chính ở nhóm có `200–999` láng giềng nền tăng **`84,1% → 96,4%` [`+12,4 pp`]**, nhóm `≥ 1.000` láng giềng đạt **`100,0%`**).
     2. **`UnifiedObjectRefinerV63` neo tầng 1 (`+96`):** mở cổng ứng viên bảo toàn các nét tầng 1 rất chắc (`p_s ≥ 0,08` hoặc `p_s1 ≥ 0,50`), nâng trần kéo cụm lên `2.048` nét, mở biên hiệu chỉnh `±6,0` và bổ sung khử nhiễu mô phỏng nhấn chìm tầng 2.
     3. **Đồng thuận lớp ở cấp Object (`obj_cls_head` `+5.672` + `bc_cls_mlp` `+948`):** chỉ kích hoạt ở bài toán đa lớp (`K ≥ 3`), tổng hợp đặc trưng toàn tuyến đa nét để sửa lẫn `main ↔ branch` với độ lệch tổng bằng 0 — **bất biến toán học tuyệt đối với xác suất tiền cảnh `P(pipe)` (`< 1e-5`)**.
     4. **`gpu_same_style_dash_links` (`0` tham số, `0` đồng bộ GPU→CPU):** cầu nối gạch đứt thẳng hàng cùng kiểu nét tới **`42 pt`** (đối xứng 8 chiều `D_4`), vượt giới hạn `24 pt` của đồ thị cơ sở để nối trọn tuyến ống nét đứt khoảng cách lớn và chữ chèn ngang dọc tuyến.
   - Kết quả: thay thế hoàn toàn mốc `openstroke61-line` cũ làm bản triển khai FIRE tốt nhất — lập kỷ lục trên toàn tập `Train + Val`, triệt tiêu hoàn toàn nhiễu trên tập Test âm xuống **`31/31` sạch tuyệt đối (`0,0 pt`)**, và giữ độ chính xác `99,9%–100%` trên tập Test (OOD).

---

## Kết quả

Các chỉ số đánh giá tách bạch hai tầng để phản ánh đúng chất lượng tổng quát trên dữ liệu thực tế:

- **F2 nét (raw model):** chấm trực tiếp xác suất từng nét do model dự đoán trên **tập Val** (tách độc lập theo tài liệu PDF, không trùng dự án với tập Train), ưu tiên Recall (F2 theo chiều dài nét).
- **Đối tượng sau hậu kỳ (`POLY50` / `POLY75` với HVAC; `Line F2` / `main` / `branch` / phụ kiện với FIRE):** chấm đối tượng hoàn chỉnh trên đủ **tập Train**, **tập Val**, **toàn tập (`Train + Val`)**, **tập Test âm** và **tập Test (OOD — bản vẽ thực tế ngoài tập huấn luyện)**.

### 1. HVAC (không đọc layer — đánh giá đủ `Train + Val + Test (OOD)`)

#### Kết quả tổng quát của bản khuyến nghị: `openstroke62-poly` + hậu kỳ `micro_2m @0,50`

| Phạm vi đánh giá | Tập dữ liệu | F2 nét raw | Đối tượng `POLY50` (`P` / `R`) | `POLY75` | Tóm tắt chất lượng |
|---|---|---:|---|---:|---|
| **End-to-end (`micro_2m @0,50`)** | **Tập Train** (`188` trang, `TTA ×1`) | — | **`94,65%`** | — | Đánh giá trực tiếp toàn bộ tập huấn luyện (`0/188` trang sập) |
| **End-to-end (`micro_2m @0,50`)** | **Tập Val** (`13` trang, `TTA ×1` / **`TTA ×8`**) | `95,6%` *(TTA ×8)* | `94,50%` / **`94,64%`** (`P 91,36%`, `R 95,50%`) | **`93,97%`** | `13/13` trang đạt `≥ 90,0%` (`trang tệ nhất 89,99%`, trung bình `22,4` FP/trang); theo lớp: Cút cong `98,6%`, Chân rẽ `97,3%`, Thu lệch tâm `94,1%`, Ống thẳng `93,4%`, Thu đồng tâm `92,2%` |
| **End-to-end (`micro_2m @0,50`)** | **Toàn tập `Train + Val`** (`201` trang, `TTA ×1`) | — | **`94,64%`** | — | **`0/201` trang sập**, trung bình `41,7` FP/trang, trang tệ nhất `75,2%` |
| **Thuần model `decode_objects_v61`** | **Tập Val** (`13` trang, `TTA ×8`, không hậu kỳ đa giác, không đầu `6cls`) | `95,6%` | **`IoU50 92,49%`** | **`IoU75 78,04%`** | Độ hoàn chỉnh đa giác `FULL95 71,08%`; số cụm gộp quá tay ở ngã bích dày thấp nhất mọi phiên bản |
| **End-to-end trên Test (OOD)** | **Tập Test (OOD)** (`8` bản vẽ thực tế ngoài tập, `@0,50`) | — | **`0,0 pt`** nhiễu lưới miệng gió (cả `@0,50` & `@0,35`); **`0`** đối tượng nhiễu trên 4 bản vẽ đối chứng | — | Dẫn đầu recall trên bản vẽ mượn nét (`59 / 72` đối tượng trên hai mặt bằng đối chứng); trên bản vẽ vi-nét đứt `0,36 pt` tăng từ `4/10` (raw) lên **`9/10` tuyến ống** khi bật kéo chuỗi `promote_dash_chains` (`0,00%` ảnh hưởng xấu trên toàn tập `Train + Val` & các bản vẽ OOD còn lại) |

#### Đối chứng tiến hóa các phiên bản HVAC

*Nhóm trên chấm theo chuẩn mới nhất (`micro_2m @0,50` trên bộ nhãn đã xác minh toàn phần); các mốc lịch sử bên dưới giữ nguyên số đo theo bộ hậu kỳ đa giác trước đó để tiện đối chứng.*

| Kiến trúc | F2 nét raw (Val, `TTA ×8`) | Val `POLY50` / `POLY75` | Toàn tập `Train + Val` (`TTA ×1`) | Đánh giá tổng quát trên tập Test (OOD) | Tài liệu |
|---|---:|---:|---:|---|---|
| **`openstroke62-poly`** *(khuyến nghị triển khai)* | `95,6%` | **`94,64%`** / `93,97%` | **`94,64%`** (`0/201` sập) | **Tốt nhất về tổng quát OOD:** `0,0 pt` nhiễu lưới miệng gió (cả `@0,50` & `@0,35`), cao nhất trên bản vẽ mượn nét & nét đứt siêu nhỏ (+kéo chuỗi `9/10`), `0` nhiễu trên các bản đối chứng | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke63-poly` *(+96 tham số)* | **`95,76%`** | **`94,68%`** / **`94,00%`** | **`94,94%`** (`0/201` sập) | **Không thay `openstroke62-poly`:** nhỉnh nhẹ trong tập nhưng tụt `12%–24%` trên bản vẽ mượn nét, kém hơn trên nét đứt siêu nhỏ (`8/10`) và rò `123 pt` ở ngưỡng nhạy `@0,35` | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke61-poly` *(0 đầu `6cls`)* | `95,7%` | `94,47%` | — | Sạch nhiễu OOD (`0 pt` lưới miệng gió, `0` đối tượng nhiễu); chất lượng tách cụm thuần model kém hơn `openstroke62-poly` | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-poly` *(còn đầu `6cls`)* | `95,7%` | `94,56%` | `93,21%` *(hậu kỳ cũ)* | Triệt sạch nhiễu lưới miệng gió; còn lọt nhẹ `1` đối tượng nhiễu trên một bản vẽ OOD mật độ cao | [OPENSTROKE60_POLY](docs/OPENSTROKE60_POLY.md) |
| `openstroke59-poly` | `95,8%` | `93,31%` / `92,51%` *(hậu kỳ cũ)* | `93,13%` *(hậu kỳ cũ)* | Giảm FP trên tập Val nhưng bị rò nhiễu trên lưới miệng gió ở bản vẽ OOD | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) |
| `openstroke58-poly` *(mốc cũ)* | `95,3%` | `91,75%` / `90,38%` *(hậu kỳ cũ)* | — | Mốc tổng quát cũ trước khi chuyển sang kiến trúc hướng Object | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) |
| `openstroke57-poly` / `51-poly` / `48` | `95,7%` / `95,4%` / `94,9%` | `92,16%` / `91,81%` / `90,66%` *(hậu kỳ cũ)* | — | Các mốc nền xây dựng nhánh `-poly` từ đầu vào không mất thông tin đến bộ tinh chỉnh tách kênh | [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) · [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) · [OPENSTROKE48](docs/OPENSTROKE48.md) |

### 2. FIRE 3 lớp (`other` / `main` / `branch`, không đọc layer — đánh giá đủ `Train + Val + Test âm + Test (OOD)`)

Đánh giá bằng cùng bộ hậu kỳ mạng ống 1D hợp nhất mới nhất (`openstroke/line_decoder.py @0,50`) trên **tập Train** (`121` trang dương), **tập Val** (`13` trang giữ ngoài theo tài liệu PDF), **toàn tập (`Train + Val`)** (`134` trang dương), **tập Test âm** (`31` trang không chứa hệ ống PCCC) và **tập Test (OOD)**.

#### Kết quả tổng quát của bản khuyến nghị: `openstroke63-line`

| Phạm vi đánh giá (`@0,50`) | F2 nét raw (`Toàn ống / Chính / Nhánh`) | Tuyến ống sau hậu kỳ (`Toàn bộ / Chính / Nhánh`) | Phụ kiện (`Vị trí / Đúng loại`) | Tóm tắt chất lượng |
|---|---:|---:|---:|---|
| **Tập Val** (`13` trang, `TTA ×8`) | **`95,87%`** `@0,50` (`96,18% / 90,9% / 93,7%` ở ngưỡng nhạy) | **`95,16% / 85,92% / 93,70%`** (`Chính P 97,7%`) | `87,31% / 85,65%` | `0/13` trang sập (`trang tệ nhất 79,81%`); khôi phục `100%` ống chính trên trang mật độ nền dày đặc và triệt gần như tuyệt đối lưới trục nền |
| **Tập Train** (`121` trang dương, `TTA ×1`) | — | **`98,47% / 94,98% / 96,75%`** (`macro 95,86%`) | **`94,11% / 91,91%`** | Kỷ lục toàn hệ thống (`0/121` trang sập, trang tệ nhất `86,34%`) |
| **Toàn tập `Train + Val`** (`134` trang dương, `TTA ×1`) | — | **`98,25% / 94,41% / 96,54%`** (`macro 95,48%`) | **`93,59% / 91,42%`** | **`0/134` trang sập**; recall ống chính trên nhóm `200–999` láng giềng nền đạt **`96,4%` (`+12,4 pp`)**, nhóm `≥ 1.000` đạt **`100,0%`** |
| **Tập Test âm** (`31` trang không có PCCC) | **`31 / 31` sạch (`0,0 pt`)** | **`31 / 31` sạch (`0,0 pt`)** | — | Sạch tuyệt đối cả raw lẫn sau hậu kỳ ở cả ngưỡng chuẩn `@0,50` lẫn ngưỡng nhạy `@0,20` |
| **Tập Test (OOD)** *(bản vẽ thực tế ngoài tập)* | **`100,0%`** trên ống chính nét đứt khe dài (`31,8 pt`) | **`99,9%`** (nét đứt khe dài) · **`99,1%` chính / `100%` nhánh** (mặt bằng `87k` nét) | — | **`0` nhiễu nền** trên bản vẽ mặt bằng mật độ cao; đạt **`99,34%`** tuyến ống trên ca ống song song mật độ sát |
| **Đánh giá lại trên tập chuẩn tinh chỉnh thủ công toàn phần** *(chưa train lại, `TTA ×1 @0,50`)* | **Val: `97,62% / 91,65% / 96,91%`** (`+1,80 pp`) | **Val: `97,41% / 87,58% / 96,94%`** · **Toàn tập: `98,90%`** | — | Toàn bộ `165/165` trang đã được rà soát và tinh chỉnh trực quan 100%; sẵn sàng cho vòng huấn luyện kế tiếp trên kiến trúc `openstroke63-line` |

#### Đối chứng các đời kiến trúc FIRE 3 lớp (cùng hậu kỳ hợp nhất `@0,50`)

| Kiến trúc | Raw Val (`@0,50` / đỉnh `TTA ×8`) | Val sau hậu kỳ (`Toàn bộ / Chính / Tệ nhất`) | Toàn tập `Train + Val` (`Toàn bộ / Chính / Phụ kiện đúng loại`) | Tập Test âm (`31` trang) | Tập Test (OOD) | Tài liệu |
|---|---:|---:|---:|---|---|---|
| **`openstroke63-line`** *(khuyến nghị triển khai)* | **`95,87%`** / `96,18%` | **`95,16%`** / `85,92%` / `79,81%` | **`98,25% / 94,41% / 91,42%`** (`0/134` sập) | **`31 / 31` (`0,0 pt` cả `@0,50` & `@0,20`)** | **`99,9%–100%`**, `0` nhiễu nền | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke62-line` | `92,11%` / `95,53%` | `93,75%` / `84,25%` / `41,04%` *(sập ca nút bậc cao)* | `97,97% / 93,13% / 91,37%` | `31 / 31` (`0,0 pt`) | `98,0%–100%` | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke61-line` *(bản cũ)* | `95,81%` / **`96,42%`** | `95,13%` / `86,49%` / `81,23%` | `97,98%` *(Train, hậu kỳ trước)* | `28 / 31` (**`7.897 pt` nhiễu**) | `99,8%–99,9%` | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-line` | `95,44%` / `95,76%` | `95,25%` / `85,55%` / `79,66%` | `97,93% / 92,78% / 91,32%` | `30 / 31` (`13 pt`) | Kém trên ống nét đứt khe dài (chưa có tăng cường nét đứt) | [OPENSTROKE60_LINE](docs/OPENSTROKE60_LINE.md) |
| `openstroke59-line` / `58-line` | `95,3%` / `94,4%` | `94,15%` / `93,39%` *(hậu kỳ trước)* | — | — | — | [OPENSTROKE59_LINE](docs/OPENSTROKE59_LINE.md) · [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| `openstroke49` *(mốc nền cũ)* | `95,7%` | `95,2% / 93,0% / 82,9%` *(hậu kỳ trước)* | Train đối chứng `98,0%` *(hậu kỳ trước)* | `31 / 31` sạch | — | [OPENSTROKE49](docs/OPENSTROKE49.md) |

### 3. PLUMBING (cấp thoát nước, không đọc layer)

| Trạng thái | Quy mô dữ liệu | F2 nét raw (Val) | Tuyến ống / Phụ kiện sau hậu kỳ | Trần hậu kỳ trên nét chuẩn | Kiến trúc khuyến nghị | Tài liệu |
|---|---|---:|---:|---:|---|---|
| **Sẵn sàng huấn luyện bản mới** | `234` trang (`195` Train gồm `170` dương / `25` âm; `39` Val gồm `33` dương / `6` âm; `100%` trang dương đã chuẩn hóa nhãn đối tượng) | *Chưa chạy GPU trên bộ dữ liệu mới* | Bộ hậu kỳ hợp nhất mới nhất giảm `-61%` vỡ vụn bậc-2 và `-71%` phụ kiện lệch đầu ống | **`98,5%+`** | **`openstroke63-line`** | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| Mốc nền cũ (`openstroke49`) | `39` trang Val giữ ngoài | `74,8%` | `77,5%` / `47,4%` | `98,5%` | `openstroke49` | [OPENSTROKE49](docs/OPENSTROKE49.md) |

---

## Cài đặt

**Máy có GPU NVIDIA:**

```bash
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -U "openstroke[torch] @ git+https://github.com/Nguyenchitrai62/OpenStroke.git"
```

**Máy chỉ có CPU:**

```bash
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -U "openstroke[torch] @ git+https://github.com/Nguyenchitrai62/OpenStroke.git"
```

**Chỉ tiền xử lý / hậu kỳ, không cần PyTorch** (ví dụ worker gọi model qua HTTP):

```bash
pip install -U "openstroke @ git+https://github.com/Nguyenchitrai62/OpenStroke.git"
```

- Python ≥ 3.10. GPU RTX 50xx / Blackwell: đổi `cu126` thành `cu130`. Chạy lại đúng lệnh để cập nhật.
- Model tự chạy trên GPU nếu có. GPU mà bản PyTorch đang cài không hỗ trợ thì tự chuyển sang CPU kèm cảnh báo.
- Tùy chọn: `openstroke[dev]` (pytest), `openstroke[app]` (app xem & thử model), `openstroke[baseline]` (LightGBM).

## Đầu vào

Một trang = một dict JSON (đọc được `.json`, `.json.gz` hoặc dict trong bộ nhớ). Model chỉ đọc `payload["shapes"]`:

```python
payload = {
    "shapes": [
        {"items": [["l", [x0, y0], [x1, y1]], ["c", p0, p1, p2, p3]],   # l đoạn thẳng, c bezier bậc 3, re chữ nhật, qu tứ giác
         "type": "s", "color": [0, 0, 0], "fill": None, "width": 0.35,
         "dashes": "[] 0", "closePath": False, "seqno": 1532},
    ],
    "document_metadata": {"page_width": 2384.0, "page_height": 1684.0},
}
```

- Tọa độ tính bằng pt, gốc ở góc trên bên trái của trang đã xoay theo `/Rotate`.
- Một shape là một đơn vị nhãn: không tách hay gộp shape trước khi đưa vào.
- Tên layer không được đọc (toàn bộ các model từ `openstroke28` trở đi train và suy luận hoàn toàn không dùng PDF layer).

## Train

Train trên GPU, cú pháp `key=value` giống YOLO / OpenOBB (có sẵn notebook mẫu tại [colab/OpenStroke_train.ipynb](colab/OpenStroke_train.ipynb)):

```bash
# HVAC / khối đa giác 2D (kiến trúc khuyến nghị: openstroke62-poly)
openstroke train data=datasets/hvac_data model=openstroke62-poly epochs=15 name=hvac_v62

# FIRE 3 lớp / mạng ống 1D (kiến trúc khuyến nghị: openstroke63-line)
openstroke train data=datasets/line_data model=openstroke63-line epochs=15 name=line_v63

# Xuất điểm raw + liên kết same_obj cho toàn bộ tập Train + Val để chấm hậu kỳ
openstroke scores model=runs/line_v63/fold0/best.pt data=datasets/line_data split=all tta=1 viewer=true
```

- `data=`: thư mục dataset gồm mỗi trang một file `.npz` (shape + nhãn, tùy chọn nhãn nhóm đối tượng `oinst`), `folds.json` (chia Train / Val theo PDF) và `manifest.json` (tên lớp). Số lớp đầu ra tự lấy từ dataset.
- `model=<tên kiến trúc>`: dùng tường minh **`openstroke62-poly`** (2D đa giác) hoặc **`openstroke63-line`** (1D mạng ống/dây); hỗ trợ đầy đủ mọi kiến trúc cũ `openstroke28` … `openstroke63-poly` / `openstroke63-line`.
- `weights=<file.pt>` (hoặc `model=<file.pt>`): warm-start / fine-tune; khi nạp từ `last.pt` tự ưu tiên trọng số EMA (`ck["ema"]["module"]`). Các nhánh mới của `v61/v62/v63` khởi tạo bằng `0` đảm bảo khớp bước 0 (`max|diff| < 1e-5`).
- Khung train kiểu YOLO: EMA, warmup + cosine LR, AMP, resume, patience, `results.csv` / `results.png`, tự tạo `best_deploy.pt` / `last_deploy.pt` (EMA, fp16, ~35 MB) và in bảng tốc độ deploy với `compile` tắt/bật ở cuối log.
- `steps=auto` (mặc định): một epoch = một lượt phủ hết các trang Train (số cửa sổ cần để phủ mọi trang ÷ batch, giới hạn `50–2000`), nên dataset lớn tự train lâu hơn với cùng số epoch; warmup, `patience`, EMA và lịch LR co giãn theo. Cách chọn trang và cửa sổ không đổi. Ghi `steps=<số>` (ví dụ `steps=200`) để cố định như cũ; khi warm-start, `steps` không thừa hưởng từ checkpoint.
- `scores=true` (mặc định tắt): train xong mỗi fold tự chấm `best.pt` trên toàn bộ trang của dataset (`split=all`, `TTA ×1`, dùng lại `data` và `cache` của lệnh train) → `<fold>/all_scores.npz`, giống hệt file của lệnh `openstroke scores`. Lệnh `openstroke scores` vẫn giữ để chấm lại checkpoint khác.
- Checkpoint (`last.pt`, `best.pt`, `epochs/*`) được chụp sang CPU rồi ghi ở luồng nền, GPU không phải chờ ổ đĩa / Drive; đặt `OPENSTROKE_ASYNC_SAVE=0` để ghi đồng bộ như cũ.
- Hồ sơ hiệu năng GPU tùy chọn khi tối ưu train: đặt `OPENSTROKE_PROFILE_STEPS=N` để đo thời gian từng bước và top phép toán GPU nặng nhất (mặc định tắt).

## Suy luận & Hậu kỳ triển khai

```python
from openstroke import OpenStroke

model = OpenStroke("best_deploy.pt")      # nạp một lần: tự gộp Conv + BN, AMP và channels_last trên GPU
model.warmup()                            # tùy chọn, làm ấm một lần khi service khởi động
for r in model.predict(payload):          # dict, file .json / .json.gz, thư mục, glob hoặc list
    r.prob          # (N,) xác suất từng shape theo đúng thứ tự payload["shapes"]
    r.cls_prob      # (N, K) xác suất từng lớp (vd: other/main/branch), hoặc None với model nhị phân
    r.class_names   # tên lớp lưu trong checkpoint
    r.valid         # (N,) shape có hình học được chấm (shape rỗng = False)
    r.threshold     # ngưỡng tham khảo lưu trong checkpoint (không tự cắt vào r.prob; triển khai chuẩn dùng @0,50)
    r.edges         # (cặp nét (E, 2), xác suất (E,)) liên kết same_obj từ v61/v62/v63, hoặc None
    r.groups        # nhóm cụm object (nếu model có group_head), hoặc None
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    r.to_dict(compact=True)                # dict gọn để trả qua HTTP; Results.from_dict(...) để đọc lại
```

```bash
openstroke predict model=best_deploy.pt source=pages/ save=true      # lưu .npz raw mỗi trang
openstroke strip model=runs/run1/fold0/best.pt half=true             # file giao đi gọn (fp16, bỏ tham số train)
openstroke profile model=best_deploy.pt source=page.json.gz          # đo thời gian từng bước trên máy deploy
```

- Nhiều trang tốn ít RAM: `model.predict("pages/", stream=True)`.
- Chỉ cần xác suất nét (nhẹ response HTTP, đủ chạy hậu kỳ mặc định `micro_2m` & `line_decoder`): `include_groups=False, include_edges=False`.
- Endpoint HTTP tham chiếu: `python -m openstroke.endpoint best_deploy.pt` (từ `v0.62+`, tự dựng `group_objects` tương thích schema cũ từ liên kết `same_obj` của `OpenStroke61/62/63` khi cần).
- **Hậu kỳ tách biệt & xuất sang module sản phẩm (0 PyTorch):**
  - **HVAC (`openstroke/hvac_micro.py`, `obj_groups.py`):** engine **`micro_2m @0,50`** + bước kéo chuỗi nét đứt siêu nhỏ **`promote_dash_chains`** (khi bật `include_edges=True`). Xuất gói độc lập bằng `python tools/export_duct_post.py --profile duct`.
  - **FIRE / PLUMBING (`openstroke/line_decoder.py`):** bộ giải mã mạng ống 1D hợp nhất **`decode_fire_network @0,50`** (tách ống song song, giao điểm CAD chuẩn, khử vỡ vụn bậc-2, nắn lớp tôn trọng độ tin cậy model). Xuất gói độc lập bằng `python tools/export_duct_post.py --profile fire`.

## Tốc độ và `compile`

`compile=True` (hoặc biến môi trường `OPENSTROKE_COMPILE=1`; mặc định tắt, như OpenOBB) chạy `torch.compile` cho nhánh ảnh. Từ **`v0.63.4`**, chế độ biên dịch hỗ trợ đầy đủ mọi kiến trúc **`openstroke51-poly` trở lên** và **`openstroke58-line` trở lên** (bao gồm `openstroke62-poly` và `openstroke63-line`). Kết quả giữ nguyên; lần gọi đầu mất 1–3 phút để biên dịch nên chỉ hợp với tiến trình chạy lâu như server.

```python
model = OpenStroke("best_deploy.pt", compile=True)
```

| Máy | `compile=True` |
|---|---|
| GPU NVIDIA sm_70 trở lên (V100, T4, RTX 20xx+, A100, L4, Blackwell...) | Chạy |
| GPU cũ hơn sm_70 | Bỏ qua kèm cảnh báo (Triton cần sm_70+), chạy bản thường |
| CPU | Bỏ qua kèm cảnh báo, chạy bản thường |

**Trên GPU:** cuối mỗi lần `openstroke train`, trainer tự nạp `best_deploy.pt`, chạy các trang val với compile tắt rồi bật và ghi vào log + `result.json` (`deploy_speed`).

**Trên CPU** (compile tắt, TTA ×1, torch 2.14.1+cpu, Intel Core thế hệ 13/14, 10 luồng, Windows 11; trang A1 2384 × 1684 pt):

| Trang | Shape | Mỗi trang | Tiền xử lý | Model | Hậu xử lý raw |
|---|---:|---:|---:|---:|---:|
| Nhỏ | 8.965 | **1,0 s** | 0,12 s | 0,87 s | 0,01 s |
| Lớn | 338.458 | **32,8 s** | 2,3 s | 30,0 s | 0,5 s |

Đo lại trực tiếp trên máy của bạn:

```bash
python tools/bench_cpu_compile.py --model best_deploy.pt --pages small.json.gz large.json.gz --repeat 3
```

## Các kiến trúc

| `model=` | Kiến trúc | Tài liệu |
|---|---|---|
| **`openstroke63-line`** *(khuyến nghị FIRE / PLUMBING / 1D)* | `openstroke62-line` + `v63_step` chống nhấn chìm nút bậc cao + `UnifiedObjectRefinerV63` neo tầng 1 (`max_pull_cc=2048`, `±6,0`) + đồng thuận lớp cấp object bất biến `P(pipe)` (`obj_cls_head` + `bc_cls_mlp`) + cầu nối nét đứt thẳng hàng GPU `≤ 42 pt` (`0` tham số) | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke63-poly` | `openstroke62-poly` + `bc_s1_proj` (`+96` tham số), neo tầng 1 `p_s1 ≥ 0,50`, `max_pull_cc=2048`, `±6,0` (nhỉnh nhẹ trong tập nhưng kém tổng quát OOD hơn `openstroke62-poly` trên HVAC) | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| **`openstroke62-poly`** *(khuyến nghị HVAC / 2D)* | `openstroke61-poly` (`0` đầu `6cls`, `17,58M`) + `UnifiedObjectRefinerV62` nhận đủ ngữ cảnh cạnh thân (`e_state`, `r_ext`, `r_geo_l1`, `aff_logit`) + tổng hợp cạnh kề loại-chính-nó + kéo cụm đa bước `same_l1` GPU + đầu ra sạch kèm nhánh khử nhiễu phụ | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke62-line` | `openstroke61-line` + `UnifiedObjectRefinerV62` (đầu ra sạch giúp đạt `31/31` sạch trên tập Test âm, nâng cấp tiếp lên `openstroke63-line`) | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke61-poly` · `openstroke61-line` | Kiến trúc hướng Object không phụ thuộc lớp (`UnifiedObjectRefinerV61`, bỏ hoàn toàn `GroupClsHead` ở `-poly`, học `same_obj` đọc `cad_hi /2` tại khe hở + phản hồi 2 chiều Object → Stroke) | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-poly` *(bí danh `openstroke-poly`)* | `openstroke59-poly` + hạt giống chuỗi nét đứt trực tiếp + 2 cổng miễn mẫu lặp trơn + `l1_affinity` phân tầng tỉ lệ độ dài & chống loang chéo kiểu nét | [OPENSTROKE60_POLY](docs/OPENSTROKE60_POLY.md) |
| `openstroke60-line` *(bí danh `openstroke-line`)* | `openstroke59-line` (`+0` tham số) + cân bằng phân tầng affinity chéo kiểu nét + trần log-odds đa lớp thật + tăng cường lưới trục kết cấu | [OPENSTROKE60_LINE](docs/OPENSTROKE60_LINE.md) |
| `openstroke59-poly` · `openstroke59-line` | Bảo vệ chuỗi nét đứt thẳng hàng (`-poly`) và 7 kênh hỗ trợ cấu trúc giao T/nhánh đứt + bảo vệ `PageGate` (`-line`) | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) · [OPENSTROKE59_LINE](docs/OPENSTROKE59_LINE.md) |
| `openstroke58-poly` · `openstroke58-line` | Khung thân hợp nhất `v58`: tách kênh cùng/chéo kiểu nét, cân bằng gradient (`-poly`) và bộ tinh chỉnh 2 kênh bảo vệ `P(pipe)` + loss phân cấp (`-line`) | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) · [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| `openstroke51-poly` … `openstroke57-poly` | Chuỗi nâng cấp nhánh 2D: đầu mút thật, `GATv51`, `Layer1AffinityNet`, belief refiner lặp 6 bước, kênh chạm gần, loss đủ cạnh đối tượng, `CongruentTemplateContext`, `cad_hi /2` | [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) … [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) |
| `openstroke49` · `openstroke50` | `openstroke48` + nút giao T polyline + `cad_hi /2` + `PageGate` + cầu CC; `v50` thêm đầu vào không mất thông tin & tăng cường ống dải tam giác | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` | `v46` + Conv1D đường cong 2 chiều + lấy mẫu ảnh 2 đầu mút + GATv2 cạnh có hướng 32D + ngữ cảnh kiểu nét/toàn trang + lan truyền CC & APPNP | [OPENSTROKE48](docs/OPENSTROKE48.md) |
| `openstroke46` · `openstroke47` | Khung thống nhất cho mọi bộ dữ liệu (đồ thị nối 18D, GAT theo kiểu nét, nhánh ảnh CAD 3 kênh); `v47` là preset FIRE 3 lớp | [OPENSTROKE46](docs/OPENSTROKE46.md) · [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke28` … `openstroke45` | Các mốc nền từ `PTv3 U-Net + ResNet18-FPN` không dùng layer (`v28`) đến `rel_attn`, `edge_head`, `group_head`, nhánh ảnh CAD 2048 px (`v44–v45`) | [OPENSTROKE28](docs/OPENSTROKE28.md) … [OPENSTROKE45](docs/OPENSTROKE45.md) |

Mỗi thẻ trong `docs/` ghi đầy đủ bằng chứng, giả thuyết, kiến trúc theo lớp, lệnh train và kết quả chi tiết của phiên bản đó. Sổ cái thí nghiệm tổng hợp nằm tại [research/LEDGER.md](research/LEDGER.md).

## Test

Chạy trên CPU với dữ liệu tổng hợp, không cần GPU:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```

## Cấu trúc repo

| Thư mục / Tệp | Nội dung |
|---|---|
| `openstroke/` | Thư viện cốt lõi: `infer.py` (`OpenStroke`), `results.py`, `endpoint.py`, `models/` (`openstroke28` … `openstroke63`), `engine/` (train), `score_all.py`, `strip.py`, `cli.py` |
| `openstroke/hvac_micro.py`, `hvac_faces.py`, `obj_groups.py`, `line_decoder.py` | Hậu kỳ tùy chọn (0 PyTorch) dựng đa giác HVAC (`micro_2m` + `promote_dash_chains`) và mạng tuyến/phụ kiện 1D — tách biệt khỏi `predict` |
| `tests/` | Bộ kiểm thử hồi quy chạy CPU (`pytest -q tests`) |
| `docs/` | Thẻ kiến trúc từng phiên bản (`OPENSTROKE1.md` … `OPENSTROKE63.md`) & chuẩn đánh giá |
| `colab/` | Notebook huấn luyện GPU mẫu (`OpenStroke_train.ipynb`) |
| `tools/` | Script tạo dữ liệu, đánh giá OOD/hậu kỳ, đo tốc độ, xuất gói hậu kỳ triển khai (`export_duct_post.py`) |
| `app/` | Ứng dụng xem & kiểm thử model trực quan (nét, object raw của model, kết quả hậu kỳ) |

## License

Proprietary, xem [LICENSE](LICENSE). Thành phần bên thứ ba (MIT, BSD-3-Clause, Apache-2.0): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
