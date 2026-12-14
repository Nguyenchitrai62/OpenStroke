# OpenStroke

Thư viện phân loại nét vector từ lệnh vẽ PDF bản vẽ CAD (**0 đọc tên PDF layer**, **0 import PyMuPDF**). Đầu vào là **lệnh vẽ vector của một trang** (`split_countfire` JSON: hình học, màu, độ dày, nét đứt, fill); đầu ra là **kết quả raw: xác suất từng shape** (nhị phân hoặc `K` lớp tùy dữ liệu train), kèm **liên kết cặp nét cùng đối tượng (`same_obj`)** và nhóm đối tượng nếu checkpoint có đầu ra đó.

**Thiết kế tách biệt cho triển khai dịch vụ (giống OpenOBB):**
- **Không cần truyền hệ (`mode`) khi suy luận:** model đọc thuần lệnh vẽ vector; loại nét cần bóc hoàn toàn do dữ liệu huấn luyện quyết định (HVAC, FIRE, PLUMBING, RC, ELC/ELV hay bộ dữ liệu tuỳ biến đều dùng chung một API).
- **Trả kết quả raw, hậu kỳ tách thành module riêng:** `OpenStroke.predict(...)` chỉ nạp model, suy luận và trả kết quả raw (không import hay chạy bất kỳ logic hậu kỳ nào), thuận tiện host độc lập từng model thành microservice.
- **Không dùng Ultralytics, không import PyMuPDF (AGPL).** Checkpoint giữa bản phát triển và bản triển khai tương thích chéo hoàn toàn.
- **Phiên bản hiện hành:** **`v0.63.4`**.

---

## Kiến trúc tốt nhất hiện tại (khuyến nghị triển khai & huấn luyện)

Từ đời `58` trở đi, kiến trúc chia thành **hai nhánh phiên bản độc lập theo hình học bài toán** trên cùng khung thân ~`17,6M` tham số (`ResNet18-FPN` + `PTv3 U-Net` + `GATv51` + `StyleGlobal` + bộ tinh chỉnh 3 tầng hướng Object không phụ thuộc lớp):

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

### Tóm tắt quyết định chọn hai nhánh tốt nhất

1. **`openstroke62-poly` cho HVAC (khối đa giác 2D):** bỏ hoàn toàn đầu phân loại cụm đặc thù HVAC (`GroupClsHead` / `6cls`) và `EdgeHeadV48` (`17,58M` tham số, không đồng bộ CPU `scipy`), thay bằng `UnifiedObjectRefinerV62` (`25,7K` tham số, 100% không phụ thuộc lớp, đọc trọn ngữ cảnh cạnh thân, tổng hợp cạnh kề loại-chính-nó, kéo cụm đa bước cùng kiểu nét trên GPU, đầu ra sạch). Giữ `openstroke62-poly` thay cho `openstroke63-poly` (`+96` tham số) vì trên bản vẽ thực tế ngoài tập (OOD), `openstroke63-poly` bị giảm recall `12%–24%` trên bản vẽ mượn nét, giảm trên bản vẽ nét đứt siêu nhỏ khi bật kéo chuỗi và rò nhiễu nhẹ ở ngưỡng thấp trên bản vẽ lưới miệng gió.
2. **`openstroke63-line` cho FIRE 3 lớp & mạng ống 1D:** bổ sung `+7.164` tham số (`+0,04%`, tổng `17,62M`) với 4 cơ chế đồng bộ: `v63_step` chống nhấn chìm nút bậc cao (recall ống chính ở nhóm `200–999` láng giềng nền tăng `+12,4 pp` lên `96,4%`, nhóm `≥ 1.000` đạt `100%`), `UnifiedObjectRefinerV63` neo tầng 1 (`p_s1 ≥ 0,50`, `max_pull_cc = 2048`, `±6,0`), đồng thuận lớp cấp object bất biến tuyệt đối với `P(pipe)`, và cầu nối gạch đứt thẳng hàng cùng kiểu nét trên GPU `≤ 42 pt` (`0` tham số). Thay thế hoàn toàn mốc `openstroke61-line` cũ, đưa tập Test âm về **`31/31` sạch tuyệt đối (`0,0 pt`)**.

---

## Kết quả

Các chỉ số đánh giá tách bạch hai tầng để phản ánh đúng chất lượng tổng quát trên dữ liệu thực tế:

- **F2 nét (raw model):** chấm trực tiếp xác suất từng nét do model dự đoán trên **tập Val** (tách độc lập theo tài liệu PDF, không trùng dự án với tập Train), ưu tiên Recall (F2 theo chiều dài nét).
- **Đối tượng sau hậu kỳ (`POLY50` / `POLY75` với HVAC; `Line F2` / `main` / `branch` / phụ kiện với FIRE):** chấm đối tượng hoàn chỉnh trên đủ **tập Train**, **tập Val**, **toàn tập (`Train + Val`)**, **tập Test âm** và **tập Test (OOD)**.

### 1. HVAC (không đọc layer — đánh giá đủ `Train + Val + Test (OOD)`)

#### Kết quả tổng quát của bản khuyến nghị: `openstroke62-poly` + hậu kỳ `micro_2m @0,50`

| Phạm vi đánh giá | Tập dữ liệu | F2 nét raw | Đối tượng `POLY50` (`P` / `R`) | `POLY75` | Tóm tắt chất lượng |
|---|---|---:|---|---:|---|
| **End-to-end (`micro_2m @0,50`)** | **Tập Train** (`188` trang, `TTA ×1`) | — | **`94,65%`** | — | `0/188` trang sập |
| **End-to-end (`micro_2m @0,50`)** | **Tập Val** (`13` trang, `TTA ×1` / **`TTA ×8`**) | `95,6%` *(TTA ×8)* | `94,50%` / **`94,64%`** (`P 91,36%`, `R 95,50%`) | **`93,97%`** | `13/13` trang `≥ 90,0%` (`trang tệ nhất 89,99%`, `22,4` FP/trang); Cút cong `98,6%`, Chân rẽ `97,3%`, Thu lệch tâm `94,1%`, Ống thẳng `93,4%`, Thu đồng tâm `92,2%` |
| **End-to-end (`micro_2m @0,50`)** | **Toàn tập `Train + Val`** (`201` trang, `TTA ×1`) | — | **`94,64%`** | — | **`0/201` trang sập**, `41,7` FP/trang, trang tệ nhất `75,2%` |
| **Thuần model `decode_objects_v61`** | **Tập Val** (`13` trang, `TTA ×8`, không hậu kỳ đa giác, không đầu `6cls`) | `95,6%` | **`IoU50 92,49%`** | **`IoU75 78,04%`** | `FULL95 71,08%`; cụm gộp quá tay ở ngã bích dày thấp nhất mọi phiên bản |
| **End-to-end trên Test (OOD)** | **Tập Test (OOD)** (`8` bản vẽ thực tế ngoài tập, `@0,50`) | — | **`0,0 pt`** nhiễu lưới miệng gió (cả `@0,50` & `@0,35`); **`0`** đối tượng nhiễu trên 4 bản vẽ đối chứng | — | Dẫn đầu recall trên bản vẽ mượn nét (`59 / 72` đối tượng); trên bản vẽ vi-nét đứt `0,36 pt` đạt **`9/10` tuyến ống** khi bật kéo chuỗi `promote_dash_chains` (`0,00%` ảnh hưởng xấu) |

#### Đối chứng tiến hóa các phiên bản HVAC

| Kiến trúc | F2 nét raw (Val, `TTA ×8`) | Val `POLY50` / `POLY75` | Toàn tập `Train + Val` (`TTA ×1`) | Đánh giá tổng quát trên tập Test (OOD) | Tài liệu |
|---|---:|---:|---:|---|---|
| **`openstroke62-poly`** *(khuyến nghị triển khai)* | `95,6%` | **`94,64%`** / `93,97%` | **`94,64%`** (`0/201` sập) | **Tốt nhất về tổng quát OOD:** `0,0 pt` nhiễu lưới miệng gió (cả `@0,50` & `@0,35`), cao nhất trên bản vẽ mượn nét & nét đứt siêu nhỏ (+kéo chuỗi `9/10`), `0` nhiễu trên các bản đối chứng | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke63-poly` *(+96 tham số)* | **`95,76%`** | **`94,68%`** / **`94,00%`** | **`94,94%`** (`0/201` sập) | **Không thay `openstroke62-poly`:** tụt `12%–24%` trên bản vẽ mượn nét, kém hơn trên nét đứt siêu nhỏ (`8/10`) và rò `123 pt` ở ngưỡng `@0,35` | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke61-poly` *(0 đầu `6cls`)* | `95,7%` | `94,47%` | — | Sạch nhiễu OOD (`0 pt` lưới miệng gió, `0` đối tượng nhiễu); tách cụm thuần model kém hơn `openstroke62-poly` | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-poly` *(còn đầu `6cls`)* | `95,7%` | `94,56%` | `93,21%` *(hậu kỳ cũ)* | Triệt sạch nhiễu lưới miệng gió; còn lọt `1` đối tượng nhiễu trên một bản vẽ OOD mật độ cao | [OPENSTROKE60_POLY](docs/OPENSTROKE60_POLY.md) |
| `openstroke59-poly` / `58-poly` | `95,8%` / `95,3%` | `93,31%` / `91,75%` *(hậu kỳ cũ)* | `93,13%` *(hậu kỳ cũ)* | Các mốc nền trước khi chuyển sang kiến trúc hướng Object `v61–v62` | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) · [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) |

### 2. FIRE 3 lớp (`other` / `main` / `branch`, không đọc layer — đánh giá đủ `Train + Val + Test âm + Test (OOD)`)

Đánh giá bằng bộ hậu kỳ mạng ống 1D hợp nhất mới nhất (`openstroke/line_decoder.py @0,50`) trên **tập Train** (`121` trang dương), **tập Val** (`13` trang), **toàn tập (`Train + Val`)** (`134` trang dương), **tập Test âm** (`31` trang) và **tập Test (OOD)**.

| Kiến trúc | Raw Val (`@0,50` / đỉnh `TTA ×8`) | Val sau hậu kỳ (`Toàn bộ / Chính / Tệ nhất`) | Toàn tập `Train + Val` (`Toàn bộ / Chính / Phụ kiện đúng loại`) | Tập Test âm (`31` trang) | Tập Test (OOD) | Tài liệu |
|---|---:|---:|---:|---|---|---|
| **`openstroke63-line`** *(khuyến nghị triển khai)* | **`95,87%`** / `96,18%` | **`95,16%`** / `85,92%` (`P 97,7%`) / `79,81%` *(trên tập chuẩn thủ công: **`97,41%`**)* | **`98,25% / 94,41% / 91,42%`** (`0/134` sập; trên tập chuẩn thủ công: **`98,90%`**) | **`31 / 31` (`0,0 pt` cả `@0,50` & `@0,20`)** | **`99,9%–100%`** (nét đứt khe dài & mặt bằng mật độ cao), **`0` nhiễu nền** | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke62-line` | `92,11%` / `95,53%` | `93,75%` / `84,25%` / `41,04%` *(sập ca nút bậc cao)* | `97,97% / 93,13% / 91,37%` | `31 / 31` (`0,0 pt`) | `98,0%–100%` | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke61-line` *(bản cũ)* | `95,81%` / **`96,42%`** | `95,13%` / `86,49%` / `81,23%` | `97,98%` *(Train, hậu kỳ trước)* | `28 / 31` (**`7.897 pt` nhiễu**) | `99,8%–99,9%` | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-line` | `95,44%` / `95,76%` | `95,25%` / `85,55%` / `79,66%` | `97,93% / 92,78% / 91,32%` | `30 / 31` (`13 pt`) | Kém trên ống nét đứt khe dài | [OPENSTROKE60_LINE](docs/OPENSTROKE60_LINE.md) |
| `openstroke49` *(mốc nền cũ)* | `95,7%` | `95,2% / 93,0% / 82,9%` *(hậu kỳ trước)* | Train đối chứng `98,0%` *(hậu kỳ trước)* | `31 / 31` sạch | — | [OPENSTROKE49](docs/OPENSTROKE49.md) |

### 3. PLUMBING (cấp thoát nước, không đọc layer)

| Trạng thái | Quy mô dữ liệu | F2 nét raw (Val) | Tuyến ống / Phụ kiện sau hậu kỳ | Trần hậu kỳ trên nét chuẩn | Kiến trúc khuyến nghị | Tài liệu |
|---|---|---:|---:|---:|---|---|
| **Sẵn sàng huấn luyện bản mới** | `234` trang (`100%` trang dương đã chuẩn hóa nhãn đối tượng) | *Chưa chạy GPU trên bộ dữ liệu mới* | Bộ hậu kỳ hợp nhất mới nhất giảm `-61%` vỡ vụn bậc-2 và `-71%` phụ kiện lệch đầu ống | **`98,5%+`** | **`openstroke63-line`** | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| Mốc nền cũ (`openstroke49`) | `39` trang Val giữ ngoài | `74,8%` | `77,5%` / `47,4%` | `98,5%` | `openstroke49` | [OPENSTROKE49](docs/OPENSTROKE49.md) |

---

## Cài đặt

**Máy có GPU NVIDIA:**

```bash
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -U "openstroke[torch] @ git+https://git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git"
```

**Máy chỉ có CPU:**

```bash
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -U "openstroke[torch] @ git+https://git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git"
```

**Chỉ tiền xử lý / hậu kỳ (worker CPU, không torch, ví dụ module `extract-duct` / `extract-line` gọi model qua endpoint):**

```bash
pip install -U "openstroke @ git+https://git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git"
```

- Repo GitLab nội bộ cần token: `git+https://<user>:<token>@git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git`.
- Python ≥ 3.10. GPU RTX 50xx / Blackwell: đổi `cu126` thành `cu130`.
- Tuỳ chọn: `openstroke[app]` (app thử model), `openstroke[dev]` (pytest), `openstroke[baseline]` (`scikit-learn` cho hậu kỳ độc lập).

---

## Suy luận & Triển khai (Giao diện kiểu OpenOBB)

### Python API

```python
from openstroke import OpenStroke

# 1. Nạp model một lần lúc khởi động service (tự động GPU bf16 + gộp Conv/BN + channels_last, hoặc CPU)
model = OpenStroke("models/best_deploy.pt")
model.warmup()                                  # làm ấm CUDA / thread pool một lần lúc boot

# 2. Suy luận raw — KHÔNG cần truyền mode (nhận dict payload, file .json / .json.gz, thư mục, glob, hoặc list)
results = model.predict(payload)                # hoặc gọi tắt: results = model(payload)

for r in results:
    r.prob          # np.float32 (N,): xác suất RAW từng shape theo đúng thứ tự payload["shapes"] (với model K lớp = 1 - p_other)
    r.cls_prob      # np.float32 (N, K) | None — xác suất từng lớp raw (động theo dữ liệu huấn luyện, vd. [p_other, p_main, p_branch])
    r.class_names   # tuple[str, ...] | None — tên lớp tương ứng từ checkpoint (vd. ("other", "main", "branch"))
    r.valid         # np.bool_   (N,): mặt nạ shape có hình học được model chấm (shape rỗng = False, prob = 0)
    r.threshold     # float: ngưỡng tham khảo lưu trong checkpoint (KHÔNG tự cắt vào r.prob; triển khai chuẩn dùng @0,50)
    r.edges         # (pairs (E, 2), prob (E,)) | None — liên kết same_obj từ v61/v62/v63 (hoặc edge_head cũ)
    r.groups        # dict | None — cụm & xác suất 8 lớp (nếu model có group_head)
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    raw_resp = r.to_dict(compact=True)          # dict nén thưa (~10-20x nhỏ hơn trên trang A0) trả qua HTTP / RPC
```

**Phía Caller (module hậu kỳ tách riêng nhận `raw_resp` từ API model):**

```python
from openstroke import Results
from openstroke.hvac_micro import predict_micro_hvac     # hoặc: from openstroke.line_decoder import decode_fire_network

raw = Results.from_dict(raw_resp)                        # bung lại đầy đủ prob / cls_prob / valid / edges / groups
# HVAC (micro_2m @0,50): xem openstroke.hvac_micro & openstroke.obj_groups.promote_dash_chains
# FIRE / PLUMBING (@0,50): xem openstroke.line_decoder.decode_fire_network
```

- **Chế độ nhanh chỉ lấy xác suất nét (đủ cho hậu kỳ mặc định `micro_2m` & `line_decoder`):** truyền `include_groups=False, include_edges=False`.
- **Xử lý thư mục lớn tiết kiệm RAM:** dùng `stream=True` (`for r in model.predict("pages/", stream=True): ...`).
- **Tối ưu tốc độ deploy:**
  - Tự động **gộp `Conv2d + FrozenBatchNorm2d`** trong `ImageBranch`, bật `channels_last` + TF32 + `cudnn.benchmark` + AMP bf16/fp16 trên GPU (`flush_denormal` trên CPU).
  - Hỗ trợ `compile=True` (hoặc `OPENSTROKE_COMPILE=1`) cho server chạy lâu trên GPU; từ **`v0.63.4`** hỗ trợ đầy đủ mọi kiến trúc `-poly ≥ 51` và `-line ≥ 58` (kể cả `openstroke62-poly` và `openstroke63-line`).
- **Endpoint HTTP tham chiếu:** `python -m openstroke.endpoint best_deploy.pt` (tự dựng `group_objects` tương thích schema cũ từ liên kết `same_obj` của `OpenStroke61/62/63`).
- **Tương thích ngược:** `openstroke.infer.Predictor` vẫn được giữ nguyên (`mode` là tham số tuỳ chọn, mặc định `None`).

### CLI kiểu YOLO / OpenOBB

```bash
# Suy luận raw từ file, thư mục hoặc glob
openstroke predict model=best_deploy.pt source=pages/ save=true

# Cắt gọn checkpoint để giao đi / deploy (chỉ giữ trọng số EMA + cấu hình mạng; half=true giảm ~50% dung lượng)
openstroke strip model=runs/run1/fold0/best.pt half=true

# Đo thời gian xử lý thực tế (preprocess / inference / raw-head)
openstroke profile model=best_deploy.pt source=page-0001.v0.json.gz
```

---

## Quy chuẩn đầu vào & Checkpoint

### Đầu vào: payload một trang

JSON định dạng `split_countfire` (`.json`, `.json.gz` hoặc `dict`). Model **chỉ đọc `payload["shapes"]`**:

```python
payload = {
    "shapes": [
        {"items": [["l", [x0, y0], [x1, y1]], ["c", p0, p1, p2, p3]],     # l đoạn thẳng, c bezier bậc 3, re chữ nhật, qu tứ giác
         "type": "s", "color": [0, 0, 0], "fill": None, "width": 0.35,
         "dashes": "[] 0", "closePath": False, "seqno": 1532, "layer": "M-DUCT"},
    ],
}
```

- Toạ độ: pt, hệ display top-left (đã xoay theo `/Rotate`).
- Một shape = một đơn vị nhãn; không tách hay gộp shape trước khi đưa vào.
- Trường `layer` không được đọc ở các kiến trúc không layer (`no_layers=True`, từ `openstroke28` trở đi).

### Checkpoint

Một model = một file `.pt` (dùng thẳng `best.pt` hoặc bản cắt gọn `best_deploy.pt` từ `openstroke strip`). File tự mang kiến trúc (`config["arch"]`), trọng số EMA, danh sách đặc trưng `feature_names`, cỡ cửa sổ `window`, ngưỡng tham khảo `threshold` và `tta`. Nếu code lệch bộ đặc trưng sẽ báo lỗi ngay, không trả số sai. Weights không đưa lên Git.

---

## Hậu kỳ (Module tách riêng)

Hậu kỳ KHÔNG chạy bên trong `OpenStroke.predict()`. Khi cần dựng object từ kết quả raw, gọi riêng ở worker hậu kỳ (0 PyTorch):
- **HVAC polygon (`@0,50`):** `openstroke.hvac_micro` (**`micro_2m`** mặc định, toàn tập `94,64%`) + `openstroke.obj_groups.promote_dash_chains` (kéo chuỗi nét đứt siêu nhỏ khi bật `include_edges=True`); `openstroke.hvac_faces` (`faces_first_hybrid`) giữ cho tương thích model cũ.
- **FIRE / PLUMBING đường ống (`@0,50`):** `openstroke.line_decoder` (`decode_fire_network` bản hợp nhất mới nhất).
- Hoặc truyền thẳng `r.to_dict()` / `r.save_npz(...)` sang dịch vụ hậu kỳ riêng của hệ thống.

---

## Train

Train trên GPU, cú pháp `key=value`:

| `model=` | Nghĩa |
|---|---|
| **`openstroke62-poly`** *(khuyến nghị 2D / HVAC)* | Kiến trúc khối đa giác 2D hướng Object tốt nhất (0 đầu `6cls`, vượt trội tổng quát OOD) |
| **`openstroke63-line`** *(khuyến nghị 1D / FIRE / PLUMBING)* | Kiến trúc mạng ống/dây 1D hướng Object tốt nhất (chống nhấn chìm nút bậc cao, đồng thuận lớp cấp object, cầu nối nét đứt GPU `≤ 42 pt`) |
| `openstroke28` … `openstroke63-poly` / `openstroke63-line` | Toàn bộ lịch sử kiến trúc hỗ trợ đối chứng & tái lập |
| `<file>.pt` | Fine-tune / warm-start: kế thừa kiến trúc & công thức từ checkpoint, tự ưu tiên trọng số EMA khi nạp `last.pt` |

```bash
# 1. Đối tượng khối đa giác 2D (HVAC — khuyến nghị openstroke62-poly)
openstroke train \
    model=openstroke62-poly \
    data=datasets/hvac_dataset \
    epochs=15 \
    name=train_hvac

# 2. Mạng ống/dây 1D (FIRE 3 lớp / PLUMBING / RC / ELC — khuyến nghị openstroke63-line)
openstroke train \
    model=openstroke63-line \
    data=datasets/fire_dataset \
    epochs=15 \
    name=train_fire3
```

---

## Các kiến trúc

| `model=` | Ý chính | Tài liệu |
|---|---|---|
| **`openstroke63-line`** *(khuyến nghị FIRE / PLUMBING / 1D)* | `openstroke62-line` + `v63_step` chống nhấn chìm nút bậc cao + `UnifiedObjectRefinerV63` neo tầng 1 (`max_pull_cc=2048`, `±6,0`) + đồng thuận lớp cấp object bất biến `P(pipe)` + cầu nối nét đứt thẳng hàng GPU `≤ 42 pt` (`0` tham số) | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke63-poly` | `openstroke62-poly` + `bc_s1_proj` (`+96` tham số), neo tầng 1 `p_s1 ≥ 0,50`, `max_pull_cc=2048`, `±6,0` (nhỉnh nhẹ trong tập nhưng kém tổng quát OOD hơn `openstroke62-poly` trên HVAC) | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| **`openstroke62-poly`** *(khuyến nghị HVAC / 2D)* | `openstroke61-poly` (`0` đầu `6cls`, `17,58M`) + `UnifiedObjectRefinerV62` nhận đủ ngữ cảnh cạnh thân (`e_state`, `r_ext`, `r_geo_l1`, `aff_logit`) + tổng hợp cạnh kề loại-chính-nó + kéo cụm đa bước `same_l1` GPU + đầu ra sạch kèm nhánh khử nhiễu phụ | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke62-line` | `openstroke61-line` + `UnifiedObjectRefinerV62` (đầu ra sạch giúp đạt `31/31` sạch trên tập Test âm, nâng cấp tiếp lên `openstroke63-line`) | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke61-poly` · `openstroke61-line` | Kiến trúc hướng Object không phụ thuộc lớp (`UnifiedObjectRefinerV61`, bỏ hoàn toàn `GroupClsHead` ở `-poly`, học `same_obj` đọc `cad_hi /2` tại khe hở + phản hồi 2 chiều Object → Stroke) | [OPENSTROKE61](docs/OPENSTROKE61.md) |
| `openstroke60-poly` *(bí danh `openstroke-poly`)* | `openstroke59-poly` + hạt giống chuỗi nét đứt trực tiếp + 2 cổng miễn mẫu lặp trơn + `l1_affinity` phân tầng tỉ lệ độ dài & chống loang chéo kiểu nét | [OPENSTROKE60_POLY](docs/OPENSTROKE60_POLY.md) |
| `openstroke60-line` *(bí danh `openstroke-line`)* | `openstroke59-line` (`+0` tham số) + cân bằng phân tầng affinity chéo kiểu nét + trần log-odds đa lớp thật + tăng cường lưới trục kết cấu | [OPENSTROKE60_LINE](docs/OPENSTROKE60_LINE.md) |
| `openstroke59-poly` · `openstroke59-line` | Bảo vệ chuỗi nét đứt thẳng hàng (`-poly`) và 7 kênh hỗ trợ cấu trúc giao T/nhánh đứt + bảo vệ `PageGate` (`-line`) | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) · [OPENSTROKE59_LINE](docs/OPENSTROKE59_LINE.md) |
| `openstroke58-poly` · `openstroke58-line` | Khung thân hợp nhất `v58`: tách kênh cùng/chéo kiểu nét, cân bằng gradient (`-poly`) và bộ tinh chỉnh 2 kênh bảo vệ `P(pipe)` + loss phân cấp (`-line`) | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) · [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| `openstroke51-poly` … `openstroke57-poly` | Chuỗi nâng cấp nhánh 2D: đầu mút thật, `GATv51`, `Layer1AffinityNet`, belief refiner 6 bước, loss đủ cạnh đối tượng, `CongruentTemplateContext`, `cad_hi /2` | [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) … [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) |
| `openstroke49` · `openstroke50` | `openstroke48` + nút giao T polyline + `cad_hi /2` + `PageGate` + cầu CC; `v50` thêm đầu vào không mất thông tin & tăng cường ống dải tam giác | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` | `openstroke46` + Conv1D đường cong 2 chiều + lấy mẫu ảnh 2 đầu mút + GATv2 cạnh tiến hóa 32D + ngữ cảnh kiểu nét/toàn trang + CC & APPNP 8 bước | [OPENSTROKE48](docs/OPENSTROKE48.md) |
| `openstroke46` · `openstroke47` | Kiến trúc vector+ảnh phổ quát (`graph_topo_uni` 18D, `edge_style` 6D GAT, `CADStemV2` 3 kênh, đầu ra động theo dữ liệu); `v47` là preset FIRE 3 lớp | [OPENSTROKE46](docs/OPENSTROKE46.md) · [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke28` … `openstroke45` | Các mốc nền từ `PTv3 U-Net + ResNet18-FPN` không dùng layer (`v28`) đến `rel_attn`, `edge_head`, `group_head`, `CADStem` 2048 px (`v44–v45`) | [OPENSTROKE28](docs/OPENSTROKE28.md) … [OPENSTROKE45](docs/OPENSTROKE45.md) |

---

## App thử model & Test

```bash
run_app.bat "D:\Models\best_deploy.pt"
python app/hvac_app.py --model models/best_deploy.pt --port 8765
```

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```
