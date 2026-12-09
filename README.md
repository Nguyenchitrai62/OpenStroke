# OpenStroke

Phân loại **từng nét vector** của một trang PDF bản vẽ CAD. Đầu vào là các lệnh vẽ vector của trang (hình học, màu, độ dày,
nét đứt, fill); đầu ra là **xác suất của từng shape** (nhị phân, hoặc `K` lớp tùy dữ liệu train), kèm xác suất hai nét thuộc
cùng một đối tượng nếu checkpoint có đầu ra đó. Train, predict và đọc kết quả theo cùng kiểu với OpenOBB / YOLO.

- Model chỉ trả kết quả raw; dựng đối tượng từ các nét (polygon, tuyến ống...) là bước hậu kỳ riêng, không chạy trong `predict`.
- Ảnh cho nhánh ảnh do model tự vẽ lại từ vector: không cần file PDF hay ảnh trang khi suy luận.
- Không phụ thuộc Ultralytics, package không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD / Apache-2.0.
- Kiến trúc chia thành **hai nhánh phiên bản độc lập theo hình học bài toán (dùng chung khung thân 17,5M từ đời `58` trở đi)**:
  - **Nhánh khối đa giác 2D (`openstroke51-poly` … `openstroke59-poly`, bí danh `openstroke-poly`)**: **nhánh chuyên biệt cho HVAC** (ống gió, phụ kiện, miệng gió, máng cáp 2D), cân bằng tốt nhất giữa độ chính xác và khả năng tổng quát trên bản vẽ mới (mốc đã huấn luyện khuyến nghị hiện tại là `openstroke58-poly`; `openstroke59-poly` bổ sung bảo vệ chuỗi nét đứt thẳng hàng, lan truyền hạt giống toàn chuỗi nét đứt và tăng cường nét đứt 2D — chờ huấn luyện GPU); tên cũ `openstroke51`–`openstroke58` vẫn được giữ làm bí danh tương thích ngược cho toàn bộ checkpoint cũ.
  - **Nhánh tuyến nét 1D (`openstroke58-line`, bí danh `openstroke-line`)**: đồng khung thân đời `58` với `openstroke58-poly` và chuyên biệt hóa cho mạng ống/dây 1D (**FIRE 3 lớp**, **PLUMBING**, **RC**, dây điện) với bộ tinh chỉnh 2 kênh bảo vệ sàn recall (đảm bảo trường hợp tệ nhất vẫn giữ đủ nét ống kể cả khi mập mờ lớp phụ) và loss phân cấp; nâng cấp trực tiếp từ mốc **`openstroke49`** đang chạy ổn định trên FIRE 3 lớp và PLUMBING. Từ đời `58` trở đi, hai nhánh `-poly` và `-line` tăng version độc lập nhau. Xem chi tiết ở bảng Kết quả bên dưới.

## Kết quả

Các chỉ số đánh giá tách bạch hai tầng để phản ánh đúng chất lượng tổng quát trên dữ liệu thực tế:

- **F2 nét (raw model):** chấm trực tiếp xác suất từng nét do model dự đoán trên **tập Val** (tách độc lập theo tài liệu PDF, không trùng dự án với tập Train), ưu tiên Recall (F2 theo chiều dài nét).
- **F2 đối tượng sau hậu kỳ (`POLY50` / `POLY75`):** chấm đối tượng hoàn chỉnh sau bước hậu kỳ (ống gió, cút, thu, chân rẽ, miệng gió... khớp đa giác `IoU ≥ 0,50` / `0,75` đúng lớp) ở ngưỡng tối ưu riêng của từng phiên bản, đánh giá tổng quát trên **tập Train**, **tập Val**, **toàn tập (`Train + Val`)** và **tập Test (OOD — bản vẽ thực tế ngoài tập huấn luyện)**.

### HVAC (không đọc layer — đánh giá đủ `Train + Val + Test (OOD)`)

#### 1. Kết quả tổng quát của bản khuyến nghị (`openstroke58-poly` + hậu kỳ hiện hành)

| Phạm vi đánh giá | Tập dữ liệu | F2 nét raw | Đối tượng `POLY50` (`P` / `R`) | `POLY75` | `FULL95` | Tóm tắt chất lượng |
|---|---|---:|---|---:|---:|---|
| **Hậu kỳ trên nét chuẩn** | **Tập Train** (`188` trang, `77.561` đối tượng) | — | **`96,11%`** (`P 97,47%`, `R 95,77%`) | `95,75%` | `94,61%` | Đánh giá độ chính xác bộ hậu kỳ trên toàn bộ tập huấn luyện |
| **Hậu kỳ trên nét chuẩn** | **Tập Val** (`13` trang, `3.231` đối tượng) | — | **`93,83%`** (`P 91,65%`, `R 94,40%`) | `92,88%` | `84,92%` | Đánh giá bộ hậu kỳ trên tập thẩm định độc lập |
| **Hậu kỳ trên nét chuẩn** | **Toàn tập `Train + Val`** (`201` trang, `80.792` đối tượng) | — | **`96,02%`** (`P 97,23%`, `R 95,72%`) | **`95,63%`** | **`94,09%`** | Trần độ chính xác hậu kỳ toàn hệ thống |
| **End-to-end (Model + Hậu kỳ)** | **Tập Train** (`188` trang) | — | *Chưa chấm LIVE toàn bộ trên GPU* | — | — | Sẽ bổ sung khi chạy suy luận GPU toàn bộ `188` trang Train |
| **End-to-end (Model + Hậu kỳ)** | **Tập Val** (`13` trang, `3.231` đối tượng) | **`95,3%`** *(đỉnh `95,4%`)* | **`91,75%`** (`P 86,30%`, `R 93,22%`) | `90,38%` | `65,08%` | Ngưỡng tối ưu của `openstroke58-poly` (`@0,35`) |
| **End-to-end (Model + Hậu kỳ)** | **Tập Test (OOD)** (`8` bản vẽ thực tế ngoài tập) | — | Tổng chỉ `6` đối tượng nhiễu / `3.000+` đối tượng | — | — | `3/5` bản vẽ test đối chứng đạt **`0` nhiễu**; **`0`** cặp phụ kiện chồng lấn trên `4.000+` đối tượng; bắt đủ **`100%`** miệng gió trên bản vẽ test mật độ cao |

#### 2. Đối chứng tiến hóa các phiên bản HVAC (cùng bộ hậu kỳ mới nhất, ngưỡng tối ưu riêng)

*Lưu ý: cột `Val` dùng để đối chứng nhanh cùng giao thức giữa các phiên bản; lựa chọn bản triển khai dựa trên sự cân bằng giữa độ chính xác trên tập chuẩn và độ ổn định trên **tập Test (OOD)**.*

| Kiến trúc | F2 nét raw (Val) | Đối tượng end-to-end `POLY50` / `POLY75` (Val) | Đánh giá tổng quát trên tập Test (OOD) | Tài liệu |
|---|---:|---:|---|---|
| **`openstroke58-poly`** *(khuyến nghị)* | `95,3%` *(đỉnh `95,4%`)* | **`91,75%`** / `90,38%` | **Tốt nhất về tổng quát:** ít nhiễu nhất (`6` nhiễu / `3.000+` đối tượng), `0` nhiễu lưới nền, recall cao nhất trên bản vẽ khó & bản vẽ mượn nét | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) |
| **`openstroke57-poly`** | `95,7%` *(đỉnh `95,8%`)* | **`92,16%`** / **`90,96%`** | Sạch nhiễu nhất trên tập Val và triệt sạch lưới nền, nhưng recall trên tập Test (OOD) thấp hơn `openstroke58-poly` | [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) |
| `openstroke51-poly` | `95,4%` | `91,81%` / `90,56%` | Cân bằng tốt trên tập Val; ở ngưỡng nhạy còn lọt nhẹ một số đối tượng nhiễu nền trên tập Test | [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) |
| `openstroke54-poly` | **`95,9%`** | `91,34%` / `90,06%` | Recall cao trên bản vẽ khó nhưng dễ lan nhiễu sang lưới kiến trúc nền trên tập Test | [OPENSTROKE54_POLY](docs/OPENSTROKE54_POLY.md) |
| `openstroke52-poly` | `95,2%` | `91,58%` / `90,35%` | Chặn tốt vạch kẻ đỗ xe ở ngưỡng cao; ở ngưỡng thấp còn nhạy với lưới nền trên tập Test | [OPENSTROKE52_POLY](docs/OPENSTROKE52_POLY.md) |
| `openstroke50` | `95,1%` | `91,09%` / `89,90%` | Bắt tốt ống vẽ dạng dải tam giác (`91–92%` trên bài test stress, bản cũ `0%`); còn nhiễu lưới nền | [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` | `94,9%` | `90,66%` / `89,48%` | Mốc nền trước khi nâng cấp đầu vào không mất thông tin; bỏ sót ống vẽ dạng dải tam giác | [OPENSTROKE48](docs/OPENSTROKE48.md) |

### FIRE 3 lớp (`other` / `main` / `branch`, không đọc layer)

Đánh giá trên **tập Train** (`36` trang đối chứng), **tập Val** (`13` trang giữ ngoài theo tài liệu PDF) và **tập Test âm** (`31` trang không chứa hệ ống PCCC).

| Kiến trúc | Quy mô huấn luyện | F2 nét raw trên Val (Toàn ống / Chính / Nhánh) | Tuyến ống sau hậu kỳ — **Train** (Toàn bộ / Chính / Nhánh / Phụ kiện) | Tuyến ống sau hậu kỳ — **Val** (Toàn bộ / Chính / Nhánh / Phụ kiện) | Tập Test âm (`31` trang) | Tài liệu |
|---|---:|---:|---:|---:|---:|---|
| **`openstroke58-line`** *(chờ huấn luyện GPU)* | `140` trang | *Đang huấn luyện (nâng cấp từ mốc `openstroke49` lên khung v58)* | — | — | — | [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| **`openstroke49`** *(mốc đang dùng)* | `140` trang | **`95,7% / 88,2% / 92,7%`** | **`98,0% / 93,5% / 95,1% / 90,3%`** | **`95,2% / 93,0% / 93,3% / 86,7%`** (`0/13` trang hỏng) | **`31 / 31` sạch** (`0` nét thừa) | [OPENSTROKE49](docs/OPENSTROKE49.md) |
| `openstroke47` *(thân `openstroke46`)* | `140` trang | `93,2% / 85,3% / 90,5%` | — | `94,7% / 94,3% / 91,5% / 85,2%` (`0/13` trang hỏng) | `31 / 31` sạch | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` *(bản dữ liệu nhỏ hơn)* | `80` trang | `91,9% / 83,3% / 88,8%` | — | `91,6% / 76,2% / 88,2% / —` (`1/13` trang hỏng) | — | [OPENSTROKE47](docs/OPENSTROKE47.md) |

### PLUMBING (không đọc layer — mốc nền hiện hành)

| Kiến trúc | Tập Val | F2 nét raw (Val) | Tuyến ống / Phụ kiện sau hậu kỳ (Val) | Trần hậu kỳ trên nét chuẩn | Trạng thái | Tài liệu |
|---|---:|---:|---:|---:|---|---|
| **`openstroke49`** | `39` trang giữ ngoài | **`74,8%`** | **`77,5%`** / **`47,4%`** | **`98,5%`** | Mốc nền, dự kiến nâng cấp lên `openstroke58-line` | [OPENSTROKE49](docs/OPENSTROKE49.md) |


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

- Python ≥ 3.10. GPU RTX 50xx: đổi `cu126` thành `cu130`. Chạy lại đúng lệnh để cập nhật.
- Model tự chạy trên GPU nếu có. GPU mà bản PyTorch đang cài không hỗ trợ thì tự chuyển sang CPU kèm cảnh báo.
- Tùy chọn: `openstroke[dev]` (pytest), `openstroke[app]` (app thử model).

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
- Tên layer không được đọc (các model từ `openstroke28` trở đi train không dùng layer).

## Train

Train trên GPU, cú pháp `key=value` giống YOLO / OpenOBB:

```bash
openstroke train data=datasets/my_data model=openstroke46 epochs=20 name=run1     # -> runs/run1/fold0/best.pt
```

- `data=`: thư mục dataset gồm mỗi trang một file `.npz` (shape + nhãn), `folds.json` (chia train / val theo PDF) và
  `manifest.json` (tên lớp). Số lớp đầu ra lấy từ dataset.
- `model=<tên kiến trúc>` (`openstroke28` … `openstroke49`, `openstroke51-poly` … `openstroke59-poly`, `openstroke58-line` … `openstroke60-line`): khởi tạo mới theo công thức mặc định của kiến trúc đó (`openstroke-poly` cho khối đa giác 2D, `openstroke-line` cho mạng ống/dây 1D; các tên cũ `openstroke51`–`openstroke58` vẫn hoạt động như bí danh).
- `model=<file.pt>`: fine-tune; kiến trúc và công thức train lấy từ checkpoint, cờ trên dòng lệnh được ưu tiên.
- Khung train kiểu YOLO: EMA, warmup + cosine LR, AMP, resume, patience, `results.csv` / `results.png`. `best.pt` chọn theo F2 trên val.
- Cuối train tự tạo `best_deploy.pt` / `last_deploy.pt` (chỉ trọng số EMA, fp16, ~35 MB) và in tốc độ deploy với `compile`
  tắt / bật ở cuối log (xem [Tốc độ và `compile`](#tốc-độ-và-compile)).

## Suy luận

```python
from openstroke import OpenStroke

model = OpenStroke("best_deploy.pt")      # nạp một lần: tự gộp Conv + BN, AMP và channels_last trên GPU
model.warmup()                            # tùy chọn, làm ấm một lần khi service khởi động
for r in model.predict(payload):          # dict, file .json / .json.gz, thư mục, glob hoặc list
    r.prob          # (N,) xác suất từng shape theo đúng thứ tự payload["shapes"]
    r.cls_prob      # (N, K) xác suất từng lớp, hoặc None với model nhị phân
    r.class_names   # tên lớp lưu trong checkpoint
    r.valid         # (N,) shape có hình học được chấm (shape rỗng = False)
    r.threshold     # ngưỡng tham khảo chọn trên val (không tự cắt vào r.prob)
    r.edges         # (cặp nét (E, 2), xác suất (E,)) cùng đối tượng, hoặc None
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    r.to_dict(compact=True)                # dict gọn để trả qua HTTP; Results.from_dict(...) để đọc lại
```

```bash
openstroke predict model=best_deploy.pt source=pages/ save=true      # lưu .npz raw mỗi trang
openstroke strip model=runs/run1/fold0/best.pt half=true             # file giao đi gọn (fp16, bỏ tham số train)
openstroke profile model=best_deploy.pt source=page.json.gz          # đo thời gian từng bước trên máy deploy
```

- Nhiều trang tốn ít RAM: `model.predict("pages/", stream=True)`.
- Chỉ cần xác suất nét: `include_groups=False, include_edges=False` để bỏ các đầu ra phụ.
- Endpoint HTTP mẫu: `python -m openstroke.endpoint best_deploy.pt`.

## Tốc độ và `compile`

`compile=True` (hoặc biến môi trường `OPENSTROKE_COMPILE=1`; mặc định tắt, như OpenOBB) chạy `torch.compile` cho phần CNN
của nhánh ảnh. Kết quả không đổi. Lần gọi đầu mất 1–3 phút để biên dịch, các lần sau mới nhanh hơn, nên chỉ hợp với
tiến trình chạy lâu như server.

```python
model = OpenStroke("best_deploy.pt", compile=True)
```

| Máy | `compile=True` |
|---|---|
| GPU NVIDIA sm_70 trở lên (V100, T4, RTX 20xx, A100, L4...) | Chạy |
| GPU cũ hơn sm_70 | Bỏ qua kèm cảnh báo (Triton cần sm_70+), chạy bản thường |
| CPU | Bỏ qua kèm cảnh báo, chạy bản thường. Biên dịch trên CPU cần trình biên dịch C++ (Windows: MSVC `cl`, Linux: `g++`); OpenOBB cũng chạy bản thường khi thiếu trình biên dịch |

**Trên GPU:** cuối mỗi lần `openstroke train`, trainer nạp `best_deploy.pt` như khi deploy, chạy các trang val với compile tắt
rồi bật, và in bảng ở những dòng cuối của log (cũng lưu trong `result.json`, khóa `deploy_speed`). Không cần thêm cờ:

```text
Deploy speed: best_deploy.pt, 13 val pages, TTA x1, model stage only (<GPU>)
  page                                 shapes   off ms    on ms  speedup  1st call ms
  ...
  total                                   ...      ...      ...    ...x          ...
  compile=True: ...x on the model stage after a ... s first pass (compilation); max|dp| vs off ...
```

`off ms` / `on ms`: thời gian bước model mỗi trang (trung bình 2 lượt sau khi làm ấm). `1st call ms`: lượt đầu, gồm thời gian
biên dịch. `max|dp|`: chênh lệch xác suất lớn nhất giữa hai chế độ.

**Trên CPU** (compile tắt, TTA ×1, torch 2.14.1+cpu, Intel Core thế hệ 13/14, 10 luồng, Windows 11; trang A1 2384 × 1684 pt):

| Trang | Shape | Mỗi trang | Tiền xử lý | Model | Hậu xử lý raw |
|---|---:|---:|---:|---:|---:|
| Nhỏ | 8.965 | **1,0 s** | 0,12 s | 0,87 s | 0,01 s |
| Lớn | 338.458 | **32,8 s** | 2,3 s | 30,0 s | 0,5 s |

Thời gian CPU gần như nằm hết ở bước model và tăng theo số shape. Đo lại trên máy của bạn (mỗi chế độ chạy một tiến trình
riêng; khi máy có trình biên dịch C++, script đo luôn chế độ compile bật và kiểm tra kết quả hai chế độ khớp nhau):

```bash
python tools/bench_cpu_compile.py --model best_deploy.pt --pages small.json.gz large.json.gz --repeat 3
```

## Các kiến trúc

| `model=` | Kiến trúc | Tài liệu |
|---|---|---|
| **`openstroke58-line`** *(mạng ống/dây 1D, bí danh `openstroke-line`)* | Đồng khung thân v58 với `openstroke58-poly`: hợp nhất nền `openstroke49` + khối cứu nét & mẫu lặp `openstroke58-poly` + bộ tinh chỉnh 2 kênh bảo vệ tiền cảnh (`LineBeliefRefinerV58`: `P(pipe)` bất biến trước mập mờ lớp phụ) + loss phân cấp sàn recall + tăng cường dim/khung nền 1D | [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| **`openstroke59-poly`** *(mới, chờ huấn luyện GPU, bí danh `openstroke-poly`)* | `openstroke58-poly` + tách chuỗi nét đứt thẳng hàng khỏi mẫu lưới lặp (`tpl_dash_proj`) + lan truyền hạt giống toàn chuỗi nét đứt tức thì trong refiner (`v59_step`, chống giới hạn bước cục bộ) + tăng cường dữ liệu nét đứt & vi-nét đứt cân bằng nền (`dash_aug`) | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) |
| **`openstroke58-poly`** *(mốc HVAC đang dùng)* | `openstroke57-poly` + cân bằng gradient thân–refiner theo cửa sổ & khử nhiễu biên độ rộng + tách kênh cùng/chéo kiểu nét + ngữ cảnh mẫu CAD lặp trong refiner | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) |
| **`openstroke57-poly`** | `openstroke56-poly` + nối lại gradient thân qua belief refiner + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng | [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) |
| `openstroke56-poly` | `openstroke54-poly` + loss đủ cạnh đối tượng (tối ưu cạnh ngắn hay bị sót) | [OPENSTROKE56_POLY](docs/OPENSTROKE56_POLY.md) |
| `openstroke55-poly` | `openstroke54-poly` + attention theo thứ tự vẽ và gộp chuỗi vẽ cùng kiểu nét trong thân | [OPENSTROKE55_POLY](docs/OPENSTROKE55_POLY.md) |
| `openstroke54-poly` | `openstroke53-poly` + loss liên kết có cặp nền–nền + mẫu âm dãy ô nền khi huấn luyện | [OPENSTROKE54_POLY](docs/OPENSTROKE54_POLY.md) |
| `openstroke53-poly` | `openstroke52-poly` với khối cứu nét đọc thêm liên kết chạm gần và thứ tự vẽ | [OPENSTROKE53_POLY](docs/OPENSTROKE53_POLY.md) |
| `openstroke52-poly` | `openstroke51-poly` với kênh cứu nét theo khe đầu nét (đầu nét nằm trên nét kia, mọi kiểu nét) + che nét ngắn của đối tượng khi huấn luyện | [OPENSTROKE52_POLY](docs/OPENSTROKE52_POLY.md) |
| `openstroke51-poly` | Thân sạch `openstroke48` + khôi phục đầu mút thật + GAT 2 đầu mút riêng theo kiểu nét trực quan + mạng tương đồng hình thái + bộ tinh chỉnh belief lặp 6 bước | [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) |
| **`openstroke49`** *(FIRE / PLUMBING)* | `openstroke48` + nút giao T trên polyline + nhánh ảnh stride-2 + cổng kiểu nét/toàn trang + cầu thành phần liên thông; công thức `openstroke50` thêm đầu vào không mất thông tin và tăng cường ống dải tam giác | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` | v46 + Conv1D đường cong 2 chiều + lấy mẫu ảnh 2 đầu mút + GATv2 cạnh có hướng & tiến hóa 32D + ngữ cảnh kiểu nét/toàn trang + lan truyền CC & APPNP 8 bước | [OPENSTROKE48](docs/OPENSTROKE48.md) |
| **`openstroke46`** *(khuyên dùng)* | Một kiến trúc cho mọi bộ dữ liệu: đồ thị nối 18 chiều, GAT theo kiểu nét, nhánh ảnh CAD 3 kênh, đầu ra `K` lớp theo dataset | [OPENSTROKE46](docs/OPENSTROKE46.md) |
| **`openstroke47`** (`openstroke_fire3`) | Preset 3 lớp FIRE (`other` / `main` / `branch`) trên cùng mạng `openstroke46` | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke45` | v44 + đồ thị nối lọc theo cùng độ dày / màu | [OPENSTROKE45](docs/OPENSTROKE45.md) |
| `openstroke44` | v41 + nhánh ảnh CAD 2048 px + đặc trưng đồ thị + attention theo quan hệ | [OPENSTROKE44](docs/OPENSTROKE44.md) |
| `openstroke41` | v31 + đầu phân lớp theo cụm nét | [OPENSTROKE41](docs/OPENSTROKE41.md) |
| `openstroke30` | v28 + attention trên đồ thị nối + đầu "cùng đối tượng" cho cặp nét | [OPENSTROKE30](docs/OPENSTROKE30.md) |
| `openstroke28` | PTv3 U-Net + nhánh ảnh ResNet18-FPN, không dùng layer | [OPENSTROKE28](docs/OPENSTROKE28.md) |

Mỗi thẻ trong `docs/` ghi giả thuyết, kiến trúc, lệnh train và kết quả thật của phiên bản đó.

## Test

Chạy trên CPU với dữ liệu tổng hợp, không cần GPU:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `openstroke/` | Thư viện: `infer.py` (`OpenStroke`), `results.py`, `models/`, `engine/` (train), `strip.py`, `cli.py` |
| `openstroke/hvac_faces.py`, `line_decoder.py` | Hậu kỳ tùy chọn dựng đối tượng từ kết quả raw (không chạy trong `predict`) |
| `tests/` | `pytest -q tests` (chạy CPU) |
| `docs/` | Thẻ kiến trúc từng phiên bản |
| `tools/` | Script dữ liệu, đo tốc độ, phát hành |
| `app/` | App thử model |

## License

Proprietary, xem [LICENSE](LICENSE). Thành phần bên thứ ba (MIT, BSD-3-Clause, Apache-2.0): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
