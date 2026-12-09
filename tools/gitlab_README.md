# OpenStroke

Thư viện phân loại nét vector từ lệnh vẽ PDF bản vẽ CAD. Đầu vào là **lệnh vẽ vector của một trang** (`split_countfire` JSON: hình học, màu, độ dày, nét đứt, fill); đầu ra là **kết quả raw: xác suất từng shape** (kèm xác suất cạnh cùng object và điểm cụm nếu checkpoint có đầu tương ứng).

**Thiết kế tách biệt cho triển khai dịch vụ (giống OpenOBB):**
- **Không cần truyền hệ (`mode`) khi suy luận:** model đọc thuần lệnh vẽ vector; loại nét cần bóc hoàn toàn do dữ liệu huấn luyện quyết định (HVAC, FIRE, PLUMBING hay bộ dữ liệu tuỳ biến đều dùng chung một API).
- **Trả kết quả raw, hậu kỳ tách thành module riêng:** `OpenStroke.predict(...)` chỉ nạp model, suy luận và trả kết quả raw (không import hay chạy bất kỳ logic hậu kỳ nào), thuận tiện host độc lập từng model thành microservice.
- Không dùng Ultralytics; không import PyMuPDF (AGPL). Hệ kiến trúc chia thành **hai nhánh phiên bản độc lập cùng khung thân 17,5M từ đời `58`**: **`openstroke59-poly`** (`openstroke-poly`, mở rộng từ mốc **`openstroke58-poly`** đang khuyến nghị cho đối tượng khối đa giác 2D / HVAC: bổ sung bảo vệ chuỗi nét đứt thẳng hàng khỏi mẫu lưới lặp, lan truyền hạt giống toàn chuỗi nét đứt tức thì trong refiner và tăng cường dữ liệu nét đứt 2D; kế thừa chuỗi **`openstroke51-poly`–`openstroke58-poly`**, vẫn giữ bí danh cũ `openstroke51`–`openstroke58`) và **`openstroke58-line`–`openstroke60-line`** (`openstroke-line`, **nhánh chuyên biệt mạng ống/dây 1D đồng khung v58 cho FIRE 3 lớp, PLUMBING, RC, dây điện**: hợp nhất nền `openstroke49` + cứu nét `openstroke58-poly` + bộ tinh chỉnh 2 kênh bảo vệ sàn recall tiền cảnh + loss phân cấp + tăng cường dim/khung nền 1D), kế thừa mốc **`openstroke48`–`openstroke49`** và nền thống nhất **`openstroke46`** / **`openstroke47`**. Mọi checkpoint nạp trực tiếp qua `model=<.pt>`.

---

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

**Chỉ tiền xử lý / hậu kỳ (worker CPU, không torch, ví dụ module extract-duct gọi model qua endpoint):**

```bash
pip install -U "openstroke @ git+https://git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git"
```


- Repo GitLab nội bộ cần token: `git+https://<user>:<token>@git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke.git`.
- Python ≥ 3.10. GPU RTX 50xx: đổi `cu126` thành `cu130`.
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
    r.threshold     # float: ngưỡng tham khảo từ val (KHÔNG tự cắt vào r.prob)
    r.edges         # (pairs (E, 2), prob (E,)) | None — xác suất cặp nét nối thuộc cùng object (nếu có edge_head)
    r.groups        # dict | None — cụm & xác suất 8 lớp (nếu model có group_head)
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    raw_resp = r.to_dict(compact=True)          # dict nén thưa (~10-20x nhỏ hơn trên trang A0) trả qua HTTP / RPC
```

**Phía Caller (module hậu kỳ tách riêng nhận `raw_resp` từ API model):**

```python
from openstroke import Results
from openstroke.hvac_faces import postprocess_hvac       # hoặc: from openstroke.line_decoder import postprocess_lines

raw = Results.from_dict(raw_resp)                        # bung lại đầy đủ prob / valid / edges / groups
hvac = postprocess_hvac(payload, raw, classifier_path="models/hvac_faces.joblib")
# FIRE / PLUMBING: pipes = postprocess_lines(payload, raw, mode="fire")
```

- **Chế độ nhanh chỉ lấy xác suất nét:** truyền `include_groups=False` (hoặc thêm `include_edges=False`) khi module hậu kỳ chỉ cần `prob`.
- **Xử lý thư mục lớn tiết kiệm RAM:** dùng `stream=True` (`for r in model.predict("pages/", stream=True): ...`).
- **Tối ưu tốc độ deploy:**
  - Tự động **gộp `Conv2d + FrozenBatchNorm2d`** trong `ImageBranch`, bật `channels_last` + TF32 + `cudnn.benchmark` + AMP bf16/fp16 trên GPU (`flush_denormal` trên CPU).
  - Vẽ raster chung 1 lượt (`render_multi`) cho cả 3 kênh CAD (`openstroke44`/`45`), song song hóa tiền xử lý (`tokens + shape_points + graph`), loại đồng bộ CUDA thừa khi `no_layers=True`.
  - Hỗ trợ `compile=True` (hoặc `OPENSTROKE_COMPILE=1`) cho server chạy lâu trên GPU (mặc định tắt, như OpenOBB).
- **Tương thích ngược:** `openstroke.infer.Predictor` vẫn được giữ nguyên (`mode` giờ là tham số tuỳ chọn, mặc định `None`).

### CLI kiểu YOLO / OpenOBB

```bash
# Suy luận raw từ file, thư mục hoặc glob
openstroke predict model=best_deploy.pt source=pages/ save=true

# Cắt gọn checkpoint để giao đi / deploy (chỉ giữ trọng số EMA + cấu hình mạng, bỏ tham số train; half=true giảm ~50% dung lượng)
openstroke strip model=runs/e150/fold0/best.pt half=true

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

Hậu kỳ KHÔNG chạy bên trong `OpenStroke.predict()`. Khi cần dựng object từ kết quả raw, gọi riêng ở worker hậu kỳ:
- HVAC polygon: `openstroke.hvac_faces` (`faces_first_hybrid`)
- FIRE / PLUMBING đường ống: `openstroke.line_decoder` (`decode_lines`)
- Hoặc truyền thẳng `r.to_dict()` / `r.save_npz(...)` sang dịch vụ hậu kỳ riêng của hệ thống.

---

## Train

Train trên GPU, cú pháp `key=value` (hoặc `OpenStroke("openstroke46").train(data=..., epochs=20)` / `OpenStroke("openstroke47").train(...)`):

| `model=` | Nghĩa |
|---|---|
| `openstroke58-line` / `openstroke-line` / `openstroke58-poly` … `openstroke51-poly` / `openstroke-poly` / `openstroke49` … `openstroke28` | Kiến trúc theo nhánh phiên bản độc lập (`-poly` 2D / `-line` 1D), kèm công thức train mặc định, khởi tạo mới |
| `<file>.pt` | Fine-tune: kế thừa kiến trúc & công thức từ checkpoint, cờ dòng lệnh thắng |

```bash
# MỘT kiến trúc openstroke46 duy nhất (tự nhận số lớp & class_names từ dữ liệu huấn luyện!)
# 1. Đối tượng khối đa giác 2D (HVAC nhị phân + object heads)
openstroke train \
    model=openstroke58-poly \
    data=datasets/hvac_dataset \
    epochs=15 \
    name=train_hvac

# 2. Mạng ống/dây 1D (FIRE 3 lớp: 0=other / 1=main / 2=branch, hoặc PLUMBING/RC/ELC)
openstroke train \
    model=openstroke58-line \
    data=datasets/fire_dataset \
    epochs=20 \
    name=train_fire3
```

---

## Các kiến trúc

| `model=` | Ý chính | Tài liệu |
|---|---|---|
| **`openstroke58-line`** *(mạng ống/dây 1D, bí danh `openstroke-line`)* | Đồng khung thân v58 với `openstroke58-poly`: hợp nhất nền `openstroke49` + cứu nét & mẫu lặp `openstroke58-poly` + bộ tinh chỉnh 2 kênh bảo vệ tiền cảnh (`LineBeliefRefinerV58`) + loss phân cấp sàn recall + tăng cường dim/khung nền 1D | [OPENSTROKE58_LINE](docs/OPENSTROKE58_LINE.md) |
| **`openstroke59-poly`** *(mới, chờ huấn luyện GPU, bí danh `openstroke-poly`)* | `openstroke58-poly` + tách chuỗi nét đứt thẳng hàng khỏi mẫu lưới lặp (`tpl_dash_proj`) + lan truyền hạt giống toàn chuỗi nét đứt tức thì trong refiner (`v59_step`) + tăng cường dữ liệu nét đứt & vi-nét đứt cân bằng nền (`dash_aug`) | [OPENSTROKE59_POLY](docs/OPENSTROKE59_POLY.md) |
| **`openstroke58-poly`** *(mốc HVAC đang dùng)* | `openstroke57-poly` + cân bằng gradient thân–refiner & khử nhiễu biên độ rộng + tách kênh cùng/chéo kiểu nét + ngữ cảnh mẫu CAD lặp trong refiner | [OPENSTROKE58_POLY](docs/OPENSTROKE58_POLY.md) |
| **`openstroke57-poly`** | `openstroke56-poly` + nối lại gradient thân + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng | [OPENSTROKE57_POLY](docs/OPENSTROKE57_POLY.md) |
| `openstroke56-poly` | `openstroke54-poly` + loss đủ cạnh đối tượng | [OPENSTROKE56_POLY](docs/OPENSTROKE56_POLY.md) |
| `openstroke55-poly` | `openstroke54-poly` + attention theo thứ tự vẽ và gộp chuỗi vẽ cùng kiểu nét trong thân | [OPENSTROKE55_POLY](docs/OPENSTROKE55_POLY.md) |
| `openstroke54-poly` | `openstroke53-poly` + loss liên kết có cặp nền–nền + mẫu âm dãy ô nền khi huấn luyện | [OPENSTROKE54_POLY](docs/OPENSTROKE54_POLY.md) |
| `openstroke53-poly` | `openstroke52-poly` với khối cứu nét đọc thêm liên kết chạm gần và thứ tự vẽ | [OPENSTROKE53_POLY](docs/OPENSTROKE53_POLY.md) |
| `openstroke52-poly` | `openstroke51-poly` với kênh cứu nét theo khe đầu nét (đầu nét nằm trên nét kia, mọi kiểu nét) + che nét ngắn của đối tượng khi huấn luyện | [OPENSTROKE52_POLY](docs/OPENSTROKE52_POLY.md) |
| `openstroke51-poly` | Thân sạch `openstroke48` + khôi phục đầu mút thật + GAT 2 đầu mút riêng theo kiểu nét trực quan + mạng tương đồng hình thái + bộ tinh chỉnh belief lặp 6 bước | [OPENSTROKE51_POLY](docs/OPENSTROKE51_POLY.md) |
| **`openstroke49`** *(FIRE / PLUMBING)* | `openstroke48` + nút giao T trên polyline + nhánh ảnh stride-2 + cổng kiểu nét/toàn trang + cầu thành phần liên thông; công thức `openstroke50` thêm đầu vào không mất thông tin và tăng cường ống dải tam giác | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` | `openstroke46` + Conv1D đường cong 2 chiều + lấy mẫu ảnh 2 đầu mút + GATv2 cạnh tiến hóa 32D + ngữ cảnh kiểu nét/toàn trang + CC & APPNP 8 bước | [OPENSTROKE48](docs/OPENSTROKE48.md) |
| **`openstroke46`** *(Unified, khuyên dùng)* | **Một kiến trúc vector+ảnh phổ quát duy nhất cho mọi hệ**: `graph_topo_uni` (18D: CC theo style, độ dày trọng số chiều dài, mạch vòng `2-core`, độ sâu tỉa cây, ký hiệu đầu cuối) + `edge_style` 6D GAT + `CADStemV2` giãn nở 3 kênh + **đầu ra động theo dữ liệu (`auto nc`/`class_names`)** + chuyển giao trọng số xuyên hệ | [OPENSTROKE46](docs/OPENSTROKE46.md) · [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`openstroke_fire3`) | Preset rút gọn trên cùng thân `openstroke46` thống nhất cho bài toán đa lớp FIRE (`other/main/branch`) | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke45` | `openstroke44` + `graph_topo_v2` (CC đồ thị đồng nhất độ dày/màu + thứ bậc độ dày tương đối) + `neg_boxes` v4 | [OPENSTROKE45](docs/OPENSTROKE45.md) |
| `openstroke44` | `openstroke41` + `CADStem` 2048px (độ dày + fill) + `graph_topo` + `GraphAttention` 4 tầng (`rel_attn=4`) | [OPENSTROKE44](docs/OPENSTROKE44.md) |
| `openstroke41` | `openstroke31` + `GroupClsHead` (phân loại cụm 8 lớp + loại FP) + `restyle_mode=robust` | [OPENSTROKE41](docs/OPENSTROKE41.md) |
| `openstroke34` | `openstroke31` + đầu object trên mảnh nét cắt tại góc / giao điểm | [OPENSTROKE34](docs/OPENSTROKE34.md) |
| `openstroke31` | `openstroke30` + loss cạnh cân bằng trên cặp nét đúng | [OPENSTROKE31](docs/OPENSTROKE31.md) |
| `openstroke30` | `openstroke28` + `GraphAttention` 2 tầng + `EdgeHead` + `closure` | [OPENSTROKE30](docs/OPENSTROKE30.md) |
| `openstroke28` | PTv3 U-Net trên shape + `ImageBranch` ResNet18-FPN vẽ từ vector, không đọc layer | [OPENSTROKE28](docs/OPENSTROKE28.md) |

---

## App thử model & Test

```bash
run_app.bat "D:\Models\best_deploy.pt"
python app/hvac_app.py --model models/best_deploy.pt --port 8765
```

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```
