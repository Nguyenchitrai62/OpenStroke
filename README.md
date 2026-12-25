# OpenStroke

Model vector đọc **lệnh vẽ của một trang PDF bản vẽ CAD** (hình học, màu, độ dày, nét đứt, tô) và cho biết **từng nét thuộc đối tượng nào**: xác suất (hoặc lớp) của từng nét, kèm liên kết "cùng đối tượng" giữa các nét. Không đọc tên layer của PDF, không cần ảnh trang (nhánh ảnh tự vẽ lại từ vector).

Một kiến trúc dùng cho hai loại bài toán: **khối 2D** (đối tượng có diện tích, viền khép kín) và **tuyến 1D** (đường chạy dài có nhánh). Bộ môn nào, lớp nào là do dữ liệu train quyết định. Ống gió, ống chữa cháy, ống cấp thoát nước bên dưới chỉ là các trường hợp đã làm.

- Model khối đời mới (từ `openstroke68-poly`) trả thẳng đối tượng khép kín ở `r.objects`. Các model khác trả kết quả raw từng nét; dựng đối tượng hoàn chỉnh (đa giác khối, tuyến ống và phụ kiện) là bước hậu kỳ riêng, không chạy trong `predict`.
- Cú pháp train / predict giống YOLO / OpenOBB.
- Không phụ thuộc Ultralytics, không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD-3-Clause / Apache-2.0.

---

## Hai loại bài toán

| | Khối 2D (`-poly`) | Tuyến 1D (`-line`) |
|---|---|---|
| Đối tượng | Có diện tích, được bao bởi các nét viền | Đường chạy dài, có rẽ nhánh, giao chữ T, nét đứt |
| Lớp đầu ra | Nhị phân (thuộc / không thuộc đối tượng) | Nhị phân hoặc `K` lớp (ví dụ `other / main / branch`) |
| Trường hợp đã làm | Ống gió và phụ kiện (HVAC) | Ống chữa cháy 3 lớp (FIRE), ống cấp thoát nước (PLUMBING) |
| Áp dụng được cho | Máng cáp vẽ hai nét, thiết bị, khối kiến trúc… | Dây điện, ống lạnh, ống kỹ thuật khác… |
| Kiến trúc khuyến nghị | `openstroke62-poly` | `openstroke63-line` |
| Hậu kỳ | Dựng đa giác từng khối | Dựng tuyến, nút giao và phụ kiện |

**Cách chọn:** đối tượng được nhận ra nhờ **vùng và viền** của nó thì dùng `-poly`; nhận ra nhờ **đường đi** của nó thì dùng `-line`.

## Kiến trúc tổng quan

Khoảng 17,6 triệu tham số. Hai nhánh `-poly` / `-line` dùng chung bộ mã hóa nét, nhánh ảnh và backbone; các khối chỉ có ở `-line` được ghi rõ trên sơ đồ.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (không đọc layer): N nét × (47 đặc trưng + 16 điểm lấy mẫu) + đồ thị nét chạm nhau"/]
  RN["Nhánh ảnh pretrained: ResNet18-FPN (ImageNet, 11,17M)"]
  CAD["Nhánh ảnh CAD: đọc ảnh dọc từng nét và tại hai đầu nét"]
  TRUNK["Tầng 1 · Backbone: PTv3 U-Net + Graph Attention × 4 + ngữ cảnh kiểu nét"]
  S1["Đầu ra tầng 1: điểm từng nét + điểm liên kết (affinity) giữa hai nét kề nhau"]
  REF_POLY["Tầng 2 (-poly): tinh chỉnh điểm lặp 6 bước theo nét kề (iterative refinement)"]
  REF_LINE["Tầng 2 (-line): tinh chỉnh điểm lặp, giữ tín hiệu tại nút giao nhiều nhánh"]
  DASH["Nối nét đứt (-line, không có tham số học): nối các đoạn thẳng hàng cách nhau ≤ 42 pt"]
  OBJ_POLY["Tầng 3 (-poly): gom nét thành đối tượng · 25,7K tham số"]
  OBJ_LINE["Tầng 3 (-line): gom nét thành đối tượng 25,8K + thống nhất lớp trong đối tượng 6,6K"]
  OUT[/"Đầu ra raw: xác suất / lớp từng nét + xác suất hai nét cùng đối tượng"/]

  IN --> RN
  IN --> CAD
  IN --> TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  TRUNK --> S1
  S1 --> REF_POLY --> OBJ_POLY --> OUT
  S1 --> REF_LINE --> OBJ_LINE --> OUT
  IN -.->|"đầu mút + kiểu nét"| DASH -.-> OBJ_LINE

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef head fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S1,REF_POLY,REF_LINE own
  class OBJ_POLY,OBJ_LINE,DASH head
  class IN,OUT io
```

Xanh dương: phần pretrained có sẵn (ImageNet, BSD-3-Clause). Xanh lá: phần tự viết. Cam: các khối gom đối tượng. Xám: vào / ra. Nét đứt: tín hiệu phụ.

- **Tầng 1 (backbone):** mã hóa từng nét (MLP trên đặc trưng hình học + Conv1D chạy dọc các điểm lấy mẫu của đường cong) → PTv3 U-Net (Point Transformer V3; 64 → 256 kênh, attention trong từng cửa sổ gồm các nét nằm gần nhau) → 4 lớp Graph Attention (GAT) trên đồ thị nét chạm nhau (nối đầu mút, cách nhau một khe nét đứt, hoặc giao chữ T). Model còn nhận thêm hai loại ngữ cảnh: các cụm hình CAD lặp lại giống hệt nhau trên trang (thường là ký hiệu, không phải đối tượng) và thống kê kiểu nét của cả trang. Nhánh `-line` thêm cổng vùng (region gate) để tắt nguyên vùng không có đối tượng.
- **Tầng 2 (refinement):** mỗi nét cập nhật lại điểm của mình dựa trên các nét chạm nó; nét kề càng có điểm liên kết (affinity) cao thì ảnh hưởng càng lớn. Nét cùng kiểu và khác kiểu (màu, độ dày, nét đứt) đi qua hai kênh riêng. Mục đích: kéo lại nét bị bỏ sót nằm liền với đối tượng và hạ điểm nét lẻ bị bắt nhầm.
- **Tầng 3 (object grouping):** chấm xác suất "cùng đối tượng" cho từng cặp nét kề (đọc thêm ảnh độ phân giải cao tại chỗ hở), gom nét thành cụm bằng thành phần liên thông (connected components) trên GPU, chấm điểm từng cụm rồi đưa điểm cụm ngược về điểm từng nét. Khối này khởi tạo bằng 0 nên lúc mới thêm vào không làm đổi kết quả của bản trước. Nhánh `-line` thêm bước thống nhất lớp: các nét trong cùng một đối tượng được kéo về cùng một lớp.

| Phần | `openstroke62-poly` | `openstroke63-line` (3 lớp) | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh ResNet18 | 11.166.912 (63,5 %) | 11.166.912 (63,4 %) | Mượn (ImageNet, BSD-3-Clause) |
| Mã hóa nét, nhánh ảnh CAD, backbone, tầng 2 | 6.391.569 | 6.418.658 | Tự viết |
| Tầng 3 (+ thống nhất lớp ở `-line`) | 25.686 | 32.402 | Tự viết |
| **Tổng** | **17.584.167** | **17.617.972** | 36,5 – 36,6 % tự viết |

Hai nhánh còn khác nhau ở loss: nhánh `-line` có thêm cổng vùng và loss tách hai câu hỏi "có phải đối tượng không" / "thuộc lớp nào"; nhánh `-poly` có thêm loss bắt đối tượng đủ cạnh (xem [Đọc log khi train](#đọc-log-khi-train)). Bảng từng lớp, tham số và bằng chứng của mỗi khối nằm trong thẻ kiến trúc ở `docs/`.

## Kết quả hiện tại

Đánh giá đối tượng hoàn chỉnh **sau hậu kỳ, ngưỡng 0,50**, trên tập Train, tập Val (tách theo tài liệu PDF, không trùng dự án với Train) và tập Test (OOD: bản vẽ thực tế ngoài tập huấn luyện).

| Trường hợp | Kiến trúc | Thước đo | Tập Train | Tập Val | Tập Test (OOD) |
|---|---|---|---|---|---|
| Ống gió (khối 2D, nhị phân) | `openstroke62-poly` | Đa giác khớp IoU ≥ 50 % | **94,65 %** (188 trang) | **94,64 %** (13 trang, TTA ×8); IoU ≥ 75 %: 93,97 %; F2 nét raw 95,6 % | 8 bản vẽ: 0 đối tượng nhiễu trên 4 bản vẽ đối chứng, 0 nhiễu trên bản vẽ dày lưới miệng gió; 9/10 tuyến ống vẽ bằng nét đứt rất nhỏ được bắt đủ khi bật bước nối chuỗi nét đứt ở hậu kỳ |
| Ống chữa cháy (tuyến 1D, 3 lớp) | `openstroke63-line` | F2 tuyến ống theo chiều dài | **98,47 %** (121 trang) | **95,16 %** (13 trang, TTA ×8); F2 nét raw 95,87 % | 99,9 – 100 % tuyến ống, 0 nhiễu nền; tập âm 31/31 trang không có hệ ống: sạch hoàn toàn |
| Ống cấp thoát nước (tuyến 1D, nhị phân) | `openstroke64-line` *(đang thử nghiệm)* | F2 tuyến ống theo chiều dài | F2 nét raw 89,4 % (634 trang); sau hậu kỳ chưa chấm | 79,7 % (39 trang, TTA ×8, ngưỡng 0,20); F2 nét raw 77,7 %; 6/6 trang âm sạch | Chưa chạy |

- Số tập Train chấm TTA ×1. Kết quả chi tiết theo lớp, theo trang và các bản đối chứng nằm trong thẻ [OPENSTROKE62](docs/OPENSTROKE62.md), [OPENSTROKE63](docs/OPENSTROKE63.md), [OPENSTROKE64](docs/OPENSTROKE64.md).
- Trường hợp ống cấp thoát nước chưa chốt bản triển khai.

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

- Python ≥ 3.10. GPU RTX 50xx / Blackwell: đổi `cu126` thành `cu130`.
- Model tự chạy trên GPU nếu có; GPU mà bản PyTorch đang cài không hỗ trợ thì tự chuyển sang CPU kèm cảnh báo.
- Tùy chọn: `openstroke[dev]` (pytest), `openstroke[app]` (app xem và thử model), `openstroke[baseline]` (LightGBM).

## Dữ liệu

### Đầu vào khi suy luận: một trang

Một dict JSON (`.json`, `.json.gz` hoặc dict trong bộ nhớ). Model chỉ đọc `payload["shapes"]`:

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

### Dataset để train cho bài toán mới

Thư mục `data=` gồm:

| Tệp | Nội dung |
|---|---|
| `<trang>.npz` | Mỗi trang một tệp: đặc trưng của từng shape, `label` lớp của từng shape (`0` = không thuộc đối tượng, `1 … K-1` = các lớp) và tùy chọn `oinst` mã đối tượng của từng shape (`-1` = không thuộc đối tượng nào) |
| `folds.json` | Chia Train / Val theo tài liệu PDF: các trang của cùng một PDF (hoặc cùng dự án) chỉ nằm một phía |
| `manifest.json` | Danh sách trang và tên lớp |

- Số lớp đầu ra lấy từ dataset, không cần khai báo.
- **Nhãn chỉ đến từ dataset.** Khung train chỉ tăng cường dữ liệu (xoay, lật, đổi kiểu nét, cắt ghép…), không tự sinh hay tự gom nhãn. Muốn định nghĩa đối tượng theo cách nào thì ghi `oinst` theo cách đó lúc dựng dataset.
- **Trang không có `oinst`**: toàn bộ nét đối tượng của trang được coi là **một** đối tượng. Nhờ vậy bài toán chỉ cần bóc nét vẫn train được ngay; trainer in cảnh báo khi dataset trộn trang có và không có `oinst`.
- Trang âm (không có đối tượng nào) nên có trong cả Train và Val để model học không bắt nhầm.

## Train

Train trên GPU, cú pháp `key=value` như YOLO / OpenOBB (notebook mẫu: [colab/OpenStroke_train.ipynb](colab/OpenStroke_train.ipynb)):

```bash
# Khối 2D
openstroke train data=datasets/block_data model=openstroke62-poly epochs=15 name=block_v62 scores=true

# Tuyến 1D
openstroke train data=datasets/line_data model=openstroke63-line epochs=15 name=line_v63 scores=true
```

- `model=<tên kiến trúc>`: ghi tường minh tên kiến trúc. Bí danh `openstroke-poly` / `openstroke-line` vẫn trỏ tới bản 60 để giữ tương thích script cũ.
- `model=<file.pt>` (hoặc `weights=`): fine-tune / warm-start, thừa hưởng kiến trúc và công thức train từ checkpoint, tự ưu tiên trọng số EMA. Các khối mới của bản sau khởi tạo bằng 0 nên bước đầu cho kết quả y hệt bản trước.
- `scores=true`: train xong tự chấm `best.pt` trên mọi trang của dataset → `<fold>/all_scores.npz`, dùng để chấm hậu kỳ trên toàn tập. Lệnh `openstroke scores` để chấm lại checkpoint khác.
- `steps=auto` (mặc định): một epoch = một lượt phủ hết các trang Train, nên dataset lớn tự train lâu hơn với cùng số epoch. Ghi `steps=<số>` để cố định.
- Khung train có EMA, warmup + cosine LR, AMP, resume, patience, `results.csv` / `results.png`; tự tạo `best_deploy.pt` / `last_deploy.pt` (EMA, fp16, ~35 MB) và in bảng tốc độ triển khai ở cuối log.
- Biến môi trường tùy chọn: `OPENSTROKE_ASYNC_SAVE=0` (ghi checkpoint đồng bộ), `OPENSTROKE_PROFILE_STEPS=N` (đo thời gian từng bước).

## Đọc log khi train

Mỗi cột là **loss trung bình từ đầu epoch, chưa nhân trọng số**, càng thấp càng tốt. Loss tổng là tổng có trọng số của các cột; trọng số của từng phiên bản ghi trong thẻ kiến trúc tương ứng.

| Cột | Viết tắt của | Câu hỏi model đang học | Có ở |
|---|---|---|---|
| `bce` | Binary Cross-Entropy | Nét này có thuộc đối tượng không? Nét dài có trọng số lớn hơn; bỏ sót nét đối tượng bị phạt nặng hơn | cả hai |
| `lovasz` | Lovász loss | Tập nét model chọn trùng tập nét đúng bao nhiêu (xấp xỉ 1 − IoU theo chiều dài) | cả hai |
| `pipe` / `role` | ống / vai trò | Có phải đối tượng không / thuộc lớp nào. Chỉ hiện khi có từ 3 lớp; đã nằm trong `bce` và `lovasz`. Nhầm lớp không kéo điểm "là đối tượng" xuống | `-line` |
| `pg` | Page Gate | Vùng đang xét có đối tượng nào không? Tắt nguyên vùng không có đối tượng | `-line` |
| `fgb` | Foreground Boundary | Hai nét chạm nhau có cùng thuộc đối tượng không? Không để điểm của nét đối tượng lan sang nét nền nằm sát | `-line` |
| `s1` | Stage-1 | Backbone (tầng 1) tự nhận ra đối tượng được chưa. Bằng `bce + lovasz` chấm ở tầng 1, nên luôn lớn hơn từng cột | cả hai |
| `aff` | Affinity | Hai nét kề nhau có nên nối với nhau không, kể cả khi khác màu hay độ dày | cả hai |
| `oc` | Object Completeness | Đối tượng có bị thiếu cạnh không? Phạt nét yếu nhất của mỗi đối tượng | `-poly` |
| `obj<N>` | Object-centric loss (`N` = phiên bản kiến trúc) | Gom nét thành đối tượng có đúng không: hai nét có cùng đối tượng không, cụm có khớp đối tượng thật không, và bài tập khôi phục đối tượng bị xóa bớt nét | cả hai |

**Cách đọc:**
- Nhìn xu hướng qua các epoch; mỗi cột có thang riêng, không so cột này với cột kia. Model tốt hay không do F2 trên tập Val quyết định.
- `bce`, `lovasz` giảm mà F2 Val đứng yên: model đang học thuộc trang train.
- `pg` không giảm: dễ bắt nhầm trên trang hoặc vùng không có đối tượng.
- `aff`, `obj<N>` đứng yên khi `bce` giảm: chọn nét tốt lên nhưng gom đối tượng chưa tốt lên, sau hậu kỳ dễ thấy đối tượng vỡ hoặc nối nhầm.
- Mốc nhanh: `bce` đoán bừa 50/50 ≈ 0,69; `lovasz` 0,20 nghĩa là tập nét chọn trùng tập đúng khoảng 80 %.

## Suy luận và hậu kỳ

```python
from openstroke import OpenStroke

model = OpenStroke("best_deploy.pt")      # nạp một lần: tự gộp Conv + BN, AMP và channels_last trên GPU
model.warmup()                            # tùy chọn, làm ấm khi service khởi động
for r in model.predict(payload, prop_thr=0.20):   # dict, bytes, file .json / .json.gz, thư mục, glob hoặc list
    r.objects       # đối tượng khép kín của model khối đời mới (từ openstroke68-poly), hoặc None
    r.prob          # (N,) xác suất từng shape (N tính sau khi tách shape ghép)
    r.cls_prob      # (N, K) xác suất từng lớp, hoặc None với model nhị phân
    r.class_names   # tên lớp lưu trong checkpoint
    r.valid         # (N,) shape có hình học được chấm (shape rỗng = False)
    r.threshold     # ngưỡng tham khảo lưu trong checkpoint (không tự cắt r.prob)
    r.edges         # (cặp nét (E, 2), xác suất (E,)) liên kết cùng đối tượng, hoặc None
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    r.to_dict(compact=True)                # dict gọn để trả qua HTTP; Results.from_dict(...) để đọc lại
```

**Tự chọn theo máy, luôn ghi log.** Lúc nạp có một dòng cho biết GPU, kiểu số, số cửa sổ mỗi lượt và VRAM trống. Mỗi lần phải hạ xuống (hết VRAM, kiểu số lỗi, không dùng được GPU) có một dòng `WARNING`; nếu đã rơi về CPU thì trang nào cũng nhắc lại. Service đọc `model.describe()["fallbacks"]` (rỗng = chạy đủ tốc độ) để đưa vào health check. Logger tên `openstroke`; app không cấu hình logging thì in ra stderr.

Tham số hay dùng của `predict`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `prop_thr` | `None` (= 0,20) | **Ngưỡng nét khi dựng `r.objects`**: nét có xác suất từ mức này mới được dùng để dựng đối tượng. Cần bản mới hơn 0.69.8 |
| `tta` | `1` | Số hướng xoay / lật chấm rồi lấy trung bình (1 – 8). Triển khai dùng 1 |
| `include_edges` | `True` | Trả liên kết giữa các cặp nét. Đặt `False` khi chỉ cần `r.objects` hoặc `r.prob`: kết quả nhẹ hơn nhiều |
| `stream` | `False` | Trả từng trang một, tốn ít RAM khi có nhiều trang |

**Ngưỡng nên dùng với model trả `r.objects`:** `prop_thr=0.20`; đối tượng có `p_cls < 0.80` thì đưa người dùng xem lại, gợi ý sẵn lớp thứ hai (`top2_name`); từ 25 % đối tượng của trang bị như vậy thì nhắc rà cả trang. `r.threshold` chỉ là ngưỡng lúc train, không ảnh hưởng `r.objects`.

**Dựng API:** API phải nhận `prop_thr` và chuyển xuống `predict(..., prop_thr=prop_thr)`; không làm vậy thì mọi client bị khoá ở mức mặc định của gói đang cài.

➜ Đủ mọi tham số, định dạng `r.objects`, mã API mẫu, cách đổi chỉ số nét về shape gốc và các lỗi hay gặp: **[docs/INFERENCE.md](docs/INFERENCE.md)**.

```bash
openstroke predict model=best_deploy.pt source=pages/ save=true      # lưu .npz raw mỗi trang
openstroke strip model=runs/run1/fold0/best.pt half=true             # checkpoint gọn để giao đi (fp16, bỏ tham số train)
openstroke profile model=best_deploy.pt source=page.json.gz          # đo thời gian từng bước trên máy triển khai
python -m openstroke.endpoint best_deploy.pt                         # endpoint HTTP tham chiếu
```

- Nhiều trang tốn ít RAM: `model.predict("pages/", stream=True)`. Chỉ cần xác suất nét: `include_groups=False, include_edges=False`.
- **Checkpoint:** một file `.pt` tự mang kiến trúc, trọng số EMA, danh sách đặc trưng, cỡ cửa sổ, ngưỡng tham khảo và TTA. Code lệch bộ đặc trưng thì báo lỗi ngay, không trả số sai.
- **Hậu kỳ** (không cần PyTorch, chạy tách khỏi `predict`):
  - Khối 2D: `openstroke.hvac_micro` (`micro_2m`) dựng đa giác; `openstroke.obj_groups.promote_dash_chains` gom lại các chuỗi nét đứt rất nhỏ dựa trên liên kết `r.edges`.
  - Tuyến 1D: `openstroke.line_decoder` (`decode_fire_network`) dựng tuyến, tách ống song song, đặt nút giao và phụ kiện, thống nhất lớp dọc cả tuyến.
  - Thang máng cáp / busway: hệ `TRAY` trong app (`phu_kien_thang_mang/`) nhận diện co, tê, côn thu bằng luật hình học. Cần model phân lớp nét có lớp `cable_tray`, `thang_mang_cap` hoặc `busway`. Đang thử nghiệm, chưa chấm độ chính xác.
  - Xuất gói hậu kỳ độc lập cho module sản phẩm: `python tools/export_duct_post.py --profile duct` hoặc `--profile fire`.
  - Hậu kỳ hiện được tinh chỉnh cho các trường hợp đã làm; bài toán mới có thể dùng thẳng `r.prob` + `r.edges` hoặc viết hậu kỳ riêng.

## Tốc độ và `compile`

`compile=True` (hoặc `OPENSTROKE_COMPILE=1`; mặc định tắt) chạy `torch.compile` cho nhánh ảnh. Kết quả giữ nguyên; lần gọi đầu mất 1 – 3 phút để biên dịch nên chỉ hợp với tiến trình chạy lâu như server. Hỗ trợ từ `openstroke51-poly` và `openstroke58-line` trở lên; GPU cũ hơn sm_70 hoặc CPU tự bỏ qua kèm cảnh báo.

```python
model = OpenStroke("best_deploy.pt", compile=True)
```

Trên CPU (compile tắt, TTA ×1, Intel Core thế hệ 13/14, 10 luồng; trang A1 2384 × 1684 pt):

| Trang | Shape | Mỗi trang | Tiền xử lý | Model | Hậu xử lý raw |
|---|---:|---:|---:|---:|---:|
| Nhỏ | 8.965 | **1,0 s** | 0,12 s | 0,87 s | 0,01 s |
| Lớn | 338.458 | **32,8 s** | 2,3 s | 30,0 s | 0,5 s |

Đo trên máy của bạn: `python tools/bench_cpu_compile.py --model best_deploy.pt --pages small.json.gz large.json.gz --repeat 3`. Trên GPU, cuối mỗi lần train trainer tự đo `best_deploy.pt` với compile tắt và bật, ghi vào log và `result.json`.

## Kiến trúc khuyến nghị

| `model=` | Dùng khi | Tài liệu |
|---|---|---|
| **`openstroke62-poly`** | Khối 2D. Bản triển khai hiện tại, tổng quát tốt nhất trên bản vẽ lạ | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| **`openstroke63-line`** | Tuyến 1D, nhị phân hoặc nhiều lớp. Bản triển khai hiện tại | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke64-line` | Tuyến 1D, đang thử nghiệm: tách liên kết theo khe gần / xa, chống nối nhầm qua vật cản | [OPENSTROKE64](docs/OPENSTROKE64.md) |
| `openstroke63-poly` | Không khuyến nghị: nhỉnh hơn trong tập nhưng kém hơn `openstroke62-poly` trên bản vẽ lạ | [OPENSTROKE63](docs/OPENSTROKE63.md) |

Các kiến trúc cũ (`openstroke28` … `openstroke61`) vẫn nạp và train được để đối chứng. Mỗi thẻ `docs/OPENSTROKE<N>.md` ghi bằng chứng, giả thuyết, kiến trúc theo lớp, lệnh train và kết quả thật của phiên bản đó; sổ cái thí nghiệm ở [research/LEDGER.md](research/LEDGER.md).

## Test

Chạy trên CPU với dữ liệu tổng hợp, không cần GPU:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```

## Cấu trúc repo

| Thư mục / Tệp | Nội dung |
|---|---|
| `openstroke/` | Thư viện: `infer.py` (`OpenStroke`), `results.py`, `endpoint.py`, `models/`, `engine/` (train), `cli.py` |
| `openstroke/hvac_micro.py`, `obj_groups.py`, `line_decoder.py` | Hậu kỳ (không cần PyTorch): dựng đa giác khối và tuyến 1D |
| `phu_kien_thang_mang/` | Hậu kỳ phụ kiện thang máng cáp / busway (co, tê, côn thu), dùng trong app |
| `docs/` | Thẻ kiến trúc từng phiên bản và chuẩn đánh giá |
| `colab/` | Notebook train GPU mẫu |
| `tools/` | Script dựng dữ liệu, đánh giá, đo tốc độ, xuất gói hậu kỳ |
| `app/` | App xem và thử model (nét, đối tượng raw, kết quả hậu kỳ) |
| `tests/` | Kiểm thử hồi quy chạy CPU |

## License

Proprietary, xem [LICENSE](LICENSE). Thành phần bên thứ ba (MIT, BSD-3-Clause, Apache-2.0): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
