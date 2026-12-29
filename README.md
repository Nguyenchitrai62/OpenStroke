# OpenStroke

Model vector đọc **lệnh vẽ của một trang PDF bản vẽ CAD** (hình học, màu, độ dày, nét đứt, tô) và nhận diện **đối tượng kỹ thuật trên bản vẽ**: không đọc tên layer của PDF, không cần ảnh trang gốc (nhánh ảnh tự vẽ lại từ vector).

Một khung kiến trúc dùng cho hai loại bài toán: **khối 2D** (đối tượng có diện tích, viền khép kín) và **tuyến 1D** (đường chạy dài có nhánh). Bộ môn nào, danh sách lớp nào là do dữ liệu train quyết định. Ống gió, ống chữa cháy, ống cấp thoát nước bên dưới chỉ là các trường hợp đã kiểm chứng.

- **Nên dùng bản nào hiện nay?**
  - **Khối 2D (`-poly`): [`openstroke69-poly`](docs/OPENSTROKE69.md)** — trả thẳng **đa giác khép kín kèm tên lớp động** tại `r.objects`, không cần bộ hậu kỳ phân loại riêng, giữ trọn nét viền dùng chung giữa các khối kề nhau và tổng quát tốt trên bản vẽ lạ / xuất nét rời.
  - **Tuyến 1D (`-line`): [`openstroke65-line`](docs/OPENSTROKE65.md)** — kiến trúc tuyến 1D mới nhất (hỗ trợ cả nhị phân và nhiều lớp `K`, thêm cổng vùng `4×4` và đồng thuận nút giao); bản đã chốt triển khai trước đó cho tuyến 3 lớp là `openstroke63-line`.
- **Lưu ý đầu ra giữa hai nhánh:** `openstroke69-poly` (và `openstroke68-poly`) trả thẳng đối tượng khép kín kèm tên lớp ở `r.objects`. Các bản `-poly` đời cũ hơn (`openstroke66-poly`, `openstroke62-poly`) và mọi bản `-line` trả kết quả raw từng nét + liên kết (`r.objects` là `None`); dựng đối tượng hoàn chỉnh là bước hậu kỳ riêng, không chạy trong `predict`.
- Cú pháp train / predict giống YOLO / OpenOBB.
- Không phụ thuộc Ultralytics, không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD-3-Clause / Apache-2.0.

---

## Hai loại bài toán

| | Khối 2D (`-poly`) | Tuyến 1D (`-line`) |
|---|---|---|
| Đối tượng | Có diện tích, được bao bởi các nét viền (kể cả viền dùng chung hoặc đầu để hở) | Đường chạy dài, có rẽ nhánh, giao chữ T / chữ X, nét đứt |
| Kiến trúc tốt nhất hiện tại | **`openstroke69-poly`** | **`openstroke65-line`** |
| Đầu ra trực tiếp | **Đa giác khép kín + tên lớp động** (`r.objects`, gồm `shape_name`, `p_cls`, `top2_name`, `vertices`, `strokes`, `shared_strokes`) kèm xác suất nét `r.prob` | Xác suất / lớp từng nét (`r.prob`, `r.cls_prob`, `r.class_names`) + liên kết cùng đối tượng (`r.edges`); `r.objects` là `None` |
| Lớp đầu ra | **Đa lớp động (`K` lớp đọc từ dataset)** ở `openstroke69-poly` *(hoặc nhị phân từng nét với bản chỉ bóc nét `openstroke66-poly` / `openstroke62-poly`)* | Nhị phân hoặc `K` lớp (ví dụ `other / main / branch`) |
| Trường hợp đã làm | Ống gió và phụ kiện 7 lớp cơ sở (HVAC) | Ống chữa cháy 3 lớp (FIRE), ống cấp thoát nước nhị phân (PLUMBING) |
| Áp dụng được cho | Máng cáp vẽ hai nét, thiết bị, khối kiến trúc… | Dây điện, ống lạnh, ống kỹ thuật khác… |
| Hậu kỳ | **Không cần bộ dựng/phân loại đa giác** với `openstroke69-poly` *(chỉ gắn thêm hậu tố hình học nhẹ nếu bài toán cần)*; bản `-poly` cũ dùng hậu kỳ dựng đa giác | Dựng tuyến, nút giao và phụ kiện (hoặc đối chiếu chữ chú thích để gán tên ống) |

**Cách chọn:** đối tượng được nhận ra nhờ **vùng và viền** của nó thì dùng `-poly`; nhận ra nhờ **đường đi** của nó thì dùng `-line`.

> **Lưu ý quan trọng với `openstroke69-poly` (phiên bản `-poly` mới nhất):**
> 1. **Trả thẳng tên lớp (`shape_name`) và đa giác khép kín (`vertices`) ở `r.objects`:** tên lớp học động hoàn toàn từ dữ liệu train (`manifest.json["obj_class_names"]` và đa giác nhãn trong `gt/<trang>.json`), không gán cứng tên bộ môn. Khi fine-tune sang bộ lớp mới, lớp trùng tên giữ nguyên trọng số đã học, lớp mới tự khởi tạo lại.
> 2. **Hỗ trợ nét dùng chung & đối tượng chồng nhau:** một nét vách/mặt bích nằm giữa hai khối kề nhau được giữ trong cả hai đối tượng (`shared_strokes`); hai khối vẽ đè lên nhau ở hai cao độ khác nhau vẫn được giữ lại qua lượt nhìn lại (`second_look`).
> 3. **Dùng đúng ngưỡng `prop_thr=0.20` và mức cảnh báo `p_cls < 0.80`:** `r.threshold` chỉ là ngưỡng nét lúc train, không cắt `r.objects` (xem mục [Suy luận và hậu kỳ](#suy-luận-và-hậu-kỳ)).
> 4. **Khi bài toán không có nhãn đa giác `gt/<trang>.json`:** nếu chỉ có nhãn nét nhị phân và dùng hậu kỳ riêng, chọn `openstroke66-poly` (tổng quát tốt bản vẽ xuất nét rời / đa tỉ lệ) hoặc `openstroke62-poly` (bản đối chứng cổ điển).

## Kiến trúc tổng quan

Hai nhánh `-poly` / `-line` dùng chung bộ mã hóa nét, nhánh ảnh ResNet18-FPN, nhánh ảnh CAD và thân vector (PTv3 U-Net + Graph Attention + cổng vùng không gian `4×4`). Điểm khác nhau nằm ở tầng gom đối tượng và đầu ra: `openstroke69-poly` (~19,05M tham số) có thêm tầng đa giác B-Rep 2 pha trả thẳng đối tượng đa lớp khép kín; `openstroke65-line` (~17,65M tham số) giữ đầu ra raw từng nét kèm đồng thuận cạnh kiểu Line-Graph cho nút giao và nét đứt.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (không đọc layer): N nét × (47 đặc trưng + 16 điểm lấy mẫu) + đồ thị nét chạm nhau"/]
  RN["Nhánh ảnh pretrained: ResNet18-FPN (ImageNet, 11,17M)"]
  CAD["Nhánh ảnh CAD: đọc ảnh dọc nét, hai đầu nét + hành lang vuông góc (-poly)"]
  TRUNK["Tầng 1 · Backbone: PTv3 U-Net + Graph Attention × 4 + ngữ cảnh kiểu nét + cổng vùng 4×4"]
  S1["Đầu ra tầng 1: điểm từng nét + điểm liên kết (affinity) giữa hai nét kề nhau"]
  REF_POLY["Tầng 2 (-poly): tinh chỉnh điểm lặp 6 bước + khử phụ thuộc đóng gói CAD & nét trùng"]
  REF_LINE["Tầng 2 (-line): tinh chỉnh điểm lặp, giữ tín hiệu tại nút giao nhiều nhánh"]
  OBJ_POLY["Tầng 3 (-poly): gom nét + liên kết hai thành đối diện (ống hở đầu)"]
  POLY_69["Đầu đa giác B-Rep 2 pha (openstroke69-poly, +1,44M): dựng khối kín dùng chung nét → 76D hình học + RoI 5×5 + 3×PolyGraph → NMS phản đối xứng → 2×PolyGraph trên đồ thị sạch"]
  DASH["Nối nét đứt (-line, 0 tham số): nối đoạn thẳng hàng ≤ 42 pt + kiểm tra vật cản dọc khe"]
  OBJ_LINE["Tầng 3 (-line, openstroke65-line): đồng thuận cạnh Line-Graph 2 bước + gom đối tượng + thống nhất lớp"]
  OUT_POLY[/"Đầu ra openstroke69-poly: r.objects (đa giác khép kín + tên lớp động + p_cls + top2 + nét chung) + r.prob"/]
  OUT_LINE[/"Đầu ra openstroke65-line: xác suất / lớp từng nét (r.prob, r.cls_prob) + liên kết cùng đối tượng (r.edges)"/]

  IN --> RN
  IN --> CAD
  IN --> TRUNK
  RN --> TRUNK
  CAD --> TRUNK
  TRUNK --> S1
  S1 --> REF_POLY --> OBJ_POLY --> POLY_69 --> OUT_POLY
  S1 --> REF_LINE --> OBJ_LINE --> OUT_LINE
  IN -.->|"đầu mút + kiểu nét"| DASH -.-> OBJ_LINE

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef head fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S1,REF_POLY,REF_LINE own
  class OBJ_POLY,POLY_69,OBJ_LINE,DASH head
  class IN,OUT_POLY,OUT_LINE io
```

Xanh dương: phần pretrained có sẵn (ImageNet, BSD-3-Clause). Xanh lá: phần tự viết kế thừa. Cam: các khối gom đối tượng / dựng đa giác. Xám: vào / ra. Nét đứt: tín hiệu phụ.

- **Tầng 1 (backbone):** mã hóa từng nét (MLP trên đặc trưng hình học + Conv1D chạy dọc đường cong) → PTv3 U-Net (64 → 256 kênh, attention trong cửa sổ cục bộ) → 4 lớp Graph Attention (GAT) trên đồ thị nét chạm nhau → ngữ cảnh cụm hình CAD lặp lại (ký hiệu) + thống kê kiểu nét cả trang + **cổng vùng không gian `4×4`** bất biến xoay/lật để phân biệt mặt bằng 2D với sơ đồ 3D hoặc vùng trống trên cùng tờ. Nhánh `-poly` đời mới bổ sung dò hành lang vuông góc đa tỉ lệ (`CorridorContext`) và triệt tiêu phụ thuộc vào cách gộp polyline của phần mềm xuất PDF.
- **Tầng 2 (refinement):** mỗi nét cập nhật điểm dựa trên các nét chạm nó qua hai kênh riêng cho nét cùng kiểu và khác kiểu (màu, độ dày, nét đứt), giúp kéo lại nét bị bỏ sót liền kề đối tượng và hạ điểm nét lẻ bắt nhầm.
- **Tầng 3 & đầu đối tượng:**
  - **Nhánh `-poly` (`openstroke69-poly`):** nối thêm liên kết giữa hai thành song song / cung đồng tâm cho khối không có đường chắn đầu, rồi đưa qua **đầu đa giác B-Rep 2 pha** (dựng đa giác khép kín bảo toàn nét dùng chung → kết hợp 76 đặc trưng hình học/mực nội tại + ảnh RoI `5×5` đối xứng + 3 tầng Graph Transformer → lọc và giải quyết chồng lấn phản đối xứng → 2 tầng Graph Transformer tinh chỉnh trên đồ thị đối tượng sạch). Một file checkpoint duy nhất (~38 MB fp16) trả thẳng đa giác và tên lớp, thay thế hoàn toàn bộ phân loại hậu kỳ cũ.
  - **Nhánh `-line` (`openstroke65-line`):** nối cầu nét đứt thẳng hàng ≤ 42 pt có kiểm tra rào cản vật cản dọc khe (ảnh + giao cắt vector) để không nối xuyên tường/hành lang, tinh chỉnh xác suất cạnh bằng **đồng thuận Line-Graph 2 bước** tại nút giao chữ T / chữ X, gom cụm trên GPU và thống nhất lớp trong cùng đối tượng.

| Phần | `openstroke69-poly` (8 lớp) | `openstroke65-line` (nhị phân / 3 lớp) | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh ResNet18 | 11.166.912 (58,6 %) | 11.166.912 (63,3 %) | Mượn (ImageNet, BSD-3-Clause) |
| Mã hóa nét, nhánh ảnh CAD, backbone, tầng 2 & cổng vùng `4×4` | 6.418.550 | 6.429.811 / 6.433.539 | Tự viết |
| Tầng 3 gom nét / đồng thuận cạnh | 28.558 | 48.117 / 54.737 | Tự viết |
| Đầu đa giác B-Rep 2 pha (`PolyBRepHeadV69` + `geo_skip`) | 1.439.406 (7,6 %) | — | Tự viết |
| **Tổng** | **19.053.426** | **17.644.840 / 17.655.188** | **41,4 % / 36,7 % tự viết** |

Bảng từng lớp, tham số chi tiết và bằng chứng của mỗi phiên bản nằm trong thẻ kiến trúc tương ứng ở `docs/`.

## Kết quả hiện tại

Báo cáo trung thực trên **tập Train**, **tập Val** (tách theo tài liệu PDF, không trùng dự án với Train) và **tập Test (OOD: bản vẽ thực tế ngoài tập huấn luyện)**. Phần nào chưa chấm đầy đủ được ghi rõ.

| Trường hợp | Kiến trúc | Thước đo | Tập Train | Tập Val | Tập Test (OOD) |
|---|---|---|---|---|---|
| **Ống gió — trả thẳng đa giác + tên lớp** *(khối 2D, 7 lớp cơ sở, không hậu kỳ phân loại)* | **`openstroke69-poly`** | Đa giác khớp IoU ≥ 50 % (đúng 7 lớp cơ sở, thuần model `r.objects`, TTA ×1) | **95,56 %** (188 trang; IoU ≥ 75 %: 95,17 %) | **95,15 %** (13 trang; IoU ≥ 75 %: 94,64 %; F2 nét raw 95,4 %; đạt **97,10 %** sau khi người dùng sửa các đối tượng bị cảnh báo `p_cls < 0,80` ở `prop_thr = 0,20`) | Giữ vững bản vẽ chuẩn (2–3 nhiễu nền trên bản vẽ dày lưới); **vượt trội trên bản vẽ xuất nét rời / không mặt bích** (bắt đầy đủ mạng ống ở các bản vẽ mà đời cũ gần như bỏ trắng). Lưu ý: còn một ít đối tượng nhiễu trên bản vẽ âm nhiều ký hiệu tròn/lục giác (8 đối tượng ở bản kiểm thử) |
| Ống gió — chỉ bóc nét + hậu kỳ đa giác *(đối chứng đời cũ)* | `openstroke62-poly` | Đa giác khớp IoU ≥ 50 % sau hậu kỳ (`micro_2m`, ngưỡng 0,50) | **94,65 %** (188 trang, bộ nhãn 6 lớp trước) | **94,64 %** (13 trang, TTA ×8, bộ nhãn cũ; IoU ≥ 75 %: 93,97 %); chấm lại trên cùng tập Val bộ nhãn 7 lớp mới: **95,52 %** (IoU ≥ 75 %: 94,89 %) | Sạch 0 nhiễu trên bản vẽ chuẩn và bản vẽ âm; **nhưng bỏ sót nặng trên bản vẽ xuất nét đơn rời / không mặt bích** |
| **Ống chữa cháy** *(tuyến 1D, 3 lớp)* | **`openstroke63-line`** *(đang triển khai)* | F2 tuyến ống theo chiều dài sau hậu kỳ (ngưỡng 0,50) | **98,47 %** (121 trang) | **95,16 %** (13 trang, TTA ×8); F2 nét raw 95,87 % | 99,9 – 100 % tuyến ống, 0 nhiễu nền; 31/31 trang âm sạch hoàn toàn |
| Ống chữa cháy *(tuyến 1D, 3 lớp — chống nối nhầm qua vật cản)* | `openstroke64-line` | F2 tuyến ống theo chiều dài sau hậu kỳ (ngưỡng 0,20, bộ nhãn đã rà sửa) | Toàn tập 134 trang dương: **98,75 %** (Train + Val, TTA ×1) | **97,40 %** (13 trang, TTA ×8); giảm hơn 50 % lỗi nối nhầm cạnh raw | Tách sạch các cụm nhánh xuyên hành lang và giữ liền mạch nét đứt dài; 30/31 trang âm sạch (còn rò nhẹ 1 trang quy hoạch) |
| **Ống cấp thoát nước** *(tuyến 1D, nhị phân)* | **`openstroke65-line`** | F2 nét raw *(hậu kỳ dựng tuyến chưa chấm trọn bộ)* | **95,64 %** (572 trang, TTA ×1, bản best; 51/52 trang âm sạch 0 pt) | **90,32 %** (81 trang, TTA ×8, ngưỡng 0,40; 90,06 % ở ngưỡng 0,50); **10/10 trang âm sạch 0 pt**; gom đối tượng raw tăng +9,2 điểm % | **94,52 %** (73 trang, TTA ×1; nhóm bản vẽ mặt bằng chuẩn đạt **97,24 %**) |

- Số tập Train chấm TTA ×1. Toàn tập 201 trang của `openstroke69-poly` đạt **95,54 %** (IoU ≥ 50 %) / **95,14 %** (IoU ≥ 75 %).
- Số đo trên bộ nhãn 7 lớp mới không so ngang trực tiếp với bộ nhãn 6 lớp cũ; các mốc đối chứng đã được chấm lại trên cùng tập Val để so sánh công bằng.
- Chi tiết theo lớp, theo trang và đối chứng nằm trong thẻ [OPENSTROKE69](docs/OPENSTROKE69.md), [OPENSTROKE65](docs/OPENSTROKE65.md), [OPENSTROKE64](docs/OPENSTROKE64.md), [OPENSTROKE63](docs/OPENSTROKE63.md), [OPENSTROKE62](docs/OPENSTROKE62.md).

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

Một dict JSON (`.json`, `.json.gz`, `.hvc1.zst` hoặc dict trong bộ nhớ). Model chỉ đọc `payload["shapes"]`:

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
- Một shape là một đơn vị nhãn: không tách hay gộp shape trước khi đưa vào (model tự tách shape ghép nếu cần, xem [docs/INFERENCE.md](docs/INFERENCE.md)).

### Dataset để train cho bài toán mới

Thư mục `data=` gồm:

| Tệp / Thư mục | Bắt buộc cho | Nội dung |
|---|---|---|
| `<trang>.npz` | Mọi kiến trúc | Đặc trưng từng shape, `label` lớp của từng shape (`0` = không thuộc đối tượng, `1 … K-1` = các lớp) và tùy chọn `oinst` mã đối tượng của từng shape (`-1` = không thuộc đối tượng nào) |
| `folds.json` | Mọi kiến trúc | Chia Train / Val theo tài liệu PDF: các trang của cùng một PDF (hoặc cùng dự án) chỉ nằm một phía |
| `manifest.json` | Mọi kiến trúc | Danh sách trang, tên lớp nét (`class_names`) và tên lớp đối tượng đa giác (`obj_class_names`, bắt đầu bằng `"other"`) |
| `gt/<trang>.json` | **`openstroke69-poly`** *(và `openstroke68-poly`)* | Đa giác khép kín và tên lớp của từng đối tượng trên trang; trainer tự dựng cache hình học để học đầu đa giác trực tiếp và phân loại tên lớp động |

- **Số lớp và tên lớp lấy hoàn toàn từ dataset**, không cần khai báo trong code. Với `openstroke69-poly`, nếu thiếu `obj_class_names` trong `manifest.json`, trainer tự rút tên lớp từ `gt/*.json`; khi nạp trọng số từ một model đã train sang bộ lớp khác, lớp trùng tên được giữ nguyên phần đã học.
- **Nhãn chỉ đến từ dataset.** Khung train chỉ tăng cường dữ liệu (xoay, lật, đổi kiểu nét, bung polyline, cắt phóng, cắt ghép…), không tự sinh hay tự gom nhãn. Muốn định nghĩa đối tượng theo cách nào thì ghi `oinst` (và `gt/*.json` với `-poly` mới) lúc dựng dataset.
- **Trang không có `oinst`** (với bài toán chỉ bóc nét): toàn bộ nét đối tượng của trang được coi là **một** đối tượng; trainer in cảnh báo khi dataset trộn trang có và không có `oinst`.
- Trang âm (không có đối tượng nào) nên có trong cả Train và Val để model học không bắt nhầm.

## Train

Train trên GPU, cú pháp `key=value` như YOLO / OpenOBB (notebook mẫu: [colab/OpenStroke_train.ipynb](colab/OpenStroke_train.ipynb)):

```bash
# Khối 2D — trả thẳng đa giác khép kín + tên lớp động (cần gt/<trang>.json trong dataset)
openstroke train data=datasets/block_data model=openstroke69-poly epochs=20 name=block_v69 scores=true

# Tuyến 1D — nhị phân hoặc nhiều lớp
openstroke train data=datasets/line_data model=openstroke65-line epochs=15 name=line_v65 scores=true
```

- `model=<tên kiến trúc>`: ghi tường minh tên kiến trúc (khuyến nghị `openstroke69-poly` hoặc `openstroke65-line`). Bí danh `openstroke-poly` / `openstroke-line` vẫn trỏ tới bản 60 để giữ tương thích script cũ.
- `model=<file.pt>` (hoặc `weights=`): fine-tune / warm-start, tự ưu tiên trọng số EMA. Có thể nâng đời trực tiếp: ví dụ `model=openstroke69-poly weights=os66_best.pt` hoặc `model=openstroke65-line weights=os63_best.pt`; các khối mới khởi tạo bằng 0 nên bước đầu giữ nguyên kết quả bản trước.
- `scores=true`: train xong tự chấm `best.pt` trên mọi trang của dataset → `<fold>/all_scores.npz` (với `openstroke69-poly` lưu kèm danh sách đối tượng đa giác khép kín). Lệnh `openstroke scores` để chấm lại checkpoint khác.
- `steps=auto` (mặc định): một epoch = một lượt phủ hết các trang Train, nên dataset lớn tự train lâu hơn với cùng số epoch. Ghi `steps=<số>` để cố định.
- `cache=<thư mục>`: khuyến nghị truyền rõ khi train `openstroke69-poly` để tái dùng bộ đệm đa giác và đặc trưng giữa các lần chạy.
- Khung train tự chọn kiểu số (`bf16` / `fp16` / `fp32`), mức tiết kiệm VRAM và số cửa sổ mỗi lượt theo GPU đang dùng; có EMA, warmup + cosine LR, resume, patience, `results.csv` / `results.png`, tự tạo `best_deploy.pt` / `last_deploy.pt` (EMA, fp16, ~35–38 MB) và in bảng tốc độ triển khai ở cuối log.
- Biến môi trường tùy chọn: `OPENSTROKE_ASYNC_SAVE=0` (ghi checkpoint đồng bộ), `OPENSTROKE_PROFILE_STEPS=N` (đo thời gian từng bước), `OPENSTROKE_AMP=bf16|fp16|fp32` (ép kiểu số).

## Đọc log khi train

Mỗi cột là **loss trung bình từ đầu epoch, chưa nhân trọng số**, càng thấp càng tốt. Loss tổng là tổng có trọng số của các cột; trọng số của từng phiên bản ghi trong thẻ kiến trúc tương ứng.

| Cột | Viết tắt của | Câu hỏi model đang học | Có ở |
|---|---|---|---|
| `bce` | Binary Cross-Entropy | Nét này có thuộc đối tượng không? Nét dài có trọng số lớn hơn; bỏ sót nét đối tượng bị phạt nặng hơn | cả hai |
| `lovasz` | Lovász loss | Tập nét model chọn trùng tập nét đúng bao nhiêu (xấp xỉ 1 − IoU theo chiều dài) | cả hai |
| `pipe` / `role` | ống / vai trò | Có phải đối tượng không / thuộc lớp nào. Chỉ hiện khi có từ 3 lớp; đã nằm trong `bce` và `lovasz`. Nhầm lớp không kéo điểm "là đối tượng" xuống | `-line` |
| `pg` | Page Gate | Trang/cửa sổ đang xét có đối tượng nào không? | `-line` |
| `reg` | Spatial Region Gate | Mỗi ô trong lưới `4×4` của trang có chứa đối tượng không? Giúp tách mặt bằng 2D khỏi vùng trống / sơ đồ 3D | `v65-line`, `v66–v69-poly` |
| `fgb` | Foreground Boundary | Hai nét chạm nhau có cùng thuộc đối tượng không? Không để điểm của nét đối tượng lan sang nét nền nằm sát | `-line` |
| `s1` | Stage-1 | Backbone (tầng 1) tự nhận ra đối tượng được chưa. Bằng `bce + lovasz` chấm ở tầng 1, nên luôn lớn hơn từng cột | cả hai |
| `aff` | Affinity | Hai nét kề nhau có nên nối với nhau không, kể cả khi khác màu hay độ dày | cả hai |
| `oc` | Object Completeness | Đối tượng có bị thiếu cạnh không? Phạt nét yếu nhất của mỗi đối tượng | `-poly` |
| `obj<N>` | Object-centric loss (`N` = phiên bản) | Gom nét thành đối tượng có đúng không: hai nét có cùng đối tượng không, cụm có khớp đối tượng thật không, và bài tập khôi phục đối tượng bị xóa bớt nét | cả hai |
| `poly69` *(hoặc `poly68`)* | Polygon B-Rep loss | Khối đa giác khép kín có phải đối tượng thật không, thuộc **lớp nào**, khớp IoU bao nhiêu, và hai khối chồng lên nhau thì giữ cả hai hay loại một | `v68–v69-poly` |

**Cách đọc:**
- Nhìn xu hướng qua các epoch; mỗi cột có thang riêng, không so cột này với cột kia. Với `openstroke69-poly`, điểm quyết định trên Val là **`poly50` / `poly75`** (F2 đa giác khép kín theo đúng lớp); với `-line` và `-poly` cũ là **F2 nét** (và F2 gom đối tượng).
- `bce`, `lovasz` giảm mà F2 Val đứng yên: model đang học thuộc trang train.
- `pg`, `reg` không giảm: dễ bắt nhầm trên trang hoặc vùng không có đối tượng.
- `aff`, `obj<N>` đứng yên khi `bce` giảm: chọn nét tốt lên nhưng gom đối tượng chưa tốt lên.
- `poly69` giảm đều cùng `poly50` / `poly75` tăng trên Val: đầu đa giác đang học tách nền và phân lớp tốt.
- Mốc nhanh: `bce` đoán bừa 50/50 ≈ 0,69; `lovasz` 0,20 nghĩa là tập nét chọn trùng tập đúng khoảng 80 %.

## Suy luận và hậu kỳ

```python
from openstroke import OpenStroke

model = OpenStroke("best_deploy.pt")      # nạp một lần: tự gộp Conv + BN, AMP và channels_last trên GPU
model.warmup()                            # tùy chọn, làm ấm khi service khởi động
for r in model.predict(payload, prop_thr=0.20):   # dict, bytes, file .json / .json.gz / .hvc1.zst, thư mục, glob hoặc list
    # Model khối đời mới (openstroke69-poly / openstroke68-poly): trả thẳng đối tượng + tên lớp
    for o in r.objects or []:
        o["shape_name"]      # tên lớp đối tượng học từ dataset (vd. "Duct", "Elbow", "Tee"...)
        o["vertices"]        # đa giác khép kín [(x, y), ...], đơn vị pt
        o["p_cls"]           # độ chắc của lớp được chọn (< 0.80 -> đưa người duyệt xem lại)
        o["top2_name"]       # lớp có khả năng thứ hai (gợi ý sửa nhanh khi cảnh báo)
        o["strokes"]         # chỉ số các nét tạo nên đối tượng
        o["shared_strokes"]  # các nét viền dùng chung với đối tượng kề bên

    # Kết quả raw từng nét (có ở mọi model; là đầu ra chính của -line và -poly đời cũ)
    r.prob          # (N,) xác suất từng shape (N tính sau khi tách shape ghép)
    r.cls_prob      # (N, K) xác suất từng lớp nét, hoặc None với model nhị phân
    r.class_names   # tên lớp nét lưu trong checkpoint
    r.valid         # (N,) shape có hình học được chấm (shape rỗng = False)
    r.threshold     # ngưỡng nét tham khảo lưu trong checkpoint (không tự cắt r.prob hay r.objects)
    r.edges         # (cặp nét (E, 2), xác suất (E,)) liên kết cùng đối tượng, hoặc None
    r.speed         # {"preprocess": ms, "inference": ms, "postprocess": ms}
    r.to_dict(compact=True)                # dict gọn để trả qua HTTP; Results.from_dict(...) để đọc lại
```

**Tự chọn theo máy, luôn ghi log.** Lúc nạp có một dòng cho biết GPU, kiểu số, số cửa sổ mỗi lượt và VRAM trống. Mỗi lần phải hạ xuống (hết VRAM, kiểu số lỗi, không dùng được GPU) có một dòng `WARNING`; nếu đã rơi về CPU thì trang nào cũng nhắc lại. Service đọc `model.describe()["fallbacks"]` (rỗng = chạy đủ tốc độ) để đưa vào health check. Logger tên `openstroke`; app không cấu hình logging thì in ra stderr.

Tham số hay dùng của `predict`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `prop_thr` | `None` (= 0,20 với `v69`) | **Ngưỡng nét khi dựng `r.objects`**: nét có xác suất từ mức này mới được dùng để dựng đối tượng. Cần bản mới hơn 0.69.8 |
| `tta` | `1` | Số hướng xoay / lật chấm rồi lấy trung bình (1 – 8). Triển khai dùng 1 |
| `include_edges` | `True` | Trả liên kết giữa các cặp nét. Đặt `False` khi chỉ cần `r.objects` hoặc `r.prob`: kết quả nhẹ hơn nhiều |
| `stream` | `False` | Trả từng trang một, tốn ít RAM khi có nhiều trang |

**Ngưỡng nên dùng với `openstroke69-poly` (`r.objects`):** `prop_thr=0.20`; đối tượng có `p_cls < 0.80` thì đưa người dùng xem lại, gợi ý sẵn lớp thứ hai (`top2_name`); từ 25 % đối tượng của trang bị như vậy thì nhắc rà cả trang. `r.threshold` chỉ là ngưỡng nét lúc train, không ảnh hưởng `r.objects`. Lưu ý `r.objects == []` (trang không có đối tượng) khác với `r.objects is None` (checkpoint không có đầu dựng đa giác).

**Dựng API:** API phải nhận `prop_thr` và chuyển xuống `predict(..., prop_thr=prop_thr)`; không làm vậy thì mọi client bị khoá ở mức mặc định của gói đang cài.

➜ Đủ mọi tham số, định dạng `r.objects`, mã API mẫu, cách đổi chỉ số nét về shape gốc và các lỗi hay gặp: **[docs/INFERENCE.md](docs/INFERENCE.md)**.

```bash
openstroke predict model=best_deploy.pt source=pages/ save_json=true   # lưu .json kèm r.objects mỗi trang
openstroke predict model=best_deploy.pt source=pages/ save=true        # lưu .npz raw từng nét (không gồm r.objects)
openstroke strip model=runs/run1/fold0/best.pt half=true               # checkpoint gọn để giao đi (fp16, bỏ tham số train)
openstroke profile model=best_deploy.pt source=page.json.gz            # đo thời gian từng bước trên máy triển khai
python -m openstroke.endpoint best_deploy.pt                           # endpoint HTTP tham chiếu (cho model chỉ chấm nét)
```

- Nhiều trang tốn ít RAM: `model.predict("pages/", stream=True)`. Chỉ cần `r.objects` gọn nhẹ: `include_edges=False`.
- **Checkpoint:** một file `.pt` tự mang kiến trúc, trọng số EMA, danh sách đặc trưng, tên lớp (`class_names` / `obj_class_names`), cỡ cửa sổ, ngưỡng tham khảo và TTA. Code lệch bộ đặc trưng thì báo lỗi ngay, không trả số sai.
- **Hậu kỳ** (không cần PyTorch, chạy tách khỏi `predict`):
  - **Khối 2D đời mới (`openstroke69-poly`):** `r.objects` đã trả thẳng đa giác khép kín kèm tên lớp cơ sở, **không cần bộ phân loại hậu kỳ**. Riêng bài toán ống gió có thể gọi thêm hàm hậu tố hình học siêu nhẹ `openstroke.poly_brep.apply_hvac_suffixes_v68` nếu cần gán thêm hậu tố chi tiết (chuyển vuông-tròn, góc cút, miệng gió nằm lồng bên trong thân ống).
  - **Khối 2D đời cũ (`openstroke62-poly` / `openstroke66-poly`):** `openstroke.hvac_micro` (`micro_2m`) dựng đa giác; `openstroke.obj_groups.promote_dash_chains` gom lại các chuỗi nét đứt rất nhỏ dựa trên liên kết `r.edges`.
  - **Tuyến 1D (`openstroke65-line` / `openstroke64-line` / `openstroke63-line`):** `openstroke.line_decoder` (`decode_fire_network`) dựng tuyến, tách ống song song, đặt nút giao và phụ kiện, thống nhất lớp dọc cả tuyến.
  - **Thang máng cáp / busway:** hệ `TRAY` trong app (`phu_kien_thang_mang/`) nhận diện co, tê, côn thu bằng luật hình học từ nét thật. Cần model phân lớp nét có lớp `cable_tray`, `thang_mang_cap` hoặc `busway`. Đang thử nghiệm, chưa chấm độ chính xác.
  - Xuất gói hậu kỳ độc lập cho module sản phẩm: `python tools/export_duct_post.py --profile duct` hoặc `--profile fire`.
  - Hậu kỳ hiện được tinh chỉnh cho các trường hợp đã làm; bài toán mới có thể dùng thẳng `r.objects` (`openstroke69-poly`) hoặc `r.prob` + `r.edges` (`openstroke65-line`).

## Tốc độ và `compile`

`compile=True` (hoặc `OPENSTROKE_COMPILE=1`; mặc định tắt) chạy `torch.compile` cho nhánh ảnh. Kết quả giữ nguyên; lần gọi đầu mất 1 – 3 phút để biên dịch nên chỉ hợp với tiến trình chạy lâu như server. Hỗ trợ từ `openstroke51-poly` và `openstroke58-line` trở lên; GPU cũ hơn sm_70 hoặc CPU tự bỏ qua kèm cảnh báo.

```python
model = OpenStroke("best_deploy.pt", compile=True)
```

Trên CPU (compile tắt, TTA ×1, Intel Core thế hệ 13/14, 10 luồng; trang A1 2384 × 1684 pt, model chỉ chấm nét):

| Trang | Shape | Mỗi trang | Tiền xử lý | Model | Hậu xử lý raw |
|---|---:|---:|---:|---:|---:|
| Nhỏ | 8.965 | **1,0 s** | 0,12 s | 0,87 s | 0,01 s |
| Lớn | 338.458 | **32,8 s** | 2,3 s | 30,0 s | 0,5 s |

Với `openstroke69-poly`, thời gian dựng khối đa giác ở `postprocess` phụ thuộc số đối tượng trên trang (khoảng 1 – 12 s trên CPU tùy mật độ). Đo trên máy của bạn: `python tools/bench_cpu_compile.py --model best_deploy.pt --pages small.json.gz large.json.gz --repeat 3`. Trên GPU, cuối mỗi lần train trainer tự đo `best_deploy.pt` với compile tắt và bật, ghi vào log và `result.json`.

## Kiến trúc khuyến nghị

| `model=` | Trạng thái | Đầu ra chính | Dùng khi | Tài liệu |
|---|---|---|---|---|
| **`openstroke69-poly`** | **Khuyến nghị chính (Khối 2D)** | **`r.objects` (đa giác khép kín + tên lớp động)** & `r.prob` | Mọi bài toán khối 2D mới có nhãn đa giác `gt/*.json`: không cần hậu kỳ phân loại riêng, giữ nét viền dùng chung, tổng quát bản vẽ lạ / xuất nét rời | [OPENSTROKE69](docs/OPENSTROKE69.md) |
| **`openstroke65-line`** | **Khuyến nghị chính (Tuyến 1D)** | `r.prob`, `r.cls_prob`, `r.edges` *(cần hậu kỳ dựng tuyến)* | Mọi bài toán tuyến 1D mới (nhị phân hoặc `K` lớp): thêm cổng vùng `4×4` tách mặt bằng 2D / sơ đồ 3D và đồng thuận cạnh nút giao chữ T / chữ X | [OPENSTROKE65](docs/OPENSTROKE65.md) |
| `openstroke66-poly` | Lựa chọn chỉ bóc nét (Khối 2D) | `r.prob`, `r.edges` *(nhị phân, cần hậu kỳ)* | Bài toán khối 2D **không có nhãn đa giác `gt/*.json`**, nhưng cần tổng quát tốt bản vẽ xuất nét đơn rời / đa tỉ lệ | [OPENSTROKE66](docs/OPENSTROKE66.md) |
| `openstroke62-poly` | Bản triển khai cũ / đối chứng (Khối 2D) | `r.prob`, `r.edges` *(nhị phân, cần hậu kỳ)* | Giữ tương thích luồng hậu kỳ đa giác cũ (`micro_2m`); không khuyến nghị cho bản vẽ xuất nét rời không mặt bích | [OPENSTROKE62](docs/OPENSTROKE62.md) |
| `openstroke63-line` | Bản triển khai cũ / đối chứng (Tuyến 1D) | `r.prob`, `r.cls_prob`, `r.edges` | Bản đã chốt triển khai trước đó cho ống chữa cháy 3 lớp; `openstroke64-line` và `openstroke65-line` kế thừa trực tiếp từ bản này | [OPENSTROKE63](docs/OPENSTROKE63.md) |
| `openstroke64-line` | Bản trung gian (Tuyến 1D) | `r.prob`, `r.cls_prob`, `r.edges` | Đã chứng minh chống nối nhầm qua vật cản dọc khe hở; nay được kế thừa toàn bộ trong `openstroke65-line` | [OPENSTROKE64](docs/OPENSTROKE64.md) |

Các kiến trúc trung gian (`openstroke63-poly`, `openstroke67-poly`, `openstroke68-poly`) và các đời cũ (`openstroke28` … `openstroke61`) vẫn nạp và train được để đối chứng nhưng không khuyến nghị dùng cho dự án mới. Mỗi thẻ `docs/OPENSTROKE<N>.md` ghi bằng chứng, giả thuyết, kiến trúc theo lớp, lệnh train và kết quả thật của phiên bản đó; sổ cái thí nghiệm ở [research/LEDGER.md](research/LEDGER.md).

## Test

Chạy trên CPU với dữ liệu tổng hợp, không cần GPU:

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests
```

## Cấu trúc repo

| Thư mục / Tệp | Nội dung |
|---|---|
| `openstroke/` | Thư viện: `infer.py` (`OpenStroke`), `results.py`, `endpoint.py`, `models/`, `engine/` (train), `cli.py` |
| `openstroke/poly_brep_v69.py`, `poly_brep.py` | Bộ dựng đa giác khép kín B-Rep & hậu tố hình học nhẹ cho `openstroke69-poly` / `openstroke68-poly` |
| `openstroke/hvac_micro.py`, `obj_groups.py`, `line_decoder.py` | Hậu kỳ (không cần PyTorch): dựng đa giác đời cũ và tuyến 1D |
| `phu_kien_thang_mang/` | Hậu kỳ phụ kiện thang máng cáp / busway (co, tê, côn thu), dùng trong app |
| `docs/` | Thẻ kiến trúc từng phiên bản, tài liệu suy luận (`INFERENCE.md`) và chuẩn đánh giá |
| `colab/` | Notebook train GPU mẫu |
| `tools/` | Script dựng dữ liệu, đánh giá, đo tốc độ, xuất gói hậu kỳ |
| `app/` | App xem và thử model (nét, đối tượng `r.objects` trực tiếp, kết quả hậu kỳ) |
| `tests/` | Kiểm thử hồi quy chạy CPU |

## License

Proprietary, xem [LICENSE](LICENSE). Thành phần bên thứ ba (MIT, BSD-3-Clause, Apache-2.0): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
