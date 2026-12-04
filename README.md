# OpenStroke

Phân loại **từng nét vector** của một trang PDF bản vẽ CAD. Đầu vào là các lệnh vẽ vector của trang (hình học, màu, độ dày,
nét đứt, fill); đầu ra là **xác suất của từng shape** (nhị phân, hoặc `K` lớp tùy dữ liệu train), kèm xác suất hai nét thuộc
cùng một đối tượng nếu checkpoint có đầu ra đó. Train, predict và đọc kết quả theo cùng kiểu với OpenOBB / YOLO.

- Model chỉ trả kết quả raw; dựng đối tượng từ các nét (polygon, tuyến ống...) là bước hậu kỳ riêng, không chạy trong `predict`.
- Ảnh cho nhánh ảnh do model tự vẽ lại từ vector: không cần file PDF hay ảnh trang khi suy luận.
- Không phụ thuộc Ultralytics, package không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD / Apache-2.0.
- Kiến trúc đã kiểm chứng mới nhất: **`openstroke46`** (PTv3 U-Net trên token nét + nhánh ảnh CNN + đồ thị nối giữa các nét; số lớp đầu ra tự lấy theo dữ liệu train — dùng cho cả **HVAC** nhị phân lẫn **FIRE 3 lớp** qua preset **`openstroke47`**). Kiến trúc mới nhất **`openstroke58`** (chờ train GPU `E173`), **`openstroke57`** (`E172`), **`openstroke56`** (`E171`), **`openstroke55`** (`E170`), **`openstroke54`** (`E169`), **`openstroke53`** (`E168`), **`openstroke52`** (`E167`), **`openstroke51`** (`E166`), **`openstroke49`** (`E164`, công thức `OpenStroke50`) và **`openstroke48`** (`E155`), xem bảng HVAC.

## Kết quả

### HVAC (không layer)

13 trang val giữ ngoài train theo PDF trên `e13_v4` (**GT5**: 5 trang nhãn tay AI_Takeoff + **VW8**: 8 trang Viewer đã rà), F2 theo chiều dài nét (ưu tiên recall), TTA ×8.

| Model (Run) | F2 nét (raw) | OOD `VNG-2` raw ↓ | Val13 F2 object (GT5 / VW8) | Tài liệu |
|---|---:|---:|---|---|
| **`openstroke49` (`E164`, công thức `OpenStroke50`: đầu vào không mất thông tin + `ribbon_aug`)** | 0,949 *(best)* / 0,946 *(last)* | — | — | [OPENSTROKE49](docs/OPENSTROKE49.md), [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` (`E155`) | 0,9487 *(@0,65)* | — | 0,909 / 0,856 *(hậu kỳ, `v7_val`)* | [OPENSTROKE48](docs/OPENSTROKE48.md) |
| `openstroke46` (`E151`) | 0,943 *(last @0,70)* / 0,947 *(best)* | **505 pt** | **0,929 / 0,821** *(hậu kỳ v15, `v6_val`; v9 `v4_val`: 0,926 / 0,784)* | [OPENSTROKE46](docs/OPENSTROKE46.md) |
| `openstroke45` (`E150`) | **0,948** *(best @0,65)* | 5.575 pt *(last)* | 0,911 / 0,776 *(hậu kỳ v8, `v4_val`)* | [OPENSTROKE45](docs/OPENSTROKE45.md) |
| `openstroke44` (`E149`) | 0,945 | 9.499 pt | 0,901 / 0,770 *(hậu kỳ v6, `v4_val`)* | [OPENSTROKE44](docs/OPENSTROKE44.md) |
| `openstroke41` (`E145`) | 0,943 | 6.282 pt | 0,905 / 0,788 *(hậu kỳ v8, `v4_val`)* | [OPENSTROKE41](docs/OPENSTROKE41.md) |

- Bản HVAC tốt nhất hiện tại là **`E151` (`openstroke46`, `last.pt` ep 20 EMA, `@0,70`)**: giảm 91 % nhiễu OOD `VNG-2` so với `openstroke45`; qua hậu kỳ HVAC v15 (`openstroke/hvac_faces.py`) đạt Val13 LIVE **0,864** (`GT5 0,929` / `VW8 0,821` trên `score_pack_v6_val`; trên `score_pack_v4_val` hậu kỳ v13/v14 đạt `GT5 0,932`), `MB TH4` LIVE **0,980** (`135/135`), `UAT_clean` `11/11` Tee. Điểm yếu raw còn lại là thanh nan miệng gió `0875` `*G` (`2.668 pt`, hậu kỳ v14/v15 lọc sạch).

### FIRE 3 lớp (`other` / `main` / `branch`, không layer)

13 trang val giữ ngoài train theo PDF (**4 GT + 9 LAN**, khớp từng byte trên `fire_3cls_v3` / `fire_3cls_v4`), F2 theo chiều dài, TTA ×8.

| Model (Run) | Tập train | Raw F2 (Pipe / Main / Branch) | Sau hậu kỳ Line F2 (All / Main / Branch) | Trang sập | Tài liệu |
|---|---|---:|---:|---:|---|
| **`openstroke47` (`E154 best`, thân `openstroke46`)** | `fire_3cls_v4` (140p) | **0,932 / 0,853 / 0,905** *(@0,10)* | **0,947 / 0,943 / 0,915** *(v5 @0,20)* | **0 / 13** | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E153 best`, thân `openstroke46`) | `fire_3cls_v3` (80p) | 0,919 / 0,833 / 0,888 *(@0,30)* | 0,916 / 0,762 / 0,882 *(v2 @0,30; v4 @0,20: 0,927 / 0,890)* | 1 / 13 | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E152`, thân `openstroke46`) | `fire_3cls_v1` (33p) | 0,855 / 0,792 / 0,799 | — | 3 / 13 | [OPENSTROKE47](docs/OPENSTROKE47.md) |

- Bản FIRE tốt nhất hiện tại là **`E154` (`openstroke47` trên thân `openstroke46`, `best_deploy.pt` ep 18 EMA, khuyến nghị `@0,20`)**: Raw Pipe `0,929` / Main `0,852` / Branch `0,902`; qua hậu kỳ FIRE v5 (`openstroke/line_decoder.py`, 0 layer) đạt **Line All `0,947`**, **Main `0,943`**, **Branch `0,915`**, **Macro `0,929`**, **Fittings `0,852`** (`last.pt` tương đương: Line All `0,947`). Đối chiếu SQLite GT người vẽ thật trên 4 trang Val LIVE đạt **0,969**; **0** đường giả trên toàn bộ 31 trang âm khó.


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
- `model=<tên kiến trúc>` (`openstroke28` … `openstroke58`): khởi tạo mới theo công thức mặc định của kiến trúc đó.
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
| **`openstroke58`** *(chờ GPU `E173`)* | `openstroke57` + cân bằng gradient thân–refiner theo cửa sổ & khử nhiễu biên độ rộng (`[-7,5,-0,5]` + hãm trần mềm `z0`) + tách kênh cùng/chéo kiểu nét (`chan_a/chan_b`) + ngữ cảnh mẫu CAD lặp trong refiner (`tpl_belief_v58`) | [OPENSTROKE58](docs/OPENSTROKE58.md) |
| **`openstroke57`** *(`E172`)* | `openstroke56` + nối lại gradient thân qua belief refiner + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng (`CongruentTemplateContext`) | [OPENSTROKE57](docs/OPENSTROKE57.md) |
| `openstroke56` *(chờ GPU `E171`)* | `openstroke54` + loss đủ cạnh object (soft-min logit các nét của mỗi object GT; nhắm cạnh ngắn bị sót) | [OPENSTROKE56](docs/OPENSTROKE56.md) |
| `openstroke55` *(`E170`: H190 bác bỏ)* | `openstroke54` + attention theo thứ tự vẽ (`seqno`) và gộp chuỗi vẽ cùng kiểu nét trong thân (khởi tạo 0) | [OPENSTROKE55](docs/OPENSTROKE55.md) |
| `openstroke54` *(`E169`: F2 nét 0,957, H189 bác bỏ)* | `openstroke53` + loss liên kết có cặp nền–nền + mẫu âm dãy ô đỗ xe khi train (chặn nét thừa lan trên nền) | [OPENSTROKE54](docs/OPENSTROKE54.md) |
| `openstroke53` *(chờ GPU `E168`)* | `openstroke52` với khối cứu nét đọc thêm liên kết chạm 2,5 pt và thứ tự vẽ; thân giữ đồ thị liên kết cũ | [OPENSTROKE53](docs/OPENSTROKE53.md) |
| `openstroke52` *(chờ GPU `E167`)* | `openstroke51` với kênh cứu nét theo khe đầu nét (đầu nét nằm trên nét kia, mọi kiểu nét) thay cho cổng cùng `layer_1` + chạm đầu–đầu, che nét ngắn của object khi train; tính lại khi backward cho các khối trên liên kết (VRAM) | [OPENSTROKE52](docs/OPENSTROKE52.md) |
| `openstroke51` *(chờ GPU `E166r`)* | Thân sạch v48 + khôi phục đầu mút thật (`L/32 → 0,014 pt`) + GAT 2 đầu mút riêng theo `layer_1` trực quan + mạng tương đồng hình thái không confirmation bias + bộ tinh chỉnh belief lặp `K=6` (`BeliefMasking`, 0 PDF layer, đầu vào không mất thông tin) | [OPENSTROKE51](docs/OPENSTROKE51.md) |
| `openstroke49` | v48 + polyline T-junction + nhánh ảnh stride-2 + cổng kiểu nét/trang + cầu CC có cổng; công thức v50 đầu vào không mất thông tin + `ribbon_aug` | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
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
