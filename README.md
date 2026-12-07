# OpenStroke

Phân loại **từng nét vector** của một trang PDF bản vẽ CAD. Đầu vào là các lệnh vẽ vector của trang (hình học, màu, độ dày,
nét đứt, fill); đầu ra là **xác suất của từng shape** (nhị phân, hoặc `K` lớp tùy dữ liệu train), kèm xác suất hai nét thuộc
cùng một đối tượng nếu checkpoint có đầu ra đó. Train, predict và đọc kết quả theo cùng kiểu với OpenOBB / YOLO.

- Model chỉ trả kết quả raw; dựng đối tượng từ các nét (polygon, tuyến ống...) là bước hậu kỳ riêng, không chạy trong `predict`.
- Ảnh cho nhánh ảnh do model tự vẽ lại từ vector: không cần file PDF hay ảnh trang khi suy luận.
- Không phụ thuộc Ultralytics, package không import PyMuPDF (AGPL); chỉ dùng thành phần MIT / BSD / Apache-2.0.
- Kiến trúc mới nhất đã kiểm chứng đầy đủ trên GPU: **`openstroke58`** (`E173 ep14 @0,35`, **bản thực chiến HVAC khuyến nghị**, cân bằng tốt nhất giữa Val13 và tổng quát OOD7), **`openstroke57`** (`E172 best @0,45`, kỷ lục Val13 & sạch FP), cùng chuỗi nâng cấp **`openstroke51`–`openstroke56`** (`E166`–`E171`), **`openstroke49`** (`E162` kỷ lục **FIRE 3 lớp**, `E160` mốc **PLUMBING**, `E164` công thức `OpenStroke50`), **`openstroke48`** (`E155`), và nền thống nhất **`openstroke46`** / **`openstroke47`**. Xem chi tiết ở bảng Kết quả bên dưới.

## Kết quả

### HVAC (không layer — chấm đồng thời Raw Val13 + Object cuối sau hậu kỳ trên `Train-188 + Val-13 + OOD7`)

Độ chính xác nét (raw model) chấm trên 13 trang Val giữ ngoài theo PDF (`e13_v7_clean`, **GT5** nhãn tay AI_Takeoff + **VW8** Viewer đã rà, TTA ×8, ngưỡng tốt nhất từng bản). Độ chính xác **object cuối sau hậu kỳ mới nhất** (`openstroke/hvac_faces.py`) chấm đủ trên **Train-188 + Val-13 + OOD7** (`0875-MVAC`, `PDF da ghep`, `VME p2/p3`, `9062`, `M-MH`, `MB TH4`).

#### 1. So sánh các phiên bản model HVAC (cùng hậu kỳ mới nhất, ngưỡng công bằng)

| Model (Run) | F2 nét raw (Val13 @best) | Val13 LIVE `POLY50` (GT5 / VW8) | Val13 `POLY75` | Tóm tắt OOD7 sau hậu kỳ | Tài liệu |
|---|---:|---|---:|---|---|
| **`openstroke58` (`E173 ep14 @0,35`, khuyến nghị thực chiến)** | `0,953` *(`best 0,954`)* | **`91,75%`** (`94,82%` / `89,48%`) | `90,38%` | **Siêu sạch & recall cao nhất:** `0875` `3 fp` (`EAG = 0 pt`, `R 0,650`); `PDF ghép` `3 fp` (`R 0,446`); `VME 58/52`; `9062 / M-MH / MB TH4: 0 fp`; **`0`** cặp fitting chồng lấn trên `4.022` object (5 bản OOD) | [OPENSTROKE58](docs/OPENSTROKE58.md) |
| **`openstroke57` (`E172 best @0,45`, kỷ lục Val13 & sạch FP)** | `0,957` *(`ep10 0,958`)* | **`92,16%`** (`95,00%` / `90,07%`, chỉ `347 FP`) | **`90,96%`** | `0875` `3 fp` (`EAG = 0 pt`), nhưng recall OOD thấp hơn `E173` (`VME 51/44`, `PDF ghép R 0,377`) | [OPENSTROKE57](docs/OPENSTROKE57.md) |
| `openstroke51` (`E166 last @0,80`) | `0,954` | `91,81%` (`94,04%` / `90,16%`) | `90,56%` | `0875` `9 fp` *(`@0,70`; `@0,95 EAG = 0 pt`)*, `PDF ghép` `2–3 fp`, `VME 55/51` | [OPENSTROKE51](docs/OPENSTROKE51.md) |
| `openstroke54` (`E169`) | **`0,959`** *(`best`; `ep14 0,952`)* | `91,34%` *(`ep14 @0,80`: `94,16%` / `89,26%`)* | `90,06%` | `@0,50`: `VME 57/51`, `PDF ghép R 0,446` (`5 fp`), nhưng `0875` nổ `20 fp` (`EAG 518 pt`) | [OPENSTROKE54](docs/OPENSTROKE54.md) |
| `openstroke52` (`E167 last @0,90`) | `0,952` | `91,58%` (`94,30%` / `89,56%`) | `90,35%` | `@0,95` sạch ô đỗ xe (`280 pt`), ngưỡng thấp còn nhiễu `EAG` | [OPENSTROKE52](docs/OPENSTROKE52.md) |
| `openstroke50` (`E164`, lossless + `ribbon_aug` trên `v49`) | `0,951` *(`last 0,949`; `noaug 0,954`)* | `91,09%` *(`last @0,65`: `94,10%` / `88,86%`)* | `89,90%` | Giữ `91–92%` recall stress `ribbon` (bản cũ `0%`); còn nhiễu `0875 *AG` | [OPENSTROKE50](docs/OPENSTROKE50.md) |
| `openstroke48` (`E155 @0,60`) | `0,949` | `90,66%` (`91,95%` / `89,68%`) | `89,48%` | Hạ `0875 *G` `35×` (`2 pt`), `MB TH4 0,981`; mù ống dải tam giác (`ribbon 0%`) | [OPENSTROKE48](docs/OPENSTROKE48.md) |

#### 2. Độ chính xác object cuối toàn tập `ALL-201` (`Train-188 + Val-13`) & OOD7 (hậu kỳ mới nhất)

| Nhóm dữ liệu (Cohort) | Số trang / Object GT | `POLY50` (`P` / `R`) | `POLY75` | `FULL95` | Ghi chú |
|---|---:|---|---:|---:|---|
| **`ALL-201 Oracle GT` (toàn tập, đầu vào nét chuẩn)** | `201p` / `80.792` | **`96,02%`** (`P 97,23%`, `R 95,72%`) | **`95,63%`** | **`94,09%`** | Trần hậu kỳ hiện hành (`FP 2.205`, `-20` nhờ lọc nửa ống `Duct` trùng lặp) |
| — **`Train-188` Oracle** (`GT-Train 20p` / `VW-Train 168p`) | `188p` / `77.561` | **`96,11%`** (`GT 97,18%` / `VW 96,06%`) | `95,75%` | `94,61%` | `P 97,47%`, `R 95,77%` |
| — **`Val-13` Oracle** (`GT-Val 5p` / `VW-Val 8p`) | `13p` / `3.231` | **`93,83%`** (`GT 95,24%` / `VW 92,78%`) | `92,88%` | `84,92%` | `P 91,65%`, `R 94,40%` |
| **`Val-13 LIVE`** (`openstroke58` `E173 ep14 @0,35`) | `13p` / `3.231` | **`91,75%`** (`GT 94,82%` / `VW 89,48%`) | `90,38%` | `65,08%` | `P 86,30%`, `R 93,22%` (`E172 best @0,45`: `92,16%`, `347 FP`) |
| **`OOD LIVE`** (`openstroke58` `E173 ep14 @0,35`) | `OOD7` + `C3-CH01` | `0875 R 0,650`, `PDF ghép R 0,446`, `VME 58/52` | — | — | `0875 EAG = 0 pt`, `9062 / M-MH / MB TH4 = 0 fp`, `0` fitting chồng lấn, `C3-CH01` bắt đủ **`280/280`** `Miệng gió` (`0` nửa ống `Duct` trùng lặp) |

- Bản HVAC thực chiến khuyến nghị là **`openstroke58` (`E173 ep14 @0,35`)**: đạt cân bằng tốt nhất giữa Val13 LIVE (`POLY50 91,75%`, `GT5 94,82%`) và tổng quát OOD7 (`0875 EAG = 0 pt`, `VME 58/52`, `PDF ghép R 0,446` chỉ `3 fp`, `0` cặp fitting chồng lấn trên `4.022` object). Bản **`openstroke57` (`E172 best @0,45`)** giữ kỷ lục Val13 (`POLY50 92,16%`, `POLY75 90,96%`, chỉ `347 FP`) nhưng recall OOD thấp hơn `E173`.

### FIRE 3 lớp (`other` / `main` / `branch`, không layer)

13 trang val giữ ngoài train theo PDF (**4 GT + 9 LAN**), 31 trang âm khó, F2 theo chiều dài, TTA ×8.

| Model (Run) | Tập train | Raw F2 (Pipe / Main / Branch) | Sau hậu kỳ Line F2 (All / Main / Branch / Fitting) | Trang sập / Âm | Tài liệu |
|---|---|---:|---:|---:|---|
| **`openstroke49` (`E162 best`, mới nhất — vượt `E154`)** | `fire_3cls_v5` (`140p`) | **`0,957 / 0,882 / 0,927`** *(`@0,10`; `last`: `0,955 / 0,889 / 0,927`)* | **`0,952 / 0,930 / 0,933 / 0,867`** *(`SQL4 0,964`; Train 36p LIVE: `0,980 / 0,935 / 0,951 / 0,903`)* | **`0 / 13`** · **`31 / 31`** sạch | [OPENSTROKE49](docs/OPENSTROKE49.md) |
| `openstroke47` (`E154 best`, thân `openstroke46`) | `fire_3cls_v4` (`140p`) | `0,932 / 0,853 / 0,905` *(`@0,10`)* | `0,947 / 0,943 / 0,915 / 0,852` *(v5 `@0,20`, `SQL4 0,969`)* | `0 / 13` · `31 / 31` sạch | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E153 best`, thân `openstroke46`) | `fire_3cls_v3` (`80p`) | `0,919 / 0,833 / 0,888` *(`@0,30`)* | `0,916 / 0,762 / 0,882 / —` *(v2 `@0,30`)* | `1 / 13` | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E152`, thân `openstroke46`) | `fire_3cls_v1` (`33p`) | `0,855 / 0,792 / 0,799` | — | `3 / 13` | [OPENSTROKE47](docs/OPENSTROKE47.md) |

- Bản FIRE tốt nhất hiện tại là **`openstroke49` (`E162`, khuyến nghị deploy `best_deploy.pt` hoặc `last_deploy.pt` ở `@0,40–0,50`)**: vượt mạnh `E154` ở cả Raw (`Pipe +0,026`, `Main +0,032`, `Branch +0,025`) lẫn sau hậu kỳ (`LnAll 0,952`, `Main 0,930`, `Branch 0,933`, `Fitting 0,867`, `SQL4 0,964`, `Train 36p` LIVE `LnAll 0,980`), `0/13` trang sập và `31/31` trang âm sạch (`0 pt` FP).

### PLUMBING (không layer — mốc hiện hành)

| Model (Run) | Tập dữ liệu | Raw F2 (Val39) | Sau hậu kỳ Line F2 / Fitting | Oracle hậu kỳ | Trạng thái | Tài liệu |
|---|---|---:|---:|---:|---|---|
| **`openstroke49` (`E160`)** | `plumbing_v5` (39p Val đóng băng) | **`0,748`** | **`0,775`** / **`0,474`** | **`0,985`** | Mốc `v49`, chờ nâng cấp lên `v58` | [OPENSTROKE49](docs/OPENSTROKE49.md) |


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
| **`openstroke58`** *(`E173`, khuyến nghị HVAC)* | `openstroke57` + cân bằng gradient thân–refiner theo cửa sổ & khử nhiễu biên độ rộng (`[-7,5,-0,5]` + hãm trần mềm `z0`) + tách kênh cùng/chéo kiểu nét (`chan_a/chan_b`) + ngữ cảnh mẫu CAD lặp trong refiner (`tpl_belief_v58`) | [OPENSTROKE58](docs/OPENSTROKE58.md) |
| **`openstroke57`** *(`E172`, kỷ lục Val13)* | `openstroke56` + nối lại gradient thân qua belief refiner + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng (`CongruentTemplateContext`) | [OPENSTROKE57](docs/OPENSTROKE57.md) |
| `openstroke56` *(`E171`: dừng sớm ep5)* | `openstroke54` + loss đủ cạnh object (soft-min logit các nét của mỗi object GT; nhắm cạnh ngắn bị sót) | [OPENSTROKE56](docs/OPENSTROKE56.md) |
| `openstroke55` *(`E170`: H190 bác bỏ)* | `openstroke54` + attention theo thứ tự vẽ (`seqno`) và gộp chuỗi vẽ cùng kiểu nét trong thân (khởi tạo 0) | [OPENSTROKE55](docs/OPENSTROKE55.md) |
| `openstroke54` *(`E169`: F2 nét 0,959, H189 bác bỏ)* | `openstroke53` + loss liên kết có cặp nền–nền + mẫu âm dãy ô đỗ xe khi train (chặn nét thừa lan trên nền) | [OPENSTROKE54](docs/OPENSTROKE54.md) |
| `openstroke53` *(`E168`: H188 vùng xám)* | `openstroke52` với khối cứu nét đọc thêm liên kết chạm 2,5 pt và thứ tự vẽ; thân giữ đồ thị liên kết cũ | [OPENSTROKE53](docs/OPENSTROKE53.md) |
| `openstroke52` *(`E167`: H187 vùng xám)* | `openstroke51` với kênh cứu nét theo khe đầu nét (đầu nét nằm trên nét kia, mọi kiểu nét) thay cho cổng cùng `layer_1` + chạm đầu–đầu, che nét ngắn của object khi train; tính lại khi backward cho các khối trên liên kết (VRAM) | [OPENSTROKE52](docs/OPENSTROKE52.md) |
| `openstroke51` *(`E166`: POLY50 91,81%)* | Thân sạch v48 + khôi phục đầu mút thật (`L/32 → 0,014 pt`) + GAT 2 đầu mút riêng theo `layer_1` trực quan + mạng tương đồng hình thái không confirmation bias + bộ tinh chỉnh belief lặp `K=6` (`BeliefMasking`, 0 PDF layer, đầu vào không mất thông tin) | [OPENSTROKE51](docs/OPENSTROKE51.md) |
| **`openstroke49`** *(`E162` FIRE / `E160` PLUMBING)* | v48 + polyline T-junction + nhánh ảnh stride-2 + cổng kiểu nét/trang + cầu CC có cổng; công thức v50 (`E164`) đầu vào không mất thông tin + `ribbon_aug` | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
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
