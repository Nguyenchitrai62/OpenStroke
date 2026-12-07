# OpenStroke

Thư viện phân loại nét vector từ lệnh vẽ PDF bản vẽ CAD. Đầu vào là **lệnh vẽ vector của một trang** (`split_countfire` JSON: hình học, màu, độ dày, nét đứt, fill); đầu ra là **kết quả raw: xác suất từng shape** (kèm xác suất cạnh cùng object và điểm cụm nếu checkpoint có đầu tương ứng).

**Thiết kế tách biệt cho triển khai dịch vụ (giống OpenOBB):**
- **Không cần truyền hệ (`mode`) khi suy luận:** model đọc thuần lệnh vẽ vector; loại nét cần bóc hoàn toàn do dữ liệu huấn luyện quyết định (HVAC, FIRE, PLUMBING hay bộ dữ liệu tuỳ biến đều dùng chung một API).
- **Trả kết quả raw, hậu kỳ tách thành module riêng:** `OpenStroke.predict(...)` chỉ nạp model, suy luận và trả kết quả raw (không import hay chạy bất kỳ logic hậu kỳ nào), thuận tiện host độc lập từng model thành microservice.
- Không dùng Ultralytics; không import PyMuPDF (AGPL). Kiến trúc mới nhất đã kiểm chứng đầy đủ trên GPU: **`openstroke58`** (`E173 ep14 @0,35`, **bản thực chiến HVAC khuyến nghị**: `openstroke57` + cân bằng gradient thân–refiner theo cửa sổ & khử nhiễu biên độ rộng + tách kênh cùng/chéo kiểu nét + ngữ cảnh mẫu CAD lặp trong refiner), **`openstroke57`** (`E172 best @0,45`, kỷ lục Val13 & sạch FP: nối lại gradient thân + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng), chuỗi **`openstroke51`–`openstroke56`** (`E166`–`E171`), **`openstroke49`** (`E162` kỷ lục **FIRE 3 lớp**, `E160` mốc **PLUMBING**, `E164` công thức `OpenStroke50`: đầu vào không mất thông tin + `ribbon_aug`), và **`openstroke48`** (`E155`). Kiến trúc nền: **`openstroke46`** — **một kiến trúc vector+ảnh phổ quát duy nhất** (`PTv3 U-Net + CADStemV2 2048px + 4-layer edge_style GAT + 18D graph_topo_uni`) với **đầu ra động theo dữ liệu huấn luyện** (tự nhận nhị phân hoặc `K` lớp bất kỳ + `class_names` từ `manifest.json`, hỗ trợ chuyển giao trọng số xuyên hệ; preset FIRE 3 lớp là **`openstroke47`**). Checkpoint `openstroke48` / `openstroke49` / `openstroke51` / `openstroke52` / `openstroke53` / `openstroke54` / `openstroke55` / `openstroke56` / `openstroke57` / `openstroke58` nạp trực tiếp (`model=<.pt>`).

---

## Kết quả

### HVAC (không layer — chấm đồng thời Raw Val13 + Object cuối sau hậu kỳ trên `Train-188 + Val-13 + OOD7`)

Độ chính xác nét (raw model) chấm trên 13 trang Val giữ ngoài theo PDF (`e13_v7_clean`, **GT5** nhãn tay + **VW8** Viewer đã rà, TTA ×8, ngưỡng tốt nhất từng bản). Độ chính xác **object cuối sau hậu kỳ mới nhất** (`openstroke.hvac_faces`) chấm đủ trên **Train-188 + Val-13 + OOD7** (`0875-MVAC`, `PDF da ghep`, `VME p2/p3`, `9062`, `M-MH`, `MB TH4`).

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

- Bản HVAC thực chiến khuyến nghị: **`openstroke58` (`E173 ep14 @0,35`)**, cân bằng tốt nhất giữa Val13 LIVE (`POLY50 91,75%`, `GT5 94,82%`) và tổng quát OOD7 (`0875 EAG = 0 pt`, `VME 58/52`, `PDF ghép R 0,446` chỉ `3 fp`, `0` cặp fitting chồng lấn trên `4.022` object). Bản **`openstroke57` (`E172 best @0,45`)** giữ kỷ lục Val13 (`POLY50 92,16%`, `POLY75 90,96%`, chỉ `347 FP`) nhưng recall OOD thấp hơn `E173`.

### FIRE 3 lớp (`other` / `main` / `branch`, không layer, Val13 giữ ngoài: 4 GT + 9 LAN, TTA ×8)

| Model (Run) | Tập train | Raw F2 (Pipe / Main / Branch) | Sau hậu kỳ Line F2 (All / Main / Branch / Fitting) | Trang sập / Âm | Tài liệu |
|---|---|---:|---:|---:|---|
| **`openstroke49` (`E162 best`, mới nhất — vượt `E154`)** | `fire_3cls_v5` (`140p`) | **`0,957 / 0,882 / 0,927`** *(`@0,10`; `last`: `0,955 / 0,889 / 0,927`)* | **`0,952 / 0,930 / 0,933 / 0,867`** *(`SQL4 0,964`; Train 36p LIVE: `0,980 / 0,935 / 0,951 / 0,903`)* | **`0 / 13`** · **`31 / 31`** sạch | [OPENSTROKE49](docs/OPENSTROKE49.md) |
| `openstroke47` (`E154 best`, thân `openstroke46`) | `fire_3cls_v4` (`140p`) | `0,932 / 0,853 / 0,905` *(`@0,10`)* | `0,947 / 0,943 / 0,915 / 0,852` *(v5 `@0,20`, `SQL4 0,969`)* | `0 / 13` · `31 / 31` sạch | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E153 best`, thân `openstroke46`) | `fire_3cls_v3` (`80p`) | `0,919 / 0,833 / 0,888` *(`@0,30`)* | `0,916 / 0,762 / 0,882 / —` *(v2 `@0,30`)* | `1 / 13` | [OPENSTROKE47](docs/OPENSTROKE47.md) |
| `openstroke47` (`E152`, thân `openstroke46`) | `fire_3cls_v1` (`33p`) | `0,855 / 0,792 / 0,799` | — | `3 / 13` | [OPENSTROKE47](docs/OPENSTROKE47.md) |

- Bản FIRE tốt nhất: **`openstroke49` (`E162`, khuyến nghị deploy `best_deploy.pt` hoặc `last_deploy.pt` ở `@0,40–0,50`)**, vượt mạnh `E154` ở cả Raw (`Pipe 0,957`, `Main 0,882`, `Branch 0,927`) lẫn sau hậu kỳ (`LnAll 0,952`, `Main 0,930`, `Branch 0,933`, `Fitting 0,867`, `SQL4 0,964`, `Train 36p` LIVE `LnAll 0,980`), `0/13` trang sập và `31/31` trang âm sạch (`0 pt` FP).

### PLUMBING (không layer — mốc hiện hành)

| Model (Run) | Tập dữ liệu | Raw F2 (Val39) | Sau hậu kỳ Line F2 / Fitting | Oracle hậu kỳ | Trạng thái | Tài liệu |
|---|---|---:|---:|---:|---|---|
| **`openstroke49` (`E160`)** | `plumbing_v5` (39p Val đóng băng) | **`0,748`** | **`0,775`** / **`0,474`** | **`0,985`** | Mốc `v49`, chờ nâng cấp lên `v58` | [OPENSTROKE49](docs/OPENSTROKE49.md) |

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
| `openstroke58` / `openstroke57` / `openstroke56` / `openstroke55` / `openstroke54` / `openstroke53` / `openstroke52` / `openstroke51` / `openstroke49` / `openstroke48` / `openstroke46` / `openstroke47` (hoặc `openstroke28`…`openstroke45`) | Kiến trúc theo version, kèm công thức train mặc định, khởi tạo mới |
| `<file>.pt` | Fine-tune: kế thừa kiến trúc & công thức từ checkpoint, cờ dòng lệnh thắng |

```bash
# MỘT kiến trúc openstroke46 duy nhất (tự nhận số lớp & class_names từ dữ liệu huấn luyện!)
# 1. HVAC (nhị phân + object heads)
openstroke train \
    model=openstroke46 \
    data=datasets/e13_v4 \
    epochs=20 \
    name=train_os46_hvac

# 2. FIRE 3 lớp: 0=other / 1=main / 2=branch (hoặc fine-tune trực tiếp model=best_hvac.pt)
openstroke train \
    model=openstroke47 \
    data=datasets/fire_3cls_v4 \
    epochs=20 \
    name=train_os46_fire3
```

---

## Các kiến trúc

| `model=` | Ý chính | Tài liệu |
|---|---|---|
| **`openstroke58`** *(`E173`, khuyến nghị HVAC)* | `openstroke57` + cân bằng gradient thân–refiner & khử nhiễu biên độ rộng + tách kênh cùng/chéo kiểu nét + ngữ cảnh mẫu CAD lặp trong refiner | [OPENSTROKE58](docs/OPENSTROKE58.md) |
| **`openstroke57`** *(`E172`, kỷ lục Val13)* | `openstroke56` + nối lại gradient thân + nhánh ảnh stride-2 tại đầu mút thật + mở kênh chạm hình kín + ngữ cảnh mẫu CAD lặp đồng dạng | [OPENSTROKE57](docs/OPENSTROKE57.md) |
| `openstroke56` *(`E171`: dừng sớm ep5)* | `openstroke54` + loss đủ cạnh object | [OPENSTROKE56](docs/OPENSTROKE56.md) |
| `openstroke55` *(`E170`: H190 bác bỏ)* | `openstroke54` + attention theo thứ tự vẽ và gộp chuỗi vẽ cùng kiểu nét trong thân | [OPENSTROKE55](docs/OPENSTROKE55.md) |
| `openstroke54` *(`E169`: F2 nét 0,959)* | `openstroke53` + loss liên kết có cặp nền–nền + mẫu âm dãy ô đỗ xe khi train | [OPENSTROKE54](docs/OPENSTROKE54.md) |
| `openstroke53` *(`E168`)* | `openstroke52` với khối cứu nét đọc thêm liên kết chạm 2,5 pt và thứ tự vẽ; thân giữ đồ thị liên kết cũ | [OPENSTROKE53](docs/OPENSTROKE53.md) |
| `openstroke52` *(`E167`)* | `openstroke51` với kênh cứu nét theo khe đầu nét (đầu nét nằm trên nét kia, mọi kiểu nét) + che nét ngắn của object khi train; tính lại khi backward cho các khối trên liên kết | [OPENSTROKE52](docs/OPENSTROKE52.md) |
| `openstroke51` *(`E166`: POLY50 91,81%)* | Thân sạch `openstroke48` + khôi phục đầu mút thật + GAT 2 đầu mút riêng theo `layer_1` trực quan (màu + độ dày + kiểu vẽ, 0 PDF layer) + `Layer1AffinityNet` không confirmation bias + bộ tinh chỉnh belief lặp `K=6` (`BeliefMasking`) | [OPENSTROKE51](docs/OPENSTROKE51.md) |
| **`openstroke49`** *(`E162` FIRE / `E160` PLUMBING)* | `openstroke48` + polyline T-junction + nhánh ảnh stride-2 + cổng kiểu nét/trang + cầu CC; công thức `OpenStroke50` (`E164`) đầu vào không mất thông tin + `ribbon_aug` | [OPENSTROKE49](docs/OPENSTROKE49.md) · [OPENSTROKE50](docs/OPENSTROKE50.md) |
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
