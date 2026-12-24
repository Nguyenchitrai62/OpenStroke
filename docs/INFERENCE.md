# Tham số suy luận và triển khai

Tài liệu tham chiếu cho người gọi model trong Python và người dựng API. Bản tóm tắt nằm ở mục "Suy luận và hậu kỳ" của README.

- [Dùng nhanh](#dùng-nhanh)
- [Ngưỡng: dùng số nào, đặt ở đâu](#ngưỡng-dùng-số-nào-đặt-ở-đâu)
- [Tham số của `predict`](#tham-số-của-predict)
- [Tham số khi nạp model](#tham-số-khi-nạp-model)
- [Kết quả trả về](#kết-quả-trả-về)
- [Chỉ số nét khi có shape ghép](#chỉ-số-nét-khi-có-shape-ghép)
- [Đổi ngưỡng mà không chạy lại cả trang](#đổi-ngưỡng-mà-không-chạy-lại-cả-trang)
- [Dựng API](#dựng-api)
- [Dòng lệnh và biến môi trường](#dòng-lệnh-và-biến-môi-trường)
- [Lỗi hay gặp](#lỗi-hay-gặp)

> `prop_thr` và `build_objects` cần bản **mới hơn 0.69.8**. Bản cũ hơn báo `unexpected keyword argument 'prop_thr'` và luôn dựng đối tượng ở 0,35. Xem bản đang cài: `python -c "import openstroke; print(openstroke.__version__)"`.

## Dùng nhanh

```python
from openstroke import OpenStroke

model = OpenStroke("best_deploy.pt")            # nạp một lần khi khởi động
r = model.predict("page.json.gz", prop_thr=0.20)[0]

for o in r.objects or []:                       # model khối khép kín (từ openstroke68-poly) trả sẵn đối tượng
    can_xem_lai = o["p_cls"] < 0.80             # model không chắc về lớp: đưa cho người duyệt
    print(o["shape_name"], o["p_cls"], can_xem_lai, o["vertices"])
```

Model tuyến 1D (`-line`) và model khối đời cũ không có `r.objects` (bằng `None`): lấy nét bằng `r.selected(nguong)` rồi chạy hậu kỳ.

## Ngưỡng: dùng số nào, đặt ở đâu

Có ba ngưỡng khác nhau. Nhầm giữa chúng là lỗi hay gặp nhất.

| Ngưỡng | Làm gì | Nên dùng | Đặt ở đâu |
|---|---|---|---|
| **Ngưỡng nét** `prop_thr` | Nét có xác suất từ mức này trở lên mới được dùng để dựng đối tượng. Đối tượng không dựng được thì mất hẳn, không có cảnh báo | **0,20** (mặc định) | Truyền vào `predict`. Phải chạy phía có model |
| **Mức cảnh báo** theo `p_cls` | Đối tượng có độ chắc của lớp dưới mức này cần người xem lại | **0,80** | Phía nhận kết quả, đổi lúc nào cũng được, không cần gọi lại model |
| `r.threshold` | Ngưỡng nét tốt nhất lúc train, ghi trong checkpoint | Chỉ tham khảo | Không ảnh hưởng `r.objects`; `predict` không tự cắt gì theo số này |

**Vì sao `prop_thr` thấp như vậy.** Hạ từ 0,35 xuống 0,20 cho thêm đối tượng, phần thừa thường có `p_cls` thấp nên người duyệt thấy và xoá được, còn đối tượng bị bỏ ngay từ đầu thì không ai biết mà thêm. Trên tập Val, sau khi người dùng sửa đúng mọi đối tượng bị cảnh báo, F2 đối tượng tăng từ 0,967 lên 0,971, số đối tượng sót giảm từ 130 còn 116, số phải xem tăng từ 31 lên 36 mỗi trang. Dưới 0,20, tường kiến trúc bắt đầu thành đối tượng mà không bị cảnh báo.

- Không có người duyệt: giữ `prop_thr` trong khoảng 0,20 – 0,35, chất lượng ngang nhau.
- **Cảnh báo cả trang** khi từ 25 % đối tượng của trang có `p_cls` dưới 0,80: model không quen kiểu bản vẽ, nên rà cả đối tượng không bị đánh dấu.
- Không cần thêm ngưỡng lọc theo `score`: model đã bỏ đối tượng dưới 0,45 bên trong, và đổi mức này trong khoảng 0,25 – 0,65 gần như không đổi kết quả.
- Model tuyến 1D: truyền ngưỡng cho `r.selected(nguong)` hoặc cho hậu kỳ. Mỗi checkpoint có mức tốt nhất riêng, chấm lại khi đổi checkpoint.

## Tham số của `predict`

```python
model.predict(source, prop_thr=None, tta=1, include_edges=True, include_groups=True, stream=False, ...)
```

Trả về `list[Results]`, mỗi trang một phần tử, kể cả khi chỉ có một trang.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `source` | bắt buộc | dict một trang, `bytes` (JSON hoặc HVC1, nén hay không), đường dẫn `.json` / `.json.gz` / `.hvc1.zst` / `.hvc1.gz`, thư mục, glob, hoặc list trộn các loại trên |
| `prop_thr` | `None` | Ngưỡng nét khi dựng đối tượng, 0 – 1. `None` = mức mặc định của model: 0,20 với `openstroke69-poly`, 0,25 với `openstroke68-poly`. Model khối đời cũ hơn và mọi model `-line` chỉ chấm nét: truyền vào không báo lỗi nhưng không có tác dụng, đặt ngưỡng ở `r.selected(nguong)` hoặc ở hậu kỳ |
| `tta` | `1` | Số hướng xoay / lật chấm rồi lấy trung bình (1 – 8). Thời gian tăng gần theo số này. Triển khai dùng 1 |
| `include_edges` | `True` | Trả liên kết "cùng đối tượng" giữa các cặp nét. Rất nặng với trang lớn: đặt `False` nếu chỉ dùng `r.objects` hoặc `r.prob` |
| `include_groups` | `True` | Trả cụm nét của model đời cũ có đầu cụm. Model mới không có, đặt gì cũng được |
| `stream` | `False` | `True` = trả generator, xử lý từng trang, tốn ít RAM khi có nhiều trang |
| `batch` | `None` | Số cửa sổ mỗi lượt trên GPU. `None` = tự chọn; hết bộ nhớ thì tự hạ về 1 |
| `device` | `None` | Đổi thiết bị, model được nạp lại. Nên đặt lúc nạp |
| `compile` | `None` | Như khi nạp. Đổi giữa chừng làm nạp lại model |
| `canonicalize` | `True` | Tách shape ghép (nhiều đoạn rời trong một lệnh vẽ) trước khi chấm. Đặt `False` khi phía gọi đã tự tách, xem [Chỉ số nét](#chỉ-số-nét-khi-có-shape-ghép) |
| `include_info` | `False` | Kèm dữ liệu hình học trung gian ở `r.info` để gỡ lỗi |
| `on_stage` | `None` | Hàm `(tên bước, đã xong, tổng)` để báo tiến độ |
| `save`, `save_json` | `False` | Ghi kết quả ra `<project>/<name>/<trang>.npz` hoặc `.json`. File `.npz` chỉ có kết quả từng nét, **không có `objects`**: cần đối tượng thì dùng `save_json` |
| `project`, `name`, `exist_ok` | `runs/predict`, `predict`, `False` | Nơi ghi; `exist_ok=True` dùng lại thư mục cũ |
| `verbose` | `False` | In số nét và thời gian từng trang |
| `mode` | `None` | Chỉ cho checkpoint đời cũ, bỏ qua |

## Tham số khi nạp model

```python
model = OpenStroke("best_deploy.pt", device="cuda:0", compile=False)
model.warmup()      # trang đầu tiên không phải chờ khởi tạo GPU
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `device` | tự chọn | `"cpu"`, `"cuda"`, `"cuda:1"` hoặc số GPU. Không có GPU dùng được thì chạy CPU |
| `batch` | tự chọn | Số cửa sổ mỗi lượt: 4 trên GPU, 1 trên CPU |
| `threads` | của PyTorch | Số luồng CPU |
| `workers` | `1` | Chia trang cho nhiều tiến trình CPU. Model đời mới bỏ qua tham số này |
| `compile` | tắt | `True` = `torch.compile` nhánh ảnh. Lần đầu mất 1 – 3 phút, chỉ hợp với server chạy lâu |
| `fuse` | `True` | Gộp Conv + BN để chạy nhanh hơn, không đổi kết quả |

`model.describe()` cho biết kiến trúc, thiết bị, độ chính xác số, tên lớp đang dùng; nên trả thông tin này ở API kiểm tra sức khoẻ.

## Kết quả trả về

| Thuộc tính | Nội dung |
|---|---|
| `r.prob` | `(N,)` xác suất từng shape. `N` là số shape **sau khi tách shape ghép**, có thể lớn hơn số shape gửi lên, xem [Chỉ số nét](#chỉ-số-nét-khi-có-shape-ghép) |
| `r.valid` | `(N,)` `False` với shape rỗng, không được chấm |
| `r.selected(nguong)` | Chỉ số shape hợp lệ có `prob >= nguong` |
| `r.cls_prob`, `r.class_names` | Xác suất và tên lớp của từng nét; `None` với model nhị phân |
| `r.edges` | `(cặp (E, 2), xác suất (E,))`, hoặc `None` |
| `r.objects` | Danh sách đối tượng khép kín, hoặc `None` khi model không dựng đối tượng. **Danh sách rỗng khác `None`**: trang không có đối tượng nào |
| `r.arch`, `r.threshold`, `r.speed` | Kiến trúc, ngưỡng tham khảo, thời gian từng bước (ms) |

Mỗi đối tượng trong `r.objects`:

| Khoá | Nội dung |
|---|---|
| `shape_name`, `class_id` | Lớp được chọn |
| `vertices` | Đa giác khép kín, pt, gốc trên bên trái, không lặp lại điểm đầu. Các đối tượng có thể chồng lên nhau: ống ở hai cao độ vẽ đè nhau thì cả hai đều được trả |
| `p_cls` | Độ chắc của lớp được chọn. Dùng để cảnh báo |
| `top2_name`, `top2_p` | Lớp có khả năng thứ hai. Khi model sai lớp thì khoảng 4/5 trường hợp lớp này là đúng, nên đưa làm gợi ý sửa nhanh |
| `score`, `p_other` | Độ chắc đây là đối tượng thật, và phần bù của nó |
| `iou` | Model tự đoán đa giác khớp đối tượng thật bao nhiêu |
| `is_open` | Đối tượng có một đầu để hở trên bản vẽ |
| `strokes` | Chỉ số các shape tạo nên đối tượng, cùng cách đánh số với `r.prob` |
| `shared_strokes`, `borrowed_strokes`, `rescued_strokes` | Trong `strokes`: nét dùng chung nhiều đối tượng, nét chỉ mượn một đoạn ngắn, nét điểm thấp được lấy lại để khép viền |

### Trả qua HTTP

```python
d = r.to_dict(compact=True, min_prob=0.05, include_edges=False)   # gọn: chỉ nét có prob >= min_prob
r2 = Results.from_dict(d)                                          # phía nhận: from openstroke import Results
```

`min_prob` chỉ bớt số nét gửi đi (nét không gửi coi là 0). Nó **không** đổi đối tượng và không thay cho `prop_thr`.

## Chỉ số nét khi có shape ghép

Nhiều PDF gộp vài đoạn rời vào một lệnh vẽ. Model tách chúng ra trước khi chấm, nên `r.prob`, `r.edges` và `strokes` đánh số theo shape **đã tách**. Trang không có shape ghép thì trùng với shape gửi lên. Cần chỉ số của shape gốc thì tự tách trước để có bảng đổi:

```python
from openstroke.geometry import canonicalize_shapes

shapes, goc = canonicalize_shapes(payload["shapes"], return_parents=True)     # goc[i] = shape gốc của shape đã tách thứ i
r = model.predict({**payload, "shapes": shapes}, canonicalize=False, prop_thr=0.20)[0]
for o in r.objects:
    net_goc = sorted({int(goc[s]) for s in o["strokes"]})
```

Kết quả giống hệt khi để model tự tách. API nên làm bước này và trả kèm bảng `goc` (hoặc đổi chỉ số trước khi trả), vì client có thể đang dùng một bản luật tách khác.

## Đổi ngưỡng mà không chạy lại cả trang

Phần lớn thời gian là chấm nét. Giữ lại trạng thái của trang thì đổi `prop_thr` chỉ phải dựng lại đối tượng:

```python
from openstroke import Predictor

p = Predictor("best_deploy.pt")
out = p.predict_payload(payload, prop_thr=0.20, keep_state=True)
objects = out["objects"]
nhieu_hon = p.build_objects(out["poly_state"], 0.10)["objects"]     # giống hệt chạy lại từ đầu ở 0,10
```

`poly_state` giữ đặc trưng của trang trong bộ nhớ (cả GPU): chỉ giữ một vài trang, xong thì bỏ. Dùng cho công cụ có thanh kéo ngưỡng; API thông thường không cần.

## Dựng API

Ngưỡng nét phải đi được từ client xuống `predict`, nếu không mọi client bị khoá ở mức mặc định của gói đang cài. Ví dụ FastAPI:

```python
import threading
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from openstroke import OpenStroke

app = FastAPI()
model = OpenStroke("best_deploy.pt")
model.warmup()
lock = threading.Lock()                      # một model chỉ chạy một trang tại một thời điểm


@app.post("/predict")
async def predict(request: Request, prop_thr: float | None = Query(None, ge=0.0, le=1.0),
                  min_prob: float = Query(0.05, ge=0.0, le=1.0), include_edges: bool = False):
    body = await request.body()              # JSON hoặc HVC1, nén gzip / zstd đều đọc được
    return await run_in_threadpool(run, body, prop_thr, min_prob, include_edges)


def run(body, prop_thr, min_prob, include_edges):
    try:
        with lock:
            r = model.predict(body, prop_thr=prop_thr, include_edges=include_edges)[0]
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"prop_thr": prop_thr, **r.to_dict(compact=True, min_prob=min_prob, include_edges=include_edges)}
```

Khi thêm vào một API đã có, chỉ cần hai chỗ: nhận thêm tham số `prop_thr` (mặc định `None`) và chuyển nó vào `predict(..., prop_thr=prop_thr)`. Giữ `None` làm mặc định thì client cũ không phải sửa gì, và nâng gói là tự có mức khuyến nghị mới.

- Nhiều tiến trình hoặc nhiều GPU: mỗi tiến trình nạp một model riêng.
- **Chỉ số nét** trả về theo shape đã tách. Client cần biết nét gốc thì API trả kèm bảng đổi, xem [Chỉ số nét](#chỉ-số-nét-khi-có-shape-ghép).
- Trả lại `prop_thr` đã dùng và phiên bản gói trong response, để về sau biết kết quả được dựng ở mức nào.
- `python -m openstroke.endpoint` là endpoint thử cho model chỉ chấm nét: nó chưa nhận `prop_thr` và không trả `objects`.

## Dòng lệnh và biến môi trường

```bash
openstroke predict model=best_deploy.pt source=pages/ tta=1 include_edges=false save_json=true
```

Lệnh `predict` nhận `model`, `source`, `tta`, `batch`, `device`, `threads`, `compile`, `include_groups`, `include_edges`, `save`, `save_json`, `project`, `name`, `exist_ok`, `verbose`. Lệnh này **chưa có `prop_thr`**: luôn dùng mức mặc định của model; cần mức khác thì gọi từ Python.

| Biến | Ý nghĩa |
|---|---|
| `OPENSTROKE_COMPILE` | `1` = bật `compile` khi code không truyền tham số |
| `OPENSTROKE_AMP` | `bf16`, `fp16` hoặc `fp32`: ép độ chính xác số trên GPU thay cho mức tự chọn |

## Lỗi hay gặp

| Hiện tượng | Nguyên nhân |
|---|---|
| `unexpected keyword argument 'prop_thr'` | Gói 0.69.8 trở về trước. Nâng gói |
| Đổi `min_prob` hoặc `threshold` mà đối tượng không đổi | Hai số này không tham gia dựng đối tượng. Dùng `prop_thr` |
| `r.objects` là `None` | Checkpoint chỉ chấm nét (`-line`, hoặc khối đời cũ). Chạy hậu kỳ |
| Truyền `prop_thr` qua HTTP mà kết quả y như cũ | API bỏ qua tham số lạ. Kiểm API đã chuyển xuống `predict` chưa |
| `strokes` trỏ nhầm nét, hoặc `len(r.prob)` khác số shape | Trang có shape ghép, chỉ số theo shape đã tách. Đổi về shape gốc bằng bảng `goc` |
| Response quá lớn | `include_edges=False` và `to_dict(compact=True)` |
