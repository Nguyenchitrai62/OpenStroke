# OpenStroke50: OpenStroke49 + đầu vào không mất thông tin (tắt F270) + học bất biến bằng augmentation

Sổ cái: F279 (lỗi của E163 trên bản vẽ lạ, thiết kế, kỳ vọng). Giả thuyết: H182, H183 (E164, E164c).
Code: `openstroke/ribbon.py` (`resolve`, `enabled`, `cache_tag`), `openstroke/data.py` (`ribbonize_window`, `heavy_pen_window`,
`triangulated_ribbon`), `openstroke/train.py` (`ribbon_canon`, `ribbon_aug`, `heavy_pen`), `openstroke/infer.py` (`Predictor.ribbon_canon`),
`tools/eval_ood_hvac.py` + `tools/ood_hvac_layers.json` (đánh giá mù trên PDF lạ). Test: `tests/test_f279_ribbon.py`.
Model: `model=openstroke49` (cùng mạng, công thức F279 tự bật).

Ký hiệu: Val13 = GT5 + VW8 đóng băng của `e13_v7_clean`. OOD5 = 5 PDF HVAC không thuộc train / val (bảng mục 1). `bg_FP` = chiều dài nét nền bị
chọn ở ngưỡng 0,65, TTA ×1; `duct_R` = phần chiều dài nét trên layer ống được chọn. Hai số OOD lấy layer PDF làm **GT thay thế**
(model không đọc layer), chỉ dùng so sánh giữa các model, không phải F2 thật.

## 1. Bằng chứng (E163 = OpenStroke49 HVAC mới nhất, E155 = OpenStroke48)

| Đo | E155 | E163 | Nguồn |
|---|---|---|---|
| Val13 F2 nét (TTA ×8) | 0,9487 | 0,950 (bằng phẳng 0,948–0,951 từ epoch 1 tới 15) | log train |
| `PDF da ghep (2).pdf`: viền ô đỗ xe (lớp `ke vach`, dải tam giác 1,08 pt) bị chọn | 2,3 % | **77,8 %** | F279 |
| cùng trang: `bg_FP` | 254 pt | **224.498 pt** (75 % phần được chọn) | `eval_ood_hvac.py` |
| E163, tắt F270 khi chạy: `bg_FP` trang trên | | 144 pt | như trên |
| `0875-MVAC`: miệng gió `*AG` bị chọn | 2 pt | **3.766 pt** (`best` epoch 8: 1.255 pt), không đổi khi tắt F270 | như trên |
| `duct_R` OOD5 (da ghép / 0875 / 9062 / MB TH4 / M-MH) | 0,431 / 0,659 / 0,215 / 0,160 / 0,290 | 0,389 / 0,647 / 0,198 / 0,155 / 0,264 (tắt F270) | như trên |
| Tắt từng khối v49 khi chạy (style/page gate, cầu CC, topo diffusion, ảnh stride-2) | | lỗi ô đỗ xe vẫn 74–83 %, miệng gió vẫn 2.663–4.078 pt | F279 |
| Stress `ribbon` (ống trên layer ống vẽ lại thành dải tam giác 0,6–1,2 pt): `duct_R` OOD5 | **0,000 cả 5 trang** (xác suất max 0,025) | F270 bật: 0,360 / 0,574 / 0,183 / 0,024 / 0,264; tắt F270: **0,000** | `--stress ribbon` |
| Stress `heavy` (nét nền dày gấp đôi ống dày nhất): `bg_FP` OOD5 | 32 / 283 / **4.009** / 122 / 0 = 4.446 pt (tường, cửa trang 9062) | F270 bật: 235.181 / 2.247 / 527 / 69 / 0; tắt F270: 0 / 2.247 / 539 / 48 / 0 = 2.834 pt | `--stress heavy` |

Ba nguyên nhân, không phải do các khối v49:

1. **F270 viết lại đầu vào cho mọi hệ.** Hàm gộp dải tam giác (viết cho PLUMBING) đổi dải `fs` thành nét `s` dày bằng độ rộng dải. Viền ô đỗ
   xe thành khung chữ nhật dày 1,08 pt, dày hơn ống thật (0,96 pt). E155 train trước F270 nên không bị.
2. **Lối tắt "vùng tô `fs` = không phải ống".** Khi ống được xuất thành dải tam giác (cách AutoCAD xuất polyline có độ rộng), E155 và E163
   tắt F270 bỏ sót toàn bộ ống. F270 che lối tắt này bằng cách viết lại đầu vào, cái giá là nguyên nhân 1. Cần học bất biến, không ép.
3. **Fine-tune nối tiếp học thuộc.** E155 → E161 (20 epoch) → E163 (15 epoch) trên cùng 188 trang. Val13 không đổi (0,95) nhưng lỗi miệng
   gió trên bản vẽ lạ tăng theo epoch (epoch 8: 1.255 pt, epoch 15: 3.766 pt). Val13 cùng kiểu dự án với train nên không đo được điều này.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v50 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Tiền xử lý không được viết lại đầu vào | `ribbon_canon=false` mặc định khi train; checkpoint ghi lại thiết lập, `Predictor` đọc trang đúng như lúc train (checkpoint cũ: OpenStroke49 = bật, cũ hơn = tắt) | Hết lỗi ô đỗ xe ngay cả khi không augmentation (E164c) | E164c `bg_FP` trang da ghép > 1.000 pt |
| Bất biến với cách xuất PDF phải học, không ép | `ribbon_aug=0.25`: mỗi cửa sổ có xác suất 25 % vẽ lại 25–60 % số kiểu nét thẳng thành dải tam giác thật (hình học như AutoCAD xuất, 0,3–2,5 pt, một độ rộng mỗi kiểu, tối đa 4.000 nét/cửa sổ ưu tiên nét dài), không nhìn nhãn | Recall ống giữ ≥ 80 % khi ống bị vẽ thành dải (stress `ribbon`; E155 / E164c ≈ 0) | E164 stress `ribbon` `duct_R` trung bình < 0,8 × `duct_R` thường của chính nó |
| "Nét dày nhất = ống" là lối tắt | `heavy_pen=0.15` (chỉ 2D region): 1–2 kiểu nét ngẫu nhiên thành bút dày nhất cửa sổ (1,15–2,5 × max), không nhìn nhãn | Không nhặt nền khi nền dày hơn ống (stress `heavy`) | E164 `bg_FP` stress `heavy` không thấp hơn E164c |
| Fine-tune nối tiếp học thuộc | Khởi tạo lại từ E155 (bản bền nhất trên OOD5), 12 epoch thay vì nối thêm từ E163 | Miệng gió 0875 ≤ 500 pt | > 1.500 pt |

Đây là thay đổi gộp; E164c (cùng mọi thứ, `ribbon_aug=0 heavy_pen=0`) tách phần đóng góp của augmentation khỏi phần "tắt F270 + khởi tạo E155".

## 3. Chi tiết

- Không thêm tham số. Mạng OpenStroke49 khởi tạo từ E155 (khớp 757/760 khóa, 3 khóa đệm 0, bắt đầu đúng bằng E155 như E161).
- `ribbonize_window`: điểm mẫu của cửa sổ (16 điểm/nét) → khôi phục đỉnh polyline (hai đầu nửa bước, góc bị cắt) → dải tam giác 6 đoạn/đoạn
  polyline → tính lại đúng các cột hình học / kiểu nét bằng `_synth_shape_row` và điểm mẫu bằng `features.shape_points` của pipeline;
  các cột ngữ cảnh (thứ tự vẽ, lân cận, thống kê kiểu nét) giữ của nét gốc. Test: đặc trưng lệch < 0,03, điểm mẫu lệch < 1 pt so với một
  dải thật đi qua pipeline. Đồ thị nối giữ của nét gốc (xấp xỉ).
- Augmentation chạy trên CPU worker (tắt `gpu_batch` khi bật, như `neg_boxes`); nét thẳng đi đường vector hóa, cửa sổ 65.536 nét mất 0,01–0,75 s. Cache đặc trưng / đồ thị có tên riêng khi tắt F270 (`r0`),
  không lẫn với cache cũ.
- FIRE / PLUMBING: checkpoint OpenStroke49 hiện có (E160, E162) vẫn chạy với F270 bật như lúc train. Lần train lại sau sẽ theo mặc định mới
  (tắt F270 + `ribbon_aug`); hậu kỳ FIRE vẫn quy dải về đường tâm (F277) trên đầu ra.
- Chi phí dự kiến: như E161 (~4–5 phút/epoch trên RTX PRO 6000), chưa đo.

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo E155 `best.pt`, 12 epoch, `e13_v7_clean`, split đóng băng (Val13), `select_by=object` như cũ. OOD chấm bằng
`tools/eval_ood_hvac.py` (ngưỡng 0,65, TTA ×1) trên `last_deploy.pt` và `best_deploy.pt`; ưu tiên tổng quát (user 2026-12-01): chấp nhận
Val13 tụt tới 0,01.

| | E155 | E163 | **Kỳ vọng E164** |
|---|---|---|---|
| Val13 F2 nét (TTA ×8) | 0,9487 | 0,950 | ≥ 0,940 |
| da ghép `bg_FP` | 254 pt | 224.498 pt | ≤ 1.000 pt |
| 0875 miệng gió `*AG` | 2 pt | 3.766 pt | ≤ 500 pt |
| `duct_R` OOD5 (trung bình) | 0,351 | 0,331 | ≥ 0,341 (E155 − 0,01) |
| stress `ribbon`: `duct_R` trung bình | 0,000 | 0,281 (F270 bật) / 0,000 (tắt) | ≥ 0,8 × `duct_R` thường của E164 |
| stress `heavy`: `bg_FP` tổng OOD5 | 4.446 pt | 2.834 pt (tắt F270) | ≤ E164c và ≤ 2.834 pt |

Đạt (H182): E164c và E164 đều `bg_FP` da ghép ≤ 1.000 pt, miệng gió 0875 ≤ 500 pt, Val13 ≥ 0,940.
Đạt (H183): stress `ribbon` của E164 ≥ 0,8 × `duct_R` thường (E164c dự kiến ≈ 0 như E155) và stress `heavy` `bg_FP` của E164 thấp hơn E164c, Val13 không tụt quá 0,005 so với E164c.
Bác bỏ H182: E164c `bg_FP` da ghép > 1.000 pt hoặc miệng gió > 1.500 pt. Bác bỏ H183: E164 không hơn E164c ở stress nào.
Không nới tiêu chí sau khi có số.

## 5. Lệnh

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=12 \
  project=/content/drive/MyDrive/Train/OpenStroke50_HVAC \
  name=e164_os50_hvac_lossless
```

Đối chứng E164c (chỉ khác hai cờ thí nghiệm):

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke49 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=12 \
  ribbon_aug=0 \
  heavy_pen=0 \
  project=/content/drive/MyDrive/Train/OpenStroke50_HVAC \
  name=e164c_os50_hvac_lossless_noaug
```

Trong log phải thấy: dòng `inputs ... ribbon_canon=False`, cache mới (`features 201 pages to compute`) và dòng
`classes [region] binary sigmoid head  (adapted: viewer_share=0.65, ribbon_aug=0.25, heavy_pen=0.15)` (hai augmentation được bật tự động sau
khi đọc dataset, nên dòng `augment` in trước đó không có chúng). E164c: dòng `adapted` không có `ribbon_aug` / `heavy_pen`.
Sau khi có checkpoint, chấm OOD ở máy:

```bash
py -3.12 tools/eval_ood_hvac.py --model e164=<run>/fold0/last_deploy.pt --model e164c=<run_c>/fold0/last_deploy.pt
py -3.12 tools/eval_ood_hvac.py --stress ribbon --model e164=... --model e164c=...
py -3.12 tools/eval_ood_hvac.py --stress heavy --model e164=... --model e164c=...
```

## 6. Kết quả thật

**E164** (`F:\Downloads\e164_os50_hvac_lossless`, 12 epoch, 0,89 h, best epoch 7). Log xác nhận `ribbon_canon=False`, `adapted: ...
ribbon_aug=0.25, heavy_pen=0.15`. OOD chấm bằng `tools/eval_ood_hvac.py` (ngưỡng 0,65, TTA ×1), kết quả ở `runs_ood/f279_b/`.

| | Kỳ vọng | E155 | E164 `best` (ep 7) | E164 `last` (ep 12) |
|---|---|---|---|---|
| Val13 F2 nét (TTA ×8) | ≥ 0,940 | 0,9487 | **0,949** đạt | 0,946 đạt |
| da ghép `bg_FP` | ≤ 1.000 pt | 254 | 1.459 (`ke vach` 1.338) **không đạt** | 1.442 **không đạt** |
| 0875 miệng gió `*AG` | ≤ 500 pt | 2 | 3.816 **không đạt** | 1.384 **không đạt** |
| `duct_R` OOD5 trung bình | ≥ 0,341 | 0,351 | 0,340 sát ngưỡng, không đạt | 0,337 không đạt |
| stress `ribbon`: `duct_R` trung bình | ≥ 0,8 × thường | 0,000 | **0,311 = 0,92 ×** đạt | **0,306 = 0,91 ×** đạt |
| stress `heavy`: `bg_FP` tổng | ≤ E164c và ≤ 2.834 | 4.446 | 8.276 không đạt | 3.934 không đạt (tốt hơn E155) |
| Object F2 model only (Val13: strokes / mx / 6cls) | | | 0,880 / 0,898 / 0,875 | |

Hậu kỳ app trên 2 trang user (object có ≥ 30 % nét trên layer ống / trên nền): `PDF da ghep (2)` E155 880 / 95, E164 `last` 859 / 86;
`04.ĐHTG (1) [7]` E155 1.026 / 139, E164 `last` 1.119 / 135.

Kết luận:
- **Lối tắt "`fs` = không phải ống" đã hết:** ống xuất thành dải tam giác được giữ 91–92 % recall (E155, E163 tắt F270: 0 %). Đây là đóng
  góp lớn nhất về tổng quát, không mất Val13.
- **Lỗi ô đỗ xe về mức nhỏ** (1.442 pt so với 224.498 của E163) nhưng vẫn trên ngưỡng 1.000 và cao hơn E155 (254): `ribbon_aug` dạy "dải có
  thể là ống", một ít viền ô đỗ xe (khung chữ nhật cỡ ống) bị kéo theo.
- **Miệng gió 0875 không do fine-tune nối tiếp:** khởi tạo lại từ E155, epoch 7 đã 3.816 pt. Nguyên nhân là phần chung của E161 / E163 / E164
  mà E155 không có (mạng OpenStroke49 + công thức 49: `style_drop_p` 0,45, `viewer_share` 0,65, loss F271), cần tách ở bản sau.
- H182 chờ E164c. H183 (phần ribbon) đạt; phần heavy chưa đạt ngưỡng tuyệt đối.
- App chuyển sang **E164 `last`** (F281): bền với dải tam giác, ít miệng gió hơn `best`, Val13 trong mức chấp nhận (−0,003).

**E164c** (`F:\Downloads\e164c_os50_hvac_lossless_noaug`, đối chứng không augmentation, 12 epoch, 1,55 h, best = last = epoch 12). Log xác
nhận `ribbon_canon=False`, `adapted: viewer_share=0.65` (không `ribbon_aug` / `heavy_pen`). OOD ở `runs_ood/f282/` (cùng công cụ, ngưỡng 0,65, TTA ×1).

| | Kỳ vọng | E155 | E164 `last` | **E164c** |
|---|---|---|---|---|
| Val13 F2 nét (TTA ×8) | ≥ 0,940 | 0,9487 | 0,946 | **0,952** (GT 0,938 / Viewer 0,963) |
| Object F2 model only (strokes / mx / 6cls) | | | 0,880 / 0,898 / 0,875 (`best`) | 0,886 / 0,900 / 0,888 |
| da ghép `bg_FP` | ≤ 1.000 pt | 254 | 1.442 | **17** đạt |
| 0875 miệng gió `*AG` | ≤ 500 pt (bác bỏ > 1.500) | 2 | 1.384 | **3.134** bác bỏ |
| `duct_R` OOD5 trung bình | ≥ 0,341 | 0,351 | 0,337 | 0,333 |
| stress `ribbon`: `duct_R` trung bình | | 0,000 | **0,306** | **0,000** (cả 5 trang) |
| stress `heavy`: `bg_FP` tổng | | 4.446 | 3.934 | **2.710** |

Kết luận E164c:
- **H182 bác bỏ** (miệng gió 3.134 > 1.500 pt): bỏ F270 + khởi tạo lại từ E155 chữa hẳn ô đỗ xe (17 pt) nhưng không chữa miệng gió 0875.
  Cùng E164 cho thấy miệng gió không đến từ augmentation và không đến từ fine-tune nối tiếp → chờ E165 (mạng v48).
- **H183 đạt một nửa:** `ribbon_aug` là thứ duy nhất giữ được ống xuất dải tam giác (0,306 so với 0,000); cái giá là ~1.400 pt viền ô đỗ xe
  (`ke vach`, là dải thật cỡ ống) và Val13 −0,006. `heavy_pen` **không giúp**: stress `heavy` của E164 (3.934) tệ hơn E164c không có nó (2.710)
  → bản sau bỏ `heavy_pen` (giữ nguyên trong E165 để E165 chỉ đổi đúng một biến là mạng).
- App giữ **E164 `last`**: E164c đẹp hơn trên Val13 và ô đỗ xe nhưng mù hoàn toàn với ống xuất polyline có độ rộng, một cách xuất AutoCAD
  phổ biến; trên bản vẽ dạng đó nó bỏ sót 100 % ống.

## 6b. Bước tiếp (đăng ký trước, chưa chạy)

- **E164c**: xong, xem trên.
- **E165 / H184 — tách nguồn lỗi miệng gió:** cùng E164 nhưng mạng OpenStroke48 của E155 (`model=openstroke48`), cùng `ribbon_canon=false`,
  `ribbon_aug`, `heavy_pen`, `e13_v7_clean`, 12 epoch. Đạt (nguồn là các khối / công thức v49): miệng gió 0875 ≤ 500 pt với Val13 ≥ 0,940.
  Bác bỏ: miệng gió > 1.500 pt (nguồn là dữ liệu / công thức chung, không phải mạng v49).

```bash
!openstroke train   data=/content/hvac_v7/e13_v7_clean   model=openstroke48   weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt   epochs=12   project=/content/drive/MyDrive/Train/OpenStroke50_HVAC   name=e165_os48_hvac_lossless
```

## 7. Điểm yếu đã biết

- GT thay thế bằng layer chỉ so sánh tương đối; cần GT người cho ít nhất một trang OOD (ví dụ trang da ghép) để có F2 thật.
- Val13 không nhạy với lỗi tổng quát (E163 cho thấy). Chọn checkpoint vẫn theo Val13 vì OOD5 là tập kiểm tra cuối, không dùng để chọn.
- `ribbonize_window` giữ đồ thị nối của nét gốc; cạnh nối của dải thật (đầu mút tam giác) hơi khác.
