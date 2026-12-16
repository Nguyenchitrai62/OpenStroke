# `plumbing_v8_manual` — Bộ dữ liệu PLUMBING rà soát thủ công trực quan 100 % (F352)

- **Ngày tạo:** `2026-12-16`
- **Bản gốc xuất phát (giữ nguyên đóng băng 100 %):**
  - `datasets/plumbing_v7` (`733` trang = `694` Train + `39` Val)
  - `datasets/plumbing_v6` (`234` trang, đối chiếu song song toàn bộ `50` trang có chênh lệch `> 5 %` với `v7`)
  - Bổ sung `34` trang âm tính thuần túy đã duyệt trực quan (`0` dự án trùng `Val-39`) từ `datasets/fire_3cls_v9_manual` (`13` sơ đồ nguyên lý trục đứng / mặt cắt / chi tiết lắp đặt) và `datasets/e13_v10_verified` (`21` mặt bằng ống gió HVAC thuần, `0` layer ống nước / nước ngưng / chiller) để khôi phục cân bằng mẫu âm cho `PageGate`.
- **Đầu ra trên đĩa (gitignore):**
  - Thư mục dataset: `datasets/plumbing_v8_manual`
  - Gói nén Colab: `datasets/openstroke_plumbing_v8_manual_data.zip` (**`1.464` file**, **`1.090,3 MB`**, `testzip() == None`)

## 1. Quy chuẩn duyệt nhãn trực quan (thống nhất tuyệt đối Train + Val, 0 auto-label)

Mọi trang đều được dựng lớp phủ trực tiếp trên nền PDF gốc (`plumbing_manual_kit.py`, nét `y=1` màu ĐỎ, nét `y=0` cùng layer màu XANH LAM, layer nghi ống màu CAM) và kiểm bằng mắt người/agent, kèm ảnh đối chiếu `BEFORE vs AFTER` cho mọi trang chỉnh sửa:

- **`y = 1` (`pipe` — duy nhất màu ĐỎ):** toàn bộ tuyến ống cấp thoát nước mặt bằng 2D trong nhà (`CW`, `HW`, `HWR`, `SP`, `WP`, `DR`, `VENT`, `STORM`, nét liền / nét đứt / nét gạch chấm / dải tô kín `tc=2`).
- **`y = 0` (`other` — nền):** đường gióng ghi chú và mũi tên chỉ dẫn, chữ SHX vector hóa (`D114UPVC SP`, `FL-0.78`, `R`), khung thiết bị / bơm / hố ga / bể tự hoại / hộp kỹ thuật / vách ngăn WC, bảng ký hiệu và khung tên, sơ đồ 3D không gian / sơ đồ nguyên lý trục đứng (`SƠ ĐỒ KHÔNG GIAN` / `SƠ ĐỒ NGUYÊN LÝ`), kiến trúc / kết cấu / HVAC / FIRE.
- **Chính sách chất lượng > số lượng (user 2026-12-16):** giữ tuyệt đối nguyên `39/39` trang Val (`0` xóa, sửa sạch từng trang lỗi); với tập Train, **loại ngay (`dropped`)** mọi trang lỗi nặng / gắn thiếu nhiều hệ ống / lẫn nhiều nhiễu thay vì cố vá chắp vá.

## 2. Tổng hợp thống kê trước và sau rà soát

| Hạng mục | `plumbing_v7` | `plumbing_v8_manual` | Ghi chú |
|---|---:|---:|---|
| Tổng trang rà soát trực quan | `733` | **`767`** (`733` v7 + `34` âm bổ sung; đối chiếu thêm `50` bản `v6`) | `100 %` duyệt trực quan bằng mắt |
| Tổng trang giữ lại | `733` | **`731`** (`692` Train + `39` Val) | Loại **`36`** trang Train lỗi nặng (`0` Val bị loại) |
| Trang `verified_clean` | — | **`681`** (`27` Val + `654` Train, gồm `34` âm bổ sung) | Sạch trực quan, giữ nguyên nhãn |
| Trang `edited` (kèm ảnh diff) | — | **`50`** (**`12` Val** + **`38` Train**, gồm `5` khôi phục từ `v6`) | Val `ΔL = −13.780,3 pt`; Train `ΔL = +26.771,5 pt` |
| Train dương (`pos`) | `669` | **`634`** (`53` PDF, `4.752.577,2 pt`, `tc=2: 167.428,6 pt [3,5 %]`) | Bảo toàn toàn bộ các trang sạch & đa dạng |
| Train âm (`neg`) | `25` (`2,52 %` khối lượng) | **`58`** (`44` PDF, **`7,02 %`** khối lượng `WindowDataset`) | Tăng gần **3×** (`63,6 %` sơ đồ/ký hiệu + `36,4 %` HVAC thuần) |
| Val (`Val-39`) | `39` (`33` pos + `6` neg) | **`39`** (`33` pos + `6` neg; `190.987,3 pt`, `tc=2: 50.378,3 pt`) | Giữ nguyên 7 dự án holdout & `18` `plan_regions` |
| Tổng nhóm item `oinst` | `16.135` | **`14.314`** (`2.893` singleton = `20,2 %`) | Đồng bộ chuẩn `F346+` `stroke_networks` |

### Chi tiết 12 trang `Val-39` được làm sạch (`0` trang xóa)

| Trang `Val-39` | Trước (`y=1`) | Sau (`y=1`) | Chênh lệch | Nội dung sửa trực quan |
|---|---:|---:|---:|---|
| `lan_chicland_dn_75fbdb57_p003` | `272` sh / `7.254,4 pt` | `136` sh / `4.488,1 pt` | `−2.766,3 pt` | Gỡ toàn bộ đường gióng chỉ dẫn, mũi tên dốc ram, chữ SHX (`FL-0.78`, `D20-L=...`, chữ `R`) |
| `lan_chicland_dn_75fbdb57_p006` | `592` sh / `7.784,1 pt` | `543` sh / `4.165,5 pt` | `−3.618,6 pt` | Gỡ `49` đường gióng chỉ dẫn `D76/D90/D110/D125/CN-CK` (`~46,5 %` chiều dài cũ là chỉ dẫn) |
| `lan_chicland_dn_eae2bfad_p015` | `606` sh / `8.019,6 pt` | `553` sh / `4.233,5 pt` | `−3.786,0 pt` | Gỡ `51` đường gióng chỉ dẫn + `2` mũi tên dịch ống (`~47,2 %` chiều dài cũ là chỉ dẫn) |
| `lan_parkcity_hn_68acbb4c_p007` | `82` sh / `3.279,6 pt` | `1.037` sh / `3.685,1 pt` | `+405,5 pt` | Gỡ `33` chấm trục ban công rời; khôi phục trọn tuyến ống chính nét đứt `CWP-DN150/100` (`+988` nét) |
| `lan_sheraton_dn_1e2933e9_p111` | `1.769` sh / `13.252,6 pt` | `1.765` sh / `12.617,0 pt` | `−635,6 pt` | Gỡ `2` khung hố ga vuông gạch chéo lớn ở góc trên/dưới phải (đồng bộ các hố ga khác `y=0`) |
| `lan_shilla_dn_9c7cc1d4_p010` | `458` sh / `5.473,0 pt` | `371` sh / `5.766,0 pt` | `+293,0 pt` | Gỡ vách bể tự hoại `BE TU HOAI` (`157` nét) + `19` mũi tên chiều chảy; khôi phục `89` đoạn `tc=2` thoát xám |
| `lan_shilla_dn_9c7cc1d4_p013` | `705` sh / `19.402,3 pt` | `745` sh / `20.371,9 pt` | `+969,5 pt` | Khôi phục `40` nhánh ống nước nóng phòng tắm bị sót trên layer `H-.leader` (giữ mũi tên `y=0`) |
| `lan_shilla_dn_9c7cc1d4_p019` | `709` sh / `19.422,6 pt` | `749` sh / `20.390,6 pt` | `+968,0 pt` | Khôi phục `40` nhánh ống nước nóng phòng tắm tầng 7F bị sót trên layer `H-.leader` |
| `lan_whitex_factory_149929c7_p002` | `660` sh / `15.732,0 pt` | `254` sh / `12.736,9 pt` | `−2.995,0 pt` | Gỡ `426` nét chữ SHX (`D114UPVC SP`, `D90UPVC WP`...); khôi phục `20` đoạn ống thoát `tc=2` & cút cong |
| `lan_whitex_factory_149929c7_p006` | `37` sh / `3.212,3 pt` | `61` sh / `3.331,9 pt` | `+119,6 pt` | Khôi phục cút cấp nước bồn rửa WC nữ + `22` nhánh ngắn thiết bị vệ sinh |
| `lan_whitex_factory_149929c7_p007` | `34` sh / `5.190,0 pt` | `59` sh / `5.299,9 pt` | `+110,0 pt` | Khôi phục cút cấp nước bồn rửa WC nữ + `23` nhánh ngắn thiết bị vệ sinh |
| `lan_whitex_factory_149929c7_p008` | `546` sh / `15.122,9 pt` | `105` sh / `12.278,5 pt` | `−2.844,4 pt` | Gỡ `451` nét chữ SHX + `16` vách ngăn & cung cánh cửa `WC NAM`; khôi phục `26` nhánh ống thoát |

### Phân bổ `36` trang Train bị loại (`dropped`)
- `15` `lan200_curated` (chủ yếu lẫn hàng nghìn chấm trục/phễu tròn, đường gióng chỉ dẫn, khung tường ngoài, sơ đồ nguyên lý gắn nhầm dương, quy hoạch ngoài trời).
- `19` `viewer_plumbing38` (`12` `completed` + `7` `submitted`: thiếu trọn tuyến `0-JRP-HWR`, thiếu cụm ống phòng bơm, gắn dở rãnh thoát nước bê tông `RÃNH B300`, thiếu cả hệ ống thông hơi).
- `1` `sqlite_gt` (`doc000232_p0002_gt132`: thiếu nhiều nhánh thoát mưa & cấp nước).
- `1` `lan200_negative` (`neg_hvac_2024_ct_04_f780edd7_p009`: chứa `7.608 pt` ống nước ngưng `M-AC-DRAIN`).

## 3. Kết quả xác minh (`0` lệch, `0` rò rỉ)

- `openstroke.folds.resolve(manifest, folds)`: **`731/731` trang**, **`0` cảnh báo**.
- Đồng bộ `100 %` `label ↔ fcls ↔ oinst ↔ ocls ↔ octr ↔ gt/*.json`: **`0` lệch** trên toàn bộ `731` trang; mọi `oinst` dương liên tục `0..G-1`; `meta["mode"] == "plumbing"` trên `731/731` trang; bảo toàn `27` `plan_regions` (`18` Val + `9` Train).
- Chống rò rỉ: **`0` trùng `document_sha256`** Train↔Val, **`0` trùng từ khóa 7 dự án Val** trên toàn bộ tập Train.
- Kiểm tải trực tiếp `openstroke.data.load_page`: **`9/9`** mẫu đại diện (Val sửa, Train sửa, khôi phục `v6`, âm sơ đồ `fire_v9`, âm HVAC `e13_v10`) load sạch `100 %`, `oinst` hợp lệ.
- Kiểm ảnh nhóm `mode=group` trực tiếp từ `.npz` đã build: các tuyến song song (CW / HW / HWR) tách sạch không dính, tuyến nét đứt `CWP-DN150/100` (`988` đoạn) nối trọn thành đúng `1` item.
- `datasets/plumbing_v6` (`234` `.npz`) và `datasets/plumbing_v7` (`733` `.npz`) giữ nguyên đóng băng.
- `datasets/openstroke_plumbing_v8_manual_data.zip`: `1.464` file, `1.090,3 MB`, `zipfile.testzip() == None`.

## 4. Tệp lưu vết và tái tạo trong thư mục này

- `decisions/<stem>.json` (`767` tệp JSON quyết định thủ công tường minh — không nhúng ảnh).
- `plumbing_manual_kit.py`: công cụ soi trực quan trên nền PDF gốc, dựng ảnh `render-diff` và áp quyết định tường minh (`0` auto-label).
- `build_plumbing_v8_manual.py`: script tái tạo trọn bộ `datasets/plumbing_v8_manual` + `gt/*.json` + `manifest.json` + `folds.json` + file `.zip` từ `decisions/*.json`.
- `changelog_v8_manual.json` & `v8_verification_stats.json`: nhật ký chi tiết toàn bộ `50` trang sửa, `36` trang loại và thông số xác minh.
