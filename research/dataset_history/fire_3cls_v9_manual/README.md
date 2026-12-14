# `fire_3cls_v9_manual` — Tinh chỉnh thủ công 100% trực quan toàn bộ 165 trang FIRE 3 lớp

- **Ngày chốt:** 2026-12-14
- **Bản đóng băng gốc (giữ nguyên, không sửa):** `datasets/fire_3cls_v8` (`165` trang = `121` Train dương + `13` Val dương + `31` Train âm)
- **Đầu ra đã xác minh:**
  - Thư mục dataset: `datasets/fire_3cls_v9_manual`
  - Gói nén train Colab: `datasets/openstroke_fire_3cls_v9_manual_data.zip` (`499,2 MB`, `testzip() == None`)
- **Nguyên tắc bắt buộc (user 2026-12-14):** **Tuyệt đối không dùng code/heuristic tự gán nhãn** (không 2-core, không luật khoảng cách text DN, không lọc tự động theo góc/bề rộng/layer). Mọi chỉnh sửa đều xuất phát từ **kiểm tra trực quan từng trang trên ảnh PDF gốc khớp `SHA-256` (`165/165`)** kết hợp soi phóng đại có số thứ tự nét (`--show-ids`, `--show-bg-ids`, crop PDF gốc), kiểm tọa độ `bbox`/`length` qua `list-box`, ghi tường minh theo từng `shape_id` / `group_id` trong `decisions/<stem>.json`, và duyệt lại toàn bộ `238` ảnh đối chiếu `BEFORE (v8) vs AFTER (v9_manual)` (`class` + `group`).

## 1. Quy chuẩn nhãn áp dụng nhất quán trên toàn bộ 165 trang (`A_strict_v3`)

1. **`1 = main`:** Mạng ống chính sprinkler / kết hợp chữa cháy khép mạch vòng hoặc trục hành lang chính (`DN >= 65`: `DN65/80/100/125/150/200`) kèm các ống trục góp `DN100/125/150` nối từ hộp kỹ thuật/van báo động vào mạch vòng.
   - **Gom nhóm `oinst`:** Mọi nhánh vòng/trục góp `main` nối liền vật lý trong **cùng một khoang cháy / cùng một tòa nhà** được hợp nhất thành **đúng 1 đối tượng `main` thống nhất**; các tòa nhà hoặc khoang cháy ngăn cách độc lập (`KHOANG CHÁY 1/2/...`, `Tháp A/B`, `Condotel/Hotel`) giữ tách riêng từng nhóm `main`.
2. **`2 = branch`:** Cây nhánh sprinkler cụt đầu (`DN <= 50`, cùng các nhánh cấp cụt `DN65/80` dẫn vào phòng/căn hộ/shophouse hoặc vòi họng vách tường rẽ trực tiếp từ vòng chính và không tham gia khép mạch vòng). Mỗi cây nhánh nối liền vào mạch chính là một đối tượng `branch` thuần lớp.
3. **`0 = other`:** Đường chỉ dẫn (callout leader arrow), đường kích thước (`— 3000 —`), ký hiệu đầu phun `X`/vòng tròn, ký hiệu van/tủ chữa cháy `▲▲`/bích tiếp nước/công tắc dòng chảy `FS`, tường ngăn cháy 2H/vách di động, khung chòi gác/barie ram dốc, hệ họng nước vách tường độc lập (`F-FH`/`WR`/`FSP`/PRV 4 bar), ống xả thử (`DP`/`DWP`/`FCV`/nước mưa), hệ chữa cháy khí (`FM200`/`N2`/`Novec`), dây báo cháy (`CM`), kiến trúc & chữ.

## 2. Thống kê tổng hợp `fire_3cls_v8 → fire_3cls_v9_manual` (Pass 1 lớp + Pass 2 dọn sạch nhóm đối tượng `oinst`)

- **Độ phủ rà soát:** **`165 / 165` trang (`pending = 0`, `dropped = 0`)**
  - `verified_clean`: **`33` trang** (`1` Val + `1` Train dương + `31/31` Neg)
  - `edited`: **`132` trang** (`12` Val + `120` Train dương) — toàn bộ `132` trang có đủ `264` ảnh diff BEFORE/AFTER (`class` + `group` tô màu 24 màu tránh trùng lân cận)
- **Pass 1 (chỉnh lớp thủ công 100% trực quan):** đổi lớp tường minh **`4.422` shape (`180.755,8 pt`)**, hợp nhất mạch chính `main` bị xé mảnh (`808 → 225`).
- **Pass 2 (dọn sạch nhóm `oinst` đứt quãng & bảng màu 24 màu, 0 đổi lớp):** cập nhật **`92 / 134` trang dương** bằng **`2.279` lệnh `set_group` tường minh** (giữ nguyên **100,0 %** nhãn lớp `0/1/2` của Pass 1, `0` shape đổi lớp):
  - Phá sạch toàn bộ `7` cụm nhánh khổng lồ (`> 45 pt` sót sau khi tách vòng `main`, như `y45_p028 g=0` 140 nhánh / `35.122 pt`, `solarpark_f2ch01_p022 g=0` 70 nhánh / `10.642 pt`, `parkcity_ch03`, `matrix_one_p066`).
  - Tách sạch toàn bộ nhóm `branch` bị `v8` (`GAP_COL = 42 pt`) dính chéo qua mạch `main`, tường căn hộ, hành lang hoặc ống song song (`lan_l30m_p002`, `doc000163` TOWER Z35.1, `uoa_q7`, `matrix_one`, `0875`, `celadon`, `monbay`, `ht3_hbl`, `v11_12_14`, `block_a`, `chung_cu_vinh`...) trong khi bảo toàn các khoảng hở vật lý thật bên trong 1 nhánh (đầu phun tròn `4–6,5 pt`, ký hiệu van tam giác `sheraton_p027`, vòng nhảy qua ống `SKP-DN150` trên `cciii`).
  - Nối lại các nhánh giảm cấp `DN50→40→32→25` bị `v8` xé theo màu CAD trên `lan_sb15_ife_39b917f5_p001` (`2.628 → 1.362` cây nhánh nối liền vật lý `≤ 1,5 pt`, xóa nhảy cóc qua đoạn giữa).
  - Tách riêng `4` dải ống `main` bị cắt biên bản vẽ (đứt quãng `> 100 pt`) trên `lan_matrix_one_hh2_db22033b_p046` (`185,4 pt`) và `lan_ready_fp_142p_47c0f0cc_p019` (`105,4 pt`).
  - Kết quả kiểm tra liên thông toàn bộ `165 / 165` trang: **`0` nhóm `branch` có khoảng đứt `> 10,5 pt`** (`14.709` nhóm) và **`0` nhóm `main` có khoảng đứt `> 45 pt`** (`229` nhóm).
  - Nâng cấp trình hiển thị `fire_manual_kit.py` (`mode="group"`) từ 10 màu lặp (`gid % 10`) sang **24 màu tương phản cao + tô màu đồ thị Welsh-Powell tránh trùng màu lân cận** để hai đối tượng gần nhau không bao giờ trùng màu.

| Tập | `main` groups (`v8 → v9`) | `branch` groups (`v8 → v9`) | `main` len (`pt`) | `branch` len (`pt`) | `0→1` (`sh / pt`) | `0→2` (`sh / pt`) | `1→0` (`sh / pt`) | `1→2` (`sh / pt`) | `2→0` (`sh / pt`) | `2→1` (`sh / pt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Val-13** | `45 → 17` | `755 → 881` | `82.165 → 80.685` | `134.306 → 130.809` | `0 / 0` | `0 / 0` | `2 / 46,4` | `17 / 1.446,7` | `255 / 4.931,7` | `1 / 12,4` |
| **Train-121** | `763 → 212` | `12.726 → 13.828` | `891.808 → 893.059` | `1.941.384 → 1.975.055` | `196 / 31.015,6` | `1.327 / 38.967,0` | `605 / 21.125,4` | `572 / 38.957,1` | `566 / 13.935,4` | `881 / 30.317,9` |
| **Neg-31** | `0 → 0` | `0 → 0` | `0 → 0` | `0 → 0` | `0` | `0` | `0` | `0` | `0` | `0` |

### Các nhóm lỗi hệ thống của `v8` (nhãn sinh bằng code) đã dọn sạch

1. **Mạch vòng `main` bị gán nhầm `branch`, đứt hở hoặc cắt cụt:** `solapark_d12` (`p021`/`p022` khôi phục đủ cả 8 vòng `D100`, `p032` khôi phục trọn vòng hành lang phải `D100`), `y45_p028` (khôi phục trọn mạch vòng `D125` Tháp Y4), `solarpark_f2ch01` (Zone 2–7 `D150`/`D200`), `ht3_hbl` (đóng kín cả 6 tầng Tháp A), `tcb_q9` (`+10.719 pt` đoạn `tc=2` đóng kín `KHOANG 2/3/6/7`), `cciii_p010/p014`, `dccd_cc_p007`, `phoenix_legend`, `sb15_ife_p001` (khôi phục dải đáy trái bị cắt cụt).
2. **Đường kích thước, mũi tên chỉ dẫn, ký hiệu & phi-ống lẫn vào nhãn:** `lan_jrp_0913_p001` (Val: gỡ `250` nét đường kích thước `3000 mm` + mũi tên chỉ dẫn `4.889 pt`), `y45_p028` (2 nét chỉ dẫn `831 pt`), `ready_fp_p019` (6 mũi tên chỉ dẫn dài + 55 dấu bong bóng), `time_square` (`60` nét tường ngăn cháy 2H giả `main` + `15` cặp tam giác tủ chữa cháy), `ptn_p005` (`58` nét chòi gác/barie ram dốc), `solapark_d12` (`349` nét họng vách tường độc lập PRV 4 bar), `phoenix_legend_4f29739d` (`38` nét họng `FH 150` độc lập), `sheraton_dn` (`73` nét ống xả thử nước mưa + `48` nét ký hiệu van `H[1]`), `v11_12_14` (nét xiên ngoài bản vẽ `380 pt` + `3` hộp `FM-200` phòng `KT ĐIỆN`), `uoa_q7_p005` (`6` nét đầu phun `X`).
3. **Nhánh cụt bị gán nhầm `main` & nhánh bị bỏ sót:** `celadon_0804` (`55` nhánh hành lang `DN25-50`), `monbay_p038` (`50` nhánh căn hộ `D65`), `chung_cu_vinh_p060/p068` (`22` nhánh shophouse `DN65`), `uoa_q7_p009/p018` (`DN50/32/25` sảnh thang máy), `sb15_ife` (`27` gốc nhánh `DN65`), cùng hàng trăm nhánh bị cắt cụt/bỏ sót trên `matrix_one_p046/p060`, `tcb_q9_p054/p065/p068`, `solapark_d12`, `sb15_ife`, `hh12_0884`, `v11_12_14`.
4. **Phân mảnh đối tượng `main` (`oinst`):** `808 → 225` nhóm (`uoa_q7_p005/p009/p018`: `24 → 5`, `l30m_p002`: `2 → 1`, `time_square`: `93 → 6`, `solapark_d12_p021/p022`: `95 → 2`, `y45`: `57 → 6`, `celadon`: `54 → 6`, `phoenix_legend`: `50 → 7`, `sb15_ife`: `39 → 12`, `doc000158`: `7 → 1`, `doc000154`: `5 → 2`).

## 3. Xác minh toàn vẹn (`0` lệch) & đối chứng `E182` (0 GPU)

- Toàn bộ `165 / 165` file `.npz` vượt kiểm tra nghiêm ngặt: **`0` lệch `label ↔ fcls ↔ oinst ↔ octr`**, **`0` nhóm `oinst` lẫn lớp**, **`0` giá trị `NaN/Inf` trên `octr`**, **`31/31` trang âm sạch tuyệt đối `label == 0`**.
- `openstroke.folds.resolve(V9)`: `165` trang, **`0` cảnh báo** (giữ nguyên split chống rò rỉ dự án của `v8`).
- `openstroke.data.load_page(..., no_layers=True)` & `report_object_labels`: pass `0` cảnh báo.

Chấm lại bộ điểm đã lưu `E182` (`openstroke63-line` train trên `v8`, chưa train lại trên `v9_manual`, `TTA ×1`, `@0,50`, 0 GPU):

| Tập (`@0,50`) | RAW pipe (`v8 → v9`) | RAW main (`v8 → v9`) | RAW branch (`v8 → v9`) | POST all (`v8 → v9`) | POST main (`v8 → v9`) | POST branch (`v8 → v9`) |
|---|---:|---:|---:|---:|---:|---:|
| **Val-13** | `0,9582 → 0,9762` (`+1,80 pp`) | `0,9032 → 0,9165` (`+1,33 pp`) | `0,9387 → 0,9691` (`+3,04 pp`) | `0,9499 → 0,9741` (`+2,42 pp`) | `0,8526 → 0,8758` (`+2,32 pp`) | `0,9357 → 0,9694` (`+3,37 pp`) |
| **Train-121** | `0,9821 → 0,9852` (`+0,31 pp`) | `0,9506 → 0,9442` (`−0,64 pp`*) | `0,9682 → 0,9745` (`+0,63 pp`) | `0,9847 → 0,9899` (`+0,52 pp`) | `0,9498 → 0,9492` (`−0,06 pp`) | `0,9675 → 0,9734` (`+0,59 pp`) |
| **ALL-134** | `0,9804 → 0,9846` (`+0,42 pp`) | `0,9467 → 0,9419` | `0,9663 → 0,9742` | `0,9825 → 0,9890` (`+0,65 pp`) | `0,9441 → 0,9450` | `0,9654 → 0,9732` (`+0,78 pp`) |
| **Neg-31** | `31/31` sạch (`0,0 pt`) | — | — | `31/31` sạch (`0,0 pt`) | — | — |

*\*Ghi chú:* `Train-121 RAW main` tụt nhẹ `0,9506 → 0,9442` vì `E182` trước đó đã học thuộc đúng các lỗi gán nhãn bằng code trong `v8` (ví dụ bắt họng vách tường `solapark_d12` là `main` với `P = 0,40–0,44`, bắt nhánh shophouse `chung_cu_vinh` là `main` với `P = 0,41–0,42`, bỏ sót vòng `dccd_cc`/`tcb_q9`). Riêng `lan_jrp_0913_p001` (Val) nhảy vọt lên `RAW pipe 0,985 / main 1,000` sau khi gỡ `250` nét đường kích thước `3000 mm`.

## 4. Tái lập dataset từ bản đóng băng `fire_3cls_v8`

```powershell
py -3.12 research/dataset_history/fire_3cls_v9_manual/fire_manual_kit.py build --out-name fire_3cls_v9_manual --zip
```

Tệp lưu vết trong thư mục này (100% văn bản/JSON/Python, không chứa file nhị phân):
- `fire_manual_kit.py` — công cụ kết xuất ảnh kiểm tra (24 màu tránh trùng lân cận cho `group`), tra cứu nét theo vùng, áp quyết định tường minh và dựng/nén dataset.
- `apply_pass2_oinst_cleanup.py` — script sinh tường minh `2.279` lệnh `set_group` (Pass 2 `oinst`, `0` đổi lớp) vào `decisions/<stem>.json`.
- `decisions/<stem>.json` — đủ `165` quyết định rà soát tường minh theo từng `shape_id` / `group_id`.
- `changelog_v9_manual.json` — nhật ký thay đổi từng trang.
- `v9_verification_stats.json` — bảng thống kê biến thiên lớp/nhóm (Pass 1 + Pass 2) và kết quả chấm đối chứng `E182`.
