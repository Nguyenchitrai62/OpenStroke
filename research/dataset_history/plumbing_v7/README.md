# `plumbing_v7` — Dataset PLUMBING bản lọc sạch ít noise từ MCP web gán nhãn (`PLUMBING_PDF` #38 `Line vector`) + `plumbing_v6` theo cơ chế gom item mới F346+ (F348, 2026-12-15)

- **Bản gốc đóng băng (giữ nguyên 100%, không sửa):** `datasets/plumbing_v6` (`234` trang = `195` Train + `39` Val)
- **Nguồn MCP web gán nhãn (chỉ đọc):** `viewer-lam-viec` (`DATA STUDIO — Làm việc với dữ liệu`), dự án **`#38 PLUMBING_PDF`**, bộ nhãn nét vector **`Line vector`** (`stable_key = 71531a14-9e2d-46be-81a2-495276f55946`, `parser_version = strict-ocg-v5`, `27` PDF tải đủ & xác minh `SHA-256` 100% tại `datasets/viewer_plumbing38_20261215/`).
- **Đầu ra đã xác minh 0 lệch (bản lọc sạch ít noise + vá đủ 4 lỗi gom nhóm CAD):**
  - Thư mục dataset: `datasets/plumbing_v7` (**`733` trang = `694` Train sạch + `39` Val đóng băng**)
  - Gói nén train Colab: `datasets/openstroke_plumbing_v7_data.zip` (`1.469` file, `1.147.520.994` byte ≈ **`1.094,4 MB`**, `testzip() == None`)
- **Bộ script tái tạo đầy đủ (tất định 100%, 0 GPU):**
  1. [`extract_viewer38_pages.py`](extract_viewer38_pages.py) — chạy qua `.venv` `AI_Takeoff` (`pdf_etl.run_pipeline`), trích `960` trang dương `completed` + `submitted`, kiểm chặt khớp chỉ số nét 1-1 (`len(shapes) == drawing_count`).
  2. [`audit_dedup_v7.py`](audit_dedup_v7.py) — khiên chống rò rỉ Val-39 3 tầng + **bộ lọc chất lượng ít noise 6 tiêu chí** (chạy trước khử trùng để bản nhiễu không bao giờ che mất bản sạch hoặc thay thế bản `plumbing_v6` sạch) + khử trùng nội bộ & xuyên nguồn.
  3. [`build_plumbing_v7.py`](build_plumbing_v7.py) — dựng `datasets/plumbing_v7` bằng cơ chế gom item **F346+** (`openstroke/obj_groups.py:stroke_networks`), kiểm 0 lệch toàn cục trên `733/733` trang và đóng gói `.zip`.
- **Nhật ký & thống kê lưu vết:** [`audit_summary_v7.json`](audit_summary_v7.json), [`changelog_v7.json`](changelog_v7.json).

---

## 1. Phạm vi nguồn, chống rò rỉ Val-39 và bộ lọc chất lượng ít noise

Từ `1.033` trang trong `labels_vector/Line vector.json` (`27` PDF):
1. **Lọc trạng thái & nhãn rỗng:**
   - Lấy **`completed`** (`416` dương) + **`submitted`** (`544` dương) = **`960` trang dương**; loại `42` trang `in_progress` và `31` trang 0 nhãn (kiểm trực quan phát hiện trang `submitted` 0 nhãn chứa ống thật chưa gán `CW DN25 H/L` trên `CTN_DEV400_BOSUNG_051-100.pdf` p5). Giữ nguyên **`25` trang âm sạch đã kiểm toán** của `plumbing_v6` Train.
2. **Kiểm khớp chỉ số nét 1-1 (`pdf_etl`):** **`959 / 960` trang khớp `DIFF = 0`**; tự động cách ly `1` trang lệch (`CTN_04_500_07.pdf` p49: `85.125` vs `85.128`).
3. **Lớp khiên chống rò rỉ 0% đối với `39` trang Val đóng băng (`7` dự án Val):**
   - Loại sạch **`159` trang** trùng dự án/layer/vân tay của `parkcity_hn` (50), `sheraton_dn` (35), `nobu_dn` (35), `tay_do` (21), `chicland_dn` (11), `whitex_factory` (6) → **`800` trang Val-safe** (**`0` ca cận biên**, **`max Train↔Val ep_ov = 0,0111`**).
4. **Bộ lọc chất lượng ít noise 6 tiêu chí (chạy trên toàn bộ `800` trang Val-safe TRƯỚC khi khử trùng — loại `163` trang = `20,4 %`, giữ `637` trang sạch):**
   - **`nonpipe_layer`** (`16` trang): nhãn lọt nét thuộc layer phi-ống (`nonpipe_L_frac ≥ 1,5 %` hoặc `nonpipe_cnt_frac ≥ 1,5 %` hoặc `≥ 20` nét; vd `Net truc`, `P - Thiet bi`, `00-N-TEXT`, `00-N-GHI CHU`, `P - Chu thich`, `FIRE FIGHTING`, `RH-ELEC-SOCKET LINE`, `Structural Framing-cut`, `MEP-00-LEADER`, `A-WALL-ss`; đã loại trừ đúng từ màu CAD `LIGHT_RED`/`LIGHT_BLUE` và layer phẳng `Repair`).
   - **`shx_or_hatch`** (`7` trang): chữ SHX chèn ngang bị gán nhầm làm ống (vd `ds_c04_06_4c8e133a_p0013`), dải ký hiệu viền ngoài hoặc vạch thang hatch dày (`shx_sg_grps ≥ 15` kèm `n_sing ≥ 15` hoặc `sing_frac ≥ 0,25`, hoặc `≥ 40` nhóm vi-cụm; giữ sạch cút cong nhiều đoạn nhỏ `0` singleton).
   - **`tiny_sing`** (`15` trang): còn `≥ 20` singleton siêu nhỏ `≤ 4,5 pt` (hoặc `≥ 10` và `≥ 4 %`) sau khi đã vá đủ dấu chấm `L = 0` và dấu chấm tròn `●`.
   - **`sparse_stub`** (`59` trang): trang quá thưa hoặc chỉ gồm vài đoạn râu ban công rời rạc (`fg_L < 1.000 pt`, hoặc `n_fg < 15 & fg_L < 2.000 pt`, hoặc `fg_L < 2.500 pt & mean_grp_L < 60 pt`; vd `ds_c04_02_751fcf64_p0015` `535 pt`, `ds_c04_09_4e61c1c4_p0022` `34 pt`).
   - **`high_frag`** (`136` trang): phân mảnh nặng / rác ký hiệu (`g_per_1k ≥ 12,0`, hoặc `n_grp ≥ 12 & sing_frac ≥ 0,45`, hoặc `sing_per_1k ≥ 6,0`).
   - **`half_labeled_2d`** (`3` trang): bỏ sót nặng ống 2D dài thẳng (`L ≥ 20 pt, nseg ≤ 2`) cùng layer & cùng bút trong bán kính `60 pt` quanh ống đã gán (`near_miss_ratio ≥ 10 % & near_miss_L ≥ 300 pt`, vd `ds_c04_01_6d65edd1_p0041` rãnh thoát nước đôi gán nửa vời; không bắt nhầm trang 2D + sơ đồ 3D rời như `dev251_p37`, không bắt nhầm chữ `"PWG"` hay hộp phễu thu sàn).
5. **Khử trùng trên tập trang sạch (`all_ov ≥ 0,85 & pos_ov ≥ 0,65`):**
   - Khử **`24`** bản sao nội bộ → **`613` trang web duy nhất cực sạch** (`277` `completed` + `336` `submitted`; trung vị **`2,81` nhóm / 1.000 pt**, tỉ lệ singleton trung vị **`7,3 %`**, bình quân chỉ **`2,85` singleton / trang**).
   - Khử trùng với `195` trang `plumbing_v6` Train: **`114` trang sinh đôi** (`56` `lan200_curated` + `58` `sqlite_gt`) được thay bằng bản `Line vector` gốc sạch hơn; giữ **`81` trang `plumbing_v6` Train độc lập** (`47` `lan200_curated` + `9` `sqlite_gt` + `25` `lan200_negative`, tự động bảo toàn các bản `sqlite_gt`/`lan200` sạch mà bản web bị bộ lọc noise loại).
   - Đặt tiền tố stem **`ds_*`** (không dùng `vw_*` để tránh kích hoạt logic trọng số HVAC cũ trong `openstroke/data.py`).

---

## 2. Cơ chế gom nhóm item F346+ & 4 bản vá độ chính xác gom nhóm (`openstroke/obj_groups.py`)

Kiểm toán pháp y trên bản dựng đầu (`89.766` → `36.301` nhóm) kết hợp soi ảnh zoom phát hiện 4 dạng đứt gãy đặc thù của bản vẽ PLUMBING và đã vá triệt để trong `openstroke/obj_groups.py:stroke_networks` (`49/49` pytest pass):

1. **Dấu chấm `L ≤ 1e-6` của kiểu nét `dash-dot` / `dash-dot-dot`:** gắn dấu chấm cùng màu/bút về đường ảo `vseg` gần nhất thay vì tạo singleton (`ds_c04_07_997fc190_p0036`: `1.309 → 4` nhóm, `0` singleton).
2. **Nét đứt ngắn + dấu chấm `1,0–1,8 pt` + chữ chèn ngang `HW`/`HWR` (Bước 2b + sửa `gap_ok`):** cho phép nối cặp chấm `≤ 3 pt` cách `≤ 6,5 pt`, chỉ áp chặn `max_seg > 50` cho khe dài `> 8 pt`, và bổ sung **Bước 2b** nối khe chữ chèn ngang `(10, 42] pt` giữa các dải `r_kind == 2` đã xác thực bằng hiệu chuẩn tuần hoàn theo chuỗi (`q90/q10 ≤ 2,2`). Ví dụ `ds_bs_251_300_fb353f97_p0005`: **`178 (s=21) → 22 (s=0)`** (`−87,6 %` nhóm, `0` vỡ cầu vồng, `0` gộp chéo ống song song).
3. **Gạch đứt tô đặc bo tròn đầu (`tc=2, nseg ≤ 24`) & nối trực tiếp trong từng hệ `lineK` (`same_cls_direct_touch=True`):** mở rộng `_filled_dash_centerlines` từ `nseg ≤ 8` lên `nseg ≤ 24`, cho phép gạch tô đã rút tim (`cfill_k`) khớp bút với nét vẽ (`tc=0`) cùng màu/độ dày và khớp với đa giác tô chạm nhau (`whitex_factory` `0` hồi quy); bật `same_cls_direct_touch=True` riêng cho từng hệ `line1..line10` đã tách tay để nối ống chuyển đường kính `DN110 ↔ DN75` và đoạn tô/nét chạm vật lý `≤ 1,5 pt` mà vẫn tách ống song song. Ví dụ:
   - `ds_c04_04_7ea2c1cc_p0017`: **`179 (s=21) → 14 (s=0)`** (`−92,2 %`)
   - `ds_okr2711_fc031268_p0002` (7 hệ ống cùng bút đen): **`87 (s=24) → 23 (s=1)`** (`−73,6 %`, `0` trộn hệ)
   - `ds_c04_03_b378e516_p0026`: **`1.147 (s=224) → 304 (s=30)`** (`−73,5 %`)
   - `ds_c04_09_4e61c1c4_p0029`: **`866 (s=190) → 113 (s=12)`** (`−87,0 %`)
4. **Dấu chấm tròn tô đặc `●` (`tc ≥ 1, nseg ≤ 16, diam ≤ 1,8 pt`) & khe ISO `51 pt` có chấm xác nhận (Bước 1c):** rút chấm tròn đa giác `0,6 pt` về tâm với đường kính bất biến xoay và nối các khe `--- ● ● ● ---` tới `62 pt` CHỈ khi có `≥ 1` chấm cùng màu nằm chặt trong khe (bất khả thi với khe tường trống). Ví dụ:
   - `ds_c04_09_4e61c1c4_p0004`: **`537 (s=449) → 23 (s=9)`** (`−95,7 %`)
   - `ds_c04_03_b378e516_p0005`: **`374 (s=344) → 10 (s=1)`** (`−97,3 %`)
   - `ds_c04_04_7ea2c1cc_p0015`: **`369 (s=352) → 26 (s=9)`** (`−93,0 %`)
   - `ds_c04_05_0bf4b59f_p0041`: **`360 (s=339) → 30 (s=9)`** (`−91,7 %`)
   - `ds_c04_06_4c8e133a_p0025`: **`706 (s=375) → 88 (s=42)`** (`−87,5 %`)

---

## 3. Bảng đếm tổng hợp (`plumbing_v6` → `plumbing_v7` bản sạch)

| Tập / Nguồn | Trang (`v6` → `v7`) | Dương / Âm (`v7`) | Nét dương `label > 0` (`v7`) | Chiều dài ống (`pt`) | Nhóm `oinst` (`v7`) | Singleton (`v7`) |
|---|---:|---:|---:|---:|---:|---:|
| **Train — Data Studio #38 `completed` (sạch)** | `0 → 277` | `277 / 0` | `182.445` | `1.731.884,7` | `4.847` | `688` (`14,2 %`) |
| **Train — Data Studio #38 `submitted` (sạch)** | `0 → 336` | `336 / 0` | `502.679` | `2.831.041,1` | `7.286` | `1.059` (`14,5 %`) |
| **Train — `lan200_curated` (không trùng)** | `103 → 47` | `47 / 0` | `40.518` | `444.298,9` | `2.778` | `742` |
| **Train — `sqlite_gt` (không trùng)** | `67 → 9` | `9 / 0` | `1.777` | `33.995,0` | `133` | `26` |
| **Train — `lan200_negative` (âm sạch)** | `25 → 25` | `0 / 25` | `0` | `0,0` | `0` | `0` |
| **Tổng Train** | **`195 → 694` (`3,56×`)** | **`669 / 25`** | **`727.419`** | **`5.041.219,7`** | **`15.044`** | **`2.515`** (`16,7 %`) |
| **Val (đóng băng 100% `v6`: 18 SQL + 15 LAN + 6 âm)** | **`39 → 39`** | **`33 / 6`** | **`17.085`** | **`204.767,7`** | **`1.091`** (`v6`: `1.097`) | **`763`** (`v6`: `781`) |
| **Toàn tập** | **`234 → 733`** | **`702 / 31`** | **`744.504`** | **`5.245.987,4`** | **`16.135`** | **`3.278`** (`20,3 %`) |

---

## 4. Xác minh toàn vẹn (`0` lệch trên `733 / 733` trang)

- `val_label_changed_pages = 0`, `val_gt_changed_pages = 0` (`39 / 39` trang Val khớp từng byte `label` và `gt/*.json` với `plumbing_v6`).
- `gt_missing_pages = 0` (`733 / 733` trang đủ cặp `.npz` + `gt/*.json`).
- `label ↔ fcls`: **`0`** lệch; `label ↔ oinst`: **`0`** lệch; `mixed_line_cls_groups`: **`0`**; `octr` NaN/Inf sai: **`0`**; `neg_dirty_pages`: **`0`**.
- `pos_pages_with_oinst`: **`702 / 702` (`100 %`)**.
- `folds.resolve`: **`694` Train + `39` Val**, **`0` cảnh báo**, **`0` trùng SHA-256 Train↔Val**, **`max Train↔Val ep_ov = 0,0111`**.
- `openstroke.data.load_page(..., mode="plumbing", no_layers=True)` & `report_object_labels`: pass `0` cảnh báo.
- Kiểm toán chống gộp sai toàn cục (Shapely `dwithin` & MST chính xác trên `702/702` trang dương, `12.857` nhóm nhiều nét): **`0 / 12.857` (`0,0000 %`)** nhóm có khe `> 65 pt`; **`1 / 12.857` (`0,008 %`)** nhóm có khe `> 45 pt` (`lan_vng_d0672113_p025`: `55,37 pt`, ống chấm-gạch ISO hợp lệ; **`0 / 12.133`** trên toàn bộ `613` trang web `ds_*`).
- `datasets/openstroke_plumbing_v7_data.zip`: `1.469` file, **`1.094,4 MB`**, `testzip() == None`.
- Kiểm thử hồi quy `49/49` pytest pass (`tests/test_obj_groups.py`, `tests/test_line_decoder.py`, `tests/test_os63_obj.py`, `tests/test_os64_obj.py`).

## 5. Lệnh tái tạo

```powershell
# 1. Trích 960 trang dương từ bản xuất MCP project #38 (bằng venv AI_Takeoff)
F:\Source_code\AI_Takeoff\BE\.venv\Scripts\python.exe research/dataset_history/plumbing_v7/extract_viewer38_pages.py --workers 8

# 2. Chống rò rỉ Val-39 + lọc chất lượng ít noise 6 tiêu chí + khử trùng
py -3.12 research/dataset_history/plumbing_v7/audit_dedup_v7.py --workers 8

# 3. Dựng datasets/plumbing_v7, xác minh 0 lệch & nén ZIP
py -3.12 research/dataset_history/plumbing_v7/build_plumbing_v7.py --workers 8
```
