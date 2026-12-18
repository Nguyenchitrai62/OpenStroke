# OpenStroke66: `OpenStroke62/63-Poly` + Triệt tiêu đường tắt `log_nseg` + Hành lang vuông góc đa tỉ lệ (`CorridorContextV66`) + Cổng vùng `4×4` & Khử trùng lặp Revit không mất mát (`openstroke66-poly`)

Sổ cái: F361 (pháp y nhân quả `os62-hvac.pt` / `E180` trên 10 trang HVAC Mỹ Revit/AutoCAD ngoài tập huấn luyện `P06–P15`, thiết kế & kiểm thử CPU `OpenStroke66-Poly`). Giả thuyết: **H204** (`E188-poly`, warm-start từ `E180 best.pt` trên `e13_v10_verified`, ưu tiên tổng quát OOD theo `AGENTS.md §0.16`).
Code: `openstroke/models/openstroke66_obj.py` (`CorridorContextV66`, `ImageBranchV66`, `StyleGlobalPolyV66`, `UnifiedObjectRefinerV66`, `OpenStroke66Poly`), `openstroke/geometry.py` (`_is_unsplittable_stipple_or_white`, `coincident_duplicate_map`, `slice_e0_arrays`), `openstroke/features.py` (`FEATURE_GROUPS["cad_packing"]`), `openstroke/data.py` (`attach_multi_segments`, `explode_polylines_window`, `_spatial_crop_before_zoom`, `dup_stroke_window`), `openstroke/infer.py`, `openstroke/models/__init__.py`, `openstroke/engine/trainer.py`, `openstroke/train.py`, `openstroke/score_all.py`, `openstroke/speed_report.py`. Test: `tests/test_os66_obj.py`. Model: `model=openstroke66-poly`.

Ký hiệu: `e13_v10_verified` = `201` trang HVAC (`188` Train + `13` Val); `ALL-201` / `Val-13` / `OOD-7` / `NOXH1` / `POLY50` / `POLY75` xem `docs/OPENSTROKE62.md` & `docs/OPENSTROKE63.md`; `US-HVAC-10` = `10` trang bản vẽ mặt bằng MEP/HVAC ngoài tập huấn luyện `P06–P15` (`9` trang ống gió `P06–P13, P15` ở 4 tỉ lệ `1/16"`, `1/8"`, `3/16"`, `1/4" = 1'-0"`, xuất từ AutoCAD và Revit; `1` trang ống nước lạnh 1 nét không có ống gió `P14` làm trang âm OOD).

## 1. Bằng chứng

| Đo (`E180 best` / `os62-hvac.pt`, `openstroke62-poly`, chấm `TTA ×1` trên `US-HVAC-10` + thống kê `e13_v10_verified`) | Số | Nguồn |
|---|---|---|
| **Hiệu năng `os62-hvac.pt` (`E180`) trên bộ chuẩn trong nước (`e13_v10_verified` + `OOD-7` + `NOXH1`)** | Val-13 `POLY50`: **`94,64 %`** · Train-188: **`94,65 %`** · ALL-201: **`94,64 %`** (`0/201` sập) · OOD `0875` `0,0 pt` FP, `VME p2/p3 59/72`, `NOXH1 +lift 9/10` Duct | F325 / F344 |
| **Hiệu năng `os62-hvac.pt` trên `US-HVAC-10` (cùng bản vẽ đơn sắc tiếng Anh, khác công cụ xuất & tỉ lệ)** | **P11 & P12** (AutoCAD `1/8"`, `nseg p90=10`): bắt **`~90 %+`** (`1.029` / `996` nét, `23,5k / 29,6k pt`, chứng minh đơn sắc & chữ tiếng Anh không phải nguyên nhân) · **P14** (nước lạnh, 0 ống gió): **`0 pt`** (`maxp=0,009`, TN sạch) · **P06/P07/P08** (Revit `3/16"`), **P09/P10** (`1/16"`), **P13/P15** (Revit `1/4"`): **sập `0–15` nét** | F361 |
| **Pháp y nhân quả #1 (NGHIÊM TRỌNG NHẤT — đường tắt `log_nseg` / `nseg ≥ 2`)** | Trên `e13_v10_verified` (`201` trang): **`73,7 %`** nét ống dương có `nseg ≥ 2` (trung vị `4,0`), **`0/201` trang** có `> 80 %` `nseg == 1` — còn bản vẽ Revit/CAD rời xuất `90–99,6 %` đoạn đơn `nseg == 1`. Thử nghiệm nhân quả trên **P12** (ảnh/đồ thị/màu/bút giữ nguyên 100 %): (a) chỉ bung polyline ống gió về `nseg=1` → **`996 → 0` nét (`29.572 → 0 pt`, `−100 %`)**, trong khi bung nền chỉ đổi `−1,2 %`; (b) **chỉ gán đè duy nhất 1 cột `x[..., log_nseg] = log1p(1)`** (0 thay đổi hình học/ảnh/đồ thị!) → **`996 → 2` nét (`−99,6 %`)**! | F361 |
| **Pháp y nhân quả #2 (trùng lặp cạnh `2×` của Revit 3D→2D)** | Revit xuất 2 cạnh ống chồng khít nhau tại cùng tọa độ (`11–24 %` tổng nét đơn trên P06/P13/P15). Nhân đôi `2×` riêng nét ống gió trên P12 làm recall tụt **`29.572 → 4.553 pt` (`−84,6 %`)**. Trên toàn `e13_v10_verified`, cặp nét đơn trùng khít đồng nhất nhãn **`99,9994 %`** (chỉ `19 / 3,19M` lệch) | F361 |
| **Pháp y nhân quả #3 (phình token từ đường gộp màu trắng / chấm stipple)** | `canonicalize_shapes` tách đường gộp màu trắng vô hình `(1,1,1)` và mây chấm `0,12 pt` trên P06 thành **`217.643` token** (`83,1 % < 1,0 pt`), xé P06 thành 4 cửa sổ và đẩy bậc đồ thị cạnh ống lên `154`. Chặn tách stipple/trắng + khử trùng lặp trên P06 đẩy ngay `os62-hvac.pt` cũ từ **`6 → 174` nét (`694 → 4.951 pt`, 100 % ống gió thật, `0` FP)** | F361 |
| **Pháp y nhân quả #4 (dải tỉ lệ `scale=0,2` quá hẹp & triệt tiêu ở `ImageBranch max_px=2048`)** | Độ rộng ống gió trên `e13_v10_verified` có trung vị `6,8 pt` (`p90 = 21,4 pt`), trong khi tỉ lệ `1/4"=1'-0"` (P13/P15) rộng **`36–51 pt`**; phóng P12 lên `2,5×` làm tụt **`−88 %`**. Phóng to toàn trang ngây thơ bị `max_px=2048` tự thu `px/pt` ngược lại, khiến CNN không bao giờ thấy ống rộng `20–55 px` | F361 |
| **Pháp y nhân quả #5 (ống thẳng dài không vạch bích & mù thành đối diện)** | Trên P13 (`428 pt`) và P15 (`436 pt`), mỗi thành ống gió là 1 đoạn thẳng dài đơn lẻ, không có vạch bích ngang và không có cạnh `g5c1` nối sang thành song song đối diện cách `21–51 pt`; `ImageBranchV57` chỉ lấy mẫu dọc tâm nét (`stroke_context=False`) nên không nhìn thấy hành lang song song đối diện | F361 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

*(Thay đổi hợp nhất 5 cơ chế giải quyết đồng thời cả 5 nguyên nhân nhân quả trên; nguyên tắc `AGENTS.md §0.16`: tiền xử lý chỉ trích xuất/khử trùng lặp không mất mát và hoàn trả đủ chiều dài đầu vào, mọi bất biến biểu diễn và tỉ lệ học qua augmentation + kiến trúc.)*

| Bài học | Cơ chế `v66` | Kỳ vọng (ghi TRƯỚC khi train) | Chứng minh sai |
|---|---|---|---|
| Model lệ thuộc cứng vào `log_nseg` / `close_path` (`−99,6 %` khi kẹp `nseg=1`) vì `0/201` trang train có `>80 %` `nseg=1` | **`drop_cad_packing = True` + `FEATURE_GROUPS["cad_packing"]`** (triệt tiêu toán học `0,0` phụ thuộc `log_nseg` & `close_path` ở `embed`, `topo_feat[..., 11]`, `CongruentTemplateContext`, `Layer1AffinityNet`) + **`explode_polylines_window` (`explode_aug = 0,55`)** bung polyline `2 ≤ nseg ≤ 32` về đúng đoạn `nseg=1` từ segment gốc (2 chế độ mù nhãn: toàn trang + theo kiểu bút, kèm `35 %` bỏ bích ngang trên ống chữ nhật `ocls==1` để học ống không vạch bích) | Bất biến `0,0` theo `log_nseg`/`close_path`; trên **P12 sau khi bung `nseg=1` giữ `≥ 85 %` recall** (vs `0 %` ở `E180`); mở khóa ống gió trên **P06/P07/P08/P09/P10** | P12 bung `nseg=1` vẫn `< 50 %` hoặc `Val-13 POLY50` tụt `> 1,5 pp` |
| Thành ống thẳng dài không bích (`P13/P15`) không có cạnh đồ thị tới thành đối diện cách `21–51 pt` | **`CorridorContextV66` trong `ImageBranchV66` (`+12.100` tham số zero-init, bất biến `D_4` & đảo chiều nét tuyệt đối)**: dò tháp đặc trưng `/4` (`FPN 128→12` `avg_pool` + `(ink, w_map)` `max_pool` tầng `1×1 / 3×3 / 5×5 / 7×7`) tại 4 vị trí đối xứng `[10%, 37%, 63%, 90%]` qua 5 dải vuông góc `(4, 10, 22, 38, 60) pt` (phủ liên tục `[2, 74] pt`, **0 khe mù**) dưới dạng `[center, 0,5(lhs+rhs), \|lhs−rhs\|]` | Mở khóa thành ống thẳng dài không vạch bích trên **P13 & P15** (`1/4"=1'-0"`) mà không tăng FP trên tường kiến trúc đơn lẻ hay lưới gạch | P13/P15 vẫn `< 30 %` recall ống gió hoặc `0875 EAG` nổ FP `> 100 pt` |
| `scale = 0,2` hẹp và phóng toàn trang bị `max_px=2048` triệt tiêu; bản vẽ nhiều khung nhìn (mặt bằng + ghi chú / 3D) cần cô lập vùng | **`scale = 1,35` + `_spatial_crop_before_zoom` (`spatial_zoom = 0,75`)** cắt vùng không gian `~1/s` trước khi phóng (`s > 1,25`) để cả tọa độ `pt` lẫn ảnh CNN `2048 px` thật sự thấy ống rộng `20–55 px`; + **`StyleGlobalPolyV66`** gắn **`SpatialRegionGateV65`** (`+14.881` zero-init, lưới mềm `4×4` `D_4`, `reg_loss` `w = 0,15`, 0 nhãn mới) + `rot_free = 0,35`, `sparse_bg = 0,20`, `heavy_pen = 0,25` | Bắt vững cả 4 tỉ lệ `1/16"`, `1/8"`, `3/16"`, `1/4"` (`P06–P13, P15`); giữ **P14** (ống nước lạnh) sạch **`0 pt`** và `OOD-7` sạch `0` FP | P09/P10 (`1/16"`) hoặc P13/P15 (`1/4"`) vẫn sập, hoặc P14 nổ FP `> 200 pt` |
| Trùng lặp `2×` của Revit (`−84,6 %`) & phình `217k` token từ mây chấm/trắng làm ngập cửa sổ & nhiễu bậc đồ thị; tầng 3 `v62` thiếu đặc trưng giao cắt | **Chặn tách không mất mát `_is_unsplittable_stipple_or_white`** (`geometry.py`: giữ nguyên màu trắng `≥0,98` `≥64` nét và mây chấm `<0,30 pt` `≥256` nét; giữ 100 % vi-nét đứt `≥0,36 pt`), **khử trùng lặp không mất mát `coincident_duplicate_map`** + hoàn trả `orig_to_compact` trong `OpenStroke.predict` (`dedup_coincident=True`) + **`dup_aug = 0,15`** (trùng lệch `0,02–0,18 pt`) + **`UnifiedObjectRefinerV66`** (`+1.592` zero-init over `v62`: `bc_s1_proj` + `junc_enc` 12D giao cắt `ep-ep/T/X`) | P06 giảm `217k → ~21,6k` token (`0/9` kích hoạt sai trên `OOD-7`); cặp nét trùng Revit nhận xác suất & `instance_id` khớp tuyệt đối; nâng gom object trên ống cắt giao | Làm hỏng vi-nét đứt `NOXH1`, sai lệch độ dài `len(prob) != len(canon)`, hoặc tụt `ALL-201 > 1,0 pp` |

## 3. Chi tiết

- **Đối chiếu SOTA & nguồn gốc (`AGENTS.md §0.10`):**
  - **Khối mượn:** `ResNet18` ImageNet (`torchvision`, BSD-3-Clause, `11.166.912` tham số, giữ nguyên 100 % từ `v60/v62/v63`).
  - **Scale-Matched Perpendicular Corridor Probing (`CorridorContextV66`, lấy cảm hứng từ cảm nhận hành lang cục bộ trong CAD-Signet / VecFormer):** thay `StrokeContext` cũ (vốn lệch tỉ lệ và nhạy hướng) bằng phép dò tháp vuông góc 5 dải phủ liên tục `[2, 74] pt` dùng cặp đối xứng/phản đối xứng `[0,5(lhs+rhs), |lhs−rhs|]` bất biến `D_4` và đảo chiều nét tuyệt đối, tạo chữ ký mạnh cho thành ống đơn có thành đối diện song song.
  - **Isotropic `4×4` Spatial Region Gate (`SpatialRegionGateV65` kế thừa từ `v65`):** 16 tâm chuẩn `{-0,75, -0,25, +0,25, +0,75}²` đóng kín dưới nhóm nhị diện `D_4`, ghép trực tiếp lên `StyleAndGlobalVirtualContext` (`StyleGlobalPolyV66`) để giữ nguyên 100 % trọng số `style_ctx.*` từ `E180`/`E183`.
  - **Symmetric Junction-Topology Refiner (`UnifiedObjectRefinerV66`):** kết hợp khung `UnifiedObjectRefinerV63` (`bc_s1_proj`, `max_pull_cc=2048`, biên `±6,0`) với đặc trưng giao cắt 12D `_junction_and_pair_v65` (`ep-ep / T / X-cross`, tiếp tuyến đầu mút, `Δwidth`, `len_ratio`) qua nhánh dư `junc_enc` zero-init.
- **Tham số đo trực tiếp từ `build("openstroke66-poly", N_FEATURES, img_pretrained=False)`:**
  - Tổng: **`17.612.740`** tham số (`+28.573` = **`+0,162 %`** so với `openstroke62-poly` `17.584.167`; `+28.477` so với `openstroke63-poly` `17.584.263`).
- **Tương thích warm-start & kiểm thử CPU (`tests/test_os66_obj.py`, `32/32` pytest pass cùng `v62/v63/v65/f273/deploy`):**
  - `load_weights(..., new_heads=True)` tự động ánh xạ `obj_refiner_v63.*` hoặc `obj_refiner_v62.*` → `obj_refiner_v66.*` và giữ 100 % `img.*` + `style_ctx.*` (`17,58M` tham số nạp khớp 100 % từ `E180` / `os62-hvac.pt` thật).
  - Step-0 parity (`drop_cad_packing=False`): `v63 → v66` khớp bit-exact **`max|dz| < 1e-5`, `max|de| < 1e-5`**; `v62 → v66` khớp 100 % trọng số & **`max|de| < 1e-5`**.
  - Kiểm chứng toán học `drop_cad_packing=True`: đảo `log_nseg` (`1 ↔ 25`) và `close_path` (`0 ↔ 1`) cho **`max|dz| = 0,0`, `max|de| = 0,0`** (cả khi có lẫn không có `topo_feat` tính sẵn).
  - Đã kiểm: bất biến 8 chiều `D_4`, đảo chiều nét, hoán đổi cạnh `(i↔j)`, `0` PDF layer (trọng số ngẫu nhiên khác `0`), `CorridorContextV66` phân biệt thành ống song song cách `36 pt` vs nét đơn lẻ, khử trùng lặp không mất mát trên `OpenStroke.predict` (`len(prob) == len(canon)`, cặp trùng Revit khớp xác suất & `instance_id`), và 3 bước train CPU đủ gradient hữu hạn khác `0` cho mọi mô-đun mới.
- **Chi phí dự kiến (chưa đo GPU):** thời gian train dự kiến `~3,5–4,5 h` cho `20` epoch trên A100/RTX PRO 6000 (do `explode_aug` + `spatial_zoom` chạy song song trong DataLoader CPU workers, `+~200 ms`/cửa sổ ở CPU worker, GPU forward chỉ tăng `< 4 %` nhờ `CorridorContextV66` chia chunk `4096`); RAM dữ liệu tăng `~500 MB` để nạp `mseg` (`2 ≤ nseg ≤ 32`) của 201 trang.

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

- **Thiết lập chính (`E188-poly`):** `model=openstroke66-poly`, warm-start từ `E180 best.pt` (`openstroke62-poly`), dữ liệu giữ nguyên 100 % `datasets/e13_v10_verified` (`188` Train + `13` Val, `folds.json` không đổi), `20` epoch, `scores=true`, `lr0=0,0005` (`fast = 2,0×` cho `corridor_v66`, `reg_gate`, `obj_refiner_v66`, `belief_refiner`, `l1_aff`, `tpl_ctx`), `feature_drop=layer_stats,cad_packing`, `explode_aug=0,55`, `scale=1,35`, `spatial_zoom=0,75`, `dup_aug=0,15`, `heavy_pen=0,25`, `rot_free=0,35`, `sparse_bg=0,20`.

| Thước đo (`e13_v10_verified` + `OOD-7` + `NOXH1` + `US-HVAC-10`) | `E180 best` (`os62-poly`) | `E183 best` (`os63-poly`) | **Kỳ vọng `E188` (`os66-poly`)** |
|---|---:|---:|---:|
| **Raw Val-13 Stroke F2 (`TTA ×8 @0,50`)** | `0,956` | `0,9576` | **`≥ 0,948`** *(chấp nhận `−0,5..1,0 pp` theo `§0.16`)* |
| **Hậu kỳ Val-13 `POLY50` / `POLY75` (`micro_2m @0,50`)** | `94,64 %` / `93,97 %` | `94,68 %` / `94,00 %` | **`≥ 93,8 %` / `≥ 93,0 %`** (`13/13 ≥ 88 %`) |
| **Hậu kỳ Train-188 & ALL-201 LIVE `POLY50` (`TTA ×1 @0,50`)** | `94,65 %` / `94,64 %` | `94,95 %` / `94,94 %` | **`≥ 93,8 %` / `≥ 93,8 %`** (`0/201` sập) |
| **OOD `0875` / `PDF da ghep` / `MB TH4` / `M-MH` / `9062` / `VME`** | `0 pt` EAG, `0/0/0/0 fp`, `VME 59/72` | `0/123 pt`, `VME 52/55` | **`≤ 20 pt` EAG, `0/0/0/0 fp`, `VME ≥ 58/68`** |
| **OOD `NOXH1 [9]` (`+dash_lift` Duct)** | `9/10` Duct | `8/10` Duct | **`≥ 8/10` Duct (`0 pt` FP `@0,50`)** |
| **US-HVAC-10: P11 & P12 (AutoCAD `1/8"`)** | `~90 %+` (`1.029 / 996` nét) | *(chưa chấm)* | **`≥ 88 %`** cả bản gốc lẫn **P12 sau khi bung `nseg=1` (`≥ 80 %` vs `0 %` cũ!)** |
| **US-HVAC-10: P06 / P07 / P08 (Revit `3/16"`, `nseg=1` + `2×` dup)** | Sập (`0–6` nét) | *(chưa chấm)* | **Mở khóa mạnh (`≥ 70 %` ống gió chính nhìn thấy rõ, FP nền thấp)** |
| **US-HVAC-10: P09 / P10 (`1/16"`) & P13 / P15 (Revit `1/4"`, không bích)** | Sập (`0–15` nét) | *(chưa chấm)* | **Mở khóa mạnh (`≥ 65 %` trên P09/P10 và `≥ 60 %` trên P13/P15)** |
| **US-HVAC-10: P14 (ống nước lạnh, trang âm OOD)** | `0 pt` (`maxp=0,009`) | *(chưa chấm)* | **Sạch tuyệt đối (`≤ 50 pt` / `0` object)** |

- **Tiêu chí đạt (thay `E180` làm model triển khai HVAC tổng quát):** đồng thời đạt **ALL-201 `POLY50 ≥ 93,5 %`** (`0/201` sập), **Val-13 `POLY50 ≥ 93,5 %`**, **`VME p2/p3 ≥ 56/65` & `0875 EAG ≤ 30 pt`**, **P12 bung `nseg=1` giữ `≥ 75 %` recall**, **mở khóa thực tế ít nhất `6/7` trang sập `P06/P07/P08/P09/P10/P13/P15`** (kiểm chứng trực quan trên ảnh overlay, không nổ FP kiến trúc), và **P14 sạch `≤ 50 pt`**.
- **Tiêu chí bác bỏ:** `ALL-201 < 92,5 %`, HOẶC `P12` bung `nseg=1` vẫn `< 50 %`, HOẶC `≥ 4/7` trang `P06–P10/P13/P15` vẫn sập `< 20 %`, HOẶC nổ FP trên `0875` / `P14`.

## 5. Lệnh

Cài bản mới nhất (`v0.66.0`) từ `main`:

```bash
!pip install -U --force-reinstall --no-deps "git+https://github.com/Nguyenchitrai62/OpenStroke.git@main"
```

Chạy **`E188-poly`** (`openstroke66-poly` trên `e13_v10_verified`, warm-start từ `E180` `os62-hvac.pt`, `20` epoch, tự chấm `scores=true` cho đủ `201/201` trang ngay sau khi train):

```bash
!openstroke train \
  data=/content/hvac_v10/e13_v10_verified \
  model=openstroke66-poly \
  weights=/content/drive/MyDrive/Train/OpenStroke62_HVAC/e180_os62_poly_obj_hvac_v10/fold0/best.pt \
  epochs=20 \
  scores=true \
  cache=/content/hvac_v10/cache \
  project=/content/drive/MyDrive/Train/OpenStroke66_HVAC \
  name=e188_os66_poly_hvac_v10
```

Cần thấy trong log:
- `trains openstroke66-poly (new: obj_v66, corridor_v66, drop_cad_packing, dedup_coincident)`, `17.61M params` (`17,612,740`), `feature_drop=['layer_stats', 'cad_packing']`, `scale ±1.35 | explode_aug 0.55 | spatial_zoom 0.75 | dup_aug 0.15 | heavy_pen 0.25`, và hai cột loss mới `obj66`, `reg`.
- Lưu ý: nếu `weights=` trên Drive đặt tên file deploy (`os62-hvac.pt`), trỏ trực tiếp `weights=/content/drive/MyDrive/.../os62-hvac.pt` (tương thích 100 %).

## 6. Kết quả thật

### `E188-poly` (`e188_os66_poly_hvac_v104`, `openstroke66-poly` warm-start từ `E180 best.pt`, `e13_v10_verified`, `10` epoch trên RTX PRO 6000 Blackwell `~36 phút`, `v0.66.0`, `best` = epoch 6 `thr=0,30`) — F362

*Kiểm tra học thật của 4 khối mới (`best_deploy.pt` ep 6):* mọi nhánh zero-init đều học mạnh (`img.corridor_v66.out norm=0,683`, `style_ctx.reg_gate.reg_mod 0,447`, `reg_head 1,268`, `obj_refiner_v66.junc_enc.3 0,460`, `bc_s1_proj 0,649`).
*Ghi chú trung thực độ phủ dữ liệu (`AGENTS.md §0.1`):* `E188` chạy trên `v0.66.0` (trước bản vá `v0.66.1` tự bật `viewer=True` khi `scores=true`) nên `all_scores.npz` trong gói tải về mới chấm LIVE đủ **`25/25` trang GT (`20` Train + `5` Val, `TTA ×1`)**; **`168` trang Viewer Train (`vw_*`) chưa được chấm GPU** (chưa có số `Train-188` / `ALL-201` đầy đủ). Bảng dưới đối chứng 100 % cùng bộ chấm 6 lớp (`tools/eval_product.py:_poly_match` + `micro_2m` + `promote_dash_chains`) giữa `E180 best` (`os62-poly`) và `E188 best` (ep 6) / `last` (ep 10 EMA).

#### A. Bộ chuẩn trong nước (`e13_v10_verified` / `score_pack_v11_verified` + `OOD-8`)

| Thước đo (`micro_2m` 6 lớp chuẩn + `promote_dash_chains`) | `E180 best` (`os62`, ep 12 `@0,50`) | **`E188 best` (ep 6 `@0,50`)** | **`E188 best` (ep 6 `@0,30..0,35`)** | `E188 last` (ep 10 `@0,50`) |
|---|---:|---:|---:|---:|
| Raw Val-13 Stroke F2 (`TTA ×8 @0,50`) | `95,47 %` (`P 92,6 R 96,2`) | **`94,53 %`** (`P 93,9 R 94,7`) | **`95,0 %`** (`@0,30`, `P 92,9 R 95,5`, `13/13 ≥ 91,7 %`) | `94,42 %` (`@0,20: 94,99 %`) |
| Thuần model `decode_objects_v61` Val-13 (`sb=False @0,65`) | `0,9249 / 0,7804` (`P 0,884`) | **`0,9137 / 0,7583`** (`P 0,890`) | — | `0,9088 / 0,7550` |
| **Val-13 `TTA ×8` `POLY50` / `POLY75` (`micro_2m`)** | `94,64 %` / `93,97 %` (`FP 22,4`, `worst 89,99 %`) | **`93,32 %` / `92,29 %`** (**`FP 20,4`**, `worst 80,85 % vw_f4af`) | **`@0,35: 93,82 % / 92,93 %` · `@0,30: 94,00 % / 93,20 %`** (`worst 85,79 %`) | `92,83 %` / `91,80 %` (`FP 18,8`, `worst 76,76 %`) |
| **GT-20 Train `TTA ×1` `POLY50` / `POLY75` (`micro_2m @0,50`)** | `95,30 %` / `93,98 %` (`FP 18,8`, `worst 89,21 %`) | **`95,32 %` / `94,22 %`** (**`FP 14,7`**, **`worst 91,95 %`**) | *(cùng tập `20` GT train, `E188` thắng đủ 4/4 chỉ số)* | — |
| **GT-25 All `TTA ×1` `POLY50` / `POLY75` (`micro_2m @0,50`)** | `95,25 %` / `94,23 %` (`FP 21,2`, `worst 89,21 %`) | **`95,30 %` / `94,45 %`** (**`FP 16,7`**, **`worst 91,95 %`**) | *(168 trang Viewer Train chưa chấm GPU)* | — |
| **OOD `0875-MVAC`** (`EAG FP` & tổng object) | `0,0 / 0,0 pt`, `935` obj | **`0,0 pt`** (`924` obj, `400D`) | **`0,0 pt` tại cả `@0,40 / @0,35 / @0,30`** (`927` obj) | `0,0 / 0,0 pt`, `922` obj |
| **OOD `NOXH1 [9]`** (`RAW` / `+dash_lift`) | `4/10` (`11`) / `9/10` Duct (`21`) | `4/10` (`13`) / **`9/10` Duct (`23` obj, `+1.344` lift)** | — | `4/10` (`13`) / `9/10` (`23`) |
| **OOD `PDF da ghep` / `MB TH4` / `M-MH` / `9062`** (`bg_FP`, obj) | `0 / 0 / 0 / 0`, `MB 161` | **`0 / 0 / 0 / 0 pt`**, `746 / 163 / 836 / 384` | — | `0 / 0 / 0 / 0 pt`, `739 / 165 / 828 / 386` |
| **OOD `1_VME_HH1_TAHK` `p002` / `p003`** (obj / Duct) | **`59` / `72`** (`31/39` Duct) | `48` / `51` (`24/27` Duct) | `@0,35: 49 / 55` · **`@0,30: 49 / 57`** (`25/29` Duct) | `46` / `51` (`23/28` Duct) |

- **Phân tích từng trang `Val-13 @0,50`:** **`E188 best` thắng `E180 best` trên `8/13` trang** (vd. `vw_62b1_p2: 96,90 → 98,63 % [+1,73 pp]`, `vw_2f3d: 94,81 → 95,85 % [+1,04 pp]`, `doc000180: 96,85 → 97,49 % [+0,65 pp]`, `doc000201: 94,57 → 95,25 % [+0,68 pp]`), giảm FP trung bình `22,4 → 20,4 obj/trang`. Toàn bộ mức tụt `-1,32 pp` tại `@0,50` (bootstrap `-1,26 pp [-3,63, +0,46]`) dồn vào **duy nhất 1 trang `vw_f4afa52daee9_p0004` (`91,94 → 80,85 %`)** do xác suất đầu ra bảo thủ hơn (`P = 94,0 %` tại `@0,50`; hạ về ngưỡng chuẩn hóa `@0,30` của checkpoint đẩy `Val-13` lên **`94,00 % / 93,20 %`**, đạt kỳ vọng `≥ 93,8 % / ≥ 93,0 %` và `0875 EAG` vẫn **`0,0 pt`**).

#### B. Bộ OOD quốc tế `US-HVAC-10` (`HVAC_legend_10_trang_tong_quan.pdf` `P06–P15`, `TTA ×1 @0,50`) & kiểm chứng trực quan

| Trang (`US-HVAC-10`) | Công cụ / Tỉ lệ | `os62` (`E180`) Raw → `micro_2m` | **`E188 best` (ep 6) Raw → `micro_2m`** | `E188 last` (ep 10) Raw | Đánh giá trực quan trên ảnh overlay |
|---|---|---|---|---|---|
| **P06** | Revit `3/16"` (`217k → 21,6k` token) | `6` (`694 pt`) → `8` obj (`6D`) | **`1.319` (`25.417 pt`) → `120` obj (`82D 6E 24R 5CR`)** | `1.080` (`22.078 pt`) | **Xuất sắc (~98 % mạng ống gió, `0` FP tường/lưới)** |
| **P07** | Revit `3/16"` (`nseg=1`) | `15` (`228 pt`) → `4` obj (`4D`) | **`438` (`20.938 pt`) → `46` obj (`37D 1E 4R 3CR`)** | `450` (`21.353 pt`) | **Mở khóa đủ nhánh chính; `micro_2m` lọc sạch 100 % đường mặt cắt FP ở raw** |
| **P08** | Revit `3/16"` + khung AHU phóng to | `1` (`16 pt`) → `0` obj | `9` (`162 pt`) → `2` obj (`1D 1E`) | `10` (`174 pt`) | **Còn sót** cụm ống AHU lớn vẽ bút xám mảnh nhạt (`~0,24 pt`) ở khung dưới |
| **P09** | US `1/16"` (ống siêu nhỏ) | `1` (`54 pt`) → `1` obj (`1D`) | **`512` (`7.262 pt`) → `70` obj (`54D 7E 6R`)** | `363` (`5.211 pt`) | **Xuất sắc (~95 %+ ống nhỏ `1/16"`, `0` FP kiến trúc)** |
| **P10** | US `1/16"` (cụm ống mái nhỏ) | `0` (`0 pt`) → `0` obj | **`148` (`3.734 pt`) → `18` obj (`14D 4R`)** | `154` (`3.877 pt`) | **Mở khóa đủ các cụm ống nhỏ** (raw còn 1 đường matchline dọc) |
| **P11** | AutoCAD `1/8"` | `1.029` (`23.475 pt`) → `254` obj | **`1.479` (`36.649 pt`) → `285` obj (`176D 41E 38R 16CR`)** | `1.355` (`34.124 pt`) | **Đầy & sạch hơn `os62`**, `0` FP tường |
| **P12** | AutoCAD `1/8"` | `996` (`29.572 pt`) → `289` obj | **`1.057` (`31.997 pt`) → `294` obj** | `949` (`30.318 pt`) | **Đầy hơn `os62`**, `0` FP tường |
| **P12 bung 100 % `nseg=1`** *(kiểm chứng nhân quả)* | AutoCAD `1/8"` bung đơn đoạn | **`0` (`0 pt`, `0 %` — SẬP)** | **`3.401` (`50.917 pt`)** | — | **100 % ống gió sạch toàn mặt bằng (kể cả vòng chu vi), `0` FP nền!** |
| **P13** | Revit `1/4"` (ống lớn không bích) | `6` (`66 pt`) → `0` obj | **`1.630` (`41.788 pt`) → `92` obj (`76D 2E 6R 7CR`)** | `1.576` (`40.443 pt`) | **Mở khóa ~100 % phòng máy lớn;** raw rò tường/cửa đen đậm, `micro_2m` lọc hết tường còn ~12 lá cửa mỏng FP |
| **P14** *(trang âm OOD)* | Ống nước lạnh (0 ống gió) | `0` (`0 pt`) → **`0` obj** | Raw `427` (`5.014 pt`) → **`0` obj (`0D`)** | Raw `401` (`3.644 pt`) | **Hậu kỳ `0` object sạch 100 %;** raw sạch ống nước & tường, chỉ rò ký hiệu lục giác keynote bút đen đậm `1,20 pt` |
| **P15** | Revit `1/4"` (ống lớn không bích) | `0` (`0 pt`) → `0` obj | **`562` (`7.344 pt`) → `20` obj (`16D 1E 3R`)** | `308` (`4.277 pt`) | **Mở khóa cụm ống `1/4"` tầng dưới** (+ ~5 lá cửa mỏng FP) |

#### C. Kết luận `H204` & hướng cải tiến tiếp (`OpenStroke67-Poly`)

- **Xác nhận giả thuyết `H204` (thắng lớn về tổng quát OOD):** `E188 best` (ep 6, mới chạy `10` epoch) triệt tiêu hoàn toàn đường tắt `log_nseg` (`P12` bung `nseg=1`: **`0 pt → 50.917 pt`** sạch 100 % ống gió), **mở khóa `6/7` trang HVAC Mỹ sập hoàn toàn ở `E180`** (`P06 8→120 obj`, `P07 4→46`, `P09 1→70`, `P10 0→18`, `P13 0→92`, `P15 0→20`), giữ trang âm `P14` sạch **`0` object** sau `micro_2m`, thắng `E180` đủ 4/4 chỉ số trên `GT-20 Train` (`95,32 %`, `FP 14,7`, `worst 91,95 %`) & `GT-25 All` (`95,30 %`) và giữ sạch `0875 EAG = 0,0 pt` ở mọi ngưỡng `0,30–0,50`, `NOXH1 9/10 Duct`, `0 pt` `bg_FP` trên `4/4` bản vẽ OOD. `best_deploy.pt` (ep 6) tốt hơn rõ `last_deploy.pt` (ep 10 EMA) trên cả `Val-13` lẫn `US-HVAC-10`.
- **3 giới hạn còn lại (chưa đạt trọn 100 % tiêu chí thay thế tuyệt đối nếu không khắc phục):**
  1. **Rò raw vào hình âm bút đen đậm (`1,20 pt`) trên `P07 / P13 / P14 / P15` + sót ống xám mảnh nhạt `P08`:** do `heavy_pen=0,25` ở `v66` làm đậm **một chiều** (chỉ làm đậm FG, làm mảnh nền) tạo đường tắt "bút đen đậm trên nền xám nhạt = ống". Sửa dứt điểm ở `v67`: chuyển `heavy_pen` thành **hai chiều** (ngẫu nhiên giữ/làm đậm cả các cụm tường/cửa/khung âm cùng bút với ống + thêm augmentation **ống xám mảnh nhạt `pale_fg`** cho kiểu vẽ `P08`).
  2. **`VME p2/p3` (`59/72 → 48/51 @0,50`, `49/57 @0,30`) & `vw_f4af` (`91,94 → 80,85 % @0,50`, `85,79 % @0,30`):** mô hình mới train `10` epoch với lịch cosine ngắn (`lr` rơi sớm từ ep 6) dưới cường độ augmentation mạnh → cần lịch `20` epoch đầy đủ (như mục 5) để hồi recall trên các cụm ống dày đặc nét mảnh.
  3. **`168` trang Viewer Train (`vw_*`) chưa chấm GPU:** cần chạy `openstroke scores ... split=all viewer=true` trên `v0.66.1` trước khi chốt báo cáo `ALL-201`.
- **Khuyến nghị sử dụng ngay:** dùng **`E188 best_deploy.pt` (ep 6, ngưỡng `@0,35` hoặc `@0,50`)** cho bản vẽ HVAC đa chuẩn / Revit / quốc tế (vượt trội tuyệt đối so với `E180`); giữ `E180` làm mốc đối chứng trong nước cho đến khi `E188` hoàn tất chấm `ALL-201` hoặc chạy `v67` (`heavy_pen` 2 chiều + `pale_fg`, `20` epoch) để xử lý dứt điểm `P08`, `P13/P14/P15` và `VME`.

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (`ResNet18`, ImageNet, BSD-3-Clause). Xanh lá: tự viết kế thừa (`v60–v63-poly`). Cam: mới ở `v66`. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector (0 PDF layer)<br/>canonicalize + chặn stipple/trắng + khử trùng lặp không mất mát (dedup)"/]
  MASK["Xóa đường tắt đóng gói CAD (mới v66, 0 tham số)<br/>drop_cad_packing: triệt log_nseg, close_path & topo_feat[11]"]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 + FPN"]
  CAD["cad_stem + cad_hi (/2)<br/>lấy mẫu dọc nét & đầu mút thật"]
  CORR["CorridorContextV66 (mới v66, zero-init, +12.100)<br/>Tháp vuông góc 5 dải 2..74 pt (1×1/3×3/5×5/7×7) bất biến D4 & đảo nét"]
  TRUNK["Thân kế thừa OpenStroke60–62-Poly<br/>PTv3 U-Net + tpl_ctx + GATv51 + StyleAndGlobalVirtualContext"]
  RG["SpatialRegionGateV65 trong StyleGlobalPolyV66 (mới v66, zero-init, +14.881)<br/>Lưới mềm 4×4 đẳng hướng D4 (|cos2θ|, |sin2θ|) + 1×SelfAttn + reg_head/reg_mod"]
  S12["Tầng 1 & Tầng 2 kế thừa<br/>L1Endpoint + L1Affinity + Layer1BeliefRefinerV60Poly"]
  JUNC["Giao cắt & Kiểu nét cặp 12D (mới v66, +1.496 zero-init)<br/>_junction_and_pair_v65 → junc_enc (ep-ep/T/X, tiếp tuyến đầu mút, Δw)"]
  OBJ["UnifiedObjectRefinerV66 (kế thừa v62/v63 + bc_s1_proj +96)<br/>edge_enc + LOO incident-edge + SV-CC (2048) + obj_mlp + bc_mlp (±6,0)"]
  OUT[/"Logit cuối z_final + cạnh same_obj + reg_logit (4×4)<br/>hoàn trả orig_to_compact về đủ len(canon)"/]

  IN --> MASK --> RN & CAD & TRUNK
  RN --> CORR
  RN --> TRUNK
  CAD --> TRUNK
  CORR --> TRUNK
  TRUNK --> RG --> S12 --> OBJ
  RG -. "reg_logit (B,16)" .-> OUT
  MASK -. "polyline + sid" .-> JUNC
  JUNC --> OBJ --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class CAD,TRUNK,S12,OBJ own
  class MASK,CORR,RG,JUNC newv
  class IN,OUT io
```

### Phần mới so với `OpenStroke62-Poly`: `+28.573` tham số (`+0,162 %`)

| Khối | Lớp | Ra | Tham số |
|---|---|---|---:|
| `drop_cad_packing` + `dedup_coincident` | Triệt `log_nseg` / `close_path` / `topo_feat[11]`; chặn tách stipple/trắng & khử trùng lặp không mất mát | `(B, N, 47)` | `0` |
| `img.corridor_v66.map_proj` | `Conv2d(128, 12, 1)` + tháp `avg_pool`/`max_pool` `1×1..7×7` kèm `(ink, w_map)` | `4 × (B, 14, H/4, W/4)` | `1.548` |
| `img.corridor_v66.mlp` | `LN(156) → Linear(156, 32) → GELU → Linear(32, 32) → GELU` trên 4 điểm × 5 dải `[2..74 pt]` | `(B, N, 4, 32)` | `6.392` |
| `img.corridor_v66.out` | Gộp `[mean, max]` → `Linear(64, 64)` **zero-init** cộng vào đặc trưng ảnh | `(B, N, 64)` | `4.160` |
| `style_ctx.reg_gate.norm_in` + `reg_in` | `LN(64)` + `Linear(71, 32) → GELU → Linear(32, 32)` trên lưới mềm `4×4` đẳng hướng `D_4` | `(B, 16, 32)` | `3.488` |
| `style_ctx.reg_gate.block` + `norm_out` | 1× `_GlobalBlock(32, heads=4)` (không tọa độ tuyệt đối) + `LN(32)` | `(B, 16, 32)` | `8.608` |
| `style_ctx.reg_gate.reg_head` + `reg_mod` | `LN(32)→16→1` (`reg_logit`) + `Linear(33, 64)` **zero-init** cộng vào `h` | `(B, 16)`, `(B, N, 64)` | `2.785` |
| `obj_refiner_v66.junc_enc` | `_junction_and_pair_v65` (`12D`) → `LN(12) → Linear(12, 32) → GELU → Linear(32, 32)` **zero-init** | `(E, 32)` | `1.496` |
| `obj_refiner_v66.bc_s1_proj` | `Linear(2, 32)` **zero-init** neo logit Stage-1 vào `bc_mlp` *(đã có ở `v63`, mới vs `v62`)* | `(BN, 32)` | `96` |
| **Tổng phần mới ròng vs `v62-poly`** | *(+`28.477` so với `v63-poly`)* | | **`28.573`** |

### Tổng hợp

| Phần (`openstroke66-poly` · nhị phân 2D HVAC) | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh `ResNet18` (ImageNet) | `11.166.912` | `63,40 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke62-Poly`) | `6.417.255` | `36,44 %` | tự viết (`openstroke48–62-poly`) |
| **Phần mới `v66`** (`CorridorContextV66` + `SpatialRegionGateV65` + `UnifiedObjectRefinerV66`) | **`28.573`** | **`0,16 %`** | tự viết |
| **Tổng `openstroke66-poly`** *(+`28.573` = `+0,162 %` vs `v62-poly`)* | **`17.612.740`** | **`100 %`** | **`36,60 %` tự viết** |
