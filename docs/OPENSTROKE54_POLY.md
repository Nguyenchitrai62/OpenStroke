# OpenStroke54-Poly: OpenStroke53-Poly + chặn độ tin cậy lan trên nền (cặp nền–nền trong loss liên kết + mẫu âm dãy ô đỗ xe)

Sổ cái: F287, F290 (bằng chứng), **F291** (thiết kế). Giả thuyết: **H189** (E169).
Code:
- `openstroke/models/openstroke54.py`: `OpenStroke54`, cờ `aff_bg_pairs`.
- `openstroke/models/openstroke51.py`: `l1_affinity_loss(z0=...)`.
- `openstroke/data.py`: `inject_parking_rows`, `Augment.neg_parking`.

Test: `tests/test_os54.py`. Model: `model=openstroke54-poly` *(bí danh cũ: `openstroke54`)*. User 2026-12-03: cần bản kế tiếp để train ngay sau E168 (giữ phiên GPU Colab).

Ký hiệu như `docs/OPENSTROKE52_POLY.md` và `docs/OPENSTROKE53_POLY.md`.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| E166 @0,95: PDF ghép `bg_FP` (vạch kẻ ô đỗ xe) / 0875 miệng gió `EAG` | 2.066 / 0 pt | F287 |
| E167 @0,95 | 280 / 190 pt | F290 |
| Ở ngưỡng chọn theo hậu kỳ trên Val13: E166 @0,70 / E167 @0,50 | 2.122 / 2.073 pt; 3.716 / 3.691 pt | F290 |
| Đường F2 polygon Val13 theo ngưỡng | phẳng 0,5–0,9 → ngưỡng sản phẩm hay nằm thấp | F288 |
| Loss liên kết v51–v53 | chỉ trên liên kết có ít nhất một nét là ống: liên kết nền–nền chưa từng được dạy | code |
| v53 thêm liên kết chạm + thứ tự vẽ cho khối cứu nét | vạch ô đỗ xe, nan miệng gió chạm nhau và vẽ liền nhau → nhiều đường lan | F289 |
| `neg_boxes` hiện có (7 họ: hộp đôi, dãy ô, bàn, FCU, miệng gió, nan, hatch khung tên) | không có họ "dãy ô đỗ xe" | `data.inject_neg_boxes` |

Đọc bảng:
- Nét thừa trên bản vẽ lạ là chuỗi nét nền nằm cạnh nhau. Một nét lên điểm cao thì các nét kề lên theo.
- Ở ngưỡng mà hậu kỳ trên Val13 ưa, lỗi này tăng 10–20 lần so với ngưỡng 0,95.
- v53 mở thêm đường lan nhưng chưa dạy model rằng liên kết nền–nền không mang tính liên tục.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v54 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Liên kết nền–nền chưa từng có đích trong loss | `l1_affinity_loss(z0)`: thêm liên kết nền–nền có điểm stage-1 của một đầu ≥ 0,5, đích 0 (cân bằng dương / âm như cũ) | Độ tin cậy không lan theo chuỗi nền đang bị chấm cao | Nét thừa OOD không giảm |
| Không có mẫu âm dạng dãy ô đỗ xe | `neg_parking` 0,35: 1–3 dãy mỗi cửa sổ, 4–12 vạch 25–120 pt cách 12–60 pt, 90° hoặc 60° / 45°, có / không đường chuẩn, đơn hoặc lưng tựa lưng. 60 % đúng màu + độ dày của một ống trong cửa sổ, 40 % mảnh hơn. Liên kết như bộ dựng đồ thị: vạch–chuẩn chữ T + chạm, vạch liền nhau thứ tự vẽ | Bỏ vạch đỗ xe cả ở ngưỡng thấp | (gộp) |

Đây là thay đổi gộp hai phần cùng nhắm một lỗi. Ablation sau nếu đạt: chỉ `aff_bg_pairs`.

## 3. Chi tiết

- Mạng giống hệt v53 (không thêm tham số). Checkpoint v53 nạp thẳng; từ E155, bước 0 = E155 (test).
- Mẫu âm sinh từ hình học tổng hợp, nhãn nền, không đọc nhãn val, không sửa GT. Đặc trưng lân cận tính lại như `neg_boxes`.
- Chi phí: loss thêm một mặt nạ trên liên kết (rẻ). Mẫu âm thêm khoảng 10–70 shape mỗi cửa sổ khi bật. Chưa đo GPU.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean`, preset `openstroke54`. Đối chứng: E168 (v53, cùng công thức trừ hai thay đổi
trên). Chọn epoch / ngưỡng theo F288. OOD đo ở **ngưỡng đã chọn theo hậu kỳ** và ở 0,95.

| | E166 | E167 | E168 (v53) | **Kỳ vọng E169 (v54)** |
|---|---|---|---|---|
| PDF ghép `bg_FP` @ ngưỡng chọn | 2.122 (@0,70) | 3.716 (@0,50) | 1.402 (@0,50) | ≤ 50 % của E168, và ≤ 1.500 pt |
| 0875 `EAG` @ ngưỡng chọn | 2.073 | 3.691 | 4.484 | ≤ 50 % của E168 |
| PDF ghép `bg_FP` @0,95 | 2.066 | 280 | 17 | ≤ 500 pt |
| POLY Val13 (chọn theo hậu kỳ) | 0,9133 | 0,9103 | 0,9075 | ≥ E168 − 0,005 |
| Object thiếu cạnh | 0,105 | 0,098 | 0,104 | ≤ E168 + 0,005 |
| `duct_R` PDF ghép / 0875 @ ngưỡng chọn | 0,446 / 0,661 | 0,464 / 0,662 | 0,462 / 0,655 | ≥ E168 − 0,02 |

**Đạt H189:**
- Nét thừa OOD (PDF ghép + 0875) ở ngưỡng chọn giảm ≥ 50 % so với E168.
- POLY ≥ E168 − 0,005.
- Object thiếu cạnh ≤ E168 + 0,005.
- `duct_R` không giảm quá 0,02.

**Bác bỏ:**
- Nét thừa OOD giảm < 20 %, HOẶC
- POLY < E168 − 0,010, HOẶC
- `duct_R` giảm > 0,04.

Số E168 điền 2026-12-03 (F295). Với E168, mức đạt tương ứng: PDF ghép `bg_FP` @ ngưỡng chọn ≤ 701 pt, 0875 `EAG` ≤ 2.242 pt,
POLY ≥ 0,9025, object thiếu cạnh ≤ 0,109.

Không nới tiêu chí sau khi có số.

## 5. Lệnh

Chạy ngay sau E168, trong cùng phiên Colab. Cài lại gói để có bản mới:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke54 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke54_HVAC \
  name=e169_os54_hvac_bgguard
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke54 ... (new: ..., contact_links, aff_bg_pairs)`.
- Dòng `augment`: có `neg_parking 0.35`.
- Đồ thị `g5c1` đã có cache từ E168, nên không dựng lại.

## 6. Kết quả thật

**E169 (`F:/Downloads/e169_os54_hvac_bgguard`, 15 epoch, 1,37 h; best = epoch 8, last = epoch 15; H189).** Đối chứng E168 (v53). Val13; POLY chọn
theo luật vùng phẳng F288 trên điểm TTA ×8; OOD mù (`tools/eval_ood_hvac.py`).

| | E166 | E168 (v53) | **E169 (v54)** |
|---|---|---|---|
| F2 nét Val13 (TTA ×8) | 0,9543 | 0,953 | **0,957** best @0,85 (GT5 0,950, VW8 0,964); last 0,9543 |
| P @0,5 | — | 0,858 | 0,877 |
| Object model strokes / mx / 6cls | 0,874 / 0,893 / 0,882 | 0,852 / 0,888 / 0,875 | 0,863 / 0,892 / 0,880 |
| Object thiếu cạnh @0,95 | 0,105 | 0,104 | 0,104 (best) / 0,108 (last) |
| POLY (chọn theo hậu kỳ) | 0,9133 | 0,9075 | 0,9097 (last @0,50; đỉnh vùng phẳng 0,9105) |
| PDF ghép `bg_FP` @ ngưỡng chọn | 2.122 | 1.402 | **2.149** (best @0,5: 3.824) |
| 0875 `EAG` @ ngưỡng chọn | 2.073 | 4.484 | **4.744** (best @0,5: 4.882) |
| PDF ghép / 0875 `bg_FP` @0,95 | 2.066 / 0 | 17 / 273 | 2 / 628 (best 0 / 1.035) |
| `duct_R` PDF ghép / 0875 @ ngưỡng chọn | 0,446 / 0,661 | 0,462 / 0,655 | 0,463 / 0,661 |

- **H189 theo tiêu chí ghi trước: bác bỏ.** Nét thừa OOD ở ngưỡng chọn (PDF ghép + nan miệng gió 0875) 6.893 pt so với 5.886 pt của E168, tăng 17 % (cần giảm ≥ 50 %;
  bác bỏ khi giảm < 20 %). POLY, object thiếu cạnh và `duct_R` trong ngưỡng cho phép.
- Mẫu âm ô đỗ xe tổng hợp và cặp nền–nền không chuyển được sang vạch kẻ ô đỗ xe / nan miệng gió thật ở ngưỡng thấp. Ở 0,95 vạch ô đỗ xe vẫn sạch (0–2 pt) như E168.
- Hai checkpoint của cùng run lệch nhau 1,8 lần về nét thừa PDF ghép ở 0,5 (best 3.824 so với last 2.149): một con số OOD trên một trang dao động mạnh giữa
  các epoch, nên tiêu chí OOD theo một checkpoint là thước đo nhiễu.
- Điểm cộng: F2 nét cao nhất từ trước (0,957), P ở ngưỡng 0,5 tăng 0,019 so với E168. Bản dùng thực tế vẫn giữ E166 (POLY cao nhất).

**Bổ sung F297 (OOD ở mức object sau hậu kỳ của app, `tools/eval_ood_objects.py`):** user dùng thực tế E169 @0,5 thấy tốt. Ở mức object, hậu kỳ
lọc khoảng 90 % nét thừa mà tiêu chí H189 đếm: 0875 object thừa E169 last @0,5 19 / 774 pt (E166 @0,7 9 / 446, E166 @0,5 17 / 719); PDF ghép 3 / 2.005 pt
(2 / 1.336; 3 / 1.658); MB TH4 0 (E166 1); các trang khác 0. Recall object ngang nhau. H189 vẫn bác bỏ theo tiêu chí ghi trước (mức nét), nhưng ở mức
sản phẩm E169 ≈ E166 trên bản vẽ lạ. Chọn theo TTA ×1 như app: ep13 @0,60, POLY 0,9089 (`product_deploy.pt`).

- **Đối chiếu hậu kỳ mới nhất (ngưỡng công bằng, đủ Train-188 + Val-13 + OOD7):** Val13 LIVE **`E169 ep14 @0,80`** đạt `POLY50 91,34%` (`GT5 94,16%` / `VW8 89,26%`, `POLY75 90,06%`, `493 FP`, F2 nét raw `0,952`); `E169 best @0,65` đạt `POLY50 91,12%` (`F2 nét raw 0,959` @0,70). Trên OOD7 `@0,50`: `VME 57/51`, `PDF ghép R 0,446 (5 fp)`, nhưng `0875` vẫn nổ `20 fp` (`EAG 518 pt`). Mốc trần hậu kỳ toàn tập `ALL-201` Oracle GT (`80.792` object): `POLY50 96,01%` (`Train-188: 96,11%`, `Val-13 Oracle: 93,83%`).

## 7. Phụ lục: kiến trúc theo lớp

`OpenStroke54` giữ nguyên `100%` mạng và `17.563.677` tham số của `OpenStroke53` ([OPENSTROKE53_POLY.md](OPENSTROKE53_POLY.md) mục 7); thay đổi nằm ở bước tăng cường mẫu âm `inject_parking_rows` khi train và bổ sung cặp nền–nền có `z0 ≥ 0,5` trong `l1_affinity_loss(z0)`.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke53`). Cam: mới ở v54 (mẫu âm & loss liên kết). Nét đứt: tín hiệu giám sát khi train.

```mermaid
flowchart TB
  IN[/"Nét vector + đồ thị g3 / g5c1"/]
  PARK["inject_parking_rows (mới, chỉ train)<br/>neg_parking = 0,35 · 1–3 dãy ô đỗ xe<br/>+ cạnh T / chạm / thứ tự vẽ"]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
  TRUNK["Thân OpenStroke53 · 6,35M<br/>ImageBranchV51 + PTv3 U-Net + GATV51×4 + topo_diff"]
  Z0["Stage-1 head → z0"]
  AFF["Layer1AffinityNet (11,5K, 64 loại)<br/>a_ij không confirmation bias"]
  LOSS["l1_affinity_loss(z0) (mới, aff_bg_pairs)<br/>thêm cặp nền–nền có max(z0_i, z0_j) ≥ 0,5 → đích 0"]
  REF["Layer1EndpointBlock + Layer1BeliefRefinerV52<br/>trên full links g5c1"]
  OUT[/"z_final + EdgeHeadV48 + GroupClsHead"/]

  IN --> PARK --> RN & TRUNK & AFF
  RN --> TRUNK --> Z0 --> REF --> OUT
  Z0 -. "lọc cặp nền–nền z0 ≥ 0,5" .-> LOSS
  AFF -. "a_ij" .-> LOSS & REF

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class TRUNK,Z0,AFF,REF own
  class PARK,LOSS newv
  class IN,OUT io
```

### Phần mới: chặn lan truyền nền và mẫu âm dãy ô đỗ xe, 0 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `inject_parking_rows` (`data.py`) | Sinh `1–3` dãy ô đỗ xe tổng hợp (`4–12` vạch `25–120 pt`, góc `90°/60°/45°`, `60%` trùng style ống, `p = 0,35`), kèm cạnh chữ T / chạm / thứ tự vẽ, nhãn nền | `+10–70` shape/cửa sổ | `0` |
| `l1_affinity_loss(z0)` (`aff_bg_pairs`) | Bổ sung cặp cạnh nền–nền có ít nhất 1 đầu đạt `z0 ≥ 0,5` vào tập mẫu âm đích `0` của BCE cân bằng cho `Layer1AffinityNet` | scalar loss | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,6 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke53`) | `6,40M` (`6.396.765`) | `36,4 %` | tự viết (`openstroke53`) |
| **Phần mới `OpenStroke54` (`aff_bg_pairs` + `neg_parking`)** | **`0`** | **`0,0 %`** | tự viết |
| **Tổng** | **`17,56M` (`17.563.677`)** | | `36,4 %` tự viết |
