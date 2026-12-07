# OpenStroke53-Poly: OpenStroke52-Poly + khối cứu nét đọc mọi quan hệ vector của trang (chạm 2,5 pt + thứ tự vẽ)

Sổ cái: F284–F288 (bằng chứng), **F289** (thiết kế + probe). Giả thuyết: **H188** (E168).
Code:
- `openstroke/graph.py`: `contact_edges`, `draw_order_edges`, `merge_link_bits`, `contact_links`; biến thể đồ thị `contact`, cache
  `*.graph.g5c1.npz`.
- `openstroke/models/openstroke2.py`: `TRUNK_KIND_MASK`, `trunk_emask`, `flat_links(full=)`.
- `openstroke/models/openstroke51.py`: `_rescue_inputs`.
- `openstroke/models/openstroke53.py`: `OpenStroke53`.

Test: `tests/test_os53.py`. Model: `model=openstroke53-poly` *(bí danh cũ: `openstroke53`)*. User 2026-12-03: "tạo một version kiến trúc khai thác triệt để data vector".

Ký hiệu như `docs/OPENSTROKE52_POLY.md`: Val13, object thiếu cạnh, POLY (F2 polygon sau `faces_first_hybrid`).

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| E166 (v51) Val13: F2 nét ở ngưỡng tốt nhất / object thiếu cạnh / POLY tại lựa chọn theo hậu kỳ | 0,9543 / 0,105 / 0,9133 (best @0,70) | F287, F288 |
| Cạnh bị sót của object thiếu cạnh (E166 @0,95, 785 cạnh) có liên kết tới cạnh đã chọn cùng object | g3 63 %, **chạm 2,5 pt 72 %, thứ tự vẽ 34 %, gộp 81 %** | F289 probe |
| … có đầu nét chạm thân / góc / đầu nét đã chọn ≤ 2,5 pt | 84–87 % (g3 dùng 0,5 pt) | F284 |
| Cặp nét liền nhau của cùng object vẽ ngay sau nhau theo `seqno` | 70 % (≤ 3: 81 %) | F285 |
| Liên kết mỗi nét: g3 / chạm 2,5 pt / thứ tự vẽ / dòng mới không có kind g3 | 4,64 / 8,53 / 2,00 / 7,28 | F289 probe |
| Thêm liên kết mới vào GAT của thân (facing, E146 / E147) | tụt gom cụm Viewer8, tăng hộp cô lập 0875 → bác bỏ | F236–F237 |
| Hình học đủ đỉnh thay 16 điểm | 0,0 % chiều dài ống ở shape > 16 đoạn: trần ~0 | F285 |
| Luật thứ tự vẽ không học (cứu / bỏ nét) | +0,001–0,002 F2 nét | F285 |
| Hoàn thiện object lý tưởng rồi chạy hậu kỳ (Val13) | POLY +0,003 | F284 |

Đọc bảng:
- Mọi thông tin vector đã có (màu, độ dày, kiểu vẽ, hình học, đầu nét thật) đã vào model từ v51.
- Hai quan hệ còn bỏ phí là **chạm 0,5–2,5 pt** và **thứ tự vẽ**. Gộp lại, chúng nối được 81 % cạnh bị sót tới một cạnh đã chọn, so với
  63 % của g3.
- Đưa liên kết mới vào thân từng làm hỏng model (E146 / E147). Vì vậy v53 chỉ cấp chúng cho các khối cứu nét.
- Trên Val13, trần POLY từ việc bắt đủ nét rất thấp (+0,003). Lợi ích kỳ vọng nằm ở mức nét (object đủ cạnh) và ở bản vẽ lạ, không phải
  POLY Val13.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v53 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Chạm thật lệch 0,5–2,5 pt, g3 bỏ sót | Liên kết **chạm** (bit 16): đầu nét trong 2,5 pt của đầu nét hoặc thân nét khác (luật `endpoint_edges` / `tee_edges`, bỏ nút hub > 32 đoạn). Khe đầu nét của v52 đưa chúng vào kênh hai đầu | Object thiếu cạnh giảm thêm | Không thấp hơn E166 |
| CAD vẽ một object liền một mạch | Liên kết **thứ tự vẽ** (bit 32): mỗi nét nối với 2 nét vẽ ngay sau nó | Cùng giả thuyết | (gộp) |
| Liên kết mới làm hỏng thân (E146 / E147) | Thân (GAT, `topo_diff`, đặc trưng topo, đầu cạnh) chỉ thấy kind g3 (`trunk_emask`, `flat_links` mặc định). Chỉ endpoint block, mạng liên kết và refiner đọc `flat_links(full=True)` | Bước 0 = E155; gom cụm không tụt | POLY < E166 − 0,01, hoặc FP OOD tăng rõ |
| Mạng liên kết cần biết loại liên kết | Embedding loại liên kết của `l1_aff` lên 64 tổ hợp bit (mới, khởi tạo nhỏ) | Học được loại nào mang tính liên tục | (gộp) |

Đây là thay đổi gộp hai loại liên kết cùng phục vụ một giả thuyết. Ablation sau nếu E168 đạt: E168b chỉ liên kết chạm (bỏ bit 32 khi dựng
đồ thị).

## 3. Chi tiết

- Tham số: bằng v52 cộng 448 (`l1_aff.kind_emb` 8×8 → 64×8). Khởi tạo từ E155, mọi phép chiếu mới zero-init, bước 0 = E155 (test).
- Dữ liệu: dùng lại `e13_v7_clean`. Đồ thị `contact` được dựng một lần ở bước đặc trưng trên Colab và cache riêng (`.graph.g5c1.npz`),
  không đụng cache g3 cũ.
- Suy luận: `Predictor` và `openstroke scores` tự dựng đồ thị `contact` khi checkpoint có `contact_links`.
- Chi phí (CPU, cửa sổ dày nhất 65.536 nét):
  - Liên kết của khối cứu nét 474k → 592k (+25 % ở cửa sổ này; trung bình trang +7,3 liên kết mỗi nét).
  - Forward suy luận v51 5,3 s → v53 5,7 s (+7 %). Khe đầu nét giờ đọc lại khoảng cách đầu nét–polyline mà hình học v51 đã tính
    (`d_i0` … `d_j1`), không tính lại (test cho kết quả trùng `end_contacts`); v52 cũng được lợi.
  - Bộ nhớ giữ cho backward: có tính lại 3,4 GiB mỗi cửa sổ như v51; không tính lại 11,86 GiB (v51 11,55).
  - Chưa có số GPU.
- Không đổi: thân, nhánh ảnh, công thức train, augmentation, nhãn, split.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, **15 epoch** (cùng E166), `e13_v7_clean`, preset `openstroke53`. Chọn epoch và ngưỡng theo giao thức F288
(`tools/select_by_product.py`, mục 4b của `docs/OPENSTROKE52_POLY.md`).

| | E166 (v51) | E167 (v52) | **Kỳ vọng E168 (v53)** |
|---|---|---|---|
| POLY Val13 tại lựa chọn theo hậu kỳ | 0,9133 | chờ | ≥ 0,910 |
| Object thiếu cạnh (ngưỡng đã chọn) | 0,105 (@0,95) | chờ | ≤ 0,085 |
| F2 nét Val13 ở ngưỡng tốt nhất (TTA ×8) | 0,9543 | chờ | ≥ 0,950 |
| OOD PDF ghép `bg_FP` | 2.066 pt | chờ | ≤ 2.066 pt |
| OOD 0875 `*AG` | 0 pt | chờ | ≤ 500 pt |
| `max_mem_gb` / phút mỗi epoch | 51,4 / ~8,3 | chờ | ≤ 65 / ≤ 11 |

**Đạt H188:**
- Object thiếu cạnh ≤ 0,090 và thấp hơn E166 ít nhất 0,010.
- POLY ≥ E166 − 0,005 (≥ 0,908).
- F2 nét ≥ 0,947.
- `bg_FP` PDF ghép ≤ 2.500 pt.

**Bác bỏ:**
- Object thiếu cạnh ≥ E166, HOẶC
- POLY < 0,903, HOẶC
- F2 nét < 0,940, HOẶC
- `bg_FP` PDF ghép > 4.000 pt.

Ở giữa hai mức là vùng xám. Không nới tiêu chí sau khi có số.

## 5. Lệnh

Chạy sau khi E167 xong. Cài lại gói từ `main` (bản ≥ 0.53.0):

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke53 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke53_HVAC \
  name=e168_os53_hvac_vecrel
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke53 ... (new: ..., contact_v52, contact_links)`.
- Bước đặc trưng dựng lại đồ thị (cache `g5c1` mới).
- `GPU_mem` epoch 1 dưới khoảng 65G.
- Thư mục `fold0/epochs/` có `ep01_deploy.pt`, `val_ep01.npz`…

Sau khi train, ở máy: `py -3.12 tools/select_by_product.py <run> --data datasets/e13_v7_clean`, probe object thiếu cạnh và OOD mù ở
ngưỡng đã chọn.

## 6. Kết quả thật

**Kết quả cuối E168 (`F:/Downloads/e168_os53_hvac_vecrel`, 15 epoch, 1,38 h; best = last = epoch 15; H188).** So với E166 (v51, 15 epoch, 2,40 h)
và E167 (v52, 10 epoch). Val13; POLY = F2 polygon sau hậu kỳ (`faces_first_hybrid`), chọn theo luật vùng phẳng F288 trên điểm TTA ×8.

| | E166 | E167 | **E168** |
|---|---|---|---|
| F2 nét (TTA ×8, ngưỡng tốt nhất) | 0,9543 | 0,9513 | 0,953 (@0,90) |
| F2 nét GT5 / VW8 | 0,940 / 0,963 | 0,942 / 0,959 | 0,945 / 0,959 |
| Object chỉ model strokes / mx / 6cls | 0,874 / 0,893 / 0,882 | 0,859 / 0,884 / 0,879 | 0,852 / 0,888 / 0,875 |
| 6cls GT5 / VW8 | 0,897 / 0,871 | 0,904 / 0,861 | 0,894 / 0,861 |
| **Object thiếu cạnh @0,95** | 0,105 | 0,098 | **0,104** |
| **POLY (chọn theo hậu kỳ)** | 0,9133 (best @0,70) | 0,9103 (last @0,50) | **0,9075** (best @0,50; GT5 0,9379, VW8 0,8851) |
| PDF ghép `bg_FP` @0,95 / @ ngưỡng chọn | 2.066 / 2.122 | 280 / 3.716 | **17 / 1.402** |
| 0875 `EAG` @0,95 / @ ngưỡng chọn | 0 / 2.073 | 190 / 3.691 | 273 / **4.484** |
| `duct_R` PDF ghép / 0875 @ ngưỡng chọn | 0,446 / 0,661 | 0,464 / 0,662 | 0,462 / 0,655 |
| Thời gian | 2,40 h | 1,61 h (10 ep) | **1,38 h** |

- Chọn epoch từ `epochs/` (TTA ×1): đỉnh POLY 0,9065 (ep15 @0,70), luật vùng phẳng chọn ep08 @0,50 (0,9058); đường POLY phẳng từ epoch 2 tới 15 (0,903–0,9065).
- Cạnh bị sót của object thiếu cạnh (793): 83 % ngắn, 84 % có đầu nét chạm thân / đầu cạnh đã chọn, 33 % có điểm < 0,03 (model chắc chắn sai), 38 % ≥ 0,3.
  Liên kết chạm / thứ tự vẽ đã đưa tới gần hết các cạnh này (F289: 81 %), nhưng khối cứu nét không tận dụng được.
- **H188 theo tiêu chí ghi trước: vùng xám.** Không đạt (object thiếu cạnh 0,104 > 0,090; POLY 0,9075 < 0,908), không chạm bác bỏ (0,104 < 0,105; POLY ≥ 0,903;
  F2 nét 0,953; `bg_FP` 1.402 pt). Vạch kẻ ô đỗ xe giảm rõ ở mọi ngưỡng, nhưng nan miệng gió 0875 tăng ở ngưỡng thấp và POLY thấp nhất trong ba bản.
  Bản dùng thực tế giữ E166.

**Log tạm E168 (`e168_os53_hvac_vecrel`, epoch 1–8 / 15, user gửi 2026-12-03).** So cùng epoch với E166 (v51, cũng 15 epoch) và E167
(v52, 10 epoch nên lịch LR giảm nhanh hơn). Val13, TTA ×1, ngưỡng chọn theo F2 nét.

| Epoch | F2 nét E168 / E166 / E167 | mx GT E168 / E166 | mx Viewer E168 / E166 | 6cls Viewer E168 / E166 |
|---|---|---|---|---|
| 2 | 0,951 / 0,951 / 0,943 | 0,895 / 0,901 | 0,884 / 0,891 | 0,859 / 0,861 |
| 3 | 0,949 / 0,952 / 0,951 | 0,884 / 0,898 | 0,878 / 0,903 | 0,852 / 0,860 |
| 6 | 0,953 / 0,952 / 0,949 | 0,871 / 0,870 | 0,880 / 0,910 | 0,856 / 0,872 |
| 8 | 0,949 / 0,946 / 0,948 | 0,872 / 0,866 | 0,885 / 0,909 | 0,859 / 0,873 |

- F2 nét ngang E166 (trung bình epoch 2–8: 0,9494 so với 0,9487; E167 0,9467). Ngưỡng chọn lên 0,95–0,98 từ epoch 3 (lưới mới tới 0,99).
- Object Viewer thấp hơn E166 0,02–0,03 (mx) và 0,01–0,02 (6cls), ngang E167: phần thay đổi chung của v52 / v53 (kênh khe đầu nét, che nét ngắn) có thể làm giảm P object trên trang Viewer. Chưa kết luận khi chưa có số cuối run.
- Tốc độ 1,5–1,6 s / bước, khoảng 5,2 phút / epoch (E166 2,5 s / bước, 8,5 phút), bộ nhớ 39–55 GB.
- Tiêu chí H188 (object thiếu cạnh, POLY chọn theo hậu kỳ, nét thừa OOD) chỉ đo được khi có thư mục run: `tools/select_by_product.py`, probe object thiếu cạnh, `tools/eval_ood_hvac.py`.
- **Đối chiếu hậu kỳ mới nhất (ngưỡng công bằng, đủ Train-188 + Val-13):** `E168 @0,50` đạt Val13 LIVE **`POLY50 91,10%`** (`GT5 93,78%` / `VW8 89,12%`, `POLY75 89,81%`, `635 FP`, F2 nét raw `0,953`); mốc trần hậu kỳ toàn tập `ALL-201` Oracle GT (`80.792` object): `POLY50 96,01%` (`Train-188: 96,11%`, `Val-13 Oracle: 93,83%`).

## 7. Phụ lục: kiến trúc theo lớp

Thân PTv3 U-Net, nhánh ảnh `ImageBranchV51`, `GraphAttentionV51 × 4`, `StyleGlobal`, `CompBridge`, `EdgeGatedDiffusion`, đầu cạnh/cụm giữ nguyên đồ thị `g3` của `OpenStroke52` ([OPENSTROKE52_POLY.md](OPENSTROKE52_POLY.md)). Khác biệt là mở rộng đồ thị `g5c1` riêng cho các khối cứu nét và mở rộng bảng nhúng loại liên kết trong `Layer1AffinityNet` (`+448` tham số).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke52`). Cam: mới ở v53. Nét đứt: phân luồng đồ thị `g3` vs `g5c1`.

```mermaid
flowchart TB
  IN[/"Trang vector (47D + 16 điểm + seqno)"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
  G3["Đồ thị g3 (0,5 pt)<br/>bit 1 / 2 / 4 (kế thừa)"]
  G5C1["Đồ thị mở rộng g5c1 (mới, *.graph.g5c1.npz)<br/>+ bit 16 chạm 2,5 pt + bit 32 thứ tự vẽ ±2"]
  TRUNK["Thân OpenStroke52 · 6,35M<br/>ImageBranchV51 + PTv3 U-Net + GATV51×4 + topo_diff<br/>(trunk_emask lọc về chỉ bit g3)"]
  Z0["Stage-1 head → z0"]
  RESC["Khối cứu nét trên flat_links(full=True) (mới)<br/>Layer1EndpointBlock + Layer1AffinityNet (kind_emb 64×8, +448)<br/>+ Layer1BeliefRefinerV52"]
  OUT[/"z_final + EdgeHeadV48 + GroupClsHead"/]

  IN --> RN & G3 & G5C1 & TRUNK
  RN --> TRUNK --> Z0 --> RESC --> OUT
  G3 -. "TRUNK_KIND_MASK = 15" .-> TRUNK
  G3 --> G5C1
  G5C1 -. "full links (64 tổ hợp bit)" .-> RESC

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class G3,TRUNK,Z0 own
  class G5C1,RESC newv
  class IN,OUT io
```

### Phần mới: đồ thị tiếp xúc + thứ tự vẽ cho khối cứu nét, +448 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `contact_edges` + `draw_order_edges` (`graph.py`) | Dựng cạnh chạm `≤ 2,5 pt` (bit 16, bỏ hub > 32 đoạn) và thứ tự vẽ `±2` theo `seqno` (bit 32), lưu cache `*.graph.g5c1.npz` | `E_full` cạnh | `0` |
| `trunk_emask` / `_rescue_inputs` | Giữ `TRUNK_KIND_MASK = 15` cho thân/GAT/topo; cấp `flat_links(full=True)` cho `l1_ep_blk`, `l1_aff`, `belief_refiner` | `links_trunk`, `links_full` | `0` |
| `l1_aff.kind_emb` | Mở rộng `Embedding(8, 8)` (`64`) → `Embedding(64, 8)` (`512`, khởi tạo nhỏ cho tổ hợp bit mới) | `E_full × 8` | **`+448`** *(tổng `l1_aff`: `11.533`)* |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,6 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke52`) | `6,40M` (`6.396.317`) | `36,4 %` | tự viết (`openstroke52`) |
| **Phần mới `OpenStroke53` (`l1_aff.kind_emb`)** | **`448`** | **`< 0,01 %`** | tự viết |
| **Tổng** | **`17,56M` (`17.563.677`)** | | `36,4 %` tự viết |
