# OpenStroke56-Poly: OpenStroke54-Poly + loss đủ cạnh object (soft-min logit các nét của mỗi object GT)

Sổ cái: F293 (gradient refiner), F295, **F296** (bằng chứng + thiết kế). Giả thuyết: **H191** (E171).
Code:
- `openstroke/models/openstroke56.py`: `object_completeness_loss`, `OpenStroke56`.
- `openstroke/engine/trainer.py`: cộng loss khi model có `obj_complete`.

Test: `tests/test_os56.py`. Model: `model=openstroke56-poly` *(bí danh cũ: `openstroke56`)*. User 2026-12-03: cần version kế tiếp để train ngay sau E170; lỗi user thấy nhiều nhất là
object 4 cạnh chỉ bắt 1–3 cạnh.

Ký hiệu như `docs/OPENSTROKE52_POLY.md`.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| Object thiếu cạnh @0,95 | E166 0,105, E167 0,098, E168 0,104, E169 0,104 / 0,108 | F287, F290, F295, F296 |
| Cách đã thử để cứu cạnh sót | v51 GAT hai đầu nét, v52 kênh khe đầu nét, v53 liên kết chạm + thứ tự vẽ, v54 chặn lan nền: không đổi | F287–F296 |
| Cạnh bị sót | 82–83 % ngắn, 84 % chạm thân / đầu cạnh đã chọn, 33–36 % điểm < 0,03 | F295, F296 |
| Recall theo số nét, E169 last @0,5 | cạnh ngắn (< 0,35 × cạnh dài nhất của object) **0,690**, cạnh dài 0,957 | F296 |
| Cạnh ngắn trong loss | 34,3 % số nét ống trong object nhiều cạnh, 24,5 % trọng số BCE √(L+1), 12,5 % chiều dài | F296 |
| Đường gradient của loss chính | refiner đọc belief bị tách khi train: thân chỉ học qua loss neo stage-1 (0,35) và các đầu phụ | F293 |

Đọc bảng:
- Liên kết tới cạnh sót đã có từ v53, nhưng model vẫn chấm phần lớn cạnh ngắn rất thấp.
- Các loss hiện tại tính theo nét và theo chiều dài; không loss nào phạt riêng việc một object thiếu một cạnh.
- F2 nét theo chiều dài gần như không đổi khi sót cạnh ngắn, nên các bản trước không thấy lỗi này trong số.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v56 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Không loss nào nhìn theo object | `obj_complete`: mỗi object GT có ≥ 2 nét trong cửa sổ, `zmin = −0,5 · logsumexp(−z / 0,5)` trên logit các nét, loss `softplus(−zmin)`, mỗi object cùng trọng số, hệ số 0,25 | Cạnh yếu nhất của mỗi object được đẩy lên, nên object đủ cạnh hơn | Recall cạnh ngắn và object thiếu cạnh không đổi |
| Loss trên logit cuối không vào thân (F293) | Áp loss vào cả logit stage-1 (đường vào thân) và logit cuối (refiner) | (gộp) | (gộp) |

Rủi ro: nét ngắn ở nền kề ống (gạch ngang, ký hiệu) có thể bị kéo lên theo, làm giảm P. Loss chỉ đụng nét có nhãn ống của object GT, nét nền không nhận gradient
trực tiếp từ loss này.

## 3. Chi tiết

- Không thêm tham số; mạng giống v54. Checkpoint v54 nạp thẳng; từ E155 bước 0 = E155 (test).
- `oinst` đã có trong mọi trang `e13_v7_clean` (GT và Viewer). Phần trộn trang giữ id object riêng (cộng offset), các nét được thêm vào có `oinst = −1`.
  Object bị cửa sổ cắt chỉ tính các nét nằm trong cửa sổ.
- Log có thêm cột `oc_loss`.
- Chi phí: vài phép scatter trên nét ống mỗi bước, không đáng kể.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean`, preset `openstroke56`. Đối chứng: **E169** (v54, cùng mạng và công thức trừ loss mới).
Chọn epoch / ngưỡng theo F288. Recall cạnh ngắn đo bằng `research/probes/short_member_probe.py` trên điểm TTA ×8 ở 0,5.

| | E169 (v54) | **Kỳ vọng E171 (v56)** |
|---|---|---|
| Recall cạnh ngắn @0,5 | 0,690 | ≥ 0,75 |
| Object thiếu cạnh @0,95 | 0,104 | ≤ 0,094 |
| POLY Val13 (chọn theo hậu kỳ) | 0,9097 | ≥ 0,9067 |
| F2 nét Val13 | 0,957 | ≥ 0,954 |
| Nét thừa OOD (PDF ghép + 0875) @ ngưỡng chọn | 6.893 pt | ≤ 1,3 × E169 (dao động giữa checkpoint lớn, F296) |

**Đạt H191:** recall cạnh ngắn ≥ 0,75 **và** object thiếu cạnh ≤ 0,094; POLY ≥ E169 − 0,003; F2 nét ≥ 0,954; nét thừa OOD ≤ 1,3 × E169.

**Bác bỏ:**
- recall cạnh ngắn < 0,72, HOẶC
- object thiếu cạnh > 0,104, HOẶC
- POLY < E169 − 0,005.

Không nới tiêu chí sau khi có số.

## 5. Lệnh

Chạy sau E170, trong cùng phiên Colab. Cài lại gói để có bản mới:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke56 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke56_HVAC \
  name=e171_os56_hvac_objcomplete
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke56 ... (new: ..., obj_complete)`.
- Dòng tiêu đề loss có cột `oc_loss`.

## 6. Kết quả thật

**`E171` (`e171_os56_hvac_objcomplete`, dừng sớm ở epoch 5, F301):**

| Thước đo (Val13 ep 1–5) | `E169` (v54) | **`E171` (v56, dừng sớm ep 5)** | Kết luận |
|---|---:|---:|---|
| `s1_loss` | `0,145` | `0,187` (`+29%`) | Cộng chồng loss kéo dương quá mạnh |
| Precision Val13 | `~0,91+` | `0,787` | Tụt mạnh Precision |
| F2 nét Val13 (ep 5) | `0,954` | `0,933` (`-0,021`) | Dưới ngưỡng kỳ vọng (`≥ 0,954`) |
| Fitness (ep 5) | `0,9055` | `0,8840` | Dừng sớm |

- **Nguyên nhân (F301):** `v56` cộng chồng đồng thời `0,50 × closure` + `0,25 × oc(z_final)` + `0,25 × oc(z0)` ở `τ = 0,5` (tỉ lệ loss ép dương lên tới `71%` so với `main_loss`), trong khi gradient của `z_final` vẫn bị tách khỏi thân ở `Layer1BeliefRefiner` (F293).
- **Quyết định:** dừng sớm `E171` (không đủ điều kiện chạy hết 15 epoch hay đo OOD), rút bài học hiệu chỉnh trọng số an toàn (`closure = 0,0`, `oc_final = 0,10 + oc_s1 = 0,05` tại `τ = 1,0`) kèm nối lại gradient thân sang `OpenStroke57` ([OPENSTROKE57_POLY.md](OPENSTROKE57_POLY.md)).
- *(Mốc trần hậu kỳ toàn tập `ALL-201` Oracle GT `80.792` object: `POLY50 96,01%` [`Train-188: 96,11%`, `Val-13 Oracle: 93,83%`].)*

## 7. Phụ lục: kiến trúc theo lớp

`OpenStroke56` giữ nguyên `100%` mạng và `17.563.677` tham số của `OpenStroke54` ([OPENSTROKE54_POLY.md](OPENSTROKE54_POLY.md) mục 7); thay đổi duy nhất là hàm loss `object_completeness_loss` tính theo từng `oinst` GT trên cả `z0` lẫn `z_final`.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke54`). Cam: mới ở v56 (loss đủ cạnh theo object). Nét đứt: tín hiệu giám sát khi train.

```mermaid
flowchart TB
  IN[/"Nét vector + đồ thị g3 / g5c1 + oinst (train)"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
  TRUNK["Thân OpenStroke54 · 6,35M<br/>ImageBranchV51 + PTv3 U-Net + GATV51×4 + topo_diff + l1_ep_blk"]
  Z0["Stage-1 head → z0"]
  AFF["Layer1AffinityNet (11,5K, 64 loại + aff_bg_pairs)"]
  REF["Layer1BeliefRefinerV52 (K=6, detach b_in khi train)"]
  OC["object_completeness_loss (mới, 0 tham số)<br/>zmin = −τ·logsumexp(−z/τ) trên mỗi oinst ≥ 2 nét<br/>0,25·softplus(−zmin) lên cả z0 và z_final"]
  OUT[/"z_final + EdgeHeadV48 + GroupClsHead"/]

  IN --> RN & TRUNK & AFF
  RN --> TRUNK --> Z0 --> REF --> OUT
  AFF -. "a_ij" .-> REF
  Z0 -. "0,25 × oc_loss(z0)" .-> OC
  REF -. "0,25 × oc_loss(z_final)" .-> OC
  IN -. "oinst GT" .-> OC

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class TRUNK,Z0,AFF,REF own
  class OC newv
  class IN,OUT io
```

### Phần mới: loss đủ cạnh theo object (`object_completeness_loss`), 0 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `object_completeness_loss` | Với mỗi `oinst` GT có `≥ 2` nét trong cửa sổ: `zmin = −τ · logsumexp(−z / τ)` (`τ = 0,5`), tính `mean(softplus(−zmin))` trọng số đều theo object, cộng `0,25` vào cả `z0` và `z_final` | scalar `oc_loss` | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,6 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke54`) | `6,40M` (`6.396.765`) | `36,4 %` | tự viết (`openstroke54`) |
| **Phần mới `OpenStroke56` (`object_completeness_loss`)** | **`0`** | **`0,0 %`** | tự viết |
| **Tổng** | **`17,56M` (`17.563.677`)** | | `36,4 %` tự viết |
