# OpenStroke55-Poly: OpenStroke54-Poly + ngữ cảnh thứ tự vẽ trong thân model (attention theo `seqno` + gộp chuỗi vẽ cùng kiểu nét)

Sổ cái: F285 (bằng chứng cũ), **F293** (probe + thiết kế). Giả thuyết: **H190** (E170).
Code:
- `openstroke/models/openstroke55.py`: `DrawOrderContext`, `OpenStroke55`.
- `openstroke/models/openstroke51.py`: điểm móc `_after_trunk` giữa U-Net và các khối đồ thị (bản cũ: không làm gì).

Test: `tests/test_os55.py`. Model: `model=openstroke55-poly` *(bí danh cũ: `openstroke55`)*. User 2026-12-03: "1 item vẽ 1 object, chuỗi item liền nhau có liên quan,
model phải học được để khai thác tối đa data kiểu seqno liên nhau, màu và nét"; làm sau v54, train sau E169.

Ký hiệu như `docs/OPENSTROKE52_POLY.md`.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| Object GT nằm trọn trong một chuỗi vẽ liên tiếp cùng kiểu nét (màu + độ dày + tô + loại lệnh vẽ) | Val13 81 %, train GT 73 %; phủ trung bình 0,944 / 0,936 chiều dài object | F293 |
| Chuỗi đó thuần nhãn (≥ 95 % chiều dài cùng nhãn) | Val13 62 % chiều dài true; lẫn (< 90 %) 17 %, train GT lẫn 41 % | F293 |
| Thân model (v48–v54) thấy thứ tự vẽ thế nào | một số `seqno_rank` (thứ hạng trên trang); cửa sổ attention theo đường cong không gian; liên kết thứ tự vẽ ±2 chỉ vào khối cứu nét (v53/v54) | code |
| Lỗi E166 @0,70 có tín hiệu đúng từ chuỗi cùng kiểu | 20 % chiều dài FN nằm trong chuỗi mà ≥ 80 % phần còn lại được chọn; 18,5 % FP trong chuỗi mà ≤ 20 % được chọn | F293 |
| Trần F2 nét nếu sửa hết đúng các lỗi có tín hiệu đó | 0,9519 → 0,9609 (+0,009) | F293 |
| Luật trộn điểm với trung bình chuỗi (không học) | không tăng (tốt nhất 0,9535 so với 0,9543) | F293, như F285 |

Đọc bảng:
- Ý của user đúng về dữ liệu: object nằm trong chuỗi vẽ liền nhau cùng kiểu nét.
- Nhưng model đã nắm phần lớn qua không gian (nét vẽ liền nhau cũng nằm gần nhau). Phần thông tin mới chỉ có trần khoảng +0,009 F2 nét, thấp hơn nhiều mức 0,10 của quy tắc 0.12.
- Chuỗi lẫn ống với nền khá nhiều, nên không thể dùng làm phiếu bầu cứng; chỉ làm ngữ cảnh có cổng học được.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v55 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Thân không có cửa sổ theo thứ tự vẽ | Attention trong cửa sổ 128 nét liên tiếp theo `seqno_rank` (sắp lại token mức 0), RoPE 2-D theo vị trí, đầu ra khởi tạo 0 | Nét sót / thừa nằm giữa chuỗi đã đúng được kéo theo chuỗi | F2 nét và object thiếu cạnh không đổi |
| Chuỗi cùng kiểu nét là đơn vị vẽ của CAD | Gộp mean + max theo chuỗi liên tiếp cùng kiểu nét (trực quan, sau restyle) + kích thước, chiều dài chuỗi; trả về từng nét, khởi tạo 0, chỉ chuỗi ≥ 2 nét | (gộp với dòng trên) | (gộp) |

Augmentation hiện có lật và xoay vòng `seqno_rank` (công thức `robust`), nên model chỉ dùng được thứ tự tương đối, không học được "vẽ sau = ống".

## 3. Chi tiết

- Khối đặt sau U-Net, trước `RelationBlock` / GAT / khối cứu nét. Tính trên GPU từ dữ liệu đã có trong batch: không thêm dữ liệu, cache hay đồ thị.
- Tham số mới 29.504 (0,17 % của 17,56M). CPU 1 luồng, cửa sổ dày 65.536 nét: 0,32 s (E155 forward 14,3 s, khoảng +2 %). Tính lại khi backward như các khối v51.
- Bước 0 = checkpoint khởi tạo (test, sai số < 1e-5). Checkpoint v54 nạp thẳng; khối mới học với lr ×2 như các khối v51.
- Phát hiện khi viết test: ở v51–v54 khi train, loss chính trên logit cuối **không truyền gradient về thân**. Hàm che belief `_apply_belief_masking` mang `@torch.no_grad()`, nên belief đầu vào của refiner luôn bị tách. Thân chỉ học qua loss neo stage-1 (0,35) và các đầu cạnh / nhóm / liên kết. v55 giữ nguyên hành vi này để so được với E169; sửa là một thí nghiệm riêng (F293).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo `E155/fold0/best.pt`, 15 epoch, `e13_v7_clean`, preset `openstroke55`. Đối chứng: E169 (v54, cùng công thức trừ khối mới). Chọn
epoch / ngưỡng theo F288 (`tools/select_by_product.py`). Trần probe nhỏ, nên kỳ vọng thấp.

| | E169 (v54) | **Kỳ vọng E170 (v55)** |
|---|---|---|
| F2 nét Val13 (ngưỡng tốt nhất, TTA ×8) | chờ | ≥ E169 + 0,002 |
| Object thiếu cạnh @0,95 | chờ | ≤ E169 − 0,005 |
| POLY Val13 (chọn theo hậu kỳ) | chờ | ≥ E169 |
| Nét thừa OOD (PDF ghép + 0875) @ ngưỡng chọn | chờ | ≤ E169 × 1,2 |
| Thời gian / epoch | chờ | ≤ E169 × 1,10 |

**Đạt H190:** F2 nét ≥ E169 + 0,002 **và** object thiếu cạnh ≤ E169 − 0,005, POLY không thấp hơn E169, nét thừa OOD không tăng quá 20 %.

**Bác bỏ:**
- F2 nét < E169 − 0,002, HOẶC
- object thiếu cạnh > E169 + 0,005, HOẶC
- POLY < E169 − 0,005.

Ở giữa hai mức là vùng xám, coi như không có tác dụng: dừng hướng thứ tự vẽ trong thân, không làm thêm biến thể.

Không nới tiêu chí sau khi có số.

## 5. Lệnh

Chạy sau E169, trong cùng phiên Colab. Cài lại gói để có bản mới:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

```bash
!openstroke train \
  data=/content/hvac_v7/e13_v7_clean \
  model=openstroke55 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=15 \
  project=/content/drive/MyDrive/Train/OpenStroke55_HVAC \
  name=e170_os55_hvac_draworder
```

Cần thấy trong log:
- Dòng `start`: `trains openstroke55 ... (new: ..., draw_order)`.
- Dòng `augment`: có `neg_parking 0.35` (như v54).
- Đồ thị `g5c1` dùng lại cache của E168 / E169.

## 6. Kết quả thật

**E170 (`F:/Downloads/e170_os55_hvac_draworder`, 15 epoch, 1,41 h; best = epoch 8, last = epoch 15; H190).** Đối chứng E169 (v54). Chấm như app
(F297): POLY trên điểm TTA ×1 của `epochs/`, OOD ở mức object sau hậu kỳ (`tools/eval_ood_objects.py`, 7 trang).

| | E169 (v54) | **E170 (v55)** |
|---|---|---|
| F2 nét Val13 (TTA ×8, best) | 0,957 @0,85 | 0,953 @0,95 (GT5 0,941, VW8 0,963); last 0,9488 |
| Object model strokes / mx / 6cls | 0,863 / 0,892 / 0,880 | 0,861 / 0,890 / 0,880 |
| Object thiếu cạnh @0,95 | 0,104 | 0,106 |
| Recall cạnh ngắn @0,5 (last) | 0,690 | 0,722 |
| POLY TTA ×1: đỉnh / chọn | 0,9119 / 0,9089 (ep13 @0,60) | 0,9093 / 0,9081 (ep12 @0,50) |
| OOD object thừa 0875 (số / pt) | 19 / 774 | 14 / 637 |
| OOD object thừa PDF ghép (vạch ô đỗ xe) | 3 / 1.375 | **7 / 4.683** |
| OOD 9062, M-MH, MB TH4, VME | 0 | 0 |
| Recall object thay thế 0875 / PDF ghép | 0,650 / 0,427 | 0,650 / 0,431 |
| Thời gian | 1,37 h | 1,41 h (+3 %) |

- **H190 theo tiêu chí ghi trước: bác bỏ** (F2 nét 0,953 < E169 − 0,002). Object thiếu cạnh và POLY không chạm mức bác bỏ, nhưng cũng không tốt hơn.
- Thứ tự vẽ trong thân không cho tác dụng đo được, đúng như trần probe nhỏ (F293). Cạnh ngắn được bắt nhiều hơn một chút (+0,032) nhưng object đủ
  cạnh không tăng, và vạch ô đỗ xe thành object thừa nhiều hơn. Dừng hướng thứ tự vẽ trong thân theo luật vùng xám / bác bỏ đã ghi; giữ v54 làm gốc (v56).
- **Đối chiếu hậu kỳ mới nhất (ngưỡng công bằng, đủ Train-188 + Val-13):** `E170 ep15 @0,90` đạt Val13 LIVE **`POLY50 91,19%`** (`GT5 93,80%` / `VW8 89,25%`, `POLY75 89,96%`, `454 FP`, F2 nét raw `0,944` @0,50); mốc trần hậu kỳ toàn tập `ALL-201` Oracle GT (`80.792` object): `POLY50 96,01%` (`Train-188: 96,11%`, `Val-13 Oracle: 93,83%`).

## 7. Phụ lục: kiến trúc theo lớp

`OpenStroke55` kế thừa nguyên `OpenStroke54` ([OPENSTROKE54_POLY.md](OPENSTROKE54_POLY.md)) và chèn đúng một khối `DrawOrderContext` (`+29.504` tham số = `+0,17%`) tại điểm móc `_after_trunk` giữa bộ giải mã PTv3 U-Net và chuỗi khối đồ thị.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke54`). Cam: mới ở v55. Nét đứt: chỉ số thứ tự vẽ / kiểu nét trực quan.

```mermaid
flowchart TB
  IN[/"Nét vector N × (47D + 16 điểm + seqno_rank) + g3 / g5c1"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
  IMG["CADStemV2 + FPN + true-ep (ImageBranchV51)"]
  UNET["ShapeEncoder + PathConv1D + 18D topo_mlp<br/>+ PTv3 U-Net 5 tầng · 5,66M"]

  subgraph DO["DrawOrderContext (_after_trunk, mới · +29,5K, zero-init)"]
    direction TB
    ATT["Draw-Order PatchAttention (patch=128)<br/>sắp theo seqno_rank + RoPE 2D · 16,8K"]
    RUN["Style-Run Pooling (chuỗi ≥ 2 nét cùng live style)<br/>[mean, max, log1p(cnt), log1p(L_run), L/L_run] → 64 · 12,7K"]
    ATT --> RUN
  end

  G54["GATV51×4 + StyleGlobal + CompBridge + topo_diff<br/>+ Layer1EndpointBlock + Stage-1 z0"]
  AFF["Layer1AffinityNet (64 loại + aff_bg_pairs)"]
  REF["Layer1BeliefRefinerV52 (K=6, g5c1)"]
  OUT[/"z_final + EdgeHeadV48 + GroupClsHead"/]

  IN --> RN & IMG & UNET & AFF
  RN --> IMG --> UNET --> ATT
  IN -. "seqno_rank, live_visual_style_ids" .-> DO
  RUN --> G54 --> REF --> OUT
  AFF -. "a_ij" .-> REF

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class IMG,UNET,G54,AFF,REF own
  class ATT,RUN newv
  class IN,OUT io
```

### Phần mới: `DrawOrderContext`, +29.504 tham số

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `draw_order_perm` & `style_runs` | Sắp token tầng 0 theo `seqno_rank`, phân đoạn chuỗi liên tiếp cùng `live_visual_style_ids` trên GPU | `(B, N)` chỉ số | `0` |
| `draw_ctx.norm_a` + `attn` | `LayerNorm 64` (`128`) + `PatchAttention(dim=64, heads=4, patch=128)` với RoPE 2D (`qkv 64→192`, `proj 64→64` zero-init) | `(B, N, 64)` | `16.768` |
| `draw_ctx.norm_r` + `run_in` + `run_out` | `LayerNorm 64` (`128`) + gộp `[mean 64, max 64, log1p(c), log1p(L_r), L/L_r]` → `Linear 131→64` (`8.448`) → `GELU` → `Linear 64→64` zero-init (`4.160`, chỉ chuỗi `≥ 2` nét) | `(B, N, 64)` | `12.736` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,5 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa (`OpenStroke54`) | `6,40M` (`6.396.765`) | `36,4 %` | tự viết (`openstroke54`) |
| **Phần mới `OpenStroke55` (`DrawOrderContext`)** | **`0,030M` (`29.504`)** | **`0,2 %`** | tự viết |
| **Tổng** | **`17,59M` (`17.593.181`)** | | `36,5 %` tự viết |
