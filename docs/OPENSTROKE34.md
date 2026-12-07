# OpenStroke34: tầng 2 trên mảnh nét (cắt tại góc / chỗ chạm) + lan độ tin cậy qua mảnh chạm và mảnh đối diện

Sổ cái: F186–F187 (bằng chứng, trần), F189 (sửa giao thức val), F192–F194 (kết quả E127, E127b), F196 (gom có dấu). Giả thuyết: H141.
Code: `openstroke/pieces.py` (`shape_pieces`, `piece_objects`, `facing_edges`), `openstroke/models/openstroke2.py` (`PieceHead`,
`piece_loss`), `openstroke/data.py` (`attach_pieces`, `window_pieces`, `piece_batch`), `tools/make_e12.py`,
`research/probes/piece_object_probe.py`. Test: `tests/test_os34.py`. Model: `model=openstroke34`.

Ký hiệu như [OPENSTROKE30](OPENSTROKE30.md). **Mảnh** = đoạn của một nét cắt tại chỗ đứt, góc ≥ 30°, chỗ chuyển thẳng ↔ cung, và chỗ đầu mút
nét khác chạm vào. "Object theo mảnh" = mảnh ống nối theo cạnh cùng object, cùng lớp dự đoán.

## 1. Bằng chứng

| Đo (24 trang GT / val `e12`) | Số | Nguồn |
|---|---|---|
| Item PDF (đơn vị token của v28–v31) vẽ ≥ 2 object GT | 19 % số nét đúng, **64 %** chiều dài đúng (polyline chạy liền Duct → cung Elbow → Duct) | F186 |
| Sau khi cắt thành mảnh | chiều dài vẽ ≥ 2 object còn 0,1 % (item 61,9 %), 2,8 mảnh mỗi item | F187 |
| Trần, mảnh val dựng từ nét E122 chọn (không từ nhãn): cùng lớp đúng, cạnh chạm + đối diện (GT5 / VW8) | 0,842 / 0,741 | F189 |
| Trần, cạnh đúng (cùng object GT), chạm + đối diện | 0,974 / 0,943 | F189 |
| Trần, cạnh đúng chỉ chạm | 0,917 / 0,891: thiếu cạnh đối diện thì ống có đầu thuộc phụ kiện bị tách đôi | F187 |
| Lỗi tự tin của model nét | 29–81 % chiều dài bắt thừa có p ≥ 0,95 | F186 |

Bản đầu của thẻ cắt mảnh val theo nét đúng của GT (dùng nhãn val để sinh đầu vào); đã sửa trước khi train (F189).

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v34 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Item vẽ nhiều object nên lớp / object theo item sai | **`PieceHead`** trên mảnh của nét ứng viên: đặc trưng mảnh 22 chiều (8 điểm, log độ dài, độ cong, hướng góc kép, lệch tâm so với nét cha) + đặc trưng và xác suất của nét cha (tầng 1) | F2 object theo mảnh GT5 0,88–0,93 | GT5 < 0,85 |
| Ống cần nối hai vách không chạm nhau | đồ thị mảnh: cạnh chạm (đầu mút ≤ 0,5 pt, kể cả chữ T, 4 gần nhất mỗi đầu) + cạnh đối diện (song song ≤ 10°, cách 1–100 pt, chồng hình chiếu ≥ 30 %, 2 gần nhất) | — | — |
| Nét chắc chắn nên kéo nét chạm nó (ý của user) | 3 vòng truyền tin có cổng theo độ tin cậy mảnh gửi; mỗi vòng đọc độ tin cậy vừa cập nhật | — | — |
| Đầu ra cấp object | logit ống / mảnh, logit 10 lớp, logit cùng object / cạnh; loss BCE ống + 0,5 CE lớp (chỉ trang GT) + 0,5 cạnh cân bằng | — | — |
| Không hỏng tầng 1 | tầng 1 (v31) giữ nguyên, fine-tune từ E122 | F2 nét ±0,01 của E122 | F2 nét < 0,830 |

Tham khảo: GAT-CADNet (cạnh cùng instance trên đồ thị primitive), CADTransformer / SymPoint-V2 (primitive cấp lệnh vẽ).

## 3. Chi tiết

- Hạt giống mảnh: nét đúng ở trang train; nét tầng 1 chọn (E122, p ≥ 0,75) ở trang val. Ứng viên = hạt giống + nét chạm đầu mút + mẫu âm cùng
  kiểu. Hai nét cắt chéo (X) không cắt nhau, không nối.
- Đầu mảnh `PieceHead` 64 chiều, 3 vòng (`74,5K` tham số, tổng mạng `17,28M`); batch 4. Dataset `e12`: 3,25 triệu mảnh ứng viên, 528 nghìn mảnh ống.
- Chưa có suy luận hai lượt trong `Predictor` (tầng 1 → dựng mảnh → tầng 2).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Từ `best.pt` E122, `e12`, batch 4, 10 epoch, ngưỡng ống / cạnh 0,5.

| | Mốc | **Kỳ vọng E127** |
|---|---|---|
| F2 object theo mảnh GT5 | gom theo lớp đúng 0,842; trần cạnh đúng 0,974 | 0,88–0,93 |
| F2 object theo mảnh VW8 | 0,741 / 0,943 | 0,75–0,85 |
| F2 nét tầng 1 | E122 0,850 | ≥ 0,840 |

Đạt: GT5 ≥ 0,90 và F2 nét ≥ 0,840. Bác bỏ: GT5 < 0,85 hoặc F2 nét < 0,830.

## 5. Lệnh

```bash
openstroke train data=/content/e12 model=<best.pt của E122> piece_head=true batch=4 epochs=10 name=e127b_pieces_e122
```

Log cần thấy: dòng `start` in `trains openstroke34 (new: piece_head)`, cột `piece_loss`, dòng `OBJECTS pieces GT: ...` mỗi epoch.

## 6. Kết quả thật

**E127 (F193):** khởi tạo nhầm từ E125, `best.pt` chọn theo F2 nét nên giữ epoch 1 (đã sửa: chọn theo F2 nét × F2 object mảnh).
Object theo mảnh GT5 0,374 (epoch 1) / 0,545 (epoch 10).

**E127b (F194):** khởi tạo đúng từ E122, 0,51 h, `best.pt` = epoch 10, TTA ×8.

| | Kỳ vọng | E127b |
|---|---|---|
| F2 nét tầng 1 | ≥ 0,840 | 0,848, đạt |
| F2 object theo mảnh GT5 / VW8 | ≥ 0,90 | 0,563 (P 0,32, R 0,70) / 0,500 |
| F2 object gom theo nét (đối chứng, cùng run) | — | 0,773 / 0,694 (E122 0,810 / 0,693) |

- H141 **bị bác bỏ** hai lần (GT5 0,545 và 0,563 < 0,85). Mảnh ra 3.025 object so với 1.368 object GT.
- Chẩn đoán (thay một đầu ra bằng nhãn, chỉ để đọc): nhãn lớp → GT5 0,709; nhãn mảnh ống → 0,643 / 0,637; nhãn mảnh ống + cạnh → 0,749 / 0,875.
  Cả ba phần (lớp, mảnh ống, cạnh) đều yếu; chỉnh ngưỡng chỉ thêm ≤ 0,03.
- Với mảnh ống và cạnh đúng, VW8 0,875 vượt gom theo nét 0,694: biểu diễn mảnh đúng hướng, đầu mảnh hiện tại chưa đủ.
- F196: trên E122, dùng cạnh âm khi gom nét tăng F2 object GT5 (không chấm lớp) 0,810 → 0,833 ([HVAC_SIGNED_GROUPING](HVAC_SIGNED_GROUPING.md)).

## 7. Phụ lục: kiến trúc theo lớp

Tầng 1 kế thừa toàn bộ [OPENSTROKE31](OPENSTROKE31.md) (`17,20M`: PTv3 U-Net + ResNet18-FPN `≤ 1536 px` + `2 × GraphAttention` + `EdgeHead`).
Tầng 2 (`PieceHead`, `74,5K`) chạy trên tập mảnh ứng viên cắt từ nét cha (`openstroke/pieces.py`) cùng đồ thị mảnh (cạnh chạm + cạnh đối diện).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (tầng 1 kế thừa từ v28–v31). Cam: mới ở v34 (tầng 2 trên mảnh nét). Nét đứt: chỉ số đồ thị / đầu vào detach độ tin cậy tầng 1.

```mermaid
flowchart TB
  IN[/"Nét của cửa sổ<br/>N × (47 đặc trưng + 16 điểm)"/]

  EMB["ShapeEncoder<br/>N × 64 · 37,3K"]
  G3["đồ thị nối nét g3<br/>8 loại cạnh + 4D"]

  subgraph IMG["Nhánh ảnh ImageBranch · 11,47M"]
    direction TB
    R["vẽ lại ≤ 1536 px<br/>mực"]
    RN["ResNet18<br/>/4 /8 /16 /32"]
    FPN["FPN tới /4 · 128ch"]
    SMP["lấy mẫu tại<br/>16 điểm / nét"]
    R --> RN --> FPN --> SMP
  end

  UNET["PTv3 U-Net 5 tầng<br/>64→96→128→192→256→64 · 5,61M"]
  GAT["2 × GraphAttention<br/>cạnh 4D · 68,7K"]

  subgraph H_S1["Đầu ra tầng 1 (cấp nét)"]
    direction TB
    H1["đầu nét nhị phân<br/>64→64→1 · 4,4K"]
    H2["EdgeHead<br/>cùng đối tượng · 13,6K"]
  end

  subgraph PIECE["Tầng 2: PieceHead · 74,5K (mới)"]
    direction TB
    CUT["cắt mảnh + đồ thị mảnh<br/>cạnh chạm + cạnh đối diện"]
    PIN["nhúng mảnh 22D + nét cha 64D<br/>+ độ tin cậy tầng 1 (1D)"]
    PMSG["3 vòng truyền tin có cổng<br/>đọc độ tin cậy tự cập nhật"]
    POUT["đầu mảnh: ống (1) + 11 lớp<br/>+ cạnh mảnh cùng object (1)"]
    CUT --> PIN --> PMSG --> POUT
  end

  OUT[/"xác suất nét + cạnh nét<br/>+ mảnh: ống / 11 lớp / cạnh mảnh"/]

  IN --> EMB --> UNET
  IN --> R
  IN --> G3
  IN --> CUT
  SMP --> UNET
  UNET --> GAT
  G3 -.-> GAT & H2
  GAT --> H1 & H2
  GAT -. "đặc trưng nét cha 64D" .-> PIN
  H1 -. "sigmoid(logit) detach" .-> PIN
  H1 & H2 & POUT --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G3,R,FPN,SMP,UNET,GAT,H1,H2 own
  class CUT,PIN,PMSG,POUT newv
  class IN,OUT io
```

### Phần mới: `PieceHead` (tầng 2 trên mảnh nét), 74,5K

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `inp` | `Linear(22 → 64) → GELU → Linear(64 → 64)` trên 22 đặc trưng hình học mảnh | P × 64 | 5.632 |
| `from_shape` + `conf_in` | `Linear(64 → 64)` từ đặc trưng nét cha + `Linear(1 → 64)` từ độ tin cậy tầng 1 (`sigmoid(logit.detach())`) | P × 64 | 4.288 |
| `geo` | `Linear(4 → 64)` trên 4 đặc trưng cạnh mảnh (`cos 2Δθ`, `\|sin 2Δθ\|`, `log(1 + 100·d)/5`, cờ `facing`) | 2E_p × 64 | 320 |
| `msg` + `gate` + `norm` (×3 vòng) | mỗi vòng: đầu vào `[z_i, z_j, g_e, c_j]` (`193` chiều) → `msg` (`193→64→64`) × `sigmoid(gate(193→1))`, trung bình theo bậc → `LayerNorm(64)`, cập nhật `c = sigmoid(fg(z))` cho vòng kế tiếp | P × 64 | 50.694 (`49.728 + 582 + 384`) |
| `fg` + `cls` | `Linear(64 → 1)` (logit mảnh ống) + `Linear(64 → 11)` (`11` lớp `HVAC_CLASSES`) | P × 1, P × 11 | 780 (`65 + 715`) |
| `link` | `LayerNorm(192) → Linear(192 → 64) → GELU → Linear(64 → 1)` trên `[z_i + z_j, \|z_i − z_j\|, g_e]` | E_p logit | 12.801 |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M | 64,6 % | mượn (ImageNet, BSD) |
| FPN + chiếu lấy mẫu 16 điểm (`ImageBranch`) | 0,30M | 1,8 % | tự viết (v28) |
| Thân PTv3 U-Net + `ShapeEncoder` + đầu nét nhị phân | 5,65M | 32,7 % | tự viết (v28) |
| `2 × GraphAttention` + `EdgeHead` (tầng 1) | 82,3K | 0,5 % | tự viết (v30–v31) |
| **`PieceHead` (mới, tầng 2)** | **74,5K** | **0,4 %** | tự viết (v34) |
| **Tổng** (`pretrain=False`) | **17,28M** (`17.275.133`) | | 35,4 % tự viết |

Ghi chú: khi nạp từ checkpoint có nhánh tiền huấn luyện (`pretrain=True`), cộng thêm `mask_token` + `recon` (`7,4K`, tổng `17,28M`). Loss tầng 2 (`piece_loss`): BCE mảnh ống trọng số `(L+1)^0,5` + `0,5` CE lớp (chỉ trang GT) + `0,5` loss cạnh mảnh cân bằng theo nhóm cặp.
