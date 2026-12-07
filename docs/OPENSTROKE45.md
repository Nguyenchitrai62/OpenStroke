# OpenStroke45: topo trên thành phần liên thông cùng độ dày / màu + độ dày tương đối + mẫu âm v4

Sổ cái: F243 (lỗi của v44), F244 (kết quả E150), F245 (`last.pt` và cách chọn `best.pt` mới). Giả thuyết: H172 (E150), H173 (E150c, chưa chạy).
Code: `openstroke/models/openstroke2.py` (`_graph_topo_v2_features`, `_filter_sw_edges`), `openstroke/data.py` (`neg_boxes` v4,
`restyle_mode=robust` 75 / 20 / 5). Test: `tests/test_os45.py`. Model: `model=openstroke45`.

Ký hiệu như [OPENSTROKE46](OPENSTROKE46.md): GT5 / VW8 = 5 trang nhãn tay / 8 trang nhãn web của val 13 trang; DIR / RNL / POLY = F2 object
6 lớp sau ba cách hậu kỳ; OOD = `VNG-2 [12]`, `0875-MVAC-CT2-300`, `UAT_clean`; raw = chiều dài nét chọn sai trên vùng nhiễu.

## 1. Bằng chứng

| Đo (v44, E149) | Số | Nguồn |
|---|---|---|
| F2 nét val, TTA ×8 / F2 object thuần model (cụm, 6 lớp) | 0,945 / 0,835, 0,775 | F243 |
| Thành phần liên thông của topo v44 tính trên **mọi** cạnh g3, không xét độ dày | trên `VNG-2`, 120 / 126 cụm bàn 0,24 pt chạm ống 0,48 pt nhận `cc_span = 1.243 pt` như ống trục; raw nội thất 6.282 → 9.499 pt | F243 |
| Cùng lỗi trên `0875`: miệng gió chạm thành ống | EAG 1.486 → 1.963 pt, FAG 367 → 835 pt; miệng gió đứng rời (SAG) không đổi 89 pt | F243 |
| `topo_mlp` lấn `CADStem` | chuẩn trọng số 2,39 so với 0,76 | F243 |
| VW8 Chân rẽ tụt 0,039; 29 / 29 ca mất nằm ở 2 trang `VIAS TOWER` | họ 4 `neg_boxes` v3 bơm hộp kín sát hông ống, trùng hình học cổ Chân rẽ ở dự án này | F243 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v45 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Nét mảnh chạm ống dày thừa hưởng kích thước tuyến ống | **`graph_topo_v2`**: chỉ giữ cạnh g3 có `|Δlog w| ≤ 0,25` và `max|Δrgb| ≤ 0,15` trước khi tìm thành phần liên thông; 5 đặc trưng thành phần (span, tổng chiều dài, số nút, bậc, hộp nhỏ) + 2 đặc trưng độ dày tương đối (`rel_width_p90`, `is_thinner_half`); nét 0,00 pt luôn trung tính → MLP 7→32→64, khởi tạo 0 | `VNG-2` raw ≤ 3.500 pt, `0875` `*G` raw ≤ 1.700 pt | `VNG-2` raw > 6.282 pt (mức E145) |
| Hộp kín sát hông ống trong mẫu âm làm mất Chân rẽ | `neg_boxes` v4: bỏ hộp kín ở họ 4 (giữ thanh nan mở + mũi tên + tam giác tô), họ 2 thêm dãy bàn 2×2 … 2×5, 60 % vẽ mảnh 0,4–0,6× | VW8 RNL ≥ 0,785 | VW8 RNL < 0,770 |
| Độ dày phải giữ thứ bậc khi augment | `restyle_robust` 75 % nhân tỉ lệ chung / 20 % bất biến nét 0,00 pt / 5 % độ dày phẳng | giữ R ống nét 0,00 pt (`FAD`) | `FAD` R < 55 % |
| Không mất phần v44 làm tốt | giữ thân, `CADStem` 2048 px, `rel_attn=4`, dữ liệu `e13_v4` | GT5 RNL ≥ 0,875, POLY ≥ 0,902 | GT5 RNL < 0,865 |

## 3. Chi tiết

- Như v44 (PTv3 U-Net + ResNet18-FPN + `CADStem` 2 kênh + 4 `GraphAttention` + đầu cạnh + đầu cụm), thay topo 5 chiều bằng 7 chiều.
- Tham số: `17,32M` (`17,33M` nếu giữ `recon` `7,4K`; `topo_mlp` 7D chiếm `2,4K`, tăng `+64` tham số so với `topo_mlp` 5D của v44). Nạp E145 (v41) với `new_heads=True`: bước 0 khớp logit nét, đặc trưng ẩn, logit cạnh sai số ≤ 1e-5.
  Checkpoint v44 (topo 5 chiều) vẫn nạp được.
- Chi phí: tính thành phần liên thông < 3 ms / batch trên CPU worker; VRAM như v44.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Fine-tune từ `best.pt` E145, 15 epoch, `e13_v4`, val 13 trang, TTA ×8, hậu kỳ v6c.

| | E145 | E149 | **Kỳ vọng E150** |
|---|---|---|---|
| F2 nét `all` (GT5 / VW8) | 0,943 | 0,945 (0,943 / 0,946) | ≥ 0,946 (≥ 0,943 / ≥ 0,947) |
| F2 object thuần model: cụm / 6 lớp | 0,824 / 0,761 | 0,835 / 0,775 | ≥ 0,835 / ≥ 0,778 |
| GT5 RNL / POLY | 0,8638 / 0,8989 | 0,8750 / 0,9012 | ≥ 0,875 / ≥ 0,902 |
| VW8 RNL | 0,7838 | 0,7649 | ≥ 0,785 |
| `VNG-2` raw | 6.282 pt | 9.053 pt | ≤ 3.500 pt |
| `0875` `*G` raw / R `*D` | 2.190 pt / 62,6 % | 3.066 pt / 62,1 % | ≤ 1.700 pt / ≥ 62 % |

Đạt: GT5 RNL ≥ 0,872, VW8 RNL ≥ 0,780, `doc000200` P ≥ 0,82, `VNG-2` raw < 4.500 pt, `0875` `*G` raw < 2.190 pt với R `*D` ≥ 61 %.
Bác bỏ: cột "Chứng minh sai" mục 2.

## 5. Lệnh

```bash
openstroke train data=/content/e13_v4 model=<best.pt của E145> img_cad=true img_max_px=2048 graph_topo_v2=true rel_attn=4 \
    neg_boxes=0.45 lr0=0.0005 warmup_epochs=1.0 epochs=15 name=e150_os45_swtopo_negv4
```

## 6. Kết quả thật

**E150 (F244):** A100, 15 epoch, 0,81 h, 48,2 GB. `best.pt` = epoch 5. Hậu kỳ v6c.

| | Kỳ vọng | E150 (ngưỡng 0,70) |
|---|---|---|
| F2 nét `all` (GT5 / VW8) | ≥ 0,946 | 0,947 (0,946 / 0,948); ở 0,65: 0,948, đạt |
| F2 object thuần model: cụm / 6 lớp | ≥ 0,835 / ≥ 0,778 | 0,829 / 0,772 (ngưỡng 0,65), không đạt |
| GT5 RNL / POLY | ≥ 0,875 / ≥ 0,902 | 0,8736 / 0,8995, không đạt |
| VW8 RNL | ≥ 0,785 | 0,7737, không đạt (E149 0,7649) |
| `VNG-2` raw | ≤ 3.500 pt | 7.019 pt, **chạm tiêu chí bác bỏ** (> 6.282) |
| `0875` `*G` raw / R `*D` | ≤ 1.700 pt / ≥ 62 % | 4.602 pt / 64,4 %, không đạt |
| `UAT_clean` Tee | 11 / 11 | 10 / 11 |

- H172 **bị bác bỏ** (`VNG-2` raw 7.019 pt > 6.282 pt).
- Cơ chế đúng khi hai nhóm nét khác độ dày: cụm bàn 2×4 dưới ống 0,48 pt bị xoá, FAG (0,60 pt) trên `0875` giảm 42 %. Họ 4 mới cứu 17 / 27
  Chân rẽ VW8 bị v44 làm mất. Không tách được nhiễu **cùng** độ dày và màu với ống: EAG trên `0875` (0,84 pt như ống EAD) tăng 1.963 → 3.730 pt.
- `best.pt` bị chọn quá sớm (epoch 5): nhánh mới chưa hội tụ.

**`last.pt` của E150 (epoch 15, EMA, F245):** `VNG-2` raw 5.575 pt (thấp hơn E145 11 %), `0875` R `*D` 62,6 %, hậu kỳ v7 `UAT_clean` 11 / 11.
Từ đây trainer chọn `best.pt` theo `0,35·F1 nét + 0,25·F2 nét + 0,25·F2 object (cụm) + 0,15·F2 object 6 lớp` và không chọn trước epoch
warmup + 2; với quy tắc này E150 sẽ chọn epoch 8. Bốn nút thắt còn lại (phân vị độ dày theo số shape, thanh nan `0875`, attention không
biết độ dày, khung tên `doc000200`) là đầu vào của [OPENSTROKE46](OPENSTROKE46.md).

## 7. Phụ lục: kiến trúc theo lớp

Giữ nguyên toàn bộ thân PTv3 U-Net (`5,64M`), nhánh ảnh `ResNet18-FPN + CADStem` 2 kênh (`11,50M`, tối đa `2048 px`), `4 × GraphAttention` (`137,4K`), `EdgeHead` (`13,6K`) và `GroupClsHead` (`20,0K`) của [OPENSTROKE44](OPENSTROKE44.md).
Thay nhánh topo 5 chiều thành topo 7 chiều trên đồ thị cạnh cùng độ dày / màu `_filter_sw_edges` (`graph_topo_v2`, `2,4K`).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (kế thừa từ v28–v44). Cam: mới ở v45 (lọc cạnh cùng kiểu + `topo_mlp` 7D). Nét đứt: chỉ số cạnh đồ thị `g3`.

```mermaid
flowchart TB
  IN[/"Nét của cửa sổ<br/>N × (47 đặc trưng + 16 điểm)"/]

  EMB["ShapeEncoder<br/>N × 64 · 37,3K"]

  subgraph TOPO["Topo 7 chiều cùng kiểu (mới) · 2,4K"]
    direction TB
    G3["đồ thị nối g3<br/>đầu mút / khe / chữ T"]
    FSW["lọc cạnh cùng kiểu _filter_sw_edges<br/>|Δlog w| ≤ 0,25 và max|Δrgb| ≤ 0,15"]
    TF["7 đặc trưng / nét<br/>5 CC cùng kiểu + 2 độ dày tương đối"]
    TM["topo_mlp<br/>7→32→64 · 2,4K"]
    G3 --> FSW --> TF --> TM
  end

  subgraph IMG["Nhánh ảnh ImageBranch · 11,50M"]
    direction TB
    R["vẽ lại ≤ 2048 px<br/>mực + 2 kênh CAD"]
    RN["ResNet18<br/>/4 /8 /16 /32"]
    CAD["CADStem (2 kênh)<br/>27,4K"]
    FPN["FPN tới /4 · 128ch"]
    SMP["lấy mẫu tại<br/>16 điểm / nét"]
    R --> RN --> FPN --> SMP
    R --> CAD --> FPN
  end

  UNET["PTv3 U-Net 5 tầng<br/>64→96→128→192→256→64 · 5,61M"]
  GAT["4 × GraphAttention<br/>cạnh 4D · 137,4K"]

  subgraph HEADS["Đầu ra"]
    direction TB
    H1["đầu nét nhị phân · 4,4K"]
    H2["EdgeHead · 13,6K"]
    H3["GroupClsHead (8 lớp / cụm) · 20,0K"]
  end

  OUT[/"xác suất nét + cạnh + 8 lớp / cụm"/]

  IN --> EMB & G3 & R
  EMB & TM & SMP --> UNET --> GAT
  G3 -.-> GAT & H2
  GAT --> H1 & H2 & H3
  H1 & H2 & H3 --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G3,R,CAD,FPN,SMP,UNET,GAT,H1,H2,H3 own
  class FSW,TF,TM newv
  class IN,OUT io
```

### Phần mới: `graph_topo_v2` (topo 7 chiều cùng kiểu), 2,4K

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `_filter_sw_edges` | lọc cạnh `g3` giữ các cặp cùng kiểu `\|Δlog w\| ≤ 0,25` và `max\|Δrgb\| ≤ 0,15` để nét nội thất mảnh chạm ống không kế thừa span của tuyến ống | tập cạnh `e_sw` | 0 |
| `_graph_topo_v2_features` | 5 đặc trưng thành phần liên thông trên `e_sw` (span, tổng dài, số nút, bậc, cờ hộp nhỏ) + 2 đặc trưng độ dày tương đối (`rel_width_p90`, `is_thinner_half`; nét `0,00 pt` giữ trung tính) | N × 7 | 0 |
| `topo_mlp` | `Linear(7 → 32) → GELU → Linear(32 → 64)` (lớp cuối khởi tạo 0; tăng `+64` tham số so với `topo_mlp` 5 chiều của v44) | N × 64 | 2.368 |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M | 64,5 % | mượn (ImageNet, BSD) |
| FPN + chiếu lấy mẫu + `CADStem` 2 kênh (`ImageBranch`) | 0,33M | 1,9 % | tự viết (v28, v44) |
| Thân PTv3 U-Net + `ShapeEncoder` + đầu nét nhị phân | 5,65M | 32,6 % | tự viết (v28) |
| `4 × GraphAttention` + `EdgeHead` + `GroupClsHead` | 171,1K | 1,0 % | tự viết (v30–v44) |
| **`topo_mlp` 7D cùng kiểu (mới)** | **2,4K** | **0,01 %** | tự viết (v45) |
| **Tổng** (`pretrain=False`) | **17,32M** (`17.319.132`) | | 35,5 % tự viết |

Ghi chú: khi nạp từ checkpoint có nhánh tiền huấn luyện (`pretrain=True`), cộng thêm `mask_token` + `recon` (`7,4K`, tổng `17,33M`). Từ F245, trainer chọn `best.pt` theo `0,35·F1 nét + 0,25·F2 nét + 0,25·F2 object (cụm) + 0,15·F2 object 6 lớp` và không chọn trước epoch warmup + 2.
