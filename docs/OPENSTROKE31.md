# OpenStroke31: v30 + loss cạnh cân bằng theo loại cặp nét (`edge_pairs`)

Sổ cái: F175 (probe gom theo cạnh), F176–F178 (kết quả E122). Giả thuyết: H136 (E122). Code: `openstroke/models/openstroke2.py`
(`edge_loss(pairs=True)`, `EDGE_TB_WEIGHT`), `openstroke/stroke_groups.py`, `openstroke/hvac_faces.py` (`edge_objects`). Test:
`tests/test_os31.py`. Model: `model=openstroke31`.

Ký hiệu như [OPENSTROKE30](OPENSTROKE30.md); nhãn `e11`. "Gom" đo bằng probe: object = thành phần liên thông trên cạnh giữ lại, lớp lấy từ GT,
khớp khi IoU chiều dài nét ≥ 0,5.

## 1. Bằng chứng

| Đo (13 trang val, E121) | GT5 / VW8 | Nguồn |
|---|---|---|
| Nét GT, cạnh oracle (trần của đồ thị nối) | 0,984 / 0,985 | F175 |
| Nét GT, lớp đúng + gom nét chạm nhau (không dùng cạnh) | 0,909 / 0,870 | F175 |
| Nét GT, lớp đúng + cạnh của model | 0,912 / 0,810 | F175 |
| Đầu cạnh trên cặp nét cùng object GT, ngưỡng 0,5 | bắt 22–44 % cặp | F175 |
| F2 nét qua 5 run (E114 … E121) | 0,839–0,857: model nét đã bão hoà | F142–F174 |

Đầu cạnh của v30 gần như không thêm gì so với gom nét chạm nhau. Nguyên nhân: loss là trung bình BCE trên mọi cạnh có ít nhất một nét đúng,
phần lớn là cạnh nét đúng – nét nền (dễ); cặp quyết định việc gom (hai nét đúng chạm nhau nhưng khác object) bị pha loãng.

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v31 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Cặp ranh giới bị cặp dễ lấn át | `edge_pairs=true`: loss cạnh = BCE trung bình (đúng–đúng, cùng object) + BCE trung bình (đúng–đúng, khác object) + 0,25 × BCE trung bình (đúng–nền); cạnh nền–nền không có loss; nhóm vắng bỏ qua | nét GT + lớp + cạnh GT5 0,93–0,95; không lớp ≥ 0,85 | nét GT + lớp + cạnh GT5 < 0,92 |
| Không đổi phần khác | cùng mạng, dữ liệu, split, trọng số loss cạnh 0,5; không thêm tham số | nét model + lớp + cạnh GT5 0,87–0,89; F2 nét ±0,01 của E121 | F2 nét tụt > 0,01 |

Tham khảo: GAT-CADNet dựng instance bằng dự đoán cạnh cùng instance trên đồ thị primitive; ở đây cân bằng loss theo loại cặp.

## 3. Chi tiết

- Mạng như v30 (`17,20M`, hay `17,21M` nếu giữ `recon` `7,4K`), chỉ đổi loss. Fine-tune checkpoint v28 / v30 với công tắc này thì checkpoint lưu tên `openstroke31`.
- Chi phí như E121.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Từ `best.pt` E114, `e11`, batch 8, `lr0=0.001`, warmup 1, 10 epoch.

| | E121 | **Kỳ vọng E122** |
|---|---|---|
| Nét GT, lớp đúng + cạnh (GT5 / VW8) | 0,912 / 0,810 | 0,93–0,95 / 0,83–0,86 |
| Nét GT, chỉ cạnh (GT5) | 0,798 | ≥ 0,85 |
| Nét model, lớp đúng + cạnh (GT5) | 0,863 | 0,87–0,89 |
| F2 nét | 0,853 | ≥ 0,843 |

Đạt: nét GT + lớp + cạnh GT5 ≥ 0,94 và nét model + lớp + cạnh GT5 ≥ 0,88, VW8 không tụt quá 0,01, F2 nét ≥ 0,843.

## 5. Lệnh

```bash
openstroke train data=/content/e11 model=<best.pt của E114> closure=0.5 rel_attn=2 edge_head=true edge_pairs=true batch=8 \
    lr0=0.001 warmup_epochs=1 epochs=10 name=e122_edge_pairs
```

## 6. Kết quả thật

**E122 (F176–F177):** chạy 15 epoch (khác 10 epoch ghi trong thẻ), 1,17 h, 82,4 GB. `best.pt` = epoch 7, TTA ×8, ngưỡng 0,75.

| | Kỳ vọng | E122 |
|---|---|---|
| F2 nét | ≥ 0,843 | 0,850 (R 0,891, P 0,717), đạt |
| Nét GT, lớp đúng + cạnh (GT5 / VW8) | ≥ 0,94 | 0,962 / 0,925, đạt |
| Nét GT, chỉ cạnh (GT5 / VW8) | ≥ 0,85 | 0,899 / 0,889 |
| Nét model, lớp đúng + cạnh (GT5 / VW8) | ≥ 0,88 | 0,881 / 0,744, đạt (sát mốc) |
| Nét model, chỉ cạnh (GT5 / VW8) | — | 0,820 / 0,712 (E121 0,718 / 0,669) |

- H136 **đạt** theo tiêu chí ghi trước. Giới hạn: ngưỡng cạnh chọn trên val; train 15 so với 10 epoch nên chưa tách phần do loss và phần do
  train lâu hơn; dòng nét model + lớp chỉ vượt mốc 0,001.
- F2 object sau hậu kỳ khối khép kín (F178): GT5 0,835, VW8 0,532 (E120 0,827 / 0,544), trong nhiễu. Ba cách đưa cạnh vào hậu kỳ (gộp Duct,
  gom theo nhóm cạnh, lọc khối) đều không tăng: hậu kỳ khối kín đã tách object theo hình học, nên phần gom không phải chỗ mất điểm.
- Nút thắt chuyển sang chọn nét: nét model + lớp + cạnh 0,881 / 0,744 so với nét GT 0,962 / 0,925.

## 7. Phụ lục: kiến trúc theo lớp

Giữ nguyên 100 % mạng và tham số của [OPENSTROKE30](OPENSTROKE30.md) (`17.200.618` tham số, ảnh tối đa 1536 px, đồ thị nối `g3` với cạnh 4D, `2 × GraphAttention` và `EdgeHead`). Thay đổi duy nhất của v31 là hàm loss cạnh cân bằng 3 nhóm cặp nét (`edge_loss(pairs=True)`).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (kế thừa từ v28–v30). Cam: mới ở v31 (chỉ dùng khi train). Nét đứt: chỉ số cạnh / nhánh loss khi train.

```mermaid
flowchart TB
  IN[/"Nét của cửa sổ<br/>N × (47 đặc trưng + 16 điểm)"/]

  EMB["ShapeEncoder<br/>N × 64 · 37,3K"]
  G3["đồ thị nối g3<br/>8 loại cạnh + hình học 4D"]

  subgraph IMG["Nhánh ảnh ImageBranch · 11,47M"]
    direction TB
    R["vẽ lại ≤ 1536 px<br/>mực"]
    RN["ResNet18<br/>/4 /8 /16 /32"]
    FPN["FPN tới /4 · 128ch"]
    SMP["lấy mẫu tại<br/>16 điểm / nét"]
    R --> RN --> FPN --> SMP
  end

  subgraph UNET["PTv3 U-Net · 5,61M"]
    direction TB
    E0["tầng 0 · 64"] --> E1["tầng 1 · 96"] --> E2["tầng 2 · 128"] --> E3["tầng 3 · 192"] --> E4["tầng 4 · 256"]
    E4 --> D3["giải mã 192"] --> D2["128"] --> D1["96"] --> D0["64"]
  end

  GAT["2 × GraphAttention<br/>cạnh 4D · 68,7K"]

  subgraph HEADS["Đầu ra"]
    direction TB
    H1["đầu nét nhị phân<br/>64→64→1 · 4,4K"]
    H2["EdgeHead<br/>cùng đối tượng · 13,6K"]
  end

  LOSS["edge_loss(pairs=True) (mới)<br/>đúng-đúng cùng / khác + 0,25 đúng-nền"]
  OUT[/"xác suất từng shape<br/>+ logit cạnh cùng đối tượng"/]

  IN --> EMB --> E0
  IN --> R
  IN --> G3
  SMP --> E0
  D0 --> GAT
  G3 -.-> GAT & H2
  GAT --> H1 & H2
  H2 -. "khi train" .-> LOSS
  H1 & H2 --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G3,R,FPN,SMP,E0,E1,E2,E3,E4,D3,D2,D1,D0,GAT,H1,H2 own
  class LOSS newv
  class IN,OUT io
```

### Phần mới: `edge_loss(pairs=True)` (0 tham số mới)

| Nhóm cặp cạnh trong `g3` | Đích BCE | Trọng số nhóm | Mục đích |
|---|---|---|---|
| Đúng–đúng, cùng `oinst` | `1` | `1,0` | gom đủ các nét thuộc cùng một object |
| Đúng–đúng, khác `oinst` | `0` | `1,0` | tách ranh giới hai object chạm nhau (nhóm hiếm nhưng quyết định) |
| Đúng–nền | `0` | `0,25` (`EDGE_TB_WEIGHT`) | chặn lan sang nền mà không lấn át cặp ranh giới |
| Nền–nền | bỏ qua | `0` | không pha loãng gradient |

Các khối có tham số kế thừa nguyên từ v30: `ShapeEncoder` (`37,3K`), `PTv3 U-Net` (`5,61M`), `ImageBranch` ResNet18-FPN (`11,47M`), `2 × GraphAttention` (`68,7K`), đầu nét nhị phân (`4,4K`), `EdgeHead` (`13,6K`).

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M | 64,9 % | mượn (ImageNet, BSD) |
| FPN + chiếu lấy mẫu 16 điểm (`ImageBranch`) | 0,30M | 1,8 % | tự viết (v28) |
| Thân PTv3 U-Net + `ShapeEncoder` + đầu nét nhị phân | 5,65M | 32,8 % | tự viết (v28) |
| `2 × GraphAttention` + `EdgeHead` | 82,3K | 0,5 % | tự viết (v30) |
| **`edge_loss(pairs=True)` (mới)** | **0** | **0 %** | tự viết (v31) |
| **Tổng** (`pretrain=False`) | **17,20M** (`17.200.618`) | | 35,1 % tự viết |

Ghi chú: khi nạp từ checkpoint tiền huấn luyện che nét (`e32p`, `pretrain=True`), giữ thêm `mask_token` + `recon` (`7,4K`, tổng `17,21M`).
