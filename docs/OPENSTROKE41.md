# OpenStroke41: đầu phân lớp cụm nét (`GroupClsHead`) ra thẳng 6 lớp object + chọn `best.pt` theo F2 object

Sổ cái: F221–F224 (kết quả v40), F225 (thiết kế, dữ liệu `e13_v3`, hậu kỳ v2), F229–F230 (kết quả E144). Giả thuyết: H162 (E143),
H163 (E144), H164 (E143c). Code: `openstroke/models/group_head.py` (`GroupClsHead`, `cluster_descriptors`, `classify_page_clusters`,
`group_cls_loss`), `openstroke/object_eval.py` (`group_counts_6class`), `openstroke/engine/trainer.py` (`select_by=object`),
`tools/make_e13_v3.py`. Test: `tests/test_os41.py`. Model: `model=openstroke41`.

Ký hiệu như [OPENSTROKE46](OPENSTROKE46.md). Thêm: **F2 object cụm** = F2 object không xét lớp, cụm nét lấy từ phân hoạch đồ thị có dấu
theo logit cạnh (H142); **F2 object 6 lớp** = cụm + lớp của `GroupClsHead`, không qua hậu kỳ.

## 1. Bằng chứng

| Đo | Số | Nguồn |
|---|---|---|
| E141 (v31, fine-tune từ E122 trên `e13_v2`): F2 nét GT5 / VW8 | 0,929 / 0,948 | F221 |
| E141: F2 object cụm GT5 / VW8 | 0,817 / 0,805 | F224 |
| E141 + hậu kỳ 6 lớp cũ (16 đặc trưng đa giác) | GT5 0,814, VW8 0,611 | F224 |
| Object GT đã có mặt đa giác ứng viên khớp (IoU ≥ 0,5) | GT5 95,9 %, VW8 86,5 %: sinh ứng viên không phải nút thắt | F225 |
| Lỗi hậu kỳ cũ | luật `taper` ghi đè 59 (GT5) / 92 (VW8) Chân rẽ thành Reducer; bộ phân loại cũ bỏ 170 Chân rẽ + 52 Duct VW8 thành "none" | F225 |
| Nhãn train: 752 cụm do agent gộp chưa tách | dạy đầu cạnh gộp quá tay trên trang nhiều ống (`vw_62b1_p3` F2 cụm 0,545) | F222 |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học | Cơ chế v41 | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| Phân lớp chỉ bằng hình đa giác không thấy ngữ cảnh trang / ảnh, và không xử lý được cụm hở | **`GroupClsHead`**: mỗi cụm → mean (trọng số chiều dài) + max đặc trưng nét 64 chiều + 13 đặc trưng hình học cụm bất biến xoay / lật → LayerNorm → MLP 141→128→8 (`none` + Duct, Elbow, Elbow vuông, Concentric / Eccentric Reducer, Chân rẽ, Tee); phụ: Linear 64→8 từng nét | F2 object 6 lớp GT5 ≥ 0,78, VW8 ≥ 0,74 | một nhóm < 0,70 |
| Lớp `none` để bỏ cụm sai | loss trên cụm GT và trên cụm dự đoán lúc train: IoU ≥ 0,50 → lớp GT, < 0,35 → `none`, giữa bỏ qua | — | — |
| Chọn `best.pt` theo F2 nét lệch mục tiêu | `select_by=object`: chọn theo F2 object 6 lớp trung bình GT5 + VW8 | — | — |
| Cụm gộp sai trong nhãn | **`e13_v3`**: tách 752 cụm → 2.125 object, tách Reducer thành Concentric / Eccentric theo hình học; val giữ nguyên byte | F2 object cụm > E141 + 0,010 | F2 object cụm < E141 − 0,015 |
| Trộn trang giúp trang nhiều ống (E142) | E144 = E143 + `paste=0.5 paste_mode=fg` | VW8 > E143 + 0,015 | VW8 < E143 |

## 3. Chi tiết

- v31 (PTv3 U-Net + ResNet18-FPN + 2 `GraphAttention` + đầu cạnh) + `GroupClsHead` `20,0K` (`0,1 %`). Tổng `17,22M` (`17,23M` nếu giữ `recon` `7,4K`).
- Nạp checkpoint v31 với `new_heads=True`: bước 0 logit nét và logit cạnh khớp tuyệt đối (test).
- Suy luận toàn trang: gộp xác suất nét, logit cạnh và đặc trưng nét qua các cửa sổ và TTA, phân hoạch đồ thị có dấu → cụm (kể cả cụm hở),
  `classify_page_clusters` gán lớp; bỏ `none` và Tee. Thêm < 2 ms / trang, không tăng số token.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Fine-tune từ `best.pt` E141, 15 epoch, `e13_v3`, TTA ×8.

| | E141 | **Kỳ vọng E143** | **Kỳ vọng E144** |
|---|---|---|---|
| F2 nét VW8 | 0,948 | ≥ 0,945 | ≥ 0,94 |
| F2 object cụm GT5 / VW8 | 0,817 / 0,805 | 0,83–0,85 / 0,82–0,84 | 0,83–0,85 / 0,84–0,86 |
| F2 object 6 lớp GT5 / VW8 (không hậu kỳ) | — | 0,78–0,82 / 0,74–0,78 | 0,79–0,83 / 0,77–0,82 |

## 5. Lệnh

```bash
openstroke train data=/content/e13_v3 model=<best.pt của E141> group_head=true select_by=object paste=0.5 paste_mode=fg \
    restyle_mode=robust restyle=0.7 epochs=15 name=e144_os41_ft_e13v3_paste_fg
```

E143: bỏ `paste`, `paste_mode`, `restyle_mode`, `restyle`. E143c (chỉ GT, chưa chạy): `folds=<e13_v3>/folds_gt20.json model=openstroke41 epochs=20`.

## 6. Kết quả thật

Hậu kỳ 6 lớp v2 (30 đặc trưng, sửa luật `taper`, train trên 188 trang `e13_v3`) trên điểm của E141: GT5 0,814 → 0,847, VW8 0,611 → 0,675.

**E144 (F229):** 15 epoch, 0,59 h, `best.pt` = epoch 14, TTA ×8, ngưỡng 0,50. Chạy với `restyle_mode=order` (trước commit `815870d`).
E143 không chạy riêng.

| | Kỳ vọng E144 | E144 |
|---|---|---|
| F2 nét `all` / GT5 / VW8 | VW8 ≥ 0,94 | 0,941 / 0,933 / 0,947; 13 / 13 trang 0,917–0,964 |
| F2 object cụm GT5 / VW8 | 0,83–0,85 / 0,84–0,86 | 0,820 / 0,818; `vw_62b1_p3` 0,545 → 0,818 |
| F2 object 6 lớp GT5 / VW8 | 0,79–0,83 / 0,77–0,82 | 0,724 / 0,747 |

- H162: F2 object cụm vượt E141 (+0,003 / +0,013, trung bình +0,008, dưới mức +0,010 ghi trước); 6 lớp VW8 0,747 đạt mốc 0,74, GT5 0,724 chưa
  đạt 0,78 nhưng trên ngưỡng bác bỏ 0,70.
- VW8 6 lớp 0,747 cao hơn hậu kỳ đa giác v2 (0,675) và trần ứng viên đa giác của nó (0,718). Theo lớp VW8: Duct 0,829, Elbow 0,837,
  Elbow vuông 0,725, Chân rẽ 0,695, Concentric Reducer 0,451.
- GT5 6 lớp thấp vì Concentric Reducer R 0,221 (40 / 181): bị gọi thành Chân rẽ hoặc `none`.
- Ghép đầu cụm với hậu kỳ đa giác (`hybrid_group_objects`, F230): GT5 0,835, VW8 0,763.

## 7. Phụ lục: kiến trúc theo lớp

Kế thừa trọn tầng chọn nét + đồ thị nối của [OPENSTROKE31](OPENSTROKE31.md) (`17,20M`: PTv3 U-Net + ResNet18-FPN `≤ 1536 px` + `2 × GraphAttention` + `EdgeHead`); bổ sung đầu phân lớp cấp cụm `GroupClsHead` (`20,0K`, `openstroke/models/group_head.py`) trên các cụm thu từ phân hoạch đồ thị có dấu theo logit cạnh.

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (kế thừa từ v28–v31). Cam: mới ở v41 (`GroupClsHead`). Nét đứt: chỉ số cạnh / phân hoạch cụm từ xác suất nét và logit cạnh.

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

  UNET["PTv3 U-Net 5 tầng<br/>64→96→128→192→256→64 · 5,61M"]
  GAT["2 × GraphAttention<br/>cạnh 4D · 68,7K"]

  subgraph HEADS["Đầu ra cấp nét & cạnh"]
    direction TB
    H1["đầu nét nhị phân<br/>64→64→1 · 4,4K"]
    H2["EdgeHead<br/>cùng đối tượng · 13,6K"]
  end

  subgraph GRP["GroupClsHead · 20,0K (mới)"]
    direction TB
    PART["phân hoạch đồ thị có dấu<br/>(kể cả cụm hở)"]
    DESC["cluster_descriptors<br/>mean(L) + max 64D + 13D hình học"]
    GMLP["mlp: LN→141→128→8<br/>none + 7 lớp · 19,5K"]
    GSTR["stroke_cls phụ<br/>64→8 · 0,5K"]
    PART --> DESC --> GMLP
  end

  OUT[/"xác suất nét + cạnh<br/>+ 8 lớp / cụm (lọc none & Tee)"/]

  IN --> EMB --> UNET
  IN --> R
  IN --> G3
  SMP --> UNET
  UNET --> GAT
  G3 -.-> GAT & H2
  GAT --> H1 & H2
  GAT --> DESC & GSTR
  H1 & H2 -.-> PART
  H1 & H2 & GMLP & GSTR --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G3,R,FPN,SMP,UNET,GAT,H1,H2 own
  class PART,DESC,GMLP,GSTR newv
  class IN,OUT io
```

### Phần mới: `GroupClsHead`, 20,0K

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `cluster_descriptors` | gom mỗi cụm: trung bình trọng số chiều dài `h_mean` (`64`) + `h_max` (`64`) + `13` đặc trưng hình học cụm bất biến xoay/lật (chiều dài, số nét, 2 trị riêng hiệp phương sai `long/short_span`, tỷ lệ khung, dài TB, tỷ lệ cong, tỷ lệ kín, độ đồng hướng, `p_mean/min`, số tiếp xúc ngoài, xác suất cạnh nội) | K × 141 | 0 |
| `group_head.mlp` | `LayerNorm(141)` → `Linear(141 → 128)` → `GELU` → `Dropout(0,1)` → `Linear(128 → 8)` (`none` + 7 lớp: Duct, Elbow, Elbow vuông, Concentric / Eccentric Reducer, Chân rẽ, Tee) | K × 8 | 19.490 |
| `group_head.stroke_cls` | `Linear(64 → 8)` (đầu phân lớp phụ từng nét) | N × 8 | 520 |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M | 64,8 % | mượn (ImageNet, BSD) |
| FPN + chiếu lấy mẫu 16 điểm (`ImageBranch`) | 0,30M | 1,8 % | tự viết (v28) |
| Thân PTv3 U-Net + `ShapeEncoder` + đầu nét nhị phân | 5,65M | 32,8 % | tự viết (v28) |
| `2 × GraphAttention` + `EdgeHead` | 82,3K | 0,5 % | tự viết (v30–v31) |
| **`GroupClsHead` (mới)** | **20,0K** | **0,1 %** | tự viết (v41) |
| **Tổng** (`pretrain=False`) | **17,22M** (`17.220.628`) | | 35,2 % tự viết |

Ghi chú: khi nạp từ checkpoint có nhánh tiền huấn luyện (`pretrain=True`), cộng thêm `mask_token` + `recon` (`7,4K`, tổng `17,23M`). `best.pt` chọn theo `select_by=object` (F2 object 6 lớp trung bình GT5 + VW8).
